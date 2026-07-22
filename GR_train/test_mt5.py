import argparse
import json
import os
import sys
sys.modules["apex"] = None
from typing import List, Dict

import torch
import transformers
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    MT5Tokenizer, MT5Config
)

from utils import *
from collator import TestCollator
from evaluate import get_topk_results, get_metrics_results, get_topk_ranking_results
from generation_trie import Trie, prefix_allowed_tokens_fn

from modeling_mt5 import ReGEN


def get_latest_checkpoint(ckpt_path):
    if not os.path.exists(ckpt_path):
        raise ValueError(f"Checkpoint path does not exist: {ckpt_path}")

    checkpoint_dirs = []
    for item in os.listdir(ckpt_path):
        if item.startswith("checkpoint-"):
            try:
                step_num = int(item.split("-")[1])
                checkpoint_dirs.append((step_num, os.path.join(ckpt_path, item)))
            except (ValueError, IndexError):
                continue

    if not checkpoint_dirs:
        raise ValueError(f"No valid checkpoint found in: {ckpt_path}")

    checkpoint_dirs.sort(key=lambda x: x[0], reverse=True)
    latest_ckpt = checkpoint_dirs[0][1]

    print(f"Found latest checkpoint: {latest_ckpt} (step {checkpoint_dirs[0][0]})")
    return latest_ckpt


def preprocess_category_tree(cat_to_tree: Dict[str, List[str]], tokenizer) -> Dict[str, List[List[int]]]:
    print("Preprocessing category tree (Tokenizing all candidates)...")
    cat_to_token_ids = {}
    
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        eos_token_id = 1 
        print(f"Warning: tokenizer.eos_token_id is None, using default {eos_token_id}")

    count = 0
    decoder_start_token_id = 0 

    for key, items in tqdm(cat_to_tree.items(), desc="Tokenizing Categories"):
        encoded_list = []
        for item in items:  
            ids = [decoder_start_token_id] + tokenizer.encode(item, add_special_tokens=False) + [eos_token_id]
            encoded_list.append(ids)
        cat_to_token_ids[key] = encoded_list
        count += len(items)
        
    print(f"Preprocessed {len(cat_to_tree)} categories with {count} total items.")
    return cat_to_token_ids


def test(args):
    set_seed(args.seed)
    print(vars(args))

    latest_ckpt_path = get_latest_checkpoint(args.ckpt_path)
    
    config = MT5Config.from_pretrained(latest_ckpt_path)
    tokenizer = MT5Tokenizer.from_pretrained(
        latest_ckpt_path,
        model_max_length=512,
    )
    
    train_data, valid_data, num_categories_list = load_datasets(args)
    add_num = tokenizer.add_tokens(train_data.datasets[0].get_new_tokens())
    config.vocab_size = len(tokenizer)

    print("add {} new token.".format(add_num))
    print("data num:", len(train_data))

    device = torch.device(f"cuda:{args.gpu_id}")

    latent_token_length = getattr(args, "latent_token_length", 3)
    
    print(f"Loading ReGEN (MT5) with {latent_token_length} reasoning steps...")
    model = ReGEN.from_pretrained(
        latest_ckpt_path,
        latent_token_length=latent_token_length,
        ignore_mismatched_sizes=True, num_categories_list=num_categories_list
    ).to(device)
    predict_top_k = getattr(args, "predict_top_k", 3)
    prompt_ids = getattr(args, "test_prompt_ids", [0])
    if isinstance(prompt_ids, int): prompt_ids = [prompt_ids]

    test_data, cat_to_tree = load_test_dataset(args)
    collator = TestCollator(args, tokenizer)
    
    cat_to_token_ids_map = preprocess_category_tree(cat_to_tree, tokenizer)

    def build_candidate_trie_from_ids(token_id_lists: List[List[int]]):
        candidate_trie = Trie(token_id_lists)
        return prefix_allowed_tokens_fn(candidate_trie)

    trie_cache = {} 
    MAX_CACHE_SIZE = 500

    test_loader = DataLoader(test_data, batch_size=args.test_batch_size, collate_fn=collator,
                             shuffle=False, num_workers=4, pin_memory=True)

    print("data num:", len(test_data))

    model.eval()

    metrics = args.metrics.split(",")
    all_prompt_results = []
    
    cat_prefix = {0:'a', 1:'b', 2:'c', 3:'d', 4:'e', 5:'f'}

    with torch.no_grad():
        for prompt_id in prompt_ids:
            
            test_loader.dataset.set_prompt(prompt_id)
            metrics_results = {}
            total = 0

            for step, batch in enumerate(tqdm(test_loader)):
                inputs = batch[0].to(device)
                targets = batch[1]
                targets_with_rel = batch[3]
                total += len(targets)
                
                if step == 0:
                    print("Input IDs example:", inputs["input_ids"][0])

                
                predicted_cates = model.predict_latent_categories(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], top_k=predict_top_k)
                
                step_index = latent_token_length - 1 if latent_token_length > 0 else 0
                
                top_100_ids = predicted_cates[0, step_index].detach().cpu().numpy().tolist()

                unique_cat_ids = sorted(list(set(top_100_ids)))
                cache_key = tuple(unique_cat_ids)
                
                prefix_allowed_tokens = None
                
                if cache_key in trie_cache:
                    prefix_allowed_tokens = trie_cache[cache_key]
                else:
                    batch_candidate_sequences = []
                    seen_sequences = set() 

                    for cat_id in unique_cat_ids:
                        key = cat_prefix.get(step_index, 'c') + str(cat_id)
                        tokenized_items = cat_to_token_ids_map.get(key, [])
                        
                        for seq in tokenized_items:
                            seq_tuple = tuple(seq)
                            if seq_tuple not in seen_sequences:
                                seen_sequences.add(seq_tuple)
                                batch_candidate_sequences.append(seq)
                    
                    prefix_allowed_tokens = build_candidate_trie_from_ids(batch_candidate_sequences)
                    
                    if len(trie_cache) > MAX_CACHE_SIZE:
                        trie_cache.clear()
                    trie_cache[cache_key] = prefix_allowed_tokens

                output_dict = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=256,
                    num_beams=100,   
                    num_return_sequences=100,
                    prefix_allowed_tokens_fn=prefix_allowed_tokens,
                    output_scores=True,
                    return_dict_in_generate=True,
                    early_stopping=True,
                )
                
                output_ids = output_dict.sequences
                output = tokenizer.batch_decode(
                    output_ids, skip_special_tokens=True
                )
                
                new_output = []
                for i in output:
                    if i not in new_output:
                        new_output.append(i)
                output = new_output

                topk_res, generated_results = get_topk_ranking_results(output, targets, args.num_beams)
                batch_metrics_res = get_metrics_results(topk_res, generated_results, targets, targets_with_rel, metrics)

                for m, res in batch_metrics_res.items():
                    if m not in metrics_results:
                        metrics_results[m] = res
                    else:
                        metrics_results[m] += res

                if (step+1) % 1 == 0:
                    temp={}
                    for m in metrics_results:
                        temp[m] = metrics_results[m] / total
                    print(f"Step {step+1}:", temp)

            for m in metrics_results:
                metrics_results[m] = metrics_results[m] / total
            all_prompt_results.append(metrics_results)
            print("======================================================")
            print("Prompt {} results: ".format(prompt_id), metrics_results)
            print("======================================================")

    mean_results = {}
    min_results = {}
    max_results = {}

    for m in metrics:
        all_res = [_[m] for _ in all_prompt_results]
        if all_res:
            mean_results[m] = sum(all_res)/len(all_res)
            min_results[m] = min(all_res)
            max_results[m] = max(all_res)

    print("======================================================")
    print("Mean results: ", mean_results)
    print("Min results: ", min_results)
    print("Max results: ", max_results)
    print("======================================================")

    save_data={}
    save_data["test_prompt_ids"] = args.test_prompt_ids if hasattr(args, "test_prompt_ids") else prompt_ids
    save_data["mean_results"] = mean_results
    save_data["min_results"] = min_results
    save_data["max_results"] = max_results
    save_data["all_prompt_results"] = all_prompt_results

    with open(args.results_file, "w") as f:
        json.dump(save_data, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLMRec_test_Latent")
    parser = parse_global_args(parser)
    parser = parse_dataset_args(parser)
    parser = parse_test_args(parser)
    
    args = parser.parse_args()

    test(args)

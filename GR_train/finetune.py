
import argparse
import os
import sys
        
from typing import List
from transformers import EarlyStoppingCallback, Trainer

import torch
import transformers

from transformers import T5Tokenizer, T5Config, T5ForConditionalGeneration
from transformers.trainer_utils import get_last_checkpoint 
from modeling_t5 import ReGEN
from utils import *
from collator import Collator

class CustomTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_history = {}

    def compute_loss(self, model, inputs, return_outputs=False):
        outputs = model(**inputs)
        loss = outputs.loss if isinstance(outputs, dict) or hasattr(outputs, "loss") else outputs[0]

        loss_lm_val = 0.0
        loss_category_val = 0.0
        loss_contrastive_val = 0.0

        actual_model = model.module if hasattr(model, 'module') else model

        
        if hasattr(actual_model, '_last_loss_lm') and actual_model._last_loss_lm is not None:
            val = actual_model._last_loss_lm
            loss_lm_val = val.item() if isinstance(val, torch.Tensor) else float(val)

        if hasattr(actual_model, '_last_loss_category') and actual_model._last_loss_category is not None:
            val = actual_model._last_loss_category
            loss_category_val = val.item() if isinstance(val, torch.Tensor) else float(val)

        if hasattr(actual_model, '_last_loss_contrastive') and actual_model._last_loss_contrastive is not None:
            val = actual_model._last_loss_contrastive
            loss_contrastive_val = val.item() if isinstance(val, torch.Tensor) else float(val)

        self.loss_history[self.state.global_step] = {
            'lm': loss_lm_val,
            'category': loss_category_val,
            'contrastive': loss_contrastive_val
        }

        if self.state.global_step > 0 and self.state.global_step % self.args.logging_steps == 0:
            if self.args.local_rank in [-1, 0]:
                total = loss.item() if isinstance(loss, torch.Tensor) else float(loss)
                
                self.log({
                    "loss_lm": loss_lm_val,
                    "loss_category": loss_category_val,
                    "loss_contrastive": loss_contrastive_val,
                })

        return (loss, outputs) if return_outputs else loss
    
def train(args):
    print(torch.cuda.is_available())

    set_seed(args.seed)
    ensure_dir(args.output_dir)

    device_map = "auto"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    local_rank = int(os.environ.get("LOCAL_RANK") or 0)
    if local_rank == 0:
        print(vars(args))

    if ddp:
        device_map = {"": local_rank}
    device = torch.device("cuda", local_rank)
    print(device)
    print(args.base_model)
    config = T5Config.from_pretrained(args.base_model)
    tokenizer = T5Tokenizer.from_pretrained(
        args.base_model,
        model_max_length=512,
    )
    args.deepspeed = None
    gradient_checkpointing= False


    train_data, valid_data, num_categories_list = load_datasets(args)
    add_num = tokenizer.add_tokens(train_data.datasets[0].get_new_tokens())
    config.vocab_size = len(tokenizer)
    if local_rank == 0:
        print("add {} new token.".format(add_num))
        print("data num:", len(train_data))
        tokenizer.save_pretrained(args.output_dir)
        config.save_pretrained(args.output_dir)

    
    collator = Collator(args, tokenizer)
    alpha = getattr(args, 'alpha', 0.1)
    beta = getattr(args, 'beta', 0.05)
    if args.pretrained:
        model = ReGEN.from_pretrained(args.base_model, ignore_mismatched_sizes=True, latent_token_length=args.latent_token_length, num_categories_list=num_categories_list, alpha=alpha, beta=beta)
    else:
        model = ReGEN(config, latent_token_length=args.latent_token_length, num_categories_list=num_categories_list, alpha=alpha, beta=beta)
    
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    model.tie_weights()
    model.to(device)
    if local_rank == 0:
        print(model)
    model.tokenizer=tokenizer


    trainer = CustomTrainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=valid_data,
        args=transformers.TrainingArguments(
            seed=args.seed,
            per_device_train_batch_size=args.per_device_batch_size,
            per_device_eval_batch_size=args.per_device_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            warmup_ratio=args.warmup_ratio,
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            lr_scheduler_type=args.lr_scheduler_type,
            logging_steps=args.logging_step,
            optim=args.optim,
            evaluation_strategy=args.save_and_eval_strategy,
            save_strategy=args.save_and_eval_strategy,
            eval_steps=5,
            save_steps=5,
            save_total_limit=3,
            max_grad_norm=2.0,
            bf16=True,
            fp16=False,
            output_dir=args.output_dir,
            load_best_model_at_end=True,
            ddp_find_unused_parameters=True if ddp else None,
            remove_unused_columns=False, 
            eval_delay= 1 if args.save_and_eval_strategy=="epoch" else 2000
        ),
        tokenizer=tokenizer,
        data_collator=collator,
    )
    model.config.use_cache = False

    
    def is_checkpoint_valid(checkpoint_path):
        try:
            required_files = [
                os.path.join(checkpoint_path, "trainer_state.json"),
                os.path.join(checkpoint_path, "config.json"),
                os.path.join(checkpoint_path, "model.safetensors"),
                os.path.join(checkpoint_path, "tokenizer_config.json"),
            ]
            for file_path in required_files:
                if not os.path.isfile(file_path):
                    return False
            return True
        except Exception:
            return False
    
    def find_latest_valid_checkpoint(output_dir):
        if not os.path.isdir(output_dir):
            return None

        checkpoint_dirs = []
        for item in os.listdir(output_dir):
            item_path = os.path.join(output_dir, item)
            if os.path.isdir(item_path) and item.startswith("checkpoint-"):
                checkpoint_dirs.append(item_path)

        if not checkpoint_dirs:
            return None

        checkpoint_dirs.sort(key=lambda x: int(x.split("-")[-1]), reverse=True)

        for checkpoint_path in checkpoint_dirs:
            if is_checkpoint_valid(checkpoint_path):
                if local_rank == 0:
                    print(f">>> Found valid checkpoint: {checkpoint_path}")
                return checkpoint_path
            elif local_rank == 0:
                print(f">>> Checkpoint {checkpoint_path} is incomplete/corrupted, trying next one...")

        return None

    checkpoint_to_resume = None
    
    if args.resume_from_checkpoint is not None:
        checkpoint_path = args.resume_from_checkpoint
        if is_checkpoint_valid(checkpoint_path):
            checkpoint_to_resume = checkpoint_path
            if local_rank == 0:
                print(f">>> Using specified checkpoint: {checkpoint_path}")
        else:
            if local_rank == 0:
                print(f">>> Specified checkpoint {checkpoint_path} is invalid. Searching for alternatives...")  
            checkpoint_to_resume = find_latest_valid_checkpoint(args.output_dir)
    else:
        checkpoint_to_resume = find_latest_valid_checkpoint(args.output_dir)
        if checkpoint_to_resume is not None and local_rank == 0:
            print(f">>> Auto-detected latest valid checkpoint: {checkpoint_to_resume}. Resuming training automatically.")
        elif local_rank == 0:
            print(">>> No valid checkpoint found. Starting training from scratch.")

    train_result = trainer.train(resume_from_checkpoint=checkpoint_to_resume)

    trainer.save_state()
    trainer.save_model(output_dir=args.output_dir)

    if local_rank == 0:
        metrics = train_result.metrics
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='LLMRec')
    parser = parse_global_args(parser)
    parser = parse_train_args(parser)
    parser = parse_dataset_args(parser)

    args = parser.parse_args()
    
    train(args)
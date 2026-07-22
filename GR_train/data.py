import copy
import random
import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from tqdm import tqdm
from collections import defaultdict
import torch.distributed as dist
import logging
import re
import pdb
import json
import numpy as np
from transformers import T5Tokenizer


class BaseDataset(Dataset):

    def __init__(self, args):
        super().__init__()

        self.args = args
        self.dataset = args.dataset
        self.data_path = os.path.join(args.data_path, self.dataset)

        self.max_his_len = args.max_his_len
        self.his_sep = args.his_sep
        self.index_file = args.index_file
        self.add_prefix = args.add_prefix
        self.latent_token_length = args.latent_token_length
        self.new_tokens = None
        self.allowed_tokens = None
        self.all_items = None
        self.task_prompt = "<retrieval>"
        self.category_path = args.category_path
        self.cate_ids = [] 
        try:
            with open(self.category_path, 'r', encoding='utf-8') as f:
                self.product_id_to_category = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error loading JSON: {e}")
            return
        for product_id, cates in self.product_id_to_category.items():
            if not isinstance(cates, list):
                continue
                
            cur_ids = []
            for n, level_name in enumerate(cates):
                while len(self.cate_ids) <= n:
                    self.cate_ids.append({})
                
                level_map = self.cate_ids[n]
                
                if level_name not in level_map:
                    level_map[level_name] = len(level_map)
                
                cur_ids.append(level_map[level_name])
            
            self.product_id_to_category[product_id] = cur_ids
        self.cate_num = []
        for n, i in enumerate(self.cate_ids):
            self.cate_num.append(len(i))

    def _load_data(self):

        with open(os.path.join(self.data_path, self.dataset + self.index_file), 'r') as f:
            self.indices = json.load(f)

    def get_new_tokens(self):

        if self.new_tokens is not None:
            return self.new_tokens

        self.new_tokens = set()
        for index in self.indices.values():
            for token in index:
                self.new_tokens.add(token)
        for n, level_ids in enumerate(self.cate_num):
            if n >= self.latent_token_length:
                continue
            for i in range(level_ids):
                self.new_tokens.add(f"<class_{n}_{i}>")
            
        self.new_tokens.add(self.task_prompt)
        self.new_tokens = sorted(list(self.new_tokens))
        
        return self.new_tokens

    def get_all_items(self):

        if self.all_items is not None:
            return self.all_items

        self.all_items = set()
        for index in self.indices.values():
            self.all_items.add("".join(index))

        return self.all_items

    def get_all_items_v2(self):
        if self.all_items is not None:
            return self.all_items

        self.all_items = []
        for index in self.indices.values():
            self.all_items.append("".join(index))

        return self.all_items       
    def get_prefix_allowed_tokens_fn(self, tokenizer):


        if self.allowed_tokens is None:
            self.allowed_tokens = {}
            for index in self.indices.values():
                for i, token in enumerate(index):
                    token_id = tokenizer(token)["input_ids"][0]
                    if i not in self.allowed_tokens.keys():
                        self.allowed_tokens[i] = set()
                    self.allowed_tokens[i].add(token_id)
            self.allowed_tokens[len(self.allowed_tokens.keys())] = set([tokenizer.eos_token_id])
        sep = [0]

        def prefix_allowed_tokens_fn(batch_id, sentence):
            sentence = sentence.tolist()
            reversed_sent = sentence[::-1]
            for i in range(len(reversed_sent)):
                if reversed_sent[i:i + len(sep)] == sep[::-1]:
                    return list(self.allowed_tokens[i])

        return prefix_allowed_tokens_fn

    def _process_data(self):

        raise NotImplementedError

        

class RetrievalDataset(BaseDataset):
        
    def __init__(self, args, mode="train",
                 prompt_sample_num=1, prompt_id=0, sample_num=-1):
        super().__init__(args)

        self.mode = mode
        self.prompt_id = prompt_id
        self.sample_num = sample_num

        self._load_data(mode)
        self._remap_items()
        
        if self.mode == 'train':
            self.query_docs_data = self._process_train_data()
        elif self.mode == 'valid':
            self.query_docs_data = self._process_valid_data()
        elif self.mode == 'test':
            self.query_docs_data = self._process_test_data()
        else:
            raise NotImplementedError



    def _load_data(self, mode):
        if self.mode == 'test':
            print(os.path.join(self.data_path, self.dataset + f".{mode}.seen.json"))
            with open(os.path.join(self.data_path, self.dataset + f".{mode}.seen.json"), 'r') as f:
                self.query_docs = json.load(f)
        else:
            print(os.path.join(self.data_path, self.dataset + f".{mode}.json"))
            with open(os.path.join(self.data_path, self.dataset + f".{mode}.json"), 'r') as f:
                self.query_docs = json.load(f)
        with open(os.path.join(self.data_path, self.dataset + self.index_file), 'r') as f:
            self.indices = json.load(f)
        with open(os.path.join(self.data_path, "product_id_to_index.json"), 'r') as f:
            self.product_id_to_index = json.load(f)
        

    def _remap_items(self):
        self.remapped_query_docs = dict()
        for query, docs in self.query_docs.items():
            new_docs = [("".join(self.indices[str(self.product_id_to_index[str(product_id)])]), esci_label) for (product_id, esci_label) in docs]
            self.remapped_query_docs[query] = new_docs
        self.index_to_category = dict()
        for product_id, cate_list in self.product_id_to_category.items():
            sid = "".join(self.indices[str(self.product_id_to_index[str(product_id)])])
            self.index_to_category[sid] = cate_list


    def _process_train_data(self):
        self.query2cates = dict()
        query_doc_data = []
        for query in self.remapped_query_docs:
            cates = []
            for (sid, esci_label) in self.remapped_query_docs[query]:
                if esci_label == 'E' or esci_label == 'S' or esci_label == 'C':
                    one_data = dict()
                    one_data["query"] = self.task_prompt + query
                    one_data["doc"] = sid
                    one_data["cate"] = self.index_to_category[sid]
                    if one_data["cate"] not in cates:
                        cates.append(one_data["cate"])
                    query_doc_data.append(one_data)
            self.query2cates[query] = cates
        return query_doc_data
            
    
    def _process_valid_data(self):
        pass


    def _process_test_data(self):
        self.query2docs = dict()
        query_doc_data = []
        q_docid_to_rel = defaultdict(int)
            
        with open(os.path.join(self.data_path, "test_qrels.txt"), 'r') as f:
            for line in f.readlines():
                (q, idx, rel) = line.strip().split("\t")
                idx = "".join(self.indices[str(idx)])
                rel = int(rel)
                q_docid_to_rel[(q, idx)] = rel
        for query in self.remapped_query_docs:
            if query in self.query2docs:
                continue
            for (sid, esci_label) in self.remapped_query_docs[query]:
                if esci_label == 'E' or esci_label == 'S' or esci_label == 'C':
                    if query not in self.query2docs:
                        self.query2docs[query] = []
                        one_data = dict()
                        one_data["query"] = self.task_prompt + query
                        one_data["doc"] = sid
                        one_data["cate"] = self.index_to_category[sid]
                        if len(one_data["cate"]) < self.latent_token_length:
                            continue
                        query_doc_data.append(one_data)
                    self.query2docs[query].append((sid, q_docid_to_rel[(query, sid)]))
        return query_doc_data
 
    

    def set_prompt(self, prompt_id):

        self.prompt_id = prompt_id

    def __len__(self):

        return len(self.query_docs_data)

    def __getitem__(self, index):
        d = self.query_docs_data[index]
        if self.mode == 'test':
            return dict(input_ids=d["query"], labels=d["doc"], target_items=self.query2docs[d['query'].replace(self.task_prompt, "")], cate=d["cate"])
        else:
            return dict(input_ids=d["query"], labels=d["doc"], cate=d["cate"], cates=self.query2cates[d['query'].replace(self.task_prompt, "")])


class SeqRecDataset(BaseDataset):
        
    def __init__(self, args, mode="train",
                 prompt_sample_num=1, prompt_id=0, sample_num=-1):
        super().__init__(args)

        self.mode = mode
        self.prompt_id = prompt_id
        self.sample_num = sample_num

        self._load_data()
        self._remap_items()
        
        if self.mode == 'train':
            self.inter_data = self._process_train_data()
        elif self.mode == 'valid':
            self.inter_data = self._process_valid_data()
        elif self.mode == 'test':
            self.inter_data = self._process_test_data()
        elif self.mode == 'test_ranking':
            self.inter_data = self._process_test_data_ids()
        else:
            raise NotImplementedError



    def _load_data(self):

        with open(os.path.join(self.data_path, self.dataset + ".inter.json"), 'r') as f:
            self.inters = json.load(f)
        with open(os.path.join(self.data_path, self.dataset + self.index_file), 'r') as f:
            self.indices = json.load(f)

    def _remap_items(self):

        self.remapped_inters = dict()
        for uid, items in self.inters.items():
            new_items = ["".join(self.indices[str(i)]) for i in items]
            self.remapped_inters[uid] = new_items


    def _process_train_data(self):

        inter_data = []
        for uid  in self.remapped_inters:
            items = self.remapped_inters[uid][:-2]
            for i in range(1, len(items)):
                one_data = dict()
                one_data["item"] = items[i]
                history = items[:i]
                if self.max_his_len > 0:
                    history = history[-self.max_his_len:]
                if self.add_prefix:
                    history = [str(k+1) + ". " + item_idx for k, item_idx in enumerate(history)]
                one_data["inters"] = "".join(history)
                inter_data.append(one_data)

        return inter_data
    
    def _process_valid_data(self):

        inter_data = []
        for uid in self.remapped_inters:
            items = self.remapped_inters[uid]
            one_data = dict()
            one_data["item"] = items[-2]
            history = items[:-2]
            if self.max_his_len > 0:
                history = history[-self.max_his_len:]
            if self.add_prefix:
                history = [str(k + 1) + ". " + item_idx for k, item_idx in enumerate(history)]
            one_data["inters"] = "".join(history)
            inter_data.append(one_data)

        return inter_data

    def _process_test_data(self):

        inter_data = []
        for uid in self.remapped_inters:
            items = self.remapped_inters[uid]
            one_data = dict()
            one_data["item"] = items[-1]
            history = items[:-1]
            if self.max_his_len > 0:
                history = history[-self.max_his_len:]
            if self.add_prefix:
                history = [str(k + 1) + ". " + item_idx for k, item_idx in enumerate(history)]
            one_data["inters"] = "".join(history)
            inter_data.append(one_data)

        if self.sample_num > 0:
            all_inter_idx = range(len(inter_data))
            sample_idx = np.random.choice(all_inter_idx, self.sample_num, replace=False)
            # print(sample_idx[:10])##################
            inter_data = np.array(inter_data)[sample_idx].tolist()

        return inter_data
    
    def _process_test_data_ids(self):

        inter_data = []
        for uid in self.inters:
            items = self.inters[uid]
            one_data = dict()
            one_data["item"] = items[-1]
            history = items[:-1]
            if self.max_his_len > 0:
                history = history[-self.max_his_len:]
            if self.add_prefix:
                history = [str(k + 1) + ". " + item_idx for k, item_idx in enumerate(history)]
            one_data["inters"] = history
            inter_data.append(one_data)

        if self.sample_num > 0:
            all_inter_idx = range(len(inter_data))
            sample_idx = np.random.choice(all_inter_idx, self.sample_num, replace=False)
            # print(sample_idx[:10])##################
            inter_data = np.array(inter_data)[sample_idx].tolist()

        return inter_data       
    

    def set_prompt(self, prompt_id):

        self.prompt_id = prompt_id

    def __len__(self):

        return len(self.inter_data)

    def __getitem__(self, index):


        d = self.inter_data[index]

        return dict(input_ids=d["inters"], labels=d["item"])

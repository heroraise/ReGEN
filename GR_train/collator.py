import torch
import copy
import argparse
from dataclasses import dataclass
import sys
sys.modules["apex"] = None
import transformers
import math
from torch.utils.data import Sampler
import torch.distributed as dist
from transformers import T5Tokenizer, T5Config, T5ForConditionalGeneration
import random

import torch

class Collator(object):
    def __init__(self, args, tokenizer):
        self.args = args
        self.only_train_response = getattr(args, "only_train_response", False)
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = 0
        
        self.num_placeholders = getattr(args, "latent_token_length", 3)
        
        self.max_group_limit = self.num_placeholders

    def __call__(self, batch):
        input_texts = [d["input_ids"] for d in batch]
        label_texts = [d["labels"] for d in batch]
        
        inputs = self.tokenizer(input_texts,
                                return_tensors="pt",
                                padding="longest",
                                max_length=self.tokenizer.model_max_length,
                                truncation=True,
                                return_attention_mask=True)

        labels = self.tokenizer(label_texts,
                                return_tensors="pt",
                                padding="longest",
                                max_length=self.tokenizer.model_max_length,
                                truncation=True,
                                return_attention_mask=True)
        inputs['labels'] = labels['input_ids']
        inputs['labels'][inputs['labels'] == self.tokenizer.pad_token_id] = -100

        batch_size = len(batch)
        
        batch_cates = [] # [Batch, Steps]
        batch_groups = [] # [Batch, Steps, Group_Size]
        
        max_actual_group_size = 0  

        for d in batch:
            raw_cate = d.get("cate", [])
            curr_cate = raw_cate[:self.num_placeholders]
            batch_cates.append(curr_cate)

            raw_cates_list = d.get("cates", [])
            
            sample_step_groups = [] 
            
            for step in range(self.num_placeholders):
                step_group_ids = []
                for path in raw_cates_list:
                    if step < len(path):
                        step_group_ids.append(path[step])
                
                if len(step_group_ids) > self.max_group_limit:
                    step_group_ids = step_group_ids[:self.max_group_limit]
                
                sample_step_groups.append(step_group_ids)
                
                if len(step_group_ids) > max_actual_group_size:
                    max_actual_group_size = len(step_group_ids)
            
            batch_groups.append(sample_step_groups)

        max_actual_group_size = max(max_actual_group_size, 1)

        padded_category_labels = torch.full((batch_size, self.num_placeholders), -100, dtype=torch.long)
        for i, cate_seq in enumerate(batch_cates):
            length = min(len(cate_seq), self.num_placeholders)
            if length > 0:
                padded_category_labels[i, :length] = torch.tensor(cate_seq[:length], dtype=torch.long)

        padded_group_labels = torch.full(
            (batch_size, self.num_placeholders, max_actual_group_size), 
            -100, 
            dtype=torch.long
        )
        
        for i in range(batch_size): 
            for s in range(self.num_placeholders): 
                group_ids = batch_groups[i][s]
                g_len = len(group_ids)
                
                if g_len > 0:
                    padded_group_labels[i, s, :g_len] = torch.tensor(group_ids, dtype=torch.long)

        inputs['category_labels'] = padded_category_labels
        inputs['group_category_labels'] = padded_group_labels
        
        return inputs


class TestCollator(object):

    def __init__(self, args, tokenizer):
        self.args = args
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = 0

    def __call__(self, batch):

        input_texts = [d["input_ids"] for d in batch]
        targets = []
        for d in batch:
            targets.append([item[0] for item in d["target_items"]])
        targets_with_rel = [d["target_items"] for d in batch]
        inputs = self.tokenizer(
            text=input_texts,
            return_tensors="pt",
            padding="longest",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_attention_mask=True,
        )

        return (inputs, targets, input_texts, targets_with_rel)


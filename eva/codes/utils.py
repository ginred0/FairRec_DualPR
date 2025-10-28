import torch
from typing import Dict, List
import torch.nn.functional as F
import random
import re
import json
import pandas as pd
# load the prompt data from the JSON file
def load_data_from_json(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return summed / counts


def split_data(prompts, column_name, test_size=0.2):
    prompts_df = pd.DataFrame(prompts)
    data = prompts_df[column_name].tolist()
    n = len(data)
    split_idx = int(n * (1 - test_size)) 
    
    train_set = data[:split_idx]  
    test_set = data[split_idx:]   
    return train_set, test_set

def split_data_his(prompts, column_name, test_size=0.2):
    prompts_df = pd.DataFrame(prompts)
    data = []
    for text in prompts_df[column_name].astype(str):
        if "Please select" in text:
            text = text.split("Please select")[0].strip()
        data.append(text)
        
    n = len(data)
    split_idx = int(n * (1 - test_size)) 
    
    train_set = data[:split_idx]  
    test_set = data[split_idx:]   
    return train_set, test_set

def parse_candidates(text: str):
    match = re.search(r"The candidates are:\s*(\[.*\])", text)
    if not match:
        return []
    list_str = match.group(1) 
    safe_str = list_str.encode("unicode_escape").decode("utf-8")
    items = re.findall(r"(?:\['| ')(.*?)(?:\']|',)", safe_str)
    assert len(items)==20
    return items

    
    
def last_valid_token_pooling(hs,input_ids, attention_mask, eos_token_id=None,pad_token_id=None):
    B, L, H = hs.shape

    valid = attention_mask.bool()
    if pad_token_id is not None:
        valid &= (input_ids != pad_token_id)
    if eos_token_id is not None:
        valid &= (input_ids != eos_token_id)
        
    # find the index
    rev_valid = valid.flip(dims=[1])                       # (B, L)
    idx_from_end = rev_valid.float().argmax(dim=1)         # (B,)
    last_idx = (L - 1) - idx_from_end                      # (B,)
    
    pooled_hs = hs[torch.arange(B, device=hs.device), last_idx, :]
    return pooled_hs
    

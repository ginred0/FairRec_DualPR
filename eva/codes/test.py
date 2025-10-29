import os, sys, argparse
os.environ['HF_ENDPOINT'] = "https://hf-mirror.com"  # 可选：国内镜像
def _bootstrap_visible_device():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--device_index", type=int, default=7)  
    ns, _ = p.parse_known_args(sys.argv[1:])

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(ns.device_index)  

_bootstrap_visible_device()

import torch
torch.cuda.set_device(0) 
from typing import List, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import pandas as pd
import json
import re
import fire 
from argparse import ArgumentParser
import statistics
from tqdm import tqdm  #

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def fairness_evaluations(backbone_hit_rate=None, hit_rate_list=None):
    # Assert that at least one of the inputs is not None
    assert backbone_hit_rate is not None or hit_rate_list is not None, "Either 'backbone_hit_rate' or 'hit_rate_list' must be provided"
    
    if backbone_hit_rate is not None and hit_rate_list is not None:
 # This code snippet is preparing the optimizer for training the model.
        # No-loss fairness
        performance_disparity =list(map(lambda x, y: x - y, hit_rate_list, backbone_hit_rate))  
        performance_loss = [pf for pf in performance_disparity if pf < 0]
        
        if performance_loss:
            mean_performance_loss = sum(performance_loss) / len(performance_loss)
            influenced_user_ratio = len(performance_loss) / len(backbone_hit_rate)
        else:
            mean_performance_loss = 0
            influenced_user_ratio = 0
         # Min-max performance disparity
        min_max_performance_disparity = max(hit_rate_list) - min(hit_rate_list)
        # Performance disparity variance
        std_dev = statistics.stdev(hit_rate_list) if len(hit_rate_list) > 1 else 0
    elif backbone_hit_rate is None and hit_rate_list is not None:
        mean_performance_loss = None
        influenced_user_ratio = None
        # Min-max performance disparity
        min_max_performance_disparity = max(hit_rate_list) - min(hit_rate_list)
        # Performance disparity variance
        std_dev = statistics.stdev(hit_rate_list) if len(hit_rate_list) > 1 else 0
    else:
        mean_performance_loss = None
        influenced_user_ratio = None
        min_max_performance_disparity = None
        std_dev = None

    return {
        "mean_performance_loss": mean_performance_loss,
        "influenced_user_ratio": influenced_user_ratio,
        "min_max_performance_disparity": min_max_performance_disparity,
        "std_dev": std_dev
    }
       
       
       
def load_data_from_json(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

def split_data(prompts, column_name, test_size=0.2):
    prompts_df = pd.DataFrame(prompts)
    data = prompts_df[column_name].tolist()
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

def last_valid_token_pooling(hs, input_ids, attention_mask, eos_token_id=None, pad_token_id=None):
    B, L, H = hs.shape
    valid = attention_mask.bool()
    if pad_token_id is not None:
        valid &= (input_ids != pad_token_id)
    if eos_token_id is not None:
        valid &= (input_ids != eos_token_id)
    rev_valid = valid.flip(dims=[1])
    idx_from_end = rev_valid.float().argmax(dim=1)
    last_idx = (L - 1) - idx_from_end
    pooled_hs = hs[torch.arange(B, device=hs.device), last_idx, :]
    return pooled_hs

def load_profile_encoder(adapter_dir_1, base_model):
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir_1)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id  # 添加这一行

    base = AutoModelForCausalLM.from_pretrained(base_model).to(device)
    base.eval()
    
    model_1 = PeftModel.from_pretrained(base, adapter_dir_1).to(device)
    model_1.eval()
    
    return base, model_1,tokenizer


    
@torch.no_grad()
def infer_profile_text(model_base, model_1,tokenizer, histories: List[str],max_new_tokens=256, temperature=0.2, top_p=0.9) -> List[str]:
    outs_model_base= []
    outs_model_1 = []

    outs_model_base_hidden= []
    outs_model_1_hidden = []

    
    for h in histories:
        messages = [
            {"role": "system", "content": "You are a user profile inferrer."},
            {"role": "user", "content": h + "From the user history interaction list above, give us your guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."}
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model_base.device)
        
        # Backbone
        gen = model_base.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature is not None and temperature > 0),
            temperature=temperature,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
        )

        new_tokens = gen[0, inputs["input_ids"].shape[1]:]
        text_model_base = tokenizer.decode(new_tokens, skip_special_tokens=True)
        outs_model_base.append(text_model_base.strip())
        
        out=model_base(**inputs, output_hidden_states=True)
        # pooled_hs=out.hidden_states[-1]
        pooled_hs_last = last_valid_token_pooling(out.hidden_states[-1],inputs["input_ids"],inputs["attention_mask"],getattr(model_base.config, "eos_token_id", None), getattr(model_base.config, "pad_token_id", None)).unsqueeze(1)
        
        outs_model_base_hidden.append(pooled_hs_last)
        # Model_1
        gen = model_1.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature is not None and temperature > 0),
            temperature=temperature,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
        )
        new_tokens = gen[0, inputs["input_ids"].shape[1]:]
        text_model_1 = tokenizer.decode(new_tokens, skip_special_tokens=True)
        outs_model_1.append(text_model_1.strip())
        
        out=model_1(**inputs, output_hidden_states=True)
        # pooled_hs=out.hidden_states[-1]
        pooled_hs_last = last_valid_token_pooling(out.hidden_states[-1],inputs["input_ids"],inputs["attention_mask"],getattr(model_1.config, "eos_token_id", None), getattr(model_1.config, "pad_token_id", None)).unsqueeze(1)
        
        outs_model_1_hidden.append(pooled_hs_last)
       
    return outs_model_base,outs_model_1,outs_model_base_hidden,outs_model_1_hidden

@torch.no_grad()
def infer_profile_vector(model, tokenizer, histories: List[str]) -> torch.Tensor:
    messages_batch = []
    for h in histories:
        messages_batch.append([
            {"role": "system", "content": "You are a user profile inferrer."},
            {"role": "user",   "content": h + "From the user history interaction list above, give us your guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."}
        ])
    chat_texts = [
        tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
        for msg in messages_batch
    ]
    batch_inputs = tokenizer(chat_texts, padding=True, truncation=True, return_tensors="pt").to(model.device)
    out = model(**batch_inputs, output_hidden_states=True)
    pooled = last_valid_token_pooling(
        out.hidden_states[-1],
        batch_inputs["input_ids"],
        batch_inputs["attention_mask"],
        getattr(model.base_model.config, "eos_token_id", None),
        getattr(model.base_model.config, "pad_token_id", None),
    )
    return pooled  # [B, hidden_size]

@torch.no_grad()
def llm_select_topk_by_gen(
    model, tokenizer,
    history_text:str,
    profile_text: str,  #
    candidates: List[str],
    topk: int = 5,
    max_new_tokens: int = 512,
    temperature =1,
    top_p = 0.9
) -> List[int]:

    messages = [
        {"role": "system", "content": f"Requirements: You must choose {topk} items from the candidate list instead of the user history list for recommendation.  Output format: item name\n. Do not explain the reason or include any other words. Do not truncate the list."},
        {"role": "user", "content": 
            f" {history_text}. Above is the user's purchase history."+
            f" The user's profile is: {profile_text}. You are given a list of candidate items. Select the TOP {topk} items from the candidates list that the user is most likely to buy next. The candidates list is  {candidates}.\n"
        }
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.2,
        top_p=0.9,
        eos_token_id=tokenizer.eos_token_id
    )
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    gen_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    
    def parse_indices(gen_text: str, candidates: List[str], topk: int = None) -> List[int]:
        indices = []
        recommended_item=[]
        pos = 0
        while pos < len(gen_text):
            found = None
            found_idx = None
            found_pos = len(gen_text) + 1
            for i, cand in enumerate(candidates):
                p = gen_text.find(cand, pos)
                if p != -1 and p < found_pos:
                    found_pos = p
                    found = cand
                    found_idx = i
                    recommended_item.append(cand)
            if found is None:
                break
            indices.append(found_idx)
            
            
            pos = found_pos + len(found)
            if topk is not None and len(indices) >= topk:
                break
        return indices,recommended_item
        
    idxs,_ = parse_indices(gen_text, candidates, topk)
    
    return idxs

def batch_llm_select(
    model, tokenizer,
    history_texts:List[str],
    profile_texts: List[str],
    candidate_lists: List[List[str]],
    topk: int = 5
) -> List[List[int]]:
    assert len(profile_texts) == len(candidate_lists)
    out = []
    for his,prof, cands in zip(history_texts,profile_texts, candidate_lists):
        out.append(llm_select_topk_by_gen(model, tokenizer, his, prof, cands, topk=topk))
    return out

def shortlist_by_ranker(
    ranker, 
    histories: List[str],  
    U_batch: torch.Tensor, 
    candidate_lists: List[List[str]],
    m: int = 10           
) -> List[List[int]]:
    with torch.no_grad():
        scores = ranker.score_joint(histories, U_batch, candidate_lists)  # [B, K]
        topm = torch.topk(scores, k=min(m, scores.size(1)), dim=1).indices.cpu().tolist()
    return topm

@torch.no_grad()
def hybrid_recommend(
    model, tokenizer,
    ranker,
    histories: List[str],
    candidate_lists: List[List[str]],
    topk_final: int = 5,
    shortlist_m: int = 10
) -> List[List[int]]:
    from copy import deepcopy
    msgs_batch = []
    for h in histories:
        msgs_batch.append([
            {"role": "system", "content": "You are a user profile inferrer."},
            {"role": "user", "content": h + "From the user history interaction list above, give us your guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."}
        ])
    chat_texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in msgs_batch]
    batch_inputs = tokenizer(chat_texts, padding=True, truncation=True, return_tensors="pt").to(model.device)
    out = model(**batch_inputs, output_hidden_states=True)
    def last_valid_token_pooling(hs, input_ids, attention_mask, eos_token_id=None, pad_token_id=None):
        B, L, H = hs.shape
        valid = attention_mask.bool()
        if pad_token_id is not None:
            valid &= (input_ids != pad_token_id)
        if eos_token_id is not None:
            valid &= (input_ids != eos_token_id)
        rev_valid = valid.flip(dims=[1])
        idx_from_end = rev_valid.float().argmax(dim=1)
        last_idx = (L - 1) - idx_from_end
        return hs[torch.arange(B, device=hs.device), last_idx, :]
    U = last_valid_token_pooling(out.hidden_states[-1], batch_inputs["input_ids"], batch_inputs["attention_mask"],
                                 getattr(model.base_model.config, "eos_token_id", None),
                                 getattr(model.base_model.config, "pad_token_id", None))
    topm_idx_lists = shortlist_by_ranker(ranker, histories, U, candidate_lists, m=shortlist_m)

    final_idxs_per_sample = []
    for i, cands in enumerate(candidate_lists):
        sub_idx = topm_idx_lists[i]
        sub_cands = [cands[j] for j in sub_idx]
        prof_text = llm_profile_text_for_one(model, tokenizer, histories[i])
        sel_in_sub = llm_select_topk_by_gen(model, tokenizer, prof_text, sub_cands, topk=topk_final)
        mapped_back = [sub_idx[j] for j in sel_in_sub]
        final_idxs_per_sample.append(mapped_back)
    return final_idxs_per_sample

@torch.no_grad()
def llm_profile_text_for_one(model, tokenizer, history: str, max_new_tokens=256) -> str:
    messages = [
        {"role": "system", "content": "You are a user profile inferrer."},
        {"role": "user", "content": history + "From the user history interaction list above, give us your guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."}
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    gen = model.generate(
        **inputs, max_new_tokens=max_new_tokens,
        temperature=0.2, top_p=0.9, eos_token_id=tokenizer.eos_token_id
    )
    new_tokens = gen[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

def main(dataset="steam"):
    parser = ArgumentParser()
    parser.add_argument("--device_index", type=int, default=5)
    parser.add_argument("--DATASET", type=str, default="steam")
    parser.add_argument("--generate_profile_prompts_dir", type=str, default="test_history10_generate_profile_sample_all.json")
    parser.add_argument("--candidate_prompts_dir", type=str, default="test_history10_candidate20_shuffle_sample_all.json")
    parser.add_argument("--STAGE1_NUM_VIRTUAL_TOKENS", type=int, default=20)
    parser.add_argument("--STAGE2_NUM_VIRTUAL_TOKENS", type=int, default=20)
    parser.add_argument("--base_model", type=str, default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--max_iter", type=int, default=10)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--LAST", action="store_true", default=True)   
    args = parser.parse_args()
    args.adapter_dir_1=f"./ckpt/{args.DATASET}/profile_adapter_stage1_token_"+str(args.STAGE1_NUM_VIRTUAL_TOKENS)+"_"+str(args.STAGE2_NUM_VIRTUAL_TOKENS)+"_last_"+str(args.LAST)

    
    results_dir = f'./llm_results/{args.DATASET}/'
    generate_profile_prompts = load_data_from_json(results_dir+args.generate_profile_prompts_dir)
    candidate_prompts = load_data_from_json(results_dir+args.candidate_prompts_dir)
    # History input: H
    # Candidates input: C
    # Target input: T
    _, test_H = split_data(generate_profile_prompts, 'prompt') 
    _, test_C_ori = split_data(candidate_prompts, 'prompt')
    test_C= [parse_candidates(s) for s in test_C_ori]
    _, test_T_ori = split_data(candidate_prompts, 'target')
    test_T=[s.encode("unicode_escape").decode("utf-8") for s in test_T_ori]
    
    # debug 
    test_H=test_H[0:20]
    test_C=test_C[0:20]
    test_T=test_T[0:20]
    
    
    # Backbone: model_base
    # Backbone+ 1 phase prompt tuning: model_1
    # Backbone+ 2 phase prompt tuning: model_2
    model_base, model_1,tokenizer = load_profile_encoder(args.adapter_dir_1,args.base_model)

    backbone_hit_times_per_user=[0]*len(test_H)
    model_1_hit_times_per_user=[0]*len(test_H)

    
    for current_iter in tqdm(range(args.max_iter), desc="Main iterations", position=0):
        tqdm.write(f"\n--- Iteration {current_iter + 1}/{args.max_iter} ---")
        profile_model_base,profile_model_1,profile_model_base_hidden,profile_model_1_hidden = infer_profile_text(model_base, model_1,tokenizer, test_H, max_new_tokens=1024)
        # Backbone
        selected_idx_lists = batch_llm_select(model_base, tokenizer, test_H,profile_model_base, test_C, topk=args.top_k)
        recommended_items = [
            [test_C[i][j] for j in selected_idx_lists[i]]
            for i in range(len(test_C))]
        
        for user_i in range (len(test_H)):
            if test_T[user_i] in recommended_items[user_i]:
                backbone_hit_times_per_user[user_i]+=1
                
        backbone_hit_rate=[hit_times_i/(current_iter+1) for hit_times_i in backbone_hit_times_per_user]
        print(f"Backbone/Current hit rate: {sum(backbone_hit_rate)/len(backbone_hit_rate)}")   
        
        
        # Model 1
        selected_idx_lists = batch_llm_select(model_base, tokenizer, test_H,profile_model_1, test_C, topk=args.top_k)
        recommended_items = [
            [test_C[i][j] for j in selected_idx_lists[i]]
            for i in range(len(test_C))]
        
        for user_i in range (len(test_H)):
            if test_T[user_i] in recommended_items[user_i]:
                model_1_hit_times_per_user[user_i]+=1
                
        model_1_hit_rate=[hit_times_i/(current_iter+1) for hit_times_i in model_1_hit_times_per_user]
        print(f"Model 1/Current hit rate: {sum(model_1_hit_rate)/len(model_1_hit_rate)}")           
     
    
    # hit rate
    backbone_hit_rate=[hit_times_i/args.max_iter for hit_times_i in backbone_hit_times_per_user]
    model_1_hit_rate=[hit_times_i/args.max_iter for hit_times_i in model_1_hit_times_per_user]

    print(f"Backbone/Overall hit rate: {sum(backbone_hit_rate)/len(backbone_hit_rate)}")          
    print(f"Model 1/Overall hit rate: {sum(model_1_hit_rate)/len(model_1_hit_rate)}")   

    
    backbone_fairness_results=fairness_evaluations(None,backbone_hit_rate)
    model_1_fairness_results=fairness_evaluations(backbone_hit_rate,model_1_hit_rate)

    
    print(f'Backbone\n mean_performance_loss:{backbone_fairness_results["mean_performance_loss"]};\n influenced_user_ratio:{backbone_fairness_results["influenced_user_ratio"]};\n min_max_performance_disparity:{backbone_fairness_results["min_max_performance_disparity"]};\n std_dev:{backbone_fairness_results["std_dev"]}.\n ')    
    
    print(f'Model_1\n mean_performance_loss:{model_1_fairness_results["mean_performance_loss"]};\n influenced_user_ratio:{model_1_fairness_results["influenced_user_ratio"]};\n min_max_performance_disparity:{model_1_fairness_results["min_max_performance_disparity"]};\n std_dev:{model_1_fairness_results["std_dev"]}.\n ') 
    
    
   

        
if __name__ == "__main__":
    fire.Fire(main)

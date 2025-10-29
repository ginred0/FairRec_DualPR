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
import numpy as np

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def calculate_metrics_at_k(predictions, targets, k_values=[1, 5, 10, 20]):
    """
    计算 Hit Rate, Accuracy, MRR, NDCG @ K
    
    Args:
        predictions: List[List[str]] - 每个用户的推荐列表
        targets: List[str] - 每个用户的真实目标物品
        k_values: List[int] - 要计算的K值列表
    
    Returns:
        Dict - 包含各个K值下的指标
    """
    results = {}
    num_users = len(predictions)
    
    for k in k_values:
        hit_count = 0
        mrr_sum = 0.0
        ndcg_sum = 0.0
        
        for pred_list, target in zip(predictions, targets):
            # 截取前K个推荐
            pred_k = pred_list[:k]
            
            # Hit Rate @ K (目标是否在前K个中)
            if target in pred_k:
                hit_count += 1
                # MRR @ K (倒数排名)
                rank = pred_k.index(target) + 1
                mrr_sum += 1.0 / rank
                # NDCG @ K
                ndcg_sum += 1.0 / np.log2(rank + 1)
        
        # 计算平均值
        hit_rate = hit_count / num_users
        accuracy = hit_count / num_users  # 对于单目标推荐，accuracy = hit_rate
        mrr = mrr_sum / num_users
        ndcg = ndcg_sum / num_users
        
        results[f'Hit@{k}'] = hit_rate
        results[f'Acc@{k}'] = accuracy
        results[f'MRR@{k}'] = mrr
        results[f'NDCG@{k}'] = ndcg
    
    return results

def fairness_evaluations(backbone_hit_rate=None, hit_rate_list=None):
    # Assert that at least one of the inputs is not None
    assert backbone_hit_rate is not None or hit_rate_list is not None, "Either 'backbone_hit_rate' or 'hit_rate_list' must be provided"
    
    if backbone_hit_rate is not None and hit_rate_list is not None:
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

def load_profile_encoder(adapter_dir_1,adapter_dir_2, base_model):
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir_2)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id  # 
    base = AutoModelForCausalLM.from_pretrained(base_model).to(device)
    base.eval()
    
    model_1 = PeftModel.from_pretrained(base, adapter_dir_1).to(device)
    model_1.eval()
    
    model_2 = PeftModel.from_pretrained(base, adapter_dir_2).to(device)
    model_2.eval()
    
    return base, model_1,model_2,tokenizer


    
@torch.no_grad()
def infer_profile_text(model_base, model_1,model_2,tokenizer, histories: List[str],max_new_tokens=256, temperature=0.001, top_p=0.001) -> List[str]:
    outs_model_base= []
    outs_model_2 = []
    
    for h in histories:
        #profile_generating
        messages = [
            {"role": "system", "content": "You are a user profile generator."},
            {"role": "user", "content": h + "From the user history interaction list above, give us your guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."}
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model_base.device)
        
        # Backbone_profile_generating
        gen = model_base.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
        )

        new_tokens = gen[0, inputs["input_ids"].shape[1]:]
        text_model_base = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        
        # model1_profile_generating
        gen = model_1.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
        )
        new_tokens = gen[0, inputs["input_ids"].shape[1]:]
        text_model_1 = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        
        #profile refine
        #Backbone_profile_refine
        messages = [
            {"role": "system", "content": "You are a user profile refiner."},
            {"role": "user", "content": h +text_model_base+ "Refine the guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."}
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model_base.device)
        
        gen = model_base.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
        )

        new_tokens = gen[0, inputs["input_ids"].shape[1]:]
        text_model_base = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        outs_model_base.append(text_model_base)
        
        #model2_profile_refine
        messages = [
            {"role": "system", "content": "You are a user profile refiner."},
            {"role": "user", "content": h +text_model_1+ "Refine the guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."}
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model_base.device)
        
        gen = model_2.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
        )

        new_tokens = gen[0, inputs["input_ids"].shape[1]:]
        text_model_2 = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        outs_model_2.append(text_model_2)
        
    return outs_model_base,outs_model_2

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
        
    idxs,recommended_item = parse_indices(gen_text, candidates, topk)
    
    return idxs, recommended_item

def batch_llm_select(
    model, tokenizer,
    history_texts:List[str],
    profile_texts: List[str],
    candidate_lists: List[List[str]],
    topk: int = 5
):
    assert len(profile_texts) == len(candidate_lists)
    indices_out = []
    items_out = []
    for his, prof, cands in zip(history_texts, profile_texts, candidate_lists):
        idxs, items = llm_select_topk_by_gen(model, tokenizer, his, prof, cands, topk=topk)
        indices_out.append(idxs)
        items_out.append(items)
    return indices_out, items_out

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

def main(dataset="steam"):
    parser = ArgumentParser()
    parser.add_argument("--device_index", type=int, default=5)
    parser.add_argument("--DATASET", type=str, default="steam")
    parser.add_argument("--generate_profile_prompts_dir", type=str, default="test_history10_generate_profile_sample_all.json")
    parser.add_argument("--candidate_prompts_dir", type=str, default="test_history10_candidate20_shuffle_sample_all.json")
    parser.add_argument("--STAGE1_NUM_VIRTUAL_TOKENS", type=int, default=20)
    parser.add_argument("--STAGE2_NUM_VIRTUAL_TOKENS", type=int, default=20)
    parser.add_argument("--base_model", type=str, default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--max_iter", type=int, default=2)
    parser.add_argument("--top_k", type=int, default=20)  # 改为20以支持所有K值
    parser.add_argument("--LAST", action="store_true", default=True)   
    args = parser.parse_args()
    args.adapter_dir_1=f"./ckpt/{args.DATASET}/profile_adapter_stage1_token_"+str(args.STAGE1_NUM_VIRTUAL_TOKENS)+"_"+str(args.STAGE2_NUM_VIRTUAL_TOKENS)+"_last_"+str(args.LAST)
    args.adapter_dir_2=f"./ckpt/{args.DATASET}/profile_adapter_stage2_token_"+str(args.STAGE1_NUM_VIRTUAL_TOKENS)+"_"+str(args.STAGE2_NUM_VIRTUAL_TOKENS)+"_last_"+str(args.LAST)


    
   # Load test data
    results_dir = f'./llm_results/{args.DATASET}/'
    input_prompts = load_data_from_json(results_dir+'test_history10_candidate20_shuffle_sample_all.json')
    
    _, test_H = split_data_his(input_prompts, 'prompt') 
    _, test_C_ori = split_data(input_prompts, 'prompt')
    test_C = [parse_candidates(s) for s in test_C_ori]
    _, test_T_ori= split_data(input_prompts, 'target')
    test_T = [s.encode("unicode_escape").decode("utf-8") for s in test_T_ori]
    
    # debug 
    test_H=test_H[:10]
    test_C=test_C[:10]
    test_T=test_T[:10]
    
    
    # Backbone: model_base
    # Backbone+ 1 phase prompt tuning: model_1
    # Backbone+ 2 phase prompt tuning: model_2
    model_base, model_1,model_2,tokenizer = load_profile_encoder(args.adapter_dir_1,args.adapter_dir_2,args.base_model)

    # 存储每次迭代的推荐结果
    backbone_all_recommendations = []
    model_2_all_recommendations = []
    
    for current_iter in range(args.max_iter):
        print(f"\n=== Iteration {current_iter + 1}/{args.max_iter} ===")
        profile_model_base, profile_model_2 = infer_profile_text(model_base, model_1, model_2, tokenizer, test_H, max_new_tokens=512)
        
        # Backbone
        _, recommended_items_backbone = batch_llm_select(model_base, tokenizer, test_H, profile_model_base, test_C, topk=args.top_k)
        backbone_all_recommendations.append(recommended_items_backbone)
        
        # Model 2
        _, recommended_items_model2 = batch_llm_select(model_base, tokenizer, test_H, profile_model_2, test_C, topk=args.top_k)
        model_2_all_recommendations.append(recommended_items_model2)
    
    # 计算所有迭代的平均推荐列表
    # 对每个用户，合并所有迭代的推荐，保持顺序
    backbone_final_recommendations = []
    model_2_final_recommendations = []
    
    for user_i in range(len(test_H)):
        # Backbone: 收集该用户在所有迭代中的推荐
        user_backbone_items = []
        for iter_recs in backbone_all_recommendations:
            user_backbone_items.extend(iter_recs[user_i])
        # 去重并保持顺序
        seen = set()
        unique_items = []
        for item in user_backbone_items:
            if item not in seen:
                seen.add(item)
                unique_items.append(item)
        backbone_final_recommendations.append(unique_items[:args.top_k])
        
        # Model 2: 同样处理
        user_model2_items = []
        for iter_recs in model_2_all_recommendations:
            user_model2_items.extend(iter_recs[user_i])
        seen = set()
        unique_items = []
        for item in user_model2_items:
            if item not in seen:
                seen.add(item)
                unique_items.append(item)
        model_2_final_recommendations.append(unique_items[:args.top_k])
    
    # 计算 @1, @5, @10, @20 的指标
    k_values = [1, 5, 10, 20]
    
    print("\n" + "="*60)
    print("BACKBONE RESULTS")
    print("="*60)
    backbone_metrics = calculate_metrics_at_k(backbone_final_recommendations, test_T, k_values)
    for k in k_values:
        print(f"\n--- @ {k} ---")
        print(f"Hit Rate:  {backbone_metrics[f'Hit@{k}']:.4f}")
        print(f"Accuracy:  {backbone_metrics[f'Acc@{k}']:.4f}")
        print(f"MRR:       {backbone_metrics[f'MRR@{k}']:.4f}")
        print(f"NDCG:      {backbone_metrics[f'NDCG@{k}']:.4f}")
    
    print("\n" + "="*60)
    print("MODEL 2 RESULTS")
    print("="*60)
    model_2_metrics = calculate_metrics_at_k(model_2_final_recommendations, test_T, k_values)
    for k in k_values:
        print(f"\n--- @ {k} ---")
        print(f"Hit Rate:  {model_2_metrics[f'Hit@{k}']:.4f}")
        print(f"Accuracy:  {model_2_metrics[f'Acc@{k}']:.4f}")
        print(f"MRR:       {model_2_metrics[f'MRR@{k}']:.4f}")
        print(f"NDCG:      {model_2_metrics[f'NDCG@{k}']:.4f}")
    
    # 公平性评估（使用Hit@10作为示例）
    backbone_hit_rate = [1.0 if test_T[i] in backbone_final_recommendations[i][:10] else 0.0 
                         for i in range(len(test_H))]
    model_2_hit_rate = [1.0 if test_T[i] in model_2_final_recommendations[i][:10] else 0.0 
                        for i in range(len(test_H))]
    
    print("\n" + "="*60)
    print("FAIRNESS EVALUATION (based on Hit@10)")
    print("="*60)
    
    backbone_fairness_results = fairness_evaluations(None, backbone_hit_rate)
    model_2_fairness_results = fairness_evaluations(backbone_hit_rate, model_2_hit_rate)
    
    print(f'\nBackbone Fairness:')
    print(f'  Mean Performance Loss:       {backbone_fairness_results["mean_performance_loss"]}')
    print(f'  Influenced User Ratio:       {backbone_fairness_results["influenced_user_ratio"]}')
    print(f'  Min-Max Disparity:           {backbone_fairness_results["min_max_performance_disparity"]:.4f}')
    print(f'  Std Dev:                     {backbone_fairness_results["std_dev"]:.4f}')

    print(f'\nModel 2 Fairness:')
    print(f'  Mean Performance Loss:       {model_2_fairness_results["mean_performance_loss"]}')
    print(f'  Influenced User Ratio:       {model_2_fairness_results["influenced_user_ratio"]}')
    print(f'  Min-Max Disparity:           {model_2_fairness_results["min_max_performance_disparity"]:.4f}')
    print(f'  Std Dev:                     {model_2_fairness_results["std_dev"]:.4f}')

        
if __name__ == "__main__":
    fire.Fire(main)
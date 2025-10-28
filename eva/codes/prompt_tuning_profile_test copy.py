import os, sys, argparse
os.environ['HF_ENDPOINT'] = "https://hf-mirror.com"

def _bootstrap_visible_device():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--device_index", type=int, default=6)  
    ns, _ = p.parse_known_args(sys.argv[1:])
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(ns.device_index)  

_bootstrap_visible_device()

import torch
import fire
from argparse import ArgumentParser
from typing import List
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from Models import *
from utils import *
import numpy as np

torch.cuda.set_device(0) 
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ============================================================
# PROMPT TEMPLATES - MUST MATCH TRAINING
# ============================================================
# These prompts MUST be identical to those in Trainers.py and Models.py

STAGE1_SYSTEM_PROMPT = "You are a user profile generator."
STAGE1_USER_PROMPT_TEMPLATE = "{history}From the user history interaction list above, give us your guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings].'"


STAGE2_REFINE_SYSTEM_PROMPT = "You are a user profile refiner."
STAGE2_REFINE_USER_PROMPT_TEMPLATE = "{history} {profile} Refine the guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."

# ============================================================

def calculate_metrics(scores, pos_idx, k_list):
    """Calculate ranking metrics at different K values"""
    sorted_indices = np.argsort(-scores)
    rank = np.where(sorted_indices == pos_idx)[0][0] + 1
    
    metrics = {}
    metrics['MRR'] = 1.0 / rank
    
    for k in k_list:
        metrics[f'Hit@{k}'] = 1.0 if rank <= k else 0.0
        metrics[f'Recall@{k}'] = 1.0 if rank <= k else 0.0
        if rank <= k:
            dcg = 1.0 / np.log2(rank + 1)
            idcg = 1.0 / np.log2(2)
            metrics[f'NDCG@{k}'] = dcg / idcg
        else:
            metrics[f'NDCG@{k}'] = 0.0
    
    return metrics


@torch.no_grad()
def test_stage1_generation(
    histories: List[str],
    candidates: List[List[str]],
    targets: List[str],
    model_path: str,
    args
):
    """Test Stage 1 with text generation"""
    print(f"\n{'='*60}")
    print("Testing Stage 1 Model - Text Generation Mode")
    print(f"{'='*60}\n")
    
    # Load model
    print(f"Loading Stage 1 model from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    backbone = AutoModelForCausalLM.from_pretrained(args.base_model_name).to(device)
    model = PeftModel.from_pretrained(backbone, model_path).to(device)
    model.eval()
    
    # Initialize encoder
    enc = Stage1_Profile_Module(
        args.base_model_name, 
        args.STAGE1_NUM_VIRTUAL_TOKENS,
        device, 
        backbone, 
        tokenizer
    )
    enc.model = model
    enc.eval()
    
    # Initialize ranker
    ranker = Z2SoftProfileLLM_Joint(device, backbone, tokenizer)
    
    # Get positive indices
    pos_index = []
    for cands, tgt in zip(candidates, targets):
        try:
            pos_idx = cands.index(tgt)
        except ValueError:
            print(f"Warning: Target '{tgt}' not found in candidates")
            pos_idx = 0
        pos_index.append(pos_idx)
    
    # Initialize metrics
    k_list = args.top_k
    metric_sums = {'MRR': 0.0}
    for k in k_list:
        metric_sums[f'Hit@{k}'] = 0.0
        metric_sums[f'NDCG@{k}'] = 0.0
    
    total_samples = 0
    profile_texts = []  # Store generated profiles
    
    print(f"Evaluating with K = {k_list}")
    print(f"Generating profiles and computing scores...\n")
    
    # Process in batches
    for s in range(0, len(histories), args.batch_size):
        H = histories[s:s+args.batch_size]
        pos_idx_batch = pos_index[s:s+args.batch_size]
        cand_batch = candidates[s:s+args.batch_size]
        
        # Generate profile text for each history
        # ⚠️ IMPORTANT: Keep prompt consistent with training (Stage1_Profile_Module.encode_history)
        batch_profiles = []
        for h in H:
            messages = [
                {"role": "system", "content": STAGE1_SYSTEM_PROMPT},
                {"role": "user", "content": STAGE1_USER_PROMPT_TEMPLATE.format(history=h)}
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            
            # Generate profile
            gen = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=(args.temperature > 0)
            )
            
            new_tokens = gen[0, inputs["input_ids"].shape[1]:]
            profile_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            batch_profiles.append(profile_text)
            profile_texts.append(profile_text)
        
        # Encode profiles to get embeddings
        U_hs, U_hs_last = enc.encode_history(H)
        
        # Compute scores
        if args.LAST:
            score_mat = ranker.score_joint(H, U_hs_last, cand_batch)
        else:
            score_mat = ranker.score_joint(H, U_hs, cand_batch)
        
        # Calculate metrics for each sample
        for i in range(len(H)):
            scores = score_mat[i].cpu().numpy()
            pos_idx = pos_idx_batch[i]
            
            sample_metrics = calculate_metrics(scores, pos_idx, k_list)
            
            for key, value in sample_metrics.items():
                metric_sums[key] += value
            
            total_samples += 1
        
        if (s // args.batch_size + 1) % 10 == 0:
            print(f"Processed {total_samples}/{len(histories)} samples...")
    
    # Print results
    print(f"\n{'='*60}")
    print(f"Stage 1 Test Results (Total samples: {total_samples})")
    print(f"{'='*60}")
    print(f"MRR: {metric_sums['MRR']/total_samples:.4f}")
    
    for k in k_list:
        print(f"\n--- Top-{k} Metrics ---")
        print(f"Hit@{k}:   {metric_sums[f'Hit@{k}']/total_samples:.4f}")
        print(f"NDCG@{k}:  {metric_sums[f'NDCG@{k}']/total_samples:.4f}")
    
    # Save some example profiles
    if args.save_examples:
        print(f"\n{'='*60}")
        print("Example Generated Profiles:")
        print(f"{'='*60}\n")
        for i in range(min(3, len(profile_texts))):
            print(f"Example {i+1}:")
            print(f"History: {histories[i][:100]}...")
            print(f"Profile: {profile_texts[i][:200]}...")
            print()
    
    results = {key: value/total_samples for key, value in metric_sums.items()}
    return results


@torch.no_grad()
def test_stage2_generation(
    histories: List[str],
    candidates: List[List[str]],
    targets: List[str],
    stage1_path: str,
    stage2_path: str,
    args
):
    """Test Stage 2 with text generation"""
    print(f"\n{'='*60}")
    print("Testing Stage 2 Model - Text Generation Mode")
    print(f"{'='*60}\n")
    
    # Load models
    print(f"Loading Stage 1 model from: {stage1_path}")
    print(f"Loading Stage 2 model from: {stage2_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    backbone = AutoModelForCausalLM.from_pretrained(args.base_model_name).to(device)
    
    # Load Stage 1 (frozen)
    model_1 = PeftModel.from_pretrained(backbone, stage1_path).to(device)
    model_1.eval()
    
    # Load Stage 2
    model_2 = PeftModel.from_pretrained(backbone, stage2_path).to(device)
    model_2.eval()
    
    # Initialize encoder
    enc = Stage2_Profile_Module(
        args.base_model_name,
        args.STAGE2_NUM_VIRTUAL_TOKENS,
        device,
        backbone,
        tokenizer
    )
    enc.model = model_2
    enc.eval()
    
    # Initialize ranker
    ranker = Z2SoftProfileLLM_Joint(device, backbone, tokenizer)
    
    # Get positive indices
    pos_index = []
    for cands, tgt in zip(candidates, targets):
        try:
            pos_idx = cands.index(tgt)
        except ValueError:
            print(f"Warning: Target '{tgt}' not found in candidates")
            pos_idx = 0
        pos_index.append(pos_idx)
    
    # Initialize metrics
    k_list = args.top_k
    metric_sums = {'MRR': 0.0}
    for k in k_list:
        metric_sums[f'Hit@{k}'] = 0.0
        metric_sums[f'NDCG@{k}'] = 0.0
    
    total_samples = 0
    profile_texts = []
    
    print(f"Evaluating with K = {k_list}")
    print(f"Generating refined profiles and computing scores...\n")
    
    # Process in batches
    for s in range(0, len(histories), args.batch_size):
        H = histories[s:s+args.batch_size]
        pos_idx_batch = pos_index[s:s+args.batch_size]
        cand_batch = candidates[s:s+args.batch_size]
        
        # Generate refined profiles
        # ⚠️ IMPORTANT: Keep prompts consistent with training (Stage2_Profile_Module.encode_profile)
        batch_profiles = []
        for h in H:
            # Step 1: Generate profile with Stage 1 (same as Stage2_Profile_Module.encode_profile)
            messages_1 = [
                {"role": "system", "content": STAGE1_SYSTEM_PROMPT},
                {"role": "user", "content": STAGE1_USER_PROMPT_TEMPLATE.format(history=h)}
            ]
            prompt_1 = tokenizer.apply_chat_template(messages_1, tokenize=False, add_generation_prompt=True)
            inputs_1 = tokenizer(prompt_1, return_tensors="pt").to(device)
            
            gen_1 = model_1.generate(
                **inputs_1,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=(args.temperature > 0)
            )
            
            new_tokens_1 = gen_1[0, inputs_1["input_ids"].shape[1]:]
            profile_1 = tokenizer.decode(new_tokens_1, skip_special_tokens=True).strip()
            
            # Step 2: Refine with Stage 2 (matches commented-out section in Models.py encode_profile)
            messages_2 = [
                {"role": "system", "content": STAGE2_REFINE_SYSTEM_PROMPT},
                {"role": "user", "content": STAGE2_REFINE_USER_PROMPT_TEMPLATE.format(history=h, profile=profile_1.strip())}
            ]
            prompt_2 = tokenizer.apply_chat_template(messages_2, tokenize=False, add_generation_prompt=True)
            inputs_2 = tokenizer(prompt_2, return_tensors="pt").to(device)
            
            gen_2 = model_2.generate(
                **inputs_2,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=(args.temperature > 0)
            )
            
            new_tokens_2 = gen_2[0, inputs_2["input_ids"].shape[1]:]
            profile_2 = tokenizer.decode(new_tokens_2, skip_special_tokens=True).strip()
            
            batch_profiles.append(profile_2)
            profile_texts.append(profile_2)
        
        # Encode profiles with reference
        U_hs, U_hs_ref, U_hs_last, U_hs_last_ref = enc.encode_profile(H, Model_1=model_1)
        
        # Compute scores
        if args.LAST:
            score_mat = ranker.score_joint(H, U_hs_last, cand_batch)
        else:
            score_mat = ranker.score_joint(H, U_hs, cand_batch)
        
        # Calculate metrics
        for i in range(len(H)):
            scores = score_mat[i].cpu().numpy()
            pos_idx = pos_idx_batch[i]
            
            sample_metrics = calculate_metrics(scores, pos_idx, k_list)
            
            for key, value in sample_metrics.items():
                metric_sums[key] += value
            
            total_samples += 1
        
        if (s // args.batch_size + 1) % 10 == 0:
            print(f"Processed {total_samples}/{len(histories)} samples...")
    
    # Print results
    print(f"\n{'='*60}")
    print(f"Stage 2 Test Results (Total samples: {total_samples})")
    print(f"{'='*60}")
    print(f"MRR: {metric_sums['MRR']/total_samples:.4f}")
    
    for k in k_list:
        print(f"\n--- Top-{k} Metrics ---")
        print(f"Hit@{k}:   {metric_sums[f'Hit@{k}']/total_samples:.4f}")
        print(f"NDCG@{k}:  {metric_sums[f'NDCG@{k}']/total_samples:.4f}")
    
    # Save examples
    if args.save_examples:
        print(f"\n{'='*60}")
        print("Example Refined Profiles:")
        print(f"{'='*60}\n")
        for i in range(min(3, len(profile_texts))):
            print(f"Example {i+1}:")
            print(f"History: {histories[i][:100]}...")
            print(f"Refined Profile: {profile_texts[i][:200]}...")
            print()
    
    results = {key: value/total_samples for key, value in metric_sums.items()}
    return results


def main():
    parser = ArgumentParser()
    parser.add_argument("--device_index", type=int, default=6)
    parser.add_argument("--DATASET", type=str, default="steam")
    parser.add_argument("--STAGE1_NUM_VIRTUAL_TOKENS", type=int, default=20)
    parser.add_argument("--STAGE2_NUM_VIRTUAL_TOKENS", type=int, default=20)
    parser.add_argument("--Backbone_No_Refine", action="store_true", default=True, help="Enable Stage 1 (default is False)") 
    parser.add_argument("--Backbone_Refine", action="store_true", default=True, help="Enable Stage 1 (default is False)") 
    parser.add_argument("--STAGE1_ENABLE", action="store_true", default=True, help="Enable Stage 1 (default is False)") 
    parser.add_argument("--STAGE2_ENABLE", action="store_true", default=True, help="Enable Stage 1 (default is False)")  
    parser.add_argument("--base_model_name", type=str, default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--LAST", action="store_true", default=True)
    parser.add_argument("--top_k", type=int, nargs='+', default=[5, 10, 20])
    
    # Generation parameters
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--save_examples", action="store_true", default=True)
    
    args = parser.parse_args()
    
    # Load test data
    results_dir = f'./llm_results/{args.DATASET}/'
    input_prompts = load_data_from_json(results_dir + 'test_history10_candidate20_shuffle_sample_all.json')
    
    _, test_H = split_data_his(input_prompts, 'prompt')
    _, test_C_ori = split_data(input_prompts, 'prompt')
    test_C = [parse_candidates(s) for s in test_C_ori]
    _, test_T_ori = split_data(input_prompts, 'target')
    test_T = [s.encode("unicode_escape").decode("utf-8") for s in test_T_ori]
    
    # Model paths
    stage1_save_dir = f"./ckpt/{args.DATASET}/profile_adapter_stage1_token_{args.STAGE1_NUM_VIRTUAL_TOKENS}_{args.STAGE2_NUM_VIRTUAL_TOKENS}_last_{args.LAST}"
    stage2_save_dir = f"./ckpt/{args.DATASET}/profile_adapter_stage2_token_{args.STAGE1_NUM_VIRTUAL_TOKENS}_{args.STAGE2_NUM_VIRTUAL_TOKENS}_last_{args.LAST}"
    
    # Run test
    if args.TEST_STAGE == 1:
        results = test_stage1_generation(test_H, test_C, test_T, stage1_save_dir, args)
    elif args.TEST_STAGE == 2:
        results = test_stage2_generation(test_H, test_C, test_T, stage1_save_dir, stage2_save_dir, args)
    else:
        raise ValueError("TEST_STAGE must be 1 or 2")
    
    print(f"\n{'='*60}")
    print("Testing Complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    fire.Fire(main)
import os, sys, argparse
def _bootstrap_visible_device():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--device_index", type=int, default=6)  
    ns, _ = p.parse_known_args(sys.argv[1:])

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(ns.device_index)  

_bootstrap_visible_device()
import fire
from argparse import ArgumentParser
from Models import *
from Trainers import *
import numpy as np
from peft import PeftModel

torch.cuda.set_device(0) 
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def main():
    parser = ArgumentParser() 
    parser.add_argument("--device_index", type=int, default=3)
    parser.add_argument("--DATASET", type=str, default="steam")    
    parser.add_argument("--STAGE1_NUM_VIRTUAL_TOKENS", type=int, default=20)    
    parser.add_argument("--STAGE2_NUM_VIRTUAL_TOKENS", type=int, default=20)    
    
    parser.add_argument("--BASE_MODEL_NO_PROFILE", action="store_true", default=False, help="Enable baseline 1 (default is False)") 
    parser.add_argument("--BASE_MODEL_PROFILE", action="store_true", default=False, help="Enable baseline 2 (default is False)") 
    parser.add_argument("--BASE_MODEL_PROFILE_REFINE", action="store_true", default=False, help="Enable baseline 3 (default is False)") 
    parser.add_argument("--TRAINED_MODEL_PROFILE", action="store_true", default=True, help="Enable our model 1(default is False)") 
    parser.add_argument("--TRAINED_MODEL_PROFILE_REFINE", action="store_true", default=True, help="Enable our model 1+2 (default is False)") 
        
    parser.add_argument("--TAU", type=float, default=0.2)  
    parser.add_argument("--base_model_name", type=str, default="meta-llama/Llama-3.2-1B-Instruct")        
    parser.add_argument("--batch_size", type=int, default=2)  
    parser.add_argument("--LAST", action="store_true", default=True)
    parser.add_argument("--top_k", type=int, nargs='+', default=[1,5, 10, 20], help="Top-K for evaluation metrics")
    args = parser.parse_args()

    Tokenizer = AutoTokenizer.from_pretrained(args.base_model_name)
    if Tokenizer.pad_token_id is None:
        Tokenizer.pad_token = Tokenizer.eos_token

    Backbone = AutoModelForCausalLM.from_pretrained(args.base_model_name).to(device)
    
    args.Backbone = Backbone
    args.Tokenizer = Tokenizer
    args.device = device
    
    # Load test data
    results_dir = f'./llm_results/{args.DATASET}/'
    input_prompts = load_data_from_json(results_dir+'test_history10_candidate20_shuffle_sample_all.json')
    
    _, test_H = split_data_his(input_prompts, 'prompt') 
    _, test_C_ori = split_data(input_prompts, 'prompt')
    test_C = [parse_candidates(s) for s in test_C_ori]
    _, test_T_ori= split_data(input_prompts, 'target')
    test_T = [s.encode("unicode_escape").decode("utf-8") for s in test_T_ori]
    
    # Load trained model
    if args.BASE_MODEL_NO_PROFILE:
        print("\n====== BASE_MODEL_NO_PROFILE ======\n")
        base_model_no_profile_result=BASE_MODEL_FUNC(test_H, test_C, test_T, args)
    
    if args.BASE_MODEL_PROFILE:
        print("\n====== BASE_MODEL_PROFILE ======\n")
        base_model_profile_result=BASE_MODEL_PROFILE_FUNC(test_H, test_C, test_T, args)
        
    if args.BASE_MODEL_PROFILE_REFINE:
        print("\n====== BASE_MODEL_PROFILE_REFINE ======\n")
        base_model_profile_refine_result=BASE_MODEL_PROFILE_REFINE_FUNC(test_H, test_C, test_T, args)
    
    if args.TRAINED_MODEL_PROFILE:
        print("\n====== TRAINED_MODEL_PROFILE ======\n")
        stage1_save_dir = f"./ckpt/{args.DATASET}/profile_adapter_stage1_token_{args.STAGE1_NUM_VIRTUAL_TOKENS}_{args.STAGE2_NUM_VIRTUAL_TOKENS}_last_{args.LAST}"
        trained_model_profile_result=TRAINED_MODEL_PROFILE_FUNC(test_H, test_C, test_T, stage1_save_dir, args)
        
    if args.TRAINED_MODEL_PROFILE_REFINE:
        print("\n====== TRAINED_MODEL_PROFILE_REFINE ======\n")
        stage1_save_dir = f"./ckpt/{args.DATASET}/profile_adapter_stage1_token_{args.STAGE1_NUM_VIRTUAL_TOKENS}_{args.STAGE2_NUM_VIRTUAL_TOKENS}_last_{args.LAST}"
        stage2_save_dir = f"./ckpt/{args.DATASET}/profile_adapter_stage2_token_{args.STAGE1_NUM_VIRTUAL_TOKENS}_{args.STAGE2_NUM_VIRTUAL_TOKENS}_last_{args.LAST}"
        trained_model_profile_refine_result=TRAINED_MODEL_PROFILE_REFINE_FUNC(test_H, test_C, test_T, stage1_save_dir, stage2_save_dir, args)


def calculate_metrics(scores, pos_idx, k_list):
    """
    Calculate ranking metrics at different K values
    
    Args:
        scores: [num_candidates] score array
        pos_idx: int, index of positive item
        k_list: list of K values, e.g., [5, 10, 20]
    
    Returns:
        dict with metrics for each K
    """
    # Get ranking (descending order)
    sorted_indices = np.argsort(-scores)
    rank = np.where(sorted_indices == pos_idx)[0][0] + 1  # 1-based rank
    
    metrics = {}
    
    # MRR (Mean Reciprocal Rank) - same for all K
    metrics['MRR'] = 1.0 / rank
    
    for k in k_list:
        # Hit@K (Accuracy@K): whether positive item is in top-K
        metrics[f'Hit@{k}'] = 1.0 if rank <= k else 0.0
        
        # Recall@K: for single positive item, same as Hit@K
        metrics[f'Recall@{k}'] = 1.0 if rank <= k else 0.0
        
        # NDCG@K (Normalized Discounted Cumulative Gain)
        if rank <= k:
            # DCG: 1 / log2(rank + 1)
            dcg = 1.0 / np.log2(rank + 1)
            # IDCG: ideal DCG (positive item at rank 1)
            idcg = 1.0 / np.log2(2)  # log2(1+1) = log2(2) = 1
            metrics[f'NDCG@{k}'] = dcg / idcg
        else:
            metrics[f'NDCG@{k}'] = 0.0
        
        # Precision@K: for single positive item
        metrics[f'Precision@{k}'] = 1.0 / k if rank <= k else 0.0
    
    return metrics


def BASE_MODEL_PROFILE_FUNC(histories, candidates, targets, args):
    model = args.Backbone
    model.eval()
    
    ranker = Z2SoftProfileLLM_Joint(args.device, args.Backbone, args.Tokenizer)
    
    # Compute positive indices
    pos_index = []
    for cands, tgt in zip(candidates, targets):
        try:
            pos_idx = cands.index(tgt)
        except ValueError:
            print(f"Warning: Target '{tgt}' not found in candidates")
            pos_idx = 0  # Default to first candidate
        pos_index.append(pos_idx)
    
    # Initialize metric accumulators
    k_list = args.top_k
    metric_sums = {
        'MRR': 0.0,
    }
    for k in k_list:
        metric_sums[f'Hit@{k}'] = 0.0
        metric_sums[f'Recall@{k}'] = 0.0
        metric_sums[f'NDCG@{k}'] = 0.0
        metric_sums[f'Precision@{k}'] = 0.0
    
    total_samples = 0

    print(f"Evaluating with K = {k_list}")
    
    with torch.no_grad():
        for s in range(0, len(histories), args.batch_size):
            H = histories[s:s+args.batch_size]
            pos_idx_batch = torch.tensor(pos_index[s:s+args.batch_size], dtype=torch.long).to(args.device)
            cand_batch = candidates[s:s+args.batch_size]
            
            # Encode history
            outs_model_base= []
            for h in H:
                #profile_generating
                messages = [
                    {"role": "system", "content": "You are a user profile generator."},
                    {"role": "user", "content": h + "From the user history interaction list above, give us your guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."}
                ]
                prompt = args.Tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                
                inputs = args.Tokenizer(prompt, return_tensors="pt").to(model.device)
                
                # Backbone_profile_generating
                gen = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    temperature=0.001,
                    top_p=0.001,
                    eos_token_id=args.Tokenizer.eos_token_id,
                )

                new_tokens = gen[0, inputs["input_ids"].shape[1]:]
                text_model_base = args.Tokenizer.decode(new_tokens, skip_special_tokens=True).strip()          
                outs_model_base.append(text_model_base)      
            
            # Compute scores
            score_mat = ranker.score_joint_text_profile(H, outs_model_base, cand_batch)

            
            # Compute metrics for each sample in batch
            for i in range(len(H)):
                scores = score_mat[i].cpu().numpy()
                pos_idx = pos_idx_batch[i].cpu().item()
                
                sample_metrics = calculate_metrics(scores, pos_idx, k_list)
                
                # Accumulate metrics
                for key, value in sample_metrics.items():
                    metric_sums[key] += value
                
                total_samples += 1
            
            if s % 100 == 0:
                print(f"Processed {s}/{len(histories)} samples...")
    
    # Print results
    print(f"\n{'='*60}")
    print(f"Test Results (Total samples: {total_samples})")
    print(f"{'='*60}")
    print(f"MRR: {metric_sums['MRR']/total_samples:.4f}")
    
    for k in k_list:
        print(f"\n--- Top-{k} Metrics ---")
        print(f"Hit@{k}:      {metric_sums[f'Hit@{k}']/total_samples:.4f}")
        print(f"Recall@{k}:   {metric_sums[f'Recall@{k}']/total_samples:.4f}")
        print(f"NDCG@{k}:     {metric_sums[f'NDCG@{k}']/total_samples:.4f}")
        print(f"Precision@{k}: {metric_sums[f'Precision@{k}']/total_samples:.4f}")
    
    # Return dict of results
    results = {key: value/total_samples for key, value in metric_sums.items()}
    return results


def TRAINED_MODEL_PROFILE_FUNC(histories, candidates, targets, stage1_path, args):
    # Load Stage 1 model
    print(f"Loading Stage 1 model from {stage1_path}")
    model = PeftModel.from_pretrained(args.Backbone, stage1_path).to(args.device)
    model.eval()
    
    # Initialize encoder and ranker
    enc = Stage1_Profile_Module(args.base_model_name, args.STAGE1_NUM_VIRTUAL_TOKENS,args.device, args.Backbone, args.Tokenizer)
    enc.model = model
    enc.eval()
    
    ranker = Z2SoftProfileLLM_Joint(args.device, args.Backbone, args.Tokenizer)
    
    # Compute positive indices
    pos_index = []
    for cands, tgt in zip(candidates, targets):
        try:
            pos_idx = cands.index(tgt)
        except ValueError:
            print(f"Warning: Target '{tgt}' not found in candidates")
            pos_idx = 0
        pos_index.append(pos_idx)
    
    # Initialize metric accumulators
    k_list = args.top_k
    metric_sums = {
        'MRR': 0.0,
    }
    for k in k_list:
        metric_sums[f'Hit@{k}'] = 0.0
        metric_sums[f'Recall@{k}'] = 0.0
        metric_sums[f'NDCG@{k}'] = 0.0
        metric_sums[f'Precision@{k}'] = 0.0
    
    total_samples = 0
    print(f"Evaluating with K = {k_list}")
    
    with torch.no_grad():
        for s in range(0, len(histories), args.batch_size):
            H = histories[s:s+args.batch_size]
            pos_idx_batch = torch.tensor(pos_index[s:s+args.batch_size], dtype=torch.long).to(args.device)
            cand_batch = candidates[s:s+args.batch_size]
            
            # Encode profile with reference
            U_hs, U_hs_last = enc.encode_history(H)
            
            # Compute scores
            if args.LAST:
                score_mat = ranker.score_joint(H, U_hs_last, cand_batch)
            else:
                score_mat = ranker.score_joint(H, U_hs, cand_batch)
            
            # Compute metrics for each sample in batch
            for i in range(len(H)):
                scores = score_mat[i].cpu().numpy()
                pos_idx = pos_idx_batch[i].cpu().item()
                
                sample_metrics = calculate_metrics(scores, pos_idx, k_list)
                
                # Accumulate metrics
                for key, value in sample_metrics.items():
                    metric_sums[key] += value
                
                total_samples += 1
            
            if s % 100 == 0:
                print(f"Processed {s}/{len(histories)} samples...")
    
    # Print results
    print(f"\n{'='*60}")
    print(f"Test Results (Total samples: {total_samples})")
    print(f"{'='*60}")
    print(f"MRR: {metric_sums['MRR']/total_samples:.4f}")
    
    for k in k_list:
        print(f"\n--- Top-{k} Metrics ---")
        print(f"Hit@{k}:      {metric_sums[f'Hit@{k}']/total_samples:.4f}")
        print(f"Recall@{k}:   {metric_sums[f'Recall@{k}']/total_samples:.4f}")
        print(f"NDCG@{k}:     {metric_sums[f'NDCG@{k}']/total_samples:.4f}")
        print(f"Precision@{k}: {metric_sums[f'Precision@{k}']/total_samples:.4f}")
    
    # Return dict of results
    results = {key: value/total_samples for key, value in metric_sums.items()}
    return results


def TRAINED_MODEL_PROFILE_REFINE_FUNC(histories, candidates, targets, stage1_path, stage2_path, args):
    # Load Stage 1 model (frozen)
    print(f"Loading Stage 1 model from {stage1_path}")
    Model_1 = PeftModel.from_pretrained(args.Backbone, stage1_path).to(args.device)
    Model_1.eval()
    
    # Load Stage 2 model
    print(f"Loading Stage 2 model from {stage2_path}")
    model = PeftModel.from_pretrained(args.Backbone, stage2_path).to(args.device)
    model.eval()
    
    # Initialize encoder and ranker
    enc = Stage2_Profile_Module(args.base_model_name, args.STAGE2_NUM_VIRTUAL_TOKENS,
                                  args.device, args.Backbone, args.Tokenizer)
    enc.model = model
    enc.eval()
    
    ranker = Z2SoftProfileLLM_Joint(args.device, args.Backbone, args.Tokenizer)
    
    # Compute positive indices
    pos_index = []
    for cands, tgt in zip(candidates, targets):
        try:
            pos_idx = cands.index(tgt)
        except ValueError:
            print(f"Warning: Target '{tgt}' not found in candidates")
            pos_idx = 0
        pos_index.append(pos_idx)
    
    # Initialize metric accumulators
    k_list = args.top_k
    metric_sums = {
        'MRR': 0.0,
    }
    for k in k_list:
        metric_sums[f'Hit@{k}'] = 0.0
        metric_sums[f'Recall@{k}'] = 0.0
        metric_sums[f'NDCG@{k}'] = 0.0
        metric_sums[f'Precision@{k}'] = 0.0
    
    total_samples = 0
    print(f"Evaluating with K = {k_list}")
    
    with torch.no_grad():
        for s in range(0, len(histories), args.batch_size):
            H = histories[s:s+args.batch_size]
            pos_idx_batch = torch.tensor(pos_index[s:s+args.batch_size], dtype=torch.long).to(args.device)
            cand_batch = candidates[s:s+args.batch_size]
            
            # Encode profile with reference
            U_hs, U_hs_ref, U_hs_last, U_hs_last_ref = enc.encode_profile(H, Model_1=Model_1)
            
            # Compute scores
            if args.LAST:
                score_mat = ranker.score_joint(H, U_hs_last, cand_batch)
            else:
                score_mat = ranker.score_joint(H, U_hs, cand_batch)
            
            # Compute metrics for each sample in batch
            for i in range(len(H)):
                scores = score_mat[i].cpu().numpy()
                pos_idx = pos_idx_batch[i].cpu().item()
                
                sample_metrics = calculate_metrics(scores, pos_idx, k_list)
                
                # Accumulate metrics
                for key, value in sample_metrics.items():
                    metric_sums[key] += value
                
                total_samples += 1
            
            if s % 100 == 0:
                print(f"Processed {s}/{len(histories)} samples...")
    
    # Print results
    print(f"\n{'='*60}")
    print(f"Test Results (Total samples: {total_samples})")
    print(f"{'='*60}")
    print(f"MRR: {metric_sums['MRR']/total_samples:.4f}")
    
    for k in k_list:
        print(f"\n--- Top-{k} Metrics ---")
        print(f"Hit@{k}:      {metric_sums[f'Hit@{k}']/total_samples:.4f}")
        print(f"Recall@{k}:   {metric_sums[f'Recall@{k}']/total_samples:.4f}")
        print(f"NDCG@{k}:     {metric_sums[f'NDCG@{k}']/total_samples:.4f}")
        print(f"Precision@{k}: {metric_sums[f'Precision@{k}']/total_samples:.4f}")
    
    # Return dict of results
    results = {key: value/total_samples for key, value in metric_sums.items()}
    return results

def BASE_MODEL_PROFILE_REFINE_FUNC(histories, candidates, targets, args):
    model = args.Backbone
    model.eval()
    
    ranker = Z2SoftProfileLLM_Joint(args.device, args.Backbone, args.Tokenizer)
    
    # Compute positive indices
    pos_index = []
    for cands, tgt in zip(candidates, targets):
        try:
            pos_idx = cands.index(tgt)
        except ValueError:
            print(f"Warning: Target '{tgt}' not found in candidates")
            pos_idx = 0
        pos_index.append(pos_idx)
    
    # Initialize metric accumulators
    k_list = args.top_k
    metric_sums = {
        'MRR': 0.0,
    }
    for k in k_list:
        metric_sums[f'Hit@{k}'] = 0.0
        metric_sums[f'Recall@{k}'] = 0.0
        metric_sums[f'NDCG@{k}'] = 0.0
        metric_sums[f'Precision@{k}'] = 0.0
    
    total_samples = 0
    
    print(f"Evaluating with K = {k_list}")
    
    with torch.no_grad():
        for s in range(0, len(histories), args.batch_size):
            H = histories[s:s+args.batch_size]
            pos_idx_batch = torch.tensor(pos_index[s:s+args.batch_size], dtype=torch.long).to(args.device)
            cand_batch = candidates[s:s+args.batch_size]
            outs_model_base= []
            for h in H:
                #profile_generating
                messages = [
                    {"role": "system", "content": "You are a user profile generator."},
                    {"role": "user", "content": h + "From the user history interaction list above, give us your guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."}
                ]
                prompt = args.Tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                
                inputs = args.Tokenizer(prompt, return_tensors="pt").to(model.device)
                
                # Backbone_profile_generating
                gen = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    temperature=0.001,
                    top_p=0.001,
                    eos_token_id=args.Tokenizer.eos_token_id,
                )

                new_tokens = gen[0, inputs["input_ids"].shape[1]:]
                text_model_base = args.Tokenizer.decode(new_tokens, skip_special_tokens=True).strip()          
                
                messages = [
                    {"role": "system", "content": "You are a user profile refiner."},
                    {"role": "user", "content": h +text_model_base+ "Refine the guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."}
                ]
                prompt = args.Tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = args.Tokenizer(prompt, return_tensors="pt").to(model.device)
                
                gen = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    temperature=0.001,
                    top_p=0.001,
                    eos_token_id=args.Tokenizer.eos_token_id,
                )

                new_tokens = gen[0, inputs["input_ids"].shape[1]:]
                text_model_base = args.Tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                outs_model_base.append(text_model_base)      
           
            
            # Compute scores
            score_mat = ranker.score_joint_text_profile(H, outs_model_base, cand_batch)

            # Compute metrics for each sample in batch
            for i in range(len(H)):
                scores = score_mat[i].cpu().numpy()
                pos_idx = pos_idx_batch[i].cpu().item()
                
                sample_metrics = calculate_metrics(scores, pos_idx, k_list)
                
                # Accumulate metrics
                for key, value in sample_metrics.items():
                    metric_sums[key] += value
                
                total_samples += 1
            
            if s % 100 == 0:
                print(f"Processed {s}/{len(histories)} samples...")
    
    # Print results
    print(f"\n{'='*60}")
    print(f"Test Results (Total samples: {total_samples})")
    print(f"{'='*60}")
    print(f"MRR: {metric_sums['MRR']/total_samples:.4f}")
    
    for k in k_list:
        print(f"\n--- Top-{k} Metrics ---")
        print(f"Hit@{k}:      {metric_sums[f'Hit@{k}']/total_samples:.4f}")
        print(f"Recall@{k}:   {metric_sums[f'Recall@{k}']/total_samples:.4f}")
        print(f"NDCG@{k}:     {metric_sums[f'NDCG@{k}']/total_samples:.4f}")
        print(f"Precision@{k}: {metric_sums[f'Precision@{k}']/total_samples:.4f}")
    
    # Return dict of results
    results = {key: value/total_samples for key, value in metric_sums.items()}
    return results



def BASE_MODEL_FUNC(histories, candidates, targets, args):
    model = args.Backbone
    model.eval()
    
    ranker = Z2SoftProfileLLM_Joint(args.device, args.Backbone, args.Tokenizer)
    
    # Compute positive indices
    pos_index = []
    for cands, tgt in zip(candidates, targets):
        try:
            pos_idx = cands.index(tgt)
        except ValueError:
            print(f"Warning: Target '{tgt}' not found in candidates")
            pos_idx = 0
        pos_index.append(pos_idx)
    
    # Initialize metric accumulators
    k_list = args.top_k
    metric_sums = {
        'MRR': 0.0,
    }
    for k in k_list:
        metric_sums[f'Hit@{k}'] = 0.0
        metric_sums[f'Recall@{k}'] = 0.0
        metric_sums[f'NDCG@{k}'] = 0.0
        metric_sums[f'Precision@{k}'] = 0.0
    
    total_samples = 0
    
    print(f"Evaluating with K = {k_list}")
    
    with torch.no_grad():
        for s in range(0, len(histories), args.batch_size):
            H = histories[s:s+args.batch_size]
            pos_idx_batch = torch.tensor(pos_index[s:s+args.batch_size], dtype=torch.long).to(args.device)
            cand_batch = candidates[s:s+args.batch_size]

            # Compute scores
            score_mat = ranker.score_joint_text(H, cand_batch)
            
            # Compute metrics for each sample in batch
            for i in range(len(H)):
                scores = score_mat[i].cpu().numpy()
                pos_idx = pos_idx_batch[i].cpu().item()
                
                sample_metrics = calculate_metrics(scores, pos_idx, k_list)
                
                # Accumulate metrics
                for key, value in sample_metrics.items():
                    metric_sums[key] += value
                
                total_samples += 1
            
            if s % 100 == 0:
                print(f"Processed {s}/{len(histories)} samples...")
    
    # Print results
    print(f"\n{'='*60}")
    print(f"Test Results (Total samples: {total_samples})")
    print(f"{'='*60}")
    print(f"MRR: {metric_sums['MRR']/total_samples:.4f}")
    
    for k in k_list:
        print(f"\n--- Top-{k} Metrics ---")
        print(f"Hit@{k}:      {metric_sums[f'Hit@{k}']/total_samples:.4f}")
        print(f"Recall@{k}:   {metric_sums[f'Recall@{k}']/total_samples:.4f}")
        print(f"NDCG@{k}:     {metric_sums[f'NDCG@{k}']/total_samples:.4f}")
        print(f"Precision@{k}: {metric_sums[f'Precision@{k}']/total_samples:.4f}")
    
    # Return dict of results
    results = {key: value/total_samples for key, value in metric_sums.items()}
    return results


if __name__ == "__main__":
    fire.Fire(main)
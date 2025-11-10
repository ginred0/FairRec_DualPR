import os, sys, argparse
def _bootstrap_visible_device():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--device_index", type=int, default=6)  
    ns, _ = p.parse_known_args(sys.argv[1:])

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(ns.device_index)  
    
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to {seed}")
    
_bootstrap_visible_device()
import fire
from argparse import ArgumentParser
from Models import *
from Trainers import *
import numpy as np
from peft import PeftModel
from collections import defaultdict
import pickle

torch.cuda.set_device(0) 
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")



def calculate_user_level_fairness(baseline_results, method_results, method_name, k_list):
    num_users = len(baseline_results[0])
    num_iters = len(baseline_results)
    
    print(f"\n{'='*70}")
    print(f"User-Level Fairness Analysis: {method_name} vs Baseline")
    print(f"Total Users: {num_users}, Total Iterations: {num_iters}")
    print(f"{'='*70}")
    
    baseline_avg = defaultdict(lambda: defaultdict(float))
    method_avg = defaultdict(lambda: defaultdict(float))
    
    for iter_idx in range(num_iters):
        for user_idx in range(num_users):
            for metric_name, value in baseline_results[iter_idx][user_idx].items():
                baseline_avg[user_idx][metric_name] += value
            for metric_name, value in method_results[iter_idx][user_idx].items():
                method_avg[user_idx][metric_name] += value
    
    for user_idx in range(num_users):
        for metric_name in baseline_avg[user_idx]:
            baseline_avg[user_idx][metric_name] /= num_iters
            method_avg[user_idx][metric_name] /= num_iters
    
    fairness_results = {}
    
    for metric_name in ['MRR'] + [f'Hit@{k}' for k in k_list] + \
                       [f'NDCG@{k}' for k in k_list] + \
                       [f'Recall@{k}' for k in k_list]:
        
        improved_users = 0
        unchanged_users = 0
        degraded_users = 0
        
        performance_diffs = []
        
        for user_idx in range(num_users):
            baseline_score = baseline_avg[user_idx][metric_name]
            method_score = method_avg[user_idx][metric_name]
            
            diff = method_score - baseline_score
            performance_diffs.append(diff)
            
            if diff > 1e-6:  # 
                improved_users += 1
            elif diff < -1e-6:  # 
                degraded_users += 1
            else:  # 
                unchanged_users += 1
        
        improved_ratio = improved_users / num_users
        degraded_ratio = degraded_users / num_users
        unchanged_ratio = unchanged_users / num_users
        
        mean_diff = np.mean(performance_diffs)
        std_diff = np.std(performance_diffs)
        min_diff = np.min(performance_diffs)
        max_diff = np.max(performance_diffs)
        
        fairness_results[metric_name] = {
            'improved_users': improved_users,
            'degraded_users': degraded_users,
            'unchanged_users': unchanged_users,
            'improved_ratio': improved_ratio,
            'degraded_ratio': degraded_ratio,
            'unchanged_ratio': unchanged_ratio,
            'mean_performance_diff': mean_diff,
            'std_performance_diff': std_diff,
            'min_performance_diff': min_diff,
            'max_performance_diff': max_diff,
        }
        
        print(f"\n--- {metric_name} ---")
        print(f"  Improved Users:   {improved_users:4d} ({improved_ratio*100:6.2f}%)")
        print(f"  Degraded Users:   {degraded_users:4d} ({degraded_ratio*100:6.2f}%)")
        print(f"  Unchanged Users:  {unchanged_users:4d} ({unchanged_ratio*100:6.2f}%)")
        print(f"  Mean Diff:        {mean_diff:+.4f}")
        print(f"  Std Diff:         {std_diff:.4f}")
        print(f"  Min Diff:         {min_diff:+.4f}")
        print(f"  Max Diff:         {max_diff:+.4f}")
    
    return fairness_results


def aggregate_results_across_iterations(result_list):
    if not result_list:
        return {}
    
    num_iters = len(result_list)
    num_users = len(result_list[0])
    
    metric_sums = defaultdict(float)
    
    for iter_results in result_list:
        for user_metrics in iter_results:
            for metric_name, value in user_metrics.items():
                metric_sums[metric_name] += value
    
    total_samples = num_iters * num_users
    avg_metrics = {k: v/total_samples for k, v in metric_sums.items()}
    
    return avg_metrics

def main():
    parser = ArgumentParser() 
    parser.add_argument("--device_index", type=int, default=3)
    parser.add_argument("--DATASET", type=str, default="steam")    
    parser.add_argument("--STAGE1_NUM_VIRTUAL_TOKENS", type=int, default=20)    
    parser.add_argument("--STAGE2_NUM_VIRTUAL_TOKENS", type=int, default=20)    
    
    parser.add_argument("--BASE_MODEL_NO_PROFILE", action="store_true", default=True, help="Enable baseline 1 (default is False)") 
    parser.add_argument("--BASE_MODEL_PROFILE", action="store_true", default=True, help="Enable baseline 2 (default is False)") 
    parser.add_argument("--BASE_MODEL_PROFILE_REFINE", action="store_true", default=True, help="Enable baseline 3 (default is False)") 
    parser.add_argument("--TRAINED_MODEL_PROFILE", action="store_true", default=True, help="Enable our model 1(default is False)") 
    parser.add_argument("--TRAINED_MODEL_PROFILE_REFINE", action="store_true", default=True, help="Enable our model 1+2 (default is False)") 
        
    parser.add_argument("--TAU", type=float, default=0.2)  
    parser.add_argument("--base_model_name", type=str, default="meta-llama/Llama-3.2-1B-Instruct")        
    parser.add_argument("--batch_size", type=int, default=2)  
    parser.add_argument("--LAST", action="store_true", default=True)
    parser.add_argument("--top_k", type=int, nargs='+', default=[1,5, 10, 20], help="Top-K for evaluation metrics")
    parser.add_argument("--max_iter", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1, help="Random seed for reproducibility") # 2
    parser.add_argument("--history_len", type=int, default=5)
    args = parser.parse_args()
    set_seed(args.seed)
    Tokenizer = AutoTokenizer.from_pretrained(args.base_model_name)
    if Tokenizer.pad_token_id is None:
        Tokenizer.pad_token = Tokenizer.eos_token

    Backbone = AutoModelForCausalLM.from_pretrained(args.base_model_name).to(device)
    
    args.Backbone = Backbone
    args.Tokenizer = Tokenizer
    args.device = device
    
    # Load test data
    results_dir = f'./llm_results/{args.DATASET}/'
    input_prompts = load_data_from_json(results_dir+f'test_history{args.history_len}_candidate20_shuffle_sample_all.json')
    
    _, test_H = split_data_his(input_prompts, 'prompt') 
    _, test_C_ori = split_data(input_prompts, 'prompt')
    test_C = [parse_candidates(s) for s in test_C_ori]
    _, test_T_ori= split_data(input_prompts, 'target')
    test_T = [s.encode("unicode_escape").decode("utf-8") for s in test_T_ori]
    
    base_model_no_profile_result_list = []  # [iter][user_idx] -> metrics_dict
    base_model_profile_result_list = []
    base_model_profile_refine_result_list = []
    trained_model_profile_result_list = []
    trained_model_profile_refine_result_list = []
    
    # with open("./eva/results/base_model_results.pkl", "rb") as f:
    #     results = pickle.load(f)
    
    for current_iter in range(args.max_iter):
        print(f"\n=== Iteration {current_iter + 1}/{args.max_iter} ===")
        # Load trained model
        if args.BASE_MODEL_NO_PROFILE:
            print("\n====== BASE_MODEL_NO_PROFILE ======\n")
            base_model_no_profile_result=BASE_MODEL_FUNC(test_H, test_C, test_T, args)
            base_model_no_profile_result_list.append(base_model_no_profile_result)
            # base_model_no_profile_result_list = results["base_model_no_profile_result_list"]
        if args.BASE_MODEL_PROFILE:
            print("\n====== BASE_MODEL_PROFILE ======\n")
            base_model_profile_result=BASE_MODEL_PROFILE_FUNC(test_H, test_C, test_T, args)
            base_model_profile_result_list.append(base_model_profile_result)
            # base_model_profile_result_list = results["base_model_profile_result_list"]
        if args.BASE_MODEL_PROFILE_REFINE:
            print("\n====== BASE_MODEL_PROFILE_REFINE ======\n")
            base_model_profile_refine_result=BASE_MODEL_PROFILE_REFINE_FUNC(test_H, test_C, test_T, args)
            base_model_profile_refine_result_list.append(base_model_profile_refine_result)
            # base_model_profile_refine_result_list = results["base_model_profile_refine_result_list"]

        
    
        if args.TRAINED_MODEL_PROFILE:
            print("\n====== TRAINED_MODEL_PROFILE ======\n")
            stage1_save_dir = f"./ckpt/{args.DATASET}/{args.base_model_name}/profile_adapter_stage1_token_"+str(args.STAGE1_NUM_VIRTUAL_TOKENS)+"_"+str(args.STAGE2_NUM_VIRTUAL_TOKENS)+"_last_"+str(args.LAST)
            trained_model_profile_result=TRAINED_MODEL_PROFILE_FUNC(test_H, test_C, test_T, stage1_save_dir, args)
            trained_model_profile_result_list.append(trained_model_profile_result)
            
        if args.TRAINED_MODEL_PROFILE_REFINE:
            print("\n====== TRAINED_MODEL_PROFILE_REFINE ======\n")
            stage1_save_dir = f"./ckpt/{args.DATASET}/{args.base_model_name}/profile_adapter_stage1_token_"+str(args.STAGE1_NUM_VIRTUAL_TOKENS)+"_"+str(args.STAGE2_NUM_VIRTUAL_TOKENS)+"_last_"+str(args.LAST)
            stage2_save_dir = f"./ckpt/{args.DATASET}/{args.base_model_name}/profile_adapter_stage2_token_"+str(args.STAGE1_NUM_VIRTUAL_TOKENS)+"_"+str(args.STAGE2_NUM_VIRTUAL_TOKENS)+"_last_"+str(args.LAST)
            trained_model_profile_refine_result=TRAINED_MODEL_PROFILE_REFINE_FUNC(test_H, test_C, test_T, stage1_save_dir, stage2_save_dir, args)
            trained_model_profile_refine_result_list.append(trained_model_profile_refine_result)
    
    with open(f"./eva/results/{args.DATASET}/{args.base_model_name}/trained_model_results.pkl", "wb") as f:
        pickle.dump({
            "base_model_no_profile_result_list":base_model_no_profile_result_list,
            "base_model_profile_result_list":base_model_profile_result_list,
            "base_model_profile_refine_result_list":base_model_profile_refine_result_list,
            "trained_model_profile_result_list": trained_model_profile_result_list,
            "trained_model_profile_refine_result_list": trained_model_profile_refine_result_list
        }, f)
                
    print("\n" + "="*70)
    print("FAIRNESS ANALYSIS")
    print("="*70)
    
    # if base_model_no_profile_result_list:
    #     baseline_avg = aggregate_results_across_iterations(base_model_no_profile_result_list)
    #     print("\n--- Baseline (BASE_MODEL_NO_PROFILE) Average Performance ---")
    #     print(f"MRR: {baseline_avg['MRR']:.4f}")
    #     for k in args.top_k:
    #         print(f"Hit@{k}: {baseline_avg[f'Hit@{k}']:.4f}, "
    #               f"NDCG@{k}: {baseline_avg[f'NDCG@{k}']:.4f}, "
    #               f"Recall@{k}: {baseline_avg[f'Recall@{k}']:.4f}")
            
    if base_model_profile_result_list:
        fairness_bp = calculate_user_level_fairness(
            base_model_no_profile_result_list,
            base_model_profile_result_list,
            "BASE_MODEL_PROFILE",
            args.top_k
        )
    
    if base_model_profile_refine_result_list:
        fairness_bpr = calculate_user_level_fairness(
            base_model_no_profile_result_list,
            base_model_profile_refine_result_list,
            "BASE_MODEL_PROFILE_REFINE",
            args.top_k
        )        
            
    if trained_model_profile_result_list:
        fairness_tmp = calculate_user_level_fairness(
            base_model_no_profile_result_list,
            trained_model_profile_result_list,
            "TRAINED_MODEL_PROFILE",
            args.top_k
        )
    
    if trained_model_profile_refine_result_list:
        fairness_tmpr = calculate_user_level_fairness(
            base_model_no_profile_result_list,
            trained_model_profile_refine_result_list,
            "TRAINED_MODEL_PROFILE_REFINE",
            args.top_k
        )
    
    methods = []
    if base_model_profile_result_list:
        methods.append(("BASE_MODEL_PROFILE", fairness_bp))
    if base_model_profile_refine_result_list:
        methods.append(("BASE_MODEL_PROFILE_REFINE", fairness_bpr))
    if trained_model_profile_result_list:
        methods.append(("TRAINED_MODEL_PROFILE", fairness_tmp))
    if trained_model_profile_refine_result_list:
        methods.append(("TRAINED_MODEL_PROFILE_REFINE", fairness_tmpr))
    
    for metric in ['MRR'] + [f'Hit@{k}' for k in args.top_k]+ [f'NDCG@{k}' for k in args.top_k]:
        print(f"\n{metric}:")
        for method_name, fairness_dict in methods:
            degraded_ratio = fairness_dict[metric]['degraded_ratio']
            print(f"  {method_name:30s}: "
                  f"Degraded={degraded_ratio*100:5.2f}%")
            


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
    user_results = []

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
                user_results.append(sample_metrics)
            
    return user_results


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
    user_results = []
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
                user_results.append(sample_metrics)
    
    return user_results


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
    user_results = []
    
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
                user_results.append(sample_metrics)
    
    return user_results 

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
    user_results = []
    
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
                user_results.append(sample_metrics)
    
    return user_results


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
    user_results = [] 
    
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
                user_results.append(sample_metrics)
    return user_results


if __name__ == "__main__":
    fire.Fire(main)
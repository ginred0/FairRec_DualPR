import os, sys, argparse
def _bootstrap_visible_device():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--device_index", type=int, default=7)  
    ns, _ = p.parse_known_args(sys.argv[1:])

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(ns.device_index)  

_bootstrap_visible_device()
import fire
from argparse import ArgumentParser
from Models import *
from Trainers import *
import random
import numpy as np

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to {seed}")
    
torch.cuda.set_device(0) 
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

if __name__ == '__main__':
    parser = ArgumentParser() 
    parser.add_argument("--device_index", type=int, default=3)
    parser.add_argument("--DATASET", type=str, default="game")    
    parser.add_argument("--STAGE1_NUM_VIRTUAL_TOKENS", type=int, default=20)    
    parser.add_argument("--STAGE2_NUM_VIRTUAL_TOKENS", type=int, default=20)    
    parser.add_argument("--STAGE1_ENABLE", action="store_true", default=True, help="Enable Stage 1 (default is False)") 
    parser.add_argument("--STAGE2_ENABLE", action="store_true", default=True, help="Enable Stage 2 (default is False)")     
    parser.add_argument("--TAU", type=float, default=1)  
    parser.add_argument("--base_model_name", type=str, default="microsoft/Phi-4-mini-instruct")        #meta-llama/Llama-3.2-1B-Instruct,meta-llama/Llama-3.1-8B-Instruct, Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-7B-Instruct,microsoft/Phi-4-mini-instruct
    parser.add_argument("--batch_size_stage1", type=int, default=2)
    parser.add_argument("--batch_size_stage2", type=int, default=2)    
    parser.add_argument("--epochs", type=int, default=5) 
    parser.add_argument("--lr_peft_stage1", type=float, default=1e-2) 
    parser.add_argument("--lr_peft_stage2", type=float, default=1e-2) 
    parser.add_argument("--AT_EPSILON", type=float, default=1) 
    parser.add_argument("--AT_EMB_NAMES", type=str, default="prompt_encoder") #"embed_tokens,layer.0"
    # parser.add_argument("--AT_EMB_NAMES", type=str, default="lora",
    #                     help="""Target modules for adversarial training.
    #                     Options:
    #                     - "lora": All LoRA layers (recommended)
    #                     - "lora_A,lora_B": LoRA weight matrices
    #                     - "q_proj,v_proj": Specific projection layers
    #                     - "default": All trainable parameters
    #                     """)
    parser.add_argument("--AT_RATE", type=float, default=1.0) 
    parser.add_argument("--ALPHA_CE", type=float, default=1)  
    parser.add_argument("--LAST", action="store_true", default=True)   
    parser.add_argument("--seed", type=int, default=1, help="Random seed for reproducibility") # 2
    # parser.add_argument("--method", type=int, default=1) # 2
    parser.add_argument("--history_len", type=int, default=5)
    args = parser.parse_args()
    #
    set_seed(args.seed)
    
    Tokenizer = AutoTokenizer.from_pretrained(args.base_model_name)
    if Tokenizer.pad_token_id is None:
        Tokenizer.pad_token = Tokenizer.eos_token

    Backbone = AutoModelForCausalLM.from_pretrained(args.base_model_name).to(device)
    
    args.Backbone=Backbone
    args.Tokenizer=Tokenizer
    args.device=device
    
    results_dir = f'./llm_results/{args.DATASET}/'
    input_prompts = load_data_from_json(results_dir+f'test_history{args.history_len}_candidate20_shuffle_sample_all.json')
    
    train_H, _ = split_data_his(input_prompts, 'prompt') 
    train_C_ori, _ = split_data(input_prompts, 'prompt')
    train_C= [parse_candidates(s) for s in train_C_ori]
    train_T_ori, _ = split_data(input_prompts, 'target')
    train_T=[s.encode("unicode_escape").decode("utf-8") for s in train_T_ori]

    # Stage 1
    stage1_save_dir = f"./ckpt/{args.DATASET}/{args.base_model_name}/profile_adapter_stage1_token_"+str(args.STAGE1_NUM_VIRTUAL_TOKENS)+"_"+str(args.STAGE2_NUM_VIRTUAL_TOKENS)+"_last_"+str(args.LAST)
    if args.STAGE1_ENABLE:
        print("\n====== Stage 1 ======\n")
        stage1_trainer = Stage1_Train(
            histories=train_H,
            candidate=train_C,
            targets=train_T,
            args=args
        )
    
        stage1_trainer.model.save_pretrained(stage1_save_dir)        
        Tokenizer.save_pretrained(stage1_save_dir) 
     
    # Stage 2
    if args.STAGE2_ENABLE:
        print("\n====== Stage 2 ======\n")
        Model_1 = PeftModel.from_pretrained(Backbone, stage1_save_dir).to(device)
        args.Model_1=Model_1
        stage2_save_dir =  f"./ckpt/{args.DATASET}/{args.base_model_name}/profile_adapter_stage2_token_"+str(args.STAGE1_NUM_VIRTUAL_TOKENS)+"_"+str(args.STAGE2_NUM_VIRTUAL_TOKENS)+"_last_"+str(args.LAST)
        stage2_trainer = Stage2_Train(
            histories=train_H,
            candidate=train_C,
            targets=train_T,args=args
        )
        stage2_trainer.model.save_pretrained(stage2_save_dir)       
        Tokenizer.save_pretrained(stage2_save_dir) 
    # stage2_save_dir =  f"./ckpt/{args.DATASET}/profile_adapter_stage2_token_"+str(args.STAGE1_NUM_VIRTUAL_TOKENS)+"_"+str(args.STAGE2_NUM_VIRTUAL_TOKENS)+"_last_"+str(args.LAST)    
    # Tokenizer.save_pretrained(stage2_save_dir) 

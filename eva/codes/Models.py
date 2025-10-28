import os
os.environ['HF_ENDPOINT']="https://hf-mirror.com"
from huggingface_hub import hf_hub_download
from huggingface_hub import login
from peft import get_peft_model, PromptTuningConfig, TaskType, PromptTuningInit
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from utils import *


class Z2SoftProfileLLM_Joint(torch.nn.Module):
    def __init__(self,device,Backbone,Tokenizer):
        super().__init__()
        self.Backbone=Backbone
        self.Tokenizer=Tokenizer
        for p in self.Backbone.parameters():
            p.requires_grad = False  
        self.device=device
       
   
    
    def _prepare_digit_ids(self, candidates_num):
        ids = []
        
        for d in range(0,candidates_num):
            enc = self.Tokenizer.encode(" " + str(d), add_special_tokens=False)
            if len(enc) >= 1:
                ids.append(enc[-1])
            else:
                enc = self.Tokenizer.encode(str(d), add_special_tokens=False)
                ids.append(enc[-1])
          # 关键：在任何 GPU 操作前强制把之前的 CUDA 错误抛出来
        if torch.cuda.is_available():
            torch.cuda.synchronize()   # ← 若这里就抛错，根因不在本函数
        return torch.tensor(ids, dtype=torch.long, device=self.device)
    

    def _chat_prefix(self) -> str:
        msg = [
            {"role": "system", "content": "You are a recommendation system."},
            {"role": "user", "content": 
            "For each item, predict how likely the user will purchase it NEXT. "
            "Output a score from 0-9 where 9=most likely, 0=least likely."},
        ]
        return self.Tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)

    def _rows_for_items(self, items: List[str]) -> List[str]:
        return [f"\nCandidate item: {it}, likelihood score (0-9):" for it in items]

    
    def score_joint(self, H_batch: List[str], U_batch: torch.Tensor, cand_lists: List[List[str]]) -> torch.Tensor:
        B=len(H_batch)
        K=10 # Binary classification: 0 indicates a candidate with no relevance to the user, 1 denotes a relevant candidate.
        
        self.digit_ids = self._prepare_digit_ids(K)

        his_tok = self.Tokenizer(H_batch, padding=True, truncation=True, return_tensors="pt").to(self.device)
        his_emb = self.Backbone.get_input_embeddings()(his_tok["input_ids"])  
        
        pre_tok = self.Tokenizer(["The user's profile is:" for h in H_batch], padding=True, truncation=True, return_tensors="pt").to(self.device)
        pre_emb = self.Backbone.get_input_embeddings()(pre_tok["input_ids"])  
        
        # hid = Backbone.config.hidden_size
        A_texts = [self._chat_prefix() for h in H_batch]
        A_tok = self.Tokenizer(A_texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        A_emb = self.Backbone.get_input_embeddings()(A_tok["input_ids"])  

        all_scores = []
        for b in range(B):
            items = cand_lists[b]
            rows  = self._rows_for_items(items)
            row_tok = [ self.Tokenizer(r, add_special_tokens=False, return_tensors="pt").to(self.device) for r in rows ]
            row_emb = [ self.Backbone.get_input_embeddings()(rt["input_ids"]) for rt in row_tok ] 
            # row_ranges = [(0,K)] if not chunk_rows else [(i, min(i+chunk_rows,K)) for i in range(0,K,chunk_rows)]
            # pieces = [his_emb[b:b+1],pre_emb[b:b+1], U_batch[b:b+1],A_emb[b:b+1]]
            pieces = [ U_batch[b:b+1],A_emb[b:b+1]]
            slot_pos=[]  
            # cur_len = pieces[0].size(1) + pieces[1].size(1)+ pieces[2].size(1)+ pieces[3].size(1)
            cur_len = pieces[0].size(1) + pieces[1].size(1)
            for r in row_emb:
                pieces.append(r)   # [1, Lr, H]
                cur_len += r.size(1)
                slot_pos.append(cur_len-1)      # 
            # pieces.append(post_emb[b:b+1])
            inputs_embeds = torch.cat(pieces, dim=1)             # [1, Lblock, H]
            attn = torch.ones(inputs_embeds.size()[:-1], dtype=torch.long, device=self.device)
            
            out = self.Backbone(inputs_embeds=inputs_embeds, attention_mask=attn, output_hidden_states=True)
            logits = out.logits[0]  # [Lblock, V]

            # 
            p_list=[]
            for pos in slot_pos:
                prob = torch.softmax(logits[pos, :], dim=-1)                    # [V]
                p_digits = prob.index_select(dim=-1, index=self.digit_ids)      # [K]
                weights = torch.arange(K, device=self.device, dtype=torch.float32)  # 
                s = (p_digits * weights).sum() / (K-1)
                p_list.append(s)

            all_scores.append(torch.stack(p_list).unsqueeze(0))
        return torch.cat(all_scores, dim=0)           # [B,K]
       
# class Z2SoftProfileLLM_Joint(torch.nn.Module):
#     def __init__(self, device, Backbone, Tokenizer):
#         super().__init__()
#         self.Backbone = Backbone
#         self.Tokenizer = Tokenizer
#         self.device = device
        
#         for p in self.Backbone.parameters():
#             p.requires_grad = False
        
#         # 添加打分网络
#         hidden_size = Backbone.config.hidden_size
#         self.score_head = torch.nn.Sequential(
#             torch.nn.Linear(hidden_size * 2, 512),
#             torch.nn.ReLU(),
#             torch.nn.Dropout(0.1),
#             torch.nn.Linear(512, 128),
#             torch.nn.ReLU(),
#             torch.nn.Linear(128, 1)
#         ).to(device)
    
#     def _encode_items(self, items: List[str]) -> torch.Tensor:
#         """编码候选items"""
#         item_texts = [f"Product: {it}" for it in items]
#         with torch.no_grad():
#             tok = self.Tokenizer(item_texts, padding=True, truncation=True, 
#                                 return_tensors="pt", max_length=64).to(self.device)
#             out = self.Backbone(**tok, output_hidden_states=True)
#             # 取最后一层的mean pooling
#             item_embs = out.hidden_states[-1].mean(dim=1)  # [num_items, hidden_size]
#         return item_embs
    
#     # def score_joint(self, H_batch: List[str], U_batch: torch.Tensor, cand_lists: List[List[str]]) -> torch.Tensor:
#     #     B = U_batch.size(0)
#     #     all_scores = []
        
#     #     for b in range(B):
#     #         # 编码items
#     #         item_embs = self._encode_items(cand_lists[b])  # [num_items, H]
            
#     #         # 获取user embedding
#     #         user_emb = U_batch[b].squeeze(1)  # [1, H]
            
#     #         # 扩展user_emb
#     #         num_items = item_embs.size(0)
#     #         user_emb_expanded = user_emb.expand(num_items, -1)  # [num_items, H]
            
#     #         # 拼接
#     #         combined = torch.cat([user_emb_expanded, item_embs], dim=-1)  # [num_items, H*2]
            
#     #         # 计算分数
#     #         scores = self.score_head(combined).squeeze(-1)  # [num_items]
#     #         all_scores.append(scores.unsqueeze(0))
        
#     #     return torch.cat(all_scores, dim=0)  # [B, num_items]
    
    
#     def score_joint(self, H_batch: List[str], U_batch: torch.Tensor, cand_lists: List[List[str]]) -> torch.Tensor:
#         B = U_batch.size(0)
#         all_scores = []
        
#         for b in range(B):
#             # Encode items without training a scoring model
#             item_embs = self._encode_items(cand_lists[b])  # [num_items, H]
            
#             # Get the user embedding
#             user_emb = U_batch[b].squeeze(1)  # [H]
            
#             # Compute cosine similarity between user and item embeddings
#             cosine_sim = F.cosine_similarity(user_emb.unsqueeze(0), item_embs, dim=-1)  # [num_items]
            
#             all_scores.append(cosine_sim.unsqueeze(0))
        
#         return torch.cat(all_scores, dim=0).squeeze(1)  # [B, num_items]

class Stage1_Profile_Module(torch.nn.Module):
    def __init__(self, base_model_name: str,NUM_VIRTUAL_TOKENS:int,device,Backbone,Tokenizer):
        super().__init__()
        self.device=device
        self.Backbone=Backbone
        self.Tokenizer=Tokenizer
        peft_cfg = PromptTuningConfig(
            task_type=TaskType.CAUSAL_LM,
            prompt_tuning_init=PromptTuningInit.RANDOM,
            num_virtual_tokens=NUM_VIRTUAL_TOKENS,
            tokenizer_name_or_path=base_model_name,
            # num_layer=num_layers
        )
        self.model = get_peft_model(self.Backbone, peft_cfg)
        
        self.to(self.device)
   
    
    def encode_history(self, histories: List[str]) -> Dict[str, torch.Tensor]:
        messages_batch = []
        for h in histories:
            messages_batch.append([
                {"role": "system", "content": "You are a user profile generator."},
                {"role": "user",   "content": h+"From the user history interaction list above, give us your guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."},
            ])

        chat_texts = [
        self.Tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
        for msg in messages_batch
        ]
        
        batch_inputs = self.Tokenizer(
        chat_texts,
        padding=True,
        truncation=True,
        return_tensors="pt"
        ).to(self.device)

        # soft representation of U

        out = self.model(**batch_inputs, output_hidden_states=True)

        # pooling by end token
        pooled_hs=out.hidden_states[-1]
        pooled_hs_last = last_valid_token_pooling(out.hidden_states[-1],batch_inputs["input_ids"],batch_inputs["attention_mask"],getattr(self.Backbone.config, "eos_token_id", None), getattr(self.Backbone.config, "pad_token_id", None)).unsqueeze(1)
        
        return pooled_hs,pooled_hs_last
    

   
class Stage2_Profile_Module(torch.nn.Module):
    def __init__(self, base_model_name: str,NUM_VIRTUAL_TOKENS:int,device,Backbone,Tokenizer):
        super().__init__()
        self.device=device
        self.Backbone=Backbone
        self.Tokenizer=Tokenizer
        peft_cfg = PromptTuningConfig(
            task_type=TaskType.CAUSAL_LM,
            prompt_tuning_init=PromptTuningInit.RANDOM,
            num_virtual_tokens=NUM_VIRTUAL_TOKENS,
            tokenizer_name_or_path=base_model_name,
            # num_layer=num_layers
        )
        self.model = get_peft_model(self.Backbone, peft_cfg)
        
        self.to(self.device)
   
    
    def encode_history(self, histories: List[str],Model_1:None) -> Dict[str, torch.Tensor]:
        messages_batch = []
        for h in histories:
            messages_batch.append([
                {"role": "system", "content": "You are a user profile generator."},
                {"role": "user",   "content": h+"From the user history interaction list above, give us your guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."},
            ])

        chat_texts = [
        self.Tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
        for msg in messages_batch
        ]
        
        
        batch_inputs = self.Tokenizer(
        chat_texts,
        padding=True,
        truncation=True,
        return_tensors="pt"
        ).to(self.device)

        # soft representation of U

        out = self.model(**batch_inputs, output_hidden_states=True)
        out_ref=Model_1(**batch_inputs, output_hidden_states=True)

        # pooling by end token
        pooled_hs=out.hidden_states[-1]
        pooled_hs_ref=out_ref.hidden_states[-1]
        pooled_hs_last = last_valid_token_pooling(out.hidden_states[-1],batch_inputs["input_ids"],batch_inputs["attention_mask"],getattr(self.model.config, "eos_token_id", None), getattr(self.model.config, "pad_token_id", None)).unsqueeze(1)
        pooled_hs_last_ref = last_valid_token_pooling(out_ref.hidden_states[-1],batch_inputs["input_ids"],batch_inputs["attention_mask"],getattr(Model_1.config, "eos_token_id", None), getattr(Model_1.config, "pad_token_id", None)).unsqueeze(1)
        
        return pooled_hs,pooled_hs_ref,pooled_hs_last,pooled_hs_last_ref
    
    def _chat_prefix(self):
        msg = [
            {"role": "system", "content": "You are a user profile refiner."},
            {"role": "user", "content": "Refine the guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."}
        ]
        return self.Tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)

    def encode_profile(self, histories: List[str],max_new_tokens=512, temperature=0.2, top_p=0.9,Model_1=None) -> Dict[str, torch.Tensor]:
        messages_batch = []
        for h in histories:
            messages_batch.append([
                {"role": "system", "content": "You are a user profile inferrer."},
                {"role": "user",   "content": h+"From the user history interaction list above, give us your guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."},
            ])

        chat_texts = [
        self.Tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
        for msg in messages_batch
        ]
        
        
        batch_inputs = self.Tokenizer(
        chat_texts,
        padding=True,
        truncation=True,
        return_tensors="pt"
        ).to(self.device)
        
        out_ref=Model_1(**batch_inputs, output_hidden_states=True)
        pooled_hs_ref=out_ref.hidden_states[-1]
        pooled_hs_last_ref = last_valid_token_pooling(out_ref.hidden_states[-1],batch_inputs["input_ids"],batch_inputs["attention_mask"],getattr(Model_1.config, "eos_token_id", None), getattr(Model_1.config, "pad_token_id", None)).unsqueeze(1)
        
        # model 1 generation
        # outs_model_1= []
        # messages_batch_4z = []
        # for h in histories:
        #     messages = [
        #         {"role": "system", "content": "You are a user profile inferrer."},
        #         {"role": "user", "content": h + "From the user history interaction list above, give us your guess about the user's personality, preference and shopping tendency, conclude each response with 'In summary, [summary of key findings]."}
        #     ]
        #     prompt = self.Tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
        #     inputs = self.Tokenizer(prompt, return_tensors="pt").to(self.device)
            
        #     # Backbone
        #     gen = self.Model_1.generate(
        #         **inputs,
        #         max_new_tokens=max_new_tokens,
        #         do_sample=(temperature is not None and temperature > 0),
        #         temperature=temperature,
        #         top_p=top_p,
        #         eos_token_id=self.Tokenizer.eos_token_id,
        #     )
            
        #     new_tokens = gen[0, inputs["input_ids"].shape[1]:]
        #     text_model_base = self.Tokenizer.decode(new_tokens, skip_special_tokens=True)
        #     messages_batch_4z.append([
        #         {"role": "system", "content": "You are a profile refiner."},
        #         {"role": "user",   "content": h +" The previously inferred user profile is:" +text_model_base.strip()+ " The above profile may contain parts that do not match the user's true preferences due to errors, hallucinations, or other issues." +" From the previously inferred user profile, refine the user's personality, preferences, and shopping tendencies, and conclude each response with 'In summary, [summary of key findings].'"},
        #     ])
                        
        #     outs_model_1.append(text_model_base.strip())
        
        # chat_texts_4z = [
        # self.Tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
        # for msg in messages_batch_4z
        # ]
        
        
        # batch_inputs_4z = self.Tokenizer(
        # chat_texts_4z,
        # padding=True,
        # truncation=True,
        # return_tensors="pt"
        # ).to(self.device)
           
        # out = self.model(**batch_inputs_4z, output_hidden_states=True)
        #########
        pre_tok = self.Tokenizer(["The profile is:" for h in histories], padding=True, truncation=True, return_tensors="pt").to(self.device)
        pre_emb = self.Backbone.get_input_embeddings()(pre_tok["input_ids"])  
        
        # hid = Backbone.config.hidden_size
        # A_texts = [self._chat_prefix() for h in histories]
        # A_tok = self.Tokenizer(A_texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        # A_emb = self.Backbone.get_input_embeddings()(A_tok["input_ids"]) 
        
        # inputs_embeds = torch.cat((pooled_hs_last_ref,A_emb), dim=1)  
        inputs_embeds =pooled_hs_last_ref
        
        attn = torch.ones(inputs_embeds.size()[:-1], dtype=torch.long, device=self.device)
        
        out = self.model(inputs_embeds=inputs_embeds, attention_mask=attn, output_hidden_states=True)
        #
        # attn = torch.ones(inputs_embeds.size()[:-1], dtype=torch.long, device=self.device)
        
        # out = self.model(inputs_embeds=pooled_hs_last_ref, attention_mask=attn, output_hidden_states=True)

        
         # pooling by end token
        pooled_hs=out.hidden_states[-1]
        pooled_hs_last = pooled_hs[:, -1, :].unsqueeze(1)
       
        
        return pooled_hs,pooled_hs_ref,pooled_hs_last,pooled_hs_last_ref
        
        
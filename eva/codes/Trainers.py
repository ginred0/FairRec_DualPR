from Models import *
from mi_estimator import InfoNCE
from torch.optim.lr_scheduler import CosineAnnealingLR
def Stage1_Train(
    histories: List[str],
    candidate: List[List[str]],
    targets: List[str],
    args=None
):
    valid_indices = []
    
    for i, (cands, tgt) in enumerate(zip(candidate, targets)):
        try:
            pos_idx = cands.index(tgt)
            
            neg_idx = [index for index, cand in enumerate(cands) if cand != tgt]
            if len(neg_idx) != 19:
                raise ValueError
            
            valid_indices.append(i)
            
        except ValueError as e:
            continue
    
    histories = [histories[i] for i in valid_indices]
    candidate = [candidate[i] for i in valid_indices]
    targets = [targets[i] for i in valid_indices]
    
    
    enc = Stage1_Profile_Module(args.base_model_name,args.STAGE1_NUM_VIRTUAL_TOKENS,args.device,args.Backbone,args.Tokenizer)
    ranker = Z2SoftProfileLLM_Joint(args.device,args.Backbone,args.Tokenizer)
    
    #################### postive/negative index #############################################
    pos_index = []
    neg_index=[]
    for _, (cands, tgt) in enumerate(zip(candidate, targets)):
        try:
            pos_idx = cands.index(tgt)
        except:
            raise ValueError
        pos_index.append(pos_idx)   
    pos_index = torch.tensor(pos_index, dtype=torch.long)
    
    neg_index = []
    for _, (cands, tgt) in enumerate(zip(candidate, targets)):
        neg_idx = [index for index, cand in enumerate(cands) if cand != tgt]
        neg_index.append(neg_idx)
    neg_index = torch.tensor(neg_index, dtype=torch.long)
    ####################################################################################
    # optimizer params
    # 
    peft_params = list(enc.model.prompt_encoder.parameters())
    optimizer = torch.optim.AdamW([
        {"params": peft_params,   "lr": args.lr_peft_stage1},
    ])
    #lora
    # optimizer = torch.optim.AdamW(
    #     enc.model.parameters(),  # LoRA会自动过滤，只返回可训练参数
    #     lr=args.lr_peft_stage1,
    #     weight_decay=0.01,
    #     betas=(0.9, 0.999)
    # )
    
    # 添加学习率调度器
    total_steps = args.epochs * (len(histories) // args.batch_size_stage1)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=args.lr_peft_stage1 * 0.1
    )
    enc.train()
    # ranker.score_head.train()
    # ranker.Backbone.eval()
    
    for name, param in enc.model.named_parameters():
        print(name, ":", param.size(), param.requires_grad)
        
    for epoch in range(args.epochs):
        for s in range(0, len(histories), args.batch_size_stage1):
            H = histories[s:s+args.batch_size_stage1]
            pos_idx_batch = pos_index[s:s+args.batch_size_stage1].to(args.device)
            cand_batch=candidate[s:s+args.batch_size_stage1]
            # history H  -> soft profile U
            U_hs,U_hs_last = enc.encode_history(H)
            #list-wise cross_entropy loss
            if args.LAST:
                score_mat = ranker.score_joint(H, U_hs_last, cand_batch)  # [B,K]
            else:
                score_mat = ranker.score_joint(H, U_hs, cand_batch)  # [B,K]
            
            # loss = F.cross_entropy(score_mat, pos_idx_batch)
            # optimizer.zero_grad()
                # BPR Loss: 正样本分数应该高于所有负样本
            pos_scores = score_mat.gather(1, pos_idx_batch.unsqueeze(1))  # [B, 1]
            
            # 对每个负样本计算
            losses = []
            for b in range(score_mat.size(0)):
                pos_score = pos_scores[b]
                neg_scores = torch.cat([
                    score_mat[b, :pos_idx_batch[b]], 
                    score_mat[b, pos_idx_batch[b]+1:]
                ])
                
                # BPR: -log(sigmoid(pos - neg))
                pair_loss = -torch.log(torch.sigmoid(pos_score - neg_scores) + 1e-10).mean()
                losses.append(pair_loss)
            
            loss = torch.stack(losses).mean()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            for name, param in enc.model.named_parameters():
                if param.grad is not None:
                    print(f"Gradients for {name}: {param.grad.abs().mean().item()}")
        
            print(f"[Epoch {epoch+1}/{args.epochs}]   cross-entropy loss={loss.item():.4f}")
    
    return enc


def Stage2_Train(
    histories: List[str],
    candidate: List[List[str]],
    targets: List[str], args=None
):
    
    valid_indices = []
    
    for i, (cands, tgt) in enumerate(zip(candidate, targets)):
        try:
            pos_idx = cands.index(tgt)
            
            neg_idx = [index for index, cand in enumerate(cands) if cand != tgt]
            if len(neg_idx) != 19:
                raise ValueError
            
            valid_indices.append(i)
            
        except ValueError as e:
            continue
        
    histories = [histories[i] for i in valid_indices]
    candidate = [candidate[i] for i in valid_indices]
    targets = [targets[i] for i in valid_indices]
    
    
    enc = Stage2_Profile_Module(args.base_model_name,args.STAGE2_NUM_VIRTUAL_TOKENS,args.device,args.Backbone,args.Tokenizer)
    # tgt_enc = FrozenTextEncoder()
    ranker = Z2SoftProfileLLM_Joint(args.device,args.Backbone,args.Tokenizer)
    
    infonce_loss = InfoNCE(temperature=args.TAU, reduction='mean', negative_mode='unpaired')

    #################### postive negative #############################################
    pos_index = []
    neg_index=[]
    for _, (cands, tgt) in enumerate(zip(candidate, targets)):
        try:
            pos_idx = cands.index(tgt)
        except:
            raise ValueError
        pos_index.append(pos_idx)   
    pos_index = torch.tensor(pos_index, dtype=torch.long)
    
    neg_index = []
    for _, (cands, tgt) in enumerate(zip(candidate, targets)):
        neg_idx = [index for index, cand in enumerate(cands) if cand != tgt]
        neg_index.append(neg_idx)
    neg_index = torch.tensor(neg_index, dtype=torch.long)
    #################################################################################
    # optimizer params
    peft_params = list(enc.model.prompt_encoder.parameters())
    optimizer = torch.optim.AdamW([
        {"params": peft_params,   "lr": args.lr_peft_stage2},
    ])
    
    # Initialize the learning rate scheduler
    # scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    #lora 
    # optimizer = torch.optim.AdamW(
    #     enc.model.parameters(),  # LoRA自动过滤
    #     lr=args.lr_peft_stage2,
    #     weight_decay=0.01,
    #     betas=(0.9, 0.999)
    # )
    
    # 学习率调度器
    total_steps = args.epochs * (len(histories) // args.batch_size_stage2)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=args.lr_peft_stage2 * 0.1
    )
    
    enc.train()
    # fisher information
    adv_trainer = None
    if args.AT_RATE > 0:
        from at_training import FGM
        adv_trainer = FGM(enc.model, epsilon=args.AT_EPSILON, emb_names=args.AT_EMB_NAMES.split(","))
    
    

    for name, param in enc.model.named_parameters():
        print(name, ":", param.size(), param.requires_grad)
        
    for epoch in range(args.epochs):
        batch_loss_sum = 0.0  # Variable to track total loss for printing
        batch_count = 0  # Counter for every 10 batches
        for s in range(0, len(histories), args.batch_size_stage2):
            H = histories[s:s+args.batch_size_stage2]
            pos_idx_batch = pos_index[s:s+args.batch_size_stage2].unsqueeze(1).to(args.device)
            cand_batch=candidate[s:s+args.batch_size_stage2]
            target_batch=targets[s:s+args.batch_size_stage2]
            # history H  -> soft profile U
            U_hs,U_hs_ref,U_hs_last,U_hs_last_ref = enc.encode_profile(H,Model_1=args.Model_1)
            pos_idx_batch=pos_idx_batch.squeeze(1)
            
            #list-wise ndcg loss
            if args.LAST:
                score_mat = ranker.score_joint(H, U_hs_last, cand_batch)  # [B,K]
            else:
                score_mat = ranker.score_joint(H, U_hs, cand_batch)  # [B,K]
            #loss max I(Z;Y)
            # cross_entropy_loss = F.cross_entropy(score_mat, pos_idx_batch)
            pos_scores = score_mat.gather(1, pos_idx_batch.unsqueeze(1))  # [B, 1]
            
            # 对每个负样本计算
            losses = []
            for b in range(score_mat.size(0)):
                pos_score = pos_scores[b]
                neg_scores = torch.cat([
                    score_mat[b, :pos_idx_batch[b]], 
                    score_mat[b, pos_idx_batch[b]+1:]
                ])
                
                # BPR: -log(sigmoid(pos - neg))
                pair_loss = -torch.log(torch.sigmoid(pos_score - neg_scores) + 1e-10).mean()
                losses.append(pair_loss)
            
            cross_entropy_loss = torch.stack(losses).mean()
            #loss max I(Z;U)
            # retain_info_loss=infonce_loss(U_hs_last.squeeze(1), U_hs_last_ref.squeeze(1))
            retain_info_loss=infonce_loss(U_hs_last.squeeze(1), U_hs_last_ref.squeeze(1))
            
            loss =cross_entropy_loss+ retain_info_loss * args.ALPHA_CE
            # loss = retain_info_loss 
            optimizer.zero_grad()
            loss.backward()
            # loss min I(U;Z_d|Y)
            if args.AT_RATE>0:
                at_flag = random.uniform(0, 1) <= args.AT_RATE
                if at_flag:
                    adv_trainer.backup_grad()
                    adv_trainer.attack()
                    enc.model.zero_grad()
                    U_hs,U_hs_ref,U_hs_last,U_hs_last_ref = enc.encode_profile(H,Model_1=args.Model_1)
                    if args.LAST:
                        score_mat= ranker.score_joint(H, U_hs_last, cand_batch)  # [B,K]
                    else:
                        score_mat= ranker.score_joint(H, U_hs, cand_batch)  # [B,K]
                    # loss_at = F.cross_entropy(score_mat, pos_idx_batch)
                    pos_scores = score_mat.gather(1, pos_idx_batch.unsqueeze(1))  # [B, 1]
                    
                    # 对每个负样本计算
                    losses = []
                    for b in range(score_mat.size(0)):
                        pos_score = pos_scores[b]
                        neg_scores = torch.cat([
                            score_mat[b, :pos_idx_batch[b]], 
                            score_mat[b, pos_idx_batch[b]+1:]
                        ])
                        
                        # BPR: -log(sigmoid(pos - neg))
                        pair_loss = -torch.log(torch.sigmoid(pos_score - neg_scores) + 1e-10).mean()
                        losses.append(pair_loss)
                    at_cross_entropy_loss = torch.stack(losses).mean()
                    #loss max I(Z;U)
                    # retain_info_loss=infonce_loss(U_hs_last.squeeze(1), U_hs_last_ref.squeeze(1))
                    at_retain_info_loss=infonce_loss(U_hs_last.squeeze(1), U_hs_last_ref.squeeze(1))
            
                    loss_at =at_cross_entropy_loss+ at_retain_info_loss * args.ALPHA_CE
                    # loss_at = torch.stack(losses).mean()
            
                    loss_at.backward()
                    adv_trainer.restore_grad()
                    adv_trainer.restore()
            optimizer.step()
            scheduler.step()
            batch_loss_sum += loss.item()
            batch_count += 1
            if batch_count % 10 == 0:
                avg_loss = batch_loss_sum / batch_count
                print(f"[Epoch {epoch+1}/{args.epochs}] Batch {batch_count}: Avg Loss = {avg_loss:.4f}")
            for name, param in enc.model.named_parameters():
                if param.grad is not None:
                    print(f"Gradients for {name}: {param.grad.abs().mean().item()}")
        
            # print(f"[Epoch {epoch+1}/{args.epochs}]   cross_entropy_loss={cross_entropy_loss.item():.4f} retain_info_loss={retain_info_loss.item():.4f} loss_at={loss_at.item():.4f}  Loss={loss.item():.4f}")
            print(f"[Epoch {epoch+1}/{args.epochs}]   cross_entropy_loss={cross_entropy_loss.item():.4f} retain_info_loss={retain_info_loss.item():.4f} loss_at={loss_at.item():.4f}  Loss={loss.item():.4f}")
    
    return enc

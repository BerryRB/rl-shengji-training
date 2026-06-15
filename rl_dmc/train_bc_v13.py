# -*- coding: utf-8 -*-
"""用obs_v13(224维)重新训练BC模型

流程：
1. 用规则AI收集5万局数据（obs_v13编码）
2. 训练BC模型
"""
import sys, os, time, logging
import numpy as np

sys.path.insert(0, '/home/liurui/card-game-server')
sys.path.insert(0, '/home/liurui/rl_shengji_training')

import torch
import torch.nn as nn
from rl_shengji.env import ShengjiGame
from rl_dmc.obs_v13 import encode_obs_v13, get_legal_action_mask_54, OBS_DIM_V13, ACTION_DIM_V13
from rl_dmc.trainer_v21_rl import get_rule_action_idx
from rl_dmc.trainer_v23_dmc import card_type_idx_to_action_id

logger = logging.getLogger('bc_v13')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

OBS_DIM = OBS_DIM_V13  # 224
ACT_DIM = ACTION_DIM_V13  # 108


class BCPolicyV13(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, action_dim=ACT_DIM, hidden_dim=384):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )
    
    def forward(self, x):
        return self.net(x)


def collect_data(role, n_games=50000, chunk_size=5000):
    """收集规则AI数据"""
    is_banker_role = (role == 'banker')
    save_dir = f'rl_dmc/bc_data_v13/{role}'
    os.makedirs(save_dir, exist_ok=True)
    
    chunk_obs, chunk_acts, chunk_masks = [], [], []
    total = 0
    chunk_idx = 0
    
    for g in range(n_games):
        game = ShengjiGame()
        room = game.room
        bankers = list(room.bankers) if room.bankers else [0, 2]
        
        while not game.is_over():
            pid = game.get_current_player()
            if pid < 0: break
            actions = game.get_legal_actions(pid)
            if not actions: break
            
            is_banker = pid in bankers
            if is_banker == is_banker_role:
                obs = encode_obs_v13(game, pid, bankers)
                ct_idx, actions_list = get_rule_action_idx(game, pid, bankers)
                mask = get_legal_action_mask_54(game, pid)
                
                chunk_obs.append(obs)
                chunk_acts.append(ct_idx)
                chunk_masks.append(mask)
                total += 1
            
            # 规则AI出牌
            ct_idx_r, actions_list_r = get_rule_action_idx(game, pid, bankers)
            action_id = card_type_idx_to_action_id(ct_idx_r, actions_list_r)
            if action_id < 0: break
            game.step(action_id)
        
        if (g + 1) % 100 == 0:
            logger.info(f"[{role}] 收集进度: {g+1}/{n_games}局, {total}样本")
        
        # 分chunk保存
        if len(chunk_obs) >= chunk_size:
            np.savez_compressed(
                f'{save_dir}/chunk_{chunk_idx:03d}.npz',
                obs=np.array(chunk_obs, dtype=np.float32),
                actions=np.array(chunk_acts, dtype=np.int64),
                masks=np.array(chunk_masks, dtype=np.float32),
            )
            chunk_idx += 1
            chunk_obs, chunk_acts, chunk_masks = [], [], []
    
    # 保存最后一块
    if chunk_obs:
        np.savez_compressed(
            f'{save_dir}/chunk_{chunk_idx:03d}.npz',
            obs=np.array(chunk_obs, dtype=np.float32),
            actions=np.array(chunk_acts, dtype=np.int64),
            masks=np.array(chunk_masks, dtype=np.float32),
        )
    
    logger.info(f"[{role}] 收集完成: {n_games}局, {total}样本, {chunk_idx+1}个chunk")
    return save_dir, total


def train_bc(role, data_dir, epochs=100, batch_size=512, lr=3e-4, device='cuda'):
    """训练BC模型"""
    # 加载数据
    all_obs, all_acts, all_masks = [], [], []
    for f in sorted(os.listdir(data_dir)):
        if f.endswith('.npz'):
            d = np.load(os.path.join(data_dir, f))
            all_obs.append(d['obs'])
            all_acts.append(d['actions'])
            all_masks.append(d['masks'])
    
    all_obs = np.concatenate(all_obs)
    all_acts = np.concatenate(all_acts)
    all_masks = np.concatenate(all_masks)
    
    n = len(all_obs)
    n_val = min(10000, n // 10)
    n_train = n - n_val
    
    # 随机划分
    idx = np.random.permutation(n)
    train_idx, val_idx = idx[:n_train], idx[n_train:]
    
    train_obs = torch.tensor(all_obs[train_idx], dtype=torch.float32)
    train_acts = torch.tensor(all_acts[train_idx], dtype=torch.long)
    train_masks = torch.tensor(all_masks[train_idx], dtype=torch.float32)
    val_obs = torch.tensor(all_obs[val_idx], dtype=torch.float32)
    val_acts = torch.tensor(all_acts[val_idx], dtype=torch.long)
    val_masks = torch.tensor(all_masks[val_idx], dtype=torch.float32)
    
    logger.info(f"[{role}] 训练集{len(train_obs)}, 验证集{len(val_obs)}")
    
    # 模型
    model = BCPolicyV13().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    best_val_acc = 0
    patience = 5
    no_improve = 0
    save_dir = 'rl_dmc/models_v13_bc'
    os.makedirs(save_dir, exist_ok=True)
    
    for epoch in range(epochs):
        # 训练
        model.train()
        perm = np.random.permutation(n_train)
        total_loss, total_acc, n_batch = 0, 0, 0
        
        for i in range(0, n_train, batch_size):
            bi = perm[i:i+batch_size]
            obs_b = train_obs[bi].to(device)
            act_b = train_acts[bi].to(device)
            mask_b = train_masks[bi].to(device)
            
            logits = model(obs_b)
            # mask非法动作
            logits = logits.masked_fill(mask_b < 0.5, -1e9)
            loss = nn.functional.cross_entropy(logits, act_b)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            pred = logits.argmax(dim=-1)
            acc = (pred == act_b).float().mean().item()
            total_loss += loss.item()
            total_acc += acc
            n_batch += 1
        
        # 验证
        model.eval()
        with torch.no_grad():
            val_correct = 0
            for i in range(0, len(val_obs), batch_size):
                obs_b = val_obs[i:i+batch_size].to(device)
                act_b = val_acts[i:i+batch_size].to(device)
                mask_b = val_masks[i:i+batch_size].to(device)
                logits = model(obs_b)
                logits = logits.masked_fill(mask_b < 0.5, -1e9)
                pred = logits.argmax(dim=-1)
                val_correct += (pred == act_b).sum().item()
            val_acc = val_correct / len(val_obs)
        
        train_acc = total_acc / max(n_batch, 1)
        logger.info(f"[{role}] Ep{epoch+1}: train_loss={total_loss/n_batch:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model': model.state_dict(),
                'obs_dim': OBS_DIM,
                'action_dim': ACT_DIM,
                'hidden_dim': 384,
                'val_acc': val_acc,
                'epoch': epoch + 1,
            }, f'{save_dir}/bc_{role}_best.pt')
            no_improve = 0
            logger.info(f"  → 新best: {val_acc:.4f}")
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"  Early stop @ Ep{epoch+1}")
                break
    
    logger.info(f"[{role}] 训练完成: best_val_acc={best_val_acc:.4f}")
    return best_val_acc


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', required=True, choices=['banker', 'xianjia'])
    parser.add_argument('--n_games', type=int, default=50000)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    
    # 1. 收集
    data_dir, n_samples = collect_data(args.role, args.n_games)
    
    # 2. 训练
    best_acc = train_bc(args.role, data_dir, epochs=args.epochs, device=args.device)
    
    logger.info(f"=== BC V13 {args.role} 完成: best_acc={best_acc:.4f} ===")

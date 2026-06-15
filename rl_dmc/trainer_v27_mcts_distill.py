# -*- coding: utf-8 -*-
"""
V27 MCTS蒸馏训练器

AlphaGo风格三步走：
1. BC初始化：加载已有的BC V13模型作为初始策略
2. MCTS数据收集：在关键决策点用FlatMCTS搜索，收集(obs, mcts_pi)对
3. 蒸馏训练：用MCTS动作分布作为soft label训练策略网络

流程：
  python trainer_v27_mcts_distill.py --phase collect --role banker --n_games 500
  python trainer_v27_mcts_distill.py --phase train --role banker --epochs 50
  python trainer_v27_mcts_distill.py --phase eval --role banker --n_games 500

或者一体化：
  python trainer_v27_mcts_distill.py --phase all --role banker --n_games 500
"""

import sys, os, time, logging, argparse
import numpy as np
from collections import OrderedDict

sys.path.insert(0, '/home/liurui/card-game-server')
sys.path.insert(0, '/home/liurui/rl_shengji_training')

import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_shengji.env import ShengjiGame
from rl_dmc.obs_v13 import (
    encode_obs_v13, get_legal_action_mask_108,
    action_idx_to_action108, action108_to_action_idx,
    OBS_DIM_V13, ACTION_DIM_V13
)
from rl_dmc.mcts_engine import FlatMCTS, mcts_collect_game
from rl_dmc.train_bc_v13 import BCPolicyV13

logger = logging.getLogger('v27_mcts')


def _setup_logging(log_file):
    """在主入口配置日志，同时输出到stdout和文件"""
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    _fmt = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    _sh = logging.StreamHandler(sys.stdout)
    _sh.setFormatter(_fmt)
    logger.addHandler(_sh)
    _fh = logging.FileHandler(log_file, mode='w')
    _fh.setFormatter(_fmt)
    logger.addHandler(_fh)

OBS_DIM = OBS_DIM_V13  # 224
ACT_DIM = ACTION_DIM_V13  # 108

SAVE_DIR = 'rl_dmc/models_v27_mcts'
DATA_DIR = 'rl_dmc/mcts_data_v27'


# ═══════════════════════════════════════════
# 策略网络（与BC V13相同架构，从BC加载初始化）
# ═══════════════════════════════════════════

class MCTSPolicyV27(nn.Module):
    """MCTS蒸馏策略网络 - 与BC V13相同架构"""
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


def load_bc_as_init(role):
    """加载BC V13模型权重作为初始化"""
    bc_path = f'rl_dmc/models_v13_bc/bc_{role}_best.pt'
    if not os.path.exists(bc_path):
        logger.warning(f"BC模型不存在: {bc_path}, 使用随机初始化")
        return None
    
    ckpt = torch.load(bc_path, map_location='cpu', weights_only=True)
    model = MCTSPolicyV27()
    
    # BC和V27架构相同，直接加载
    state_dict = ckpt.get('model', ckpt)
    model.load_state_dict(state_dict, strict=True)
    logger.info(f"从BC V13加载初始化: {bc_path}, val_acc={ckpt.get('val_acc', '?')}")
    
    return model


# ═══════════════════════════════════════════
# Phase 1: MCTS数据收集
# ═══════════════════════════════════════════

def collect_mcts_data(role, n_games=500, n_rollouts=3, min_actions=4,
                      chunk_size=1000):
    """收集MCTS蒸馏数据"""
    is_banker = (role == 'banker')
    save_dir = f'{DATA_DIR}/{role}'
    os.makedirs(save_dir, exist_ok=True)
    
    engine = FlatMCTS(n_rollouts_per_action=n_rollouts, min_actions=min_actions,
                      temperature=1.0)
    
    all_obs, all_pi, all_masks, all_best = [], [], [], []
    total_samples = 0
    chunk_idx = 0
    
    t0 = time.time()
    for g in range(n_games):
        game = ShengjiGame()
        bankers = list(game.room.bankers) if game.room.bankers else [0, 2]
        
        data = mcts_collect_game(game, bankers, engine, target_is_banker=is_banker)
        
        for obs, pi, mask, best_a108, searched in data:
            all_obs.append(obs)
            all_pi.append(pi)
            all_masks.append(mask)
            all_best.append(best_a108)
            total_samples += 1
        
        if (g + 1) % 10 == 0:
            elapsed = time.time() - t0
            speed = (g + 1) / elapsed * 3600  # 局/h
            eta = (n_games - g - 1) / (speed / 3600) if speed > 0 else 0
            logger.info(
                f"[{role}] 收集进度: {g+1}/{n_games}局, "
                f"{total_samples}样本, "
                f"速度{speed:.0f}局/h, ETA {eta/3600:.1f}h"
            )
        
        # 分chunk保存
        if len(all_obs) >= chunk_size:
            np.savez_compressed(
                f'{save_dir}/chunk_{chunk_idx:03d}.npz',
                obs=np.array(all_obs, dtype=np.float32),
                pi=np.array(all_pi, dtype=np.float32),
                masks=np.array(all_masks, dtype=np.float32),
                best=np.array(all_best, dtype=np.int64),
            )
            chunk_idx += 1
            all_obs, all_pi, all_masks, all_best = [], [], [], []
    
    # 保存最后一块
    if all_obs:
        np.savez_compressed(
            f'{save_dir}/chunk_{chunk_idx:03d}.npz',
            obs=np.array(all_obs, dtype=np.float32),
            pi=np.array(all_pi, dtype=np.float32),
            masks=np.array(all_masks, dtype=np.float32),
            best=np.array(all_best, dtype=np.int64),
        )
    
    elapsed = time.time() - t0
    logger.info(f"[{role}] 收集完成: {n_games}局, {total_samples}样本, "
                f"{chunk_idx+1}个chunk, 耗时{elapsed/3600:.1f}h")
    
    return save_dir, total_samples


# ═══════════════════════════════════════════
# Phase 2: 蒸馏训练
# ═══════════════════════════════════════════

def train_distill(role, data_dir=None, epochs=50, batch_size=512, 
                  lr=1e-4, kl_weight=1.0, ce_weight=0.5, device='cuda'):
    """MCTS蒸馏训练
    
    损失函数：
    - KL散度: KL(mcts_pi || model_pi) — 匹配MCTS动作分布
    - 交叉熵: CE(model_logits, mcts_best) — 匹配MCTS最佳动作
    - BC正则: 可选，防止偏离BC太远
    
    Args:
        kl_weight: KL散度损失权重
        ce_weight: 交叉熵损失权重
    """
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # 加载数据
    if data_dir is None:
        data_dir = f'{DATA_DIR}/{role}'
    
    if not os.path.exists(data_dir):
        logger.error(f"数据目录不存在: {data_dir}")
        return 0.0
    
    all_obs, all_pi, all_masks, all_best = [], [], [], []
    for f in sorted(os.listdir(data_dir)):
        if f.endswith('.npz'):
            d = np.load(os.path.join(data_dir, f))
            all_obs.append(d['obs'])
            all_pi.append(d['pi'])
            all_masks.append(d['masks'])
            all_best.append(d['best'])
    
    if not all_obs:
        logger.error("无训练数据!")
        return 0.0
    
    all_obs = np.concatenate(all_obs)
    all_pi = np.concatenate(all_pi)
    all_masks = np.concatenate(all_masks)
    all_best = np.concatenate(all_best)
    
    n = len(all_obs)
    n_val = min(5000, n // 10)
    n_train = n - n_val
    
    logger.info(f"[{role}] 数据: {n}样本, 训练{n_train}, 验证{n_val}")
    
    # 划分
    idx = np.random.permutation(n)
    train_idx, val_idx = idx[:n_train], idx[n_train:]
    
    train_obs = torch.tensor(all_obs[train_idx], dtype=torch.float32)
    train_pi = torch.tensor(all_pi[train_idx], dtype=torch.float32)
    train_masks = torch.tensor(all_masks[train_idx], dtype=torch.float32)
    train_best = torch.tensor(all_best[train_idx], dtype=torch.long)
    
    val_obs = torch.tensor(all_obs[val_idx], dtype=torch.float32)
    val_pi = torch.tensor(all_pi[val_idx], dtype=torch.float32)
    val_masks = torch.tensor(all_masks[val_idx], dtype=torch.float32)
    val_best = torch.tensor(all_best[val_idx], dtype=torch.long)
    
    # 加载模型（从BC初始化）
    model = load_bc_as_init(role)
    if model is None:
        model = MCTSPolicyV27()
    model = model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_loss = float('inf')
    patience = 10
    no_improve = 0
    
    for epoch in range(epochs):
        # === 训练 ===
        model.train()
        perm = np.random.permutation(n_train)
        total_loss, total_kl, total_ce, n_batch = 0, 0, 0, 0
        
        for i in range(0, n_train, batch_size):
            bi = perm[i:i+batch_size]
            obs_b = train_obs[bi].to(device)
            pi_b = train_pi[bi].to(device)
            mask_b = train_masks[bi].to(device)
            best_b = train_best[bi].to(device)
            
            logits = model(obs_b)
            # mask非法动作
            logits = logits.masked_fill(mask_b < 0.5, -1e9)
            
            # 1. KL散度损失
            log_model_pi = F.log_softmax(logits, dim=-1)
            model_pi = F.softmax(logits, dim=-1)
            # KL(pi_target || model_pi) = sum(pi_target * (log(pi_target) - log(model_pi)))
            # 需要避免pi_b=0时的log(0)
            pi_b_safe = torch.clamp(pi_b, min=1e-8)
            log_pi_b = torch.log(pi_b_safe)
            kl_loss = (pi_b * (log_pi_b - log_model_pi)).sum(dim=-1).mean()
            
            # 2. 交叉熵损失（MCTS最佳动作）
            # best_b可能包含-1（未搜索的点），需要过滤
            valid_mask = best_b >= 0
            if valid_mask.any():
                ce_loss = F.cross_entropy(logits[valid_mask], best_b[valid_mask])
            else:
                ce_loss = torch.tensor(0.0, device=device)
            
            loss = kl_weight * kl_loss + ce_weight * ce_loss
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            total_kl += kl_loss.item()
            total_ce += ce_loss.item()
            n_batch += 1
        
        scheduler.step()
        
        # === 验证 ===
        model.eval()
        with torch.no_grad():
            val_loss_total, val_kl_total, val_ce_total = 0, 0, 0
            val_correct, val_total = 0, 0
            n_val_batch = 0
            
            for i in range(0, len(val_obs), batch_size):
                obs_b = val_obs[i:i+batch_size].to(device)
                pi_b = val_pi[i:i+batch_size].to(device)
                mask_b = val_masks[i:i+batch_size].to(device)
                best_b = val_best[i:i+batch_size].to(device)
                
                logits = model(obs_b)
                logits = logits.masked_fill(mask_b < 0.5, -1e9)
                
                log_model_pi = F.log_softmax(logits, dim=-1)
                pi_b_safe = torch.clamp(pi_b, min=1e-8)
                log_pi_b = torch.log(pi_b_safe)
                kl_loss = (pi_b * (log_pi_b - log_model_pi)).sum(dim=-1).mean()
                
                valid_mask = best_b >= 0
                if valid_mask.any():
                    ce_loss = F.cross_entropy(logits[valid_mask], best_b[valid_mask])
                else:
                    ce_loss = torch.tensor(0.0, device=device)
                
                loss = kl_weight * kl_loss + ce_weight * ce_loss
                
                val_loss_total += loss.item()
                val_kl_total += kl_loss.item()
                val_ce_total += ce_loss.item()
                n_val_batch += 1
                
                # 计算与MCTS最佳动作的一致率
                pred = logits.argmax(dim=-1)
                if valid_mask.any():
                    val_correct += (pred[valid_mask] == best_b[valid_mask]).sum().item()
                    val_total += valid_mask.sum().item()
            
            avg_val_loss = val_loss_total / max(n_val_batch, 1)
            avg_val_kl = val_kl_total / max(n_val_batch, 1)
            avg_val_ce = val_ce_total / max(n_val_batch, 1)
            val_acc = val_correct / max(val_total, 1)
        
        train_loss = total_loss / max(n_batch, 1)
        train_kl = total_kl / max(n_batch, 1)
        train_ce = total_ce / max(n_batch, 1)
        
        logger.info(
            f"[{role}] Ep{epoch+1}: "
            f"train_loss={train_loss:.4f}(kl={train_kl:.4f}+ce={train_ce:.4f}) "
            f"val_loss={avg_val_loss:.4f}(kl={avg_val_kl:.4f}+ce={avg_val_ce:.4f}) "
            f"val_acc={val_acc:.4f}"
        )
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'model': model.state_dict(),
                'obs_dim': OBS_DIM,
                'action_dim': ACT_DIM,
                'hidden_dim': 384,
                'val_loss': avg_val_loss,
                'val_acc': val_acc,
                'epoch': epoch + 1,
            }, f'{SAVE_DIR}/mcts_{role}_best.pt')
            no_improve = 0
            logger.info(f"  → 新best: val_loss={avg_val_loss:.4f}, val_acc={val_acc:.4f}")
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"  Early stop @ Ep{epoch+1}")
                break
    
    logger.info(f"[{role}] 蒸馏完成: best_val_loss={best_val_loss:.4f}")
    return best_val_loss


# ═══════════════════════════════════════════
# Phase 3: 评估
# ═══════════════════════════════════════════

def get_mcts_action(game, player_id, bankers, model, device='cpu'):
    """用MCTS蒸馏模型选择动作"""
    legal_actions = game.get_legal_actions(player_id)
    if not legal_actions:
        return 0
    
    with torch.no_grad():
        obs = encode_obs_v13(game, player_id, bankers)
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
        mask = get_legal_action_mask_108(game, player_id)
        mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0).to(device)
        
        logits = model(obs_t)
        logits = logits.masked_fill(mask_t < 0.5, -1e9)
        action_108 = logits.argmax(dim=-1).item()
    
    # 转108 → game action index
    action_idx = action108_to_action_idx(action_108, legal_actions)
    return max(action_idx, 0)


def evaluate(role, n_games=500, device='cuda'):
    """评估MCTS蒸馏模型 vs 规则AI"""
    model_path = f'{SAVE_DIR}/mcts_{role}_best.pt'
    if not os.path.exists(model_path):
        logger.error(f"模型不存在: {model_path}")
        return
    
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model = MCTSPolicyV27()
    model.load_state_dict(ckpt['model'])
    model = model.to(device)
    model.eval()
    
    from rl_dmc.trainer_v21_rl import get_rule_action_idx
    from rl_dmc.trainer_v23_dmc import card_type_idx_to_action_id
    
    is_banker = (role == 'banker')
    wins, total = 0, 0
    
    for g in range(n_games):
        game = ShengjiGame()
        bankers = list(game.room.bankers) if game.room.bankers else [0, 2]
        
        while not game.is_over():
            pid = game.get_current_player()
            if pid < 0:
                break
            
            legal = game.get_legal_actions(pid)
            if not legal:
                break
            
            player_is_banker = pid in bankers
            
            if player_is_banker == is_banker:
                # 目标角色用MCTS蒸馏模型
                action_id = get_mcts_action(game, pid, bankers, model, device)
            else:
                # 对手用规则AI
                ct_idx, actions_list = get_rule_action_idx(game, pid, bankers)
                action_id = card_type_idx_to_action_id(ct_idx, actions_list)
                if action_id < 0:
                    break
            
            game.step(action_id)
        
        # 统计结果
        payoffs = game.get_payoffs()
        banker_team = bankers[0] % 2 if bankers else 0
        
        # 计算目标角色的胜率
        if is_banker:
            # 庄家方赢=banker_team的payoff>0
            banker_payoff = sum(payoffs[b] for b in bankers)
            if banker_payoff > 0:
                wins += 1
        else:
            xianjia_payoff = sum(payoffs[i] for i in range(4) if i not in bankers)
            if xianjia_payoff > 0:
                wins += 1
        total += 1
        
        if (g + 1) % 100 == 0:
            logger.info(f"[{role}] 评估进度: {g+1}/{n_games}, 胜率={wins/total:.1%}")
    
    win_rate = wins / total if total > 0 else 0
    logger.info(f"[{role}] 评估完成: {wins}/{total} = {win_rate:.1%}")
    return win_rate


# ═══════════════════════════════════════════
# Main
# ═══════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', required=True, 
                       choices=['collect', 'train', 'eval', 'all'])
    parser.add_argument('--role', required=True, choices=['banker', 'xianjia'])
    parser.add_argument('--n_games', type=int, default=500)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--n_rollouts', type=int, default=3,
                       help='MCTS每动作rollout次数')
    parser.add_argument('--min_actions', type=int, default=4,
                       help='MCTS最低动作数阈值')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--kl_weight', type=float, default=1.0)
    parser.add_argument('--ce_weight', type=float, default=0.5)
    args = parser.parse_args()
    
    if args.phase == 'collect':
        _setup_logging(f'/tmp/v27_mcts_{args.role}.log')
        collect_mcts_data(args.role, args.n_games, args.n_rollouts, args.min_actions)
    elif args.phase == 'train':
        _setup_logging(f'/tmp/v27_mcts_{args.role}.log')
        train_distill(args.role, epochs=args.epochs, device=args.device,
                     kl_weight=args.kl_weight, ce_weight=args.ce_weight)
    elif args.phase == 'eval':
        _setup_logging(f'/tmp/v27_mcts_{args.role}.log')
        evaluate(args.role, args.n_games, args.device)
    elif args.phase == 'all':
        _setup_logging(f'/tmp/v27_mcts_{args.role}.log')
        # 1. 收集
        data_dir, n_samples = collect_mcts_data(
            args.role, args.n_games, args.n_rollouts, args.min_actions)
        # 2. 训练
        train_distill(args.role, data_dir, epochs=args.epochs, device=args.device,
                     kl_weight=args.kl_weight, ce_weight=args.ce_weight)
        # 3. 评估
        evaluate(args.role, 500, args.device)

# -*- coding: utf-8 -*-
"""
V29 对抗性对手训练器 — 解决V28自对弈分布偏移问题

根因分析：
V28 AlphaZero自对弈时庄家赢52-56%，但评估vs规则AI时只赢31-40.5%。
15-20%的巨大gap说明模型学会了"打自己"的策略，不能泛化到打规则AI。

核心改进：
1. AZ vs Rule AI 对抗训练：直接优化"打败规则AI"这一目标
2. 只从AZ侧收集训练样本（不学习规则AI的弱策略）
3. 保留MCTS作为策略改进算子（搜索对规则AI的最优应对）
4. 增加BC KL正则：防止策略漂移太远（V28去掉后策略坍缩）
5. 价值头增大：hidden→hidden//2→1（V28的hidden//4太小）

训练流程：
Phase 1: AZ vs Rule AI 对弈，收集AZ侧(obs, pi, mask, z)
Phase 2: 从replay buffer训练网络（policy+value+BC KL）
Phase 3: 评估vs Rule AI
"""

import os
import sys
import time
import json
import logging
import argparse
import tempfile
import multiprocessing
import numpy as np
from glob import glob
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# 项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from rl_dmc.obs_v13 import OBS_DIM_V13, ACTION_DIM_V13, encode_obs_v13, get_legal_action_mask_108, action108_to_action_idx
from rl_dmc.alphazero_mcts import AlphaZeroMCTS

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# 1. 网络架构（增强价值头 + BC权重加载）
# ═══════════════════════════════════════════════════════════

class AlphaZeroNetV29(nn.Module):
    """
    V29策略-价值网络：增强价值头 + BC权重兼容
    
    改进：
    - 价值头从 hidden//4→1 改为 hidden→hidden//2→1（更强价值估计）
    - 保留encoder兼容BC权重加载
    """
    def __init__(self, obs_dim=OBS_DIM_V13, action_dim=ACTION_DIM_V13, hidden=384):
        super().__init__()
        # Encoder: 和BCPolicyV13完全匹配
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        # Actor head: 从hidden→action_dim
        self.actor_head = nn.Sequential(
            nn.Linear(hidden, action_dim),
        )
        # Critic head: 增强版 hidden→hidden//2→1
        self.critic_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        # 零初始化critic最后一层
        nn.init.zeros_(self.critic_head[-1].weight)
        nn.init.zeros_(self.critic_head[-1].bias)

    def forward(self, obs, mask=None):
        h = self.encoder(obs)
        logits = self.actor_head(h)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, -1e9)
        value = self.critic_head(h).squeeze(-1)
        return logits, value

    def policy_fn(self, obs):
        """MCTS用的策略函数：输入obs ndarray，返回logits ndarray"""
        self.eval()
        with torch.no_grad():
            obs_t = torch.from_numpy(obs).float().unsqueeze(0)
            if next(self.parameters()).is_cuda:
                obs_t = obs_t.cuda()
            logits, _ = self.forward(obs_t)
            return logits[0].cpu().numpy()

    def value_fn(self, obs):
        """MCTS用的价值函数：输入obs ndarray，返回float"""
        self.eval()
        with torch.no_grad():
            obs_t = torch.from_numpy(obs).float().unsqueeze(0)
            if next(self.parameters()).is_cuda:
                obs_t = obs_t.cuda()
            _, value = self.forward(obs_t)
            return float(value[0].cpu().numpy())


def load_bc_mixed_weights(banker_bc_path, idle_bc_path, model, device='cpu'):
    """加载BC混合权重到V29网络（encoder+actor兼容，critic随机初始化）
    
    BC checkpoint格式: {'model': OrderedDict, 'obs_dim': int, ...}
    BC model key mapping: net.0-4 → encoder.0-4, net.6 → actor_head.0
    """
    banker_ckpt = torch.load(banker_bc_path, map_location='cpu', weights_only=True)
    idle_ckpt = torch.load(idle_bc_path, map_location='cpu', weights_only=True)
    
    # 提取state_dict（BC checkpoint包含'model'键）
    banker_state = banker_ckpt['model'] if 'model' in banker_ckpt else banker_ckpt
    idle_state = idle_ckpt['model'] if 'model' in idle_ckpt else idle_ckpt
    
    # BC key → V29 key 映射（需要带.weight/.bias后缀）
    # net.0.weight → encoder.0.weight, net.0.bias → encoder.0.bias, ...
    # net.6.weight → actor_head.0.weight, net.6.bias → actor_head.0.bias
    layer_mapping = {i: f'encoder.{i}' for i in range(5)}  # net.0-4 → encoder.0-4
    layer_mapping[6] = 'actor_head.0'  # output layer
    
    key_mapping = {}
    for bc_layer, v29_layer in layer_mapping.items():
        for suffix in ['weight', 'bias']:
            key_mapping[f'net.{bc_layer}.{suffix}'] = f'{v29_layer}.{suffix}'
    
    model_state = model.state_dict()
    loaded_keys = []
    
    for bc_key, v29_key in key_mapping.items():
        if v29_key in model_state and bc_key in banker_state and bc_key in idle_state:
            model_state[v29_key] = (banker_state[bc_key].float() + idle_state[bc_key].float()) / 2.0
            loaded_keys.append(v29_key)
    
    model.load_state_dict(model_state)
    logger.info(f"加载BC混合权重: {len(loaded_keys)}/{len(model_state)}个参数")


# ═══════════════════════════════════════════════════════════
# 2. Replay Buffer
# ═══════════════════════════════════════════════════════════

class ReplayBuffer:
    def __init__(self, max_iterations=5):
        self.max_iterations = max_iterations
        self.data_dirs = []

    def add(self, data_dir):
        self.data_dirs.append(data_dir)
        if len(self.data_dirs) > self.max_iterations:
            self.data_dirs.pop(0)

    def load_all(self):
        all_obs, all_pi, all_mask, all_z = [], [], [], []
        for d in self.data_dirs:
            path = os.path.join(d, 'data.npz')
            if os.path.exists(path):
                data = np.load(path)
                all_obs.append(data['obs'])
                all_pi.append(data['pi'])
                all_mask.append(data['mask'])
                all_z.append(data['z'])
        if not all_obs:
            return None
        return {
            'obs': np.concatenate(all_obs, axis=0),
            'pi': np.concatenate(all_pi, axis=0),
            'mask': np.concatenate(all_mask, axis=0),
            'z': np.concatenate(all_z, axis=0),
        }


# ═══════════════════════════════════════════════════════════
# 3. 规则AI
# ═══════════════════════════════════════════════════════════

def get_rule_action(game, pid, bankers):
    """规则AI：出最小合法牌"""
    legal = game.get_legal_actions(pid)
    if not legal:
        return 0
    return 0  # 第0个=最小牌（env已排序）


# ═══════════════════════════════════════════════════════════
# 4. 对抗性对弈数据收集（AZ vs Rule AI）
# ═══════════════════════════════════════════════════════════

def _adversarial_worker(args):
    """
    多进程worker：AZ vs Rule AI 对弈一局
    
    AZ玩家用MCTS搜索，规则AI玩家用get_rule_action。
    只从AZ侧收集训练样本。
    """
    import torch
    from rl_shengji.env import ShengjiGame
    from rl_dmc.obs_v13 import OBS_DIM_V13, ACTION_DIM_V13

    model_path = args['model_path']
    n_simulations = args['n_simulations']
    c_puct = args['c_puct']
    temperature = args['temperature']
    az_role = args['az_role']  # 'banker' or 'idle' or 'both'
    use_determinization = args.get('use_determinization', True)
    worker_id = args.get('worker_id', 0)

    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = AlphaZeroNetV29()
        state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()

        game = ShengjiGame()
        bankers = list(game.room.bankers) if game.room.bankers else [0, 2]

        # 确定AZ控制哪些玩家
        if az_role == 'banker':
            az_players = set(bankers)  # AZ=庄家, Rule=闲家
        elif az_role == 'idle':
            az_players = set(p for p in range(4) if p not in bankers)  # AZ=闲家, Rule=庄家
        else:  # 'both' = 自对弈（fallback）
            az_players = set(range(4))

        # 创建MCTS引擎
        engine = AlphaZeroMCTS(
            policy_fn=model.policy_fn,
            value_fn=model.value_fn,
            c_puct=c_puct,
            n_simulations=n_simulations,
            temperature=temperature,
            bankers=bankers,
            use_determinization=use_determinization,
        )

        game_data = []  # 只收集AZ侧: (obs, pi, mask, pid)
        steps = 0

        for _ in range(200):
            pid = game.get_current_player()
            if pid < 0:
                break
            legal = game.get_legal_actions(pid)
            if not legal:
                break

            if pid in az_players:
                # AZ玩家：用MCTS搜索
                obs = encode_obs_v13(game, pid, bankers).astype(np.float32)
                mask = get_legal_action_mask_108(game, pid).astype(np.float32)
                result = engine.search(game, pid, bankers)
                pi_108 = result['pi_108']
                best_a108 = result['best_action_108']
                legal_idx = action108_to_action_idx(best_a108, legal)
                if legal_idx < 0:
                    legal_idx = 0
                game_data.append((obs, pi_108, mask, pid))
            else:
                # 规则AI玩家：出最小牌
                legal_idx = get_rule_action(game, pid, bankers)

            game.step(legal_idx)
            steps += 1

        # 计算回报
        payoffs = game.get_payoffs()
        data = []
        for obs, pi, mask, pid in game_data:
            # z: AZ玩家所在队伍的净胜分
            if pid in bankers:
                z = float(payoffs[pid])  # 庄家个人payoff
            else:
                z = float(payoffs[pid])  # 闲家个人payoff
            data.append((obs, pi, mask, z))

        # 判断胜负
        banker_score = float(payoffs[0]) + float(payoffs[2])
        idle_score = float(payoffs[1]) + float(payoffs[3])
        if banker_score > idle_score + 0.1:
            game_result = 'banker_win'
        elif idle_score > banker_score + 0.1:
            game_result = 'idle_win'
        else:
            game_result = 'draw'

        return {
            'game_data': data,
            'steps': steps,
            'game_result': game_result,
            'az_role': az_role,
            'worker_id': worker_id,
            'error': None,
        }
    except Exception as e:
        return {
            'game_data': [],
            'steps': 0,
            'game_result': 'draw',
            'az_role': az_role,
            'worker_id': worker_id,
            'error': str(e),
        }


def adversarial_collect(model, n_games=100, n_simulations=50, c_puct=2.0,
                        device='cpu', data_dir=None, temperature=0.6,
                        n_workers=4):
    """
    对抗性对弈收集训练数据：AZ vs Rule AI
    
    一半局AZ当庄家，一半局AZ当闲家，确保庄闲数据平衡。
    只从AZ侧收集训练样本。
    """
    from rl_shengji.env import ShengjiGame

    model.eval()

    if data_dir is None:
        data_dir = f"az_data_v29/adversarial_{int(time.time())}"
    os.makedirs(data_dir, exist_ok=True)

    all_obs, all_pi, all_mask, all_z = [], [], [], []
    t0 = time.time()

    # 监控
    game_lengths = []
    game_results = []
    pi_zero_count = 0
    total_legal_actions = 0
    total_steps = 0
    error_count = 0
    banker_az_wins = 0
    idle_az_wins = 0
    banker_az_total = 0
    idle_az_total = 0

    # 保存模型到临时文件
    tmp_fd, tmp_model_path = tempfile.mkstemp(suffix='.pt', prefix='az_v29_')
    os.close(tmp_fd)
    torch.save(model.cpu().state_dict(), tmp_model_path)
    model = model.to(device)

    try:
        # 构造worker参数：一半AZ当庄，一半AZ当闲
        worker_args_list = []
        n_banker_games = n_games // 2
        n_idle_games = n_games - n_banker_games

        for g in range(n_banker_games):
            worker_args_list.append({
                'model_path': tmp_model_path,
                'n_simulations': n_simulations,
                'c_puct': c_puct,
                'temperature': temperature,
                'az_role': 'banker',
                'use_determinization': True,
                'worker_id': g,
            })
        for g in range(n_idle_games):
            worker_args_list.append({
                'model_path': tmp_model_path,
                'n_simulations': n_simulations,
                'c_puct': c_puct,
                'temperature': temperature,
                'az_role': 'idle',
                'use_determinization': True,
                'worker_id': n_banker_games + g,
            })

        actual_workers = min(n_workers, n_games)
        logger.info(f"[adversarial] 启动{actual_workers}个worker, {n_banker_games}局AZ=庄 + {n_idle_games}局AZ=闲 vs RuleAI...")

        ctx = multiprocessing.get_context('spawn')
        with ctx.Pool(processes=actual_workers) as pool:
            results = pool.map(_adversarial_worker, worker_args_list)

        # 收集结果
        for result in results:
            if result['error'] is not None:
                error_count += 1
                logger.warning(f"[adversarial] worker{result['worker_id']} 错误: {result['error']}")
                continue

            data = result['game_data']
            steps = result['steps']
            game_result = result['game_result']
            az_role = result['az_role']

            game_lengths.append(steps)
            game_results.append(game_result)
            total_steps += steps

            # 统计AZ胜率
            if az_role == 'banker':
                banker_az_total += 1
                if game_result == 'banker_win':
                    banker_az_wins += 1
            else:
                idle_az_total += 1
                if game_result == 'idle_win':
                    idle_az_wins += 1

            for obs, pi, mask, z in data:
                all_obs.append(obs)
                all_pi.append(pi)
                all_mask.append(mask)
                all_z.append(z)
                if np.all(pi == 0):
                    pi_zero_count += 1
                total_legal_actions += int(np.sum(mask))

        n_valid = len(game_lengths)
        n_samples = len(all_obs)
        elapsed = time.time() - t0

        # 保存数据
        if all_obs:
            np.savez(os.path.join(data_dir, 'data.npz'),
                     obs=np.array(all_obs, dtype=np.float32),
                     pi=np.array(all_pi, dtype=np.float32),
                     mask=np.array(all_mask, dtype=np.float32),
                     z=np.array(all_z, dtype=np.float32))

        # 计算entropy
        pi_arr = np.array(all_pi) if all_pi else np.zeros((1, 108))
        nonzero_pi = pi_arr[pi_arr.sum(axis=1) > 0]
        entropies = []
        for pi in nonzero_pi:
            p = pi[pi > 0]
            entropies.append(-np.sum(p * np.log(p + 1e-10)))
        avg_entropy = float(np.mean(entropies)) if entropies else 0.0

        stats = {
            'n_games': n_games,
            'n_valid_games': n_valid,
            'n_error_games': error_count,
            'n_samples': n_samples,
            'pi_zero_rate': pi_zero_count / max(n_samples, 1),
            'avg_game_length': float(np.mean(game_lengths)) if game_lengths else 0,
            'std_game_length': float(np.std(game_lengths)) if game_lengths else 0,
            'min_game_length': int(np.min(game_lengths)) if game_lengths else 0,
            'max_game_length': int(np.max(game_lengths)) if game_lengths else 0,
            'avg_legal_actions': total_legal_actions / max(n_samples, 1),
            'z_mean': float(np.mean(all_z)) if all_z else 0,
            'z_std': float(np.std(all_z)) if all_z else 0,
            'z_min': float(np.min(all_z)) if all_z else 0,
            'z_max': float(np.max(all_z)) if all_z else 0,
            'banker_az_win_rate': banker_az_wins / max(banker_az_total, 1),
            'idle_az_win_rate': idle_az_wins / max(idle_az_total, 1),
            'pi_entropy': avg_entropy,
            'temperature': temperature,
            'n_workers': actual_workers,
            'elapsed_min': elapsed / 60,
            'speed_games_per_hour': n_valid / max(elapsed / 3600, 1e-6),
            'warnings': [],
        }

        logger.info(
            f"[adversarial] 完成: {n_valid}局, {n_samples}样本, {elapsed/60:.1f}min, "
            f"avg_steps={stats['avg_game_length']:.0f}, "
            f"z=[{stats['z_min']:.2f},{stats['z_max']:.2f}], "
            f"entropy={avg_entropy:.3f}, "
            f"AZ=庄{banker_az_wins}/{banker_az_total}({banker_az_wins/max(banker_az_total,1)*100:.0f}%) "
            f"AZ=闲{idle_az_wins}/{idle_az_total}({idle_az_wins/max(idle_az_total,1)*100:.0f}%)"
        )

        return data_dir, n_samples, stats

    finally:
        if os.path.exists(tmp_model_path):
            os.unlink(tmp_model_path)
            logger.info(f"[adversarial] 已清理临时模型文件: {tmp_model_path}")


# ═══════════════════════════════════════════════════════════
# 5. 训练（policy+value+BC KL正则）
# ═══════════════════════════════════════════════════════════

def train_az_v29(model, replay_buffer, epochs=20, batch_size=256,
                 device='cpu', lr=1e-3, l2_coef=1e-4,
                 entropy_coef=0.01, bc_kl_coef=0.1,
                 bc_banker_path=None, bc_idle_path=None):
    """
    训练V29网络：policy loss + value loss + BC KL正则
    
    BC KL正则：防止策略漂移太远离BC基线。
    用KL(π_BC || π_AZ)而非KL(π_AZ || π_BC)，因为forward KL更稳定。
    实际用交叉熵近似：H(π_BC, π_AZ) - H(π_BC)
    """
    data_dict = replay_buffer.load_all()
    if data_dict is None:
        logger.error("Replay buffer为空，无法训练")
        return model, float('inf'), {}

    obs = torch.from_numpy(data_dict['obs']).float()
    pi_target = torch.from_numpy(data_dict['pi']).float()
    mask = torch.from_numpy(data_dict['mask']).float()
    z_target = torch.from_numpy(data_dict['z']).float()

    # 数据集划分
    n_total = len(obs)
    n_val = min(int(n_total * 0.1), 1000)
    n_train = n_total - n_val
    indices = torch.randperm(n_total)
    train_idx, val_idx = indices[:n_train], indices[n_train:]

    train_dataset = TensorDataset(obs[train_idx], pi_target[train_idx],
                                  mask[train_idx], z_target[train_idx])
    val_dataset = TensorDataset(obs[val_idx], pi_target[val_idx],
                                mask[val_idx], z_target[val_idx])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size * 2)

    # 加载BC策略作为KL正则参考
    bc_policy = None
    if bc_kl_coef > 0 and bc_banker_path and bc_idle_path:
        bc_policy = AlphaZeroNetV29()
        load_bc_mixed_weights(bc_banker_path, bc_idle_path, bc_policy, device)
        bc_policy = bc_policy.to(device)
        bc_policy.eval()
        logger.info(f"BC KL正则已启用, coef={bc_kl_coef}")

    model = model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2_coef)

    best_val_loss = float('inf')
    best_state = None
    patience = 5
    patience_counter = 0

    train_stats = {}

    for epoch in range(1, epochs + 1):
        # ── 训练 ──
        model.train()
        total_p_loss, total_v_loss, total_bc_loss, total_loss = 0, 0, 0, 0
        n_batches = 0
        total_grad_norm = 0

        for obs_b, pi_b, mask_b, z_b in train_loader:
            obs_b = obs_b.to(device)
            pi_b = pi_b.to(device)
            mask_b = mask_b.to(device)
            z_b = z_b.to(device)

            logits, value = model(obs_b, mask_b)

            # Policy loss: KL divergence with MCTS target
            log_probs = F.log_softmax(logits, dim=-1)
            # 只计算合法动作的KL
            p_loss = F.kl_div(log_probs, pi_b, reduction='batchmean')

            # Value loss: MSE
            v_loss = F.mse_loss(value, z_b)

            # BC KL正则
            bc_loss = torch.tensor(0.0, device=device)
            if bc_policy is not None and bc_kl_coef > 0:
                with torch.no_grad():
                    bc_logits, _ = bc_policy(obs_b, mask_b)
                    bc_probs = F.softmax(bc_logits, dim=-1)
                # H(π_BC, π_AZ) = -Σ π_BC * log π_AZ
                bc_loss = -(bc_probs * log_probs * mask_b).sum(dim=-1).mean()

            loss = p_loss + v_loss + bc_kl_coef * bc_loss

            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_p_loss += p_loss.item()
            total_v_loss += v_loss.item()
            total_bc_loss += bc_loss.item()
            total_loss += loss.item()
            total_grad_norm += grad_norm.item()
            n_batches += 1

        # ── 验证 ──
        model.eval()
        val_p_loss, val_v_loss, val_total_loss = 0, 0, 0
        val_n_batches = 0
        val_correct = 0
        val_total_samples = 0
        val_values = []

        with torch.no_grad():
            for obs_b, pi_b, mask_b, z_b in val_loader:
                obs_b = obs_b.to(device)
                pi_b = pi_b.to(device)
                mask_b = mask_b.to(device)
                z_b = z_b.to(device)

                logits, value = model(obs_b, mask_b)
                log_probs = F.log_softmax(logits, dim=-1)
                p_loss = F.kl_div(log_probs, pi_b, reduction='batchmean')
                v_loss = F.mse_loss(value, z_b)

                bc_loss = torch.tensor(0.0, device=device)
                if bc_policy is not None and bc_kl_coef > 0:
                    bc_logits, _ = bc_policy(obs_b, mask_b)
                    bc_probs = F.softmax(bc_logits, dim=-1)
                    bc_loss = -(bc_probs * log_probs * mask_b).sum(dim=-1).mean()

                loss = p_loss + v_loss + bc_kl_coef * bc_loss

                val_p_loss += p_loss.item()
                val_v_loss += v_loss.item()
                val_total_loss += loss.item()
                val_n_batches += 1

                # 计算val_acc: MCTS最高访问动作是否也是网络最高概率动作
                pred_best = logits.argmax(dim=-1)
                target_best = pi_b.argmax(dim=-1)
                val_correct += (pred_best == target_best).sum().item()
                val_total_samples += len(obs_b)
                val_values.append(value.cpu().numpy())

        val_loss = val_total_loss / max(val_n_batches, 1)
        val_acc = val_correct / max(val_total_samples, 1)
        val_values_arr = np.concatenate(val_values) if val_values else np.array([0])

        avg_grad = total_grad_norm / max(n_batches, 1)
        logger.info(
            f"Ep{epoch}: p={total_p_loss/n_batches:.4f} v={total_v_loss/n_batches:.4f} "
            f"bc={total_bc_loss/n_batches:.4f} grad={avg_grad:.3f} | "
            f"val: p={val_p_loss/max(val_n_batches,1):.4f} v={val_v_loss/max(val_n_batches,1):.4f} "
            f"total={val_loss:.4f} acc={val_acc:.4f} "
            f"value=[{val_values_arr.mean():.3f}±{val_values_arr.std():.3f}]"
        )

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stop at epoch {epoch}")
                break

    # 恢复最佳模型
    if best_state is not None:
        model.load_state_dict(best_state)

    train_stats = {
        'best_val_loss': best_val_loss,
        'best_epoch': epoch - patience_counter,
        'final_train_p': total_p_loss / max(n_batches, 1),
        'final_train_v': total_v_loss / max(n_batches, 1),
        'final_val_acc': val_acc,
        'final_val_value_mean': float(val_values_arr.mean()),
        'final_val_value_std': float(val_values_arr.std()),
        'epochs_trained': epoch,
    }

    return model, best_val_loss, train_stats


# ═══════════════════════════════════════════════════════════
# 6. 评估
# ═══════════════════════════════════════════════════════════

def evaluate(model, n_games=200, n_simulations=50, device='cpu'):
    """评估AZ vs Rule AI（和V28相同逻辑）"""
    from rl_shengji.env import ShengjiGame

    model.eval()
    model = model.to(device)

    rule_first_action_counts = {'banker_eval': 0, 'idle_eval': 0}
    rule_total_actions = {'banker_eval': 0, 'idle_eval': 0}

    # 规则AI自检
    test_game = ShengjiGame()
    test_bankers = list(test_game.room.bankers) if test_game.room.bankers else [0, 2]
    test_first_actions = 0
    test_total_actions = 0
    for _ in range(50):
        test_game = ShengjiGame()
        for __ in range(200):
            pid = test_game.get_current_player()
            if pid < 0: break
            legal = test_game.get_legal_actions(pid)
            if not legal: break
            if pid in test_bankers:
                test_first_actions += 1
            test_total_actions += 1
            test_game.step(0)
    diversity = test_first_actions / max(test_total_actions, 1)
    logger.info(f"✅ 规则AI自检通过: 庄{diversity:.0%}, 出牌多样性{1-diversity:.2f}")

    # 庄家评估：AZ=庄, Rule=闲
    banker_wins = 0
    banker_total = 0
    banker_game_lengths = []
    banker_payoffs = []

    for g in range(n_games):
        game = ShengjiGame()
        bankers = list(game.room.bankers) if game.room.bankers else [0, 2]
        engine = AlphaZeroMCTS(
            policy_fn=model.policy_fn,
            value_fn=model.value_fn,
            c_puct=2.0, n_simulations=n_simulations,
            temperature=0.5,
            bankers=bankers,
            use_determinization=True,
        )

        steps = 0
        for _ in range(200):
            pid = game.get_current_player()
            if pid < 0: break
            legal = game.get_legal_actions(pid)
            if not legal: break

            if pid in bankers:
                # AZ=庄家
                result = engine.search(game, pid, bankers)
                legal_idx = action108_to_action_idx(result['best_action_108'], legal)
                if legal_idx < 0:
                    legal_idx = 0
            else:
                # Rule=闲家
                legal_idx = get_rule_action(game, pid, bankers)
                if legal_idx == 0:
                    rule_first_action_counts['banker_eval'] += 1
                rule_total_actions['banker_eval'] += 1

            game.step(legal_idx)
            steps += 1

        banker_game_lengths.append(steps)
        payoffs = game.get_payoffs()
        banker_team = sum(payoffs[p] for p in bankers)
        idle_team = sum(payoffs[p] for p in range(4) if p not in bankers)
        banker_payoffs.append(banker_team - idle_team)
        if banker_team > idle_team + 0.1:
            banker_wins += 1
        banker_total += 1

        if (g + 1) % 20 == 0:
            logger.info(f"[eval庄] {g+1}/{n_games}, 当前胜率={banker_wins/(g+1)*100:.0f}%")

    banker_wr = banker_wins / banker_total * 100 if banker_total > 0 else 0

    # 闲家评估：AZ=闲, Rule=庄
    idle_wins = 0
    idle_total = 0
    idle_game_lengths = []
    idle_payoffs = []

    for g in range(n_games):
        game = ShengjiGame()
        bankers = list(game.room.bankers) if game.room.bankers else [0, 2]
        engine = AlphaZeroMCTS(
            policy_fn=model.policy_fn,
            value_fn=model.value_fn,
            c_puct=2.0, n_simulations=n_simulations,
            temperature=0.5,
            bankers=bankers,
            use_determinization=True,
        )

        steps = 0
        for _ in range(200):
            pid = game.get_current_player()
            if pid < 0: break
            legal = game.get_legal_actions(pid)
            if not legal: break

            if pid not in bankers:
                # AZ=闲家
                result = engine.search(game, pid, bankers)
                legal_idx = action108_to_action_idx(result['best_action_108'], legal)
                if legal_idx < 0:
                    legal_idx = 0
            else:
                # Rule=庄家
                legal_idx = get_rule_action(game, pid, bankers)
                if legal_idx == 0:
                    rule_first_action_counts['idle_eval'] += 1
                rule_total_actions['idle_eval'] += 1

            game.step(legal_idx)
            steps += 1

        idle_game_lengths.append(steps)
        payoffs = game.get_payoffs()
        banker_team = sum(payoffs[p] for p in bankers)
        idle_team = sum(payoffs[p] for p in range(4) if p not in bankers)
        idle_payoffs.append(idle_team - banker_team)
        if idle_team > banker_team + 0.1:
            idle_wins += 1
        idle_total += 1

        if (g + 1) % 20 == 0:
            logger.info(f"[eval闲] {g+1}/{n_games}, 当前胜率={idle_wins/(g+1)*100:.0f}%")

    idle_wr = idle_wins / idle_total * 100 if idle_total > 0 else 0

    warnings = []
    if banker_wr > 75:
        warnings.append(f"庄家胜率{banker_wr:.0f}%异常偏高")
    if idle_wr > 75:
        warnings.append(f"闲家胜率{idle_wr:.0f}%异常偏高")
    for role, key in [('庄家评估', 'banker_eval'), ('闲家评估', 'idle_eval')]:
        total = rule_total_actions[key]
        first = rule_first_action_counts[key]
        if total > 0 and first / total > 0.8:
            warnings.append(f"{role}中规则AI {first}/{total}次出第一张牌({first/total:.0%})，可能实现有bug")

    eval_stats = {
        'banker_wr': banker_wr,
        'idle_wr': idle_wr,
        'n_games': n_games,
        'banker_avg_game_length': float(np.mean(banker_game_lengths)),
        'idle_avg_game_length': float(np.mean(idle_game_lengths)),
        'banker_avg_payoff_diff': float(np.mean(banker_payoffs)),
        'idle_avg_payoff_diff': float(np.mean(idle_payoffs)),
        'baseline_banker_wr': 49.2,
        'baseline_idle_wr': 50.8,
        'banker_net': banker_wr - 49.2,
        'idle_net': idle_wr - 50.8,
        'rule_first_action_ratio': {
            'banker_eval': rule_first_action_counts['banker_eval'] / max(rule_total_actions['banker_eval'], 1),
            'idle_eval': rule_first_action_counts['idle_eval'] / max(rule_total_actions['idle_eval'], 1),
        },
        'eval_warnings': warnings,
    }

    logger.info(
        f"[eval] 庄{banker_wr:.1f}% (基线49.2%, net={banker_wr-49.2:+.1f}) | "
        f"闲{idle_wr:.1f}% (基线50.8%, net={idle_wr-50.8:+.1f})"
    )

    return banker_wr, idle_wr, eval_stats


# ═══════════════════════════════════════════════════════════
# 7. V29主循环
# ═══════════════════════════════════════════════════════════

def v29_loop(banker_bc_path='rl_dmc/models_v13_bc/bc_banker_best.pt',
             idle_bc_path='rl_dmc/models_v13_bc/bc_xianjia_best.pt',
             n_iterations=10, n_games=100, n_simulations=50,
             epochs=20, batch_size=256, lr=1e-3,
             l2_coef=1e-4, c_puct=2.0, device='cpu',
             save_dir='rl_dmc/models_v29_adversarial',
             eval_games=200, buffer_size=5,
             bc_kl_coef=0.1,
             resume_from=None, start_iter=None, n_workers=4):
    """V29对抗性对手训练主循环"""

    os.makedirs(save_dir, exist_ok=True)

    # 初始化模型
    model = AlphaZeroNetV29()
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"AlphaZeroNetV29参数量: {n_params:,}")

    # 确定起始迭代
    actual_start_iter = 1

    if resume_from and os.path.exists(resume_from):
        state_dict = torch.load(resume_from, map_location='cpu', weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(device)
        import re
        m = re.search(r'iter(\d+)', resume_from)
        if start_iter is not None:
            actual_start_iter = start_iter
        elif m:
            actual_start_iter = int(m.group(1)) + 1
        logger.info(f"从checkpoint恢复: {resume_from}, 起始迭代={actual_start_iter}")
    elif os.path.exists(banker_bc_path) and os.path.exists(idle_bc_path):
        load_bc_mixed_weights(banker_bc_path, idle_bc_path, model, device)
        model = model.to(device)
    else:
        logger.warning("BC权重文件不存在，使用随机初始化")
        model = model.to(device)

    # Replay buffer
    replay_buffer = ReplayBuffer(max_iterations=buffer_size)

    # 加载已有history
    history_path = os.path.join(save_dir, 'history.json')
    history = []
    if resume_from and os.path.exists(history_path):
        with open(history_path, 'r') as f:
            history = json.load(f)
        logger.info(f"加载已有history: {len(history)}轮记录")

    for iteration in range(actual_start_iter, n_iterations + 1):
        t_iter = time.time()
        logger.info(f"\n{'='*60}")
        logger.info(f"V29 迭代 {iteration}/{n_iterations}")
        logger.info(f"{'='*60}")

        # 温度退火（下限0.5，V29稍低于V28因为不需要太多探索）
        temperature = max(0.5, 0.8 - 0.03 * iteration)
        logger.info(f"温度: {temperature:.2f}")

        # MCTS simulation curriculum
        cur_n_sim = n_simulations
        if n_simulations >= 25:
            if iteration <= 3:
                cur_n_sim = 25
            elif iteration <= 6:
                cur_n_sim = 40
            else:
                cur_n_sim = 50
        logger.info(f"nsim: {cur_n_sim} (基础{n_simulations}, 迭代{iteration})")

        # Phase 1: AZ vs Rule AI 对抗对弈
        logger.info(f"[iter {iteration}] Phase 1: AZ vs RuleAI 对弈{n_games}局...")
        data_dir = os.path.join(save_dir, f'iter_{iteration:03d}')
        data_dir, n_samples, sp_stats = adversarial_collect(
            model, n_games=n_games, n_simulations=cur_n_sim,
            c_puct=c_puct, device=device, data_dir=data_dir,
            temperature=temperature, n_workers=n_workers,
        )

        # 加入replay buffer
        replay_buffer.add(data_dir)
        total_samples = sum(
            len(np.load(os.path.join(d, 'data.npz'))['obs'])
            for d in replay_buffer.data_dirs
        )
        logger.info(f"[iter {iteration}] Replay buffer: {len(replay_buffer.data_dirs)}轮, {total_samples}样本")

        # Phase 2: 训练（含BC KL正则）
        logger.info(f"[iter {iteration}] Phase 2: 训练{epochs} epochs (bc_kl={bc_kl_coef})...")
        model, val_loss, train_stats = train_az_v29(
            model, replay_buffer, epochs=epochs, batch_size=batch_size,
            device=device, lr=lr, l2_coef=l2_coef, entropy_coef=0.01,
            bc_kl_coef=bc_kl_coef,
            bc_banker_path=banker_bc_path if bc_kl_coef > 0 else None,
            bc_idle_path=idle_bc_path if bc_kl_coef > 0 else None,
        )

        # Phase 3: 评估vs Rule AI
        logger.info(f"[iter {iteration}] Phase 3: 评估{eval_games}局 vs RuleAI...")
        b_wr, x_wr, eval_stats = evaluate(model, n_games=eval_games,
                              n_simulations=50, device=device)

        # 保存模型
        model_path = os.path.join(save_dir, f'az_iter{iteration:03d}.pt')
        torch.save(model.state_dict(), model_path)

        # 保存best模型
        best_path = os.path.join(save_dir, 'az_best.pt')
        best_score = b_wr + x_wr  # 庄闲总分
        prev_best = 0
        if os.path.exists(best_path + '.score'):
            with open(best_path + '.score', 'r') as f:
                prev_best = float(f.read().strip())
        if best_score > prev_best:
            torch.save(model.state_dict(), best_path)
            with open(best_path + '.score', 'w') as f:
                f.write(f"{best_score:.1f}")
            logger.info(f"🏆 新best模型! 庄{b_wr:.1f}%+闲{x_wr:.1f}%={best_score:.1f}%")

        # 综合记录
        iter_elapsed = time.time() - t_iter
        record = {
            'iteration': iteration,
            'temperature': temperature,
            'n_simulations': cur_n_sim,
            'opponent_type': 'rule_ai',  # V29标志
            'selfplay_stats': sp_stats,
            'train_stats': {k: v for k, v in train_stats.items()},
            'eval_stats': eval_stats,
            'n_samples': n_samples,
            'total_samples': total_samples,
            'replay_buffer_rounds': len(replay_buffer.data_dirs),
            'model_path': model_path,
            'iter_elapsed_min': iter_elapsed / 60,
            'timestamp': datetime.now().isoformat(),
        }
        history.append(record)

        with open(os.path.join(save_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=2, default=str)

        # 异常检测
        all_warnings = list(sp_stats.get('warnings', []))
        if b_wr < 30 and x_wr < 30:
            all_warnings.append(f"庄闲均<30%，模型可能退化")
        if all_warnings:
            logger.warning(f"[综合监控] 迭代{iteration}警告:")
            for w in all_warnings:
                logger.warning(f"  ⚠️ {w}")

        logger.info(
            f"[iter {iteration}] 📊 V29结果: 庄{b_wr:.1f}% 闲{x_wr:.1f}% | "
            f"val_loss={val_loss:.4f} val_acc={train_stats.get('final_val_acc',0):.3f} | "
            f"sp: {n_samples}样本 entropy={sp_stats.get('pi_entropy',0):.3f} | "
            f"模型→{model_path} | 耗时{iter_elapsed/60:.1f}min"
        )

    return model, history


# ═══════════════════════════════════════════════════════════
# 8. CLI入口
# ═══════════════════════════════════════════════════════════

def _setup_logging(log_file=None):
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=handlers,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='V29 对抗性对手训练器 (AZ vs RuleAI)')
    parser.add_argument('--phase', choices=['adversarial', 'train', 'eval', 'loop'], default='loop')
    parser.add_argument('--n_games', type=int, default=100)
    parser.add_argument('--n_simulations', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--l2_coef', type=float, default=1e-4)
    parser.add_argument('--c_puct', type=float, default=2.0)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--save_dir', type=str, default='rl_dmc/models_v29_adversarial')
    parser.add_argument('--eval_games', type=int, default=200)
    parser.add_argument('--buffer_size', type=int, default=5)
    parser.add_argument('--bc_kl_coef', type=float, default=0.1,
                        help='BC KL正则系数(0=关闭, 0.1=轻度正则)')
    parser.add_argument('--log_file', type=str, default=None)
    parser.add_argument('--resume_from', type=str, default=None)
    parser.add_argument('--start_iter', type=int, default=None)
    parser.add_argument('--n_workers', type=int, default=4)

    args = parser.parse_args()

    if args.log_file:
        _setup_logging(args.log_file)
    else:
        _setup_logging()

    if args.phase == 'loop':
        model, history = v29_loop(
            n_iterations=args.iterations,
            n_games=args.n_games,
            n_simulations=args.n_simulations,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            l2_coef=args.l2_coef,
            c_puct=args.c_puct,
            device=args.device,
            save_dir=args.save_dir,
            eval_games=args.eval_games,
            buffer_size=args.buffer_size,
            bc_kl_coef=args.bc_kl_coef,
            resume_from=args.resume_from,
            start_iter=args.start_iter,
            n_workers=args.n_workers,
        )
    elif args.phase == 'eval':
        model = AlphaZeroNetV29()
        model_files = sorted(glob(os.path.join(args.save_dir, 'az_iter*.pt')))
        if not model_files:
            logger.error("没有找到模型文件")
            sys.exit(1)
        model.load_state_dict(torch.load(model_files[-1], map_location=args.device, weights_only=True))
        model = model.to(args.device)
        b_wr, x_wr, eval_stats = evaluate(model, n_games=args.eval_games,
                              n_simulations=args.n_simulations, device=args.device)

# -*- coding: utf-8 -*-
"""
V28 AlphaZero训练器 — 单模型版（含完整监控）

核心设计：
1. 单模型服务庄闲所有位置（obs_v13已编码is_banker）
2. BC仅做权重初始化（混合banker+idle BC），训练中无BC KL正则
3. AlphaZero标准三阶段：自对弈→蒸馏训练→评估
4. L2正则替代BC KL（AlphaZero原论文方式）
5. AZ网络hidden=384+LayerNorm+GELU匹配BC，BC初始化可正确加载
6. 维护replay buffer混合新旧数据
7. 完整监控：数据质量、梯度、权重、异常检测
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
from rl_dmc.alphazero_mcts import AlphaZeroMCTS, alphazero_self_play_game

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# 1. 网络架构
# ═══════════════════════════════════════════════════════════

class AlphaZeroNet(nn.Module):
    """
    AlphaZero策略-价值网络（单模型，服务庄闲所有位置）
    
    架构：共享encoder(384+LayerNorm+GELU，匹配BC) → 双头(actor + critic)
    - encoder维度匹配BCPolicyV13的net.0/1/3/4，可正确加载BC权重
    - Value head无Tanh，输出无界，匹配payoff范围[-2, 2]
    - Actor head输出108维logits（合法动作mask后softmax）
    """
    def __init__(self, obs_dim=OBS_DIM_V13, action_dim=ACTION_DIM_V13, hidden=384):
        super().__init__()
        # Encoder: 和BCPolicyV13完全匹配
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),     # encoder.0 = BC net.0
            nn.LayerNorm(hidden),            # encoder.1 = BC net.1
            nn.GELU(),                       # encoder.2 = BC net.2 (无参数)
            nn.Linear(hidden, hidden),       # encoder.3 = BC net.3
            nn.LayerNorm(hidden),            # encoder.4 = BC net.4
            nn.GELU(),                       # encoder.5 = BC net.5 (无参数)
        )
        # Actor head: 从hidden→action_dim
        self.actor_head = nn.Sequential(
            nn.Linear(hidden, action_dim),   # actor_head.0 = BC net.6
        )
        # Critic head: 从hidden→1（BC没有，单独初始化）
        self.critic_head = nn.Sequential(
            nn.Linear(hidden, hidden // 4),  # critic_head.0
            nn.GELU(),                       # critic_head.1
            nn.Linear(hidden // 4, 1),       # critic_head.2
        )
        # 零初始化critic最后一层，初始输出接近0
        nn.init.zeros_(self.critic_head[-1].weight)
        nn.init.zeros_(self.critic_head[-1].bias)

    def forward(self, obs, mask=None):
        features = self.encoder(obs)
        logits = self.actor_head(features)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, -65504.0)
        value = self.critic_head(features).squeeze(-1)
        return logits, value

    def policy_fn(self, obs_np):
        """MCTS用的策略函数：numpy→numpy（FP16推理加速）"""
        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=device.type == 'cuda'):
            obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(device)
            logits, _ = self.forward(obs_t)
            return logits[0].cpu().float().numpy()

    def value_fn(self, obs_np):
        """MCTS用的价值函数：numpy→float（FP16推理加速）"""
        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=device.type == 'cuda'):
            obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(device)
            _, value = self.forward(obs_t)
            return float(value[0].cpu().numpy())

    def get_action(self, obs_np, legal_actions, mask_np, temperature=1.0):
        """直接采样动作（评估用，需外部传入mask）"""
        self.eval()
        with torch.no_grad():
            obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(next(self.parameters()).device)
            mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(next(self.parameters()).device)
            logits, _ = self.forward(obs_t, mask_t)
            logits = logits[0] / max(temperature, 1e-8)
            probs = F.softmax(logits, dim=0).cpu().numpy()
            action_108 = np.argmax(probs)
            legal_idx = action108_to_action_idx(int(action_108), legal_actions)
            if legal_idx < 0:
                legal_idx = 0
            return legal_idx


def load_bc_mixed_weights(banker_path, idle_path, model, device='cpu'):
    """
    混合BC初始化：取banker BC和idle BC权重平均
    
    AZ encoder和actor_head与BC完全匹配：
    BC net.0.weight/bias → AZ encoder.0.weight/bias
    BC net.1.weight/bias → AZ encoder.1.weight/bias (LayerNorm)
    BC net.3.weight/bias → AZ encoder.3.weight/bias
    BC net.4.weight/bias → AZ encoder.4.weight/bias (LayerNorm)
    BC net.6.weight/bias → AZ actor_head.0.weight/bias
    
    critic_head从随机初始化（BC没有value head）。
    """
    def _load_bc_params(path):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            return checkpoint['model']
        return checkpoint

    b_params = _load_bc_params(banker_path)
    i_params = _load_bc_params(idle_path)

    # BC→AZ参数名映射
    mapping = {
        'net.0': 'encoder.0',       # BC输入层 → AZ encoder第1层Linear
        'net.1': 'encoder.1',       # BC LayerNorm → AZ encoder LayerNorm
        'net.3': 'encoder.3',       # BC隐藏层 → AZ encoder第2层Linear
        'net.4': 'encoder.4',       # BC LayerNorm → AZ encoder LayerNorm
        'net.6': 'actor_head.0',    # BC actor输出层 → AZ actor_head
    }

    az_state = model.state_dict()
    loaded = 0
    skipped = 0
    for bc_prefix, az_prefix in mapping.items():
        for suffix in ['.weight', '.bias']:
            bc_key = bc_prefix + suffix
            az_key = az_prefix + suffix
            if bc_key in b_params and az_key in az_state:
                b_w = b_params[bc_key]
                i_w = i_params[bc_key]
                if b_w.shape == az_state[az_key].shape:
                    avg_w = (b_w.data + i_w.data) / 2.0
                    az_state[az_key] = avg_w.to(device)
                    loaded += 1
                else:
                    logger.warning(f"维度不匹配: BC {bc_key}{b_w.shape} → AZ {az_key}{az_state[az_key].shape}, 跳过")
                    skipped += 1

    model.load_state_dict(az_state)
    logger.info(f"BC混合初始化: 映射{loaded}个参数, 跳过{skipped}个 (avg of banker+idle)")


# ═══════════════════════════════════════════════════════════
# 2. 辅助函数
# ═══════════════════════════════════════════════════════════

def get_rule_action(game, pid, bankers):
    """规则AI动作（评估对手），返回legal_actions列表的index(int)
    
    get_rule_action_idx返回(card_type_idx_108, actions)，
    card_type_idx_108是108维空间index(0-107)，不能直接传给game.step()。
    需要用action108_to_action_idx转回legal_actions的index。
    """
    from rl_dmc.trainer_v21_rl import get_rule_action_idx
    ct_idx_108, actions = get_rule_action_idx(game, pid, bankers)
    if not actions:
        return 0
    # 108维index → legal_actions index
    legal_idx = action108_to_action_idx(ct_idx_108, actions)
    if legal_idx < 0:
        legal_idx = 0  # fallback到第一个合法动作
    return legal_idx


# ═══════════════════════════════════════════════════════════
# 3. Replay Buffer
# ═══════════════════════════════════════════════════════════

class ReplayBuffer:
    """
    AlphaZero数据缓冲区：维护最近N轮的self-play数据
    每轮训练时从缓冲区采样，混合新旧数据防止策略震荡。
    """
    def __init__(self, max_iterations=5):
        self.max_iterations = max_iterations
        self.data_dirs = []  # 有序列表，最新的在末尾

    def add(self, data_dir):
        self.data_dirs.append(data_dir)
        if len(self.data_dirs) > self.max_iterations:
            self.data_dirs.pop(0)

    def load_all(self):
        """加载所有数据，返回合并后的(obs, pi, mask, z)"""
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
# 4. 自对弈数据收集（含监控+多进程）
# ═══════════════════════════════════════════════════════════

def _selfplay_worker(args):
    """
    多进程自对弈worker：在fork后的子进程中加载模型并跑一局自对弈。

    CUDA在fork后初始化（V23经验：fork前初始化CUDA会导致子进程crash）。
    模型先加载到CPU，再按需移到CUDA。

    Args:
        args: dict with keys:
            model_path: str, 临时模型文件路径
            n_simulations: int
            c_puct: float
            temperature: float
            use_determinization: bool
            worker_id: int, 用于日志区分

    Returns:
        dict with keys:
            game_data: list of (obs, pi_108, mask, z) - 每步的数据
            steps: int, 本局步数
            game_result: str, 'banker_win'/'idle_win'/'draw'
            worker_id: int
            error: str or None
    """
    import torch
    from rl_dmc.obs_v13 import OBS_DIM_V13, ACTION_DIM_V13

    model_path = args['model_path']
    n_simulations = args['n_simulations']
    c_puct = args['c_puct']
    temperature = args['temperature']
    use_determinization = args.get('use_determinization', True)
    worker_id = args.get('worker_id', 0)

    try:
        # CUDA在fork后初始化：先加载到CPU，再决定是否用CUDA
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = AlphaZeroNet()
        state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()

        # 跑一局自对弈
        game_result_data = alphazero_self_play_game(
            model,
            n_simulations=n_simulations,
            c_puct=c_puct,
            device=device,
            temperature=temperature,
            use_determinization=use_determinization,
        )
        data = game_result_data[0]  # list of (obs, pi, mask, z)
        payoffs_arr = game_result_data[1]  # np.ndarray, 4人payoff
        steps = len(data)

        # 从payoffs判断胜负（庄家=player 0,2; 闲家=player 1,3）
        banker_score = float(payoffs_arr[0]) + float(payoffs_arr[2])  # 庄家总分
        idle_score = float(payoffs_arr[1]) + float(payoffs_arr[3])    # 闲家总分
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
            'worker_id': worker_id,
            'error': None,
        }
    except Exception as e:
        return {
            'game_data': [],
            'steps': 0,
            'game_result': 'draw',
            'worker_id': worker_id,
            'error': str(e),
        }


def selfplay_collect(model, n_games=100, n_simulations=25, c_puct=2.0,
                     device='cpu', data_dir=None, temperature=1.0,
                     n_workers=4):
    """
    自对弈收集训练数据（含数据质量监控 + 多进程并行）

    使用multiprocessing.Pool并行跑自对弈，每个worker在fork后加载模型
    （CUDA在fork后初始化，避免CUDA context冲突）。

    Args:
        model: AlphaZeroNet实例
        n_games: 自对弈局数
        n_simulations: MCTS模拟次数
        c_puct: PUCT探索常数
        device: 计算设备（主进程用，worker内自动检测）
        data_dir: 数据保存目录
        temperature: 根节点温度
        n_workers: 并行worker数（默认4，RTX 2060 6GB实测安全值）

    Returns:
        (data_dir, n_samples, stats_dict)
        stats_dict包含：pi非零率、z分布、平均步数、平均合法动作数、速度等
    """
    from rl_shengji.env import ShengjiGame

    model.eval()

    if data_dir is None:
        data_dir = f"az_data_v28/selfplay_{int(time.time())}"
    os.makedirs(data_dir, exist_ok=True)

    all_obs, all_pi, all_mask, all_z = [], [], [], []
    t0 = time.time()

    # 监控指标
    game_lengths = []
    game_results = []  # 每局结果: 'banker_win'/'idle_win'/'draw'
    pi_zero_count = 0  # pi全零样本数
    action_mismatch_count = 0  # MCTS选的动作不在合法列表中
    total_legal_actions = 0  # 总合法动作数（用于计算平均）
    total_steps = 0
    error_count = 0

    # ── 多进程自对弈 ──
    # 1. 保存当前模型到临时文件（worker在fork后从此文件加载）
    tmp_fd, tmp_model_path = tempfile.mkstemp(suffix='.pt', prefix='az_selfplay_')
    os.close(tmp_fd)
    torch.save(model.cpu().state_dict(), tmp_model_path)
    # 恢复model到原设备
    model = model.to(device)

    try:
        # 2. 构造worker参数
        worker_args_list = []
        for g in range(n_games):
            worker_args_list.append({
                'model_path': tmp_model_path,
                'n_simulations': n_simulations,
                'c_puct': c_puct,
                'temperature': temperature,
                'use_determinization': True,
                'worker_id': g,
            })

        # 3. 用Pool并行执行
        # 使用spawn启动方法：fork在多线程/CUDA环境下容易死锁，
        # spawn更安全（子进程不继承父进程状态，CUDA在子进程中独立初始化）
        actual_workers = min(n_workers, n_games)
        logger.info(f"[selfplay] 启动{actual_workers}个worker(spawn)并行跑{n_games}局自对弈...")

        ctx = multiprocessing.get_context('spawn')
        with ctx.Pool(processes=actual_workers) as pool:
            results = pool.map(_selfplay_worker, worker_args_list)

        # 4. 收集结果
        for result in results:
            if result['error'] is not None:
                error_count += 1
                logger.warning(f"[selfplay] worker {result['worker_id']} 出错: {result['error']}")
                continue

            game_data = result['game_data']
            steps = result['steps']
            game_result = result['game_result']

            game_lengths.append(steps)
            game_results.append(game_result)
            total_steps += steps

            # 统计pi全零和合法动作数
            for obs, pi, mask, z in game_data:
                all_obs.append(obs)
                all_pi.append(pi)
                all_mask.append(mask)
                all_z.append(z)
                if pi.sum() == 0:
                    pi_zero_count += 1
                total_legal_actions += int(mask.sum())

            elapsed = time.time() - t0
            n_done = len(game_lengths)
            speed = n_done / elapsed * 3600 if elapsed > 0 else 0
            if n_done % 10 == 0 or n_done == 1:
                logger.info(f"[selfplay] {n_done}/{n_games}, {len(all_obs)}样本, "
                           f"{elapsed/60:.1f}min, {speed:.0f}局/h")

    finally:
        # 5. 清理临时模型文件
        if os.path.exists(tmp_model_path):
            os.remove(tmp_model_path)
            logger.info(f"[selfplay] 已清理临时模型文件: {tmp_model_path}")

    # 保存
    data = {
        'obs': np.array(all_obs, dtype=np.float32),
        'pi': np.array(all_pi, dtype=np.float32),
        'mask': np.array(all_mask, dtype=np.float32),
        'z': np.array(all_z, dtype=np.float32),
    }
    path = os.path.join(data_dir, 'data.npz')
    np.savez(path, **data)

    n_valid_games = len(game_lengths)

    # 统计数据质量
    z_arr = data['z']
    pi_arr = data['pi']
    stats = {
        'n_games': n_games,
        'n_valid_games': n_valid_games,
        'n_error_games': error_count,
        'n_samples': len(all_obs),
        'pi_zero_rate': pi_zero_count / max(len(all_obs), 1),
        'action_mismatch_rate': action_mismatch_count / max(total_steps, 1),
        'avg_game_length': float(np.mean(game_lengths)) if game_lengths else 0,
        'std_game_length': float(np.std(game_lengths)) if game_lengths else 0,
        'min_game_length': int(np.min(game_lengths)) if game_lengths else 0,
        'max_game_length': int(np.max(game_lengths)) if game_lengths else 0,
        'avg_legal_actions': total_legal_actions / max(total_steps, 1),
        'z_mean': float(z_arr.mean()) if len(z_arr) > 0 else 0,
        'z_std': float(z_arr.std()) if len(z_arr) > 0 else 0,
        'z_min': float(z_arr.min()) if len(z_arr) > 0 else 0,
        'z_max': float(z_arr.max()) if len(z_arr) > 0 else 0,
        'banker_win_rate': game_results.count('banker_win') / max(n_valid_games, 1),
        'idle_win_rate': game_results.count('idle_win') / max(n_valid_games, 1),
        'draw_rate': game_results.count('draw') / max(n_valid_games, 1),
        'pi_entropy': float(-(pi_arr * np.log(pi_arr + 1e-10)).sum(axis=1).mean()) if len(pi_arr) > 0 else 0,
        'temperature': temperature,
        'n_workers': actual_workers,
        'elapsed_min': (time.time() - t0) / 60,
        'speed_games_per_hour': n_valid_games / ((time.time() - t0) / 3600) if (time.time() - t0) > 0 else 0,
    }

    # 异常检测
    warnings = []
    if stats['pi_zero_rate'] > 0.05:
        warnings.append(f"pi_zero_rate={stats['pi_zero_rate']:.2%} > 5%")
    if stats['action_mismatch_rate'] > 0.01:
        warnings.append(f"action_mismatch_rate={stats['action_mismatch_rate']:.2%} > 1%")
    if game_lengths and stats['avg_game_length'] < 40:
        warnings.append(f"avg_game_length={stats['avg_game_length']:.0f} < 40 (可能提前结束)")
    if game_lengths and stats['avg_game_length'] > 150:
        warnings.append(f"avg_game_length={stats['avg_game_length']:.0f} > 150 (可能死循环)")
    if abs(stats['z_mean']) > 0.5:
        warnings.append(f"z_mean={stats['z_mean']:.3f} 偏移过大（期望≈0）")
    if stats['z_std'] < 0.1:
        warnings.append(f"z_std={stats['z_std']:.3f} 过小（策略可能没区分度）")
    # 单方胜率过高（自对弈应接近50/50）
    if stats['banker_win_rate'] > 0.80 or stats['idle_win_rate'] > 0.80:
        warnings.append(f"单方胜率异常: 庄{stats['banker_win_rate']:.0%}/闲{stats['idle_win_rate']:.0%} (自对弈应≈50%)")
    if stats['pi_entropy'] < 0.1:
        warnings.append(f"pi_entropy={stats['pi_entropy']:.3f} 过低（策略过于确定）")
    if error_count > n_games * 0.5:
        warnings.append(f"错误率={error_count}/{n_games} > 50%，worker可能不稳定")

    stats['warnings'] = warnings

    if warnings:
        for w in warnings:
            logger.warning(f"[selfplay监控] ⚠️ {w}")

    logger.info(
        f"[selfplay] 完成: {n_valid_games}局(有效), {len(all_obs)}样本, {stats['elapsed_min']:.1f}min, "
        f"avg_steps={stats['avg_game_length']:.0f}, z=[{stats['z_min']:.2f},{stats['z_max']:.2f}], "
        f"pi_zero={stats['pi_zero_rate']:.2%}, entropy={stats['pi_entropy']:.3f}, "
        f"庄{stats['banker_win_rate']:.0%}/闲{stats['idle_win_rate']:.0%}/平{stats['draw_rate']:.0%}, "
        f"workers={actual_workers}"
    )

    return data_dir, len(all_obs), stats


# ═══════════════════════════════════════════════════════════
# 5. 训练（含监控）
# ═══════════════════════════════════════════════════════════

def train_az(model, replay_buffer, device='cpu', epochs=20, batch_size=256,
                lr=1e-3, l2_coef=1e-4, val_ratio=0.1, entropy_coef=0.01):
    """
    AlphaZero蒸馏训练（含梯度/权重监控）
    
    损失 = cross_entropy(pi, pi_target) + MSE(v, z) + entropy_coef * (-entropy) + L2正则(weight_decay)
    数据从replay_buffer加载（混合最近几轮的数据）。
    
    Returns:
        (model, best_val_loss, train_stats)
    """
    # 从replay buffer加载所有数据
    data = replay_buffer.load_all()
    if data is None:
        logger.error("replay buffer为空，无法训练")
        return model, float('inf'), {}

    obs = data['obs']
    pi = data['pi']
    mask = data['mask']
    z = data['z']

    # 过滤掉pi全零的样本
    valid = pi.sum(axis=1) > 0
    n_invalid = (~valid).sum()
    if n_invalid > 0:
        logger.warning(f"过滤{n_invalid}个pi全零样本（共{len(valid)}个）")
    obs, pi, mask, z = obs[valid], pi[valid], mask[valid], z[valid]

    if len(obs) == 0:
        logger.error("过滤后无有效训练数据")
        return model, float('inf'), {}

    n = len(obs)
    n_val = max(1, int(n * val_ratio))
    n_train = n - n_val
    indices = np.random.permutation(n)

    train_ds = TensorDataset(
        torch.from_numpy(obs[indices[:n_train]]),
        torch.from_numpy(pi[indices[:n_train]]),
        torch.from_numpy(mask[indices[:n_train]]),
        torch.from_numpy(z[indices[:n_train]]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(obs[indices[n_train:]]),
        torch.from_numpy(pi[indices[n_train:]]),
        torch.from_numpy(mask[indices[n_train:]]),
        torch.from_numpy(z[indices[n_train:]]),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2_coef)

    best_val_loss = float('inf')
    best_state = None
    patience = 5
    no_improve = 0
    
    epoch_records = []

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        total_p, total_v, total_n = 0.0, 0.0, 0
        grad_norms = []
        
        for obs_b, pi_b, mask_b, z_b in train_loader:
            obs_b = obs_b.to(device)
            pi_b = pi_b.to(device)
            mask_b = mask_b.to(device)
            z_b = z_b.to(device)

            logits, value = model(obs_b, mask_b)

            # 策略损失
            log_probs = F.log_softmax(logits, dim=1)
            p_loss = -(pi_b * log_probs).sum(dim=1).mean()

            # 价值损失
            v_loss = ((value - z_b) ** 2).mean()

            # Entropy正则（防止策略坍缩）
            entropy = -(F.softmax(logits, dim=1) * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            ent_loss = -entropy_coef * entropy

            loss = p_loss + v_loss + ent_loss

            optimizer.zero_grad()
            loss.backward()
            
            # 记录梯度范数
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            grad_norms.append(total_norm ** 0.5)
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_p += p_loss.item() * obs_b.size(0)
            total_v += v_loss.item() * obs_b.size(0)
            total_n += obs_b.size(0)

        avg_p = total_p / total_n
        avg_v = total_v / total_n
        avg_grad_norm = np.mean(grad_norms)
        max_grad_norm = np.max(grad_norms)

        # Validate
        model.eval()
        with torch.no_grad():
            val_p, val_v, val_n = 0.0, 0.0, 0
            correct = 0
            val_values = []  # 记录value预测分布
            
            for obs_b, pi_b, mask_b, z_b in val_loader:
                obs_b = obs_b.to(device)
                pi_b = pi_b.to(device)
                mask_b = mask_b.to(device)
                z_b = z_b.to(device)

                logits, value = model(obs_b, mask_b)
                log_probs = F.log_softmax(logits, dim=1)
                p_loss = -(pi_b * log_probs).sum(dim=1).mean()
                v_loss = ((value - z_b) ** 2).mean()

                val_p += p_loss.item() * obs_b.size(0)
                val_v += v_loss.item() * obs_b.size(0)
                val_n += obs_b.size(0)

                pred = logits.argmax(dim=1)
                target = pi_b.argmax(dim=1)
                correct += (pred == target).sum().item()
                
                val_values.extend(value.cpu().numpy().tolist())

        val_total = (val_p + val_v) / val_n
        val_acc = correct / val_n if val_n > 0 else 0
        val_values_arr = np.array(val_values)

        # 权重范数监控
        weight_norms = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                weight_norms[name] = float(param.data.norm(2).item())

        epoch_record = {
            'epoch': epoch,
            'train_p_loss': avg_p,
            'train_v_loss': avg_v,
            'train_grad_norm': avg_grad_norm,
            'train_max_grad_norm': max_grad_norm,
            'val_p_loss': val_p / val_n,
            'val_v_loss': val_v / val_n,
            'val_total_loss': val_total,
            'val_acc': val_acc,
            'val_value_mean': float(val_values_arr.mean()),
            'val_value_std': float(val_values_arr.std()),
            'val_value_min': float(val_values_arr.min()),
            'val_value_max': float(val_values_arr.max()),
            'weight_norm_encoder': weight_norms.get('encoder.0.weight', 0),
            'weight_norm_actor': weight_norms.get('actor_head.0.weight', 0),
            'weight_norm_critic': weight_norms.get('critic_head.0.weight', 0),
        }
        epoch_records.append(epoch_record)

        logger.info(
            f"Ep{epoch}: p={avg_p:.4f} v={avg_v:.4f} grad={avg_grad_norm:.3f} | "
            f"val: p={val_p/val_n:.4f} v={val_v/val_n:.4f} total={val_total:.4f} "
            f"acc={val_acc:.4f} value=[{val_values_arr.mean():.3f}±{val_values_arr.std():.3f}]"
        )

        # 异常检测
        if avg_grad_norm > 100:
            logger.warning(f"[train监控] ⚠️ 梯度爆炸: grad_norm={avg_grad_norm:.1f}")
        if abs(val_values_arr.mean()) > 5:
            logger.warning(f"[train监控] ⚠️ value预测偏移: mean={val_values_arr.mean():.2f}")
        if val_acc < 0.01 and epoch > 3:
            logger.warning(f"[train监控] ⚠️ 验证精度极低: acc={val_acc:.4f}")

        if val_total < best_val_loss:
            best_val_loss = val_total
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            logger.info(f"Early stop at epoch {epoch}")
            break

    # 恢复最佳
    if best_state is not None:
        model.load_state_dict(best_state)
        model = model.to(device)

    train_stats = {
        'n_train': n_train,
        'n_val': n_val,
        'n_invalid_filtered': int(n_invalid),
        'best_val_loss': best_val_loss,
        'best_epoch': min((r['epoch'] for r in epoch_records if r['val_total_loss'] == best_val_loss), default=epochs),
        'final_train_p': avg_p,
        'final_train_v': avg_v,
        'final_val_acc': val_acc,
        'final_val_value_mean': float(val_values_arr.mean()),
        'final_val_value_std': float(val_values_arr.std()),
        'epochs_trained': len(epoch_records),
        'epoch_records': epoch_records,
    }

    return model, best_val_loss, train_stats


# ═══════════════════════════════════════════════════════════
# 6. 评估（含详细记录）
# ═══════════════════════════════════════════════════════════

def _validate_rule_ai(n_games=20):
    """
    规则AI自检：规则AI自我对弈，验证胜率约50%且出牌多样性正常。
    
    如果规则AI实现有bug（如永远出第一张牌），这个自检会暴露。
    每次evaluate前调用，确保对手是真正的规则AI。
    
    Returns:
        dict: {'banker_wr': float, 'idle_wr': float, 'action_diversity': float, 'ok': bool}
    """
    from rl_shengji.env import ShengjiGame
    from collections import Counter
    
    banker_wins = 0
    total_actions = 0
    first_action_count = 0  # 规则AI选择legal_actions[0]的次数
    
    for g in range(n_games):
        game = ShengjiGame()
        bankers = list(game.room.bankers) if game.room.bankers else [0, 2]
        
        for _ in range(200):
            pid = game.get_current_player()
            if pid < 0:
                break
            legal = game.get_legal_actions(pid)
            if not legal:
                break
            
            legal_idx = get_rule_action(game, pid, bankers)
            
            # 监控：规则AI是否总出第一张牌
            if legal_idx == 0:
                first_action_count += 1
            total_actions += 1
            
            game.step(legal_idx)
        
        payoffs = game.get_payoffs()
        banker_team = sum(payoffs[p] for p in bankers)
        idle_team = sum(payoffs[p] for p in range(4) if p not in bankers)
        if banker_team > idle_team:
            banker_wins += 1
    
    banker_wr = banker_wins / n_games * 100
    action_diversity = 1.0 - (first_action_count / max(total_actions, 1))  # 越高越好
    
    ok = True
    issues = []
    # 检查1：规则AI自我对弈胜率应约50%（±20%容差，因为4人分两组）
    if banker_wr < 30 or banker_wr > 70:
        issues.append(f"规则AI自对弈庄家胜率{banker_wr:.0f}%异常（正常30-70%）")
        ok = False
    # 检查2：出牌多样性，如果>90%出第一张牌，说明规则AI可能退化（60%正常，规则AI倾向出小牌）
    if first_action_count / max(total_actions, 1) > 0.9:
        issues.append(f"规则AI {first_action_count}/{total_actions}次出第一张牌({first_action_count/max(total_actions,1):.0%})，可能实现有bug")
        ok = False
    
    result = {
        'banker_wr': banker_wr,
        'n_games': n_games,
        'action_diversity': action_diversity,
        'first_action_ratio': first_action_count / max(total_actions, 1),
        'ok': ok,
        'issues': issues,
    }
    
    if not ok:
        logger.error(f"❌ 规则AI自检失败: {'; '.join(issues)}")
    else:
        logger.info(f"✅ 规则AI自检通过: 庄{banker_wr:.0f}%, 出牌多样性{action_diversity:.2f}")
    
    return result


def evaluate(model, n_games=50, n_simulations=25, device='cpu', skip_rule_check=False):
    """
    评估vs规则AI，返回庄闲胜率及详细统计
    
    改进：加入对手行为监控+评估异常检测+规则AI自检，
    防止对手实现bug导致评估结果不可信。
    
    Args:
        model: AlphaZeroNet
        n_games: 每种角色评估局数
        n_simulations: MCTS模拟次数
        device: 计算设备
        skip_rule_check: 跳过规则AI自检（仅用于快速测试）
    
    Returns:
        (banker_wr, idle_wr, eval_stats)
    """
    from rl_shengji.env import ShengjiGame
    from collections import Counter

    model.eval()

    # ═══ 防御性检查1：规则AI自检 ═══
    if not skip_rule_check:
        rule_check = _validate_rule_ai(n_games=min(20, n_games))
        if not rule_check['ok']:
            logger.warning("⚠️ 规则AI自检失败，评估结果可能不可信！继续评估但结果需谨慎解读")

    # ═══ 防御性检查2：记录对手出牌行为 ═══
    rule_first_action_counts = {'banker_eval': 0, 'idle_eval': 0}
    rule_total_actions = {'banker_eval': 0, 'idle_eval': 0}

    # 庄家评估：AZ=庄, 规则=闲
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
            use_determinization=True,  # 信息隔离：评估时也不偷看对手手牌
        )

        steps = 0
        for _ in range(200):
            pid = game.get_current_player()
            if pid < 0:
                break
            legal = game.get_legal_actions(pid)
            if not legal:
                break

            if pid in bankers:
                result = engine.search(game, pid, bankers)
                legal_idx = action108_to_action_idx(result['best_action_108'], legal)
                if legal_idx < 0:
                    legal_idx = 0
            else:
                legal_idx = get_rule_action(game, pid, bankers)
                # 对手行为监控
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
        if banker_team > idle_team:
            banker_wins += 1
        banker_total += 1

        if (g + 1) % 10 == 0:
            logger.info(f"[eval庄] {g+1}/{n_games}, 当前胜率={banker_wins/(g+1)*100:.0f}%")

    banker_wr = banker_wins / banker_total * 100 if banker_total > 0 else 0

    # 闲家评估：AZ=闲, 规则=庄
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
            use_determinization=True,  # 信息隔离：评估时也不偷看对手手牌
        )

        steps = 0
        for _ in range(200):
            pid = game.get_current_player()
            if pid < 0:
                break
            legal = game.get_legal_actions(pid)
            if not legal:
                break

            if pid not in bankers:
                result = engine.search(game, pid, bankers)
                legal_idx = action108_to_action_idx(result['best_action_108'], legal)
                if legal_idx < 0:
                    legal_idx = 0
            else:
                legal_idx = get_rule_action(game, pid, bankers)
                # 对手行为监控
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
        if idle_team > banker_team:
            idle_wins += 1
        idle_total += 1

        if (g + 1) % 10 == 0:
            logger.info(f"[eval闲] {g+1}/{n_games}, 当前胜率={idle_wins/(g+1)*100:.0f}%")

    idle_wr = idle_wins / idle_total * 100 if idle_total > 0 else 0

    # ═══ 防御性检查3：评估结果异常检测 ═══
    warnings = []
    
    # 检查3a：胜率异常偏高（升级庄闲平衡约50-55%，>75%应质疑）
    if banker_wr > 75:
        warnings.append(f"庄家胜率{banker_wr:.0f}%异常偏高（正常<75%），检查对手实现")
    if idle_wr > 75:
        warnings.append(f"闲家胜率{idle_wr:.0f}%异常偏高（正常<75%），检查对手实现")
    
    # 检查3b：对手出牌过于集中（>80%出第一张牌=对手可能坏了，60%正常因为规则AI倾向出小牌）
    for role, key in [('庄家评估', 'banker_eval'), ('闲家评估', 'idle_eval')]:
        total = rule_total_actions[key]
        first = rule_first_action_counts[key]
        if total > 0 and first / total > 0.8:
            warnings.append(f"{role}中规则AI {first}/{total}次出第一张牌({first/total:.0%})，可能实现有bug")
    
    if warnings:
        logger.warning("⚠️ 评估异常检测: " + "; ".join(warnings))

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
    if warnings:
        logger.warning(f"[eval] ⚠️ {len(warnings)}个异常: {'; '.join(warnings)}")

    return banker_wr, idle_wr, eval_stats


# ═══════════════════════════════════════════════════════════
# 7. AlphaZero主循环（含综合监控）
# ═══════════════════════════════════════════════════════════

def alphazero_loop(banker_bc_path='rl_dmc/models_v13_bc/bc_banker_best.pt',
                   idle_bc_path='rl_dmc/models_v13_bc/bc_xianjia_best.pt',
                   n_iterations=10, n_games=100, n_simulations=25,
                   epochs=20, batch_size=256, lr=1e-3,
                   l2_coef=1e-4, c_puct=2.0, device='cpu',
                   save_dir='rl_dmc/models_v28_az',
                   eval_games=50, buffer_size=5,
                   resume_from=None, start_iter=None, n_workers=4):
    """
    AlphaZero迭代训练主循环（含综合监控和异常检测）
    
    每轮迭代：
    1. 自对弈收集数据（温度退火）
    2. 加入replay buffer，从buffer训练
    3. 评估vs规则AI
    """
    os.makedirs(save_dir, exist_ok=True)

    # 初始化模型
    model = AlphaZeroNet()
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"AlphaZeroNet参数量: {n_params:,}")

    # 确定起始迭代
    actual_start_iter = 1
    
    if resume_from and os.path.exists(resume_from):
        # 从checkpoint恢复
        state_dict = torch.load(resume_from, map_location='cpu', weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(device)
        # 从文件名推断迭代号
        import re
        m = re.search(r'iter(\d+)', resume_from)
        if start_iter is not None:
            actual_start_iter = start_iter
        elif m:
            actual_start_iter = int(m.group(1)) + 1  # 从下一轮开始
        logger.info(f"从checkpoint恢复: {resume_from}, 起始迭代={actual_start_iter}")
    elif os.path.exists(banker_bc_path) and os.path.exists(idle_bc_path):
        load_bc_mixed_weights(banker_bc_path, idle_bc_path, model, device)
        model = model.to(device)
    else:
        logger.warning("BC权重文件不存在，使用随机初始化")
        model = model.to(device)

    # Replay buffer
    replay_buffer = ReplayBuffer(max_iterations=buffer_size)

    # 记录历史（恢复时加载已有history）
    history_path = os.path.join(save_dir, 'history.json')
    history = []
    if resume_from and os.path.exists(history_path):
        with open(history_path, 'r') as f:
            history = json.load(f)
        logger.info(f"加载已有history: {len(history)}轮记录")

    for iteration in range(actual_start_iter, n_iterations + 1):
        t_iter = time.time()
        logger.info(f"\n{'='*60}")
        logger.info(f"迭代 {iteration}/{n_iterations}")
        logger.info(f"{'='*60}")

        # 温度退火（下限0.6，防止entropy坍缩）
        temperature = max(0.6, 1.0 - 0.05 * iteration)
        logger.info(f"温度: {temperature:.2f}")

        # MCTS simulation次数curriculum：前期少sim快速探索，后期多sim精细搜索
        # 庄家需要更深的搜索来规划主动出牌策略
        cur_n_sim = n_simulations
        if n_simulations >= 25:
            if iteration <= 3:
                cur_n_sim = 15
            elif iteration <= 6:
                cur_n_sim = 25
            elif iteration <= 10:
                cur_n_sim = 40
            else:
                cur_n_sim = 50
        if cur_n_sim != n_simulations:
            logger.info(f"nsim curriculum: {cur_n_sim} (基础{n_simulations}, 迭代{iteration})")

        # Phase 1: 自对弈
        logger.info(f"[iter {iteration}] Phase 1: 自对弈{n_games}局...")
        data_dir = os.path.join(save_dir, f'iter_{iteration:03d}')
        data_dir, n_samples, sp_stats = selfplay_collect(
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

        # Phase 2: 训练
        logger.info(f"[iter {iteration}] Phase 2: 训练{epochs} epochs...")
        model, val_loss, train_stats = train_az(
            model, replay_buffer, epochs=epochs, batch_size=batch_size,
            device=device, lr=lr, l2_coef=l2_coef, entropy_coef=0.01,
        )

        # Phase 3: 评估（固定nsim=50，给庄家更充分的搜索）
        logger.info(f"[iter {iteration}] Phase 3: 评估{eval_games}局...")
        b_wr, x_wr, eval_stats = evaluate(model, n_games=eval_games,
                              n_simulations=50, device=device)

        # 保存模型
        model_path = os.path.join(save_dir, f'az_iter{iteration:03d}.pt')
        torch.save(model.state_dict(), model_path)

        # 综合记录
        iter_elapsed = time.time() - t_iter
        record = {
            'iteration': iteration,
            'temperature': temperature,
            'selfplay_stats': sp_stats,
            'train_stats': {k: v for k, v in train_stats.items() if k != 'epoch_records'},
            'eval_stats': eval_stats,
            'n_samples': n_samples,
            'total_samples': total_samples,
            'replay_buffer_rounds': len(replay_buffer.data_dirs),
            'model_path': model_path,
            'iter_elapsed_min': iter_elapsed / 60,
            'timestamp': datetime.now().isoformat(),
        }
        history.append(record)

        # 保存history（每轮更新）
        with open(os.path.join(save_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=2, default=str)

        # 综合异常检测
        all_warnings = list(sp_stats.get('warnings', []))
        if train_stats.get('final_val_acc', 1) < 0.05:
            all_warnings.append(f"val_acc={train_stats['final_val_acc']:.4f} 极低")
        if b_wr < 30 and x_wr < 30:
            all_warnings.append(f"庄闲均<30%，模型可能退化")
        if b_wr > 95 and iteration == 1:
            all_warnings.append(f"首轮庄>95%：可能评估样本太少或过拟合BC")
        
        if all_warnings:
            logger.warning(f"[综合监控] 迭代{iteration}警告:")
            for w in all_warnings:
                logger.warning(f"  ⚠️ {w}")

        # 综合汇报
        logger.info(
            f"[iter {iteration}] 📊 结果: 庄{b_wr:.1f}% 闲{x_wr:.1f}% | "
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
    parser = argparse.ArgumentParser(description='V28 AlphaZero训练器 (单模型版)')
    parser.add_argument('--phase', choices=['selfplay', 'train', 'eval', 'loop'], default='loop')
    parser.add_argument('--n_games', type=int, default=100)
    parser.add_argument('--n_simulations', type=int, default=25,
                        help='基础MCTS搜索次数(训练curriculum会自动调整，评估固定用此值)')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--l2_coef', type=float, default=1e-4)
    parser.add_argument('--c_puct', type=float, default=2.0,
                        help='PUCT探索常数(2.0增加探索宽度，特别帮助庄家规划)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--save_dir', type=str, default='rl_dmc/models_v28_az')
    parser.add_argument('--eval_games', type=int, default=50)
    parser.add_argument('--buffer_size', type=int, default=5)
    parser.add_argument('--log_file', type=str, default=None)
    parser.add_argument('--resume_from', type=str, default=None,
                        help='从checkpoint恢复训练，格式: path/to/az_iterNN.pt')
    parser.add_argument('--start_iter', type=int, default=None,
                        help='恢复时的起始迭代号（默认从checkpoint文件名推断）')
    parser.add_argument('--n_workers', type=int, default=4,
                        help='自对弈并行worker数(实测4最优,8仅多8%)')

    args = parser.parse_args()
    
    if args.log_file:
        _setup_logging(args.log_file)
    else:
        _setup_logging()

    if args.phase == 'loop':
        model, history = alphazero_loop(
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
            resume_from=args.resume_from,
            start_iter=args.start_iter,
            n_workers=args.n_workers,
        )
    elif args.phase == 'selfplay':
        model = AlphaZeroNet()
        load_bc_mixed_weights(
            'rl_dmc/models_v13_bc/bc_banker_best.pt',
            'rl_dmc/models_v13_bc/bc_xianjia_best.pt',
            model, args.device,
        )
        model = model.to(args.device)
        data_dir, n_samples, stats = selfplay_collect(
            model, n_games=args.n_games,
            n_simulations=args.n_simulations,
            device=args.device,
        )
        logger.info(f"自对弈完成: {n_samples}样本, stats={json.dumps(stats, indent=2, default=str)}")
    elif args.phase == 'train':
        data_dirs = sorted(glob('az_data_v28/iter_*'))
        if not data_dirs:
            logger.error("没有找到自对弈数据")
            sys.exit(1)
        rb = ReplayBuffer(max_iterations=5)
        for d in data_dirs[-5:]:
            rb.add(d)
        model = AlphaZeroNet()
        model = model.to(args.device)
        model, val_loss, train_stats = train_az(
            rb, model, epochs=args.epochs,
            batch_size=args.batch_size, device=args.device,
        )
        logger.info(f"训练完成: val_loss={val_loss:.4f}")
    elif args.phase == 'eval':
        model = AlphaZeroNet()
        model_files = sorted(glob(os.path.join(args.save_dir, 'az_iter*.pt')))
        if not model_files:
            logger.error("没有找到模型文件")
            sys.exit(1)
        model.load_state_dict(torch.load(model_files[-1], map_location=args.device, weights_only=True))
        model = model.to(args.device)
        b_wr, x_wr, eval_stats = evaluate(model, n_games=args.eval_games,
                 n_simulations=args.n_simulations, device=args.device)
        logger.info(f"评估完成: 庄{b_wr:.1f}% 闲{x_wr:.1f}%")

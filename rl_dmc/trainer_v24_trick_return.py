# -*- coding: utf-8 -*-
"""V23 DMC 多进程并行收集训练器（on-policy版本）

关键：每个worker持DMC模型副本（CPU推理），ε-greedy做on-policy收集。
主进程GPU训练，每轮collect前同步模型参数到worker。

重要：CUDA初始化必须在fork之后，否则子进程会死锁。
所以train()流程：先fork pool → 再初始化GPU模型 → 循环收集+训练。
"""

import os
import sys
import io
import time
import random
import logging
import argparse
import numpy as np
from multiprocessing import Pool
from collections import defaultdict

import torch
import torch.nn as nn

from rl_dmc.trainer_v23_dmc import (
    DMCValueNet, ReplayBuffer,
    load_bc_encoder, card_type_to_onehot, card_type_idx_to_action_id,
)
from rl_dmc.obs_v13 import encode_obs_v13
from rl_dmc.trainer_v21_rl import get_rule_action_idx
from rl_shengji.env import ShengjiGame

logger = logging.getLogger('v23_parallel')

# === 全局变量（worker进程内） ===
_worker_model = None
_worker_role = None
_worker_is_banker = None
_worker_epsilon = 0.01
_worker_obs_dim = 224


def _worker_init(role, bc_model_path, epsilon, obs_dim):
    """Worker进程初始化：加载BC模型+创建CPU DMC模型"""
    global _worker_model, _worker_role, _worker_is_banker, _worker_epsilon
    global _worker_obs_dim
    
    _worker_role = role
    _worker_is_banker = (role == 'banker')
    _worker_epsilon = epsilon
    _worker_obs_dim = obs_dim
    
    # 创建DMC模型+加载BC encoder
    _worker_model = DMCValueNet(obs_dim=obs_dim, act_dim=108)
    load_bc_encoder(bc_model_path, _worker_model, 'cpu')
    _worker_model.eval()


def _update_worker_model(model_state_bytes):
    """更新worker进程内的模型参数"""
    global _worker_model
    if _worker_model is None:
        return
    buf = io.BytesIO(model_state_bytes)
    state_dict = torch.load(buf, map_location='cpu', weights_only=True)
    _worker_model.load_state_dict(state_dict)
    _worker_model.eval()


def _collect_episodes_worker(n_episodes):
    """Worker: 用DMC模型副本（CPU）做self-play收集
    V24核心改动：
    1. self-play: 4人全用DMC模型（obs中is_banker区分角色）
    2. 墩级return（折扣累计），而非整局+1/-1的MC return
    """
    global _worker_model, _worker_role, _worker_is_banker, _worker_epsilon

    all_obs = []
    all_act_enc = []
    all_returns = []

    for _ in range(n_episodes):
        game = ShengjiGame()
        room = game.room
        bankers = list(room.bankers) if room.bankers else [0, 2]
        
        # 追踪每个我方步骤属于哪个墩
        my_steps = []  # [(obs, act_enc, trick_idx), ...]
        trick_idx = 0
        steps_in_trick = 0
        trick_rewards = []  # 每墩的reward: +1(我方赢)/-1(输)/0(未分胜负)
        
        while not game.is_over():
            pid = game.get_current_player()
            if pid < 0:
                break
            actions = game.get_legal_actions(pid)
            if not actions:
                break
            
            is_banker = pid in bankers
            is_mine = (is_banker == _worker_is_banker)
            
            # self-play: 4人全用DMC模型
            obs = encode_obs_v13(game, pid, bankers)
            legal_ct_indices = list(range(len(actions)))
            legal_encodings = [card_type_to_onehot(i, actions) for i in legal_ct_indices]
            obs_t = torch.FloatTensor(obs).unsqueeze(0)
            
            if is_mine and random.random() < _worker_epsilon:
                # ε-greedy探索（仅我方）
                ct_idx = random.randint(0, len(actions) - 1)
            else:
                # DMC选动作（我方greedy + 对方也用DMC）
                with torch.no_grad():
                    ct_idx = _worker_model.get_best_action(obs_t, legal_encodings, legal_ct_indices)
            
            act_enc = card_type_to_onehot(ct_idx, actions)
            if is_mine:
                my_steps.append((obs, act_enc, trick_idx))
            action_id = card_type_idx_to_action_id(ct_idx, actions)
            
            if action_id < 0:
                break
            game.step(action_id)
            steps_in_trick += 1
            
            # 检测墩结束（4步后）
            if steps_in_trick == 4:
                winner = room.last_epoch_winner
                # 判断赢家是否在我方
                if winner >= 0:
                    winner_is_banker = winner in bankers
                    we_win = (winner_is_banker == _worker_is_banker)
                    trick_rewards.append(1.0 if we_win else -1.0)
                else:
                    trick_rewards.append(0.0)
                trick_idx += 1
                steps_in_trick = 0
        
        # 处理不满4步的最后一墩
        if steps_in_trick > 0:
            trick_rewards.append(0.0)  # 未完成墩无奖励
        
        # 计算折扣累计墩级return
        # return_t = Σ γ^k * r_{t+k}（从当前墩到局末）
        gamma = 0.99
        n_tricks = len(trick_rewards)
        discounted_returns = np.zeros(n_tricks, dtype=np.float32)
        running_return = 0.0
        for t in reversed(range(n_tricks)):
            running_return = trick_rewards[t] + gamma * running_return
            discounted_returns[t] = running_return
        
        # 给每个我方步骤赋return（该步骤所属墩的return）
        for obs, act_enc, t_idx in my_steps:
            if t_idx < n_tricks:
                step_return = discounted_returns[t_idx]
            else:
                step_return = 0.0
            all_obs.append(obs)
            all_act_enc.append(act_enc)
            all_returns.append(step_return)
    
    # 转numpy
    if all_obs:
        return (
            np.array(all_obs, dtype=np.float32),
            np.array(all_act_enc, dtype=np.float32),
            np.array(all_returns, dtype=np.float32),
        )
    else:
        return (np.empty((0, _worker_obs_dim), dtype=np.float32),
                np.empty((0, 108), dtype=np.float32),
                np.empty((0,), dtype=np.float32))


class V23ParallelTrainer:
    """多进程并行on-policy收集 + GPU训练
    
    重要：CUDA初始化在fork之后！
    train()流程：先fork pool → 初始化GPU模型 → 循环。
    """
    
    def __init__(self, n_workers=4, role='banker', bc_model_path='',
                 lr=5e-5, epsilon=0.15, max_grad_norm=10, device='cuda'):
        # 只保存参数，不初始化CUDA！
        self.n_workers = n_workers
        self.role = role
        self.is_banker_role = (role == 'banker')
        self.bc_model_path = bc_model_path
        self.lr = lr
        self.epsilon = epsilon
        self.max_grad_norm = max_grad_norm
        self.device = device
        self.obs_dim = 224
        self.act_dim = 108
        
        # 延迟初始化的组件
        self.model = None
        self.optimizer = None
        self.buffer = None
        self._pool = None
        self._current_model_bytes = None
    
    def _init_gpu_model(self):
        """在fork之后初始化GPU模型"""
        if self.model is not None:
            return
        self.model = DMCValueNet(obs_dim=self.obs_dim, act_dim=self.act_dim).to(self.device)
        load_bc_encoder(self.bc_model_path, self.model, self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.buffer = ReplayBuffer(capacity=100000)
        
        # 加载BC参考模型（用于评估BC匹配率）
        from rl_dmc.train_bc_v13 import BCPolicyV13
        bc_ref_path = self.bc_model_path
        self.bc_ref = BCPolicyV13(obs_dim=self.obs_dim, action_dim=self.act_dim, hidden_dim=384).to(self.device)
        if os.path.exists(bc_ref_path):
            bc_state = torch.load(bc_ref_path, map_location=self.device, weights_only=True)
            if 'model' in bc_state:
                self.bc_ref.load_state_dict(bc_state['model'])
            elif 'network_state_dict' in bc_state:
                self.bc_ref.load_state_dict(bc_state['network_state_dict'])
            else:
                self.bc_ref.load_state_dict(bc_state)
            self.bc_ref.eval()
            logger.info(f"BC参考模型加载: {bc_ref_path}")
        
        logger.info(f"GPU模型初始化完成: device={self.device}")
    
    def _start_pool(self):
        """启动持久化进程池（必须在CUDA初始化前调用！）"""
        if self._pool is not None:
            return
        init_args = (self.role, self.bc_model_path, self.epsilon, self.obs_dim)
        self._pool = Pool(
            self.n_workers,
            initializer=_worker_init,
            initargs=init_args,
        )
        self._current_model_bytes = None
        logger.info(f"启动{self.n_workers}个worker进程池")
    
    def _stop_pool(self):
        """关闭进程池"""
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None
    
    def _sync_model_to_workers(self):
        """同步当前GPU模型参数到worker的CPU模型副本"""
        if self.model is None:
            return
        buf = io.BytesIO()
        torch.save(self.model.state_dict(), buf)
        self._current_model_bytes = buf.getvalue()
    
    def collect_batch_parallel(self, n_episodes):
        """多进程并行收集n_episodes局on-policy数据"""
        # 同步模型参数到worker
        if self._current_model_bytes is not None:
            self._pool.map(_update_worker_model,
                          [self._current_model_bytes] * self.n_workers)
            self._current_model_bytes = None
        
        # 均分给各worker
        eps_per_worker = n_episodes // self.n_workers
        remainder = n_episodes % self.n_workers
        
        tasks = []
        for i in range(self.n_workers):
            n = eps_per_worker + (1 if i < remainder else 0)
            if n > 0:
                tasks.append(n)
        
        results = self._pool.map(_collect_episodes_worker, tasks)
        
        # 合并结果
        valid = [r for r in results if len(r[0]) > 0]
        if valid:
            all_obs = np.concatenate([r[0] for r in valid], axis=0)
            all_act = np.concatenate([r[1] for r in valid], axis=0)
            all_ret = np.concatenate([r[2] for r in valid], axis=0)
        else:
            all_obs = np.empty((0, self.obs_dim), dtype=np.float32)
            all_act = np.empty((0, self.act_dim), dtype=np.float32)
            all_ret = np.empty((0,), dtype=np.float32)
        
        return all_obs, all_act, all_ret
    
    def train_step(self, batch_size):
        """单步DMC训练"""
        if self.buffer.size < batch_size:
            return {}
        
        obs, act, ret = self.buffer.sample(batch_size)
        obs_t = torch.FloatTensor(obs).to(self.device)
        act_t = torch.FloatTensor(act).to(self.device)
        ret_t = torch.FloatTensor(ret).to(self.device)
        
        # forward
        value = self.model(obs_t, act_t)  # (batch, 1)
        loss = ((value - ret_t) ** 2).mean()  # 手写MSE避免broadcasting问题
        
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()
        
        with torch.no_grad():
            value_mean = value.mean().item()
        
        return {
            'loss': loss.item(),
            'value_mean': value_mean,
            'return_mean': ret_t.mean().item(),
            'grad_norm': grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm,
        }
    
    def evaluate(self, n_games=500):
        """评估当前模型胜率"""
        self.model.eval()
        from rl_dmc.obs_v13 import get_legal_action_mask_108
        
        wins = 0
        total_score = 0
        normal_games = 0
        bc_matches = 0
        bc_total = 0
        
        for _ in range(n_games):
            game = ShengjiGame()
            room = game.room
            bankers = list(room.bankers) if room.bankers else [0, 2]
            
            while not game.is_over():
                pid = game.get_current_player()
                if pid < 0:
                    break
                actions = game.get_legal_actions(pid)
                if not actions:
                    break
                
                is_banker = pid in bankers
                is_mine = (is_banker == self.is_banker_role)
                
                if is_mine:
                    obs = encode_obs_v13(game, pid, bankers)
                    mask = get_legal_action_mask_108(game, pid)
                    
                    # DMC选动作（无探索）
                    legal_ct_indices = list(range(len(actions)))
                    legal_encodings = [card_type_to_onehot(i, actions) for i in legal_ct_indices]
                    obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                    ct_idx = self.model.get_best_action(obs_t, legal_encodings, legal_ct_indices)
                    
                    # BC匹配
                    if self.bc_ref is not None:
                        with torch.no_grad():
                            mask_t = torch.FloatTensor(mask).unsqueeze(0).to(self.device)
                            bc_logits = self.bc_ref(obs_t)
                            bc_logits = bc_logits.masked_fill(mask_t < 0.5, -1e9)
                            bc_ct_idx = bc_logits.argmax(dim=-1).item()
                        bc_total += 1
                        if ct_idx == bc_ct_idx:
                            bc_matches += 1
                    
                    action_id = card_type_idx_to_action_id(ct_idx, actions)
                else:
                    # 对手用规则AI
                    action_id = -1
                    ct_idx_r, actions_list_r = get_rule_action_idx(game, pid, bankers)
                    if actions_list_r:
                        action_id = card_type_idx_to_action_id(ct_idx_r, actions_list_r)
                    elif actions:
                        action_id = actions[0][0] if isinstance(actions[0], tuple) else actions[0]
                
                if action_id < 0:
                    break
                game.step(action_id)
            
            payoffs = game.get_payoffs()
            score_now = getattr(room, 'score_now', 0)
            if payoffs is not None:
                my_team = 0 if self.is_banker_role else 1
                if payoffs[my_team] > 0:
                    wins += 1
                total_score += score_now if not self.is_banker_role else -score_now
                normal_games += 1
        
        self.model.train()
        wr = wins / max(normal_games, 1) * 100
        avg_sc = total_score / max(normal_games, 1)
        bc_match = bc_matches / max(bc_total, 1) * 100
        baseline = 49.2 if self.is_banker_role else 50.8
        net = wr - baseline
        return wr, avg_sc, bc_match, net, normal_games
    
    def train(self, num_episodes=100000, eval_interval=5000, eval_games=500,
              batch_size=512, train_per_collect=10, collect_batch_size=500,
              save_dir='rl_dmc/models_v24_trick'):
        os.makedirs(save_dir, exist_ok=True)
        
        log_file = f'/tmp/v24_trick_{self.role}.log'
        fh = logging.FileHandler(log_file, mode='w')
        fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(fh)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
        logger.addHandler(sh)
        
        # ⚠️ 关键顺序：先fork pool（不含CUDA），再初始化GPU模型
        self._start_pool()
        self._init_gpu_model()
        
        logger.info(f"=== V24 BC→DMC Trick-return Parallel ({self.role}) ===")
        logger.info(f"lr={self.lr}, ε={self.epsilon}, max_grad_norm={self.max_grad_norm}, "
                     f"batch={batch_size}, train_per_collect={train_per_collect}, "
                     f"n_workers={self.n_workers}, collect_batch={collect_batch_size}")
        
        best_wr = 0
        start_time = time.time()
        total_collected = 0
        
        try:
            while total_collected < num_episodes:
                # 1. 同步模型参数到worker
                self._sync_model_to_workers()
                
                # 2. 并行on-policy收集
                collect_n = min(collect_batch_size, num_episodes - total_collected)
                t0 = time.time()
                obs_arr, act_arr, ret_arr = self.collect_batch_parallel(collect_n)
                collect_time = time.time() - t0
                total_collected += collect_n
                
                # 3. 推入buffer
                if len(obs_arr) > 0:
                    self.buffer.push_batch(obs_arr, act_arr, ret_arr)
                
                # 4. GPU训练（每收集1局训练train_per_collect步，与旧版serial一致）
                metrics = {}
                t1 = time.time()
                if self.buffer.size >= batch_size:
                    n_train_steps = train_per_collect * collect_n
                    for _ in range(n_train_steps):
                        metrics = self.train_step(batch_size)
                train_time = time.time() - t1
                
                # 每轮都输出进度（不仅评估时）
                eps_per_s = total_collected / (time.time() - start_time) if (time.time() - start_time) > 0 else 0
                round_msg = (f"Round collected={total_collected} | "
                            f"loss={metrics.get('loss', 0):.4f} | "
                            f"buf={self.buffer.size} | "
                            f"collect={collect_time:.1f}s train={train_time:.1f}s | "
                            f"{eps_per_s:.1f}ep/s")
                logger.info(round_msg)
                print(round_msg, flush=True)
                
                # 5. 评估
                if total_collected % eval_interval < collect_batch_size:
                    wr, avg_sc, bc_match, net, normal = self.evaluate(eval_games)
                    elapsed = time.time() - start_time
                    eps_per_s = total_collected / elapsed
                    
                    if wr > best_wr:
                        best_wr = wr
                        torch.save({
                            'model_state_dict': self.model.state_dict(),
                            'optimizer_state_dict': self.optimizer.state_dict(),
                            'win_rate': wr,
                            'episode': total_collected,
                        }, os.path.join(save_dir, f'v24_{self.role}_best.pt'))
                    
                    msg = (f"Ep{total_collected} | {self.role}WR={wr:.1f}% (净提升={net:+.1f}%) | "
                           f"avg_sc={avg_sc:.1f} | BC匹配={bc_match:.1f}% | "
                           f"loss={metrics.get('loss', 0):.4f} | "
                           f"V_mean={metrics.get('value_mean', 0):.3f} | "
                           f"R_mean={metrics.get('return_mean', 0):.3f} | "
                           f"grad={metrics.get('grad_norm', 0):.1f} | "
                           f"buf={self.buffer.size} | "
                           f"collect={collect_time:.1f}s train={train_time:.1f}s | "
                           f"{eps_per_s:.1f}ep/s | best={best_wr:.1f}%")
                    logger.info(msg)
                    print(msg, flush=True)
                    for h in logger.handlers:
                        h.flush()
        finally:
            self._stop_pool()
        
        # 最终500局评估
        logger.info("最终500局精确评估...")
        wr, avg_sc, bc_match, net, normal = self.evaluate(500)
        logger.info(f"最终500局 | {self.role}WR={wr:.1f}% (净提升={net:+.1f}%) | "
                     f"avg_sc={avg_sc:.1f} | BC匹配={bc_match:.1f}% | best={best_wr:.1f}%")
        elapsed = time.time() - start_time
        logger.info(f"训练完成: {num_episodes}ep, {elapsed:.0f}s, best={best_wr:.1f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, required=True)
    parser.add_argument('--bc_model', type=str,
                        default='rl_dmc/models_v13_bc/bc_{role}_best.pt')
    parser.add_argument('--num_episodes', type=int, default=100000)
    parser.add_argument('--eval_interval', type=int, default=5000)
    parser.add_argument('--eval_games', type=int, default=500)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--train_per_collect', type=int, default=10)
    parser.add_argument('--collect_batch_size', type=int, default=500)
    parser.add_argument('--n_workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--epsilon', type=float, default=0.15)
    parser.add_argument('--max_grad_norm', type=float, default=10)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    bc_path = args.bc_model.format(role=args.role)
    trainer = V23ParallelTrainer(
        n_workers=args.n_workers,
        role=args.role, bc_model_path=bc_path,
        lr=args.lr, epsilon=args.epsilon,
        max_grad_norm=args.max_grad_norm, device=args.device,
    )
    trainer.train(
        num_episodes=args.num_episodes,
        eval_interval=args.eval_interval,
        eval_games=args.eval_games,
        batch_size=args.batch_size,
        train_per_collect=args.train_per_collect,
        collect_batch_size=args.collect_batch_size,
    )

# -*- coding: utf-8 -*-
"""
DMC V19 纯Deep Monte Carlo训练器 — 庄家/闲家独立进程

与V18(PPO)的核心区别：
1. 只有Actor网络，没有Critic/Value head
2. 用完整episode的MC return直接做监督，不需要GAE/advantage
3. REINFORCE风格: L = -E[log π(a|s) * G_t_normalized]
4. 无PPO clip（不用old_log_prob比较）
5. 收集N局后批量更新，return跨局归一化

保留自V18的优化：
- obs_v12编码 (378维)
- HealthMonitor (修复后阈值40-150)
- _get_rule_action + _validate_follow预过滤
- Self-play对手池
- CosineLRScheduler
- 单角色训练 (banker/xianjia)
- 赢轮step reward
- checkpoint/eval/best model逻辑

用法:
  python trainer_v19.py --role banker --num_episodes 100000
  python trainer_v19.py --role xianjia --num_episodes 100000
"""

import sys
import os
import json
import time
import random
import argparse
import logging
import math
from collections import deque, defaultdict
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_dmc.obs_v12 import (
    encode_obs_v12, get_legal_action_mask_54, card_type_idx_to_action_idx,
    action_idx_to_card_type_idx, OBS_DIM_V12, ACTION_DIM_V12
)
from rl_shengji.env import ShengjiGame

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


# ============================================================
# 纯DMC Actor网络（无Value head）
# ============================================================

class DMCActor(nn.Module):
    """纯DMC Actor网络 — 只有策略网络，没有Critic

    Architecture:
        Shared: 378 → 256 → 256 (with LayerNorm + GELU)
        Actor: 256 → 128 → 54 (logits)
    """

    def __init__(self, obs_dim: int = OBS_DIM_V12, action_dim: int = ACTION_DIM_V12,
                 hidden_dim: int = 256, use_layer_norm: bool = True):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Shared backbone
        layers = []
        in_dim = obs_dim
        for h_dim in [hidden_dim, hidden_dim]:
            layers.append(nn.Linear(in_dim, h_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.GELU())
            in_dim = h_dim
        self.shared = nn.Sequential(*layers)

        # Actor head only (no critic)
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, action_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Actor last layer: small init for near-uniform policy
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self, obs: torch.Tensor, legal_mask: torch.Tensor = None):
        """Forward: obs → logits (illegal actions masked to -inf)"""
        shared_out = self.shared(obs)
        logits = self.actor(shared_out)
        if legal_mask is not None:
            logits = logits.masked_fill(legal_mask == 0, -1e8)
        return logits

    def get_action(self, obs: torch.Tensor, legal_mask: torch.Tensor,
                   deterministic: bool = False):
        """Sample action from policy

        Returns: action (B,), log_prob (B,)
        """
        logits = self.forward(obs, legal_mask)
        dist = torch.distributions.Categorical(logits=logits)

        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        return action, log_prob

    def evaluate_actions(self, obs: torch.Tensor, legal_mask: torch.Tensor,
                         actions: torch.Tensor):
        """Evaluate log_prob and entropy for given actions"""
        logits = self.forward(obs, legal_mask)
        dist = torch.distributions.Categorical(logits=logits)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy


# ============================================================
# Episode Buffer（存完整轨迹，用于MC return计算）
# ============================================================

class EpisodeBuffer:
    """存储一局完整轨迹，计算MC return"""

    def __init__(self, gamma: float = 0.995):
        self.gamma = gamma
        self.reset()

    def reset(self):
        self.observations = []
        self.legal_masks = []
        self.actions = []
        self.rewards = []  # step-level rewards
        self.final_return = None  # episode final payoff

    def add(self, obs, legal_mask, action, step_reward=0.0):
        self.observations.append(obs)
        self.legal_masks.append(legal_mask)
        self.actions.append(action)
        self.rewards.append(step_reward)

    def compute_returns(self, final_payoff, final_reward_scale=1.0):
        """计算每步的MC return: G_t = sum_{k=t}^{T-1} gamma^k * r_k + gamma^T * final_payoff * scale

        Returns:
            returns: list of floats, one per step
        """
        T = len(self.rewards)
        if T == 0:
            return []

        returns = [0.0] * T
        # 从后往前计算
        G = final_payoff * final_reward_scale
        for t in reversed(range(T)):
            G = self.rewards[t] + self.gamma * G
            returns[t] = G

        return returns

    def __len__(self):
        return len(self.observations)


# ============================================================
# LR Scheduler (保留V18)
# ============================================================

class CosineLRScheduler:
    def __init__(self, optimizer, warmup_steps, total_steps, lr_max, lr_min=1e-5):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.step_count = 0

    def step(self):
        self.step_count += 1
        lr = self._get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def _get_lr(self):
        if self.step_count < self.warmup_steps:
            return self.lr_min + (self.lr_max - self.lr_min) * self.step_count / max(self.warmup_steps, 1)
        else:
            progress = (self.step_count - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
            progress = min(progress, 1.0)
            return self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (1 + math.cos(math.pi * progress))

    def get_lr(self):
        return self._get_lr()


# ============================================================
# Health Monitor (保留V18，阈值已修)
# ============================================================

class HealthMonitor:
    def __init__(self, check_interval=1000):
        self.check_interval = check_interval
        self.reset()

    def reset(self):
        self.total_steps = 0
        self.payoffs_none_count = 0
        self.fallback_count = 0
        self.enum_mismatch_count = 0
        self.scores = []
        self.steps_per_game = []
        self.episode_count = 0

    def record_episode(self, payoffs, score_now, n_steps, fallbacks=0, enum_mismatches=0):
        self.episode_count += 1
        self.total_steps += n_steps
        self.fallback_count += fallbacks
        self.enum_mismatch_count += enum_mismatches
        self.scores.append(score_now)
        self.steps_per_game.append(n_steps)
        if payoffs is None:
            self.payoffs_none_count += 1

    def check(self):
        if self.episode_count < self.check_interval:
            return None
        n = self.episode_count
        report = {
            'episodes': n,
            'payoffs_none_rate': self.payoffs_none_count / n,
            'fallback_rate': self.fallback_count / max(self.total_steps, 1),
            'enum_mismatch_rate': self.enum_mismatch_count / max(self.total_steps, 1),
            'avg_score': np.mean(self.scores) if self.scores else 0,
            'std_score': np.std(self.scores) if len(self.scores) > 1 else 0,
            'avg_steps': np.mean(self.steps_per_game) if self.steps_per_game else 0,
            'alerts': [],
        }
        if report['payoffs_none_rate'] > 0.01:
            report['alerts'].append(f"🔴 payoffs=None率{report['payoffs_none_rate']:.2%}>1% → 规则BUG")
        if report['fallback_rate'] > 0.01:
            report['alerts'].append(f"🔴 fallback率{report['fallback_rate']:.2%}>1% → 枚举不一致")
        if report['enum_mismatch_rate'] > 0:
            report['alerts'].append(f"🔴 枚举mismatch率{report['enum_mismatch_rate']:.2%}>0 → Counter校验失效")
        if report['avg_steps'] < 40 or report['avg_steps'] > 150:
            report['alerts'].append(f"🟡 平均步数{report['avg_steps']:.0f}异常（正常50-110）")
        if report['std_score'] < 10:
            report['alerts'].append(f"🟡 得分std={report['std_score']:.1f}<10 → 得分计算可能错误")
        self.reset()
        return report


# ============================================================
# DMC V19 Trainer
# ============================================================

class DMCTrainerV19:
    """V19 纯DMC训练器

    核心区别（vs V18 PPO）:
    1. 只有Actor网络（无Value head）
    2. MC return直接做监督（无GAE/advantage）
    3. REINFORCE: L = -E[log π(a|s) * normalized_return] - entropy_coef * H(π)
    4. 收集batch_episodes局后批量更新，return归一化
    """

    def __init__(self,
                 role='banker',
                 lr=1e-4,
                 gamma=0.995,
                 entropy_coef=0.01,
                 max_grad_norm=1.0,
                 self_play_start=20000,
                 self_play_ratio=0.3,
                 final_reward_scale=1.0,
                 score_weight=100.0,
                 step_reward_scale=0.02,
                 batch_episodes=32,
                 update_epochs=1,
                 device='cpu'):

        self.role = role
        self.is_banker_role = (role == 'banker')
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.self_play_start = self_play_start
        self.self_play_ratio = self_play_ratio
        self.final_reward_scale = final_reward_scale
        self.score_weight = score_weight
        self.step_reward_scale = step_reward_scale
        self.batch_episodes = batch_episodes
        self.update_epochs = update_epochs

        # 纯Actor网络
        self.model = DMCActor(
            obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
            hidden_dim=256, use_layer_norm=True
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)

        # 对手模型
        self.opponent_model = DMCActor(
            obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
            hidden_dim=256, use_layer_norm=True
        ).to(self.device)
        self.opponent_model.eval()

        # SP对手池
        self.sp_pool = [deepcopy(self.opponent_model)]
        self.sp_pool_size = 3

        # Episode buffer (批量收集)
        self.episode_buffers = []

        # Running return baseline (REINFORCE方差降低)
        self._ret_ema_mean = 0.0
        self._ret_ema_var = 1.0
        self._ret_ema_decay = 0.99

        # 统计
        self.episode_count = 0
        self.best_wr = 0.0
        self.save_dir = None

        # 健康度监控
        self.health_monitor = HealthMonitor(check_interval=1000)

        # LR Scheduler
        self.lr_scheduler = None

    def init_lr_scheduler(self, total_episodes, warmup_episodes=10000):
        current_lr = self.optimizer.param_groups[0]['lr']
        self.lr_scheduler = CosineLRScheduler(
            self.optimizer,
            warmup_steps=warmup_episodes,
            total_steps=total_episodes,
            lr_max=current_lr,
            lr_min=current_lr * 0.01,  # 衰减到1%
        )
        logger.info(f"[{self.role}] LR Scheduler: warmup={warmup_episodes}, total={total_episodes}")

    def _is_my_role(self, player_id, bankers):
        is_banker = player_id in bankers
        return is_banker == self.is_banker_role

    def _get_model_for_player(self, is_banker):
        if is_banker == self.is_banker_role:
            return self.model
        else:
            return self.opponent_model

    def _compute_step_reward(self, game, player_id, bankers):
        """赢轮step reward（同V18）"""
        room = game.room
        reward = 0.0

        winner = getattr(room, 'last_epoch_winner', -1)
        if winner < 0 or winner > 3:
            return 0.0

        trick_score = 0
        if hasattr(room, 'last_epoch_cards') and room.last_epoch_cards:
            for player_cards in room.last_epoch_cards:
                for c in player_cards:
                    if hasattr(c, 'name') and c.name in ('5', '10', 'K'):
                        trick_score += {'5': 5, '10': 10, 'K': 10}[c.name]

        winner_is_banker = winner in bankers
        player_is_banker = player_id in bankers
        same_team = (winner_is_banker == player_is_banker)

        if same_team:
            reward += self.step_reward_scale
            reward += trick_score / self.score_weight
        else:
            reward -= self.step_reward_scale
            reward -= trick_score / self.score_weight

        return reward

    def _get_rule_action(self, game, player_id):
        """规则AI选择动作（同V18，含_validate_follow预过滤）"""
        from server.ai import AI
        from server.card import card_from_str
        from rl_shengji.env import id_to_card_type
        room = game.room
        p = room.players[player_id]
        ai = AI(p, room.now_level, room.now_color, room.score_koupai)
        is_first = len(room.epoch_cards) == 0
        play_cards = ai.decide_play(
            room.epoch_cards,
            [room.players[s] for s in room.epoch_players],
            is_first, room.score_now
        )
        actions = game.get_legal_actions(player_id)
        if not play_cards or not actions:
            return 0, actions

        first_cards = room.epoch_cards[0] if room.epoch_cards else None
        action_valid = []
        for i, (_, cids, _) in enumerate(actions):
            if first_cards is not None:
                card_strs_i = [id_to_card_type(c) for c in cids]
                cards_i = [card_from_str(s) for s in card_strs_i]
                valid, _ = room._validate_follow(cards_i, first_cards, p)
                action_valid.append(valid)
            else:
                action_valid.append(True)

        card_strs = sorted([c.card_type for c in play_cards])
        for i, (_, cids, _) in enumerate(actions):
            if not action_valid[i]:
                continue
            a_strs = sorted([id_to_card_type(c) for c in cids])
            if a_strs == card_strs:
                return i, actions

        def rank_set(strs):
            return sorted([s.rsplit('-', 1)[0] for s in strs])
        ai_ranks = rank_set(card_strs)
        for i, (_, cids, _) in enumerate(actions):
            if not action_valid[i]:
                continue
            a_strs = sorted([id_to_card_type(c) for c in cids])
            if rank_set(a_strs) == ai_ranks and len(cids) == len(card_strs):
                return i, actions

        for i, (_, cids, _) in enumerate(actions):
            if not action_valid[i]:
                continue
            if len(cids) == len(play_cards):
                return i, actions

        for i, valid in enumerate(action_valid):
            if valid:
                return i, actions

        return 0, actions

    def _get_dmc_action(self, game, player_id, bankers, model, deterministic=False):
        """用DMC Actor选择动作（无value输出）"""
        obs = encode_obs_v12(game, player_id, bankers)
        legal_mask = get_legal_action_mask_54(game, player_id)
        actions = game.get_legal_actions(player_id)

        if len(actions) == 0:
            return 0, 0, obs, legal_mask, 0.0
        if len(actions) == 1:
            ct_idx = action_idx_to_card_type_idx(0, actions)
            return ct_idx, ct_idx, obs, legal_mask, 0.0

        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            mask_t = torch.FloatTensor(legal_mask).unsqueeze(0).to(self.device)
            action_ct, log_prob = model.get_action(obs_t, mask_t, deterministic=deterministic)
            ct_idx = action_ct.item()
            log_prob_val = log_prob.item()

        return ct_idx, ct_idx, obs, legal_mask, log_prob_val

    def collect_episode(self, use_self_play=False):
        """收集一局完整轨迹 → 存入EpisodeBuffer"""
        game = ShengjiGame()
        room = game.room
        bankers = list(room.bankers) if room.bankers else [0, 2]

        buf = EpisodeBuffer(gamma=self.gamma)
        prev_epoch_count = room.epoch_count
        fallbacks = 0
        enum_mismatches = 0
        n_steps = 0
        current_trick_my_steps = []  # 当前轮中我方step的索引

        sp_model = None
        if use_self_play and self.sp_pool:
            sp_model = random.choice(self.sp_pool)

        while not game.is_over():
            player_id = game.get_current_player()
            if player_id < 0:
                break
            actions = game.get_legal_actions(player_id)
            if not actions:
                break

            n_steps += 1
            is_mine = self._is_my_role(player_id, bankers)
            is_banker = player_id in bankers

            if is_mine:
                if len(actions) == 1:
                    ct_idx = action_idx_to_card_type_idx(0, actions)
                    obs = encode_obs_v12(game, player_id, bankers)
                    legal_mask = get_legal_action_mask_54(game, player_id)
                    buf.add(obs, legal_mask, ct_idx, step_reward=0.0)
                    current_trick_my_steps.append(len(buf.rewards) - 1)
                    action_idx = 0
                else:
                    model = self._get_model_for_player(is_banker)
                    ct_idx, action_ct_idx, obs, legal_mask, log_prob = \
                        self._get_dmc_action(game, player_id, bankers, model)
                    action_idx = card_type_idx_to_action_idx(ct_idx, actions)
                    buf.add(obs, legal_mask, ct_idx, step_reward=0.0)
                    current_trick_my_steps.append(len(buf.rewards) - 1)
            else:
                if use_self_play and sp_model is not None:
                    ct_idx, _, obs, legal_mask, _ = self._get_dmc_action(
                        game, player_id, bankers, sp_model, deterministic=True
                    )
                    action_idx = card_type_idx_to_action_idx(ct_idx, actions)
                else:
                    action_idx, _ = self._get_rule_action(game, player_id)

            game.step(action_idx)

            # 轮完成 → step reward分给该轮所有我方step
            current_epoch_count = room.epoch_count
            if current_epoch_count > prev_epoch_count:
                if current_trick_my_steps:
                    sr = self._compute_step_reward(game, player_id, bankers)
                    per_step_sr = sr / len(current_trick_my_steps)
                    for idx in current_trick_my_steps:
                        buf.rewards[idx] += per_step_sr
                current_trick_my_steps = []
                prev_epoch_count = current_epoch_count

        # 最终payoff
        payoffs = game.get_payoffs()
        score_now = getattr(room, 'score_now', 0)

        self.health_monitor.record_episode(
            payoffs, score_now, n_steps, fallbacks, enum_mismatches
        )

        if payoffs is None:
            return None, score_now

        # 计算我方payoff
        my_team = None
        for pid in range(4):
            if self._is_my_role(pid, bankers):
                my_team = pid % 2
                break
        if my_team is None:
            return payoffs, score_now

        my_payoff = payoffs[my_team]

        # 计算MC returns并存入buffer
        returns = buf.compute_returns(my_payoff, self.final_reward_scale)

        # 存入批量buffer
        self.episode_buffers.append({
            'obs': buf.observations,
            'legal_mask': buf.legal_masks,
            'actions': buf.actions,
            'returns': returns,
        })

        return payoffs, score_now

    def train_step(self):
        """纯DMC训练更新：REINFORCE with return normalization"""
        if len(self.episode_buffers) < self.batch_episodes:
            return None

        # 收集所有数据
        all_obs = []
        all_masks = []
        all_actions = []
        all_returns = []

        for ep_buf in self.episode_buffers:
            all_obs.extend(ep_buf['obs'])
            all_masks.extend(ep_buf['legal_mask'])
            all_actions.extend(ep_buf['actions'])
            all_returns.extend(ep_buf['returns'])

        # 清空episode buffer
        self.episode_buffers = []

        n_samples = len(all_obs)
        if n_samples == 0:
            return None

        obs_t = torch.FloatTensor(np.array(all_obs)).to(self.device)
        mask_t = torch.FloatTensor(np.array(all_masks)).to(self.device)
        actions_t = torch.LongTensor(all_actions).to(self.device)
        returns_t = torch.FloatTensor(all_returns).to(self.device)

        # Running return baseline (EMA) — 比per-batch归一化更稳定
        batch_mean = returns_t.mean().item()
        batch_var = returns_t.var().item()
        self._ret_ema_mean = self._ret_ema_decay * self._ret_ema_mean + (1 - self._ret_ema_decay) * batch_mean
        self._ret_ema_var = self._ret_ema_decay * self._ret_ema_var + (1 - self._ret_ema_decay) * batch_var
        ret_std = math.sqrt(self._ret_ema_var) + 1e-8

        # Advantage = (return - running_mean) / running_std
        advantage = (returns_t - self._ret_ema_mean) / ret_std

        total_policy_loss = 0
        total_entropy = 0
        n_updates = 0

        for _ in range(self.update_epochs):
            # Shuffle
            indices = torch.randperm(n_samples)
            batch_size = min(256, n_samples)

            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                idx = indices[start:end]

                b_obs = obs_t[idx]
                b_mask = mask_t[idx]
                b_actions = actions_t[idx]
                b_returns = advantage[idx]

                # Evaluate current policy
                log_probs, entropy = self.model.evaluate_actions(b_obs, b_mask, b_actions)

                # REINFORCE: L = -E[log π(a|s) * advantage]
                policy_loss = -(log_probs * b_returns).mean()

                # Entropy bonus
                entropy_loss = -entropy.mean()

                # Total loss
                loss = policy_loss + self.entropy_coef * entropy_loss

                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_entropy += entropy.mean().item()
                n_updates += 1

        return {
            'policy_loss': total_policy_loss / max(n_updates, 1),
            'entropy': total_entropy / max(n_updates, 1),
            'n_updates': n_updates,
            'return_mean': batch_mean,
            'return_std': math.sqrt(batch_var),
            'baseline_mean': self._ret_ema_mean,
            'baseline_std': ret_std,
        }

    def evaluate(self, num_games=500):
        """评估当前策略 vs 规则AI（同V18）"""
        wins = 0
        games = 0
        scores = []
        payoffs_none = 0

        for game_idx in range(num_games):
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
                is_mine = self._is_my_role(pid, bankers)

                if is_mine:
                    model = self._get_model_for_player(is_banker)
                    ct_idx, _, obs, legal_mask, _ = self._get_dmc_action(
                        game, pid, bankers, model, deterministic=True
                    )
                    action_idx = card_type_idx_to_action_idx(ct_idx, actions)
                else:
                    action_idx, _ = self._get_rule_action(game, pid)

                game.step(action_idx)

            payoffs = game.get_payoffs()
            score_now = getattr(room, 'score_now', 0)
            scores.append(score_now)

            if payoffs is None:
                payoffs_none += 1
                continue

            my_team = None
            for pid in range(4):
                if self._is_my_role(pid, bankers):
                    my_team = pid % 2
                    break

            if my_team is not None:
                games += 1
                if payoffs[my_team] > 0:
                    wins += 1

        wr = wins / max(games, 1)
        avg_score = np.mean(scores) if scores else 0

        return {
            'role': self.role,
            'win_rate': wr,
            'games': games,
            'avg_score': avg_score,
            'payoffs_none': payoffs_none,
            'num_games': num_games,
        }

    def save(self, path, meta=None):
        save_dict = {
            'model': self.model.state_dict(),
            'opponent_model': self.opponent_model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'role': self.role,
        }
        if meta:
            save_dict['meta'] = meta
        torch.save(save_dict, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if 'model' in ckpt:
            self.model.load_state_dict(ckpt['model'])
            if 'opponent_model' in ckpt:
                self.opponent_model.load_state_dict(ckpt['opponent_model'])
            if 'optimizer' in ckpt:
                self.optimizer.load_state_dict(ckpt['optimizer'])
            logger.info(f"[{self.role}] V19模型加载成功: {path}")
        # 兼容V18 PPO格式（只加载shared+actor权重）
        elif 'banker_model' in ckpt:
            key = 'banker_model' if self.is_banker_role else 'xianjia_model'
            state = ckpt[key]
            # 过滤掉critic权重
            actor_state = {k: v for k, v in state.items() if not k.startswith('critic')}
            self.model.load_state_dict(actor_state, strict=False)
            logger.info(f"[{self.role}] V18 PPO格式部分加载成功(忽略critic): {path}")


def main():
    parser = argparse.ArgumentParser(description='DMC V19 Pure Monte Carlo Trainer')
    parser.add_argument('--role', type=str, required=True, choices=['banker', 'xianjia'],
                        help='训练角色：banker(庄家) 或 xianjia(闲家)')
    parser.add_argument('--num_episodes', type=int, default=100000)
    parser.add_argument('--eval_interval', type=int, default=5000)
    parser.add_argument('--eval_games', type=int, default=500)
    parser.add_argument('--save_dir', type=str, default=None,
                        help='默认: rl_dmc/models_v19_banker 或 models_v19_xianjia')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--gamma', type=float, default=0.995)
    parser.add_argument('--entropy_coef', type=float, default=0.01)
    parser.add_argument('--batch_episodes', type=int, default=32,
                        help='收集N局后批量更新(纯DMC需较大batch降方差)')
    parser.add_argument('--update_epochs', type=int, default=1,
                        help='纯DMC默认1epoch（无PPO clip，多epoch会策略偏移）')
    parser.add_argument('--self_play_start', type=int, default=20000)
    parser.add_argument('--self_play_ratio', type=float, default=0.3)
    parser.add_argument('--final_reward_scale', type=float, default=1.0,
                        help='MC return中final payoff的缩放')
    parser.add_argument('--step_reward_scale', type=float, default=0.02,
                        help='赢轮step reward缩放(纯DMC需小scale，让final payoff主导)')
    parser.add_argument('--score_weight', type=float, default=100.0)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--load_from', type=str, default=None)
    args = parser.parse_args()

    # 保存目录
    if args.save_dir is None:
        args.save_dir = f'rl_dmc/models_v19_{args.role}'
    save_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        args.save_dir
    )
    os.makedirs(save_dir, exist_ok=True)

    # 日志文件
    log_file = f'/tmp/v19_{args.role}_train.log'
    if not logger.handlers:
        _fh = logging.FileHandler(log_file, mode='w')
        _fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(_fh)
        _sh = logging.StreamHandler()
        _sh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(_sh)

    # 初始化训练器
    trainer = DMCTrainerV19(
        role=args.role,
        lr=args.lr,
        gamma=args.gamma,
        entropy_coef=args.entropy_coef,
        self_play_start=args.self_play_start,
        self_play_ratio=args.self_play_ratio,
        final_reward_scale=args.final_reward_scale,
        score_weight=args.score_weight,
        step_reward_scale=args.step_reward_scale,
        batch_episodes=args.batch_episodes,
        update_epochs=args.update_epochs,
        device=args.device,
    )
    trainer.save_dir = save_dir

    if args.load_from:
        trainer.load(args.load_from)

    # LR scheduler
    trainer.init_lr_scheduler(
        total_episodes=args.num_episodes,
        warmup_episodes=10000
    )

    # 训练循环
    role_cn = '庄家' if args.role == 'banker' else '闲家'
    logger.info("=" * 60)
    logger.info(f"DMC V19 Pure Monte Carlo Training Start — {role_cn}专训")
    logger.info(f"  role={args.role}, obs_dim={OBS_DIM_V12}, action_dim={ACTION_DIM_V12}")
    logger.info(f"  lr={args.lr}, entropy_coef={args.entropy_coef}")
    logger.info(f"  gamma={args.gamma}, final_reward_scale={args.final_reward_scale}")
    logger.info(f"  batch_episodes={args.batch_episodes}, update_epochs={args.update_epochs}")
    logger.info(f"  step_reward_scale={args.step_reward_scale}")
    logger.info(f"  self_play_start={args.self_play_start}, self_play_ratio={args.self_play_ratio}")
    logger.info(f"  eval_games={args.eval_games}")
    logger.info(f"  device={trainer.device}")
    logger.info(f"  基线: 规则AI 庄49.2%/闲50.8% (修复后)")
    logger.info(f"  算法: 纯DMC REINFORCE (无Value head, 无GAE, 无PPO clip)")
    logger.info("=" * 60)

    start_time = time.time()
    all_metrics = []
    ep_rewards = deque(maxlen=100)

    for ep in range(1, args.num_episodes + 1):
        # Self-play
        use_sp = (ep >= args.self_play_start and
                  random.random() < args.self_play_ratio)

        # 收集
        payoffs, score_now = trainer.collect_episode(use_self_play=use_sp)

        if payoffs is not None:
            my_team = None
            game = None  # 已在collect_episode中释放
            # 用episode buffers中的最终return近似
            if trainer.episode_buffers:
                last_ep = trainer.episode_buffers[-1]
                if last_ep['returns']:
                    ep_rewards.append(last_ep['returns'][-1])
                else:
                    ep_rewards.append(0.0)
            else:
                ep_rewards.append(0.0)
        else:
            ep_rewards.append(0.0)

        # 训练（batch_episodes局后触发）
        train_metrics = trainer.train_step()

        # LR scheduler
        if trainer.lr_scheduler:
            trainer.lr_scheduler.step()

        trainer.episode_count += 1

        # SP对手池更新
        if ep % 5000 == 0 and ep >= args.self_play_start:
            new_opp = deepcopy(trainer.model)
            new_opp.eval()
            trainer.sp_pool.append(new_opp)
            if len(trainer.sp_pool) > trainer.sp_pool_size:
                trainer.sp_pool.pop(0)
            logger.info(f"Ep{ep} | SP对手池更新, pool_size={len(trainer.sp_pool)}")

        # 定期评估
        if ep % args.eval_interval == 0:
            elapsed = time.time() - start_time
            ep_per_s = ep / elapsed if elapsed > 0 else 0

            eval_result = trainer.evaluate(num_games=args.eval_games)

            current_lr = trainer.lr_scheduler.get_lr() if trainer.lr_scheduler else args.lr

            # 保存checkpoint
            ckpt_path = os.path.join(save_dir, f'dmc_v19_{args.role}_ep{ep}.pt')
            trainer.save(ckpt_path, meta={
                'episode': ep,
                'eval': eval_result,
                'ep_per_s': ep_per_s,
                'lr': current_lr,
            })

            # 保存best
            if eval_result['win_rate'] > trainer.best_wr:
                trainer.best_wr = eval_result['win_rate']
                best_path = os.path.join(save_dir, f'dmc_v19_{args.role}_best.pt')
                trainer.save(best_path, meta={
                    'episode': ep,
                    'eval': eval_result,
                    'ep_per_s': ep_per_s,
                    'lr': current_lr,
                })

            # 净提升
            baseline = 0.492 if args.role == 'banker' else 0.508
            net_gain = eval_result['win_rate'] - baseline

            log_msg = (
                f"Ep{ep} | {role_cn}WR={eval_result['win_rate']:.1%} "
                f"(净提升={net_gain:+.1%}) | "
                f"avg_sc={eval_result['avg_score']:.1f} | "
                f"均值R={np.mean(ep_rewards):.3f} | "
                f"lr={current_lr:.2e} | "
                f"SP池={len(trainer.sp_pool)} | "
                f"{ep_per_s:.1f}ep/s | "
                f"best={trainer.best_wr:.1%}"
            )
            logger.info(log_msg)

            # 保存eval结果
            eval_path = os.path.join(save_dir, f'eval_ep{ep}.json')
            with open(eval_path, 'w') as f:
                json.dump(eval_result, f, indent=2)

            all_metrics.append({
                'episode': ep,
                **eval_result,
                'net_gain': net_gain,
                'ep_per_s': ep_per_s,
                'avg_reward': float(np.mean(ep_rewards)),
                'lr': current_lr,
            })

        # 健康度监控
        if ep % 1000 == 0:
            health = trainer.health_monitor.check()
            if health:
                alert_msg = f"Ep{ep} | 健康度: pn={health['payoffs_none_rate']:.3%} " \
                           f"fb={health['fallback_rate']:.3%} " \
                           f"avg_sc={health['avg_score']:.1f}±{health['std_score']:.1f} " \
                           f"avg_steps={health['avg_steps']:.0f}"
                if health['alerts']:
                    alert_msg += " | " + " | ".join(health['alerts'])
                    logger.warning(alert_msg)
                else:
                    logger.info(alert_msg)

        # 短日志
        if ep % 1000 == 0 and ep % args.eval_interval != 0:
            elapsed = time.time() - start_time
            ep_per_s = ep / elapsed if elapsed > 0 else 0
            n_buf = len(trainer.episode_buffers)
            lr_now = trainer.lr_scheduler.get_lr() if trainer.lr_scheduler else args.lr
            logger.info(
                f"Ep{ep} | mean_R={np.mean(ep_rewards):.3f} | "
                f"buf_eps={n_buf}/{trainer.batch_episodes} | lr={lr_now:.2e} | {ep_per_s:.1f}ep/s"
            )

    # 训练结束
    elapsed = time.time() - start_time
    logger.info(f"\n训练完成! 总耗时={elapsed:.0f}s, {args.num_episodes/elapsed:.1f}ep/s")
    logger.info(f"最佳{role_cn}胜率={trainer.best_wr:.1%}")

    # 保存最终模型
    final_path = os.path.join(save_dir, f'dmc_v19_{args.role}_ep{args.num_episodes}.pt')
    trainer.save(final_path, meta={
        'episode': args.num_episodes,
        'best_wr': trainer.best_wr,
        'elapsed_seconds': elapsed,
    })

    # 保存所有评估指标
    metrics_path = os.path.join(save_dir, 'all_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)


if __name__ == '__main__':
    main()

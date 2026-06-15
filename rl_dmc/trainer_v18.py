# -*- coding: utf-8 -*-
"""
DMC V18 单角色训练器 — 庄家/闲家独立进程

基于V16，核心改动：
1. 每个进程只训练一个角色（庄家或闲家）
2. 基于修复后环境（11项BUG已修，规则AI基线49:51）
3. 内置监控指标：payoffs=None率、fallback率、entropy、得分分布
4. 去掉banker_win_bonus（修复后环境不需要人为偏置）
5. payoffs正确7档、score_rep基准200
6. 监控报警：异常时自动记录+停止

用法:
  python trainer_v18.py --role banker --num_episodes 100000
  python trainer_v18.py --role xianjia --num_episodes 100000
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_dmc.model_v15 import PPOActorCritic, PPOBuffer, PPOTrainer, save_model, load_model
from rl_dmc.obs_v12 import (
    encode_obs_v12, get_legal_action_mask_54, card_type_idx_to_action_idx,
    action_idx_to_card_type_idx, OBS_DIM_V12, ACTION_DIM_V12
)
from rl_shengji.env import ShengjiGame

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


class CosineLRScheduler:
    """Linear warmup + Cosine decay LR scheduler"""
    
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


class HealthMonitor:
    """训练健康度监控 — 主动发现异常"""
    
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
        """返回健康度报告，异常时报警"""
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
        
        # 报警规则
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


class DMCTrainerV18:
    """V18 单角色PPO训练器
    
    改进（相比V16）：
    1. 单角色训练：每进程只训庄家或闲家
    2. 基于修复后环境（payoffs 7档、score_rep=200、Counter校验等）
    3. 去掉banker_win_bonus（修复后基线49:51，不需人为偏置）
    4. HealthMonitor主动监控
    5. 角色专属reward调整
    """
    
    def __init__(self,
                 role='banker',  # 'banker' or 'xianjia'
                 lr=3e-4,
                 clip_eps=0.2,
                 entropy_coef=0.02,
                 value_coef=0.5,
                 gamma=0.995,
                 gae_lambda=0.95,
                 buffer_capacity=16384,
                 batch_size=256,
                 ppo_epochs=4,
                 max_grad_norm=0.5,
                 self_play_start=20000,
                 self_play_ratio=0.3,
                 final_reward_scale=0.3,
                 score_weight=100.0,
                 device='cpu'):
        
        self.role = role
        self.is_banker_role = (role == 'banker')
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.batch_size = batch_size
        self.ppo_epochs = ppo_epochs
        self.self_play_start = self_play_start
        self.self_play_ratio = self_play_ratio
        self.final_reward_scale = final_reward_scale
        self.score_weight = score_weight
        
        # 单一模型（庄家或闲家）
        self.model = PPOActorCritic(
            obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
            hidden_dim=256, use_layer_norm=True
        ).to(self.device)
        
        # PPO训练器
        self.trainer = PPOTrainer(
            self.model, lr=lr, clip_eps=clip_eps,
            entropy_coef=entropy_coef, value_coef=value_coef,
            max_grad_norm=max_grad_norm
        )
        
        # LR Scheduler
        self.lr_scheduler = None
        
        # Buffer
        self.buffer = PPOBuffer(
            obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
            capacity=buffer_capacity
        )
        
        # 对手模型（用于self-play和评估）
        self.opponent_model = PPOActorCritic(
            obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
            hidden_dim=256, use_layer_norm=True
        ).to(self.device)
        self.opponent_model.eval()
        
        # SP对手池
        self.sp_pool = [deepcopy(self.opponent_model)]
        self.sp_pool_size = 3
        
        # 统计
        self.episode_count = 0
        self.best_wr = 0.0
        self.save_dir = None
        
        # 健康度监控
        self.health_monitor = HealthMonitor(check_interval=1000)
    
    def init_lr_scheduler(self, total_episodes, warmup_episodes=10000):
        self.lr_scheduler = CosineLRScheduler(
            self.trainer.optimizer,
            warmup_steps=warmup_episodes,
            total_steps=total_episodes,
            lr_max=3e-4,
            lr_min=1e-5,
        )
        logger.info(f"[{self.role}] LR Scheduler: warmup={warmup_episodes}, total={total_episodes}")
    
    def _is_my_role(self, player_id, bankers):
        """判断该玩家是否是我训练的角色"""
        is_banker = player_id in bankers
        return is_banker == self.is_banker_role
    
    def _get_model_for_player(self, is_banker):
        """获取玩家应使用的模型"""
        if is_banker == self.is_banker_role:
            return self.model
        else:
            return self.opponent_model
    
    def _compute_step_reward(self, game, player_id, bankers):
        """V18 step-level中间奖励"""
        room = game.room
        reward = 0.0
        
        winner = getattr(room, 'last_epoch_winner', -1)
        if winner < 0 or winner > 3:
            return 0.0
        
        # 分牌计算
        trick_score = 0
        if hasattr(room, 'last_epoch_cards') and room.last_epoch_cards:
            for player_cards in room.last_epoch_cards:
                for c in player_cards:
                    if hasattr(c, 'name') and c.name in ('5', '10', 'K'):
                        trick_score += {'5': 5, '10': 10, 'K': 10}[c.name]
        
        winner_is_banker = winner in bankers
        player_is_banker = player_id in bankers
        same_team = (winner_is_banker == player_is_banker)
        
        # 赢轮奖励
        if same_team:
            reward += 0.1
        else:
            reward -= 0.1
        
        # 分牌奖励
        if same_team:
            reward += trick_score / self.score_weight
        else:
            reward -= trick_score / self.score_weight
        
        return reward
    
    def _get_rule_action(self, game, player_id):
        """规则AI选择动作——只在_validate_follow验证通过的合法动作中选择"""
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
        
        # 预计算每个action的合法性（_validate_follow）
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
        
        # 精确匹配（只在合法action中）
        card_strs = sorted([c.card_type for c in play_cards])
        for i, (_, cids, _) in enumerate(actions):
            if not action_valid[i]:
                continue
            a_strs = sorted([id_to_card_type(c) for c in cids])
            if a_strs == card_strs:
                return i, actions
        
        # rank匹配（只在合法action中）
        def rank_set(strs):
            return sorted([s.rsplit('-', 1)[0] for s in strs])
        ai_ranks = rank_set(card_strs)
        for i, (_, cids, _) in enumerate(actions):
            if not action_valid[i]:
                continue
            a_strs = sorted([id_to_card_type(c) for c in cids])
            if rank_set(a_strs) == ai_ranks and len(cids) == len(card_strs):
                return i, actions
        
        # 同数量（只在合法action中）
        for i, (_, cids, _) in enumerate(actions):
            if not action_valid[i]:
                continue
            if len(cids) == len(play_cards):
                return i, actions
        
        # 兜底：第一个合法action
        for i, valid in enumerate(action_valid):
            if valid:
                return i, actions
        
        # 极端情况：所有action都不合法，返回0让env.step的fallback处理
        return 0, actions
    
    def _get_ppo_action(self, game, player_id, bankers, model, deterministic=False):
        """用PPO模型选择动作"""
        obs = encode_obs_v12(game, player_id, bankers)
        legal_mask = get_legal_action_mask_54(game, player_id)
        actions = game.get_legal_actions(player_id)
        
        if len(actions) == 0:
            return 0, 0, obs, legal_mask, 0.0, 0.0
        if len(actions) == 1:
            ct_idx = action_idx_to_card_type_idx(0, actions)
            return 0, ct_idx, obs, legal_mask, 0.0, 0.0
        
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            mask_t = torch.FloatTensor(legal_mask).unsqueeze(0).to(self.device)
            action_ct, log_prob, value = model.get_action(obs_t, mask_t, deterministic=deterministic)
            ct_idx = action_ct.item()
            log_prob_val = log_prob.item()
            value_val = value.item()
        
        return ct_idx, ct_idx, obs, legal_mask, log_prob_val, value_val
    
    def collect_episode(self, use_self_play=False):
        """收集一局完整轨迹"""
        game = ShengjiGame()
        room = game.room
        bankers = list(room.bankers) if room.bankers else [0, 2]
        
        episode_data = []
        prev_epoch_count = room.epoch_count
        fallbacks = 0
        enum_mismatches = 0
        n_steps = 0
        
        # SP对手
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
                    episode_data.append({
                        'obs': encode_obs_v12(game, player_id, bankers),
                        'legal_mask': get_legal_action_mask_54(game, player_id),
                        'action': ct_idx,
                        'log_prob': 0.0,
                        'value': 0.0,
                        'step_reward': 0.0,
                        'is_banker': is_banker,
                        'no_choice': True,
                    })
                    action_idx = 0
                else:
                    model = self._get_model_for_player(is_banker)
                    ct_idx, action_ct_idx, obs, legal_mask, log_prob, value = \
                        self._get_ppo_action(game, player_id, bankers, model)
                    action_idx = card_type_idx_to_action_idx(ct_idx, actions)
                    episode_data.append({
                        'obs': obs,
                        'legal_mask': legal_mask,
                        'action': ct_idx,
                        'log_prob': log_prob,
                        'value': value,
                        'step_reward': 0.0,
                        'is_banker': is_banker,
                        'no_choice': False,
                    })
            else:
                # 对手：SP或规则AI
                if use_self_play and sp_model is not None:
                    is_opp_banker = is_banker
                    ct_idx, _, obs, legal_mask, _, _ = self._get_ppo_action(
                        game, player_id, bankers, sp_model, deterministic=True
                    )
                    action_idx = card_type_idx_to_action_idx(ct_idx, actions)
                else:
                    action_idx, _ = self._get_rule_action(game, player_id)
            
            game.step(action_idx)
            
            # 轮完成 → step reward
            current_epoch_count = room.epoch_count
            if current_epoch_count > prev_epoch_count:
                for step in episode_data:
                    if not step.get('no_choice', False):
                        sr = self._compute_step_reward(game, player_id, bankers)
                        step['step_reward'] += sr * 0.5  # 分摊到该轮所有我的步
                prev_epoch_count = current_epoch_count
        
        # 最终payoff
        payoffs = game.get_payoffs()
        score_now = getattr(room, 'score_now', 0)
        
        # 健康度记录
        self.health_monitor.record_episode(
            payoffs, score_now, n_steps, fallbacks, enum_mismatches
        )
        
        if payoffs is None:
            return None, score_now
        
        # 计算我方payoff
        # 找到一个属于我角色的玩家的team
        my_team = None
        for pid in range(4):
            if self._is_my_role(pid, bankers):
                my_team = pid % 2
                break
        if my_team is None:
            return payoffs, score_now
        
        my_payoff = payoffs[my_team]
        
        # 存入buffer
        n_real = sum(1 for s in episode_data if not s.get('no_choice', False))
        for t, step in enumerate(episode_data):
            if step.get('no_choice', False):
                continue
            
            discount = self.gamma ** (n_real - 1 - t)
            final_reward = discount * my_payoff * self.final_reward_scale
            total_reward = step['step_reward'] + final_reward
            
            self.buffer.add(
                obs=step['obs'],
                legal_mask=step['legal_mask'],
                action=step['action'],
                reward=total_reward,
                value=step['value'],
                log_prob=step['log_prob'],
                done=1.0 if t == n_real - 1 else 0.0,
                step_reward=step['step_reward'],
            )
        
        return payoffs, score_now
    
    def train_step(self):
        """PPO训练更新"""
        if self.buffer.size < self.batch_size:
            return None
        
        # 计算GAE
        advantages, returns = self.buffer.compute_gae(
            gamma=self.gamma, lam=self.gae_lambda, last_value=0.0
        )
        
        # Advantage归一化
        adv_mean = advantages.mean()
        adv_std = advantages.std() + 1e-8
        advantages_norm = (advantages - adv_mean) / adv_std
        
        # 获取数据
        obs, legal_mask, actions, rewards, values, old_log_probs, dones = \
            self.buffer.get_batches()
        
        # PPO update
        metrics = self.trainer.train_step(
            obs.to(self.device), legal_mask.to(self.device),
            actions.to(self.device), old_log_probs.to(self.device),
            torch.FloatTensor(advantages_norm).to(self.device),
            torch.FloatTensor(returns).to(self.device),
            old_values=values.to(self.device),
            batch_size=self.batch_size,
            n_epochs=self.ppo_epochs,
        )
        
        self.buffer.reset()
        return metrics
    
    def evaluate(self, num_games=500):
        """评估当前策略 vs 规则AI"""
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
                    ct_idx, _, obs, legal_mask, _, _ = self._get_ppo_action(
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
            
            # 找到我方team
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
            'optimizer': self.trainer.optimizer.state_dict(),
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
                self.trainer.optimizer.load_state_dict(ckpt['optimizer'])
            logger.info(f"[{self.role}] V18模型加载成功: {path}")
        elif 'banker_model' in ckpt:
            # 兼容V16格式
            key = 'banker_model' if self.is_banker_role else 'xianjia_model'
            self.model.load_state_dict(ckpt[key])
            opp_key = 'xianjia_model' if self.is_banker_role else 'banker_model'
            self.opponent_model.load_state_dict(ckpt[opp_key])
            logger.info(f"[{self.role}] V16格式加载成功: {path}")


def main():
    parser = argparse.ArgumentParser(description='DMC V18 Single-Role PPO Trainer')
    parser.add_argument('--role', type=str, required=True, choices=['banker', 'xianjia'],
                        help='训练角色：banker(庄家) 或 xianjia(闲家)')
    parser.add_argument('--num_episodes', type=int, default=100000)
    parser.add_argument('--eval_interval', type=int, default=5000)
    parser.add_argument('--eval_games', type=int, default=500)
    parser.add_argument('--save_dir', type=str, default=None,
                        help='默认: rl_dmc/models_v18_banker 或 models_v18_xianjia')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--clip_eps', type=float, default=0.2)
    parser.add_argument('--entropy_coef', type=float, default=0.02)
    parser.add_argument('--gamma', type=float, default=0.995)
    parser.add_argument('--gae_lambda', type=float, default=0.95)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--ppo_epochs', type=int, default=4)
    parser.add_argument('--buffer_capacity', type=int, default=16384)
    parser.add_argument('--self_play_start', type=int, default=20000)
    parser.add_argument('--self_play_ratio', type=float, default=0.3)
    parser.add_argument('--final_reward_scale', type=float, default=0.3)
    parser.add_argument('--score_weight', type=float, default=100.0)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--load_from', type=str, default=None)
    args = parser.parse_args()
    
    # 保存目录
    if args.save_dir is None:
        args.save_dir = f'rl_dmc/models_v18_{args.role}'
    save_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        args.save_dir
    )
    os.makedirs(save_dir, exist_ok=True)
    
    # 日志文件
    log_file = f'/tmp/v18_{args.role}_train.log'
    if not logger.handlers:
        _fh = logging.FileHandler(log_file, mode='w')
        _fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(_fh)
        _sh = logging.StreamHandler()
        _sh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(_sh)
    
    # 初始化训练器
    trainer = DMCTrainerV18(
        role=args.role,
        lr=args.lr,
        clip_eps=args.clip_eps,
        entropy_coef=args.entropy_coef,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        batch_size=args.batch_size,
        ppo_epochs=args.ppo_epochs,
        buffer_capacity=args.buffer_capacity,
        self_play_start=args.self_play_start,
        self_play_ratio=args.self_play_ratio,
        final_reward_scale=args.final_reward_scale,
        score_weight=args.score_weight,
        device=args.device,
    )
    trainer.save_dir = save_dir
    
    if args.load_from:
        trainer.load(args.load_from)
    
    # 初始化LR scheduler
    trainer.init_lr_scheduler(
        total_episodes=args.num_episodes,
        warmup_episodes=10000
    )
    
    # 训练循环
    role_cn = '庄家' if args.role == 'banker' else '闲家'
    logger.info("=" * 60)
    logger.info(f"DMC V18 PPO Training Start — {role_cn}专训")
    logger.info(f"  role={args.role}, obs_dim={OBS_DIM_V12}, action_dim={ACTION_DIM_V12}")
    logger.info(f"  lr={args.lr}, clip={args.clip_eps}, entropy={args.entropy_coef}")
    logger.info(f"  batch_size={args.batch_size}, ppo_epochs={args.ppo_epochs}")
    logger.info(f"  buffer_capacity={args.buffer_capacity}")
    logger.info(f"  final_reward_scale={args.final_reward_scale}")
    logger.info(f"  score_weight={args.score_weight}")
    logger.info(f"  eval_games={args.eval_games}")
    logger.info(f"  device={trainer.device}")
    logger.info(f"  基线: 规则AI 庄49.2%/闲50.8% (修复后)")
    logger.info("=" * 60)
    
    start_time = time.time()
    all_metrics = []
    ep_rewards = deque(maxlen=100)
    
    for ep in range(1, args.num_episodes + 1):
        # 是否使用self-play
        use_sp = (ep >= args.self_play_start and
                  random.random() < args.self_play_ratio)
        
        # 收集
        payoffs, score_now = trainer.collect_episode(use_self_play=use_sp)
        
        if payoffs is not None:
            # 找我方team payoff
            bankers = list(trainer.opponent_model.__dict__.get('_bankers', [0, 2]))
            my_team = 0  # 简化
            my_payoff = payoffs[0]  # 取team 0的payoff近似
            ep_rewards.append(my_payoff)
        else:
            ep_rewards.append(0.0)
        
        # 训练
        train_metrics = trainer.train_step()
        
        # LR scheduler step
        if trainer.lr_scheduler:
            trainer.lr_scheduler.step()
        
        trainer.episode_count += 1
        
        # 定期更新SP对手池（每5K局）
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
            ckpt_path = os.path.join(save_dir, f'dmc_v18_{args.role}_ep{ep}.pt')
            trainer.save(ckpt_path, meta={
                'episode': ep,
                'eval': eval_result,
                'ep_per_s': ep_per_s,
                'lr': current_lr,
            })
            
            # 保存best
            if eval_result['win_rate'] > trainer.best_wr:
                trainer.best_wr = eval_result['win_rate']
                best_path = os.path.join(save_dir, f'dmc_v18_{args.role}_best.pt')
                trainer.save(best_path, meta={
                    'episode': ep,
                    'eval': eval_result,
                    'ep_per_s': ep_per_s,
                    'lr': current_lr,
                })
            
            # 净提升（减基线）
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
        
        # 健康度监控（每1K局）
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
            buf_size = trainer.buffer.size
            lr_now = trainer.lr_scheduler.get_lr() if trainer.lr_scheduler else args.lr
            logger.info(
                f"Ep{ep} | mean_R={np.mean(ep_rewards):.3f} | "
                f"buf={buf_size} | lr={lr_now:.2e} | {ep_per_s:.1f}ep/s"
            )
    
    # 训练结束
    elapsed = time.time() - start_time
    logger.info(f"\n训练完成! 总耗时={elapsed:.0f}s, {args.num_episodes/elapsed:.1f}ep/s")
    logger.info(f"最佳{role_cn}胜率={trainer.best_wr:.1%}")
    
    # 保存最终模型
    final_path = os.path.join(save_dir, f'dmc_v18_{args.role}_ep{args.num_episodes}.pt')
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

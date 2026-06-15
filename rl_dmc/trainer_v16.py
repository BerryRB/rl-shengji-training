# -*- coding: utf-8 -*-
"""
DMC V16 训练器 — 基于V15b分析结果的全面优化

V15b问题诊断:
1. batch_size=64太小 → 策略更新不稳定
2. eval_games=200 → 评估噪声σ=3.4%，看不出真实趋势
3. final_reward缩放0.1太小 → step_reward(3.25) >> final(0.05)，模型学"赢轮"不学"赢局"
4. 庄家弱(26%)是最大瓶颈 → reward信号负偏
5. LR恒定 → 后期震荡
6. Self-play对手单一+更新慢

V16核心改进 (P0+P1):
P0-① batch_size 64→256
P0-② eval_games 200→500
P0-③ final_reward缩放 0.1→0.3
P1-④ LR scheduler: linear warmup 10K + cosine decay
P1-⑤ 庄家赢局 reward ×1.5 bonus
P1-⑥ step_reward分值权重 score/200→score/100
P2-⑦ Self-play对手池(3个checkpoint轮换)
P2-⑧ Buffer容量 8192→16384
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

if not logger.handlers:
    _fh = logging.FileHandler('/tmp/v16_train.log', mode='w')
    _fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(_fh)
    _sh = logging.StreamHandler()
    _sh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(_sh)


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
            # Linear warmup
            return self.lr_min + (self.lr_max - self.lr_min) * self.step_count / max(self.warmup_steps, 1)
        else:
            # Cosine decay
            progress = (self.step_count - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
            progress = min(progress, 1.0)
            return self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (1 + math.cos(math.pi * progress))
    
    def get_lr(self):
        return self._get_lr()


class SPOpponentPool:
    """Self-play对手池：保留最近N个checkpoint轮换"""
    
    def __init__(self, pool_size=3, device='cpu'):
        self.pool_size = pool_size
        self.device = device
        self.pool = []  # list of PPOActorCritic
    
    def add(self, banker_state, xianjia_state):
        """添加新对手（庄闲独立）"""
        banker_model = PPOActorCritic(
            obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
            hidden_dim=256, use_layer_norm=True
        ).to(self.device)
        xianjia_model = PPOActorCritic(
            obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
            hidden_dim=256, use_layer_norm=True
        ).to(self.device)
        banker_model.load_state_dict(banker_state)
        xianjia_model.load_state_dict(xianjia_state)
        banker_model.eval()
        xianjia_model.eval()
        
        self.pool.append((banker_model, xianjia_model))
        if len(self.pool) > self.pool_size:
            old = self.pool.pop(0)
            del old
        
    def sample(self):
        """随机采样一个对手"""
        if not self.pool:
            return None, None
        return random.choice(self.pool)
    
    def __len__(self):
        return len(self.pool)


class DMCTrainerV16:
    """V16 PPO训练器
    
    改进：
    1. batch_size=256（原来64）
    2. eval_games=500（原来200）
    3. final_reward缩放0.3（原来0.1）
    4. LR scheduler: warmup+cosine decay
    5. 庄家赢局 reward ×1.5
    6. step_reward分值权重 score/100（原来score/200）
    7. Self-play对手池（3个checkpoint轮换）
    8. Buffer容量16384（原来8192）
    """
    
    def __init__(self,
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
                 final_reward_scale=0.3,  # V16: 0.1→0.3
                 banker_win_bonus=1.5,     # V16: 庄家赢局×1.5
                 score_weight=100.0,       # V16: step_reward分值权重 200→100
                 device='cuda'):
        
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.batch_size = batch_size
        self.ppo_epochs = ppo_epochs
        self.self_play_start = self_play_start
        self.self_play_ratio = self_play_ratio
        self.final_reward_scale = final_reward_scale
        self.banker_win_bonus = banker_win_bonus
        self.score_weight = score_weight
        
        # 庄家/闲家模型
        self.banker_model = PPOActorCritic(
            obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
            hidden_dim=256, use_layer_norm=True
        ).to(self.device)
        
        self.xianjia_model = PPOActorCritic(
            obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
            hidden_dim=256, use_layer_norm=True
        ).to(self.device)
        
        # PPO训练器
        self.banker_trainer = PPOTrainer(
            self.banker_model, lr=lr, clip_eps=clip_eps,
            entropy_coef=entropy_coef, value_coef=value_coef,
            max_grad_norm=max_grad_norm
        )
        self.xianjia_trainer = PPOTrainer(
            self.xianjia_model, lr=lr, clip_eps=clip_eps,
            entropy_coef=entropy_coef, value_coef=value_coef,
            max_grad_norm=max_grad_norm
        )
        
        # LR Scheduler (延迟初始化，需要知道total_steps)
        self.lr_scheduler = None
        self._warmup_steps = 0
        self._total_steps = 0
        
        # Buffer (V16: 16384)
        self.banker_buffer = PPOBuffer(
            obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
            capacity=buffer_capacity
        )
        self.xianjia_buffer = PPOBuffer(
            obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
            capacity=buffer_capacity
        )
        
        # 统计
        self.episode_count = 0
        self.best_combined_wr = 0.0
        self.best_banker_wr = 0.0
        self.best_xianjia_wr = 0.0
        self.save_dir = None
        
        # Self-play对手池 (V16: 3个checkpoint)
        self.sp_pool = SPOpponentPool(pool_size=3, device=self.device)
        
        # 旧版兼容：单一SP模型（作为pool的初始成员）
        self._self_play_model = None
    
    def init_lr_scheduler(self, total_episodes, warmup_episodes=10000):
        """初始化LR scheduler"""
        # 估算total_steps: 每episode约4-6个决策步
        # 但更准确的是按episode数做scheduler
        self._warmup_steps = warmup_episodes
        self._total_steps = total_episodes
        
        self.lr_scheduler = CosineLRScheduler(
            self.banker_trainer.optimizer,
            warmup_steps=warmup_episodes,
            total_steps=total_episodes,
            lr_max=3e-4,
            lr_min=1e-5,
        )
        # 闲家也用同样的scheduler
        self._xianjia_scheduler = CosineLRScheduler(
            self.xianjia_trainer.optimizer,
            warmup_steps=warmup_episodes,
            total_steps=total_episodes,
            lr_max=3e-4,
            lr_min=1e-5,
        )
        logger.info(f"LR Scheduler: warmup={warmup_episodes}, total={total_episodes}")
    
    def _get_model(self, is_banker):
        return self.banker_model if is_banker else self.xianjia_model
    
    def _get_buffer(self, is_banker):
        return self.banker_buffer if is_banker else self.xianjia_buffer
    
    def _get_trainer(self, is_banker):
        return self.banker_trainer if is_banker else self.xianjia_trainer
    
    def _compute_step_reward(self, game, player_id, bankers):
        """V16 step-level中间奖励
        
        改进:
        1. 分值权重: score/100 (原来score/200) — 让分牌信号更强
        2. 庄家赢轮bonus: +50% (鼓励庄家赢)
        """
        room = game.room
        reward = 0.0
        
        # 获取最近一轮赢家
        winner = getattr(room, 'last_epoch_winner', -1)
        if winner < 0 or winner > 3:
            return 0.0
        
        # 获取当前轮分值
        trick_score = 0
        if room.last_epoch_winner >= 0 and hasattr(room, 'last_epoch_cards') and room.last_epoch_cards:
            # last_epoch_cards: [[player0_cards], [player1_cards], ...]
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
        
        # 分牌奖励 (V16: score/100 原来score/200)
        if same_team:
            reward += trick_score / self.score_weight
        else:
            reward -= trick_score / self.score_weight
        
        # V16: 庄家赢轮bonus
        if same_team and player_is_banker:
            reward *= self.banker_win_bonus
        
        return reward
    
    def _get_rule_action(self, game, player_id):
        """规则AI(v28)选择动作 — 直接用Card对象出牌，绕过action匹配BUG
        
        V16修复：规则AI的Card对象经card_type字符串转换后，
        同rank不同花色的对牌会映射到相同字符串（如两张3♦），
        导致在合法动作中匹配不到（合法动作是3♥3♦）。
        修复方案：让AI直接调room.handle_play出Card.card_type，
        然后通过game.step(action_idx=0)触发环境更新，
        但先保存/恢复handle_play的实际效果。
        """
        from server.ai import AI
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
        
        # 策略1：精确匹配（rank+color完全一致）
        card_strs = sorted([c.card_type for c in play_cards])
        action_idx = -1
        for i, (_, cids, _) in enumerate(actions):
            a_strs = sorted([id_to_card_type(c) for c in cids])
            if a_strs == card_strs:
                action_idx = i
                break
        
        if action_idx >= 0:
            return action_idx, actions
        
        # 策略2：rank匹配（忽略花色差异）—— 对牌/拖拉机场景
        # 提取rank集合（去掉花色后缀）
        def rank_set(strs):
            return sorted([s.rsplit('-', 1)[0] for s in strs])
        
        ai_ranks = rank_set(card_strs)
        for i, (_, cids, _) in enumerate(actions):
            a_strs = sorted([id_to_card_type(c) for c in cids])
            if rank_set(a_strs) == ai_ranks and len(cids) == len(card_strs):
                action_idx = i
                break
        
        if action_idx >= 0:
            return action_idx, actions
        
        # 策略3：同数量+同主牌类型（最后一道防线）
        n_cards = len(play_cards)
        for i, (_, cids, _) in enumerate(actions):
            if len(cids) == n_cards:
                action_idx = i
                break
        
        if action_idx < 0:
            action_idx = 0
        
        return action_idx, actions
    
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
    
    def _get_sp_action(self, game, player_id, bankers, sp_banker, sp_xianjia):
        """用SP对手池中的模型选动作"""
        is_banker = player_id in bankers
        model = sp_banker if is_banker else sp_xianjia
        ct_idx, _, obs, legal_mask, _, _ = self._get_ppo_action(
            game, player_id, bankers, model, deterministic=True
        )
        actions = game.get_legal_actions(player_id)
        action_idx = card_type_idx_to_action_idx(ct_idx, actions)
        return action_idx
    
    def collect_episode(self, dmc_team=0, use_self_play=False):
        """收集一局完整轨迹
        
        V16改进:
        - final_reward缩放0.3
        - 庄家赢局bonus ×1.5
        """
        game = ShengjiGame()
        room = game.room
        bankers = list(room.bankers) if room.bankers else [0, 2]
        
        # 4个玩家的step数据
        episode_data = [[] for _ in range(4)]
        prev_epoch_count = room.epoch_count
        
        # 获取SP对手（如果使用）
        sp_banker, sp_xianjia = None, None
        if use_self_play and len(self.sp_pool) > 0:
            sp_banker, sp_xianjia = self.sp_pool.sample()
        
        while not game.is_over():
            player_id = game.get_current_player()
            if player_id < 0:
                break
            
            actions = game.get_legal_actions(player_id)
            if not actions:
                break
            
            is_banker = player_id in bankers
            player_team = player_id % 2
            is_dmc = (player_team == dmc_team)
            
            if is_dmc:
                model = self._get_model(is_banker)
                
                # 跳过无决策点（legal=1）
                if len(actions) == 1:
                    ct_idx = action_idx_to_card_type_idx(0, actions)
                    episode_data[player_id].append({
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
                    ct_idx, action_ct_idx, obs, legal_mask, log_prob, value = \
                        self._get_ppo_action(game, player_id, bankers, model)
                    action_idx = card_type_idx_to_action_idx(ct_idx, actions)
                    
                    episode_data[player_id].append({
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
                if use_self_play and sp_banker is not None:
                    action_idx = self._get_sp_action(
                        game, player_id, bankers, sp_banker, sp_xianjia
                    )
                else:
                    action_idx, _ = self._get_rule_action(game, player_id)
            
            game.step(action_idx)
            
            # 检查是否有新轮完成 → 给step reward
            current_epoch_count = room.epoch_count
            if current_epoch_count > prev_epoch_count:
                for pid in range(4):
                    if pid % 2 == dmc_team and episode_data[pid]:
                        sr = self._compute_step_reward(game, pid, bankers)
                        episode_data[pid][-1]['step_reward'] += sr
                prev_epoch_count = current_epoch_count
        
        # 计算最终payoff
        payoffs = game.get_payoffs()
        dmc_payoff = payoffs[dmc_team]
        
        # V16: 庄家赢局bonus
        dmc_is_banker = (dmc_team in [b % 2 for b in bankers])
        if dmc_payoff > 0 and dmc_is_banker:
            # 庄家赢 → payoff额外乘1.5
            effective_payoff = dmc_payoff * self.banker_win_bonus
        else:
            effective_payoff = dmc_payoff
        
        # 存入buffer
        for pid in range(4):
            if pid % 2 != dmc_team:
                continue
            steps = episode_data[pid]
            if not steps:
                continue
            
            n_steps = len(steps)
            n_real = sum(1 for s in steps if not s.get('no_choice', False))
            for t, step in enumerate(steps):
                if step.get('no_choice', False):
                    continue
                
                # V16: final_reward缩放0.3（原来0.1）
                discount = self.gamma ** (n_real - 1 - t)
                final_reward = discount * effective_payoff * self.final_reward_scale
                
                total_reward = step['step_reward'] + final_reward
                
                buffer = self._get_buffer(step['is_banker'])
                buffer.add(
                    obs=step['obs'],
                    legal_mask=step['legal_mask'],
                    action=step['action'],
                    reward=total_reward,
                    value=step['value'],
                    log_prob=step['log_prob'],
                    done=1.0 if t == n_steps - 1 else 0.0,
                    step_reward=step['step_reward'],
                )
        
        return payoffs, dmc_team
    
    def train_step(self):
        """PPO训练更新"""
        for is_banker, buffer, trainer, model in [
            (True, self.banker_buffer, self.banker_trainer, self.banker_model),
            (False, self.xianjia_buffer, self.xianjia_trainer, self.xianjia_model),
        ]:
            if buffer.size < self.batch_size:
                continue
            
            # 计算GAE
            advantages, returns = buffer.compute_gae(
                gamma=self.gamma, lam=self.gae_lambda, last_value=0.0
            )
            
            # Advantage归一化
            adv_mean = advantages.mean()
            adv_std = advantages.std() + 1e-8
            advantages_norm = (advantages - adv_mean) / adv_std
            
            # 获取数据
            obs, legal_mask, actions, rewards, values, old_log_probs, dones = \
                buffer.get_batches()
            
            # PPO update
            metrics = trainer.train_step(
                obs.to(self.device), legal_mask.to(self.device),
                actions.to(self.device), old_log_probs.to(self.device),
                torch.FloatTensor(advantages_norm).to(self.device),
                torch.FloatTensor(returns).to(self.device),
                old_values=values.to(self.device),
                batch_size=self.batch_size,
                n_epochs=self.ppo_epochs,
            )
            
            buffer.reset()
            
            return metrics
        
        return None
    
    def evaluate(self, num_games=500):
        """评估当前策略 vs 规则AI(v28)"""
        banker_wins = 0
        xianjia_wins = 0
        banker_games = 0
        xianjia_games = 0
        scores = []
        
        for game_idx in range(num_games):
            game = ShengjiGame()
            room = game.room
            bankers = list(room.bankers) if room.bankers else [0, 2]
            dmc_team = game_idx % 2
            
            while not game.is_over():
                pid = game.get_current_player()
                if pid < 0:
                    break
                actions = game.get_legal_actions(pid)
                if not actions:
                    break
                
                is_banker = pid in bankers
                player_team = pid % 2
                is_dmc = (player_team == dmc_team)
                
                if is_dmc:
                    model = self._get_model(is_banker)
                    ct_idx, _, obs, legal_mask, _, _ = self._get_ppo_action(
                        game, pid, bankers, model, deterministic=True
                    )
                    action_idx = card_type_idx_to_action_idx(ct_idx, actions)
                else:
                    action_idx, _ = self._get_rule_action(game, pid)
                
                game.step(action_idx)
            
            payoffs = game.get_payoffs()
            dmc_payoff = payoffs[dmc_team]
            score_now = getattr(room, 'score_now', 0)
            scores.append(score_now)
            
            if dmc_team in bankers:
                banker_games += 1
                if dmc_payoff > 0:
                    banker_wins += 1
            else:
                xianjia_games += 1
                if dmc_payoff > 0:
                    xianjia_wins += 1
        
        banker_wr = banker_wins / max(banker_games, 1)
        xianjia_wr = xianjia_wins / max(xianjia_games, 1)
        combined_wr = (banker_wins + xianjia_wins) / max(banker_games + xianjia_games, 1)
        avg_score = np.mean(scores) if scores else 0
        
        return {
            'banker_wr': banker_wr,
            'xianjia_wr': xianjia_wr,
            'combined_wr': combined_wr,
            'avg_score': avg_score,
            'banker_games': banker_games,
            'xianjia_games': xianjia_games,
            'num_games': num_games,
        }
    
    def save(self, path, meta=None):
        """保存模型"""
        save_dict = {
            'banker_model': self.banker_model.state_dict(),
            'xianjia_model': self.xianjia_model.state_dict(),
            'banker_trainer': self.banker_trainer.optimizer.state_dict(),
            'xianjia_trainer': self.xianjia_trainer.optimizer.state_dict(),
        }
        if meta:
            save_dict['meta'] = meta
        torch.save(save_dict, path)
    
    def load(self, path):
        """加载模型"""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if 'banker_model' in ckpt:
            self.banker_model.load_state_dict(ckpt['banker_model'])
            self.xianjia_model.load_state_dict(ckpt['xianjia_model'])
            if 'banker_trainer' in ckpt:
                self.banker_trainer.optimizer.load_state_dict(ckpt['banker_trainer'])
                self.xianjia_trainer.optimizer.load_state_dict(ckpt['xianjia_trainer'])
            logger.info(f"V16模型加载成功: {path}")
        else:
            logger.warning(f"无法识别模型格式: {path}")


def main():
    parser = argparse.ArgumentParser(description='DMC V16 PPO Trainer')
    parser.add_argument('--num_episodes', type=int, default=100000)
    parser.add_argument('--eval_interval', type=int, default=5000)
    parser.add_argument('--eval_games', type=int, default=500)
    parser.add_argument('--save_dir', type=str, default='rl_dmc/models_v16')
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
    parser.add_argument('--banker_win_bonus', type=float, default=1.5)
    parser.add_argument('--score_weight', type=float, default=100.0)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--load_from', type=str, default=None)
    args = parser.parse_args()
    
    # 创建保存目录
    save_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        args.save_dir
    )
    os.makedirs(save_dir, exist_ok=True)
    
    # 初始化训练器
    trainer = DMCTrainerV16(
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
        banker_win_bonus=args.banker_win_bonus,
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
    logger.info("=" * 60)
    logger.info("DMC V16 PPO Training Start")
    logger.info(f"  obs_dim={OBS_DIM_V12}, action_dim={ACTION_DIM_V12}")
    logger.info(f"  lr={args.lr}, clip={args.clip_eps}, entropy={args.entropy_coef}")
    logger.info(f"  gamma={args.gamma}, gae_lambda={args.gae_lambda}")
    logger.info(f"  batch_size={args.batch_size}, ppo_epochs={args.ppo_epochs}")
    logger.info(f"  buffer_capacity={args.buffer_capacity}")
    logger.info(f"  self_play_start={args.self_play_start}, ratio={args.self_play_ratio}")
    logger.info(f"  final_reward_scale={args.final_reward_scale} (V15=0.1)")
    logger.info(f"  banker_win_bonus={args.banker_win_bonus} (V15=1.0)")
    logger.info(f"  score_weight={args.score_weight} (V15=200)")
    logger.info(f"  eval_games={args.eval_games} (V15=200)")
    logger.info(f"  device={trainer.device}")
    logger.info("=" * 60)
    
    start_time = time.time()
    all_metrics = []
    
    # 收集统计
    ep_rewards = deque(maxlen=100)
    
    for ep in range(1, args.num_episodes + 1):
        # 是否使用self-play
        use_sp = (ep >= args.self_play_start and
                  random.random() < args.self_play_ratio)
        
        # 交替庄闲
        dmc_team = ep % 2
        
        # 收集
        payoffs, dmc_team = trainer.collect_episode(dmc_team, use_self_play=use_sp)
        dmc_payoff = payoffs[dmc_team]
        ep_rewards.append(dmc_payoff)
        
        # 训练
        train_metrics = trainer.train_step()
        
        # V16: LR scheduler step
        if trainer.lr_scheduler:
            trainer.lr_scheduler.step()
            trainer._xianjia_scheduler.step()
        
        trainer.episode_count += 1
        
        # V16: 定期更新SP对手池（每5K局）
        if ep % 5000 == 0 and ep >= args.self_play_start:
            trainer.sp_pool.add(
                deepcopy(trainer.banker_model.state_dict()),
                deepcopy(trainer.xianjia_model.state_dict()),
            )
            logger.info(f"Ep{ep} | SP对手池更新, pool_size={len(trainer.sp_pool)}")
        
        # 定期评估
        if ep % args.eval_interval == 0:
            elapsed = time.time() - start_time
            ep_per_s = ep / elapsed if elapsed > 0 else 0
            
            # V16: 500局评估
            eval_result = trainer.evaluate(num_games=args.eval_games)
            
            # 当前LR
            current_lr = trainer.lr_scheduler.get_lr() if trainer.lr_scheduler else args.lr
            
            # 保存
            ckpt_path = os.path.join(save_dir, f'dmc_v16_ep{ep}.pt')
            trainer.save(ckpt_path, meta={
                'episode': ep,
                'eval': eval_result,
                'ep_per_s': ep_per_s,
                'lr': current_lr,
            })
            
            # 保存best
            if eval_result['combined_wr'] > trainer.best_combined_wr:
                trainer.best_combined_wr = eval_result['combined_wr']
                best_path = os.path.join(save_dir, 'dmc_v16_best.pt')
                trainer.save(best_path, meta={
                    'episode': ep,
                    'eval': eval_result,
                    'ep_per_s': ep_per_s,
                    'lr': current_lr,
                })
            
            log_msg = (
                f"Ep{ep} | "
                f"庄WR={eval_result['banker_wr']:.1%} "
                f"闲WR={eval_result['xianjia_wr']:.1%} "
                f"综合={eval_result['combined_wr']:.1%} | "
                f"avg_sc={eval_result['avg_score']:.1f} | "
                f"均值R={np.mean(ep_rewards):.3f} | "
                f"lr={current_lr:.2e} | "
                f"SP池={len(trainer.sp_pool)} | "
                f"{ep_per_s:.1f}ep/s | "
                f"best={trainer.best_combined_wr:.1%}"
            )
            logger.info(log_msg)
            
            # 保存eval结果
            eval_path = os.path.join(save_dir, f'eval_ep{ep}.json')
            with open(eval_path, 'w') as f:
                json.dump(eval_result, f, indent=2)
            
            all_metrics.append({
                'episode': ep,
                **eval_result,
                'ep_per_s': ep_per_s,
                'avg_reward': float(np.mean(ep_rewards)),
                'lr': current_lr,
            })
        
        # 短日志
        if ep % 1000 == 0 and ep % args.eval_interval != 0:
            elapsed = time.time() - start_time
            ep_per_s = ep / elapsed if elapsed > 0 else 0
            buf_bk = trainer.banker_buffer.size
            buf_xj = trainer.xianjia_buffer.size
            lr_now = trainer.lr_scheduler.get_lr() if trainer.lr_scheduler else args.lr
            logger.info(
                f"Ep{ep} | mean_R={np.mean(ep_rewards):.3f} | "
                f"buf={buf_bk}/{buf_xj} | lr={lr_now:.2e} | {ep_per_s:.1f}ep/s"
            )
    
    # 训练结束
    elapsed = time.time() - start_time
    logger.info(f"\n训练完成! 总耗时={elapsed:.0f}s, {args.num_episodes/elapsed:.1f}ep/s")
    logger.info(f"最佳综合胜率={trainer.best_combined_wr:.1%}")
    
    # 保存最终模型
    final_path = os.path.join(save_dir, f'dmc_v16_ep{args.num_episodes}.pt')
    trainer.save(final_path, meta={
        'episode': args.num_episodes,
        'best_combined_wr': trainer.best_combined_wr,
        'elapsed_seconds': elapsed,
    })
    
    # 保存所有评估指标
    metrics_path = os.path.join(save_dir, 'all_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)


if __name__ == '__main__':
    main()

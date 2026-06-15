# -*- coding: utf-8 -*-
"""
DMC V17 — 闲家专精训练器

策略：不对称reward，专门训练闲家网络
- 闲家赢局 reward ×1.5 bonus（鼓励闲家抢分）
- 庄家赢局不额外bonus
- 只保存闲家模型，庄家用规则AI陪练

训练完成后，与V16的庄家模型组合使用：
  庄家 = V16 banker_model (庄WR 87%)
  闲家 = V17 xianjia_model (闲WR 目标>50%)
"""

import sys
import os
import json
import time
import random
import argparse
import logging
import math
from collections import deque
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_dmc.model_v15 import PPOActorCritic, PPOBuffer, PPOTrainer
from rl_dmc.obs_v12 import (
    encode_obs_v12, get_legal_action_mask_54, card_type_idx_to_action_idx,
    action_idx_to_card_type_idx, OBS_DIM_V12, ACTION_DIM_V12
)
from rl_shengji.env import ShengjiGame

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

if not logger.handlers:
    _fh = logging.FileHandler('/tmp/v17_train.log', mode='w')
    _fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(_fh)
    _sh = logging.StreamHandler()
    _sh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(_sh)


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


class DMCTrainerV17:
    """V17 闲家专精训练器
    
    只训练闲家模型，庄家用规则AI陪练。
    Reward设计：
    - 闲家赢轮：+0.1 + score/80（分值权重更强，鼓励抢分）
    - 闲家赢局：payoff × 1.5 bonus
    - 闲家输轮：-0.1 - score/120（输分惩罚较轻，鼓励大胆出牌）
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
                 final_reward_scale=0.3,
                 xianjia_win_bonus=1.5,
                 score_weight_win=80.0,    # 赢轮分值权重
                 score_weight_lose=120.0,  # 输轮分值权重（更轻，鼓励进攻）
                 device='cpu'):
        
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.batch_size = batch_size
        self.ppo_epochs = ppo_epochs
        self.final_reward_scale = final_reward_scale
        self.xianjia_win_bonus = xianjia_win_bonus
        self.score_weight_win = score_weight_win
        self.score_weight_lose = score_weight_lose
        
        # 只训练闲家模型
        self.xianjia_model = PPOActorCritic(
            obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
            hidden_dim=256, use_layer_norm=True
        ).to(self.device)
        
        self.xianjia_trainer = PPOTrainer(
            self.xianjia_model, lr=lr, clip_eps=clip_eps,
            entropy_coef=entropy_coef, value_coef=value_coef,
            max_grad_norm=max_grad_norm
        )
        
        # LR Scheduler
        self.lr_scheduler = None
        
        # Buffer
        self.xianjia_buffer = PPOBuffer(
            obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
            capacity=buffer_capacity
        )
        
        # 统计
        self.episode_count = 0
        self.best_xianjia_wr = 0.0
        self.save_dir = None
    
    def init_lr_scheduler(self, total_episodes, warmup_episodes=10000):
        self.lr_scheduler = CosineLRScheduler(
            self.xianjia_trainer.optimizer,
            warmup_steps=warmup_episodes,
            total_steps=total_episodes,
            lr_max=3e-4,
            lr_min=1e-5,
        )
        logger.info(f"LR Scheduler: warmup={warmup_episodes}, total={total_episodes}")
    
    def _compute_step_reward(self, game, player_id, bankers):
        """闲家视角的step reward — 不对称设计
        
        赢轮：更强的分值信号(鼓励抢分)
        输轮：较轻的惩罚(鼓励大胆进攻)
        """
        room = game.room
        reward = 0.0
        
        winner = getattr(room, 'last_epoch_winner', -1)
        if winner < 0 or winner > 3:
            return 0.0
        
        # 获取轮分值
        trick_score = 0
        if room.last_epoch_winner >= 0 and hasattr(room, 'last_epoch_cards') and room.last_epoch_cards:
            for player_cards in room.last_epoch_cards:
                for c in player_cards:
                    if hasattr(c, 'name') and c.name in ('5', '10', 'K'):
                        trick_score += {'5': 5, '10': 10, 'K': 10}[c.name]
        
        winner_is_banker = winner in bankers
        player_is_banker = player_id in bankers
        same_team = (winner_is_banker == player_is_banker)
        
        if same_team:
            # 己方赢轮：强正信号
            reward += 0.1
            reward += trick_score / self.score_weight_win  # 赢的分越多奖励越大
        else:
            # 己方输轮：较轻负信号
            reward -= 0.1
            reward -= trick_score / self.score_weight_lose  # 输的分惩罚较轻
        
        return reward
    
    def _get_rule_action(self, game, player_id):
        """规则AI(v28)选择动作 — 三级匹配策略修复card_type歧义BUG"""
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
        
        # 策略3：同数量（最后一道防线）
        n_cards = len(play_cards)
        for i, (_, cids, _) in enumerate(actions):
            if len(cids) == n_cards:
                action_idx = i
                break
        
        if action_idx < 0:
            action_idx = 0
        
        return action_idx, actions
    
    def _get_ppo_action(self, game, player_id, bankers, model, deterministic=False):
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
        
        return ct_idx, ct_idx, obs, legal_mask, log_prob.item(), value.item()
    
    def collect_episode(self, dmc_team=1, use_self_play=False):
        """收集一局 — DMC固定为闲家(team=1)"""
        game = ShengjiGame()
        room = game.room
        bankers = list(room.bankers) if room.bankers else [0, 2]
        
        episode_data = [[] for _ in range(4)]
        prev_epoch_count = room.epoch_count
        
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
                # 闲家用PPO模型
                if len(actions) == 1:
                    ct_idx = action_idx_to_card_type_idx(0, actions)
                    episode_data[player_id].append({
                        'obs': encode_obs_v12(game, player_id, bankers),
                        'legal_mask': get_legal_action_mask_54(game, player_id),
                        'action': ct_idx, 'log_prob': 0.0, 'value': 0.0,
                        'step_reward': 0.0, 'no_choice': True,
                    })
                    action_idx = 0
                else:
                    ct_idx, _, obs, legal_mask, log_prob, value = \
                        self._get_ppo_action(game, player_id, bankers, self.xianjia_model)
                    action_idx = card_type_idx_to_action_idx(ct_idx, actions)
                    episode_data[player_id].append({
                        'obs': obs, 'legal_mask': legal_mask,
                        'action': ct_idx, 'log_prob': log_prob, 'value': value,
                        'step_reward': 0.0, 'no_choice': False,
                    })
            else:
                # 庄家用规则AI
                action_idx, _ = self._get_rule_action(game, player_id)
            
            game.step(action_idx)
            
            # 检查轮完成
            current_epoch_count = room.epoch_count
            if current_epoch_count > prev_epoch_count:
                for pid in range(4):
                    if pid % 2 == dmc_team and episode_data[pid]:
                        sr = self._compute_step_reward(game, pid, bankers)
                        episode_data[pid][-1]['step_reward'] += sr
                prev_epoch_count = current_epoch_count
        
        # 最终payoff
        payoffs = game.get_payoffs()
        dmc_payoff = payoffs[dmc_team]
        
        # 闲家赢局bonus
        if dmc_payoff > 0:
            effective_payoff = dmc_payoff * self.xianjia_win_bonus
        else:
            effective_payoff = dmc_payoff
        
        # 存入buffer
        for pid in range(4):
            if pid % 2 != dmc_team:
                continue
            steps = episode_data[pid]
            if not steps:
                continue
            
            n_real = sum(1 for s in steps if not s.get('no_choice', False))
            for t, step in enumerate(steps):
                if step.get('no_choice', False):
                    continue
                discount = self.gamma ** (n_real - 1 - t)
                final_reward = discount * effective_payoff * self.final_reward_scale
                total_reward = step['step_reward'] + final_reward
                
                self.xianjia_buffer.add(
                    obs=step['obs'], legal_mask=step['legal_mask'],
                    action=step['action'], reward=total_reward,
                    value=step['value'], log_prob=step['log_prob'],
                    done=1.0 if t == n_real - 1 else 0.0,
                    step_reward=step['step_reward'],
                )
        
        return payoffs, dmc_team
    
    def train_step(self):
        if self.xianjia_buffer.size < self.batch_size:
            return None
        
        advantages, returns = self.xianjia_buffer.compute_gae(
            gamma=self.gamma, lam=self.gae_lambda, last_value=0.0
        )
        adv_mean = advantages.mean()
        adv_std = advantages.std() + 1e-8
        advantages_norm = (advantages - adv_mean) / adv_std
        
        obs, legal_mask, actions, rewards, values, old_log_probs, dones = \
            self.xianjia_buffer.get_batches()
        
        metrics = self.xianjia_trainer.train_step(
            obs.to(self.device), legal_mask.to(self.device),
            actions.to(self.device), old_log_probs.to(self.device),
            torch.FloatTensor(advantages_norm).to(self.device),
            torch.FloatTensor(returns).to(self.device),
            old_values=values.to(self.device),
            batch_size=self.batch_size,
            n_epochs=self.ppo_epochs,
        )
        
        self.xianjia_buffer.reset()
        return metrics
    
    def evaluate(self, num_games=500):
        """评估闲家模型 vs 规则AI"""
        xianjia_wins = 0
        xianjia_games = 0
        scores = []
        
        for game_idx in range(num_games):
            game = ShengjiGame()
            room = game.room
            bankers = list(room.bankers) if room.bankers else [0, 2]
            # DMC固定闲家
            dmc_team = 1
            
            while not game.is_over():
                pid = game.get_current_player()
                if pid < 0:
                    break
                actions = game.get_legal_actions(pid)
                if not actions:
                    break
                
                is_dmc = (pid % 2 == dmc_team)
                
                if is_dmc:
                    ct_idx, _, obs, legal_mask, _, _ = self._get_ppo_action(
                        game, pid, bankers, self.xianjia_model, deterministic=True
                    )
                    action_idx = card_type_idx_to_action_idx(ct_idx, actions)
                else:
                    action_idx, _ = self._get_rule_action(game, pid)
                
                game.step(action_idx)
            
            payoffs = game.get_payoffs()
            dmc_payoff = payoffs[dmc_team]
            score_now = getattr(room, 'score_now', 0)
            scores.append(score_now)
            
            xianjia_games += 1
            if dmc_payoff > 0:
                xianjia_wins += 1
        
        xianjia_wr = xianjia_wins / max(xianjia_games, 1)
        avg_score = np.mean(scores) if scores else 0
        
        return {
            'xianjia_wr': xianjia_wr,
            'avg_score': avg_score,
            'num_games': num_games,
        }
    
    def save(self, path, meta=None):
        save_dict = {
            'xianjia_model': self.xianjia_model.state_dict(),
            'xianjia_trainer': self.xianjia_trainer.optimizer.state_dict(),
        }
        if meta:
            save_dict['meta'] = meta
        torch.save(save_dict, path)
    
    def load_xianjia(self, path):
        """加载闲家模型"""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if 'xianjia_model' in ckpt:
            self.xianjia_model.load_state_dict(ckpt['xianjia_model'])
            if 'xianjia_trainer' in ckpt:
                self.xianjia_trainer.optimizer.load_state_dict(ckpt['xianjia_trainer'])
            logger.info(f"V17闲家模型加载成功: {path}")


def main():
    parser = argparse.ArgumentParser(description='DMC V17 Xianjia Specialist Trainer')
    parser.add_argument('--num_episodes', type=int, default=100000)
    parser.add_argument('--eval_interval', type=int, default=5000)
    parser.add_argument('--eval_games', type=int, default=500)
    parser.add_argument('--save_dir', type=str, default='rl_dmc/models_v17')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--clip_eps', type=float, default=0.2)
    parser.add_argument('--entropy_coef', type=float, default=0.02)
    parser.add_argument('--gamma', type=float, default=0.995)
    parser.add_argument('--gae_lambda', type=float, default=0.95)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--ppo_epochs', type=int, default=4)
    parser.add_argument('--buffer_capacity', type=int, default=16384)
    parser.add_argument('--final_reward_scale', type=float, default=0.3)
    parser.add_argument('--xianjia_win_bonus', type=float, default=1.5)
    parser.add_argument('--score_weight_win', type=float, default=80.0)
    parser.add_argument('--score_weight_lose', type=float, default=120.0)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--load_from', type=str, default=None)
    args = parser.parse_args()
    
    save_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        args.save_dir
    )
    os.makedirs(save_dir, exist_ok=True)
    
    trainer = DMCTrainerV17(
        lr=args.lr, clip_eps=args.clip_eps,
        entropy_coef=args.entropy_coef,
        gamma=args.gamma, gae_lambda=args.gae_lambda,
        batch_size=args.batch_size, ppo_epochs=args.ppo_epochs,
        buffer_capacity=args.buffer_capacity,
        final_reward_scale=args.final_reward_scale,
        xianjia_win_bonus=args.xianjia_win_bonus,
        score_weight_win=args.score_weight_win,
        score_weight_lose=args.score_weight_lose,
        device=args.device,
    )
    trainer.save_dir = save_dir
    
    if args.load_from:
        trainer.load_xianjia(args.load_from)
    
    trainer.init_lr_scheduler(total_episodes=args.num_episodes, warmup_episodes=10000)
    
    logger.info("=" * 60)
    logger.info("DMC V17 闲家专精训练 Start")
    logger.info(f"  obs_dim={OBS_DIM_V12}, action_dim={ACTION_DIM_V12}")
    logger.info(f"  batch_size={args.batch_size}, buffer={args.buffer_capacity}")
    logger.info(f"  final_reward_scale={args.final_reward_scale}")
    logger.info(f"  xianjia_win_bonus={args.xianjia_win_bonus}")
    logger.info(f"  score_weight: win={args.score_weight_win}, lose={args.score_weight_lose}")
    logger.info(f"  eval_games={args.eval_games}")
    logger.info(f"  device={trainer.device}")
    logger.info("=" * 60)
    
    start_time = time.time()
    all_metrics = []
    ep_rewards = deque(maxlen=100)
    
    for ep in range(1, args.num_episodes + 1):
        # DMC固定为闲家(team=1)
        dmc_team = 1
        
        payoffs, dmc_team = trainer.collect_episode(dmc_team)
        dmc_payoff = payoffs[dmc_team]
        ep_rewards.append(dmc_payoff)
        
        train_metrics = trainer.train_step()
        
        if trainer.lr_scheduler:
            trainer.lr_scheduler.step()
        
        trainer.episode_count += 1
        
        if ep % args.eval_interval == 0:
            elapsed = time.time() - start_time
            ep_per_s = ep / elapsed if elapsed > 0 else 0
            current_lr = trainer.lr_scheduler.get_lr() if trainer.lr_scheduler else args.lr
            
            eval_result = trainer.evaluate(num_games=args.eval_games)
            
            ckpt_path = os.path.join(save_dir, f'dmc_v17_ep{ep}.pt')
            trainer.save(ckpt_path, meta={
                'episode': ep, 'eval': eval_result,
                'ep_per_s': ep_per_s, 'lr': current_lr,
            })
            
            if eval_result['xianjia_wr'] > trainer.best_xianjia_wr:
                trainer.best_xianjia_wr = eval_result['xianjia_wr']
                best_path = os.path.join(save_dir, 'dmc_v17_best.pt')
                trainer.save(best_path, meta={
                    'episode': ep, 'eval': eval_result,
                    'ep_per_s': ep_per_s, 'lr': current_lr,
                })
            
            log_msg = (
                f"Ep{ep} | "
                f"闲WR={eval_result['xianjia_wr']:.1%} | "
                f"avg_sc={eval_result['avg_score']:.1f} | "
                f"均值R={np.mean(ep_rewards):.3f} | "
                f"lr={current_lr:.2e} | "
                f"{ep_per_s:.1f}ep/s | "
                f"best={trainer.best_xianjia_wr:.1%}"
            )
            logger.info(log_msg)
            
            eval_path = os.path.join(save_dir, f'eval_ep{ep}.json')
            with open(eval_path, 'w') as f:
                json.dump(eval_result, f, indent=2)
            
            all_metrics.append({
                'episode': ep, **eval_result,
                'ep_per_s': ep_per_s,
                'avg_reward': float(np.mean(ep_rewards)),
                'lr': current_lr,
            })
        
        if ep % 1000 == 0 and ep % args.eval_interval != 0:
            elapsed = time.time() - start_time
            ep_per_s = ep / elapsed if elapsed > 0 else 0
            buf = trainer.xianjia_buffer.size
            lr_now = trainer.lr_scheduler.get_lr() if trainer.lr_scheduler else args.lr
            logger.info(
                f"Ep{ep} | mean_R={np.mean(ep_rewards):.3f} | "
                f"buf={buf} | lr={lr_now:.2e} | {ep_per_s:.1f}ep/s"
            )
    
    elapsed = time.time() - start_time
    logger.info(f"\n训练完成! 总耗时={elapsed:.0f}s, {args.num_episodes/elapsed:.1f}ep/s")
    logger.info(f"最佳闲家胜率={trainer.best_xianjia_wr:.1%}")
    
    final_path = os.path.join(save_dir, f'dmc_v17_ep{args.num_episodes}.pt')
    trainer.save(final_path, meta={
        'episode': args.num_episodes,
        'best_xianjia_wr': trainer.best_xianjia_wr,
        'elapsed_seconds': elapsed,
    })
    
    metrics_path = os.path.join(save_dir, 'all_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)


if __name__ == '__main__':
    main()

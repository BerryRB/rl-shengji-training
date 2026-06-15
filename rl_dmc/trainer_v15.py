# -*- coding: utf-8 -*-
"""
DMC V15 训练器 — PPO + GAE + Step Reward + Self-play + Obs V12

V14根因：
1. MC Return无step-level信号(γ^10=0.90致Advantage≈常数)
2. Reward极度稀疏(26轮全0仅局末1个payoff)
3. Critic严重欠拟合(MSE=0.89, V(s)std=0.18 vs MC std=0.64)

V15核心改进：
A. GAE + Step Reward: 每步给中间奖励(赢轮+分值)，GAE(γ=0.995,λ=0.95)提供step-level信用
B. PPO: clip+entropy bonus，替代V14的Q/τ策略梯度，更稳定的策略更新
C. Self-play: 定期用当前策略对手替换规则AI，避免exploit固定策略
D. Advantage归一化: batch内标准化
F. Obs V12: 764→324维紧凑编码，零方差320→26，非零率12→19%
"""

import sys
import os
import json
import time
import random
import argparse
import logging
import multiprocessing as mp
from collections import deque, defaultdict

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
    _fh = logging.FileHandler('/tmp/v15_train.log', mode='w')
    _fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(_fh)
    _sh = logging.StreamHandler()
    _sh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(_sh)


class DMCTrainerV15:
    """V15 PPO训练器
    
    庄家/闲家各一个PPOActorCritic模型
    支持Self-play（定期切换对手为自身策略）
    """
    
    def __init__(self,
                 lr=3e-4,
                 clip_eps=0.2,
                 entropy_coef=0.02,
                 value_coef=0.5,
                 gamma=0.995,
                 gae_lambda=0.95,
                 buffer_capacity=8192,
                 batch_size=256,
                 ppo_epochs=4,
                 max_grad_norm=0.5,
                 self_play_start=10000,  # 开始self-play的episode数
                 self_play_ratio=0.3,    # self-play的比例
                 device='cuda'):
        
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.batch_size = batch_size
        self.ppo_epochs = ppo_epochs
        self.self_play_start = self_play_start
        self.self_play_ratio = self_play_ratio
        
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
        
        # Buffer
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
        self.save_dir = None
        
        # Self-play对手（延迟加载自身的checkpoint）
        self._self_play_model = None
    
    def _get_model(self, is_banker):
        return self.banker_model if is_banker else self.xianjia_model
    
    def _get_buffer(self, is_banker):
        return self.banker_buffer if is_banker else self.xianjia_buffer
    
    def _get_trainer(self, is_banker):
        return self.banker_trainer if is_banker else self.xianjia_trainer
    
    def _get_self_play_model(self):
        """获取self-play用的对手模型（庄闲合一版）"""
        if self._self_play_model is None:
            self._self_play_model = PPOActorCritic(
                obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
                hidden_dim=256, use_layer_norm=True
            ).to(self.device)
        return self._self_play_model
    
    def _update_self_play_model(self):
        """定期同步self-play对手为当前策略的混合"""
        sp_model = self._get_self_play_model()
        # 庄闲参数平均
        for sp_p, bk_p, xj_p in zip(
            sp_model.parameters(),
            self.banker_model.parameters(),
            self.xianjia_model.parameters()
        ):
            sp_p.data.copy_(0.5 * bk_p.data + 0.5 * xj_p.data)
    
    def _compute_step_reward(self, game, player_id, bankers):
        """计算step-level中间奖励
        
        奖励组成：
        1. 赢轮奖励: +0.1 (我方赢)/ -0.1 (对方赢) 
        2. 分牌奖励: 当前轮分值/200 (从玩家视角)
        """
        room = game.room
        reward = 0.0
        
        # 获取最近一轮赢家
        winner = getattr(room, 'last_epoch_winner', -1)
        if winner < 0 or winner > 3:
            return 0.0
        
        # 获取当前轮分值（从epoch_history最新一条）
        trick_score = 0
        if room.epoch_history:
            last_trick = room.epoch_history[-1]
            for card_group in last_trick.get('cards', []):
                for c in card_group:
                    if c.name in ('5', '10', 'K'):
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
            if not player_is_banker:
                reward += trick_score / 200.0
            else:
                reward += trick_score / 400.0
        else:
            if not player_is_banker:
                reward -= trick_score / 200.0
            else:
                reward -= trick_score / 400.0
        
        return reward
    
    def _get_rule_action(self, game, player_id):
        """规则AI(v28)选择动作"""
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
        card_strs = sorted([c.card_type for c in play_cards])
        action_idx = 0
        for i, (_, cids, _) in enumerate(actions):
            a_strs = sorted([id_to_card_type(c) for c in cids])
            if a_strs == card_strs:
                action_idx = i
                break
        return action_idx, actions
    
    def _get_ppo_action(self, game, player_id, bankers, model, deterministic=False):
        """用PPO模型选择动作（返回card_type_idx和action_idx）"""
        obs = encode_obs_v12(game, player_id, bankers)
        legal_mask = get_legal_action_mask_54(game, player_id)
        actions = game.get_legal_actions(player_id)
        
        if len(actions) == 0:
            return 0, 0, obs, legal_mask, 0.0, 0.0
        
        if len(actions) == 1:
            # 只有一个合法动作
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
    
    def _get_self_play_action(self, game, player_id, bankers, deterministic=True):
        """用self-play模型选动作"""
        sp_model = self._get_self_play_model()
        ct_idx, _, obs, legal_mask, _, _ = self._get_ppo_action(
            game, player_id, bankers, sp_model, deterministic=deterministic
        )
        # 转成game action idx
        actions = game.get_legal_actions(player_id)
        action_idx = card_type_idx_to_action_idx(ct_idx, actions)
        return action_idx
    
    def collect_episode(self, dmc_team=0, use_self_play=False):
        """收集一局完整轨迹
        
        改进：
        - 每步记录obs, action, log_prob, value
        - step-level reward（赢轮/分值）— 在轮结束时给所有DMC玩家
        - episode结束时计算最终payoff
        """
        game = ShengjiGame()
        room = game.room
        bankers = list(room.bankers) if room.bankers else [0, 2]
        
        # 4个玩家的step数据
        episode_data = [[] for _ in range(4)]
        prev_epoch_history_len = len(room.epoch_history)
        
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
                        'log_prob': 0.0,  # 无选择→log_prob=0
                        'value': 0.0,     # 无决策→V=0（不影响训练）
                        'step_reward': 0.0,
                        'is_banker': is_banker,
                        'no_choice': True,  # 标记跳过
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
                if use_self_play:
                    action_idx = self._get_self_play_action(game, player_id, bankers)
                else:
                    action_idx, _ = self._get_rule_action(game, player_id)
            
            game.step(action_idx)
            
            # 检查是否有新轮完成 → 给step reward
            current_epoch_history_len = len(room.epoch_history)
            if current_epoch_history_len > prev_epoch_history_len:
                # 新轮完成，给所有DMC玩家step reward
                for pid in range(4):
                    if pid % 2 == dmc_team and episode_data[pid]:
                        sr = self._compute_step_reward(game, pid, bankers)
                        episode_data[pid][-1]['step_reward'] += sr
                prev_epoch_history_len = current_epoch_history_len
        
        # 计算最终payoff
        payoffs = game.get_payoffs()
        dmc_payoff = payoffs[dmc_team]
        
        # 存入buffer
        for pid in range(4):
            if pid % 2 != dmc_team:
                continue
            steps = episode_data[pid]
            if not steps:
                continue
            
            n_steps = len(steps)
            n_real = sum(1 for s in steps if not s.get('no_choice', False))  # 有决策的步数
            for t, step in enumerate(steps):
                # 跳过无决策步骤（不存入buffer，不参与训练）
                if step.get('no_choice', False):
                    continue
                
                # 最终payoff折扣（缩放0.1使与step reward可比）
                # 只按有决策步骤数折扣，避免82%无决策步的稀释
                discount = self.gamma ** (n_real - 1 - t)
                final_reward = discount * dmc_payoff * 0.1
                
                # 总reward = step_reward + scaled_final_payoff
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
            
            # PPO update (with value clipping)
            metrics = trainer.train_step(
                obs.to(self.device), legal_mask.to(self.device),
                actions.to(self.device), old_log_probs.to(self.device),
                torch.FloatTensor(advantages_norm).to(self.device),
                torch.FloatTensor(returns).to(self.device),
                old_values=values.to(self.device),
                batch_size=self.batch_size,
                n_epochs=self.ppo_epochs,
            )
            
            # 清空buffer（on-policy）
            buffer.reset()
            
            return metrics
        
        return None
    
    def evaluate(self, num_games=1000):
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
            logger.info(f"V15模型加载成功: {path}")
        else:
            logger.warning(f"无法识别模型格式: {path}")


def _collect_worker(args_tuple):
    """Worker进程：收集轨迹（简化版，不用模型）"""
    # V15不用多进程collect——PPO需要用当前策略on-policy收集
    # 改为单进程串行collect
    pass


def main():
    parser = argparse.ArgumentParser(description='DMC V15 PPO Trainer')
    parser.add_argument('--num_episodes', type=int, default=100000)
    parser.add_argument('--eval_interval', type=int, default=5000)
    parser.add_argument('--eval_games', type=int, default=1000)
    parser.add_argument('--save_dir', type=str, default='rl_dmc/models_v15')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--clip_eps', type=float, default=0.2)
    parser.add_argument('--entropy_coef', type=float, default=0.02)
    parser.add_argument('--gamma', type=float, default=0.995)
    parser.add_argument('--gae_lambda', type=float, default=0.95)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--ppo_epochs', type=int, default=4)
    parser.add_argument('--buffer_capacity', type=int, default=8192)
    parser.add_argument('--self_play_start', type=int, default=10000)
    parser.add_argument('--self_play_ratio', type=float, default=0.3)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--load_from', type=str, default=None)
    args = parser.parse_args()
    
    # 创建保存目录
    save_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        args.save_dir
    )
    os.makedirs(save_dir, exist_ok=True)
    
    # 初始化训练器
    trainer = DMCTrainerV15(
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
        device=args.device,
    )
    trainer.save_dir = save_dir
    
    if args.load_from:
        trainer.load(args.load_from)
    
    # 训练循环
    logger.info("=" * 60)
    logger.info("DMC V15 PPO Training Start")
    logger.info(f"  obs_dim={OBS_DIM_V12}, action_dim={ACTION_DIM_V12}")
    logger.info(f"  lr={args.lr}, clip={args.clip_eps}, entropy={args.entropy_coef}")
    logger.info(f"  gamma={args.gamma}, gae_lambda={args.gae_lambda}")
    logger.info(f"  batch_size={args.batch_size}, ppo_epochs={args.ppo_epochs}")
    logger.info(f"  self_play_start={args.self_play_start}, ratio={args.self_play_ratio}")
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
        if use_sp and ep % 1000 == 0:
            trainer._update_self_play_model()
        
        # 交替庄闲
        dmc_team = ep % 2
        
        # 收集
        payoffs, dmc_team = trainer.collect_episode(dmc_team, use_self_play=use_sp)
        dmc_payoff = payoffs[dmc_team]
        ep_rewards.append(dmc_payoff)
        
        # 训练
        train_metrics = trainer.train_step()
        
        trainer.episode_count += 1
        
        # 定期评估
        if ep % args.eval_interval == 0:
            elapsed = time.time() - start_time
            ep_per_s = ep / elapsed if elapsed > 0 else 0
            
            # 快速评估（100局）
            eval_result = trainer.evaluate(num_games=args.eval_games)
            
            # 保存
            ckpt_path = os.path.join(save_dir, f'dmc_v15_ep{ep}.pt')
            trainer.save(ckpt_path, meta={
                'episode': ep,
                'eval': eval_result,
                'ep_per_s': ep_per_s,
            })
            
            # 保存best
            if eval_result['combined_wr'] > trainer.best_combined_wr:
                trainer.best_combined_wr = eval_result['combined_wr']
                best_path = os.path.join(save_dir, 'dmc_v15_best.pt')
                trainer.save(best_path, meta={
                    'episode': ep,
                    'eval': eval_result,
                    'ep_per_s': ep_per_s,
                })
            
            log_msg = (
                f"Ep{ep} | "
                f"庄WR={eval_result['banker_wr']:.1%} "
                f"闲WR={eval_result['xianjia_wr']:.1%} "
                f"综合={eval_result['combined_wr']:.1%} | "
                f"avg_sc={eval_result['avg_score']:.1f} | "
                f"均值R={np.mean(ep_rewards):.3f} | "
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
            })
        
        # 短日志
        if ep % 1000 == 0 and ep % args.eval_interval != 0:
            elapsed = time.time() - start_time
            ep_per_s = ep / elapsed if elapsed > 0 else 0
            buf_bk = trainer.banker_buffer.size
            buf_xj = trainer.xianjia_buffer.size
            logger.info(
                f"Ep{ep} | mean_R={np.mean(ep_rewards):.3f} | "
                f"buf={buf_bk}/{buf_xj} | {ep_per_s:.1f}ep/s"
            )
    
    # 训练结束
    elapsed = time.time() - start_time
    logger.info(f"\n训练完成! 总耗时={elapsed:.0f}s, {args.num_episodes/elapsed:.1f}ep/s")
    logger.info(f"最佳综合胜率={trainer.best_combined_wr:.1%}")
    
    # 保存最终模型
    final_path = os.path.join(save_dir, f'dmc_v15_ep{args.num_episodes}.pt')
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

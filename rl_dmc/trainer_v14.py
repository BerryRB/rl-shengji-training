# -*- coding: utf-8 -*-
"""
DMC V14 训练器 - 真正的Actor-Critic + 策略梯度

V10-V13的天花板~44%根因：
1. 信用分配失败：MC return让所有步骤target相同，Q(s,a)退化为V(s)
2. V13伪AC：actor_loss=MSE(Q, V+A)=MSE(Q, G)，本质仍是Q回归
3. Q(obs, action_onehot)架构：108维稀疏输入，每步只更新1个action

V14核心改进：
1. Actor loss改为策略梯度：-log_softmax(Q/τ) * advantage
2. Critic提供baseline V(s)，advantage = G_t - V(s) 实现信用分配
3. softmax(Q/τ) → π(a|s) 作为策略分布，温度τ退火
4. entropy bonus防止策略过早收敛
5. 收集轨迹时记录legal_actions_onehots用于计算log_prob
6. vs规则AI训练（对手固定，信号稳定）

评估用1000局确保统计可靠。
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
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_dmc.q_network_v2 import QNetworkV2, DMCNetworkSetV2
from rl_dmc.obs_v11 import encode_obs_v11, OBS_DIM_V11
from rl_shengji.env import ShengjiGame, NUM_CARDS, cards_to_ids, cards_to_onehot

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# 确保log输出到文件（background进程stdout可能丢失）
if not logger.handlers:
    _fh = logging.FileHandler('/tmp/v14_train.log', mode='w')
    _fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(_fh)
    # 也输出到stdout
    _sh = logging.StreamHandler()
    _sh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(_sh)


class _ObsWrapper:
    """为encode_obs_v11提供兼容接口，包装ShengjiGame"""
    def __init__(self, game, initial_bankers):
        self._game = game
        self.room = game.room
        self.initial_bankers = initial_bankers
        self.played_cards = game.room.played_cards if hasattr(game.room, 'played_cards') else []
        self.epoch_history = getattr(game.room, 'epoch_history', [])
        self.huanpai_info = getattr(game.room, 'huanpai_info', {})
        self.liangzhu_info = getattr(game.room, 'liangzhu_info', {})
        self.koupai_info = getattr(game.room, 'koupai_info', {})
        self.now_color = game.room.now_color
        self.score_now = getattr(game.room, 'score_now', 0)
        self.score_koupai = getattr(game.room, 'score_koupai', 0)
        self.bankers = list(game.room.bankers) if game.room.bankers else [0, 2]

    def get_state(self, player_id):
        return self._game.get_state(player_id)


class CriticNetwork(nn.Module):
    """Critic网络：obs → V(s)"""
    def __init__(self, obs_dim=764, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        nn.init.orthogonal_(self.net[-1].weight, gain=1.0)

    def forward(self, obs):
        return self.net(obs).squeeze(-1)


class DMCTrainerV14:
    """V14 真正的Actor-Critic训练器

    Actor: QNetworkV2 → softmax(Q/τ) → π(a|s)
    Critic: obs → V(s) baseline
    Actor loss: -log π(a|s) * A(s,a) - entropy_bonus
    Critic loss: MSE(V(s), G_t)
    """

    def __init__(self,
                 lr_actor=1e-4,
                 lr_critic=1e-3,
                 temperature_start=1.0,
                 temperature_end=0.1,
                 temperature_decay=0.999998,
                 epsilon_start=0.3,
                 epsilon_end=0.02,
                 epsilon_decay=0.99998,
                 entropy_coef=0.01,
                 buffer_capacity=100000,
                 batch_size=256,
                 hidden_dim=512,
                 gamma=0.99,
                 train_steps_per_episode=4,
                 device='cuda'):

        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.lr_actor = lr_actor
        self.lr_critic = lr_critic
        self.temperature = temperature_start
        self.temperature_end = temperature_end
        self.temperature_decay = temperature_decay
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.entropy_coef = entropy_coef
        self.batch_size = batch_size
        self.gamma = gamma
        self.train_steps = train_steps_per_episode
        self.obs_dim = OBS_DIM_V11

        # Actor网络（QNetworkV2，庄家/闲家分开）
        self.banker_actor = QNetworkV2(
            obs_dim=self.obs_dim, num_cards=NUM_CARDS,
            hidden_dim=hidden_dim, action_embed_dim=128,
            dueling=False,
        ).to(self.device)
        self.xianjia_actor = QNetworkV2(
            obs_dim=self.obs_dim, num_cards=NUM_CARDS,
            hidden_dim=hidden_dim, action_embed_dim=128,
            dueling=False,
        ).to(self.device)

        # Critic网络
        self.banker_critic = CriticNetwork(self.obs_dim, hidden_dim).to(self.device)
        self.xianjia_critic = CriticNetwork(self.obs_dim, hidden_dim).to(self.device)

        # 优化器
        self.banker_actor_opt = optim.Adam(self.banker_actor.parameters(), lr=lr_actor)
        self.banker_critic_opt = optim.Adam(self.banker_critic.parameters(), lr=lr_critic)
        self.xianjia_actor_opt = optim.Adam(self.xianjia_actor.parameters(), lr=lr_actor)
        self.xianjia_critic_opt = optim.Adam(self.xianjia_critic.parameters(), lr=lr_critic)

        # Replay Buffer - 存储完整transition（含legal_actions_onehots）
        self.banker_buffer = deque(maxlen=buffer_capacity)
        self.xianjia_buffer = deque(maxlen=buffer_capacity)

        # 统计
        self.episode_count = 0
        self.train_step_count = 0
        self.best_combined_wr = 0.0
        self.save_dir = None

        # Advantage归一化running stats
        self._adv_mean = 0.0
        self._adv_var = 1.0
        self._adv_count = 1e-8

    def _get_actor(self, is_banker):
        return self.banker_actor if is_banker else self.xianjia_actor

    def _get_critic(self, is_banker):
        return self.banker_critic if is_banker else self.xianjia_critic

    def _get_action(self, obs, actions, is_banker, greedy=False):
        """用Actor网络选择动作

        采样策略：
        - greedy模式：softmax(Q/τ) → argmax
        - 训练模式：ε概率随机，否则softmax(Q/τ)采样
        """
        num_legal = len(actions)
        if num_legal == 0:
            return 0, np.zeros(NUM_CARDS), np.zeros((0, NUM_CARDS))
        if num_legal == 1:
            onehots = np.stack([a[2] for a in actions])
            return 0, actions[0][2].copy(), onehots

        legal_onehots = np.stack([a[2] for a in actions])  # (num_legal, 108)

        if not greedy and np.random.random() < self.epsilon:
            # ε-greedy：随机选择
            action_idx = np.random.randint(num_legal)
        else:
            # softmax(Q/τ)采样（训练时）或argmax（评估时）
            with torch.no_grad():
                actor = self._get_actor(is_banker)
                obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
                a_onehots_t = torch.tensor(legal_onehots, dtype=torch.float32, device=self.device)
                q_values = actor.evaluate_actions(obs_t, a_onehots_t)

                if greedy:
                    action_idx = q_values.argmax().item()
                else:
                    # softmax采样
                    probs = torch.softmax(q_values / self.temperature, dim=-1)
                    # 确保没有NaN（温度太小时可能出现）
                    if torch.isnan(probs).any():
                        action_idx = q_values.argmax().item()
                    else:
                        dist = torch.distributions.Categorical(probs)
                        action_idx = dist.sample().item()

        return action_idx, actions[action_idx][2].copy(), legal_onehots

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

    def collect_episode(self, dmc_team=0):
        """收集一局完整轨迹（DMC vs 规则AI）

        关键改进：记录每步的legal_actions_onehots，用于计算log_prob
        """
        game = ShengjiGame()
        room = game.room
        initial_bankers = list(room.bankers) if room.bankers else [0, 2]

        # DMC玩家的step数据
        episode_data = [[] for _ in range(4)]

        while not game.is_over():
            player_id = game.get_current_player()
            if player_id < 0:
                break

            actions = game.get_legal_actions(player_id)
            if not actions:
                break

            is_banker = player_id in initial_bankers
            player_team = player_id % 2
            is_dmc = (player_team == dmc_team)

            if is_dmc:
                obs_wrapper = _ObsWrapper(game, initial_bankers)
                obs = encode_obs_v11(obs_wrapper, player_id, initial_bankers)

                action_idx, chosen_onehot, legal_onehots = self._get_action(
                    obs, actions, is_banker
                )
                episode_data[player_id].append({
                    'obs': obs.copy(),
                    'action_onehot': chosen_onehot.copy(),
                    'legal_onehots': legal_onehots.copy(),  # 关键：记录所有legal actions
                    'action_idx': action_idx,  # 在legal actions中的索引
                    'is_banker': is_banker,
                })
            else:
                action_idx, _ = self._get_rule_action(game, player_id)

            game.step(action_idx)

        # 计算payoff
        payoffs = game.get_payoffs()
        dmc_payoff = payoffs[dmc_team]

        # 构建transitions：折扣MC return
        transitions = []
        for pid in range(4):
            if pid % 2 != dmc_team:
                continue
            steps = episode_data[pid]
            if not steps:
                continue

            n_steps = len(steps)
            for t, step in enumerate(steps):
                discount = self.gamma ** (n_steps - 1 - t)
                mc_return = discount * dmc_payoff
                transitions.append({
                    'obs': step['obs'],
                    'action_onehot': step['action_onehot'],
                    'legal_onehots': step['legal_onehots'],
                    'action_idx': step['action_idx'],
                    'mc_return': mc_return,
                    'is_banker': step['is_banker'],
                })

        return transitions, payoffs, dmc_team

    def train_step(self):
        """V14训练更新：真正的策略梯度Actor-Critic（全batch化加速版）

        Critic loss: MSE(V(s), G_t)
        Actor loss: -log_softmax(Q/τ)[chosen] * advantage + entropy_bonus

        优化：Critic/Actor全部batch化，消除逐样本GPU调用
        """
        for role, buffer, actor_opt, critic_opt, actor, critic in [
            ('banker', self.banker_buffer,
             self.banker_actor_opt, self.banker_critic_opt,
             self.banker_actor, self.banker_critic),
            ('xianjia', self.xianjia_buffer,
             self.xianjia_actor_opt, self.xianjia_critic_opt,
             self.xianjia_actor, self.xianjia_critic),
        ]:
            if len(buffer) < self.batch_size:
                continue

            batch = random.sample(buffer, self.batch_size)

            # === Phase 1: 全batch收集数据 ===
            # 用numpy一次性转换，避免逐样本torch.tensor
            all_obs_np = np.stack([t['obs'] for t in batch])  # (B, obs_dim)
            all_mc_returns_np = np.array([t['mc_return'] for t in batch], dtype=np.float32)  # (B,)

            # batch化Critic计算advantage（替代逐样本调用）
            with torch.no_grad():
                all_obs_t = torch.from_numpy(all_obs_np).to(self.device)
                all_values = critic(all_obs_t).squeeze(-1)  # (B,)
                all_advantages_np = all_mc_returns_np - all_values.cpu().numpy()  # (B,)

            # 按num_legal分组，用batch索引标记
            grouped = {}  # num_legal -> list of (batch_idx, action_idx, advantage)
            for i, t in enumerate(batch):
                num_legal = t['legal_onehots'].shape[0]
                if num_legal <= 1:
                    continue
                if num_legal not in grouped:
                    grouped[num_legal] = []
                grouped[num_legal].append((i, t['action_idx'], all_advantages_np[i]))

            if grouped:
                adv_arr = np.array([adv for items in grouped.values() for _, _, adv in items])
                batch_mean = adv_arr.mean()
                batch_var = adv_arr.var() + 1e-8
                self._adv_mean = 0.99 * self._adv_mean + 0.01 * batch_mean
                self._adv_var = 0.99 * self._adv_var + 0.01 * batch_var
                self._adv_count += 1
                adv_std = np.sqrt(self._adv_var) + 1e-8
            else:
                adv_std = 1.0

            # === Phase 2: Critic更新（全batch） ===
            critic_obs_batch = torch.from_numpy(all_obs_np).to(self.device)
            critic_target_t = torch.from_numpy(all_mc_returns_np).to(self.device)

            values = critic(critic_obs_batch)
            critic_loss = nn.functional.mse_loss(values, critic_target_t.detach())

            critic_opt.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            critic_opt.step()

            # === Phase 3: Actor更新（全batch一次前向，vectorized还原） ===
            if not grouped:
                self.train_step_count += 1
                continue

            # 预计算所有obs-action pair的索引，用numpy一次性组装
            sample_list = []  # (num_legal, batch_idx, action_idx, advantage_norm)
            for num_legal, items in grouped.items():
                for item in items:
                    b_idx, a_idx, adv = item
                    sample_list.append((num_legal, b_idx, a_idx, (adv - self._adv_mean) / adv_std))

            total_valid = len(sample_list)
            if total_valid == 0:
                self.train_step_count += 1
                continue

            # 用numpy预组装所有obs-action对，避免Python循环
            num_legal_arr = np.array([s[0] for s in sample_list], dtype=np.int64)
            batch_idx_arr = np.array([s[1] for s in sample_list], dtype=np.int64)
            action_idx_arr = np.array([s[2] for s in sample_list], dtype=np.int64)
            advantages_arr = np.array([s[3] for s in sample_list], dtype=np.float32)

            # 构建flat obs和action: 每个样本重复num_legal次obs
            total_pairs = int(num_legal_arr.sum())
            flat_obs_np = np.zeros((total_pairs, all_obs_np.shape[1]), dtype=np.float32)
            flat_action_np = np.zeros((total_pairs, 108), dtype=np.float32)

            # numpy向量化构建：用np.repeat展开obs，逐样本填充action
            obs_indices = np.repeat(batch_idx_arr, num_legal_arr)  # 每个obs重复nl次
            flat_obs_np = all_obs_np[obs_indices]  # 1次numpy索引，无需循环

            # action填充：用np.concatenate一次性组装（替代for循环）
            all_legal_onehots = np.concatenate(
                [batch[int(batch_idx_arr[i])]['legal_onehots'][:int(num_legal_arr[i])]
                 for i in range(total_valid)],
                axis=0
            )  # (total_pairs, 108)
            flat_action_np = all_legal_onehots

            # 1次GPU前向
            flat_obs_t = torch.from_numpy(flat_obs_np).to(self.device)
            flat_action_t = torch.from_numpy(flat_action_np).to(self.device)
            q_flat = actor(flat_obs_t, flat_action_t).squeeze(-1)  # (total_pairs,)

            # vectorized还原: 构建padded Q值矩阵（用scatter替代for循环）
            max_nl = int(num_legal_arr.max())
            total_valid = len(sample_list)
            q_padded = torch.full((total_valid, max_nl), float('-inf'), device=self.device)

            # 用torch scatter一次性填充
            # 构建sample_id: 每个pair属于哪个sample
            sample_id_per_pair = torch.from_numpy(
                np.repeat(np.arange(total_valid), num_legal_arr)
            ).to(self.device)
            # 构建action_id: 每个pair在该sample中的action序号
            action_id_per_pair = torch.from_numpy(
                np.concatenate([np.arange(nl) for nl in num_legal_arr])
            ).to(self.device)
            q_padded[sample_id_per_pair, action_id_per_pair] = q_flat

            # 1次vectorized softmax（-inf padding保证只对有效action做softmax）
            log_probs = torch.log_softmax(q_padded / self.temperature, dim=-1)  # (V, max_nl)

            # chosen log probs
            action_idx_t = torch.from_numpy(action_idx_arr).to(self.device)
            chosen_log_probs = log_probs[torch.arange(total_valid, device=self.device), action_idx_t]

            # advantage
            advantages_t = torch.from_numpy(advantages_arr).to(self.device)

            # entropy（只对有效action计算）
            probs = torch.exp(log_probs)
            entropy_per_sample = -(probs * log_probs).sum(dim=-1)  # -inf项贡献0

            total_actor_loss = (chosen_log_probs * advantages_t).sum()
            total_entropy = entropy_per_sample.sum()

            actor_loss = total_actor_loss / total_valid - self.entropy_coef * total_entropy / total_valid

            actor_opt.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            actor_opt.step()

        self.train_step_count += 1

    def evaluate(self, num_games=1000):
        """评估当前策略 vs 规则AI(v28)，用1000局确保统计可靠"""
        from server.ai import AI
        from rl_shengji.env import id_to_card_type

        banker_wins = 0
        xianjia_wins = 0
        banker_games = 0
        xianjia_games = 0
        scores = []

        for game_idx in range(num_games):
            game = ShengjiGame()
            room = game.room
            initial_bankers = list(room.bankers) if room.bankers else [0, 2]
            dmc_team = game_idx % 2

            while not game.is_over():
                pid = game.get_current_player()
                if pid < 0:
                    break
                actions = game.get_legal_actions(pid)
                if not actions:
                    break

                is_banker = pid in initial_bankers
                player_team = pid % 2
                is_dmc = (player_team == dmc_team)

                if is_dmc:
                    obs_wrapper = _ObsWrapper(game, initial_bankers)
                    obs = encode_obs_v11(obs_wrapper, pid, initial_bankers)
                    # greedy选择：argmax Q
                    with torch.no_grad():
                        actor = self._get_actor(is_banker)
                        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
                        legal_onehots = np.stack([a[2] for a in actions])
                        a_onehots_t = torch.tensor(legal_onehots, dtype=torch.float32, device=self.device)
                        q_values = actor.evaluate_actions(obs_t, a_onehots_t)
                        action_idx = q_values.argmax().item()
                    action_idx = min(action_idx, len(actions) - 1)
                else:
                    action_idx, _ = self._get_rule_action(game, pid)

                game.step(action_idx)

            payoffs = game.get_payoffs()
            dmc_payoff = payoffs[dmc_team]
            score_now = getattr(room, 'score_now', 0)
            scores.append(score_now)

            if dmc_team in initial_bankers:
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

    def load_actor(self, path):
        """从V9/V10/V11的QNetworkV2 warm start Actor"""
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        if 'banker' in ckpt:
            self.banker_actor.load_state_dict(ckpt['banker'])
            self.xianjia_actor.load_state_dict(ckpt['xianjia'])
            logger.info(f"Actor从Q网络加载成功: {path}")
        else:
            logger.warning(f"无法识别模型格式: {path}")

    def save(self, path, meta=None):
        """保存模型"""
        save_dict = {
            'banker_actor': self.banker_actor.state_dict(),
            'banker_critic': self.banker_critic.state_dict(),
            'xianjia_actor': self.xianjia_actor.state_dict(),
            'xianjia_critic': self.xianjia_critic.state_dict(),
            'temperature': self.temperature,
            'epsilon': self.epsilon,
        }
        if meta:
            save_dict['meta'] = meta
        torch.save(save_dict, path)

    def load_full(self, path):
        """加载完整V14模型（Actor+Critic+状态）"""
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        if 'banker_actor' in ckpt:
            self.banker_actor.load_state_dict(ckpt['banker_actor'])
            self.banker_critic.load_state_dict(ckpt['banker_critic'])
            self.xianjia_actor.load_state_dict(ckpt['xianjia_actor'])
            self.xianjia_critic.load_state_dict(ckpt['xianjia_critic'])
            if 'temperature' in ckpt:
                self.temperature = ckpt['temperature']
            if 'epsilon' in ckpt:
                self.epsilon = ckpt['epsilon']
            logger.info(f"V14完整模型加载成功: {path}")
        else:
            logger.warning(f"无法识别V14模型格式: {path}")


def _collect_worker(worker_id, data_queue, param_queue, control_event,
                    banker_state_dict, xianjia_state_dict,
                    obs_dim, num_cards, hidden_dim, action_embed_dim,
                    gamma, epsilon, temperature, device_str):
    """多进程collect worker

    每个worker独立运行游戏环境，用CPU模型选action，
    通过data_queue把transitions发给主进程。

    Args:
        worker_id: worker编号
        data_queue: worker→主进程的transition数据队列
        param_queue: 主进程→worker的模型参数更新队列
        control_event: 控制事件（set=停止）
        banker_state_dict: 初始banker actor参数
        xianjia_state_dict: 初始xianjia actor参数
        obs_dim, num_cards, hidden_dim, action_embed_dim: 模型参数
        gamma: 折扣因子
        epsilon: 探索率
        temperature: softmax温度
        device_str: 设备（worker用cpu）
    """
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # 忽略Ctrl+C，由主进程控制

    device = torch.device('cpu')  # worker用CPU，避免多进程GPU竞争

    # 创建worker自己的模型副本
    banker_actor = QNetworkV2(
        obs_dim=obs_dim, num_cards=num_cards,
        hidden_dim=hidden_dim, action_embed_dim=action_embed_dim,
        dueling=False,
    ).to(device)
    xianjia_actor = QNetworkV2(
        obs_dim=obs_dim, num_cards=num_cards,
        hidden_dim=hidden_dim, action_embed_dim=action_embed_dim,
        dueling=False,
    ).to(device)
    banker_actor.load_state_dict(banker_state_dict)
    xianjia_actor.load_state_dict(xianjia_state_dict)
    banker_actor.eval()
    xianjia_actor.eval()

    # 加载规则AI需要的模块
    from rl_shengji.env import ShengjiGame

    ep_count = 0
    local_epsilon = epsilon
    local_temperature = temperature

    while not control_event.is_set():
        # 检查是否有参数更新（非阻塞）
        while not param_queue.empty():
            try:
                update = param_queue.get_nowait()
                if update is None:
                    return  # 停止信号
                banker_actor.load_state_dict(update['banker'])
                xianjia_actor.load_state_dict(update['xianjia'])
                local_epsilon = update.get('epsilon', local_epsilon)
                local_temperature = update.get('temperature', local_temperature)
            except:
                break

        # 收集一局
        dmc_team = ep_count % 2
        game = ShengjiGame()
        room = game.room
        initial_bankers = list(room.bankers) if room.bankers else [0, 2]
        episode_data = [[] for _ in range(4)]

        while not game.is_over():
            player_id = game.get_current_player()
            if player_id < 0:
                break

            actions = game.get_legal_actions(player_id)
            if not actions:
                break

            is_banker = player_id in initial_bankers
            player_team = player_id % 2
            is_dmc = (player_team == dmc_team)

            if is_dmc:
                obs_wrapper = _ObsWrapper(game, initial_bankers)
                obs = encode_obs_v11(obs_wrapper, player_id, initial_bankers)

                # Worker选action（CPU上）
                num_legal = len(actions)
                if num_legal <= 1:
                    action_idx = 0
                    chosen_onehot = actions[0][2].copy() if actions else np.zeros(num_cards)
                    legal_onehots = np.stack([a[2] for a in actions]) if actions else np.zeros((0, num_cards))
                else:
                    legal_onehots = np.stack([a[2] for a in actions])
                    actor = banker_actor if is_banker else xianjia_actor
                    with torch.no_grad():
                        obs_t = torch.tensor(obs, dtype=torch.float32)
                        a_onehots_t = torch.tensor(legal_onehots, dtype=torch.float32)
                        q_values = actor.evaluate_actions(obs_t, a_onehots_t)

                        if np.random.random() < local_epsilon:
                            action_idx = np.random.randint(num_legal)
                        else:
                            probs = torch.softmax(q_values / local_temperature, dim=-1)
                            if torch.isnan(probs).any():
                                action_idx = q_values.argmax().item()
                            else:
                                dist = torch.distributions.Categorical(probs)
                                action_idx = dist.sample().item()

                    chosen_onehot = actions[action_idx][2].copy()

                episode_data[player_id].append({
                    'obs': obs.copy(),
                    'action_onehot': chosen_onehot.copy(),
                    'legal_onehots': legal_onehots.copy(),
                    'action_idx': action_idx,
                    'is_banker': is_banker,
                })
            else:
                # 规则AI选action
                from server.ai import AI
                from rl_shengji.env import id_to_card_type
                p = room.players[player_id]
                ai = AI(p, room.now_level, room.now_color, room.score_koupai)
                is_first = len(room.epoch_cards) == 0
                play_cards = ai.decide_play(
                    room.epoch_cards,
                    [room.players[s] for s in room.epoch_players],
                    is_first, room.score_now
                )

                action_idx = 0
                if play_cards:
                    card_strs = sorted([c.card_type for c in play_cards])
                    for i, (_, cids, _) in enumerate(actions):
                        a_strs = sorted([id_to_card_type(c) for c in cids])
                        if a_strs == card_strs:
                            action_idx = i
                            break

            game.step(action_idx)

        # 计算payoff并构建transitions
        payoffs = game.get_payoffs()
        dmc_payoff = payoffs[dmc_team]

        transitions = []
        for pid in range(4):
            if pid % 2 != dmc_team:
                continue
            steps = episode_data[pid]
            if not steps:
                continue
            n_steps = len(steps)
            for t, step in enumerate(steps):
                discount = gamma ** (n_steps - 1 - t)
                mc_return = discount * dmc_payoff
                transitions.append({
                    'obs': step['obs'],
                    'action_onehot': step['action_onehot'],
                    'legal_onehots': step['legal_onehots'],
                    'action_idx': step['action_idx'],
                    'mc_return': mc_return,
                    'is_banker': step['is_banker'],
                })

        # 发送给主进程（非阻塞，队列满则丢弃）
        try:
            data_queue.put_nowait({
                'transitions': transitions,
                'payoffs': payoffs,
                'dmc_team': dmc_team,
            })
        except:
            pass  # 队列满，丢弃

        ep_count += 1

    logger.info(f"Worker {worker_id} 退出，共收集 {ep_count} 局")


def main():
    parser = argparse.ArgumentParser(description='DMC V14 真正Actor-Critic训练')
    parser.add_argument('--num_episodes', type=int, default=100000)
    parser.add_argument('--lr_actor', type=float, default=1e-4)
    parser.add_argument('--lr_critic', type=float, default=1e-3)
    parser.add_argument('--temperature_start', type=float, default=1.0)
    parser.add_argument('--temperature_end', type=float, default=0.1)
    parser.add_argument('--entropy_coef', type=float, default=0.01)
    parser.add_argument('--epsilon_start', type=float, default=0.3)
    parser.add_argument('--epsilon_end', type=float, default=0.02)
    parser.add_argument('--buffer_capacity', type=int, default=100000)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--train_steps', type=int, default=4)
    parser.add_argument('--eval_interval', type=int, default=5000)
    parser.add_argument('--save_interval', type=int, default=10000)
    parser.add_argument('--load', type=str, default=None,
                        help='从V9/V10/V11的QNetworkV2 warm start，或V14完整模型')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--save_dir', type=str, default='rl_dmc/models_v14')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='并行collect worker数（0=串行模式）')
    parser.add_argument('--param_sync_interval', type=int, default=500,
                        help='每N局向worker同步模型参数')

    args = parser.parse_args()

    trainer = DMCTrainerV14(
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        temperature_start=args.temperature_start,
        temperature_end=args.temperature_end,
        entropy_coef=args.entropy_coef,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        buffer_capacity=args.buffer_capacity,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        gamma=args.gamma,
        train_steps_per_episode=args.train_steps,
        device=args.device,
    )

    # 加载模型
    if args.load:
        path = args.load
        # 尝试V14完整模型
        ckpt = torch.load(path, map_location=trainer.device, weights_only=True)
        if 'banker_actor' in ckpt:
            trainer.load_full(path)
        elif 'banker' in ckpt:
            trainer.load_actor(path)
        else:
            logger.warning(f"无法识别模型格式: {path}")

    save_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        args.save_dir
    )
    os.makedirs(save_dir, exist_ok=True)
    trainer.save_dir = save_dir

    logger.info(f"=== DMC V14 真正Actor-Critic 训练开始 ===")
    logger.info(f"Episodes: {args.num_episodes}")
    logger.info(f"Device: {trainer.device}")
    logger.info(f"LR: actor={args.lr_actor} critic={args.lr_critic}")
    logger.info(f"Temperature: {args.temperature_start} → {args.temperature_end}")
    logger.info(f"Epsilon: {args.epsilon_start} → {args.epsilon_end}")
    logger.info(f"Entropy coef: {args.entropy_coef}")
    logger.info(f"Gamma: {args.gamma}")
    logger.info(f"Eval: 每{args.eval_interval}局 × 1000局")
    logger.info(f"Save: {save_dir}")
    logger.info(f"Workers: {args.num_workers}（0=串行）")

    start_time = time.time()

    if args.num_workers > 0:
        # ====== 并行collect模式 ======
        num_workers = args.num_workers
        mp.set_start_method('spawn', force=True)

        data_queue = mp.Queue(maxsize=num_workers * 50)  # 大缓冲
        param_queues = [mp.Queue(maxsize=1) for _ in range(num_workers)]
        control_event = mp.Event()

        # 启动workers
        workers = []
        for wid in range(num_workers):
            banker_sd = {k: v.cpu().clone() for k, v in trainer.banker_actor.state_dict().items()}
            xianjia_sd = {k: v.cpu().clone() for k, v in trainer.xianjia_actor.state_dict().items()}
            w = mp.Process(
                target=_collect_worker,
                args=(wid, data_queue, param_queues[wid], control_event,
                      banker_sd, xianjia_sd,
                      trainer.obs_dim, NUM_CARDS, 512, 128,
                      args.gamma, trainer.epsilon, trainer.temperature, 'cpu'),
                daemon=True,
            )
            w.start()
            workers.append(w)
            logger.info(f"Worker {wid} 启动 (PID={w.pid})")

        episode = 0
        last_payoffs = None
        last_dmc_team = 0

        try:
            while episode < args.num_episodes:
                # 批量取数据：一次取min(qsize, train_steps)局
                # 这样train_step可以连续跑不被collect阻塞
                batch_data = []
                try:
                    # 至少取1局
                    data = data_queue.get(timeout=10.0)
                    batch_data.append(data)
                    # 非阻塞取更多
                    while len(batch_data) < args.train_steps:
                        try:
                            data = data_queue.get_nowait()
                            batch_data.append(data)
                        except:
                            break
                except:
                    alive = [w.is_alive() for w in workers]
                    if not any(alive):
                        logger.error("所有worker已退出！")
                        break
                    continue

                # 处理收集的数据
                for data in batch_data:
                    episode += 1
                    transitions = data['transitions']
                    last_payoffs = data['payoffs']
                    last_dmc_team = data['dmc_team']

                    for t in transitions:
                        if t['is_banker']:
                            trainer.banker_buffer.append(t)
                        else:
                            trainer.xianjia_buffer.append(t)

                    # 每局衰减
                    trainer.temperature = max(
                        trainer.temperature_end,
                        trainer.temperature * trainer.temperature_decay
                    )
                    trainer.epsilon = max(
                        trainer.epsilon_end,
                        trainer.epsilon * trainer.epsilon_decay
                    )
                    trainer.episode_count += 1

                # 集中训练：对所有收集的数据做train_step
                # 每局train_steps步
                total_train_steps = len(batch_data) * args.train_steps
                for _ in range(total_train_steps):
                    trainer.train_step()

                # 定期同步参数给workers
                if episode % args.param_sync_interval == 0:
                    banker_sd = {k: v.cpu().clone() for k, v in trainer.banker_actor.state_dict().items()}
                    xianjia_sd = {k: v.cpu().clone() for k, v in trainer.xianjia_actor.state_dict().items()}
                    update = {
                        'banker': banker_sd,
                        'xianjia': xianjia_sd,
                        'epsilon': trainer.epsilon,
                        'temperature': trainer.temperature,
                    }
                    for pq in param_queues:
                        while not pq.empty():
                            try: pq.get_nowait()
                            except: break
                        try: pq.put_nowait(update)
                        except: pass

                # 打印进度
                if episode % 100 == 0:
                    elapsed = time.time() - start_time
                    eps_per_sec = episode / elapsed if elapsed > 0 else 0
                    buf_b = len(trainer.banker_buffer)
                    buf_x = len(trainer.xianjia_buffer)
                    dmc_r = np.mean([last_payoffs[p] for p in range(4) if p % 2 == last_dmc_team]) if last_payoffs is not None else 0
                    qsize = data_queue.qsize()
                    logger.info(
                        f"Ep {episode}/{args.num_episodes} | "
                        f"τ={trainer.temperature:.3f} ε={trainer.epsilon:.3f} | "
                        f"buf_b={buf_b} buf_x={buf_x} | "
                        f"DMC_R={dmc_r:.2f} | "
                        f"speed={eps_per_sec:.1f}ep/s | "
                        f"qsize={qsize} | "
                        f"time={int(elapsed)}s"
                    )

                # 评估
                if episode % args.eval_interval == 0:
                    logger.info(f"=== 评估 Episode {episode} ===")
                    trainer.banker_actor.eval()
                    trainer.xianjia_actor.eval()
                    trainer.banker_critic.eval()
                    trainer.xianjia_critic.eval()
                    eval_result = trainer.evaluate(num_games=1000)
                    trainer.banker_actor.train()
                    trainer.xianjia_actor.train()
                    trainer.banker_critic.train()
                    trainer.xianjia_critic.train()

                    combined = eval_result['combined_wr']
                    is_best = combined > trainer.best_combined_wr
                    if is_best:
                        trainer.best_combined_wr = combined

                    eval_data = {
                        'episode': episode,
                        'temperature': trainer.temperature,
                        'epsilon': trainer.epsilon,
                        'eval': eval_result,
                        'best_combined_wr': trainer.best_combined_wr,
                    }
                    eval_path = os.path.join(save_dir, f'eval_ep{episode}.json')
                    with open(eval_path, 'w') as f:
                        json.dump(eval_data, f, indent=2)

                    logger.info(
                        f"Eval: 庄家{eval_result['banker_wr']:.1%} "
                        f"闲家{eval_result['xianjia_wr']:.1%} "
                        f"综合{combined:.1%} "
                        f"闲均分{eval_result['avg_score']:.1f} "
                        f"({'BEST' if is_best else 'best=' + f'{trainer.best_combined_wr:.1%}'})"
                    )

                # 保存模型
                if episode % args.save_interval == 0:
                    meta = {
                        'episode': episode,
                        'temperature': trainer.temperature,
                        'epsilon': trainer.epsilon,
                        'best_combined_wr': trainer.best_combined_wr,
                    }
                    save_path = os.path.join(save_dir, f'dmc_v14_ep{episode}.pt')
                    trainer.save(save_path, meta)

                    is_current_best = (meta['best_combined_wr'] == trainer.best_combined_wr and
                                       trainer.best_combined_wr > 0)
                    if is_current_best:
                        best_path = os.path.join(save_dir, 'dmc_v14_best.pt')
                        trainer.save(best_path, meta)
                        best_meta_path = os.path.join(save_dir, 'dmc_v14_best_meta.json')
                        with open(best_meta_path, 'w') as f:
                            json.dump(meta, f, indent=2)

                    logger.info(f"模型已保存: {save_path}")

        finally:
            # 停止workers
            control_event.set()
            for pq in param_queues:
                try: pq.put_nowait(None)
                except: pass
            for w in workers:
                w.join(timeout=5)
                if w.is_alive():
                    w.terminate()
            logger.info("所有worker已停止")

    else:
        # ====== 串行模式（原有逻辑） ======
        for episode in range(1, args.num_episodes + 1):
            dmc_team = episode % 2

            try:
                transitions, payoffs, _ = trainer.collect_episode(dmc_team=dmc_team)

                # 存入buffer
                for t in transitions:
                    if t['is_banker']:
                        trainer.banker_buffer.append(t)
                    else:
                        trainer.xianjia_buffer.append(t)

                # 训练
                for _ in range(args.train_steps):
                    trainer.train_step()

            except Exception as e:
                logger.error(f"Episode {episode} error: {e}")
                import traceback
                traceback.print_exc()
                continue

            # 衰减温度和epsilon
            trainer.temperature = max(
                trainer.temperature_end,
                trainer.temperature * trainer.temperature_decay
            )
            trainer.epsilon = max(
                trainer.epsilon_end,
                trainer.epsilon * trainer.epsilon_decay
            )
            trainer.episode_count += 1

            # 打印进度
            if episode % 100 == 0:
                elapsed = time.time() - start_time
                eps_per_sec = episode / elapsed if elapsed > 0 else 0
                buf_b = len(trainer.banker_buffer)
                buf_x = len(trainer.xianjia_buffer)
                dmc_pids = [i for i in range(4) if i % 2 == dmc_team]
                dmc_r = np.mean([payoffs[p] for p in dmc_pids])
                logger.info(
                    f"Ep {episode}/{args.num_episodes} | "
                    f"τ={trainer.temperature:.3f} ε={trainer.epsilon:.3f} | "
                    f"buf_b={buf_b} buf_x={buf_x} | "
                    f"DMC_R={dmc_r:.2f} | "
                    f"speed={eps_per_sec:.1f}ep/s | "
                    f"time={int(elapsed)}s"
                )

            # 评估
            if episode % args.eval_interval == 0:
                logger.info(f"=== 评估 Episode {episode} ===")
                trainer.banker_actor.eval()
                trainer.xianjia_actor.eval()
                trainer.banker_critic.eval()
                trainer.xianjia_critic.eval()
                eval_result = trainer.evaluate(num_games=1000)
                trainer.banker_actor.train()
                trainer.xianjia_actor.train()
                trainer.banker_critic.train()
                trainer.xianjia_critic.train()

                combined = eval_result['combined_wr']
                is_best = combined > trainer.best_combined_wr
                if is_best:
                    trainer.best_combined_wr = combined

                eval_data = {
                    'episode': episode,
                    'temperature': trainer.temperature,
                    'epsilon': trainer.epsilon,
                    'eval': eval_result,
                    'best_combined_wr': trainer.best_combined_wr,
                }

                eval_path = os.path.join(save_dir, f'eval_ep{episode}.json')
                with open(eval_path, 'w') as f:
                    json.dump(eval_data, f, indent=2)

                logger.info(
                    f"Eval: 庄家{eval_result['banker_wr']:.1%} "
                    f"闲家{eval_result['xianjia_wr']:.1%} "
                    f"综合{combined:.1%} "
                    f"闲均分{eval_result['avg_score']:.1f} "
                    f"({'BEST' if is_best else 'best=' + f'{trainer.best_combined_wr:.1%}'})"
                )

            # 保存模型
            if episode % args.save_interval == 0:
                meta = {
                    'episode': episode,
                    'temperature': trainer.temperature,
                    'epsilon': trainer.epsilon,
                    'best_combined_wr': trainer.best_combined_wr,
                }

                save_path = os.path.join(save_dir, f'dmc_v14_ep{episode}.pt')
                trainer.save(save_path, meta)

                # 用best_combined_wr判断是否为当前最佳（避免is_best变量作用域问题）
                is_current_best = (meta['best_combined_wr'] == trainer.best_combined_wr and
                                   trainer.best_combined_wr > 0)
                if is_current_best:
                    best_path = os.path.join(save_dir, 'dmc_v14_best.pt')
                    trainer.save(best_path, meta)

                    best_meta_path = os.path.join(save_dir, 'dmc_v14_best_meta.json')
                    with open(best_meta_path, 'w') as f:
                        json.dump(meta, f, indent=2)

                logger.info(f"模型已保存: {save_path}")

    # 保存最终模型
    final_path = os.path.join(save_dir, 'dmc_v14_final.pt')
    final_meta = {
        'episode': args.num_episodes,
        'temperature': trainer.temperature,
        'epsilon': trainer.epsilon,
        'best_combined_wr': trainer.best_combined_wr,
    }
    trainer.save(final_path, final_meta)
    logger.info(f"训练完成! 最佳综合胜率: {trainer.best_combined_wr:.1%}")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""V24 Joint BC→DMC Trainer — 同时训练庄家+闲家

核心设计：
- self-play: 庄家DMC vs 闲家DMC
- 墩级折扣return(γ=0.99)
- 一局游戏同时产出庄家+闲家两份训练样本
- 庄家2人(P0/P2)步骤→banker_model, 闲家2人(P1/P3)步骤→idle_model
- 评估: 各自vs规则AI 500局
"""

import os
import sys
import time
import random
import logging
import argparse
import numpy as np
import torch
import torch.nn as nn
from collections import deque

# 确保 game 模块可导入
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from rl_shengji.env import ShengjiGame
from rl_dmc.obs_v13 import encode_obs_v13, get_legal_action_mask_108, action_idx_to_card_type_idx
from rl_dmc.train_bc_v13 import BCPolicyV13
from rl_dmc.trainer_v21_rl import get_rule_action_idx

logger = logging.getLogger('v24_joint')
logger.setLevel(logging.INFO)


def get_rule_action_idx(game, player_id, bankers):
    """规则AI选择动作，返回card_type_idx"""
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
            return action_idx_to_card_type_idx(i, actions), actions

    def rank_set(strs):
        return sorted([s.rsplit('-', 1)[0] for s in strs])

    ai_ranks = rank_set(card_strs)
    for i, (_, cids, _) in enumerate(actions):
        if not action_valid[i]:
            continue
        a_strs = sorted([id_to_card_type(c) for c in cids])
        if rank_set(a_strs) == ai_ranks and len(cids) == len(play_cards):
            return action_idx_to_card_type_idx(i, actions), actions

    for i, valid in enumerate(action_valid):
        if valid:
            return action_idx_to_card_type_idx(i, actions), actions
    return 0, actions


def card_type_to_onehot(ct_idx, legal_actions):
    """将108维ct_idx转为108维one-hot编码
    ct_idx: 0-53=单牌, 54-107=对子
    legal_actions: 未使用（保留接口兼容）
    """
    enc = np.zeros(108, dtype=np.float32)
    if 0 <= ct_idx < 108:
        enc[ct_idx] = 1.0
    return enc


def card_type_idx_to_action_id(ct_idx, legal_actions):
    """将card_type索引转为action_id"""
    item = legal_actions[ct_idx]
    if isinstance(item, tuple):
        return item[0]
    return item


class DMCValueNet(nn.Module):
    """DMC价值网络: V(s,a) → scalar"""
    def __init__(self, obs_dim=224, act_dim=108, hidden=512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
    
    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.encoder(x)
    
    def get_best_action(self, obs, legal_encodings, legal_indices):
        """选V值最高的合法动作（批量推理优化）"""
        if not legal_indices:
            return 0
        if len(legal_indices) == 1:
            return legal_indices[0]
        
        # 批量forward
        n = len(legal_indices)
        obs_batch = obs.expand(n, -1)  # (n, obs_dim)
        act_batch = torch.FloatTensor(np.array(legal_encodings)).to(obs.device)  # (n, act_dim)
        with torch.no_grad():
            values = self.forward(obs_batch, act_batch).squeeze(-1)  # (n,)
        best_local = values.argmax().item()
        return legal_indices[best_local]


class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.capacity = capacity
        self.obs_buf = deque(maxlen=capacity)
        self.act_buf = deque(maxlen=capacity)
        self.ret_buf = deque(maxlen=capacity)
    
    def push_batch(self, obs, act, ret):
        for i in range(len(obs)):
            self.obs_buf.append(obs[i])
            self.act_buf.append(act[i])
            self.ret_buf.append(ret[i])
    
    def sample(self, batch_size):
        n = len(self.obs_buf)
        if n < batch_size:
            batch_size = n
        indices = random.sample(range(n), batch_size)
        obs = np.array([self.obs_buf[i] for i in indices], dtype=np.float32)
        act = np.array([self.act_buf[i] for i in indices], dtype=np.float32)
        ret = np.array([self.ret_buf[i] for i in indices], dtype=np.float32)
        return obs, act, ret
    
    @property
    def size(self):
        return len(self.obs_buf)


class V24JointTrainer:
    """同时训练庄家+闲家DMC模型，self-play"""
    
    def __init__(self, lr=5e-5, epsilon=0.15, max_grad_norm=10,
                 bc_banker_path='rl_dmc/models_v13_bc/bc_banker_best.pt',
                 bc_idle_path='rl_dmc/models_v13_bc/bc_xianjia_best.pt',
                 device='cuda'):
        self.lr = lr
        self.epsilon = epsilon
        self.max_grad_norm = max_grad_norm
        self.device = device
        self.obs_dim = 224
        self.act_dim = 108
        
        # 不在这里初始化CUDA！fork后再初始化
        
        # BC参考模型路径
        self.bc_banker_path = bc_banker_path
        self.bc_idle_path = bc_idle_path
        
        # 延迟初始化的属性
        self.banker_model = None
        self.idle_model = None
        self.banker_optimizer = None
        self.idle_optimizer = None
        self.banker_buffer = ReplayBuffer(100000)
        self.idle_buffer = ReplayBuffer(100000)
        self.bc_banker_ref = None
        self.bc_idle_ref = None
        self.self_play = False  # 阶段1: vs规则AI, 阶段2: self-play
    
    def _init_models(self):
        """在fork之后调用，初始化GPU模型"""
        # 加载BC权重初始化DMC模型
        self.banker_model = DMCValueNet(self.obs_dim, self.act_dim).to(self.device)
        self.idle_model = DMCValueNet(self.obs_dim, self.act_dim).to(self.device)
        
        # 用BC权重初始化encoder（映射Linear层）
        self._init_from_bc(self.banker_model, self.bc_banker_path)
        self._init_from_bc(self.idle_model, self.bc_idle_path)
        
        self.banker_optimizer = torch.optim.Adam(self.banker_model.parameters(), lr=self.lr)
        self.idle_optimizer = torch.optim.Adam(self.idle_model.parameters(), lr=self.lr)
        
        # BC参考模型（用于计算匹配度）
        try:
            bc_banker = BCPolicyV13(self.obs_dim, self.act_dim).to(self.device)
            ckpt = torch.load(self.bc_banker_path, map_location=self.device, weights_only=False)
            bc_state = ckpt['model'] if 'model' in ckpt else ckpt
            if 'model_state_dict' in ckpt:
                bc_state = ckpt['model_state_dict']
            bc_banker.load_state_dict(bc_state)
            bc_banker.eval()
            self.bc_banker_ref = bc_banker
            logger.info(f"BC庄家参考模型加载: {self.bc_banker_path}")
        except Exception as e:
            logger.warning(f"BC庄家模型加载失败: {e}")
        
        try:
            bc_idle = BCPolicyV13(self.obs_dim, self.act_dim).to(self.device)
            ckpt = torch.load(self.bc_idle_path, map_location=self.device, weights_only=False)
            bc_state = ckpt['model'] if 'model' in ckpt else ckpt
            if 'model_state_dict' in ckpt:
                bc_state = ckpt['model_state_dict']
            bc_idle.load_state_dict(bc_state)
            bc_idle.eval()
            self.bc_idle_ref = bc_idle
            logger.info(f"BC闲家参考模型加载: {self.bc_idle_path}")
        except Exception as e:
            logger.warning(f"BC闲家模型加载失败: {e}")
        
        logger.info(f"GPU模型初始化完成: device={self.device}")
    
    def _init_from_bc(self, dmc_model, bc_path):
        """用BC权重初始化DMC的encoder"""
        try:
            ckpt = torch.load(bc_path, map_location=self.device, weights_only=False)
            bc_state = ckpt.get('model', ckpt)
            if 'model_state_dict' in ckpt:
                bc_state = ckpt['model_state_dict']
            
            dmc_state = dmc_model.state_dict()
            # BC: fc1(obs_dim, hidden), fc2(hidden, hidden//2), fc3(hidden//2, act_dim)
            # DMC: encoder.0(obs_dim+act_dim, hidden), encoder.2(hidden, hidden//2), encoder.4(hidden//2, 1)
            # 映射BC fc2→DMC encoder.2（维度匹配：hidden→hidden//2）
            mapped = 0
            if 'net.3.weight' in bc_state and 'encoder.2.weight' in dmc_state:
                # BC net.3 is fc2 (hidden→hidden//2)
                if bc_state['net.3.weight'].shape == dmc_state['encoder.2.weight'].shape:
                    dmc_state['encoder.2.weight'] = bc_state['net.3.weight']
                    dmc_state['encoder.2.bias'] = bc_state['net.3.bias']
                    mapped += 2
            dmc_model.load_state_dict(dmc_state)
            logger.info(f"BC→DMC初始化: 映射{mapped}个参数层")
        except Exception as e:
            logger.warning(f"BC权重初始化失败: {e}")
    
    def collect_batch(self, n_episodes):
        """self-play收集: 庄家DMC vs 闲家DMC，同时产出双方数据"""
        banker_steps = []  # [(obs, act_enc, trick_idx), ...]
        idle_steps = []
        trick_idx = 0
        steps_in_trick = 0
        trick_rewards_banker = []  # +1庄家赢墩/-1闲家赢墩
        trick_rewards_idle = []    # +1闲家赢墩/-1庄家赢墩
        
        # 收集多局
        for ep_i in range(n_episodes):
            game = ShengjiGame()
            room = game.room
            bankers = list(room.bankers) if room.bankers else [0, 2]
            
            ep_banker_steps = []
            ep_idle_steps = []
            ep_trick_rewards_b = []
            ep_trick_rewards_i = []
            trick_idx = 0
            steps_in_trick = 0
            
            # 阶段1: 交替训练庄家/闲家 vs 规则AI
            # 阶段2: self-play 庄家DMC vs 闲家DMC
            if not self.self_play:
                # 奇数局训练庄家(庄家DMC vs 闲家规则AI)
                # 偶数局训练闲家(闲家DMC vs 庄家规则AI)
                train_banker_this_ep = (ep_i % 2 == 0)
            
            while not game.is_over():
                pid = game.get_current_player()
                if pid < 0:
                    break
                actions = game.get_legal_actions(pid)
                if not actions:
                    break
                
                is_banker = pid in bankers
                
                # 决定本步是否用DMC
                if self.self_play:
                    # 阶段2: 全部用DMC
                    use_dmc = True
                else:
                    # 阶段1: 只有训练角色用DMC，对手用规则AI
                    if train_banker_this_ep:
                        use_dmc = is_banker  # 庄家DMC, 闲家规则AI
                    else:
                        use_dmc = not is_banker  # 闲家DMC, 庄家规则AI
                
                if use_dmc:
                    # DMC模型选动作
                    obs = encode_obs_v13(game, pid, bankers)
                    legal_ct_indices = list(range(len(actions)))
                    legal_encodings = [card_type_to_onehot(i, actions) for i in legal_ct_indices]
                    obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                    
                    model = self.banker_model if is_banker else self.idle_model
                    
                    # ε-greedy
                    if random.random() < self.epsilon:
                        ct_idx = random.randint(0, len(actions) - 1)
                    else:
                        with torch.no_grad():
                            ct_idx = model.get_best_action(obs_t, legal_encodings, legal_ct_indices)
                    
                    act_enc = card_type_to_onehot(ct_idx, actions)
                    
                    if is_banker:
                        ep_banker_steps.append((obs, act_enc, trick_idx))
                    else:
                        ep_idle_steps.append((obs, act_enc, trick_idx))
                    
                    action_id = card_type_idx_to_action_id(ct_idx, actions)
                    if action_id < 0:
                        # fallback: 用规则AI
                        ct_idx_r, actions_r = get_rule_action_idx(game, pid, bankers)
                        if actions_r and ct_idx_r < len(actions_r):
                            action_id = actions_r[ct_idx_r][0] if isinstance(actions_r[ct_idx_r], tuple) else actions_r[ct_idx_r]
                        elif actions:
                            action_id = actions[0][0] if isinstance(actions[0], tuple) else actions[0]
                        else:
                            break
                else:
                    # 规则AI选动作（不收集数据）
                    action_id = -1
                    ct_idx_r, actions_r = get_rule_action_idx(game, pid, bankers)
                    if actions_r and ct_idx_r < len(actions_r):
                        action_id = actions_r[ct_idx_r][0] if isinstance(actions_r[ct_idx_r], tuple) else actions_r[ct_idx_r]
                    elif actions:
                        action_id = actions[0][0] if isinstance(actions[0], tuple) else actions[0]
                    else:
                        break
                
                game.step(action_id)
                steps_in_trick += 1
                
                # 检测墩结束
                if steps_in_trick == 4:
                    winner = room.last_epoch_winner
                    if winner >= 0:
                        winner_is_banker = winner in bankers
                        ep_trick_rewards_b.append(1.0 if winner_is_banker else -1.0)
                        ep_trick_rewards_i.append(-1.0 if winner_is_banker else 1.0)
                    else:
                        ep_trick_rewards_b.append(0.0)
                        ep_trick_rewards_i.append(0.0)
                    trick_idx += 1
                    steps_in_trick = 0
            
            # 处理不满4步的最后一墩
            if steps_in_trick > 0:
                ep_trick_rewards_b.append(0.0)
                ep_trick_rewards_i.append(0.0)
            
            # 计算折扣return
            gamma = 0.99
            
            def compute_discounted(rewards):
                n = len(rewards)
                ret = np.zeros(n, dtype=np.float32)
                running = 0.0
                for t in reversed(range(n)):
                    running = rewards[t] + gamma * running
                    ret[t] = running
                return ret
            
            banker_returns = compute_discounted(ep_trick_rewards_b)
            idle_returns = compute_discounted(ep_trick_rewards_i)
            
            # 赋return
            for obs, act_enc, t_idx in ep_banker_steps:
                r = banker_returns[t_idx] if t_idx < len(banker_returns) else 0.0
                banker_steps.append((obs, act_enc, r))
            for obs, act_enc, t_idx in ep_idle_steps:
                r = idle_returns[t_idx] if t_idx < len(idle_returns) else 0.0
                idle_steps.append((obs, act_enc, r))
        
        # 分离obs/act/ret
        if banker_steps:
            b_obs = np.array([s[0] for s in banker_steps], dtype=np.float32)
            b_act = np.array([s[1] for s in banker_steps], dtype=np.float32)
            b_ret = np.array([s[2] for s in banker_steps], dtype=np.float32)
        else:
            b_obs = np.empty((0, self.obs_dim), dtype=np.float32)
            b_act = np.empty((0, self.act_dim), dtype=np.float32)
            b_ret = np.empty((0,), dtype=np.float32)
        
        if idle_steps:
            i_obs = np.array([s[0] for s in idle_steps], dtype=np.float32)
            i_act = np.array([s[1] for s in idle_steps], dtype=np.float32)
            i_ret = np.array([s[2] for s in idle_steps], dtype=np.float32)
        else:
            i_obs = np.empty((0, self.obs_dim), dtype=np.float32)
            i_act = np.empty((0, self.act_dim), dtype=np.float32)
            i_ret = np.empty((0,), dtype=np.float32)
        
        return (b_obs, b_act, b_ret), (i_obs, i_act, i_ret)
    
    def train_step(self, model, optimizer, buffer, batch_size):
        """单个模型训练一步"""
        if buffer.size < batch_size:
            return {'loss': 0, 'value_mean': 0, 'return_mean': 0, 'grad_norm': 0}
        
        obs, act, ret = buffer.sample(batch_size)
        obs_t = torch.FloatTensor(obs).to(self.device)
        act_t = torch.FloatTensor(act).to(self.device)
        ret_t = torch.FloatTensor(ret).to(self.device)
        
        value = model(obs_t, act_t).squeeze(-1)
        loss = ((value - ret_t) ** 2).mean()
        
        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
        optimizer.step()
        
        with torch.no_grad():
            value_mean = value.mean().item()
        
        return {
            'loss': loss.item(),
            'value_mean': value_mean,
            'return_mean': ret_t.mean().item(),
            'grad_norm': grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm,
        }
    
    def evaluate(self, model, role, n_games=500):
        """评估单个模型vs规则AI"""
        model.eval()
        is_banker = (role == 'banker')
        
        wins = 0
        total_score = 0
        normal_games = 0
        bc_matches = 0
        bc_total = 0
        bc_ref = self.bc_banker_ref if is_banker else self.bc_idle_ref
        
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
                
                is_b = pid in bankers
                is_mine = (is_b == is_banker)
                
                if is_mine:
                    obs = encode_obs_v13(game, pid, bankers)
                    mask = get_legal_action_mask_108(game, pid)
                    legal_ct_indices = list(range(len(actions)))
                    legal_encodings = [card_type_to_onehot(i, actions) for i in legal_ct_indices]
                    obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                    
                    with torch.no_grad():
                        ct_idx = model.get_best_action(obs_t, legal_encodings, legal_ct_indices)
                    
                    # BC匹配
                    if bc_ref is not None:
                        with torch.no_grad():
                            mask_t = torch.FloatTensor(mask).unsqueeze(0).to(self.device)
                            bc_logits = bc_ref(obs_t)
                            bc_logits = bc_logits.masked_fill(mask_t < 0.5, -1e9)
                            bc_ct_idx = bc_logits.argmax(dim=-1).item()
                        bc_total += 1
                        if ct_idx == bc_ct_idx:
                            bc_matches += 1
                    
                    action_id = card_type_idx_to_action_id(ct_idx, actions)
                else:
                    # 对手用规则AI
                    action_id = -1
                    try:
                        ct_idx_r, actions_list_r = get_rule_action_idx(game, pid, bankers)
                        if actions_list_r and 0 <= ct_idx_r < len(actions_list_r):
                            action_id = card_type_idx_to_action_id(ct_idx_r, actions_list_r)
                        elif actions_list_r:
                            action_id = actions_list_r[0][0] if isinstance(actions_list_r[0], tuple) else actions_list_r[0]
                    except Exception:
                        pass
                    if action_id < 0 and actions:
                        action_id = actions[0][0] if isinstance(actions[0], tuple) else actions[0]
                
                if action_id < 0:
                    break
                game.step(action_id)
            
            # 判胜负
            score_now = room.score_now
            if is_banker:
                if score_now <= 0:
                    wins += 1
                total_score += -score_now
            else:
                if score_now > 0:
                    wins += 1
                total_score += score_now
            normal_games += 1
        
        model.train()
        wr = wins / max(normal_games, 1) * 100
        avg_sc = total_score / max(normal_games, 1)
        bc_match = bc_matches / max(bc_total, 1) * 100
        baseline = 49.2 if is_banker else 50.8
        net = wr - baseline
        return wr, avg_sc, bc_match, net, normal_games
    
    def prefill_with_bc(self, n_episodes=500):
        """用BC策略self-play预填充replay buffer + ε-greedy探索
        关键：在BC动作基础上加入随机探索，让V学到区分好坏动作
        """
        logger.info(f"BC预填充: 用BC+ε策略收集{n_episodes}局数据...")
        bc_banker = self.bc_banker_ref
        bc_idle = self.bc_idle_ref
        if bc_banker is None or bc_idle is None:
            logger.warning("BC模型缺失，跳过预填充")
            return
        
        eps = 0.3  # 30%随机探索
        batch_size = 100
        total_b = 0
        total_i = 0
        
        for batch_start in range(0, n_episodes, batch_size):
            batch_end = min(batch_start + batch_size, n_episodes)
            banker_steps = []
            idle_steps = []
            
            for ep in range(batch_start, batch_end):
                try:
                    game = ShengjiGame()
                    room = game.room
                    bankers = list(room.bankers) if room.bankers else [0, 2]
                    
                    ep_banker_steps = []
                    ep_idle_steps = []
                    ep_trick_rewards_b = []
                    ep_trick_rewards_i = []
                    trick_idx = 0
                    steps_in_trick = 0
                    
                    while not game.is_over():
                        pid = game.get_current_player()
                        if pid < 0:
                            break
                        actions = game.get_legal_actions(pid)
                        if not actions:
                            break
                        
                        is_banker = pid in bankers
                        obs = encode_obs_v13(game, pid, bankers)
                        mask = get_legal_action_mask_108(game, pid)
                        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                        mask_t = torch.FloatTensor(mask).unsqueeze(0).to(self.device)
                        
                        # 构建 ct_idx -> action_idx 反向映射
                        ct_to_action = {}
                        for a_idx in range(len(actions)):
                            ct_i = action_idx_to_card_type_idx(a_idx, actions)
                            if ct_i >= 0:
                                ct_to_action[ct_i] = a_idx
                        
                        # ε-greedy: 30%随机, 70%BC
                        if random.random() < eps:
                            # 随机选一个合法动作
                            a_idx = random.randint(0, len(actions) - 1)
                            ct_idx = action_idx_to_card_type_idx(a_idx, actions)
                        else:
                            bc_ref = bc_banker if is_banker else bc_idle
                            with torch.no_grad():
                                logits = bc_ref(obs_t)
                                logits = logits.masked_fill(mask_t < 0.5, -1e9)
                                ct_idx = logits_masked = logits.argmax(dim=-1).item()
                            # 确保ct_idx合法
                            if ct_idx not in ct_to_action:
                                # fallback: 选mask中最高的合法ct_idx
                                legal_cts = sorted(ct_to_action.keys())
                                best_v, best_ct = -1e9, legal_cts[0]
                                for ct in legal_cts:
                                    if logits[0, ct].item() > best_v:
                                        best_v = logits[0, ct].item()
                                        best_ct = ct
                                ct_idx = best_ct
                        
                        if ct_idx < 0:
                            break
                        a_idx = ct_to_action.get(ct_idx, 0)
                        act_enc = card_type_to_onehot(ct_idx, actions)
                        
                        if is_banker:
                            ep_banker_steps.append((obs, act_enc, trick_idx))
                        else:
                            ep_idle_steps.append((obs, act_enc, trick_idx))
                        
                        item = actions[a_idx]
                        action_id = item[0] if isinstance(item, tuple) else item
                        game.step(action_id)
                        steps_in_trick += 1
                        
                        if steps_in_trick == 4:
                            winner = room.last_epoch_winner
                            if winner >= 0:
                                winner_is_banker = winner in bankers
                                ep_trick_rewards_b.append(1.0 if winner_is_banker else -1.0)
                                ep_trick_rewards_i.append(-1.0 if winner_is_banker else 1.0)
                            else:
                                ep_trick_rewards_b.append(0.0)
                                ep_trick_rewards_i.append(0.0)
                            trick_idx += 1
                            steps_in_trick = 0
                    
                    if steps_in_trick > 0:
                        ep_trick_rewards_b.append(0.0)
                        ep_trick_rewards_i.append(0.0)
                    
                    gamma = 0.99
                    def compute_discounted(rewards):
                        n = len(rewards)
                        ret = np.zeros(n, dtype=np.float32)
                        running = 0.0
                        for t in reversed(range(n)):
                            running = rewards[t] + gamma * running
                            ret[t] = running
                        return ret
                    
                    banker_returns = compute_discounted(ep_trick_rewards_b)
                    idle_returns = compute_discounted(ep_trick_rewards_i)
                    
                    for obs, act_enc, t_idx in ep_banker_steps:
                        r = banker_returns[t_idx] if t_idx < len(banker_returns) else 0.0
                        banker_steps.append((obs, act_enc, r))
                    for obs, act_enc, t_idx in ep_idle_steps:
                        r = idle_returns[t_idx] if t_idx < len(idle_returns) else 0.0
                        idle_steps.append((obs, act_enc, r))
                except Exception as e:
                    logger.warning(f"BC预填充第{ep}局失败: {e}")
                    continue
            
            # 分批推入buffer
            if banker_steps:
                b_obs = np.array([s[0] for s in banker_steps], dtype=np.float32)
                b_act = np.array([s[1] for s in banker_steps], dtype=np.float32)
                b_ret = np.array([s[2] for s in banker_steps], dtype=np.float32)
                self.banker_buffer.push_batch(b_obs, b_act, b_ret)
                total_b += len(banker_steps)
            
            if idle_steps:
                i_obs = np.array([s[0] for s in idle_steps], dtype=np.float32)
                i_act = np.array([s[1] for s in idle_steps], dtype=np.float32)
                i_ret = np.array([s[2] for s in idle_steps], dtype=np.float32)
                self.idle_buffer.push_batch(i_obs, i_act, i_ret)
                total_i += len(idle_steps)
            
            logger.info(f"BC预填充: {batch_end}/{n_episodes}局, 庄家{total_b}步, 闲家{total_i}步")
        
        logger.info(f"BC预填充完成: 庄家{total_b}步, 闲家{total_i}步")
        
        # 用BC数据预训练DMC — 不训练到0，只做warm-start
        logger.info("BC数据预训练DMC (50步warm-start)...")
        for i in range(50):
            bm = self.train_step(self.banker_model, self.banker_optimizer, self.banker_buffer, 512)
            im = self.train_step(self.idle_model, self.idle_optimizer, self.idle_buffer, 512)
            if (i + 1) % 25 == 0:
                logger.info(f"预训练{i+1}/50: b_loss={bm['loss']:.4f} i_loss={im['loss']:.4f}")
        
        # 评估预训练效果
        bwr, _, _, _, _ = self.evaluate(self.banker_model, 'banker', 100)
        iwr, _, _, _, _ = self.evaluate(self.idle_model, 'idle', 100)
        logger.info(f"预训练后评估: 庄家WR={bwr:.1f}%, 闲家WR={iwr:.1f}%")
    
    def train(self, num_episodes=100000, eval_interval=5000, eval_games=500,
              batch_size=512, train_per_collect=10, collect_batch_size=500,
              save_dir='rl_dmc/models_v24_joint'):
        os.makedirs(save_dir, exist_ok=True)
        
        log_file = '/tmp/v24_joint.log'
        fh = logging.FileHandler(log_file, mode='w')
        fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(fh)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
        logger.addHandler(sh)
        
        # 初始化GPU模型
        self._init_models()
        
        # BC预填充：用BC策略收集数据+预训练DMC
        self.prefill_with_bc(n_episodes=2000)
        
        logger.info("=== V24 Joint 分阶段训练 ===")
        logger.info(f"阶段1: DMC vs 规则AI | 阶段2: Self-play (庄闲WR≥50%时切换)")
        logger.info(f"lr={self.lr}, ε={self.epsilon}, max_grad_norm={self.max_grad_norm}, "
                     f"batch={batch_size}, train_per_collect={train_per_collect}, "
                     f"collect_batch={collect_batch_size}")
        self.self_play = False  # 阶段1
        
        best_banker_wr = 0
        best_idle_wr = 0
        total_collected = 0
        start_time = time.time()
        
        try:
            while total_collected < num_episodes:
                # 收集
                t0 = time.time()
                banker_data, idle_data = self.collect_batch(collect_batch_size)
                collect_time = time.time() - t0
                
                b_obs, b_act, b_ret = banker_data
                i_obs, i_act, i_ret = idle_data
                
                total_collected += collect_batch_size
                
                # 推入buffer
                if len(b_obs) > 0:
                    self.banker_buffer.push_batch(b_obs, b_act, b_ret)
                if len(i_obs) > 0:
                    self.idle_buffer.push_batch(i_obs, i_act, i_ret)
                
                # 训练
                t1 = time.time()
                b_metrics = self.train_step(self.banker_model, self.banker_optimizer,
                                           self.banker_buffer, batch_size)
                i_metrics = self.train_step(self.idle_model, self.idle_optimizer,
                                           self.idle_buffer, batch_size)
                train_time = time.time() - t1
                
                # 训练多步
                for _ in range(train_per_collect - 1):
                    self.train_step(self.banker_model, self.banker_optimizer,
                                   self.banker_buffer, batch_size)
                    self.train_step(self.idle_model, self.idle_optimizer,
                                   self.idle_buffer, batch_size)
                
                # 进度日志
                elapsed = time.time() - start_time
                eps_per_s = total_collected / max(elapsed, 1)
                
                msg = (f"Round collected={total_collected} | "
                       f"b_loss={b_metrics['loss']:.4f} i_loss={i_metrics['loss']:.4f} | "
                       f"b_buf={self.banker_buffer.size} i_buf={self.idle_buffer.size} | "
                       f"collect={collect_time:.1f}s train={train_time:.1f}s | "
                       f"{eps_per_s:.1f}ep/s")
                logger.info(msg)
                print(msg, flush=True)
                
                # 评估
                if total_collected % eval_interval < collect_batch_size:
                    # 评估庄家
                    b_wr, b_sc, b_bc, b_net, _ = self.evaluate(
                        self.banker_model, 'banker', eval_games)
                    # 评估闲家
                    i_wr, i_sc, i_bc, i_net, _ = self.evaluate(
                        self.idle_model, 'idle', eval_games)
                    
                    # 更新best
                    if b_wr > best_banker_wr:
                        best_banker_wr = b_wr
                        torch.save({
                            'model_state_dict': self.banker_model.state_dict(),
                            'optimizer_state_dict': self.banker_optimizer.state_dict(),
                            'win_rate': b_wr,
                            'episode': total_collected,
                        }, os.path.join(save_dir, 'v24_banker_best.pt'))
                    
                    if i_wr > best_idle_wr:
                        best_idle_wr = i_wr
                        torch.save({
                            'model_state_dict': self.idle_model.state_dict(),
                            'optimizer_state_dict': self.idle_optimizer.state_dict(),
                            'win_rate': i_wr,
                            'episode': total_collected,
                        }, os.path.join(save_dir, 'v24_idle_best.pt'))
                    
                    msg = (f"Ep{total_collected} | "
                           f"庄家WR={b_wr:.1f}% (净{b_net:+.1f}%) BC={b_bc:.1f}% | "
                           f"闲家WR={i_wr:.1f}% (净{i_net:+.1f}%) BC={i_bc:.1f}% | "
                           f"b_loss={b_metrics['loss']:.4f} i_loss={i_metrics['loss']:.4f} | "
                           f"b_V={b_metrics['value_mean']:.3f} i_V={i_metrics['value_mean']:.3f} | "
                           f"b_grad={b_metrics['grad_norm']:.1f} i_grad={i_metrics['grad_norm']:.1f} | "
                           f"best_b={best_banker_wr:.1f}% best_i={best_idle_wr:.1f}%")
                    phase_str = "self-play" if self.self_play else "vs规则AI"
                    msg += f" | 阶段: {phase_str}"
                    logger.info(msg)
                    print(msg, flush=True)
                    for h in logger.handlers:
                        h.flush()
                    
                    # 阶段切换: 阶段1→阶段2 (庄闲WR都≥50%时)
                    if not self.self_play and b_wr >= 50.0 and i_wr >= 50.0:
                        self.self_play = True
                        logger.info(f"★★★ 阶段切换: vs规则AI → self-play (庄{b_wr:.1f}%/闲{i_wr:.1f}%) ★★★")
                        print(f"★★★ 阶段切换: vs规则AI → self-play ★★★", flush=True)
        finally:
            pass
        
        # 最终评估
        logger.info("最终500局精确评估...")
        b_wr, b_sc, b_bc, b_net, _ = self.evaluate(self.banker_model, 'banker', 500)
        i_wr, i_sc, i_bc, i_net, _ = self.evaluate(self.idle_model, 'idle', 500)
        logger.info(f"最终 | 庄家WR={b_wr:.1f}% (净{b_net:+.1f}%) | 闲家WR={i_wr:.1f}% (净{i_net:+.1f}%) | "
                     f"best_b={best_banker_wr:.1f}% best_i={best_idle_wr:.1f}%")
        elapsed = time.time() - start_time
        logger.info(f"训练完成: {num_episodes}ep, {elapsed:.0f}s, best_b={best_banker_wr:.1f}% best_i={best_idle_wr:.1f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_episodes', type=int, default=100000)
    parser.add_argument('--eval_interval', type=int, default=5000)
    parser.add_argument('--eval_games', type=int, default=500)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--train_per_collect', type=int, default=10)
    parser.add_argument('--collect_batch_size', type=int, default=500)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--epsilon', type=float, default=0.15)
    parser.add_argument('--max_grad_norm', type=float, default=10)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    trainer = V24JointTrainer(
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

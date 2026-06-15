# -*- coding: utf-8 -*-
"""
V30 混合训练器 — Self-play + Heuristic AI对抗 + 双级评估

解决V28/V29的核心问题：
- V28纯self-play → 分布偏移，评估vs弱AI差15-20%
- V29纯打弱AI → 只会剥削弱者，self-play能力不行
- 旧"出最小牌"AI太弱 → 训练对手不提供有价值的对抗信号

V30方案：
1. 训练对手为Heuristic AI（基于server/rules.py完整规则，0非法出牌）
   - 先手：优先出组合牌型/最大副牌/保留主牌
   - 跟牌：队友赢→出小让路，对手赢→最小代价压住，压不住→出小止损
2. 混合训练：Self-play 50% + vs Heuristic AI 50%
   - Self-play保证学到通用策略
   - vs Heuristic AI保证对非AZ对手也能应对
3. 双级评估（移除vs出最小牌）：
   - vs Heuristic AI（核心指标，衡量真水平）
   - Self-play胜率（AZ对AZ能力+庄闲平衡）
4. 数据比例随训练递进：
   - iter 1-5: 50% SP + 50% vs Heuristic
   - iter 6-10: 60% SP + 40% vs Heuristic
   - iter 11+: 70% SP + 30% vs Heuristic

训练流程：
Phase 1a: Self-play (AZ vs AZ)，收集双方训练样本
Phase 1b: vs Heuristic AI，收集AZ侧训练样本
Phase 2: 合并数据训练（policy+value+BC KL）
Phase 3: 多级评估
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
# 1. 网络架构（复用V29的增强版）
# ═══════════════════════════════════════════════════════════

class AlphaZeroNetV30(nn.Module):
    """V30策略-价值网络：和V29相同架构，独立命名便于区分checkpoint"""
    def __init__(self, obs_dim=OBS_DIM_V13, action_dim=ACTION_DIM_V13, hidden=384):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.actor_head = nn.Sequential(
            nn.Linear(hidden, action_dim),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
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
        self.eval()
        with torch.no_grad():
            obs_t = torch.from_numpy(obs).float().unsqueeze(0)
            if next(self.parameters()).is_cuda:
                obs_t = obs_t.cuda()
            logits, _ = self.forward(obs_t)
            return logits[0].cpu().numpy()

    def value_fn(self, obs):
        self.eval()
        with torch.no_grad():
            obs_t = torch.from_numpy(obs).float().unsqueeze(0)
            if next(self.parameters()).is_cuda:
                obs_t = obs_t.cuda()
            _, value = self.forward(obs_t)
            return value[0].item()


# ═══════════════════════════════════════════════════════════
# 2. BC权重加载（复用V29逻辑）
# ═══════════════════════════════════════════════════════════

def load_bc_mixed_weights(banker_bc_path, idle_bc_path, model, device='cpu'):
    """加载BC权重到V30网络（和V29相同的映射逻辑）"""
    loaded_keys = set()

    for bc_path, role_prefix in [(banker_bc_path, 'banker'), (idle_bc_path, 'idle')]:
        if not os.path.exists(bc_path):
            logger.warning(f"BC权重文件不存在: {bc_path}")
            continue

        bc_ckpt = torch.load(bc_path, map_location='cpu', weights_only=True)

        # 提取model state_dict
        if 'model' in bc_ckpt:
            bc_state = bc_ckpt['model']
        else:
            bc_state = bc_ckpt

        # key映射: BC的net.0.weight → V30的encoder.0.weight等
        key_map = {
            'net.0.weight': 'encoder.0.weight',
            'net.0.bias': 'encoder.0.bias',
            'net.1.weight': 'encoder.1.weight',
            'net.1.bias': 'encoder.1.bias',
            'net.1.running_mean': 'encoder.1.running_mean',
            'net.1.running_var': 'encoder.1.running_var',
            'net.1.num_batches_tracked': 'encoder.1.num_batches_tracked',
            'net.3.weight': 'encoder.3.weight',
            'net.3.bias': 'encoder.3.bias',
            'net.4.weight': 'encoder.4.weight',
            'net.4.bias': 'encoder.4.bias',
            'net.4.running_mean': 'encoder.4.running_mean',
            'net.4.running_var': 'encoder.4.running_var',
            'net.4.num_batches_tracked': 'encoder.4.num_batches_tracked',
            'net.6.weight': 'actor_head.0.weight',
            'net.6.bias': 'actor_head.0.bias',
        }

        model_state = model.state_dict()
        n_loaded = 0
        for bc_key, v30_key in key_map.items():
            if bc_key in bc_state and v30_key in model_state:
                if bc_state[bc_key].shape == model_state[v30_key].shape:
                    model_state[v30_key] = bc_state[bc_key]
                    loaded_keys.add(v30_key)
                    n_loaded += 1

        logger.info(f"BC {role_prefix}: 加载{n_loaded}个参数 from {bc_path}")

    model.load_state_dict(model_state)
    logger.info(f"BC权重加载完成: {len(loaded_keys)}/{len(model.state_dict())}个参数")
    return model


# ═══════════════════════════════════════════════════════════
# 3. Replay Buffer
# ═══════════════════════════════════════════════════════════

class ReplayBuffer:
    def __init__(self, max_iterations=5):
        self.max_iterations = max_iterations
        self.data_dirs = []

    def add(self, data_dir):
        self.data_dirs.append(data_dir)
        while len(self.data_dirs) > self.max_iterations:
            old_dir = self.data_dirs.pop(0)
            npz = os.path.join(old_dir, 'data.npz')
            if os.path.exists(npz):
                os.unlink(npz)

    def load_all(self):
        all_data = []
        for d in self.data_dirs:
            npz_path = os.path.join(d, 'data.npz')
            if os.path.exists(npz_path):
                all_data.append(np.load(npz_path))

        if not all_data:
            return None

        return {
            'obs': np.concatenate([d['obs'] for d in all_data]),
            'pi': np.concatenate([d['pi'] for d in all_data]),
            'mask': np.concatenate([d['mask'] for d in all_data]),
            'z': np.concatenate([d['z'] for d in all_data]),
        }


# ═══════════════════════════════════════════════════════════
# 4. 对手策略函数
# ═══════════════════════════════════════════════════════════

def get_heuristic_action(game, pid, bankers):
    """启发式AI：基于升级游戏完整规则v5的策略AI

    利用server/rules.py的compare_outcards判断轮次赢家，
    用Card对象的is_zhu/get_zhu_rank判断主牌，确保出牌合法。

    策略逻辑：
    1. 先手出牌：
       - 优先出副牌对子/连对清牌（保留主牌控制力）
       - 闲家先手更积极出副牌大牌跑分
       - 庄家先手出强副牌控场，避免过早出主牌
    2. 跟牌：
       - 队友在赢 → 贴得分牌或出最小牌让路
       - 对手在赢 → 尝试用最小代价压住（副牌压用最小能赢的，主牌杀用最小主牌）
       - 压不住 → 出最小非得分牌止损
    3. 将吃：副牌跟不住时用最小主牌将吃
    """
    legal = game.get_legal_actions(pid)
    if not legal:
        return 0
    if len(legal) == 1:
        return 0

    from server.card import Card
    from server.rules import compare_outcards, get_zhu_rank
    from rl_shengji.env import _ID_TO_CARD_TYPE

    # ─── 获取游戏状态信息 ───
    room = game.room
    epoch_players = room.epoch_players  # [pid, ...] 当前轮次已出牌者
    n_played = len(epoch_players)       # 当前轮次已出牌人数
    is_first = (n_played == 0)
    is_banker = pid in bankers

    # 获取主牌信息（Bug B修复：直接用room.now_color而非liangzhu_candidates）
    now_level = str(room.now_level)
    now_color = room.now_color

    partner_pid = (pid + 2) % 4

    # ─── 解析legal_actions为Card对象列表 ───
    # action格式: (action_type, [card_id, ...])
    action_cards = []  # [(idx, [Card, ...]), ...]
    for i, action in enumerate(legal):
        card_ids = action[1]
        cards = [Card(_ID_TO_CARD_TYPE[cid]) for cid in card_ids]
        action_cards.append((i, cards))

    # ─── 辅助函数 ───
    def is_trump_card(card):
        return card.is_zhu(now_level, now_color)

    # Bug A修复：统一使用card_strength比较牌大小
    # 主牌用get_zhu_rank，副牌用card.rank（加偏移避免与主牌冲突）
    def card_strength(card):
        """比较牌的综合强度，主牌用zhu_rank，副牌用rank"""
        if is_trump_card(card):
            return get_zhu_rank(card, now_level, now_color)
        return card.rank

    def action_strength(idx_cards):
        """动作的综合强度：max(card_strength)"""
        _, cards = idx_cards
        return max(card_strength(c) for c in cards)

    def action_trump_strength(idx_cards):
        """动作的主牌强度：所有牌都是主牌时返回max zhu_rank，否则-1"""
        _, cards = idx_cards
        if all(is_trump_card(c) for c in cards):
            return max(get_zhu_rank(c, now_level, now_color) for c in cards)
        return -1

    def action_nontrump_strength(idx_cards):
        """动作的副牌强度：所有牌都是副牌时返回max rank，否则-1"""
        _, cards = idx_cards
        if all(not is_trump_card(c) for c in cards):
            return max(c.rank for c in cards)
        return -1

    def all_trump(idx_cards):
        _, cards = idx_cards
        return all(is_trump_card(c) for c in cards)

    def all_nontrump(idx_cards):
        _, cards = idx_cards
        return all(not is_trump_card(c) for c in cards)

    def n_cards(idx_cards):
        _, cards = idx_cards
        return len(cards)

    # 得分牌判断（规则9.1：5=5分, 10/K=10分）
    SCORE_RANKS = {8, 11}  # 10的rank=8, K的rank=11
    SCORE_NAMES = {'5', '10', 'K'}

    def action_has_score_card(idx_cards):
        """动作中是否包含得分牌"""
        _, cards = idx_cards
        return any(c.name in SCORE_NAMES for c in cards)

    def action_score_value(idx_cards):
        """动作中得分牌的总分值"""
        _, cards = idx_cards
        total = 0
        for c in cards:
            if c.name == '5':
                total += 5
            elif c.name in ('10', 'K'):
                total += 10
        return total

    # ─── 判断当前轮次谁在赢 ───
    # Bug C修复：epoch_cards每轮清空，只含当前轮出牌
    current_winner_pid = -1
    current_winning_cards = None
    if not is_first and n_played > 0:
        # epoch_cards只含当前轮出牌（每轮开始时清空）
        current_round_cards = list(room.epoch_cards)
        best_idx = 0
        for i in range(1, len(current_round_cards)):
            try:
                if compare_outcards(current_round_cards[i], current_round_cards[best_idx], now_level, now_color):
                    best_idx = i
            except Exception:
                pass
        if best_idx < len(epoch_players):
            current_winner_pid = epoch_players[best_idx]
            current_winning_cards = current_round_cards[best_idx]

    partner_winning = (current_winner_pid == partner_pid)
    i_am_winning = (current_winner_pid == pid)

    # ─── 先手策略 ───
    if is_first:
        # 优先出副牌多张牌型（对子/连对）清牌，保留主牌控制力
        multi_card = [ac for ac in action_cards if n_cards(ac) > 1]
        if multi_card:
            # 优先出副牌多张牌型（短门清牌），而非主牌
            nontrump_multi = [ac for ac in multi_card if all_nontrump(ac)]
            trump_multi = [ac for ac in multi_card if all_trump(ac)]

            if nontrump_multi:
                # 出最强的副牌组合（大概率赢墩+清副牌）
                best_nontrump = max(nontrump_multi, key=lambda ac: action_nontrump_strength(ac))
                return best_nontrump[0]

            if trump_multi:
                # 只有主牌组合时出最小主牌组合
                smallest_trump = min(trump_multi, key=lambda ac: action_trump_strength(ac))
                return smallest_trump[0]

            # 混合牌型
            best_multi = max(multi_card, key=lambda ac: action_strength(ac))
            return best_multi[0]

        # 单牌策略
        trump_actions = [ac for ac in action_cards if all_trump(ac)]
        nontrump_actions = [ac for ac in action_cards if all_nontrump(ac)]

        if nontrump_actions:
            # 出最大的副牌争取赢墩（先手出小牌=送墩）
            largest_nontrump = max(nontrump_actions, key=lambda ac: action_nontrump_strength(ac))
            return largest_nontrump[0]

        # 只剩主牌
        if trump_actions:
            # 出最小的主牌（保留大牌控制力）
            smallest_trump = min(trump_actions, key=lambda ac: action_trump_strength(ac))
            return smallest_trump[0]

        # fallback: 出最大牌（Bug A修复：用card_strength代替card.rank）
        return max(action_cards, key=lambda ac: action_strength(ac))[0]

    # ─── 跟牌策略 ───
    if i_am_winning:
        # 自己在赢 → 贴得分牌或出最小牌
        # 优先贴得分牌（保证分数落袋），其次出最小非得分牌
        score_actions = [ac for ac in action_cards if action_has_score_card(ac) and action_score_value(ac) > 0]
        nonscore_actions = [ac for ac in action_cards if not action_has_score_card(ac)]
        if score_actions:
            return max(score_actions, key=lambda ac: action_score_value(ac))[0]
        if nonscore_actions:
            return min(nonscore_actions, key=lambda ac: action_strength(ac))[0]
        return min(action_cards, key=lambda ac: action_strength(ac))[0]

    if partner_winning:
        # 队友在赢 → 贴得分牌让队友收，或出最小牌让路
        score_actions = [ac for ac in action_cards if action_has_score_card(ac) and action_score_value(ac) > 0]
        nonscore_actions = [ac for ac in action_cards if not action_has_score_card(ac)]
        if score_actions:
            # 贴最大得分牌（让队友的墩拿到更多分）
            return max(score_actions, key=lambda ac: action_score_value(ac))[0]
        if nonscore_actions:
            return min(nonscore_actions, key=lambda ac: action_strength(ac))[0]
        return min(action_cards, key=lambda ac: action_strength(ac))[0]

    # 对手在赢 → 尝试压住
    if current_winning_cards is None:
        # 没有当前赢家信息（不应该发生），出最小牌
        return min(action_cards, key=lambda ac: action_strength(ac))[0]

    # 尝试找到能压住当前最大牌的最小动作
    winning_actions = []
    for ac in action_cards:
        try:
            if compare_outcards(ac[1], current_winning_cards, now_level, now_color):
                winning_actions.append(ac)
        except Exception:
            pass

    if winning_actions:
        # 能压住 → 出最小的能赢的动作（最小代价赢墩）
        # 优先用副牌压（保留主牌），其次用最小主牌
        nontrump_wins = [ac for ac in winning_actions if all_nontrump(ac)]
        trump_wins = [ac for ac in winning_actions if all_trump(ac)]

        if nontrump_wins:
            # 副牌能压住 → 出最小的副牌
            return min(nontrump_wins, key=lambda ac: action_nontrump_strength(ac))[0]

        if trump_wins:
            # 只有主牌能压 → 出最小的主牌将吃
            return min(trump_wins, key=lambda ac: action_trump_strength(ac))[0]

        # 混合牌型（防御性处理，Bug A修复）
        return min(winning_actions, key=lambda ac: action_strength(ac))[0]

    # 压不住 → 出最小非得分牌止损（避免扔掉得分牌）
    nonscore_actions = [ac for ac in action_cards if not action_has_score_card(ac)]
    if nonscore_actions:
        return min(nonscore_actions, key=lambda ac: action_strength(ac))[0]
    return min(action_cards, key=lambda ac: action_strength(ac))[0]


# ═══════════════════════════════════════════════════════════
# 5. Self-play Worker（复用V28逻辑，但用V30网络）
# ═══════════════════════════════════════════════════════════

def _selfplay_worker(args):
    """多进程self-play worker"""
    import torch
    from rl_shengji.env import ShengjiGame
    from rl_dmc.obs_v13 import OBS_DIM_V13, ACTION_DIM_V13

    model_path = args['model_path']
    n_simulations = args['n_simulations']
    c_puct = args['c_puct']
    temperature = args['temperature']
    use_determinization = args.get('use_determinization', True)
    worker_id = args.get('worker_id', 0)

    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = AlphaZeroNetV30()
        state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()

        game = ShengjiGame()
        bankers = list(game.room.bankers) if game.room.bankers else [0, 2]
        engine = AlphaZeroMCTS(
            policy_fn=model.policy_fn,
            value_fn=model.value_fn,
            c_puct=c_puct, n_simulations=n_simulations,
            temperature=temperature,
            bankers=bankers,
            use_determinization=use_determinization,
        )

        game_data = []
        steps = 0
        for _ in range(200):
            pid = game.get_current_player()
            if pid < 0:
                break
            legal = game.get_legal_actions(pid)
            if not legal:
                break

            obs = encode_obs_v13(game, pid, bankers)
            mask = get_legal_action_mask_108(game, pid)

            result = engine.search(game, pid, bankers)
            pi_108 = result['pi_108']

            # 即时奖励
            trick_reward = 0.0

            # 执行动作
            legal_idx = action108_to_action_idx(result['best_action_108'], legal)
            if legal_idx < 0:
                legal_idx = 0

            game.step(legal_idx)
            steps += 1

            # 检查是否赢得当前轮次
            if len(game.room.epoch_cards) == 0 and steps > 1:
                # 上一轮结束，判断我方是否赢
                if pid in bankers:
                    trick_reward = game.trick_rewards[pid] if pid < len(game.trick_rewards) else 0.0
                else:
                    partner = [p for p in range(4) if p not in bankers and p != pid]
                    if partner:
                        trick_reward = game.trick_rewards[partner[0]] if partner[0] < len(game.trick_rewards) else 0.0

            game_data.append((obs, pi_108, mask, trick_reward, pid))

        # Game over: 计算最终z值
        payoffs = game.get_payoffs()
        if payoffs is not None:
            payoffs_arr = np.array(payoffs)
            # 注意：payoffs的index对应player id，bankers不一定是[0,2]
            banker_score = sum(float(payoffs_arr[p]) for p in bankers)
            idle_score = sum(float(payoffs_arr[p]) for p in range(4) if p not in bankers)
            # 庄家赢: banker_z=+1, idle_z=-1; 闲家赢: banker_z=-1, idle_z=+1
            if banker_score > idle_score + 0.1:
                banker_z, idle_z = 1.0, -1.0
            elif idle_score > banker_score + 0.1:
                banker_z, idle_z = -1.0, 1.0
            else:
                banker_z, idle_z = 0.0, 0.0
        else:
            banker_z, idle_z = 0.0, 0.0

        # 用最终结果替换trick_reward，按玩家所在团队赋正确的z值
        final_data = []
        for obs, pi, mask, _, data_pid in game_data:
            z = banker_z if data_pid in bankers else idle_z
            final_data.append((obs, pi, mask, z))

        # game_result: 庄家赢=banker_win
        overall_result = 'banker_win' if banker_z > 0 else ('idle_win' if idle_z > 0 else 'draw')

        return {
            'game_data': final_data,
            'steps': steps,
            'game_result': overall_result,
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


# ═══════════════════════════════════════════════════════════
# 6. Heuristic AI对抗 Worker
# ═══════════════════════════════════════════════════════════

def _heuristic_worker(args):
    """多进程worker：AZ vs Heuristic AI(v9)对弈"""
    import torch
    from rl_shengji.env import ShengjiGame, _ID_TO_CARD_TYPE
    from rl_dmc.obs_v13 import OBS_DIM_V13, ACTION_DIM_V13

    model_path = args['model_path']
    n_simulations = args['n_simulations']
    c_puct = args['c_puct']
    temperature = args['temperature']
    az_role = args['az_role']
    use_determinization = args.get('use_determinization', True)
    worker_id = args.get('worker_id', 0)

    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = AlphaZeroNetV30()
        state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()

        game = ShengjiGame()
        bankers = list(game.room.bankers) if game.room.bankers else [0, 2]

        # 确定AZ玩家
        if az_role == 'banker':
            az_players = set(bankers)
        else:
            az_players = set(p for p in range(4) if p not in bankers)

        engine = AlphaZeroMCTS(
            policy_fn=model.policy_fn,
            value_fn=model.value_fn,
            c_puct=c_puct, n_simulations=n_simulations,
            temperature=temperature,
            bankers=bankers,
            use_determinization=use_determinization,
        )

        game_data = []
        steps = 0
        for _ in range(200):
            pid = game.get_current_player()
            if pid < 0:
                break
            legal = game.get_legal_actions(pid)
            if not legal:
                break

            if pid in az_players:
                # AZ玩家：MCTS搜索
                obs = encode_obs_v13(game, pid, bankers)
                mask = get_legal_action_mask_108(game, pid)
                result = engine.search(game, pid, bankers)
                pi_108 = result['pi_108']

                legal_idx = action108_to_action_idx(result['best_action_108'], legal)
                if legal_idx < 0:
                    legal_idx = 0

                game.step(legal_idx)
                steps += 1
                game_data.append((obs, pi_108, mask, 0.0))  # z值后面填充
            else:
                # Heuristic AI玩家：v9策略
                action_id = get_heuristic_action(game, pid, bankers)
                game.step(action_id)
                steps += 1

        # 填充z值
        payoffs = game.get_payoffs()
        if payoffs is not None:
            payoffs_arr = np.array(payoffs)
            az_team_score = sum(float(payoffs_arr[p]) for p in az_players)
            opponent_score = sum(float(payoffs_arr[p]) for p in range(4) if p not in az_players)
            z_value = 1.0 if az_team_score > opponent_score + 0.1 else (-1.0 if opponent_score > az_team_score + 0.1 else 0.0)
        else:
            z_value = 0.0

        final_data = [(obs, pi, mask, z_value) for obs, pi, mask, _ in game_data]

        game_result = 'banker_win' if z_value > 0 else ('idle_win' if z_value < 0 else 'draw')
        if az_role == 'banker':
            game_result = 'banker_win' if z_value > 0 else ('idle_win' if z_value < 0 else 'draw')
        else:
            game_result = 'idle_win' if z_value > 0 else ('banker_win' if z_value < 0 else 'draw')

        return {
            'game_data': final_data,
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
            'az_role': args.get('az_role', 'both'),
            'worker_id': worker_id,
            'error': str(e),
        }


# ═══════════════════════════════════════════════════════════
# 7. 混合数据收集
# ═══════════════════════════════════════════════════════════

def selfplay_collect(model, n_games=50, n_simulations=50, c_puct=2.0,
                     device='cpu', data_dir=None, temperature=0.6,
                     n_workers=2):
    """Self-play数据收集（AZ vs AZ）"""
    model.eval()

    if data_dir is None:
        data_dir = f"az_data_v30/selfplay_{int(time.time())}"
    os.makedirs(data_dir, exist_ok=True)

    all_obs, all_pi, all_mask, all_z = [], [], [], []
    t0 = time.time()

    game_lengths = []
    game_results = []
    error_count = 0

    tmp_fd, tmp_model_path = tempfile.mkstemp(suffix='.pt', prefix='az_v30_sp_')
    os.close(tmp_fd)
    torch.save(model.cpu().state_dict(), tmp_model_path)
    model = model.to(device)

    try:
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

        actual_workers = min(n_workers, n_games)
        logger.info(f"[selfplay] 启动{actual_workers}个worker, {n_games}局自对弈...")

        ctx = multiprocessing.get_context('spawn')
        with ctx.Pool(processes=actual_workers) as pool:
            results = pool.map(_selfplay_worker, worker_args_list)

        for result in results:
            if result['error'] is not None:
                error_count += 1
                continue

            game_lengths.append(result['steps'])
            game_results.append(result['game_result'])

            for obs, pi, mask, z in result['game_data']:
                all_obs.append(obs)
                all_pi.append(pi)
                all_mask.append(mask)
                all_z.append(z)

        n_valid = len(game_lengths)
        n_samples = len(all_obs)
        elapsed = time.time() - t0

        if all_obs:
            np.savez(os.path.join(data_dir, 'data.npz'),
                     obs=np.array(all_obs, dtype=np.float32),
                     pi=np.array(all_pi, dtype=np.float32),
                     mask=np.array(all_mask, dtype=np.float32),
                     z=np.array(all_z, dtype=np.float32))

        # 计算entropy
        pi_arr = np.array(all_pi) if all_pi else np.zeros((1, 108))
        nonzero_pi = pi_arr[pi_arr.sum(axis=1) > 0]
        entropies = [-np.sum(p[p > 0] * np.log(p[p > 0] + 1e-10)) for p in nonzero_pi]
        avg_entropy = float(np.mean(entropies)) if entropies else 0.0

        # 统计self-play胜率
        sp_banker_wins = sum(1 for r in game_results if r == 'banker_win')
        sp_idle_wins = sum(1 for r in game_results if r == 'idle_win')
        sp_draws = sum(1 for r in game_results if r == 'draw')

        stats = {
            'n_games': n_games, 'n_valid': n_valid, 'n_error': error_count,
            'n_samples': n_samples, 'pi_entropy': avg_entropy,
            'avg_game_length': float(np.mean(game_lengths)) if game_lengths else 0,
            'sp_banker_wr': sp_banker_wins / max(n_valid, 1) * 100,
            'sp_idle_wr': sp_idle_wins / max(n_valid, 1) * 100,
            'sp_draws': sp_draws,
            'z_mean': float(np.mean(all_z)) if all_z else 0,
            'z_std': float(np.std(all_z)) if all_z else 0,
            'elapsed_min': elapsed / 60,
        }

        logger.info(
            f"[selfplay] 完成: {n_valid}局, {n_samples}样本, {elapsed/60:.1f}min, "
            f"entropy={avg_entropy:.3f}, SP庄{sp_banker_wins}/{n_valid} 闲{sp_idle_wins}/{n_valid}"
        )

        return data_dir, n_samples, stats

    finally:
        if os.path.exists(tmp_model_path):
            os.unlink(tmp_model_path)


def heuristic_collect(model, n_games=50, n_simulations=50, c_puct=2.0,
                      device='cpu', data_dir=None, temperature=0.6,
                      n_workers=2):
    """AZ vs Heuristic AI(v9)数据收集"""
    model.eval()

    if data_dir is None:
        data_dir = f"az_data_v30/heuristic_{int(time.time())}"
    os.makedirs(data_dir, exist_ok=True)

    all_obs, all_pi, all_mask, all_z = [], [], [], []
    t0 = time.time()

    game_lengths = []
    error_count = 0
    banker_az_wins = 0
    idle_az_wins = 0
    banker_az_total = 0
    idle_az_total = 0

    tmp_fd, tmp_model_path = tempfile.mkstemp(suffix='.pt', prefix='az_v30_heur_')
    os.close(tmp_fd)
    torch.save(model.cpu().state_dict(), tmp_model_path)
    model = model.to(device)

    try:
        n_banker_games = n_games // 2
        n_idle_games = n_games - n_banker_games

        worker_args_list = []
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
        logger.info(f"[heuristic] 启动{actual_workers}个worker, {n_banker_games}局AZ=庄 + {n_idle_games}局AZ=闲 vs v9AI...")

        ctx = multiprocessing.get_context('spawn')
        with ctx.Pool(processes=actual_workers) as pool:
            results = pool.map(_heuristic_worker, worker_args_list)

        for result in results:
            if result['error'] is not None:
                error_count += 1
                logger.warning(f"[heuristic] worker{result['worker_id']} 错误: {result['error']}")
                continue

            game_lengths.append(result['steps'])

            az_role = result.get('az_role', 'both')
            if az_role == 'banker':
                banker_az_total += 1
                if result['game_result'] == 'banker_win':
                    banker_az_wins += 1
            else:
                idle_az_total += 1
                if result['game_result'] == 'idle_win':
                    idle_az_wins += 1

            for obs, pi, mask, z in result['game_data']:
                all_obs.append(obs)
                all_pi.append(pi)
                all_mask.append(mask)
                all_z.append(z)

        n_valid = len(game_lengths)
        n_samples = len(all_obs)
        elapsed = time.time() - t0

        if all_obs:
            np.savez(os.path.join(data_dir, 'data.npz'),
                     obs=np.array(all_obs, dtype=np.float32),
                     pi=np.array(all_pi, dtype=np.float32),
                     mask=np.array(all_mask, dtype=np.float32),
                     z=np.array(all_z, dtype=np.float32))

        pi_arr = np.array(all_pi) if all_pi else np.zeros((1, 108))
        nonzero_pi = pi_arr[pi_arr.sum(axis=1) > 0]
        entropies = [-np.sum(p[p > 0] * np.log(p[p > 0] + 1e-10)) for p in nonzero_pi]
        avg_entropy = float(np.mean(entropies)) if entropies else 0.0

        stats = {
            'n_games': n_games, 'n_valid': n_valid, 'n_error': error_count,
            'n_samples': n_samples, 'pi_entropy': avg_entropy,
            'avg_game_length': float(np.mean(game_lengths)) if game_lengths else 0,
            'banker_az_wr': banker_az_wins / max(banker_az_total, 1) * 100,
            'idle_az_wr': idle_az_wins / max(idle_az_total, 1) * 100,
            'z_mean': float(np.mean(all_z)) if all_z else 0,
            'z_std': float(np.std(all_z)) if all_z else 0,
            'elapsed_min': elapsed / 60,
        }

        logger.info(
            f"[heuristic] 完成: {n_valid}局, {n_samples}样本, {elapsed/60:.1f}min, "
            f"AZ=庄{banker_az_wins}/{banker_az_total}({banker_az_wins/max(banker_az_total,1)*100:.0f}%) "
            f"AZ=闲{idle_az_wins}/{idle_az_total}({idle_az_wins/max(idle_az_total,1)*100:.0f}%)"
        )

        return data_dir, n_samples, stats

    finally:
        if os.path.exists(tmp_model_path):
            os.unlink(tmp_model_path)


# ═══════════════════════════════════════════════════════════
# 8. 训练（复用V29逻辑：policy+value+BC KL）
# ═══════════════════════════════════════════════════════════

def train_az_v30(model, replay_buffer, epochs=20, batch_size=256,
                 device='cpu', lr=1e-3, l2_coef=1e-4,
                 entropy_coef=0.01, bc_kl_coef=0.1,
                 bc_banker_path=None, bc_idle_path=None):
    """训练V30网络：policy+value+BC KL正则"""
    data_dict = replay_buffer.load_all()
    if data_dict is None:
        logger.error("Replay buffer为空，无法训练")
        return model, float('inf'), {}

    obs = torch.from_numpy(data_dict['obs']).float()
    pi_target = torch.from_numpy(data_dict['pi']).float()
    mask = torch.from_numpy(data_dict['mask']).float()
    z_target = torch.from_numpy(data_dict['z']).float()

    n_total = len(obs)
    n_val = min(int(n_total * 0.1), 1000)
    n_train = n_total - n_val
    indices = torch.randperm(n_total)

    train_ds = TensorDataset(obs[indices[:n_train]], pi_target[indices[:n_train]],
                             mask[indices[:n_train]], z_target[indices[:n_train]])
    val_ds = TensorDataset(obs[indices[n_train:]], pi_target[indices[n_train:]],
                           mask[indices[n_train:]], z_target[indices[n_train:]])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=l2_coef)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # 加载BC参考策略（用于KL正则）
    bc_banker_model = None
    bc_idle_model = None
    if bc_kl_coef > 0 and bc_banker_path and os.path.exists(bc_banker_path):
        from rl_dmc.trainer_v29_adversarial import AlphaZeroNetV29
        bc_banker_model = AlphaZeroNetV29().to(device)
        bc_ckpt = torch.load(bc_banker_path, map_location=device, weights_only=True)
        bc_state = bc_ckpt['model'] if 'model' in bc_ckpt else bc_ckpt
        # 只加载encoder+actor（critic不需要）
        bc_filtered = {}
        model_state = bc_banker_model.state_dict()
        for k, v in bc_state.items():
            target_key = k
            if target_key in model_state and model_state[target_key].shape == v.shape:
                bc_filtered[target_key] = v
        bc_banker_model.load_state_dict(bc_filtered, strict=False)
        bc_banker_model.eval()
        logger.info(f"BC banker参考策略已加载")

    best_val_loss = float('inf')
    patience_counter = 0
    patience = 5
    train_stats = {}

    for epoch in range(epochs):
        model.train()
        epoch_p_loss = 0
        epoch_v_loss = 0
        epoch_bc_loss = 0
        epoch_ent = 0
        epoch_acc = 0
        n_batches = 0

        for obs_b, pi_b, mask_b, z_b in train_loader:
            obs_b = obs_b.to(device)
            pi_b = pi_b.to(device)
            mask_b = mask_b.to(device)
            z_b = z_b.to(device)

            logits, value = model(obs_b, mask_b)
            probs = F.softmax(logits, dim=-1)

            # Policy loss: cross-entropy with MCTS pi
            log_probs = F.log_softmax(logits, dim=-1)
            p_loss = -(pi_b * log_probs).sum(dim=-1).mean()

            # Value loss
            v_loss = ((value - z_b) ** 2).mean()

            # Entropy bonus
            entropy = -(probs * log_probs).sum(dim=-1).mean()

            # BC KL正则
            bc_loss = torch.tensor(0.0, device=device)
            if bc_kl_coef > 0 and bc_banker_model is not None:
                with torch.no_grad():
                    bc_logits, _ = bc_banker_model(obs_b, mask_b)
                    bc_probs = F.softmax(bc_logits, dim=-1)
                # Forward KL: KL(bc || az) = sum(bc * log(bc/az))
                bc_loss = (bc_probs * (torch.log(bc_probs + 1e-10) - log_probs)).sum(dim=-1).mean()

            total_loss = p_loss + v_loss - entropy_coef * entropy + bc_kl_coef * bc_loss

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_p_loss += p_loss.item()
            epoch_v_loss += v_loss.item()
            epoch_bc_loss += bc_loss.item()
            epoch_ent += entropy.item()

            # Accuracy: MCTS选的动作是否和模型top1一致
            with torch.no_grad():
                top1 = (logits * mask_b).argmax(dim=-1)
                mcts_top1 = (pi_b * mask_b).argmax(dim=-1)
                epoch_acc += (top1 == mcts_top1).float().mean().item()

            n_batches += 1

        scheduler.step()

        # Validation
        model.eval()
        val_p_loss = 0
        val_v_loss = 0
        val_total = 0
        val_acc = 0
        with torch.no_grad():
            for obs_b, pi_b, mask_b, z_b in val_loader:
                obs_b = obs_b.to(device)
                pi_b = pi_b.to(device)
                mask_b = mask_b.to(device)
                z_b = z_b.to(device)
                logits, value = model(obs_b, mask_b)
                log_probs = F.log_softmax(logits, dim=-1)
                val_p_loss += -(pi_b * log_probs).sum(dim=-1).sum().item()
                val_v_loss += ((value - z_b) ** 2).sum().item()
                top1 = (logits * mask_b).argmax(dim=-1)
                mcts_top1 = (pi_b * mask_b).argmax(dim=-1)
                val_acc += (top1 == mcts_top1).sum().item()
                val_total += len(z_b)

        val_loss = (val_p_loss + val_v_loss) / max(val_total, 1)
        val_acc = val_acc / max(val_total, 1)

        avg_p = epoch_p_loss / max(n_batches, 1)
        avg_v = epoch_v_loss / max(n_batches, 1)
        avg_bc = epoch_bc_loss / max(n_batches, 1)
        avg_ent = epoch_ent / max(n_batches, 1)
        avg_acc = epoch_acc / max(n_batches, 1)
        grad_norm = 0
        for p in model.parameters():
            if p.grad is not None:
                grad_norm += p.grad.data.norm(2).item() ** 2
        grad_norm = grad_norm ** 0.5

        logger.info(
            f"Ep{epoch+1}: p={avg_p:.4f} v={avg_v:.4f} bc={avg_bc:.4f} "
            f"ent={avg_ent:.4f} grad={grad_norm:.3f} | "
            f"val: p={val_p_loss/max(val_total,1):.4f} v={val_v_loss/max(val_total,1):.4f} "
            f"total={val_loss:.4f} acc={val_acc:.4f} "
            f"value=[{value.mean().item():.3f}±{value.std().item():.3f}]"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stop at epoch {epoch+1}")
                break

    train_stats = {
        'final_val_loss': best_val_loss,
        'final_val_acc': val_acc,
        'epochs_trained': epoch + 1,
    }

    return model, best_val_loss, train_stats


# ═══════════════════════════════════════════════════════════
# 9. 多级评估
# ═══════════════════════════════════════════════════════════

def _evaluate_vs_opponent(model, n_games, n_simulations, device, opponent_fn, opponent_name):
    """通用评估函数：AZ vs 指定对手"""
    from rl_shengji.env import ShengjiGame

    model.eval()
    model = model.to(device)

    # 庄家评估：AZ=庄, Opponent=闲
    banker_wins = 0
    banker_total = 0
    banker_game_lengths = []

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
                legal_idx = opponent_fn(game, pid, bankers)

            game.step(legal_idx)
            steps += 1

        banker_game_lengths.append(steps)
        payoffs = game.get_payoffs()
        banker_team = sum(payoffs[p] for p in bankers)
        idle_team = sum(payoffs[p] for p in range(4) if p not in bankers)
        if banker_team > idle_team + 0.1:
            banker_wins += 1
        banker_total += 1

        if (g + 1) % 20 == 0:
            logger.info(f"[eval庄 vs {opponent_name}] {g+1}/{n_games}, 胜率={banker_wins/(g+1)*100:.0f}%")

    # 闲家评估：AZ=闲, Opponent=庄
    idle_wins = 0
    idle_total = 0
    idle_game_lengths = []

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
                legal_idx = opponent_fn(game, pid, bankers)

            game.step(legal_idx)
            steps += 1

        idle_game_lengths.append(steps)
        payoffs = game.get_payoffs()
        banker_team = sum(payoffs[p] for p in bankers)
        idle_team = sum(payoffs[p] for p in range(4) if p not in bankers)
        if idle_team > banker_team + 0.1:
            idle_wins += 1
        idle_total += 1

        if (g + 1) % 20 == 0:
            logger.info(f"[eval闲 vs {opponent_name}] {g+1}/{n_games}, 胜率={idle_wins/(g+1)*100:.0f}%")

    banker_wr = banker_wins / banker_total * 100 if banker_total > 0 else 0
    idle_wr = idle_wins / idle_total * 100 if idle_total > 0 else 0

    return {
        'banker_wr': banker_wr,
        'idle_wr': idle_wr,
        'total_wr': (banker_wr + idle_wr) / 2,
        'banker_avg_length': float(np.mean(banker_game_lengths)) if banker_game_lengths else 0,
        'idle_avg_length': float(np.mean(idle_game_lengths)) if idle_game_lengths else 0,
    }


def evaluate_multilevel(model, n_games=200, n_simulations=50, device='cpu'):
    """V30多级评估：vs Heuristic AI + self-play

    不再使用"出最小牌"AI——它太弱无法提供有价值的评估信号。
    评估等级：
    - vs Heuristic AI（核心指标）：200局×2，衡量模型真实水平
    - self-play：50局，衡量庄闲平衡和策略多样性
    """
    results = {}

    # Level 1: vs Heuristic AI（核心指标）
    logger.info(f"[eval] vs Heuristic AI: {n_games}局×2...")
    l1_stats = _evaluate_vs_opponent(model, n_games, n_simulations, device,
                                      get_heuristic_action, "HeuristicAI")
    results['vs_heuristic'] = l1_stats
    logger.info(f"[eval] vs Heuristic AI: 庄{l1_stats['banker_wr']:.1f}% 闲{l1_stats['idle_wr']:.1f}%")

    # Level 2: Self-play（只需跑50局看庄闲平衡）
    logger.info(f"[eval] Self-play: 50局...")
    sp_data_dir, _, sp_stats = selfplay_collect(
        model, n_games=50, n_simulations=n_simulations,
        c_puct=2.0, device=device, temperature=0.5, n_workers=2
    )
    results['selfplay'] = {
        'banker_wr': sp_stats['sp_banker_wr'],
        'idle_wr': sp_stats['sp_idle_wr'],
        'entropy': sp_stats['pi_entropy'],
    }
    logger.info(f"[eval] Self-play: 庄{sp_stats['sp_banker_wr']:.1f}% 闲{sp_stats['sp_idle_wr']:.1f}% ent={sp_stats['pi_entropy']:.3f}")

    return results


# ═══════════════════════════════════════════════════════════
# 10. V30主循环
# ═══════════════════════════════════════════════════════════

def v30_loop(banker_bc_path='rl_dmc/models_v13_bc/bc_banker_best.pt',
             idle_bc_path='rl_dmc/models_v13_bc/bc_xianjia_best.pt',
             n_iterations=15, n_games=100, n_simulations=50,
             epochs=20, batch_size=256, lr=1e-3,
             l2_coef=1e-4, c_puct=2.0, device='cpu',
             save_dir='rl_dmc/models_v30_hybrid',
             eval_games=200, buffer_size=5,
             bc_kl_coef=0.1, sp_ratio=0.5,
             resume_from=None, start_iter=None, n_workers=2):
    """V30混合训练主循环

    sp_ratio: self-play比例，剩余为vs heuristic AI
    - 默认0.5 = 50% self-play + 50% vs heuristic
    - 随迭代递增：iter1-5用sp_ratio, iter6-10用min(sp_ratio+0.1, 0.7), iter11+用min(sp_ratio+0.2, 0.8)
    """

    os.makedirs(save_dir, exist_ok=True)

    model = AlphaZeroNetV30()
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"AlphaZeroNetV30参数量: {n_params:,}")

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

    replay_buffer = ReplayBuffer(max_iterations=buffer_size)

    history_path = os.path.join(save_dir, 'history.json')
    history = []
    if resume_from and os.path.exists(history_path):
        with open(history_path, 'r') as f:
            history = json.load(f)
        logger.info(f"加载已有history: {len(history)}轮记录")

    for iteration in range(actual_start_iter, n_iterations + 1):
        t_iter = time.time()
        logger.info(f"\n{'='*60}")
        logger.info(f"V30 迭代 {iteration}/{n_iterations}")
        logger.info(f"{'='*60}")

        # 温度退火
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
        logger.info(f"nsim: {cur_n_sim}")

        # 计算self-play和heuristic的局数比例
        if iteration <= 5:
            cur_sp_ratio = sp_ratio
        elif iteration <= 10:
            cur_sp_ratio = min(sp_ratio + 0.1, 0.7)
        else:
            cur_sp_ratio = min(sp_ratio + 0.2, 0.8)

        n_sp_games = int(n_games * cur_sp_ratio)
        n_heur_games = n_games - n_sp_games
        logger.info(f"混合比例: {n_sp_games}局self-play({cur_sp_ratio:.0%}) + {n_heur_games}局vs v9AI({1-cur_sp_ratio:.0%})")

        # Phase 1a: Self-play
        if n_sp_games > 0:
            logger.info(f"[iter {iteration}] Phase 1a: Self-play {n_sp_games}局...")
            sp_data_dir = os.path.join(save_dir, f'iter_{iteration:03d}_sp')
            sp_data_dir, sp_samples, sp_stats = selfplay_collect(
                model, n_games=n_sp_games, n_simulations=cur_n_sim,
                c_puct=c_puct, device=device, data_dir=sp_data_dir,
                temperature=temperature, n_workers=n_workers,
            )
            replay_buffer.add(sp_data_dir)
        else:
            sp_samples = 0
            sp_stats = {}

        # Phase 1b: vs Heuristic AI
        if n_heur_games > 0:
            logger.info(f"[iter {iteration}] Phase 1b: vs v9 AI {n_heur_games}局...")
            heur_data_dir = os.path.join(save_dir, f'iter_{iteration:03d}_heur')
            heur_data_dir, heur_samples, heur_stats = heuristic_collect(
                model, n_games=n_heur_games, n_simulations=cur_n_sim,
                c_puct=c_puct, device=device, data_dir=heur_data_dir,
                temperature=temperature, n_workers=n_workers,
            )
            replay_buffer.add(heur_data_dir)
        else:
            heur_samples = 0
            heur_stats = {}

        total_samples = sp_samples + heur_samples
        buffer_total = 0
        for d in replay_buffer.data_dirs:
            npz_path = os.path.join(d, 'data.npz')
            if os.path.exists(npz_path):
                buffer_total += len(np.load(npz_path)['obs'])
        logger.info(f"[iter {iteration}] 数据: SP={sp_samples} Heur={heur_samples} Total={total_samples} Buffer={buffer_total}")

        # Phase 2: 训练
        logger.info(f"[iter {iteration}] Phase 2: 训练{epochs} epochs (bc_kl={bc_kl_coef})...")
        model, val_loss, train_stats = train_az_v30(
            model, replay_buffer, epochs=epochs, batch_size=batch_size,
            device=device, lr=lr, l2_coef=l2_coef, entropy_coef=0.01,
            bc_kl_coef=bc_kl_coef,
            bc_banker_path=banker_bc_path if bc_kl_coef > 0 else None,
            bc_idle_path=idle_bc_path if bc_kl_coef > 0 else None,
        )

        # Phase 3: 多级评估
        logger.info(f"[iter {iteration}] Phase 3: 多级评估...")
        eval_results = evaluate_multilevel(
            model, n_games=eval_games, n_simulations=50, device=device
        )

        # 保存模型
        model_path = os.path.join(save_dir, f'az_iter{iteration:03d}.pt')
        torch.save(model.state_dict(), model_path)

        # 保存best模型（用vs v9 AI的总分作为标准——这是核心指标）
        best_path = os.path.join(save_dir, 'az_best.pt')
        heuristic_score = eval_results['vs_heuristic']['banker_wr'] + eval_results['vs_heuristic']['idle_wr']
        prev_best = 0
        if os.path.exists(best_path + '.score'):
            with open(best_path + '.score', 'r') as f:
                prev_best = float(f.read().strip())
        if heuristic_score > prev_best:
            torch.save(model.state_dict(), best_path)
            with open(best_path + '.score', 'w') as f:
                f.write(f"{heuristic_score:.1f}")
            logger.info(f"🏆 新best模型! vs v9AI: 庄{eval_results['vs_heuristic']['banker_wr']:.1f}%+闲{eval_results['vs_heuristic']['idle_wr']:.1f}%={heuristic_score:.1f}%")

        # 综合记录
        iter_elapsed = time.time() - t_iter
        record = {
            'iteration': iteration,
            'temperature': temperature,
            'n_simulations': cur_n_sim,
            'sp_ratio': cur_sp_ratio,
            'n_sp_games': n_sp_games,
            'n_heur_games': n_heur_games,
            'sp_stats': sp_stats,
            'heur_stats': heur_stats,
            'train_stats': {k: v for k, v in train_stats.items()},
            'eval_results': eval_results,
            'total_samples': total_samples,
            'buffer_total': buffer_total,
            'model_path': model_path,
            'iter_elapsed_min': iter_elapsed / 60,
            'timestamp': datetime.now().isoformat(),
        }
        history.append(record)

        with open(os.path.join(save_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=2, default=str)

        # 异常检测
        warnings = []
        vs_heur_b = eval_results['vs_heuristic']['banker_wr']
        vs_heur_x = eval_results['vs_heuristic']['idle_wr']

        if vs_heur_b < 25 and vs_heur_x < 25:
            warnings.append(f"vs HeuristicAI均<25%，模型可能退化")

        if warnings:
            logger.warning(f"[综合监控] 迭代{iteration}警告:")
            for w in warnings:
                logger.warning(f"  ⚠️ {w}")

        logger.info(
            f"[iter {iteration}] 📊 V30结果:\n"
            f"  vs Heuristic AI: 庄{vs_heur_b:.1f}% 闲{vs_heur_x:.1f}%\n"
            f"  self-play:  庄{eval_results['selfplay']['banker_wr']:.1f}% 闲{eval_results['selfplay']['idle_wr']:.1f}% ent={eval_results['selfplay']['entropy']:.3f}\n"
            f"  val_loss={val_loss:.4f} val_acc={train_stats.get('final_val_acc',0):.3f} | 耗时{iter_elapsed/60:.1f}min"
        )

    return model, history


# ═══════════════════════════════════════════════════════════
# 11. CLI入口
# ═══════════════════════════════════════════════════════════

def _setup_logging(log_file=None):
    handlers = [logging.StreamHandler()]
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=handlers,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='V30 混合训练器 (Self-play + vs Heuristic AI)')
    parser.add_argument('--phase', choices=['selfplay', 'heuristic', 'train', 'eval', 'loop'], default='loop')
    parser.add_argument('--n_games', type=int, default=100)
    parser.add_argument('--n_simulations', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--iterations', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--l2_coef', type=float, default=1e-4)
    parser.add_argument('--c_puct', type=float, default=2.0)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--save_dir', type=str, default='rl_dmc/models_v30_hybrid')
    parser.add_argument('--eval_games', type=int, default=200)
    parser.add_argument('--buffer_size', type=int, default=5)
    parser.add_argument('--bc_kl_coef', type=float, default=0.1)
    parser.add_argument('--sp_ratio', type=float, default=0.5,
                        help='Self-play比例(0.5=50%%SP+50%%Heuristic)')
    parser.add_argument('--log_file', type=str, default=None)
    parser.add_argument('--resume_from', type=str, default=None)
    parser.add_argument('--start_iter', type=int, default=None)
    parser.add_argument('--n_workers', type=int, default=2)

    args = parser.parse_args()

    if args.log_file:
        _setup_logging(args.log_file)
    else:
        _setup_logging()

    if args.phase == 'loop':
        model, history = v30_loop(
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
            sp_ratio=args.sp_ratio,
            resume_from=args.resume_from,
            start_iter=args.start_iter,
            n_workers=args.n_workers,
        )
    elif args.phase == 'eval':
        model = AlphaZeroNetV30()
        model_files = sorted(glob(os.path.join(args.save_dir, 'az_iter*.pt')))
        if not model_files:
            logger.error("没有找到模型文件")
            sys.exit(1)
        model.load_state_dict(torch.load(model_files[-1], map_location=args.device, weights_only=True))
        model = model.to(args.device)
        eval_results = evaluate_multilevel(model, n_games=args.eval_games,
                                           n_simulations=args.n_simulations, device=args.device)
        for level, stats in eval_results.items():
            logger.info(f"  {level}: 庄{stats.get('banker_wr',0):.1f}% 闲{stats.get('idle_wr',0):.1f}%")

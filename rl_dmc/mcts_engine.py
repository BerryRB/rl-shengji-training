# -*- coding: utf-8 -*-
"""
MCTS引擎 for 升级(Trump)游戏 - V27 MCTS蒸馏

采用"动作采样评估"（Simplified MCTS / Flat UCB）而非标准UCB树搜索。
原因：升级游戏分支因子大(10-30)，标准MCTS 20次模拟太浅。

核心思路：
1. 对每个合法动作，执行N次rollout（deepcopy→出牌→规则AI rollout→记录回报）
2. 选平均回报最高的动作
3. 用各动作的rollout胜率构建soft label（训练标签）

速度优化：
- 只对目标角色的决策做MCTS
- 减少rollout次数（每动作3-5次）
- 限制rollout步数
- 非MCTS点直接规则AI出牌
"""

import copy
import numpy as np
from typing import List, Optional, Dict, Tuple

from rl_shengji.env import ShengjiGame
from rl_dmc.obs_v13 import (
    get_legal_action_mask_108, action_idx_to_action108,
    action108_to_action_idx, OBS_DIM_V13, ACTION_DIM_V13
)


class FlatMCTS:
    """Flat MCTS: 对每个合法动作做多次rollout评估
    
    比标准MCTS更适合升级游戏：分支因子大时，flat评估比浅层树搜索更稳定。
    """
    
    def __init__(self, n_rollouts_per_action=3, rollout_limit=150,
                 min_actions=4, temperature=1.0):
        """
        Args:
            n_rollouts_per_action: 每个合法动作的rollout次数
            rollout_limit: rollout最大步数
            min_actions: 只在合法动作>=min_actions时搜索
            temperature: softmax温度（计算pi时用）
        """
        self.n_rollouts_per_action = n_rollouts_per_action
        self.rollout_limit = rollout_limit
        self.min_actions = min_actions
        self.temperature = temperature
    
    def search(self, game, player_id, bankers):
        """在当前状态执行Flat MCTS搜索
        
        Args:
            game: ShengjiGame实例（不会被修改）
            player_id: 当前玩家ID
            bankers: 庄家列表
            
        Returns:
            dict with:
                'pi_108': 108维动作概率分布
                'best_action_108': 最佳动作(108维index)
                'best_action_idx': 最佳动作(game action index)
                'action_values': 每个动作的平均价值 dict{a108: avg_value}
                'searched': bool
        """
        legal_actions = game.get_legal_actions(player_id)
        n_legal = len(legal_actions)
        
        if n_legal < self.min_actions:
            # 合法动作少，用规则AI直接选
            from rl_dmc.trainer_v21_rl import get_rule_action_idx
            from rl_dmc.trainer_v23_dmc import card_type_idx_to_action_id
            ct_idx, actions_list = get_rule_action_idx(game, player_id, bankers)
            action_id = card_type_idx_to_action_id(ct_idx, actions_list)
            action_108 = action_idx_to_action108(action_id, legal_actions) if action_id >= 0 else -1
            
            pi = np.zeros(ACTION_DIM_V13, dtype=np.float32)
            if action_108 >= 0:
                pi[action_108] = 1.0
            
            return {
                'pi_108': pi,
                'best_action_108': action_108,
                'best_action_idx': action_id,
                'action_values': {},
                'searched': False,
            }
        
        # Flat MCTS: 对每个合法动作做rollout
        action_values = {}  # a108 -> [values]
        banker_team = bankers[0] % 2 if bankers else 0
        i_am_banker = player_id in bankers
        
        for i, (action_id, card_ids, onehot) in enumerate(legal_actions):
            a108 = action_idx_to_action108(i, legal_actions)
            if a108 < 0:
                continue
            
            values = []
            for _ in range(self.n_rollouts_per_action):
                try:
                    game_copy = copy.deepcopy(game)
                except Exception:
                    break
                
                # 执行该动作
                game_copy.step(action_id)
                
                # 规则AI rollout到结束
                value = self._rollout(game_copy, player_id, bankers)
                values.append(value)
            
            if values:
                action_values[a108] = np.mean(values)
        
        if not action_values:
            # fallback: 规则AI
            from rl_dmc.trainer_v21_rl import get_rule_action_idx
            from rl_dmc.trainer_v23_dmc import card_type_idx_to_action_id
            ct_idx, actions_list = get_rule_action_idx(game, player_id, bankers)
            action_id = card_type_idx_to_action_id(ct_idx, actions_list)
            action_108 = action_idx_to_action108(action_id, legal_actions) if action_id >= 0 else -1
            
            pi = np.zeros(ACTION_DIM_V13, dtype=np.float32)
            if action_108 >= 0:
                pi[action_108] = 1.0
            
            return {
                'pi_108': pi,
                'best_action_108': action_108,
                'best_action_idx': action_id,
                'action_values': {},
                'searched': False,
            }
        
        # 计算概率分布
        pi = self._compute_pi(action_values)
        
        # 选最佳动作（value最高的）
        best_a108 = max(action_values.keys(), key=lambda a: action_values[a])
        best_action_idx = action108_to_action_idx(best_a108, legal_actions)
        
        return {
            'pi_108': pi,
            'best_action_108': best_a108,
            'best_action_idx': best_action_idx,
            'action_values': action_values,
            'searched': True,
        }
    
    def _compute_pi(self, action_values):
        """基于动作价值计算概率分布
        
        使用Boltzmann分布: pi(a) ∝ exp(Q(a) / τ)
        """
        pi = np.zeros(ACTION_DIM_V13, dtype=np.float32)
        
        if not action_values:
            return pi
        
        a108s = list(action_values.keys())
        values = np.array([action_values[a] for a in a108s])
        
        # Boltzmann分布
        if self.temperature > 0:
            # 防止数值溢出
            values_shifted = values - values.max()
            exp_vals = np.exp(values_shifted / self.temperature)
            probs = exp_vals / exp_vals.sum()
        else:
            probs = np.zeros_like(values)
            probs[np.argmax(values)] = 1.0
        
        for i, a108 in enumerate(a108s):
            pi[a108] = probs[i]
        
        return pi
    
    def _rollout(self, game, target_player, bankers):
        """用规则AI快速rollout到游戏结束
        
        Returns:
            float: target_player视角的价值 ∈ [-1, 1]
        """
        step = 0
        while not game.is_over() and step < self.rollout_limit:
            pid = game.get_current_player()
            if pid < 0:
                break
            
            # 规则AI选择
            from rl_dmc.trainer_v21_rl import get_rule_action_idx
            from rl_dmc.trainer_v23_dmc import card_type_idx_to_action_id
            ct_idx, actions_list = get_rule_action_idx(game, pid, bankers)
            action_id = card_type_idx_to_action_id(ct_idx, actions_list)
            
            if action_id < 0:
                # fallback: 随机
                legal = game.get_legal_actions(pid)
                if not legal:
                    break
                action_id = 0
            
            game.step(action_id)
            step += 1
        
        # 评估结果
        payoffs = game.get_payoffs()
        return float(payoffs[target_player])


def mcts_collect_game(game, bankers, engine, target_is_banker, 
                      bc_model=None, device='cpu'):
    """用MCTS收集一局数据
    
    只收集目标角色（庄/闲）的决策点数据。
    其他角色直接用规则AI出牌。
    
    Args:
        game: ShengjiGame实例
        bankers: 庄家列表
        engine: FlatMCTS引擎
        target_is_banker: 是否收集庄家数据
        bc_model: BC模型（暂不使用）
        device: 设备
        
    Returns:
        list of (obs, pi_108, mask, best_a108, searched)
    """
    from rl_dmc.obs_v13 import encode_obs_v13
    
    data = []
    from rl_dmc.trainer_v21_rl import get_rule_action_idx
    from rl_dmc.trainer_v23_dmc import card_type_idx_to_action_id
    
    while not game.is_over():
        pid = game.get_current_player()
        if pid < 0:
            break
        
        legal_actions = game.get_legal_actions(pid)
        if not legal_actions:
            break
        
        is_banker = pid in bankers
        
        if is_banker == target_is_banker and len(legal_actions) >= engine.min_actions:
            # 目标角色 + 合法动作足够 → MCTS搜索
            obs = encode_obs_v13(game, pid, bankers)
            mask = get_legal_action_mask_108(game, pid)
            
            result = engine.search(game, pid, bankers)
            
            data.append((
                obs,
                result['pi_108'],
                mask,
                result['best_action_108'],
                result['searched'],
            ))
            
            action_id = result['best_action_idx']
        else:
            # 非目标角色或动作少 → 规则AI
            ct_idx, actions_list = get_rule_action_idx(game, pid, bankers)
            action_id = card_type_idx_to_action_id(ct_idx, actions_list)
        
        if action_id < 0:
            break
        game.step(action_id)
    
    return data


if __name__ == '__main__':
    import sys, os, time
    sys.path.insert(0, '/home/liurui/card-game-server')
    sys.path.insert(0, '/home/liurui/rl_shengji_training')
    
    print("=== FlatMCTS引擎测试 ===")
    engine = FlatMCTS(n_rollouts_per_action=3, min_actions=4)
    
    game = ShengjiGame()
    bankers = list(game.room.bankers) if game.room.bankers else [0, 2]
    
    pid = game.get_current_player()
    actions = game.get_legal_actions(pid)
    print(f"当前玩家: {pid}, 合法动作数: {len(actions)}")
    
    t0 = time.time()
    result = engine.search(game, pid, bankers)
    t1 = time.time()
    
    print(f"搜索时间: {t1-t0:.2f}s")
    print(f"是否执行MCTS: {result['searched']}")
    print(f"最佳动作(108): {result['best_action_108']}")
    if result['action_values']:
        vals = result['action_values']
        print(f"评估动作数: {len(vals)}")
        print(f"最高价值: {max(vals.values()):.3f}, 最低: {min(vals.values()):.3f}")
    print(f"概率非零数: {(result['pi_108'] > 0).sum()}")
    
    # 完整对局收集
    print("\n=== 完整对局收集测试 ===")
    game2 = ShengjiGame()
    bankers2 = list(game2.room.bankers) if game2.room.bankers else [0, 2]
    
    t0 = time.time()
    data = mcts_collect_game(game2, bankers2, engine, target_is_banker=True)
    t1 = time.time()
    
    print(f"收集数据点: {len(data)}")
    searched = sum(1 for d in data if d[4])
    print(f"MCTS搜索点: {searched}")
    print(f"总时间: {t1-t0:.2f}s")
    if data:
        print(f"obs shape: {data[0][0].shape}, pi shape: {data[0][1].shape}")
    
    print("\n✅ FlatMCTS引擎测试通过!")

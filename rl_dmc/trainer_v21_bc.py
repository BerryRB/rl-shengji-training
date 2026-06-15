# -*- coding: utf-8 -*-
"""
BC (Behavioral Cloning) 训练器 V21 — Phase 1

思路：
1. 用规则AI自对弈收集(obs, action)轨迹
2. 监督学习：CrossEntropy loss，legal_action_mask屏蔽非法动作
3. 目标：BC模型达到规则AI水平(庄49.2%/闲50.8%)

Phase 2将在BC基础上用RL微调。

用法:
  # 收集数据
  python trainer_v21_bc.py --phase collect --num_games 100000 --role banker

  # 训练BC
  python trainer_v21_bc.py --phase train --role banker --epochs 50 --batch_size 512

  # 评估BC
  python trainer_v21_bc.py --phase eval --role banker --num_games 500
"""

import sys
import os
import json
import time
import random
import argparse
import logging
import pickle
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_dmc.obs_v12 import (
    encode_obs_v12, get_legal_action_mask_54,
    card_type_idx_to_action_idx, action_idx_to_card_type_idx,
    OBS_DIM_V12, ACTION_DIM_V12
)
from rl_shengji.env import ShengjiGame

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


# ============================================================
# BC Policy网络（同V20 Actor结构，便于Phase 2衔接）
# ============================================================

class BCPolicy(nn.Module):
    """BC策略网络

    同V20 Actor结构: 378 → 384 → 384 → 108
    Phase 2 RL可直接加载此模型作为Actor初始化
    """

    def __init__(self, obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
                 hidden_dim=384):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # 最后层小初始化
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs, legal_mask=None):
        logits = self.net(obs)
        if legal_mask is not None:
            logits = logits.masked_fill(legal_mask == 0, -1e8)
        return logits

    def get_action(self, obs, legal_mask, deterministic=False):
        logits = self.forward(obs, legal_mask)
        dist = torch.distributions.Categorical(logits=logits)
        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            action = dist.sample()
        return action


# ============================================================
# Trajectory Dataset
# ============================================================

class TrajectoryDataset(Dataset):
    """BC训练数据集"""

    def __init__(self, data_path):
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        self.observations = data['observations']
        self.legal_masks = data['legal_masks']
        self.actions = data['actions']
        logger.info(f"Dataset loaded: {len(self.observations)} samples from {data_path}")

    def __len__(self):
        return len(self.observations)

    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.observations[idx]),
            torch.FloatTensor(self.legal_masks[idx]),
            torch.LongTensor([self.actions[idx]]),
        )


# ============================================================
# 规则AI数据收集
# ============================================================

class RuleAIDataCollector:
    """用规则AI自对弈收集(obs, action)数据"""

    def __init__(self):
        pass

    def _get_rule_action_idx(self, game, player_id, bankers):
        """获取规则AI选择的动作，返回card_type_idx"""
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

        # 验证跟牌合法性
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
                ct_idx = action_idx_to_card_type_idx(i, actions)
                return ct_idx, actions

        def rank_set(strs):
            return sorted([s.rsplit('-', 1)[0] for s in strs])
        ai_ranks = rank_set(card_strs)
        for i, (_, cids, _) in enumerate(actions):
            if not action_valid[i]:
                continue
            a_strs = sorted([id_to_card_type(c) for c in cids])
            if rank_set(a_strs) == ai_ranks and len(cids) == len(play_cards):
                ct_idx = action_idx_to_card_type_idx(i, actions)
                return ct_idx, actions

        for i, valid in enumerate(action_valid):
            if valid:
                ct_idx = action_idx_to_card_type_idx(i, actions)
                return ct_idx, actions

        return 0, actions

    def collect(self, num_games=100000, role='banker',
                save_dir='rl_dmc/bc_data', batch_write=10000):
        """收集规则AI轨迹数据（分批写入，避免OOM）

        batch_write: 每收集batch_write局写入一次磁盘，释放内存
        """
        os.makedirs(save_dir, exist_ok=True)
        is_banker_role = (role == 'banker')
        save_path = os.path.join(save_dir, f'bc_data_{role}.pkl')

        # 全局统计
        total_games = 0
        banker_wins = 0
        total_samples = 0
        start_time = time.time()

        # 分批收集
        all_observations = []
        all_legal_masks = []
        all_actions = []
        batch_obs = []
        batch_masks = []
        batch_acts = []

        for game_idx in range(num_games):
            game = ShengjiGame()
            room = game.room
            bankers = list(room.bankers) if room.bankers else [0, 2]

            while not game.is_over():
                pid = game.get_current_player()
                if pid < 0:
                    break
                actions_list = game.get_legal_actions(pid)
                if not actions_list:
                    break

                is_banker = pid in bankers
                is_mine = (is_banker == is_banker_role)

                if is_mine:
                    obs = encode_obs_v12(game, pid, bankers)
                    legal_mask = get_legal_action_mask_54(game, pid)
                    ct_idx, _ = self._get_rule_action_idx(game, pid, bankers)

                    batch_obs.append(obs)
                    batch_masks.append(legal_mask)
                    batch_acts.append(ct_idx)

                    action_idx = card_type_idx_to_action_idx(ct_idx, actions_list)
                else:
                    action_idx, _ = self._get_rule_action_idx(game, pid, bankers)

                game.step(action_idx)

            # 统计
            total_games += 1
            payoffs = game.get_payoffs()
            if payoffs is not None:
                if payoffs[0] > 0:
                    banker_wins += 1

            # 分批写入
            if (game_idx + 1) % batch_write == 0:
                all_observations.append(np.array(batch_obs, dtype=np.float32))
                all_legal_masks.append(np.array(batch_masks, dtype=np.float32))
                all_actions.append(np.array(batch_acts, dtype=np.int64))
                total_samples += len(batch_obs)
                batch_obs, batch_masks, batch_acts = [], [], []

                elapsed = time.time() - start_time
                logger.info(
                    f"[{role}] Collect {game_idx+1}/{num_games} games, "
                    f"{total_samples} samples, "
                    f"banker_wr={banker_wins/max(total_games,1):.1%}, "
                    f"{(game_idx+1)/elapsed:.0f} games/s"
                )

        # 写入剩余
        if batch_obs:
            all_observations.append(np.array(batch_obs, dtype=np.float32))
            all_legal_masks.append(np.array(batch_masks, dtype=np.float32))
            all_actions.append(np.array(batch_acts, dtype=np.int64))
            total_samples += len(batch_obs)

        # 合并并保存
        data = {
            'observations': np.concatenate(all_observations, axis=0),
            'legal_masks': np.concatenate(all_legal_masks, axis=0),
            'actions': np.concatenate(all_actions, axis=0),
            'meta': {
                'num_games': num_games,
                'num_samples': total_samples,
                'role': role,
                'banker_wr': banker_wins / max(total_games, 1),
            }
        }

        with open(save_path, 'wb') as f:
            pickle.dump(data, f, protocol=4)

        logger.info(f"数据已保存: {save_path}")
        logger.info(f"  总样本数: {total_samples}")
        logger.info(f"  庄家胜率: {banker_wins/max(total_games,1):.1%}")

        # 数据质量分析
        flat_actions = data['actions']
        unique_actions = len(np.unique(flat_actions))
        logger.info(f"  动作多样性: {unique_actions} 种不同card_type_idx")
        vals, counts = np.unique(flat_actions, return_counts=True)
        top_idx = np.argsort(-counts)[:10]
        top_actions = [(int(vals[i]), int(counts[i])) for i in top_idx]
        logger.info(f"  Top-10动作: {top_actions}")

        # 释放内存
        del all_observations, all_legal_masks, all_actions, data

        return save_path


# ============================================================
# BC训练
# ============================================================

class BCTrainer:
    """Behavioral Cloning训练器"""

    def __init__(self, lr=1e-3, device='cpu'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = BCPolicy().to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.lr = lr

    def train(self, data_path, role='banker', epochs=50, batch_size=512,
              val_ratio=0.1, save_dir='rl_dmc/models_v21_bc'):
        """训练BC策略"""
        os.makedirs(save_dir, exist_ok=True)

        # 加载数据
        dataset = TrajectoryDataset(data_path)
        n_val = int(len(dataset) * val_ratio)
        n_train = len(dataset) - n_val
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [n_train, n_val]
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size,
                                   shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size,
                                 shuffle=False, num_workers=0)

        logger.info(f"BC训练: {n_train} train, {n_val} val, {epochs} epochs, "
                     f"batch={batch_size}, lr={self.lr}")

        best_val_acc = 0
        best_epoch = 0

        for epoch in range(1, epochs + 1):
            # Train
            self.model.train()
            total_loss = 0
            total_correct = 0
            total_samples = 0

            for obs, masks, acts in train_loader:
                obs = obs.to(self.device)
                masks = masks.to(self.device)
                acts = acts.squeeze(-1).to(self.device)

                logits = self.model(obs, masks)
                loss = F.cross_entropy(logits, acts)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

                total_loss += loss.item() * obs.size(0)
                preds = logits.argmax(dim=-1)
                total_correct += (preds == acts).sum().item()
                total_samples += obs.size(0)

            train_loss = total_loss / total_samples
            train_acc = total_correct / total_samples

            # Validate
            self.model.eval()
            val_correct = 0
            val_samples = 0
            with torch.no_grad():
                for obs, masks, acts in val_loader:
                    obs = obs.to(self.device)
                    masks = masks.to(self.device)
                    acts = acts.squeeze(-1).to(self.device)
                    logits = self.model(obs, masks)
                    preds = logits.argmax(dim=-1)
                    val_correct += (preds == acts).sum().item()
                    val_samples += obs.size(0)

            val_acc = val_correct / val_samples

            # LR schedule: 减半如果5 epoch没改善
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                # 保存best
                best_path = os.path.join(save_dir, f'bc_{role}_best.pt')
                torch.save({
                    'model': self.model.state_dict(),
                    'epoch': epoch,
                    'val_acc': val_acc,
                    'train_acc': train_acc,
                }, best_path)

            if epoch % 5 == 0 or epoch == 1:
                logger.info(
                    f"Epoch {epoch}/{epochs} | "
                    f"train_loss={train_loss:.4f} train_acc={train_acc:.1%} | "
                    f"val_acc={val_acc:.1%} | best={best_val_acc:.1%}@{best_epoch}"
                )

            # Early stopping
            if epoch - best_epoch >= 10:
                logger.info(f"Early stopping: no improvement for 10 epochs")
                break

        # 保存最终模型
        final_path = os.path.join(save_dir, f'bc_{role}_final.pt')
        torch.save({
            'model': self.model.state_dict(),
            'epoch': epoch,
            'val_acc': val_acc,
            'train_acc': train_acc,
            'best_val_acc': best_val_acc,
            'best_epoch': best_epoch,
        }, final_path)

        logger.info(f"BC训练完成: best_val_acc={best_val_acc:.1%}@Epoch{best_epoch}")

        return best_val_acc


# ============================================================
# BC评估（在完整游戏中对规则AI）
# ============================================================

class BCEvaluator:
    """评估BC策略在完整游戏中的表现"""

    def __init__(self, model_path, role='banker', device='cpu'):
        self.role = role
        self.is_banker_role = (role == 'banker')
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        self.model = BCPolicy().to(self.device)
        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        if 'model' in ckpt:
            self.model.load_state_dict(ckpt['model'])
        else:
            self.model.load_state_dict(ckpt)
        self.model.eval()
        logger.info(f"BC模型加载: {model_path}")

    def _get_rule_action(self, game, player_id, bankers):
        """规则AI动作"""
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
            return 0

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
                return i

        def rank_set(strs):
            return sorted([s.rsplit('-', 1)[0] for s in strs])
        ai_ranks = rank_set(card_strs)
        for i, (_, cids, _) in enumerate(actions):
            if not action_valid[i]:
                continue
            a_strs = sorted([id_to_card_type(c) for c in cids])
            if rank_set(a_strs) == ai_ranks and len(cids) == len(play_cards):
                return i

        for i, valid in enumerate(action_valid):
            if valid:
                return i
        return 0

    def _get_bc_action(self, game, player_id, bankers):
        """BC策略动作"""
        obs = encode_obs_v12(game, player_id, bankers)
        legal_mask = get_legal_action_mask_54(game, player_id)
        actions = game.get_legal_actions(player_id)

        if not actions:
            return 0

        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            mask_t = torch.FloatTensor(legal_mask).unsqueeze(0).to(self.device)
            ct_idx = self.model.get_action(obs_t, mask_t, deterministic=True).item()

        # 转换为action_idx
        action_idx = card_type_idx_to_action_idx(ct_idx, actions)
        return action_idx

    def evaluate(self, num_games=500):
        """评估BC vs 规则AI"""
        wins = 0
        games = 0
        scores = []
        bc_action_match = 0  # BC与规则AI选择一致的比例
        bc_action_total = 0

        for _ in range(num_games):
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
                    bc_action = self._get_bc_action(game, pid, bankers)
                    rule_action = self._get_rule_action(game, pid, bankers)
                    if bc_action == rule_action:
                        bc_action_match += 1
                    bc_action_total += 1
                    action_idx = bc_action
                else:
                    action_idx = self._get_rule_action(game, pid, bankers)

                game.step(action_idx)

            payoffs = game.get_payoffs()
            score_now = getattr(room, 'score_now', 0)
            scores.append(score_now)

            if payoffs is not None:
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
        match_rate = bc_action_match / max(bc_action_total, 1)

        result = {
            'role': self.role,
            'win_rate': wr,
            'games': games,
            'avg_score': avg_score,
            'bc_rule_match_rate': match_rate,
            'num_games': num_games,
        }

        logger.info(
            f"BC {self.role} eval: WR={wr:.1%}, avg_sc={avg_score:.1f}, "
            f"BC-规则匹配率={match_rate:.1%} ({bc_action_match}/{bc_action_total})"
        )

        return result

    def _is_my_role(self, player_id, bankers):
        is_banker = player_id in bankers
        return is_banker == self.is_banker_role


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='BC V21 Trainer')
    parser.add_argument('--phase', type=str, required=True,
                        choices=['collect', 'train', 'eval', 'all'],
                        help='collect=收集数据, train=训练BC, eval=评估, all=全流程')
    parser.add_argument('--role', type=str, required=True,
                        choices=['banker', 'xianjia'])
    parser.add_argument('--num_games', type=int, default=100000,
                        help='collect阶段的游戏数')
    parser.add_argument('--epochs', type=int, default=50,
                        help='BC训练轮数')
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--eval_games', type=int, default=500)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'rl_dmc/bc_data')
    model_dir = os.path.join(base_dir, f'rl_dmc/models_v21_bc')
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # 日志
    log_file = f'/tmp/v21_bc_{args.role}.log'
    if not logger.handlers:
        _fh = logging.FileHandler(log_file, mode='w')
        _fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(_fh)

    if args.phase in ('collect', 'all'):
        logger.info(f"=== Phase 1: 数据收集 ({args.role}) ===")
        collector = RuleAIDataCollector()
        data_path = collector.collect(
            num_games=args.num_games,
            role=args.role,
            save_dir=data_dir,
        )
    else:
        data_path = os.path.join(data_dir, f'bc_data_{args.role}.pkl')

    if args.phase in ('train', 'all'):
        logger.info(f"=== Phase 2: BC训练 ({args.role}) ===")
        trainer = BCTrainer(lr=args.lr, device=args.device)
        best_acc = trainer.train(
            data_path=data_path,
            role=args.role,
            epochs=args.epochs,
            batch_size=args.batch_size,
            save_dir=model_dir,
        )

    if args.phase in ('eval', 'all'):
        logger.info(f"=== Phase 3: BC评估 ({args.role}) ===")
        model_path = os.path.join(model_dir, f'bc_{args.role}_best.pt')
        evaluator = BCEvaluator(model_path, role=args.role, device=args.device)
        result = evaluator.evaluate(num_games=args.eval_games)

        # 保存结果
        eval_path = os.path.join(model_dir, f'bc_{args.role}_eval.json')
        with open(eval_path, 'w') as f:
            json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()

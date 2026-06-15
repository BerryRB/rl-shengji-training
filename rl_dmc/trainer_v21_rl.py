#!/usr/bin/env python3
"""
V21 RL微调训练器 — BC初始化 + REINFORCE + KL约束

核心思路：
1. Actor用BC best模型初始化（起点≈规则AI水平）
2. REINFORCE训练，BC策略作为reference
3. KL(π || π_BC)约束防止策略崩溃
4. 小LR(1e-5)微调，不破坏已学到的知识

不需要Critic（避免V20的Critic学不准问题）
BC策略本身就是很好的baseline

用法:
  python trainer_v21_rl.py --role banker --num_episodes 100000 \
      --lr 1e-5 --kl_coef 0.1 --entropy_coef 0.005
"""
import sys, os, time, json, logging, argparse, copy
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_dmc.obs_v12 import (
    encode_obs_v12, get_legal_action_mask_54,
    card_type_idx_to_action_idx, action_idx_to_card_type_idx,
    OBS_DIM_V12, ACTION_DIM_V12
)
from rl_shengji.env import ShengjiGame

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


class BCPolicy(nn.Module):
    """同BC训练的网络结构"""
    def __init__(self, obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12,
                 hidden_dim=384):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, obs, legal_mask=None):
        logits = self.net(obs)
        if legal_mask is not None:
            logits = logits.masked_fill(legal_mask == 0, -1e8)
        return logits

    def get_dist(self, obs, legal_mask):
        logits = self.forward(obs, legal_mask)
        return torch.distributions.Categorical(logits=logits)

    def get_action(self, obs, legal_mask, deterministic=False):
        dist = self.get_dist(obs, legal_mask)
        if deterministic:
            return logits.argmax(dim=-1)
        return dist.sample()

    def get_log_prob(self, obs, legal_mask, action):
        dist = self.get_dist(obs, legal_mask)
        return dist.log_prob(action)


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


class EpisodeBuffer:
    """存储一局游戏的轨迹"""
    def __init__(self):
        self.obs = []
        self.masks = []
        self.actions = []
        self.rewards = []  # step rewards
        self.bc_log_probs = []  # BC策略的log_prob（用于KL计算）

    def push(self, obs, mask, action, reward, bc_log_prob):
        self.obs.append(obs)
        self.masks.append(mask)
        self.actions.append(action)
        self.rewards.append(reward)
        self.bc_log_probs.append(bc_log_prob)

    def __len__(self):
        return len(self.obs)


class V21RLTrainer:
    """BC初始化 + REINFORCE + KL约束"""

    def __init__(self, role, bc_model_path, lr=1e-5, kl_coef=0.1,
                 entropy_coef=0.005, step_reward_scale=0.05,
                 score_weight=50.0, device='cpu'):
        self.role = role
        self.is_banker_role = (role == 'banker')
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.kl_coef = kl_coef
        self.entropy_coef = entropy_coef
        self.step_reward_scale = step_reward_scale
        self.score_weight = score_weight

        # Actor（BC初始化，可训练）
        self.actor = BCPolicy().to(self.device)
        ckpt = torch.load(bc_model_path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt['model'])
        logger.info(f"Actor从BC加载: {bc_model_path}, BC val_acc={ckpt.get('val_acc', '?')}")

        # Reference（BC冻结，用于KL计算）
        self.ref = BCPolicy().to(self.device)
        self.ref.load_state_dict(ckpt['model'])
        self.ref.eval()
        for p in self.ref.parameters():
            p.requires_grad = False

        self.optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr, weight_decay=1e-6)
        self.lr = lr

    def _get_action(self, game, player_id, bankers):
        """BC-RL策略选择动作"""
        obs = encode_obs_v12(game, player_id, bankers)
        legal_mask = get_legal_action_mask_54(game, player_id)
        actions = game.get_legal_actions(player_id)
        if not actions:
            return 0, obs, legal_mask, 0

        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            mask_t = torch.FloatTensor(legal_mask).unsqueeze(0).to(self.device)
            dist = self.actor.get_dist(obs_t, mask_t)
            action = dist.sample()
            ct_idx = action.item()

        action_idx = card_type_idx_to_action_idx(ct_idx, actions)
        return action_idx, obs, legal_mask, ct_idx

    def _get_opponent_action(self, game, player_id, bankers):
        """对手用规则AI"""
        ct_idx, _ = get_rule_action_idx(game, player_id, bankers)
        actions = game.get_legal_actions(player_id)
        if not actions:
            return 0
        return card_type_idx_to_action_idx(ct_idx, actions)

    def collect_episode(self, bankers):
        """收集一局轨迹（不在收集时算ref log_prob，训练时批量算）"""
        game = ShengjiGame()
        room = game.room
        buf = EpisodeBuffer()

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
                action_idx, obs, mask, ct_idx = self._get_action(game, pid, bankers)
                # 不算ref log_prob，训练时批量算（省一次前向传播）
                buf.push(obs, mask, ct_idx, self.step_reward_scale, 0.0)
            else:
                action_idx = self._get_opponent_action(game, pid, bankers)

            game.step(action_idx)

        # 最终奖励
        payoffs = game.get_payoffs()
        score_now = getattr(room, 'score_now', 0)
        if self.is_banker_role:
            final_reward = -score_now / self.score_weight  # 庄家：得分越少越好
        else:
            final_reward = score_now / self.score_weight   # 闲家：得分越多越好

        if payoffs is not None:
            my_team = 0 if self.is_banker_role else 1
            win_bonus = 1.0 if payoffs[my_team] > 0 else -1.0
            final_reward += win_bonus

        # 覆盖最后一步的reward为final_reward
        if len(buf) > 0:
            buf.rewards[-1] = final_reward

        return buf, game

    def train_step(self, buffers):
        """REINFORCE + KL训练一步（批量计算ref log_prob）"""
        self.actor.train()
        self.ref.eval()

        total_policy_loss = 0
        total_kl_loss = 0
        total_entropy = 0
        total_steps = 0
        all_returns = []

        # 合并所有buffer的数据
        all_obs, all_masks, all_acts, all_rets, all_ep_lens = [], [], [], [], []
        for buf in buffers:
            if len(buf) == 0:
                continue
            returns = []
            R = 0
            for r in reversed(buf.rewards):
                R = r + 0.995 * R
                returns.insert(0, R)
            all_returns.extend(returns)
            all_obs.extend(buf.obs)
            all_masks.extend(buf.masks)
            all_acts.extend(buf.actions)
            all_ep_lens.append(len(buf))

        if not all_obs:
            return {}

        # 一次性转tensor
        obs_t = torch.FloatTensor(np.array(all_obs)).to(self.device)
        mask_t = torch.FloatTensor(np.array(all_masks)).to(self.device)
        act_t = torch.LongTensor(all_acts).to(self.device)
        ret_t = torch.FloatTensor(all_returns).to(self.device)

        # Normalize returns per-episode
        offset = 0
        for ep_len in all_ep_lens:
            if ep_len > 1:
                ep_ret = ret_t[offset:offset+ep_len]
                ret_t[offset:offset+ep_len] = (ep_ret - ep_ret.mean()) / (ep_ret.std() + 1e-8)
            offset += ep_len

        # Actor forward (一次)
        dist = self.actor.get_dist(obs_t, mask_t)
        log_probs = dist.log_prob(act_t)
        entropy = dist.entropy().mean()

        # Ref forward (一次，批量算KL)
        with torch.no_grad():
            ref_dist = self.ref.get_dist(obs_t, mask_t)
            ref_log_probs = ref_dist.log_prob(act_t)

        kl = (log_probs - ref_log_probs).mean()

        # Policy loss
        policy_loss = -(log_probs * ret_t).mean()

        # Total loss
        loss = policy_loss - self.entropy_coef * entropy + self.kl_coef * kl

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.optimizer.step()

        return {
            'policy_loss': policy_loss.item(),
            'kl': kl.item(),
            'entropy': entropy.item(),
            'mean_return': np.mean(all_returns) if all_returns else 0,
        }

    def evaluate(self, num_games=500):
        """评估当前策略 vs 规则AI"""
        wins = 0
        games = 0
        scores = []
        bc_match = 0
        bc_total = 0

        self.actor.eval()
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
                    action_idx, obs, mask, ct_idx = self._get_action(game, pid, bankers)
                    rule_ct, _ = get_rule_action_idx(game, pid, bankers)
                    if ct_idx == rule_ct:
                        bc_match += 1
                    bc_total += 1
                else:
                    action_idx = self._get_opponent_action(game, pid, bankers)

                game.step(action_idx)

            payoffs = game.get_payoffs()
            score_now = getattr(room, 'score_now', 0)
            scores.append(score_now)

            if payoffs is not None:
                my_team = 0 if self.is_banker_role else 1
                games += 1
                if payoffs[my_team] > 0:
                    wins += 1

        wr = wins / max(games, 1)
        avg_sc = np.mean(scores) if scores else 0
        match_rate = bc_match / max(bc_total, 1)

        return {
            'win_rate': wr,
            'avg_score': avg_sc,
            'bc_match_rate': match_rate,
            'games': games,
        }

    def train(self, num_episodes=100000, eval_interval=5000, eval_games=200,
              batch_episodes=32, save_dir='rl_dmc/models_v21_rl'):
        os.makedirs(save_dir, exist_ok=True)

        # 日志
        log_file = f'/tmp/v21_rl_{self.role}.log'
        fh = logging.FileHandler(log_file, mode='w')
        fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(fh)

        logger.info(f"=== V21 RL微调 ({self.role}) ===")
        logger.info(f"lr={self.lr}, kl_coef={self.kl_coef}, "
                     f"entropy_coef={self.entropy_coef}, batch={batch_episodes}")

        best_wr = 0
        start_time = time.time()
        buffers = []  # 累积buffer，够batch再训练

        for ep in range(1, num_episodes + 1):
            # 收集1局episode
            game = ShengjiGame()
            room = game.room
            bankers = list(room.bankers) if room.bankers else [0, 2]
            buf, _ = self.collect_episode(bankers)
            buffers.append(buf)

            # 够batch再训练
            metrics = {}
            if len(buffers) >= batch_episodes:
                metrics = self.train_step(buffers)
                buffers = []

            # 评估
            if ep % eval_interval == 0:
                eval_result = self.evaluate(num_games=eval_games)
                wr = eval_result['win_rate']
                avg_sc = eval_result['avg_score']
                match_rate = eval_result['bc_match_rate']

                baseline = 0.492 if self.role == 'banker' else 0.508
                net_gain = wr - baseline

                if wr > best_wr:
                    best_wr = wr
                    torch.save({
                        'model': self.actor.state_dict(),
                        'ref_model': self.ref.state_dict(),
                        'episode': ep,
                        'win_rate': wr,
                        'bc_match_rate': match_rate,
                    }, os.path.join(save_dir, f'v21_{self.role}_best.pt'))

                elapsed = time.time() - start_time
                speed = ep * batch_episodes / elapsed

                # 健康度
                pn = sum(1 for b in buffers if len(b) == 0) / max(len(buffers), 1)
                fb = sum(1 for b in buffers if len(b.rewards) > 0 and b.rewards[-1] != b.rewards[0]) / max(len(buffers), 1)
                sc_list = [b.rewards[-1] if len(b.rewards) > 0 else 0 for b in buffers]

                logger.info(
                    f"Ep{ep} | {self.role}WR={wr:.1%} (净提升={net_gain:+.1%}) | "
                    f"avg_sc={avg_sc:.1f} | BC匹配={match_rate:.1%} | "
                    f"kl={metrics.get('kl',0):.4f} | "
                    f"lr={self.lr:.1e} | {speed:.1f}ep/s | best={best_wr:.1%}"
                )
                logger.info(
                    f"Ep{ep} | 健康度: pn={pn:.1%} fb={fb:.1%} "
                    f"avg_sc={np.mean(sc_list):.1f}±{np.std(sc_list):.1f} "
                    f"avg_steps={np.mean([len(b) for b in buffers]):.0f}"
                )

        # 最终评估
        logger.info(f"\n训练完成! best_{self.role}_wr={best_wr:.1%}")

        # 500局精确评估
        final_result = self.evaluate(num_games=500)
        logger.info(f"500局精确评估: WR={final_result['win_rate']:.1%}, "
                     f"avg_sc={final_result['avg_score']:.1f}, "
                     f"BC匹配={final_result['bc_match_rate']:.1%}")

        # 保存final
        torch.save({
            'model': self.actor.state_dict(),
            'ref_model': self.ref.state_dict(),
            'final_eval': final_result,
            'best_wr': best_wr,
        }, os.path.join(save_dir, f'v21_{self.role}_final.pt'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', required=True, choices=['banker', 'xianjia'])
    parser.add_argument('--bc_model', type=str, default=None,
                        help='BC best模型路径，默认自动查找')
    parser.add_argument('--num_episodes', type=int, default=100000)
    parser.add_argument('--eval_interval', type=int, default=5000)
    parser.add_argument('--eval_games', type=int, default=200)
    parser.add_argument('--batch_episodes', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--kl_coef', type=float, default=0.1)
    parser.add_argument('--entropy_coef', type=float, default=0.005)
    parser.add_argument('--step_reward_scale', type=float, default=0.05)
    parser.add_argument('--score_weight', type=float, default=50.0)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if args.bc_model is None:
        bc_path = os.path.join(base_dir, f'rl_dmc/models_v21_bc/bc_{args.role}_best.pt')
    else:
        bc_path = args.bc_model

    if not os.path.exists(bc_path):
        logger.error(f"BC模型不存在: {bc_path}")
        return

    save_dir = os.path.join(base_dir, f'rl_dmc/models_v21_rl')

    trainer = V21RLTrainer(
        role=args.role,
        bc_model_path=bc_path,
        lr=args.lr,
        kl_coef=args.kl_coef,
        entropy_coef=args.entropy_coef,
        step_reward_scale=args.step_reward_scale,
        score_weight=args.score_weight,
        device=args.device,
    )

    trainer.train(
        num_episodes=args.num_episodes,
        eval_interval=args.eval_interval,
        eval_games=args.eval_games,
        batch_episodes=args.batch_episodes,
        save_dir=save_dir,
    )


if __name__ == '__main__':
    main()

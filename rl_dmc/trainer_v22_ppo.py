# -*- coding: utf-8 -*-
"""
V22 BC→PPO训练器

核心改进（vs V21 REINFORCE+KL）:
1. PPO clip替代REINFORCE+KL — clip自带trust region，更稳定
2. 加入Value head + GAE — 降低方差
3. LR从1e-5提高到3e-4 — PPO标准学习率
4. 多epoch更新同一批数据 — 数据利用更高效
5. BC初始化actor，随机初始化critic
"""
import sys, os, time, logging, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, '/home/liurui/card-game-server')
sys.path.insert(0, '/home/liurui/rl_shengji_training')

from rl_shengji.env import ShengjiGame
from rl_dmc.obs_v12 import encode_obs_v12, get_legal_action_mask_108

logger = logging.getLogger('v22')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


class ActorCritic(nn.Module):
    """PPO Actor-Critic网络"""
    def __init__(self, obs_dim=378, act_dim=108, hidden=384):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.actor = nn.Linear(hidden, act_dim)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, obs, mask=None):
        h = self.shared(obs)
        logits = self.actor(h)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, -1e9)
        value = self.critic(h)
        return logits, value

    def get_action(self, obs, mask, deterministic=False):
        logits, value = self.forward(obs, mask)
        dist = torch.distributions.Categorical(logits=logits)
        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value.squeeze(-1)

    def evaluate(self, obs, mask, actions):
        logits, value = self.forward(obs, mask)
        dist = torch.distributions.Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value.squeeze(-1)


def card_type_idx_to_action_idx(ct_idx, actions):
    """card_type_idx → 实际action_id"""
    if ct_idx < len(actions):
        a = actions[ct_idx]
        return a[0] if isinstance(a, (tuple, list)) else a
    a = actions[0]
    return a[0] if isinstance(a, (tuple, list)) else a


def load_bc_actor(bc_path, model, device):
    """从BC模型加载actor权重到PPO的shared+actor层"""
    bc_state = torch.load(bc_path, map_location=device, weights_only=True)
    # BC模型: self.net = Sequential(Linear, LN, GELU, Linear, LN, GELU, Linear)
    # key格式: net.0.weight, net.0.bias, net.1.weight(LN), ..., net.6.weight, net.6.bias
    bc_net = bc_state.get('model', bc_state.get('network_state_dict', bc_state))
    
    # PPO: shared = Sequential(Linear, ReLU, Linear, ReLU)
    #       actor = Linear
    # 映射BC的3个Linear层到PPO的shared(2层)+actor(1层)
    bc_linear_layers = []
    for key in sorted(bc_net.keys()):
        if key.startswith('net.') and 'weight' in key and bc_net[key].dim() == 2:
            bc_linear_layers.append(key.replace('.weight', ''))
    
    mapping = {}
    if len(bc_linear_layers) >= 3:
        # shared.0 = net.0 (first Linear)
        mapping[f'{bc_linear_layers[0]}.weight'] = 'shared.0.weight'
        mapping[f'{bc_linear_layers[0]}.bias'] = 'shared.0.bias'
        # shared.2 = second Linear (skip LN+GELU)
        mapping[f'{bc_linear_layers[1]}.weight'] = 'shared.2.weight'
        mapping[f'{bc_linear_layers[1]}.bias'] = 'shared.2.bias'
        # actor = third Linear (output)
        mapping[f'{bc_linear_layers[2]}.weight'] = 'actor.weight'
        mapping[f'{bc_linear_layers[2]}.bias'] = 'actor.bias'
    
    new_state = {}
    for bc_key, ppo_key in mapping.items():
        if bc_key in bc_net:
            new_state[ppo_key] = bc_net[bc_key]
    
    # 加载匹配的key
    model_state = model.state_dict()
    loaded = 0
    for k, v in new_state.items():
        if k in model_state and v.shape == model_state[k].shape:
            model_state[k] = v
            loaded += 1
    model.load_state_dict(model_state)
    return loaded


class RolloutBuffer:
    def __init__(self):
        self.obs = []
        self.masks = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def push(self, obs, mask, action, log_prob, reward, value, done):
        self.obs.append(obs)
        self.masks.append(mask)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def __len__(self):
        return len(self.obs)

    def compute_returns(self, gamma=0.995, lam=0.95):
        """GAE计算"""
        advantages = []
        gae = 0
        values = self.values + [0]  # bootstrapped value for last step

        for t in reversed(range(len(self.rewards))):
            delta = self.rewards[t] + gamma * values[t + 1] * (1 - self.dones[t]) - values[t]
            gae = delta + gamma * lam * (1 - self.dones[t]) * gae
            advantages.insert(0, gae)

        advantages = np.array(advantages)
        returns = advantages + np.array(self.values[:len(self.rewards)])
        return advantages, returns


class V22PPOTrainer:
    def __init__(self, role='banker', bc_model_path='', lr=3e-4,
                 clip_eps=0.2, entropy_coef=0.01, value_coef=0.5,
                 ppo_epochs=4, device='cuda'):
        self.role = role
        self.is_banker_role = (role == 'banker')
        self.lr = lr
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.ppo_epochs = ppo_epochs
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # 网络
        self.model = ActorCritic(obs_dim=378, act_dim=108, hidden=384).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)

        # BC reference（用于计算匹配率，不参与训练）
        from rl_dmc.trainer_v21_bc import BCPolicy
        bc_dim = 384  # BC网络hidden dim
        self.bc_ref = BCPolicy(obs_dim=378, action_dim=108, hidden_dim=bc_dim).to(self.device)
        bc_state = torch.load(bc_model_path, map_location=self.device, weights_only=True)
        if 'model' in bc_state:
            self.bc_ref.load_state_dict(bc_state['model'])
        elif 'network_state_dict' in bc_state:
            self.bc_ref.load_state_dict(bc_state['network_state_dict'])
        else:
            self.bc_ref.load_state_dict(bc_state)
        self.bc_ref.eval()

        # 从BC初始化actor
        n_loaded = load_bc_actor(bc_model_path, self.model, self.device)
        logger.info(f"从BC加载actor: {bc_model_path}, loaded {n_loaded} layers, device={self.device}")

        self.score_weight = 50.0
        self.step_reward_scale = 0.05

    def _get_action(self, game, pid, bankers):
        """模型决策"""
        obs = encode_obs_v12(game, pid, bankers)
        mask = get_legal_action_mask_108(game, pid)
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        mask_t = torch.FloatTensor(mask).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action, log_prob, entropy, value = self.model.get_action(obs_t, mask_t)
        ct_idx = action.item()
        actions = game.get_legal_actions(pid)
        return card_type_idx_to_action_idx(ct_idx, actions), obs, mask, ct_idx, log_prob.item(), value.item()

    def _get_opponent_action(self, game, pid, bankers):
        """对手用规则AI"""
        from rl_dmc.trainer_v21_rl import get_rule_action_idx
        ct_idx, actions = get_rule_action_idx(game, pid, bankers)
        if not actions:
            return -1
        return card_type_idx_to_action_idx(ct_idx, actions)

    def collect_episode(self):
        """收集一局轨迹"""
        game = ShengjiGame()
        room = game.room
        bankers = list(room.bankers) if room.bankers else [0, 2]
        buf = RolloutBuffer()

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
                action_idx, obs, mask, ct_idx, log_prob, value = self._get_action(game, pid, bankers)
                buf.push(obs, mask, ct_idx, log_prob, self.step_reward_scale, value, False)
            else:
                action_idx = self._get_opponent_action(game, pid, bankers)

            game.step(action_idx)

        # 最终奖励
        payoffs = game.get_payoffs()
        score_now = getattr(room, 'score_now', 0)
        if self.is_banker_role:
            final_reward = -score_now / self.score_weight
        else:
            final_reward = score_now / self.score_weight
        if payoffs is not None:
            my_team = 0 if self.is_banker_role else 1
            win_bonus = 1.0 if payoffs[my_team] > 0 else -1.0
            final_reward += win_bonus

        if len(buf) > 0:
            buf.rewards[-1] = final_reward
            buf.dones[-1] = True

        return buf

    def ppo_update(self, buffer):
        """PPO更新"""
        advantages, returns = buffer.compute_returns()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        obs_t = torch.FloatTensor(np.array(buffer.obs)).to(self.device)
        mask_t = torch.FloatTensor(np.array(buffer.masks)).to(self.device)
        act_t = torch.LongTensor(buffer.actions).to(self.device)
        old_log_probs = torch.FloatTensor(buffer.log_probs).to(self.device)
        adv_t = torch.FloatTensor(advantages).to(self.device)
        ret_t = torch.FloatTensor(returns).to(self.device)

        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        total_kl = 0

        for _ in range(self.ppo_epochs):
            log_probs, entropy, values = self.model.evaluate(obs_t, mask_t, act_t)

            # PPO clip
            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_t
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            value_loss = ((values - ret_t) ** 2).mean()

            # KL approx
            kl = (old_log_probs - log_probs).mean()

            # Total loss
            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy.mean()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
            self.optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += entropy.mean().item()
            total_kl += kl.item()

        n = self.ppo_epochs
        return {
            'policy_loss': total_policy_loss / n,
            'value_loss': total_value_loss / n,
            'entropy': total_entropy / n,
            'kl': total_kl / n,
        }

    def evaluate(self, num_games=200):
        """评估胜率"""
        self.model.eval()
        wins = 0
        total_score = 0
        total_steps = 0
        normal_games = 0
        bc_matches = 0
        bc_total = 0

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
                    obs = encode_obs_v12(game, pid, bankers)
                    mask = get_legal_action_mask_108(game, pid)
                    obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                    mask_t = torch.FloatTensor(mask).unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        logits, _ = self.model(obs_t, mask_t)
                        ct_idx = logits.argmax(dim=-1).item()

                    # BC匹配
                    with torch.no_grad():
                        bc_logits = self.bc_ref(obs_t, mask_t)
                        bc_ct_idx = bc_logits.argmax(dim=-1).item()
                    bc_total += 1
                    if ct_idx == bc_ct_idx:
                        bc_matches += 1

                    action_idx = card_type_idx_to_action_idx(ct_idx, actions)
                else:
                    action_idx = self._get_opponent_action(game, pid, bankers)

                game.step(action_idx)

            payoffs = game.get_payoffs()
            score_now = getattr(room, 'score_now', 0)
            if payoffs is not None:
                my_team = 0 if self.is_banker_role else 1
                if payoffs[my_team] > 0:
                    wins += 1
                total_score += score_now if not self.is_banker_role else -score_now
                total_steps += sum(1 for _ in range(100))  # approximate
                normal_games += 1

        wr = wins / max(normal_games, 1) * 100
        avg_sc = total_score / max(normal_games, 1)
        bc_match = bc_matches / max(bc_total, 1) * 100
        baseline = 49.2 if self.is_banker_role else 50.8
        net = wr - baseline
        return wr, avg_sc, bc_match, net, normal_games

    def train(self, num_episodes=100000, eval_interval=5000, eval_games=200,
              batch_episodes=64, save_dir='rl_dmc/models_v22_ppo'):
        os.makedirs(save_dir, exist_ok=True)

        log_file = f'/tmp/v22_ppo_{self.role}.log'
        fh = logging.FileHandler(log_file, mode='w')
        fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(fh)

        logger.info(f"=== V22 BC→PPO ({self.role}) ===")
        logger.info(f"lr={self.lr}, clip={self.clip_eps}, entropy={self.entropy_coef}, "
                     f"ppo_epochs={self.ppo_epochs}, batch={batch_episodes}")

        best_wr = 0
        start_time = time.time()
        buffers = []

        for ep in range(1, num_episodes + 1):
            buf = self.collect_episode()
            buffers.append(buf)

            # 够batch再训练
            if len(buffers) >= batch_episodes:
                # 合并所有buffer
                combined = RolloutBuffer()
                for b in buffers:
                    combined.obs.extend(b.obs)
                    combined.masks.extend(b.masks)
                    combined.actions.extend(b.actions)
                    combined.log_probs.extend(b.log_probs)
                    combined.rewards.extend(b.rewards)
                    combined.values.extend(b.values)
                    combined.dones.extend(b.dones)
                metrics = self.ppo_update(combined)
                buffers = []
            else:
                metrics = {}

            # 评估
            if ep % eval_interval == 0:
                wr, avg_sc, bc_match, net, normal = self.evaluate(eval_games)
                elapsed = time.time() - start_time
                eps_per_s = ep / elapsed

                if wr > best_wr:
                    best_wr = wr
                    torch.save({
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'win_rate': wr,
                        'episode': ep,
                    }, os.path.join(save_dir, f'v22_{self.role}_best.pt'))

                logger.info(
                    f"Ep{ep} | {self.role}WR={wr:.1f}% (净提升={net:+.1f}%) | "
                    f"avg_sc={avg_sc:.1f} | BC匹配={bc_match:.1f}% | "
                    f"kl={metrics.get('kl', 0):.4f} | ent={metrics.get('entropy', 0):.4f} | "
                    f"v_loss={metrics.get('value_loss', 0):.4f} | "
                    f"lr={self.lr:.1e} | {eps_per_s:.1f}ep/s | best={best_wr:.1f}%"
                )

        # 最终500局评估
        logger.info("最终500局精确评估...")
        wr, avg_sc, bc_match, net, normal = self.evaluate(500)
        logger.info(
            f"最终500局 | {self.role}WR={wr:.1f}% (净提升={net:+.1f}%) | "
            f"avg_sc={avg_sc:.1f} | BC匹配={bc_match:.1f}% | best={best_wr:.1f}%"
        )
        elapsed = time.time() - start_time
        logger.info(f"训练完成: {num_episodes}ep, {elapsed:.0f}s, best={best_wr:.1f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', type=str, required=True)
    parser.add_argument('--bc_model', type=str,
                        default='rl_dmc/models_v21_bc/bc_{role}_best.pt')
    parser.add_argument('--num_episodes', type=int, default=100000)
    parser.add_argument('--eval_interval', type=int, default=5000)
    parser.add_argument('--eval_games', type=int, default=200)
    parser.add_argument('--batch_episodes', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--clip_eps', type=float, default=0.2)
    parser.add_argument('--entropy_coef', type=float, default=0.01)
    parser.add_argument('--value_coef', type=float, default=0.5)
    parser.add_argument('--ppo_epochs', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    bc_path = args.bc_model.format(role=args.role)
    trainer = V22PPOTrainer(
        role=args.role, bc_model_path=bc_path,
        lr=args.lr, clip_eps=args.clip_eps,
        entropy_coef=args.entropy_coef, value_coef=args.value_coef,
        ppo_epochs=args.ppo_epochs, device=args.device,
    )
    trainer.train(
        num_episodes=args.num_episodes,
        eval_interval=args.eval_interval,
        eval_games=args.eval_games,
        batch_episodes=args.batch_episodes,
    )

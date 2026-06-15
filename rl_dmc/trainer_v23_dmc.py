# -*- coding: utf-8 -*-
"""
V23 BC-Initialized DouZero DMC训练器

核心改进（vs V21 REINFORCE + V22 PPO）:
- 算法: DouZero DMC (Deep Monte Carlo) — V(s,a) value-based
- 网络: obs_encoder(从BC加载) + [features|action_encoding] → value_MLP → V(s,a)
- 训练: 全episode MC return作为target, MSE loss
- 推理: 遍历合法动作, argmax V(s,a)

参考: DouZero (kwai/DouZero, ICML 2021)
- 斗地主SOTA算法
- V(s,a)架构自然处理变长动作空间
- 纯MC return, 无需reward shaping/GAE/KL
- ε-greedy探索(ε=0.01)
- max_grad_norm=40, lr=1e-4
"""
import sys, os, time, logging, argparse, random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import multiprocessing as mp

sys.path.insert(0, '/home/liurui/card-game-server')
sys.path.insert(0, '/home/liurui/rl_shengji_training')

from rl_shengji.env import ShengjiGame
from rl_dmc.obs_v13 import encode_obs_v13, get_legal_action_mask_108
from rl_dmc.trainer_v21_rl import get_rule_action_idx

logger = logging.getLogger('v23')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


# === Card Type → 108维牌编码 ===
def card_type_to_onehot(ct_idx, actions):
    """将card_type_idx转为108维one-hot（哪些牌在出牌中）
    
    升级2副牌=108张, 每张牌有唯一ID(0-107)
    action格式: (action_id, card_ids, card_onehot)
    """
    if ct_idx < len(actions):
        a = actions[ct_idx]
        if isinstance(a, (tuple, list)) and len(a) >= 3:
            return a[2]  # card_onehot (108维)
    # fallback: zeros
    return np.zeros(108, dtype=np.float32)


def card_type_idx_to_action_id(ct_idx, actions):
    """card_type_idx → 实际action_id"""
    if ct_idx < len(actions):
        a = actions[ct_idx]
        return a[0] if isinstance(a, (tuple, list)) else a
    a = actions[0]
    return a[0] if isinstance(a, (tuple, list)) else a


# === DMC Value网络 ===
class DMCValueNet(nn.Module):
    """DouZero-style V(s,a)网络
    
    obs → obs_encoder(224→384→384) → features
    [features | action_encoding(108)] → value_mlp(492→512→512→1) → V(s,a)
    """
    def __init__(self, obs_dim=224, act_dim=108, encoder_dim=384, hidden_dim=512):
        super().__init__()
        # Obs encoder (从BC加载)
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, encoder_dim),
            nn.ReLU(),
            nn.Linear(encoder_dim, encoder_dim),
            nn.ReLU(),
        )
        # Value head: [encoder_features | action_encoding] → value
        self.value_mlp = nn.Sequential(
            nn.Linear(encoder_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
    
    def encode_obs(self, obs):
        """提取obs特征"""
        return self.obs_encoder(obs)
    
    def forward(self, obs, action_encoding):
        """计算V(s,a)"""
        features = self.obs_encoder(obs)
        x = torch.cat([features, action_encoding], dim=-1)
        return self.value_mlp(x)
    
    def forward_with_features(self, features, action_encoding):
        """用预计算features计算V(s,a)"""
        x = torch.cat([features, action_encoding], dim=-1)
        return self.value_mlp(x)
    
    def get_best_action(self, obs, legal_action_encodings, legal_ct_indices):
        """选择V(s,a)最大的合法动作"""
        if not legal_ct_indices:
            return 0
        
        features = self.encode_obs(obs)  # (1, 384)
        # 批量计算所有合法动作的V值
        n_legal = len(legal_ct_indices)
        features_expanded = features.expand(n_legal, -1)  # (n_legal, 384)
        action_encs = torch.FloatTensor(np.array(legal_action_encodings)).to(obs.device)  # (n_legal, 108)
        
        with torch.no_grad():
            values = self.forward_with_features(features_expanded, action_encs)  # (n_legal, 1)
        
        best_idx = values.argmax(dim=0).item()
        return legal_ct_indices[best_idx]


def load_bc_encoder(bc_path, model, device):
    """从BC模型加载obs_encoder权重
    
    BC: net = Sequential(Linear(224,384), LN, GELU, Linear(384,384), LN, GELU, Linear(384,108))
    DMC: obs_encoder = Sequential(Linear(224,384), ReLU, Linear(384,384), ReLU)
    
    只加载3个Linear层（跳过LN和GELU）
    """
    bc_state = torch.load(bc_path, map_location=device, weights_only=True)
    bc_model = bc_state.get('model', bc_state.get('network_state_dict', bc_state))
    
    # 找BC的Linear层
    bc_linear = []
    for key in sorted(bc_model.keys()):
        if key.startswith('net.') and 'weight' in key and bc_model[key].ndim == 2:
            bc_linear.append(key.replace('.weight', ''))
    
    # 映射到obs_encoder
    encoder_linear = ['obs_encoder.0', 'obs_encoder.2']  # 两个Linear层
    
    new_state = model.state_dict()
    loaded = 0
    for i, bc_key_base in enumerate(bc_linear[:2]):  # 只取前2个Linear
        ppo_key_base = encoder_linear[i]
        for suffix in ['.weight', '.bias']:
            bc_key = bc_key_base + suffix
            ppo_key = ppo_key_base + suffix
            if bc_key in bc_model and ppo_key in new_state:
                if bc_model[bc_key].shape == new_state[ppo_key].shape:
                    new_state[ppo_key] = bc_model[bc_key]
                    loaded += 1
    
    model.load_state_dict(new_state)
    return loaded


# === Replay Buffer ===
class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.capacity = capacity
        self.obs = np.zeros((capacity, 224), dtype=np.float32)
        self.act_enc = np.zeros((capacity, 108), dtype=np.float32)
        self.returns = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.ptr = 0
    
    def push_batch(self, obs_list, act_enc_list, returns_list):
        n = len(obs_list)
        for i in range(n):
            idx = (self.ptr + i) % self.capacity
            self.obs[idx] = obs_list[i]
            self.act_enc[idx] = act_enc_list[i]
            self.returns[idx] = returns_list[i]
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)
    
    def sample(self, batch_size):
        indices = np.random.randint(0, self.size, size=min(batch_size, self.size))
        return (
            torch.FloatTensor(self.obs[indices]),
            torch.FloatTensor(self.act_enc[indices]),
            torch.FloatTensor(self.returns[indices]).unsqueeze(1),
        )


# === V23 DMC Trainer ===
class V23DMCTrainer:
    def __init__(self, role='banker', bc_model_path='', lr=1e-4,
                 epsilon=0.01, max_grad_norm=40, device='cuda'):
        self.role = role
        self.is_banker_role = (role == 'banker')
        self.bc_model_path = bc_model_path
        self.obs_dim = 224
        self.lr = lr
        self.epsilon = epsilon
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 网络
        self.model = DMCValueNet(obs_dim=224, act_dim=108, encoder_dim=384, hidden_dim=512).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)
        
        # BC reference（计算匹配率）
        from rl_dmc.train_bc_v13 import BCPolicyV13
        self.bc_ref = BCPolicyV13(obs_dim=224, action_dim=108, hidden_dim=384).to(self.device)
        bc_state = torch.load(bc_model_path, map_location=self.device, weights_only=True)
        if 'model' in bc_state:
            self.bc_ref.load_state_dict(bc_state['model'])
        elif 'network_state_dict' in bc_state:
            self.bc_ref.load_state_dict(bc_state['network_state_dict'])
        else:
            self.bc_ref.load_state_dict(bc_state)
        self.bc_ref.eval()
        
        # 从BC初始化encoder
        n_loaded = load_bc_encoder(bc_model_path, self.model, self.device)
        logger.info(f"从BC加载encoder: {bc_model_path}, loaded {n_loaded} layers, device={self.device}")
        
        # Buffer
        self.buffer = ReplayBuffer(capacity=50000)
    
    def _get_dmc_action(self, game, pid, bankers, training=True):
        """DMC选动作: ε-greedy + V(s,a) argmax"""
        obs = encode_obs_v13(game, pid, bankers)
        mask = get_legal_action_mask_108(game, pid)
        actions = game.get_legal_actions(pid)
        
        if not actions:
            return -1, obs, None, None
        
        # ε-greedy
        if training and random.random() < self.epsilon:
            ct_idx = random.randint(0, len(actions) - 1)
        else:
            # 收集所有合法动作的编码
            legal_ct_indices = list(range(len(actions)))
            legal_encodings = [card_type_to_onehot(i, actions) for i in legal_ct_indices]
            
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            ct_idx = self.model.get_best_action(obs_t, legal_encodings, legal_ct_indices)
        
        act_enc = card_type_to_onehot(ct_idx, actions)
        return ct_idx, obs, act_enc, actions
    
    def _get_opponent_action(self, game, pid, bankers):
        """对手用规则AI"""
        ct_idx, actions = get_rule_action_idx(game, pid, bankers)
        if not actions:
            return -1
        return card_type_idx_to_action_id(ct_idx, actions)
    
    def collect_episode(self, training=True):
        """收集一局轨迹"""
        game = ShengjiGame()
        room = game.room
        bankers = list(room.bankers) if room.bankers else [0, 2]
        
        my_obs = []
        my_act_enc = []
        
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
                ct_idx, obs, act_enc, actions_list = self._get_dmc_action(game, pid, bankers, training)
                if ct_idx < 0:
                    break
                my_obs.append(obs)
                my_act_enc.append(act_enc)
                action_id = card_type_idx_to_action_id(ct_idx, actions_list if actions_list else actions)
            else:
                action_id = self._get_opponent_action(game, pid, bankers)
            
            if action_id < 0:
                break
            game.step(action_id)
        
        # 计算episode return
        payoffs = game.get_payoffs()
        my_team = 0 if self.is_banker_role else 1
        if payoffs is not None:
            episode_return = 1.0 if payoffs[my_team] > 0 else -1.0
        else:
            # fallback: 用score判断
            score_now = getattr(room, 'score_now', 0)
            if self.is_banker_role:
                episode_return = -1.0 if score_now > 0 else 1.0
            else:
                episode_return = 1.0 if score_now > 0 else -1.0
        
        return my_obs, my_act_enc, episode_return
    
    def train_step(self, batch_size=512):
        """从buffer采样训练"""
        if self.buffer.size < batch_size:
            return {}
        
        obs, act_enc, returns = self.buffer.sample(batch_size)
        obs = obs.to(self.device)
        act_enc = act_enc.to(self.device)
        returns = returns.to(self.device)
        
        # V(s,a)
        values = self.model(obs, act_enc)
        
        # MSE loss
        loss = ((values - returns) ** 2).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()
        
        return {
            'loss': loss.item(),
            'value_mean': values.mean().item(),
            'return_mean': returns.mean().item(),
            'grad_norm': grad_norm.item(),
        }
    
    def evaluate(self, num_games=200):
        """评估胜率"""
        self.model.eval()
        wins = 0
        total_score = 0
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
                    obs = encode_obs_v13(game, pid, bankers)
                    mask = get_legal_action_mask_108(game, pid)
                    
                    # DMC选动作
                    legal_ct_indices = list(range(len(actions)))
                    legal_encodings = [card_type_to_onehot(i, actions) for i in legal_ct_indices]
                    obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                    ct_idx = self.model.get_best_action(obs_t, legal_encodings, legal_ct_indices)
                    
                    # BC匹配
                    with torch.no_grad():
                        obs_t2 = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                        mask_t = torch.FloatTensor(mask).unsqueeze(0).to(self.device)
                        bc_logits = self.bc_ref(obs_t2)
                        bc_logits = bc_logits.masked_fill(mask_t < 0.5, -1e9)
                        bc_ct_idx = bc_logits.argmax(dim=-1).item()
                    bc_total += 1
                    if ct_idx == bc_ct_idx:
                        bc_matches += 1
                    
                    action_id = card_type_idx_to_action_id(ct_idx, actions)
                else:
                    action_id = self._get_opponent_action(game, pid, bankers)
                
                if action_id < 0:
                    break
                game.step(action_id)
            
            payoffs = game.get_payoffs()
            score_now = getattr(room, 'score_now', 0)
            if payoffs is not None:
                my_team = 0 if self.is_banker_role else 1
                if payoffs[my_team] > 0:
                    wins += 1
                total_score += score_now if not self.is_banker_role else -score_now
                normal_games += 1
        
        self.model.train()
        wr = wins / max(normal_games, 1) * 100
        avg_sc = total_score / max(normal_games, 1)
        bc_match = bc_matches / max(bc_total, 1) * 100
        baseline = 49.2 if self.is_banker_role else 50.8
        net = wr - baseline
        return wr, avg_sc, bc_match, net, normal_games
    
    def train(self, num_episodes=100000, eval_interval=5000, eval_games=200,
              batch_size=512, train_per_collect=10, save_dir='rl_dmc/models_v23_dmc'):
        os.makedirs(save_dir, exist_ok=True)
        
        log_file = f'/tmp/v23_dmc_{self.role}.log'
        fh = logging.FileHandler(log_file, mode='w')
        fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(fh)
        
        # 也输出到stdout（实时可见）
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
        logger.addHandler(sh)
        
        logger.info(f"=== V23 BC→DMC ({self.role}) ===")
        logger.info(f"lr={self.lr}, ε={self.epsilon}, max_grad_norm={self.max_grad_norm}, "
                     f"batch={batch_size}, train_per_collect={train_per_collect}")
        
        best_wr = 0
        start_time = time.time()
        
        for ep in range(1, num_episodes + 1):
            # 收集
            obs_list, act_enc_list, ep_return = self.collect_episode(training=True)
            
            # 存入buffer
            if obs_list:
                returns_list = [ep_return] * len(obs_list)  # MC return: 所有步用同一return
                self.buffer.push_batch(obs_list, act_enc_list, returns_list)
            
            # 训练
            metrics = {}
            if self.buffer.size >= batch_size:
                for _ in range(train_per_collect):
                    metrics = self.train_step(batch_size)
            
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
                    }, os.path.join(save_dir, f'v23_{self.role}_best.pt'))
                
                logger.info(
                    f"Ep{ep} | {self.role}WR={wr:.1f}% (净提升={net:+.1f}%) | "
                    f"avg_sc={avg_sc:.1f} | BC匹配={bc_match:.1f}% | "
                    f"loss={metrics.get('loss', 0):.4f} | "
                    f"V_mean={metrics.get('value_mean', 0):.3f} | "
                    f"R_mean={metrics.get('return_mean', 0):.3f} | "
                    f"grad={metrics.get('grad_norm', 0):.1f} | "
                    f"buf={self.buffer.size} | "
                    f"{eps_per_s:.1f}ep/s | best={best_wr:.1f}%"
                )
                # 强制flush所有handler + print到stdout
                print(f"Ep{ep} | {self.role}WR={wr:.1f}% (净提升={net:+.1f}%) | "
                      f"avg_sc={avg_sc:.1f} | BC匹配={bc_match:.1f}% | "
                      f"loss={metrics.get('loss', 0):.4f} | "
                      f"V_mean={metrics.get('value_mean', 0):.3f} | "
                      f"R_mean={metrics.get('return_mean', 0):.3f} | "
                      f"grad={metrics.get('grad_norm', 0):.1f} | "
                      f"buf={self.buffer.size} | "
                      f"{eps_per_s:.1f}ep/s | best={best_wr:.1f}%", flush=True)
                for h in logger.handlers:
                    h.flush()
        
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
                        default='rl_dmc/models_v13_bc/bc_{role}_best.pt')
    parser.add_argument('--num_episodes', type=int, default=100000)
    parser.add_argument('--eval_interval', type=int, default=5000)
    parser.add_argument('--eval_games', type=int, default=500)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--train_per_collect', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epsilon', type=float, default=0.01)
    parser.add_argument('--max_grad_norm', type=float, default=40)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    bc_path = args.bc_model.format(role=args.role)
    trainer = V23DMCTrainer(
        role=args.role, bc_model_path=bc_path,
        lr=args.lr, epsilon=args.epsilon,
        max_grad_norm=args.max_grad_norm, device=args.device,
    )
    trainer.train(
        num_episodes=args.num_episodes,
        eval_interval=args.eval_interval,
        eval_games=args.eval_games,
        batch_size=args.batch_size,
        train_per_collect=args.train_per_collect,
    )

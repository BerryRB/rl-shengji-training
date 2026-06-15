"""V26 PPO + BC KL正则化
关键改进:
1. PPO clip防止策略大幅偏移
2. GAE(λ=0.95)降低方差，区分墩内关键动作
3. BC KL正则化防止策略偏离BC太远
4. 更大batch(2048步) + 更低lr(3e-5) + 更低ε(0.05)
5. 持续vs规则AI，不切self-play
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
import torch.nn.functional as F
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, '/home/liurui/card-game-server')

from rl_shengji.env import ShengjiGame
from rl_dmc.obs_v13 import encode_obs_v13, get_legal_action_mask_108
from rl_dmc.train_bc_v13 import BCPolicyV13
from rl_dmc.trainer_v21_rl import get_rule_action_idx

logger = logging.getLogger('v26_ppo')
logger.setLevel(logging.INFO)

OBS_DIM = 224
ACT_DIM = 108


class ActorCritic(nn.Module):
    """Actor-Critic网络，共享encoder"""
    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden_dim=384):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.actor_head = nn.Linear(hidden_dim, act_dim)
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
    
    def forward(self, obs):
        features = self.encoder(obs)
        logits = self.actor_head(features)
        value = self.critic_head(features)
        return logits, value
    
    def get_action(self, obs, legal_mask, epsilon=0.0):
        """采样动作，返回 (ct_idx, log_prob, value, entropy)"""
        logits, value = self.forward(obs)
        logits = logits.masked_fill(legal_mask < 0.5, -1e9)
        
        if random.random() < epsilon:
            legal_indices = legal_mask.nonzero(as_tuple=True)[-1]
            if len(legal_indices) == 0:
                legal_indices = torch.tensor([0], device=obs.device)
            idx = random.randint(0, len(legal_indices) - 1)
            ct_idx = legal_indices[idx].item()
            probs = F.softmax(logits, dim=-1)
            log_prob = torch.log(probs[0, ct_idx] + 1e-10)
        else:
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            ct_idx_tensor = dist.sample()
            ct_idx = ct_idx_tensor.item()
            log_prob = dist.log_prob(ct_idx_tensor)
        
        return ct_idx, log_prob, value
    
    def get_best_action(self, obs, legal_mask):
        logits, _ = self.forward(obs)
        logits = logits.masked_fill(legal_mask < 0.5, -1e9)
        return logits.argmax(dim=-1).item()
    
    def evaluate_actions(self, obs, legal_mask, actions):
        """批量评估动作，返回 (log_prob, value, entropy)"""
        logits, values = self.forward(obs)
        logits = logits.masked_fill(legal_mask < 0.5, -1e9)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, values.squeeze(-1), entropy


def load_bc_weights(bc_path, model, device):
    """用BC权重初始化Actor-Critic"""
    if not os.path.exists(bc_path):
        logger.warning(f"BC模型不存在: {bc_path}")
        return 0
    ckpt = torch.load(bc_path, map_location=device, weights_only=False)
    bc_state = ckpt.get('model', ckpt.get('model_state_dict', ckpt.get('network_state_dict', ckpt)))
    
    bc_to_ac = {
        'net.0': 'encoder.0',
        'net.1': 'encoder.1',
        'net.2': 'encoder.2',
        'net.3': 'encoder.3',
        'net.5': 'actor_head',
    }
    
    mapping = {}
    ac_state = model.state_dict()
    mapped = 0
    for bc_key, bc_val in bc_state.items():
        parts = bc_key.rsplit('.', 1)
        layer_name = parts[0]
        param_type = parts[1]
        if layer_name in bc_to_ac:
            ac_key = f"{bc_to_ac[layer_name]}.{param_type}"
            if ac_key in ac_state and bc_val.shape == ac_state[ac_key].shape:
                mapping[ac_key] = bc_val
                mapped += 1
    
    if mapping:
        ac_state.update(mapping)
        model.load_state_dict(ac_state)
    logger.info(f"BC→AC初始化: 映射{mapped}个参数层")
    return mapped


class RolloutStorage:
    """PPO rollout存储"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.obs = []
        self.legal_masks = []
        self.actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.dones = []      # 墩结束标记
        self.is_banker = []
    
    def push(self, obs, legal_mask, action, log_prob, value, reward, done, is_banker):
        self.obs.append(obs)
        self.legal_masks.append(legal_mask)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)
        self.is_banker.append(is_banker)
    
    def __len__(self):
        return len(self.obs)
    
    def compute_gae(self, next_value, gamma=0.99, lam=0.95):
        """计算GAE优势"""
        rewards = self.rewards
        values = self.values + [next_value]
        dones = self.dones
        
        advantages = []
        gae = 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values[t + 1] * (1.0 - dones[t]) - values[t]
            gae = delta + gamma * lam * (1.0 - dones[t]) * gae
            advantages.insert(0, gae)
        
        returns = [a + v for a, v in zip(advantages, self.values)]
        return advantages, returns


class V26PPOTrainer:
    """V26 PPO + BC KL Trainer"""
    
    def __init__(self, lr=3e-5, epsilon=0.05, gamma=0.99, lam=0.95,
                 clip_ratio=0.2, value_coef=0.5, entropy_coef=0.01,
                 bc_kl_coef=0.5, bc_kl_decay=0.5, bc_kl_decay_interval=20000,
                 ppo_epochs=4, mini_batch_size=256,
                 max_grad_norm=0.5, device='cuda'):
        self.lr = lr
        self.epsilon = epsilon
        self.gamma = gamma
        self.lam = lam
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.bc_kl_coef = bc_kl_coef
        self.bc_kl_decay = bc_kl_decay
        self.bc_kl_decay_interval = bc_kl_decay_interval
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        self.max_grad_norm = max_grad_norm
        self.device = device
        
        self.banker_model = None
        self.idle_model = None
        self.banker_optimizer = None
        self.idle_optimizer = None
        self.bc_banker_ref = None
        self.bc_idle_ref = None
    
    def _init_models(self):
        self.banker_model = ActorCritic().to(self.device)
        self.idle_model = ActorCritic().to(self.device)
        
        bc_banker_path = 'rl_dmc/models_v13_bc/bc_banker_best.pt'
        bc_idle_path = 'rl_dmc/models_v13_bc/bc_xianjia_best.pt'
        load_bc_weights(bc_banker_path, self.banker_model, self.device)
        load_bc_weights(bc_idle_path, self.idle_model, self.device)
        
        self.banker_optimizer = torch.optim.Adam(self.banker_model.parameters(), lr=self.lr)
        self.idle_optimizer = torch.optim.Adam(self.idle_model.parameters(), lr=self.lr)
        
        # BC参考模型（固定不动，用于KL正则）
        try:
            self.bc_banker_ref = BCPolicyV13().to(self.device)
            ckpt = torch.load(bc_banker_path, map_location=self.device, weights_only=False)
            self.bc_banker_ref.load_state_dict(ckpt.get('model', ckpt.get('model_state_dict', ckpt)))
            self.bc_banker_ref.eval()
            for p in self.bc_banker_ref.parameters():
                p.requires_grad = False
            
            self.bc_idle_ref = BCPolicyV13().to(self.device)
            ckpt = torch.load(bc_idle_path, map_location=self.device, weights_only=False)
            self.bc_idle_ref.load_state_dict(ckpt.get('model', ckpt.get('model_state_dict', ckpt)))
            self.bc_idle_ref.eval()
            for p in self.bc_idle_ref.parameters():
                p.requires_grad = False
            
            logger.info("BC参考模型加载完成（KL正则用）")
        except Exception as e:
            logger.warning(f"BC参考模型加载失败: {e}")
        
        logger.info(f"模型初始化完成: device={self.device}")
    
    def _ct_idx_to_action_id(self, ct_idx, legal_actions):
        from rl_dmc.obs_v13 import _IDX2CT
        ct_name = _IDX2CT.get(ct_idx)
        if ct_name is None:
            return -1
        for i, action in enumerate(legal_actions):
            if isinstance(action, tuple) and len(action) >= 2:
                if action[1] == ct_name:
                    return action[0]
            elif isinstance(action, (int, float)) and i == ct_idx:
                return int(action)
        return -1
    
    def _play_one_game_collect(self, model, is_banker_role, bc_ref=None):
        """收集一局数据，DMC只扮演一个角色，对手用规则AI"""
        game = ShengjiGame()
        room = game.room
        bankers = list(room.bankers) if room.bankers else [0, 2]
        
        storage = RolloutStorage()
        trick_idx = 0
        steps_in_trick = 0
        step_rewards = []  # [(trick_idx, is_banker, storage_index)]
        
        while not game.is_over():
            pid = game.get_current_player()
            if pid < 0:
                break
            actions = game.get_legal_actions(pid)
            if not actions:
                break
            
            is_b = pid in bankers
            is_mine = (is_b == is_banker_role)
            
            if is_mine:
                model.train()
                obs = encode_obs_v13(game, pid, bankers)
                legal_mask = get_legal_action_mask_108(game, pid)
                obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                mask_t = torch.FloatTensor(legal_mask).unsqueeze(0).to(self.device)
                
                ct_idx, log_prob, value = model.get_action(obs_t, mask_t, self.epsilon)
                
                action_id = self._ct_idx_to_action_id(ct_idx, actions)
                if action_id < 0:
                    action_id = actions[0][0] if isinstance(actions[0], tuple) else actions[0]
                
                # 先存0 reward，墩结束时回填
                storage.push(obs, legal_mask, ct_idx, log_prob.item(), 
                            value.item(), 0.0, False, is_b)
                step_rewards.append((trick_idx, is_b, len(storage) - 1))
            else:
                ct_idx_r, actions_r = get_rule_action_idx(game, pid, bankers)
                if actions_r and 0 <= ct_idx_r < len(actions_r):
                    item = actions_r[ct_idx_r]
                    action_id = item[0] if isinstance(item, tuple) else item
                elif actions:
                    action_id = actions[0][0] if isinstance(actions[0], tuple) else actions[0]
                else:
                    break
            
            game.step(action_id)
            steps_in_trick += 1
            
            if steps_in_trick == 4:
                winner = room.last_epoch_winner
                if winner >= 0:
                    winner_is_banker = winner in bankers
                    trick_reward_b = 1.0 if winner_is_banker else -1.0
                    trick_reward_i = -1.0 if winner_is_banker else 1.0
                else:
                    trick_reward_b = 0.0
                    trick_reward_i = 0.0
                
                for t_idx, is_b, s_idx in step_rewards:
                    if t_idx == trick_idx:
                        storage.rewards[s_idx] = trick_reward_b if is_b else trick_reward_i
                        storage.dones[s_idx] = True
                
                trick_idx += 1
                steps_in_trick = 0
                step_rewards = [x for x in step_rewards if x[0] > trick_idx - 1]
        
        return storage
    
    def ppo_update(self, model, optimizer, storage, bc_ref, bc_kl_coef):
        """PPO更新一个模型"""
        if len(storage) < 4:
            return None
        
        # 计算GAE
        with torch.no_grad():
            last_obs = torch.FloatTensor(storage.obs[-1]).unsqueeze(0).to(self.device)
            last_mask = torch.FloatTensor(storage.legal_masks[-1]).unsqueeze(0).to(self.device)
            _, next_value = model(last_obs)
            next_value = next_value.item()
        
        advantages, returns = storage.compute_gae(next_value, self.gamma, self.lam)
        
        # 转tensor
        obs_t = torch.FloatTensor(np.array(storage.obs)).to(self.device)
        masks_t = torch.FloatTensor(np.array(storage.legal_masks)).to(self.device)
        actions_t = torch.LongTensor(storage.actions).to(self.device)
        old_log_probs = torch.FloatTensor(storage.log_probs).to(self.device)
        advantages_t = torch.FloatTensor(advantages).to(self.device)
        returns_t = torch.FloatTensor(returns).to(self.device)
        
        # 标准化优势
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)
        
        total_metrics = {
            'policy_loss': 0, 'value_loss': 0, 'entropy': 0,
            'kl_bc': 0, 'approx_kl': 0, 'clip_frac': 0, 'n_updates': 0
        }
        
        for epoch in range(self.ppo_epochs):
            # 随机打乱
            indices = torch.randperm(len(storage))
            
            for start in range(0, len(storage), self.mini_batch_size):
                end = min(start + self.mini_batch_size, len(storage))
                mb_idx = indices[start:end]
                
                mb_obs = obs_t[mb_idx]
                mb_masks = masks_t[mb_idx]
                mb_actions = actions_t[mb_idx]
                mb_old_log_probs = old_log_probs[mb_idx]
                mb_advantages = advantages_t[mb_idx]
                mb_returns = returns_t[mb_idx]
                
                # Forward
                new_log_probs, values, entropy = model.evaluate_actions(mb_obs, mb_masks, mb_actions)
                
                # PPO clip
                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = F.mse_loss(values, mb_returns)
                
                # Entropy
                entropy_loss = -entropy.mean()
                
                # BC KL正则
                kl_bc_loss = torch.tensor(0.0, device=self.device)
                if bc_ref is not None:
                    with torch.no_grad():
                        bc_logits = bc_ref(mb_obs)
                        bc_logits = bc_logits.masked_fill(mb_masks < 0.5, -1e9)
                        bc_log_probs = F.log_softmax(bc_logits, dim=-1)
                    
                    new_logits = model(mb_obs)[0]
                    new_logits_masked = new_logits.masked_fill(mb_masks < 0.5, -1e9)
                    new_log_probs_full = F.log_softmax(new_logits_masked, dim=-1)
                    new_probs_full = F.softmax(new_logits_masked, dim=-1)
                    
                    # KL(new || bc)
                    kl_bc_loss = (new_probs_full * (new_log_probs_full - bc_log_probs)).sum(dim=-1).mean()
                
                # Total loss
                loss = (policy_loss + self.value_coef * value_loss 
                        + self.entropy_coef * entropy_loss
                        + bc_kl_coef * kl_bc_loss)
                
                optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
                optimizer.step()
                
                # 统计
                with torch.no_grad():
                    clip_frac = ((ratio - 1.0).abs() > self.clip_ratio).float().mean()
                    approx_kl = (new_log_probs - mb_old_log_probs).mean().exp() - 1.0
                
                total_metrics['policy_loss'] += policy_loss.item()
                total_metrics['value_loss'] += value_loss.item()
                total_metrics['entropy'] += entropy.mean().item()
                total_metrics['kl_bc'] += kl_bc_loss.item()
                total_metrics['approx_kl'] += approx_kl.item()
                total_metrics['clip_frac'] += clip_frac.item()
                total_metrics['n_updates'] += 1
        
        # 平均
        n = max(total_metrics['n_updates'], 1)
        for k in total_metrics:
            if k != 'n_updates':
                total_metrics[k] /= n
        
        return total_metrics
    
    def evaluate(self, model, role, n_games=500):
        """评估单个模型vs规则AI"""
        model.eval()
        is_banker = (role == 'banker')
        
        wins = 0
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
                    legal_mask = get_legal_action_mask_108(game, pid)
                    obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                    mask_t = torch.FloatTensor(legal_mask).unsqueeze(0).to(self.device)
                    
                    with torch.no_grad():
                        ct_idx = model.get_best_action(obs_t, mask_t)
                    
                    if bc_ref is not None:
                        with torch.no_grad():
                            bc_logits = bc_ref(obs_t)
                            bc_logits = bc_logits.masked_fill(mask_t < 0.5, -1e9)
                            bc_ct_idx = bc_logits.argmax(dim=-1).item()
                        bc_total += 1
                        if ct_idx == bc_ct_idx:
                            bc_matches += 1
                    
                    action_id = self._ct_idx_to_action_id(ct_idx, actions)
                    if action_id < 0:
                        action_id = actions[0][0] if isinstance(actions[0], tuple) else actions[0]
                else:
                    ct_idx_r, actions_r = get_rule_action_idx(game, pid, bankers)
                    if actions_r and 0 <= ct_idx_r < len(actions_r):
                        item = actions_r[ct_idx_r]
                        action_id = item[0] if isinstance(item, tuple) else item
                    elif actions:
                        action_id = actions[0][0] if isinstance(actions[0], tuple) else actions[0]
                    else:
                        break
                
                game.step(action_id)
            
            payoffs = game.get_payoffs()
            if payoffs is not None:
                my_team = 0 if is_banker else 1
                if payoffs[my_team] > 0:
                    wins += 1
                normal_games += 1
        
        model.train()
        wr = wins / max(normal_games, 1) * 100
        bc_match = bc_matches / max(bc_total, 1) * 100
        baseline = 49.2 if is_banker else 50.8
        net = wr - baseline
        return wr, bc_match, net, normal_games
    
    def train(self, num_episodes=100000, eval_interval=5000, eval_games=500,
              collect_steps=2048, save_dir='rl_dmc/models_v26_ppo',
              resume_dir=None):
        os.makedirs(save_dir, exist_ok=True)
        
        log_file = '/tmp/v26_ppo.log'
        mode = 'a' if resume_dir else 'w'
        fh = logging.FileHandler(log_file, mode=mode)
        fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(fh)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
        logger.addHandler(sh)
        
        # 初始化模型
        self._init_models()
        
        # 从checkpoint恢复
        if resume_dir:
            logger.info(f"=== 从checkpoint恢复: {resume_dir} ===")
            b_ckpt = torch.load(os.path.join(resume_dir, 'v26_banker_best.pt'),
                                map_location=self.device, weights_only=False)
            self.banker_model.load_state_dict(b_ckpt['model_state_dict'])
            i_ckpt = torch.load(os.path.join(resume_dir, 'v26_idle_best.pt'),
                                map_location=self.device, weights_only=False)
            self.idle_model.load_state_dict(i_ckpt['model_state_dict'])
            self.banker_optimizer = torch.optim.Adam(self.banker_model.parameters(), lr=self.lr)
            self.idle_optimizer = torch.optim.Adam(self.idle_model.parameters(), lr=self.lr)
            logger.info(f"  庄家: WR={b_ckpt.get('win_rate', '?')}, 闲家: WR={i_ckpt.get('win_rate', '?')}")
        
        # 初始评估
        logger.info("=== 初始评估 ===")
        b_wr0, b_bc0, b_net0, _ = self.evaluate(self.banker_model, 'banker', 200)
        i_wr0, i_bc0, i_net0, _ = self.evaluate(self.idle_model, 'idle', 200)
        logger.info(f"初始: 庄家WR={b_wr0:.1f}% BC={b_bc0:.1f}% | 闲家WR={i_wr0:.1f}% BC={i_bc0:.1f}%")
        
        logger.info("=== V26 PPO + BC KL正则化 ===")
        logger.info(f"lr={self.lr}, ε={self.epsilon}, γ={self.gamma}, λ={self.lam}")
        logger.info(f"clip={self.clip_ratio}, ppo_epochs={self.ppo_epochs}, mini_batch={self.mini_batch_size}")
        logger.info(f"bc_kl_coef={self.bc_kl_coef} (每{self.bc_kl_decay_interval}ep衰减{self.bc_kl_decay})")
        logger.info(f"collect_steps={collect_steps}, 持续vs规则AI")
        
        best_banker_wr = b_wr0
        best_idle_wr = i_wr0
        total_collected = 0
        start_time = time.time()
        current_bc_kl_coef = self.bc_kl_coef
        
        try:
            while total_collected < num_episodes:
                t0 = time.time()
                
                # 收集庄家数据
                banker_storage = RolloutStorage()
                banker_games = 0
                while len(banker_storage) < collect_steps:
                    storage = self._play_one_game_collect(
                        self.banker_model, is_banker_role=True, bc_ref=self.bc_banker_ref)
                    for i in range(len(storage)):
                        banker_storage.push(
                            storage.obs[i], storage.legal_masks[i], storage.actions[i],
                            storage.log_probs[i], storage.values[i], storage.rewards[i],
                            storage.dones[i], storage.is_banker[i])
                    banker_games += 1
                
                # 收集闲家数据
                idle_storage = RolloutStorage()
                idle_games = 0
                while len(idle_storage) < collect_steps:
                    storage = self._play_one_game_collect(
                        self.idle_model, is_banker_role=False, bc_ref=self.bc_idle_ref)
                    for i in range(len(storage)):
                        idle_storage.push(
                            storage.obs[i], storage.legal_masks[i], storage.actions[i],
                            storage.log_probs[i], storage.values[i], storage.rewards[i],
                            storage.dones[i], storage.is_banker[i])
                    idle_games += 1
                
                total_collected += banker_games + idle_games
                collect_time = time.time() - t0
                
                # PPO更新
                b_m = self.ppo_update(self.banker_model, self.banker_optimizer,
                                      banker_storage, self.bc_banker_ref, current_bc_kl_coef)
                i_m = self.ppo_update(self.idle_model, self.idle_optimizer,
                                      idle_storage, self.bc_idle_ref, current_bc_kl_coef)
                
                # BC KL衰减
                if total_collected > 0 and total_collected % self.bc_kl_decay_interval == 0:
                    current_bc_kl_coef *= self.bc_kl_decay
                    logger.info(f"BC KL coef衰减: {current_bc_kl_coef:.4f}")
                
                elapsed = time.time() - start_time
                eps_per_s = total_collected / max(elapsed, 1)
                
                if b_m and i_m:
                    msg = (f"Round collected={total_collected} | "
                           f"b_policy={b_m['policy_loss']:.3f} b_value={b_m['value_loss']:.3f} "
                           f"b_kl_bc={b_m['kl_bc']:.4f} b_ent={b_m['entropy']:.2f} "
                           f"b_clip={b_m['clip_frac']:.2f} | "
                           f"i_policy={i_m['policy_loss']:.3f} i_value={i_m['value_loss']:.3f} "
                           f"i_kl_bc={i_m['kl_bc']:.4f} i_ent={i_m['entropy']:.2f} "
                           f"i_clip={i_m['clip_frac']:.2f} | "
                           f"kl_coef={current_bc_kl_coef:.4f} | "
                           f"collect={collect_time:.1f}s | {eps_per_s:.1f}ep/s")
                    logger.info(msg)
                    print(msg, flush=True)
                
                # 评估
                if total_collected % eval_interval < banker_games + idle_games:
                    b_wr, b_bc, b_net, _ = self.evaluate(self.banker_model, 'banker', eval_games)
                    i_wr, i_bc, i_net, _ = self.evaluate(self.idle_model, 'idle', eval_games)
                    
                    if b_wr > best_banker_wr:
                        best_banker_wr = b_wr
                        torch.save({
                            'model_state_dict': self.banker_model.state_dict(),
                            'optimizer_state_dict': self.banker_optimizer.state_dict(),
                            'win_rate': b_wr,
                            'episode': total_collected,
                        }, os.path.join(save_dir, 'v26_banker_best.pt'))
                    
                    if i_wr > best_idle_wr:
                        best_idle_wr = i_wr
                        torch.save({
                            'model_state_dict': self.idle_model.state_dict(),
                            'optimizer_state_dict': self.idle_optimizer.state_dict(),
                            'win_rate': i_wr,
                            'episode': total_collected,
                        }, os.path.join(save_dir, 'v26_idle_best.pt'))
                    
                    msg = (f"Ep{total_collected} | "
                           f"庄家WR={b_wr:.1f}% (净{b_net:+.1f}%) BC={b_bc:.1f}% | "
                           f"闲家WR={i_wr:.1f}% (净{i_net:+.1f}%) BC={i_bc:.1f}% | "
                           f"kl_coef={current_bc_kl_coef:.4f} | "
                           f"best_b={best_banker_wr:.1f}% best_i={best_idle_wr:.1f}%")
                    logger.info(msg)
                    print(msg, flush=True)
                    for h in logger.handlers:
                        h.flush()
        finally:
            pass
        
        # 最终评估
        logger.info("最终500局精确评估...")
        b_wr, b_bc, b_net, _ = self.evaluate(self.banker_model, 'banker', 500)
        i_wr, i_bc, i_net, _ = self.evaluate(self.idle_model, 'idle', 500)
        logger.info(f"最终: 庄家WR={b_wr:.1f}% BC={b_bc:.1f}% | 闲家WR={i_wr:.1f}% BC={i_bc:.1f}%")
        
        torch.save({
            'model_state_dict': self.banker_model.state_dict(),
            'win_rate': b_wr, 'episode': total_collected,
        }, os.path.join(save_dir, 'v26_banker_final.pt'))
        torch.save({
            'model_state_dict': self.idle_model.state_dict(),
            'win_rate': i_wr, 'episode': total_collected,
        }, os.path.join(save_dir, 'v26_idle_final.pt'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_episodes', type=int, default=100000)
    parser.add_argument('--eval_interval', type=int, default=5000)
    parser.add_argument('--eval_games', type=int, default=500)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--epsilon', type=float, default=0.05)
    parser.add_argument('--collect_steps', type=int, default=2048)
    parser.add_argument('--bc_kl_coef', type=float, default=0.5)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--resume_dir', type=str, default=None)
    args = parser.parse_args()
    
    trainer = V26PPOTrainer(
        lr=args.lr,
        epsilon=args.epsilon,
        bc_kl_coef=args.bc_kl_coef,
        device=args.device,
    )
    trainer.train(
        num_episodes=args.num_episodes,
        eval_interval=args.eval_interval,
        eval_games=args.eval_games,
        collect_steps=args.collect_steps,
        resume_dir=args.resume_dir,
    )

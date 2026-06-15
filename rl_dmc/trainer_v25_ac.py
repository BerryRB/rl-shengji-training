"""V25 Actor-Critic: BC初始化 + REINFORCE with baseline
阶段1: vs规则AI收集数据
阶段2: self-play (庄闲WR≥50%时切换)

关键改进：Actor输出动作概率分布（有区分能力），Critic输出V(s)
- V(s,a)架构的V_range只有0.017，无法区分动作
- Actor概率分布已有94.9% BC精度，天然有区分能力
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

# 路径设置
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, '/home/liurui/card-game-server')

from rl_shengji.env import ShengjiGame
from rl_dmc.obs_v13 import encode_obs_v13, get_legal_action_mask_108
from rl_dmc.train_bc_v13 import BCPolicyV13
from rl_dmc.trainer_v21_rl import get_rule_action_idx

logger = logging.getLogger('v25_ac')
logger.setLevel(logging.INFO)

OBS_DIM = 224
ACT_DIM = 108


class ActorCritic(nn.Module):
    """Actor-Critic网络，共享encoder"""
    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden_dim=384):
        super().__init__()
        # 共享encoder
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        # Actor头: 输出动作logits
        self.actor_head = nn.Linear(hidden_dim, act_dim)
        # Critic头: 输出V(s)
        self.critic_head = nn.Linear(hidden_dim, 1)
    
    def forward(self, obs):
        """返回 (action_logits, value)"""
        features = self.encoder(obs)
        logits = self.actor_head(features)
        value = self.critic_head(features)
        return logits, value
    
    def get_action(self, obs, legal_mask, epsilon=0.0):
        """ε-greedy选动作，返回 (action_idx_in_legal, ct_idx_108, log_prob)"""
        logits, value = self.forward(obs)
        # mask非法动作
        logits = logits.masked_fill(legal_mask < 0.5, -1e9)
        
        if random.random() < epsilon:
            # 随机选合法动作
            legal_indices = legal_mask.nonzero(as_tuple=True)[-1]
            if len(legal_indices) == 0:
                legal_indices = torch.tensor([0], device=obs.device)
            idx = random.randint(0, len(legal_indices) - 1)
            ct_idx = legal_indices[idx].item()
            # 计算log_prob
            probs = F.softmax(logits, dim=-1)
            log_prob = torch.log(probs[0, ct_idx] + 1e-10)
        else:
            # 从概率分布采样（训练时）或argmax（评估时）
            probs = F.softmax(logits, dim=-1)
            if self.training:
                dist = torch.distributions.Categorical(probs)
                ct_idx_tensor = dist.sample()
                ct_idx = ct_idx_tensor.item()
                log_prob = dist.log_prob(ct_idx_tensor)
            else:
                ct_idx = logits.argmax(dim=-1).item()
                log_prob = torch.log(probs[0, ct_idx] + 1e-10)
        
        return ct_idx, log_prob, value
    
    def get_best_action(self, obs, legal_mask):
        """贪心选最优动作（评估用）"""
        logits, _ = self.forward(obs)
        logits = logits.masked_fill(legal_mask < 0.5, -1e9)
        return logits.argmax(dim=-1).item()


def load_bc_weights(bc_path, model, device):
    """用BC权重初始化Actor-Critic的共享层+Actor头"""
    if not os.path.exists(bc_path):
        logger.warning(f"BC模型不存在: {bc_path}")
        return 0
    
    ckpt = torch.load(bc_path, map_location=device, weights_only=False)
    if 'model' in ckpt:
        bc_state = ckpt['model']
    elif 'model_state_dict' in ckpt:
        bc_state = ckpt['model_state_dict']
    elif 'network_state_dict' in ckpt:
        bc_state = ckpt['network_state_dict']
    else:
        bc_state = ckpt
    
    # BC: net.0.weight, net.0.bias, ... net.5.weight, net.5.bias
    # AC: encoder.0.weight, encoder.0.bias, ... encoder.4.weight, encoder.4.bias
    #     actor_head.weight, actor_head.bias
    #     critic_head.weight, critic_head.bias
    
    mapping = {}
    # BC net.0-3 → AC encoder.0-3 (前2层Linear+LN)
    # BC net.0: Linear(obs, 384) → AC encoder.0: Linear(obs, 384)
    # BC net.1: LayerNorm(384) → AC encoder.1: LayerNorm(384)
    # BC net.2: Linear(384, 384) → AC encoder.2: Linear(384, 384)
    # BC net.3: LayerNorm(384) → AC encoder.3: LayerNorm(384)
    # BC net.4: GELU → AC encoder.4: GELU (no params)
    # BC net.5: Linear(384, 108) → AC actor_head: Linear(384, 108)
    
    bc_to_ac = {
        'net.0': 'encoder.0',
        'net.1': 'encoder.1',
        'net.2': 'encoder.2',
        'net.3': 'encoder.3',
        'net.5': 'actor_head',
    }
    
    mapped = 0
    ac_state = model.state_dict()
    for bc_key, bc_val in bc_state.items():
        # 提取层名 (e.g., 'net.0.weight' → 'net.0')
        parts = bc_key.rsplit('.', 1)
        layer_name = parts[0]
        param_type = parts[1]  # weight or bias
        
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


class RolloutBuffer:
    """存储一局的数据"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.obs = []
        self.legal_masks = []
        self.actions = []      # ct_idx (108维空间)
        self.log_probs = []
        self.values = []
        self.rewards = []      # 每步reward
        self.is_banker = []    # 标记庄/闲
    
    def push(self, obs, legal_mask, action, log_prob, value, is_banker):
        self.obs.append(obs)
        self.legal_masks.append(legal_mask)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(0.0)  # 先填0，后面用trick reward
        self.is_banker.append(is_banker)
    
    def __len__(self):
        return len(self.obs)


class V25ACTrainer:
    """V25 Actor-Critic Trainer"""
    
    def __init__(self, lr=1e-4, epsilon=0.15, gamma=0.99, 
                 clip_ratio=0.2, value_coef=0.5, entropy_coef=0.01,
                 max_grad_norm=10, device='cuda'):
        self.lr = lr
        self.epsilon = epsilon
        self.gamma = gamma
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.device = device
        self.self_play = False
        
        # 延迟初始化
        self.banker_model = None
        self.idle_model = None
        self.banker_optimizer = None
        self.idle_optimizer = None
        self.bc_banker_ref = None
        self.bc_idle_ref = None
    
    def _init_models(self):
        """初始化模型"""
        self.banker_model = ActorCritic().to(self.device)
        self.idle_model = ActorCritic().to(self.device)
        
        # BC权重初始化
        bc_banker_path = 'rl_dmc/models_v13_bc/bc_banker_best.pt'
        bc_idle_path = 'rl_dmc/models_v13_bc/bc_xianjia_best.pt'
        load_bc_weights(bc_banker_path, self.banker_model, self.device)
        load_bc_weights(bc_idle_path, self.idle_model, self.device)
        
        self.banker_optimizer = torch.optim.Adam(self.banker_model.parameters(), lr=self.lr)
        self.idle_optimizer = torch.optim.Adam(self.idle_model.parameters(), lr=self.lr)
        
        # BC参考模型
        try:
            self.bc_banker_ref = BCPolicyV13().to(self.device)
            ckpt = torch.load(bc_banker_path, map_location=self.device, weights_only=False)
            bc_state = ckpt.get('model', ckpt.get('model_state_dict', ckpt))
            self.bc_banker_ref.load_state_dict(bc_state)
            self.bc_banker_ref.eval()
            
            self.bc_idle_ref = BCPolicyV13().to(self.device)
            ckpt = torch.load(bc_idle_path, map_location=self.device, weights_only=False)
            bc_state = ckpt.get('model', ckpt.get('model_state_dict', ckpt))
            self.bc_idle_ref.load_state_dict(bc_state)
            self.bc_idle_ref.eval()
            
            logger.info("BC参考模型加载完成")
        except Exception as e:
            logger.warning(f"BC参考模型加载失败: {e}")
        
        logger.info(f"模型初始化完成: device={self.device}")
    
    def _play_one_game(self, collect_banker=True, collect_idle=True):
        """玩一局游戏，收集数据
        
        Args:
            collect_banker: 是否收集庄家数据
            collect_idle: 是否收集闲家数据
        
        Returns:
            banker_buffer, idle_buffer (RolloutBuffer)
        """
        game = ShengjiGame()
        room = game.room
        bankers = list(room.bankers) if room.bankers else [0, 2]
        
        banker_buf = RolloutBuffer()
        idle_buf = RolloutBuffer()
        
        # trick追踪
        trick_idx = 0
        steps_in_trick = 0
        # 记录每步在哪个buffer的哪个位置
        step_info = []  # [(trick_idx, is_banker, buffer, step_index)]
        
        while not game.is_over():
            pid = game.get_current_player()
            if pid < 0:
                break
            actions = game.get_legal_actions(pid)
            if not actions:
                break
            
            is_banker = pid in bankers
            
            # 决定用DMC还是规则AI
            if self.self_play:
                use_dmc = True
            else:
                # 阶段1: 训练角色用DMC，对手用规则AI
                if collect_banker and not collect_idle:
                    use_dmc = is_banker  # 庄家DMC
                elif collect_idle and not collect_banker:
                    use_dmc = not is_banker  # 闲家DMC
                else:
                    use_dmc = True  # 两者都收集
            
            if use_dmc:
                model = self.banker_model if is_banker else self.idle_model
                model.train()
                
                obs = encode_obs_v13(game, pid, bankers)
                legal_mask = get_legal_action_mask_108(game, pid)
                
                obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                mask_t = torch.FloatTensor(legal_mask).unsqueeze(0).to(self.device)
                
                ct_idx, log_prob, value = model.get_action(obs_t, mask_t, self.epsilon)
                
                # 转action_id
                action_id = self._ct_idx_to_action_id(ct_idx, actions)
                if action_id < 0:
                    # fallback
                    action_id = actions[0][0] if isinstance(actions[0], tuple) else actions[0]
                
                # 存入对应buffer
                buf = banker_buf if is_banker else idle_buf
                should_collect = (is_banker and collect_banker) or (not is_banker and collect_idle)
                if should_collect:
                    buf.push(obs, legal_mask, ct_idx, log_prob.item(), value.item(), is_banker)
                    step_info.append((trick_idx, is_banker, buf, len(buf) - 1))
            else:
                # 规则AI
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
            
            # 检测墩结束
            if steps_in_trick == 4:
                winner = room.last_epoch_winner
                if winner >= 0:
                    winner_is_banker = winner in bankers
                    trick_reward_b = 1.0 if winner_is_banker else -1.0
                    trick_reward_i = -1.0 if winner_is_banker else 1.0
                else:
                    trick_reward_b = 0.0
                    trick_reward_i = 0.0
                
                # 给该墩所有步骤赋reward
                for t_idx, is_b, buf, s_idx in step_info:
                    if t_idx == trick_idx:
                        buf.rewards[s_idx] = trick_reward_b if is_b else trick_reward_i
                
                trick_idx += 1
                steps_in_trick = 0
                step_info = [x for x in step_info if x[0] > trick_idx - 1]
        
        # 处理不满4步的最后一墩
        if steps_in_trick > 0:
            for t_idx, is_b, buf, s_idx in step_info:
                if t_idx == trick_idx:
                    buf.rewards[s_idx] = 0.0
        
        return banker_buf, idle_buf
    
    def _ct_idx_to_action_id(self, ct_idx, legal_actions):
        """108维ct_idx → action_id
        
        ct_idx是108维空间中的索引，需要找到对应的legal_action
        """
        # 从legal_actions中找到card_type匹配的action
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
    
    def compute_returns(self, rewards, gamma=0.99):
        """计算折扣回报"""
        returns = []
        R = 0.0
        for r in reversed(rewards):
            R = r + gamma * R
            returns.insert(0, R)
        return returns
    
    def update_model(self, model, optimizer, buffer):
        """用一局数据更新模型 (REINFORCE with baseline)"""
        if len(buffer) == 0:
            return None
        
        # 准备数据
        obs_t = torch.FloatTensor(np.array(buffer.obs)).to(self.device)
        masks_t = torch.FloatTensor(np.array(buffer.legal_masks)).to(self.device)
        actions_t = torch.LongTensor(buffer.actions).to(self.device)
        old_log_probs = torch.FloatTensor(buffer.log_probs).to(self.device)
        
        # 计算returns
        returns = self.compute_returns(buffer.rewards, self.gamma)
        returns_t = torch.FloatTensor(returns).to(self.device)
        # 标准化returns
        if len(returns) > 1:
            returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)
        
        # Forward pass
        logits, values = model(obs_t)
        logits = logits.masked_fill(masks_t < 0.5, -1e9)
        
        # 新log_probs
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        new_log_probs = dist.log_prob(actions_t)
        entropy = dist.entropy().mean()
        
        # Advantage = R - V(s)
        advantages = returns_t - values.squeeze(-1).detach()
        
        # Actor loss (policy gradient with baseline)
        actor_loss = -(new_log_probs * advantages).mean()
        
        # Critic loss
        critic_loss = F.mse_loss(values.squeeze(-1), returns_t)
        
        # Entropy bonus
        entropy_loss = -entropy
        
        # Total loss
        loss = actor_loss + self.value_coef * critic_loss + self.entropy_coef * entropy_loss
        
        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
        optimizer.step()
        
        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'entropy': entropy.item(),
            'total_loss': loss.item(),
            'value_mean': values.mean().item(),
            'return_mean': returns_t.mean().item(),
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
                    legal_mask = get_legal_action_mask_108(game, pid)
                    
                    obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                    mask_t = torch.FloatTensor(legal_mask).unsqueeze(0).to(self.device)
                    
                    with torch.no_grad():
                        ct_idx = model.get_best_action(obs_t, mask_t)
                    
                    # BC匹配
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
                        # fallback
                        action_id = actions[0][0] if isinstance(actions[0], tuple) else actions[0]
                else:
                    # 对手用规则AI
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
            score_now = getattr(room, 'score_now', 0)
            if payoffs is not None:
                my_team = 0 if is_banker else 1
                if payoffs[my_team] > 0:
                    wins += 1
                total_score += score_now if not is_banker else -score_now
                normal_games += 1
        
        model.train()
        wr = wins / max(normal_games, 1) * 100
        avg_sc = total_score / max(normal_games, 1)
        bc_match = bc_matches / max(bc_total, 1) * 100
        baseline = 49.2 if is_banker else 50.8
        net = wr - baseline
        return wr, avg_sc, bc_match, net, normal_games
    
    def train(self, num_episodes=100000, eval_interval=5000, eval_games=500,
              save_dir='rl_dmc/models_v25_ac', resume_dir=None, force_vs_rule=False):
        os.makedirs(save_dir, exist_ok=True)
        
        log_file = '/tmp/v25_ac.log'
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
            b_ckpt = torch.load(os.path.join(resume_dir, 'v25_banker_best.pt'), 
                                map_location=self.device, weights_only=False)
            self.banker_model.load_state_dict(b_ckpt['model_state_dict'])
            logger.info(f"  庄家: WR={b_ckpt.get('win_rate', '?')}, Ep={b_ckpt.get('episode', '?')}")
            
            i_ckpt = torch.load(os.path.join(resume_dir, 'v25_idle_best.pt'),
                                map_location=self.device, weights_only=False)
            self.idle_model.load_state_dict(i_ckpt['model_state_dict'])
            logger.info(f"  闲家: WR={i_ckpt.get('win_rate', '?')}, Ep={i_ckpt.get('episode', '?')}")
            
            # 重新创建optimizer（从恢复的模型参数）
            self.banker_optimizer = torch.optim.Adam(self.banker_model.parameters(), lr=self.lr)
            self.idle_optimizer = torch.optim.Adam(self.idle_model.parameters(), lr=self.lr)
        
        # 初始评估
        logger.info("=== 初始模型评估 ===")
        b_wr0, _, b_bc0, _, _ = self.evaluate(self.banker_model, 'banker', 200)
        i_wr0, _, i_bc0, _, _ = self.evaluate(self.idle_model, 'idle', 200)
        logger.info(f"初始: 庄家WR={b_wr0:.1f}% BC={b_bc0:.1f}% | 闲家WR={i_wr0:.1f}% BC={i_bc0:.1f}%")
        
        logger.info("=== V25 Actor-Critic 分阶段训练 ===")
        logger.info(f"阶段1: vs规则AI | 阶段2: Self-play (庄闲WR≥50%时切换)")
        logger.info(f"lr={self.lr}, ε={self.epsilon}, γ={self.gamma}, "
                     f"clip={self.clip_ratio}, value_coef={self.value_coef}, "
                     f"entropy_coef={self.entropy_coef}")
        self.self_play = False
        self.force_vs_rule = force_vs_rule
        
        if force_vs_rule:
            logger.info("⚡ 强制vs规则AI模式（不切换self-play）")
        
        best_banker_wr = b_wr0
        best_idle_wr = i_wr0
        total_collected = 0
        start_time = time.time()
        
        # 每轮收集N局，交替庄闲
        collect_per_round = 500
        games_per_update = 8  # 每收集8局更新一次（类似batch）
        
        try:
            while total_collected < num_episodes:
                round_banker_metrics = []
                round_idle_metrics = []
                
                t0 = time.time()
                banker_buf_all = RolloutBuffer()
                idle_buf_all = RolloutBuffer()
                
                for ep_i in range(collect_per_round):
                    # 交替: 偶数局收集庄家, 奇数局收集闲家
                    collect_banker = (ep_i % 2 == 0) if not self.self_play else True
                    collect_idle = (ep_i % 2 == 1) if not self.self_play else True
                    
                    banker_buf, idle_buf = self._play_one_game(
                        collect_banker=collect_banker,
                        collect_idle=collect_idle
                    )
                    
                    # 合并数据
                    for i in range(len(banker_buf)):
                        banker_buf_all.push(
                            banker_buf.obs[i], banker_buf.legal_masks[i],
                            banker_buf.actions[i], banker_buf.log_probs[i],
                            banker_buf.values[i], banker_buf.is_banker[i]
                        )
                        if i < len(banker_buf.rewards):
                            banker_buf_all.rewards[-1] = banker_buf.rewards[i]
                    
                    for i in range(len(idle_buf)):
                        idle_buf_all.push(
                            idle_buf.obs[i], idle_buf.legal_masks[i],
                            idle_buf.actions[i], idle_buf.log_probs[i],
                            idle_buf.values[i], idle_buf.is_banker[i]
                        )
                        if i < len(idle_buf.rewards):
                            idle_buf_all.rewards[-1] = idle_buf.rewards[i]
                    
                    # 每games_per_update局更新一次
                    if (ep_i + 1) % games_per_update == 0:
                        if len(banker_buf_all) > 0:
                            b_m = self.update_model(self.banker_model, self.banker_optimizer, banker_buf_all)
                            if b_m:
                                round_banker_metrics.append(b_m)
                        if len(idle_buf_all) > 0:
                            i_m = self.update_model(self.idle_model, self.idle_optimizer, idle_buf_all)
                            if i_m:
                                round_idle_metrics.append(i_m)
                        banker_buf_all = RolloutBuffer()
                        idle_buf_all = RolloutBuffer()
                
                total_collected += collect_per_round
                collect_time = time.time() - t0
                
                # 平均指标
                def avg_metrics(metrics_list, keys):
                    if not metrics_list:
                        return {k: 0.0 for k in keys}
                    return {k: np.mean([m[k] for m in metrics_list]) for k in keys}
                
                b_avg = avg_metrics(round_banker_metrics, 
                    ['actor_loss', 'critic_loss', 'entropy', 'value_mean', 'grad_norm'])
                i_avg = avg_metrics(round_idle_metrics,
                    ['actor_loss', 'critic_loss', 'entropy', 'value_mean', 'grad_norm'])
                
                elapsed = time.time() - start_time
                eps_per_s = total_collected / max(elapsed, 1)
                phase_str = "self-play" if self.self_play else "vs规则AI"
                
                msg = (f"Round collected={total_collected} | "
                       f"b_actor={b_avg['actor_loss']:.3f} b_critic={b_avg['critic_loss']:.3f} | "
                       f"i_actor={i_avg['actor_loss']:.3f} i_critic={i_avg['critic_loss']:.3f} | "
                       f"b_V={b_avg['value_mean']:.3f} i_V={i_avg['value_mean']:.3f} | "
                       f"b_ent={b_avg['entropy']:.2f} i_ent={i_avg['entropy']:.2f} | "
                       f"collect={collect_time:.1f}s | {eps_per_s:.1f}ep/s | {phase_str}")
                logger.info(msg)
                print(msg, flush=True)
                
                # 评估
                if total_collected % eval_interval < collect_per_round:
                    b_wr, b_sc, b_bc, b_net, _ = self.evaluate(self.banker_model, 'banker', eval_games)
                    i_wr, i_sc, i_bc, i_net, _ = self.evaluate(self.idle_model, 'idle', eval_games)
                    
                    if b_wr > best_banker_wr:
                        best_banker_wr = b_wr
                        torch.save({
                            'model_state_dict': self.banker_model.state_dict(),
                            'optimizer_state_dict': self.banker_optimizer.state_dict(),
                            'win_rate': b_wr,
                            'episode': total_collected,
                        }, os.path.join(save_dir, 'v25_banker_best.pt'))
                    
                    if i_wr > best_idle_wr:
                        best_idle_wr = i_wr
                        torch.save({
                            'model_state_dict': self.idle_model.state_dict(),
                            'optimizer_state_dict': self.idle_optimizer.state_dict(),
                            'win_rate': i_wr,
                            'episode': total_collected,
                        }, os.path.join(save_dir, 'v25_idle_best.pt'))
                    
                    msg = (f"Ep{total_collected} | "
                           f"庄家WR={b_wr:.1f}% (净{b_net:+.1f}%) BC={b_bc:.1f}% | "
                           f"闲家WR={i_wr:.1f}% (净{i_net:+.1f}%) BC={i_bc:.1f}% | "
                           f"b_actor={b_avg['actor_loss']:.3f} i_actor={i_avg['actor_loss']:.3f} | "
                           f"b_V={b_avg['value_mean']:.3f} i_V={i_avg['value_mean']:.3f} | "
                           f"best_b={best_banker_wr:.1f}% best_i={best_idle_wr:.1f}% | "
                           f"阶段: {phase_str}")
                    logger.info(msg)
                    print(msg, flush=True)
                    for h in logger.handlers:
                        h.flush()
                    
                    # 阶段切换
                    if not self.force_vs_rule and not self.self_play and b_wr >= 50.0 and i_wr >= 50.0:
                        self.self_play = True
                        logger.info(f"★★★ 阶段切换: vs规则AI → self-play (庄{b_wr:.1f}%/闲{i_wr:.1f}%) ★★★")
                        print("★★★ 阶段切换: vs规则AI → self-play ★★★", flush=True)
        finally:
            pass
        
        # 最终评估
        logger.info("最终500局精确评估...")
        b_wr, b_sc, b_bc, b_net, _ = self.evaluate(self.banker_model, 'banker', 500)
        i_wr, i_sc, i_bc, i_net, _ = self.evaluate(self.idle_model, 'idle', 500)
        logger.info(f"最终: 庄家WR={b_wr:.1f}% BC={b_bc:.1f}% | 闲家WR={i_wr:.1f}% BC={i_bc:.1f}%")
        
        # 保存最终模型
        torch.save({
            'model_state_dict': self.banker_model.state_dict(),
            'win_rate': b_wr,
            'episode': total_collected,
        }, os.path.join(save_dir, 'v25_banker_final.pt'))
        torch.save({
            'model_state_dict': self.idle_model.state_dict(),
            'win_rate': i_wr,
            'episode': total_collected,
        }, os.path.join(save_dir, 'v25_idle_final.pt'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_episodes', type=int, default=100000)
    parser.add_argument('--eval_interval', type=int, default=5000)
    parser.add_argument('--eval_games', type=int, default=500)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epsilon', type=float, default=0.15)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--resume_dir', type=str, default=None,
                        help='从best checkpoint恢复继续训练')
    parser.add_argument('--force_vs_rule', action='store_true',
                        help='强制vs规则AI模式，不切换self-play')
    args = parser.parse_args()
    
    trainer = V25ACTrainer(
        lr=args.lr,
        epsilon=args.epsilon,
        device=args.device,
    )
    trainer.train(
        num_episodes=args.num_episodes,
        eval_interval=args.eval_interval,
        eval_games=args.eval_games,
        resume_dir=args.resume_dir,
        force_vs_rule=args.force_vs_rule,
    )

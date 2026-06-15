"""model_v15.py — PPO Actor-Critic Network for V15

Key changes from V14:
- Action space: 54 card types (not 108 one-hot)
- Shared backbone + separate Actor/Critic heads
- Actor: 54 logits (legal action mask applied)
- Critic: 1 value V(s)
- Supports GAE, PPO clip, advantage normalization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple

from rl_dmc.obs_v12 import OBS_DIM_V12, ACTION_DIM_V12


class PPOActorCritic(nn.Module):
    """PPO Actor-Critic with shared backbone
    
    Architecture:
        Shared: 324 → 256 → 256 (with LayerNorm + GELU)
        Actor: 256 → 128 → 54 (logits)
        Critic: 256 → 128 → 1 (value)
    """
    
    def __init__(self, obs_dim: int = OBS_DIM_V12, action_dim: int = ACTION_DIM_V12,
                 hidden_dim: int = 256, use_layer_norm: bool = True):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        
        # Shared backbone
        layers = []
        in_dim = obs_dim
        for h_dim in [hidden_dim, hidden_dim]:
            layers.append(nn.Linear(in_dim, h_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.GELU())
            in_dim = h_dim
        self.shared = nn.Sequential(*layers)
        
        # Actor head
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, action_dim),
        )
        
        # Critic head
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Orthogonal initialization for stable training"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Actor last layer: small init for uniform policy initially
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)
        # Critic last layer: small init
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic[-1].bias)
    
    def forward(self, obs: torch.Tensor, legal_mask: Optional[torch.Tensor] = None
               ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass
        
        Args:
            obs: (B, obs_dim) observation
            legal_mask: (B, action_dim) binary mask, 1=legal
        
        Returns:
            logits: (B, action_dim) action logits (illegal actions set to -inf)
            value: (B, 1) state value
        """
        shared_out = self.shared(obs)
        logits = self.actor(shared_out)
        value = self.critic(shared_out)
        
        # Apply legal action mask
        if legal_mask is not None:
            # Set illegal actions to very negative value
            logits = logits.masked_fill(legal_mask == 0, -1e8)
        
        return logits, value
    
    def get_action(self, obs: torch.Tensor, legal_mask: torch.Tensor,
                   deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample action from policy
        
        Args:
            obs: (B, obs_dim)
            legal_mask: (B, action_dim)
            deterministic: if True, pick argmax
        
        Returns:
            action: (B,) selected action index (0-53 card type)
            log_prob: (B,) log probability of selected action
            value: (B,) state value
        """
        logits, value = self.forward(obs, legal_mask)
        
        # Categorical distribution over legal actions
        dist = torch.distributions.Categorical(logits=logits)
        
        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            action = dist.sample()
        
        log_prob = dist.log_prob(action)
        
        return action, log_prob, value.squeeze(-1)
    
    def evaluate_actions(self, obs: torch.Tensor, legal_mask: torch.Tensor,
                         actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate log_prob and entropy for given actions (for PPO update)
        
        Args:
            obs: (B, obs_dim)
            legal_mask: (B, action_dim)
            actions: (B,) card type indices
        
        Returns:
            log_prob: (B,)
            entropy: (B,)
            value: (B,)
        """
        logits, value = self.forward(obs, legal_mask)
        dist = torch.distributions.Categorical(logits=logits)
        
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        
        return log_prob, entropy, value.squeeze(-1)


class PPOBuffer:
    """Rollout buffer for PPO with GAE support
    
    Stores: obs, legal_mask, actions, rewards, values, log_probs, dones
    """
    
    def __init__(self, obs_dim: int = OBS_DIM_V12, action_dim: int = ACTION_DIM_V12,
                 capacity: int = 8192):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.capacity = capacity
        self.reset()
    
    def reset(self):
        """Clear buffer"""
        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.legal_mask = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.values = np.zeros(self.capacity, dtype=np.float32)
        self.log_probs = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.episode_returns = np.zeros(self.capacity, dtype=np.float32)  # step-level reward
        self.ptr = 0
        self.size = 0
    
    def add(self, obs, legal_mask, action, reward, value, log_prob, done, step_reward=0.0):
        """Add one transition"""
        if self.ptr >= self.capacity:
            # Buffer full — grow or wrap
            self.ptr = 0  # circular buffer
        idx = self.ptr
        self.obs[idx] = obs
        self.legal_mask[idx] = legal_mask
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.values[idx] = value
        self.log_probs[idx] = log_prob
        self.dones[idx] = done
        self.episode_returns[idx] = step_reward
        self.ptr += 1
        self.size = min(self.size + 1, self.capacity)
    
    def compute_gae(self, gamma: float = 0.995, lam: float = 0.95,
                    last_value: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Compute GAE advantages and returns
        
        Args:
            gamma: discount factor
            lam: GAE lambda
            last_value: V(s_last) for bootstrap
        
        Returns:
            advantages: (size,)
            returns: (size,) = advantages + values
        """
        n = self.size
        if n == 0:
            return np.zeros(0), np.zeros(0)
        
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        
        # Walk backwards through buffer
        for t in reversed(range(n)):
            if t == n - 1:
                next_value = last_value
                next_done = 0.0
            else:
                next_value = self.values[t + 1]
                next_done = self.dones[t + 1]
            
            # Use total reward (step_reward + final_payoff, already combined)
            reward = self.rewards[t]
            
            # TD residual
            delta = reward + gamma * next_value * (1 - next_done) - self.values[t]
            
            # GAE
            last_gae = delta + gamma * lam * (1 - next_done) * last_gae
            advantages[t] = last_gae
        
        returns = advantages + self.values[:n]
        
        return advantages, returns
    
    def get_batches(self, batch_size: int = 256
                   ) -> Tuple[torch.Tensor, ...]:
        """Get all data as tensors"""
        n = self.size
        return (
            torch.FloatTensor(self.obs[:n]),
            torch.FloatTensor(self.legal_mask[:n]),
            torch.LongTensor(self.actions[:n]),
            torch.FloatTensor(self.rewards[:n]),
            torch.FloatTensor(self.values[:n]),
            torch.FloatTensor(self.log_probs[:n]),
            torch.FloatTensor(self.dones[:n]),
        )


class PPOTrainer:
    """PPO training step with clipping + entropy bonus + advantage normalization"""
    
    def __init__(self, model: PPOActorCritic, lr: float = 3e-4,
                 clip_eps: float = 0.2, entropy_coef: float = 0.01,
                 value_coef: float = 0.5, max_grad_norm: float = 0.5):
        self.model = model
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    
    def train_step(self, obs: torch.Tensor, legal_mask: torch.Tensor,
                   actions: torch.Tensor, old_log_probs: torch.Tensor,
                   advantages: torch.Tensor, returns: torch.Tensor,
                   old_values: torch.Tensor = None,
                   batch_size: int = 256, n_epochs: int = 4
                  ) -> dict:
        """PPO update
        
        Args:
            obs, legal_mask, actions: collected data
            old_log_probs: log_prob from behavior policy
            advantages: GAE advantages (already normalized)
            returns: GAE returns
            batch_size: mini-batch size
            n_epochs: number of update epochs
        
        Returns:
            dict with loss metrics
        """
        n_samples = obs.shape[0]
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        n_updates = 0
        batch_old_values = old_values  # for value clipping
        
        for _ in range(n_epochs):
            # Shuffle indices
            indices = torch.randperm(n_samples)
            
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                idx = indices[start:end]
                
                batch_obs = obs[idx]
                batch_mask = legal_mask[idx]
                batch_actions = actions[idx]
                batch_old_log_probs = old_log_probs[idx]
                batch_advantages = advantages[idx]
                batch_returns = returns[idx]
                
                # Evaluate current policy
                new_log_probs, entropy, values = self.model.evaluate_actions(
                    batch_obs, batch_mask, batch_actions
                )
                
                # PPO clipped objective
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss (clipped if old_values provided)
                if batch_old_values is not None:
                    values_clipped = batch_old_values[idx] + torch.clamp(
                        values - batch_old_values[idx], -self.clip_eps, self.clip_eps
                    )
                    value_loss = 0.5 * (F.mse_loss(values, batch_returns) + 
                                        F.mse_loss(values_clipped, batch_returns))
                else:
                    value_loss = F.mse_loss(values, batch_returns)
                
                # Entropy bonus
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
                
                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                n_updates += 1
        
        return {
            'policy_loss': total_policy_loss / max(n_updates, 1),
            'value_loss': total_value_loss / max(n_updates, 1),
            'entropy': total_entropy / max(n_updates, 1),
            'n_updates': n_updates,
        }


def load_model(path: str, device: str = 'cpu') -> PPOActorCritic:
    """Load model from checkpoint"""
    model = PPOActorCritic()
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state['model'] if 'model' in state else state)
    model.to(device)
    return model


def save_model(model: PPOActorCritic, path: str, extra: dict = None):
    """Save model checkpoint"""
    state = {'model': model.state_dict()}
    if extra:
        state.update(extra)
    torch.save(state, path)

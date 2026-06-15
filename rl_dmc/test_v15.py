# -*- coding: utf-8 -*-
"""V15单元测试: obs_v12 + model_v15 + trainer_v15核心功能"""

import sys
import os
import tempfile
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  '..', 'card-game-server-upstream'))

from rl_dmc.obs_v12 import (
    encode_obs_v12, get_legal_action_mask_54, 
    action_idx_to_card_type_idx, card_type_idx_to_action_idx,
    OBS_DIM_V12, ACTION_DIM_V12
)
from rl_dmc.model_v15 import PPOActorCritic, PPOBuffer, PPOTrainer, save_model
from rl_shengji.env import ShengjiGame


def test_obs_v12():
    """测试obs_v12维度和合法性"""
    game = ShengjiGame()
    bankers = list(game.room.bankers)
    
    for pid in range(4):
        obs = encode_obs_v12(game, pid, bankers)
        assert obs.shape == (OBS_DIM_V12,), f"pid={pid}: shape={obs.shape} != ({OBS_DIM_V12},)"
        assert obs.dtype == np.float32, f"pid={pid}: dtype={obs.dtype}"
        assert not np.any(np.isnan(obs)), f"pid={pid}: NaN in obs"
        assert not np.any(np.isinf(obs)), f"pid={pid}: Inf in obs"
    
    # Legal mask
    for pid in range(4):
        mask = get_legal_action_mask_54(game, pid)
        assert mask.shape == (ACTION_DIM_V12,), f"pid={pid}: mask shape={mask.shape}"
        assert mask.dtype == np.float32
        assert mask.sum() > 0, f"pid={pid}: no legal actions"
    
    print("  ✅ obs_v12维度+合法性通过")


def test_obs_v12_stability():
    """测试obs_v12在多局游戏中稳定"""
    errors = 0
    for _ in range(5):
        game = ShengjiGame()
        bankers = list(game.room.bankers)
        while not game.is_over():
            pid = game.get_current_player()
            if pid < 0: break
            try:
                obs = encode_obs_v12(game, pid, bankers)
                assert obs.shape == (OBS_DIM_V12,)
            except Exception:
                errors += 1
            actions = game.get_legal_actions(pid)
            if actions:
                game.step(0)
    assert errors == 0, f"{errors} errors in 5 games"
    print("  ✅ obs_v12多局稳定性通过")


def test_action_mapping():
    """测试108维action映射（含对子）"""
    game = ShengjiGame()
    pid = game.get_current_player()
    actions = game.get_legal_actions(pid)
    
    from rl_dmc.obs_v12 import action_idx_to_action108, action108_to_action_idx
    
    for action_idx in range(len(actions)):
        a108 = action_idx_to_action108(action_idx, actions)
        assert 0 <= a108 < ACTION_DIM_V12, f"a108={a108} out of range"
        
        # 反向映射
        back_idx = action108_to_action_idx(a108, actions)
        assert back_idx == action_idx, f"round-trip failed: {action_idx} → {a108} → {back_idx}"
    
    # 验证对子在[54:108]范围
    pair_count = sum(1 for _, cids, _ in actions if len(cids) == 2)
    pair_in_high = sum(1 for i in range(len(actions))
                       if len(actions[i][1]) == 2 and action_idx_to_action108(i, actions) >= 54)
    assert pair_in_high == pair_count, f"pairs not in high range: {pair_in_high} vs {pair_count}"
    
    print("  ✅ 108维action映射（含对子）通过")


def test_model_forward():
    """测试PPOActorCritic前向传播"""
    model = PPOActorCritic(obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12, hidden_dim=256)
    
    # Forward
    obs = torch.randn(4, OBS_DIM_V12)
    mask = torch.ones(4, ACTION_DIM_V12)
    logits, value = model(obs, mask)
    
    assert logits.shape == (4, ACTION_DIM_V12), f"logits shape={logits.shape}"
    assert value.shape == (4, 1), f"value shape={value.shape}"
    assert not torch.any(torch.isnan(logits)), "NaN in logits"
    assert not torch.any(torch.isnan(value)), "NaN in value"
    
    # Get action
    obs1 = torch.randn(1, OBS_DIM_V12)
    mask1 = torch.ones(1, ACTION_DIM_V12)
    action, log_prob, val = model.get_action(obs1, mask1, deterministic=True)
    assert 0 <= action.item() < ACTION_DIM_V12
    assert log_prob.shape == (1,)
    assert val.shape == (1,)
    
    print("  ✅ PPOActorCritic前向传播通过")


def test_gae():
    """测试GAE计算"""
    buf = PPOBuffer(obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12, capacity=64)
    
    # 填充模拟数据
    for i in range(32):
        buf.add(
            obs=np.random.randn(OBS_DIM_V12).astype(np.float32),
            legal_mask=np.ones(ACTION_DIM_V12, dtype=np.float32),
            action=np.random.randint(0, ACTION_DIM_V12),
            reward=np.random.randn() * 0.1,
            value=np.random.randn() * 0.1,
            log_prob=np.random.randn() * 0.1,
            done=1.0 if i == 31 else 0.0,
        )
    
    adv, ret = buf.compute_gae(gamma=0.995, lam=0.95)
    assert adv.shape == (32,), f"adv shape={adv.shape}"
    assert ret.shape == (32,), f"ret shape={ret.shape}"
    assert not np.any(np.isnan(adv)), "NaN in advantages"
    assert not np.any(np.isnan(ret)), "NaN in returns"
    
    # GAE属性：adv和ret应该相关但不相同
    corr = np.corrcoef(adv, ret)[0, 1]
    assert corr > 0.5, f"adv-ret correlation={corr:.3f} too low"
    
    print("  ✅ GAE计算通过")


def test_ppo_train():
    """测试PPO训练step"""
    model = PPOActorCritic(obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12, hidden_dim=128)
    trainer = PPOTrainer(model, lr=1e-3, clip_eps=0.2, entropy_coef=0.02)
    
    n = 64
    obs = torch.randn(n, OBS_DIM_V12)
    mask = torch.ones(n, ACTION_DIM_V12)
    actions = torch.randint(0, ACTION_DIM_V12, (n,))
    old_log_probs = torch.randn(n) * 0.1
    advantages = torch.randn(n)
    returns = torch.randn(n) * 0.1
    old_values = torch.randn(n) * 0.1
    
    metrics = trainer.train_step(
        obs, mask, actions, old_log_probs,
        advantages, returns,
        old_values=old_values,
        batch_size=32, n_epochs=2
    )
    
    assert 'policy_loss' in metrics
    assert 'value_loss' in metrics
    assert 'entropy' in metrics
    assert not np.isnan(metrics['policy_loss']), "NaN policy_loss"
    assert not np.isnan(metrics['value_loss']), "NaN value_loss"
    
    print("  ✅ PPO train step通过")


def test_buffer_operations():
    """测试PPOBuffer add/reset/get"""
    buf = PPOBuffer(obs_dim=OBS_DIM_V12, action_dim=ACTION_DIM_V12, capacity=32)
    
    assert buf.size == 0
    
    for i in range(16):
        buf.add(
            obs=np.random.randn(OBS_DIM_V12).astype(np.float32),
            legal_mask=np.ones(ACTION_DIM_V12, dtype=np.float32),
            action=0, reward=0.1, value=0.0,
            log_prob=0.0, done=0.0,
        )
    
    assert buf.size == 16
    
    obs, mask, actions, rewards, values, log_probs, dones = buf.get_batches()
    assert obs.shape == (16, OBS_DIM_V12)
    assert actions.shape == (16,)
    
    buf.reset()
    assert buf.size == 0
    
    print("  ✅ Buffer操作通过")


def test_save_load():
    """测试模型保存/加载"""
    from rl_dmc.trainer_v15 import DMCTrainerV15
    
    trainer = DMCTrainerV15(device='cpu', buffer_capacity=64, batch_size=32)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'test.pt')
        trainer.save(path, meta={'test': True})
        assert os.path.exists(path)
        
        trainer2 = DMCTrainerV15(device='cpu', buffer_capacity=64, batch_size=32)
        trainer2.load(path)
        
        # 验证参数一致
        for p1, p2 in zip(trainer.banker_model.parameters(),
                          trainer2.banker_model.parameters()):
            assert torch.allclose(p1, p2), "参数不一致"
    
    print("  ✅ 模型保存/加载通过")


def run_all():
    print("=" * 50)
    print("V15 单元测试")
    print("=" * 50)
    
    tests = [
        ("obs_v12维度", test_obs_v12),
        ("obs_v12稳定性", test_obs_v12_stability),
        ("action映射", test_action_mapping),
        ("模型前向", test_model_forward),
        ("GAE计算", test_gae),
        ("PPO训练", test_ppo_train),
        ("Buffer操作", test_buffer_operations),
        ("保存/加载", test_save_load),
    ]
    
    passed = 0
    failed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  ❌ {name}: {e}")
            failed += 1
    
    print(f"\n{'='*50}")
    print(f"结果: {passed} passed, {failed} failed")
    print(f"{'='*50}")
    
    return failed == 0


if __name__ == '__main__':
    import os
    success = run_all()
    sys.exit(0 if success else 1)

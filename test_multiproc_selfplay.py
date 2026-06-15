#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试：多进程自对弈能否跑通（2局）

验证点：
1. multiprocessing Pool(spawn) 能正常启动和完成
2. worker内能正确加载模型并跑自对弈
3. 返回数据格式正确（obs/pi/mask/z）
4. 临时模型文件正确清理
5. 统计指标正常（无异常错误）
"""

import os
import sys
import time
import logging
import tempfile
import multiprocessing

# 设置spawn启动方法（必须在import其他模块前）
multiprocessing.set_start_method('spawn', force=True)

# 路径设置
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def test_worker_single():
    """测试单个worker能否正常运行"""
    import torch
    from rl_dmc.trainer_v28_alphazero import AlphaZeroNet, _selfplay_worker

    logger.info("=" * 50)
    logger.info("测试1: 单个worker直接调用")
    logger.info("=" * 50)

    # 创建并保存临时模型
    model = AlphaZeroNet()
    tmp_fd, tmp_path = tempfile.mkstemp(suffix='.pt', prefix='test_worker_')
    os.close(tmp_fd)
    torch.save(model.state_dict(), tmp_path)

    try:
        args = {
            'model_path': tmp_path,
            'n_simulations': 3,  # 极少模拟次数，快速测试
            'c_puct': 1.5,
            'temperature': 1.0,
            'use_determinization': True,
            'worker_id': 0,
        }

        t0 = time.time()
        result = _selfplay_worker(args)
        elapsed = time.time() - t0

        assert result['error'] is None, f"worker出错: {result['error']}"
        assert result['steps'] > 0, f"步数为0"
        assert len(result['game_data']) > 0, f"数据为空"
        assert result['game_result'] in ('banker_win', 'idle_win', 'draw'), f"结果异常: {result['game_result']}"

        # 检查数据格式
        obs, pi, mask, z = result['game_data'][0]
        logger.info(f"  obs shape: {obs.shape}, pi shape: {pi.shape}, mask shape: {mask.shape}, z: {z}")
        assert obs.shape[0] > 0, "obs维度0"
        assert pi.shape[0] == 108, f"pi维度{pi.shape[0]}!=108"
        assert mask.shape[0] == 108, f"mask维度{mask.shape[0]}!=108"

        logger.info(f"  ✅ 单worker测试通过: {result['steps']}步, {len(result['game_data'])}样本, {elapsed:.1f}s, 结果={result['game_result']}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_multiproc_selfplay():
    """测试多进程selfplay_collect"""
    import torch
    from rl_dmc.trainer_v28_alphazero import AlphaZeroNet, selfplay_collect

    logger.info("=" * 50)
    logger.info("测试2: 多进程selfplay_collect (2局, 2 workers)")
    logger.info("=" * 50)

    model = AlphaZeroNet()
    device = 'cpu'  # 测试用CPU，避免CUDA问题

    t0 = time.time()
    data_dir, n_samples, stats = selfplay_collect(
        model,
        n_games=2,
        n_simulations=3,  # 极少模拟次数
        c_puct=1.5,
        device=device,
        temperature=1.0,
        n_workers=2,
    )
    elapsed = time.time() - t0

    logger.info(f"  data_dir: {data_dir}")
    logger.info(f"  n_samples: {n_samples}")
    logger.info(f"  n_valid_games: {stats.get('n_valid_games', 'N/A')}")
    logger.info(f"  n_error_games: {stats.get('n_error_games', 'N/A')}")
    logger.info(f"  avg_game_length: {stats.get('avg_game_length', 0):.0f}")
    logger.info(f"  n_workers: {stats.get('n_workers', 'N/A')}")
    logger.info(f"  elapsed: {elapsed:.1f}s")

    assert n_samples > 0, "样本数为0"
    assert stats['n_error_games'] == 0, f"有{stats['n_error_games']}局出错"
    assert stats['n_valid_games'] == 2, f"有效局数{stats['n_valid_games']}!=2"
    assert stats['n_workers'] == 2, f"worker数{stats['n_workers']}!=2"

    # 检查数据文件
    import numpy as np
    data_path = os.path.join(data_dir, 'data.npz')
    assert os.path.exists(data_path), f"数据文件不存在: {data_path}"
    data = np.load(data_path)
    assert data['obs'].shape[0] == n_samples, f"obs样本数{data['obs'].shape[0]}!={n_samples}"
    assert data['pi'].shape[1] == 108, f"pi维度{data['pi'].shape[1]}!=108"
    assert data['mask'].shape[1] == 108, f"mask维度{data['mask'].shape[1]}!=108"

    # 清理
    import shutil
    if os.path.exists(data_dir):
        shutil.rmtree(data_dir)

    logger.info(f"  ✅ 多进程测试通过: {n_samples}样本, {stats['n_valid_games']}局有效, {elapsed:.1f}s")


if __name__ == '__main__':
    logger.info("开始多进程自对弈测试...")
    test_worker_single()
    test_multiproc_selfplay()
    logger.info("🎉 所有测试通过!")

#!/usr/bin/env python3
"""V30混合训练启动脚本（修复Bug A/B/C/D + 策略优化版）"""
import sys, os
sys.path.insert(0, '/home/liurui/card-game-server')
sys.path.insert(0, '/home/liurui/rl_shengji_training')

import multiprocessing
multiprocessing.set_start_method('spawn', force=True)

if __name__ == '__main__':
    from rl_dmc.trainer_v30_hybrid import v30_loop, _setup_logging

    # 初始化日志
    os.makedirs('/tmp/v30_az_logs', exist_ok=True)
    _setup_logging('/tmp/v30_az_logs/v30_run1.log')

    v30_loop(
        banker_bc_path='rl_dmc/models_v13_bc/bc_banker_best.pt',
        idle_bc_path='rl_dmc/models_v13_bc/bc_xianjia_best.pt',
        n_iterations=15,
        n_games=100,
        n_simulations=50,
        epochs=20,
        batch_size=256,
        lr=5e-4,
        l2_coef=1e-4,
        c_puct=2.0,
        device='cuda',
        save_dir='rl_dmc/models_v30_hybrid',
        eval_games=100,
        buffer_size=5,
        bc_kl_coef=0.3,
        sp_ratio=0.5,
        n_workers=2,
    )

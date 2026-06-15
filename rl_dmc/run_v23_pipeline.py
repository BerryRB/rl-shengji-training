#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V23 全链路训练脚本：BC数据收集 → BC训练 → DMC V23训练

用法：
  # 只收集BC数据
  python rl_dmc/run_v23_pipeline.py --stage collect [--role banker|xianjia]

  # 只训练BC
  python rl_dmc/run_v23_pipeline.py --stage train_bc [--role banker|xianjia]

  # 只训练DMC
  python rl_dmc/run_v23_pipeline.py --stage dmc --role banker --bc_model rl_dmc/models_v13_bc/bc_banker_best.pt

  # 全链路
  python rl_dmc/run_v23_pipeline.py --stage all --role banker
"""
import sys, os, argparse, logging, time

sys.path.insert(0, '/home/liurui/card-game-server')
sys.path.insert(0, '/home/liurui/rl_shengji_training')

logger = logging.getLogger('v23_pipeline')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


def run_collect(role, n_games=50000):
    from rl_dmc.train_bc_v13 import collect_data
    data_dir, n_samples = collect_data(role, n_games)
    logger.info(f"[{role}] BC数据收集完成: {n_samples}样本 @ {data_dir}")
    return data_dir


def run_train_bc(role, data_dir=None, epochs=100, device='cuda'):
    from rl_dmc.train_bc_v13 import train_bc
    if data_dir is None:
        data_dir = f'rl_dmc/bc_data_v13/{role}'
    best_acc = train_bc(role, data_dir, epochs=epochs, device=device)
    logger.info(f"[{role}] BC训练完成: best_val_acc={best_acc:.4f}")
    return best_acc


def run_dmc(role, bc_model=None, num_episodes=100000, device='cuda'):
    from rl_dmc.trainer_v23_dmc import V23DMCTrainer
    if bc_model is None:
        bc_model = f'rl_dmc/models_v13_bc/bc_{role}_best.pt'
    
    trainer = V23DMCTrainer(
        role=role,
        bc_model_path=bc_model,
        device=device,
    )
    trainer.train(
        num_episodes=num_episodes,
        eval_interval=5000,
        eval_games=500,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', required=True,
                        choices=['collect', 'train_bc', 'dmc', 'all'])
    parser.add_argument('--role', required=True, choices=['banker', 'xianjia'])
    parser.add_argument('--n_games', type=int, default=50000)
    parser.add_argument('--bc_epochs', type=int, default=100)
    parser.add_argument('--dmc_episodes', type=int, default=100000)
    parser.add_argument('--bc_model', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    if args.stage == 'collect':
        run_collect(args.role, args.n_games)
    elif args.stage == 'train_bc':
        run_train_bc(args.role, epochs=args.bc_epochs, device=args.device)
    elif args.stage == 'dmc':
        run_dmc(args.role, bc_model=args.bc_model,
                num_episodes=args.dmc_episodes, device=args.device)
    elif args.stage == 'all':
        data_dir = run_collect(args.role, args.n_games)
        best_acc = run_train_bc(args.role, data_dir, epochs=args.bc_epochs, device=args.device)
        run_dmc(args.role, num_episodes=args.dmc_episodes, device=args.device)

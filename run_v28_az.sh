#!/bin/bash
# V28 AlphaZero训练启动脚本
set -e

cd /home/liurui/rl_shengji_training
export PYTHONPATH=/home/liurui/card-game-server:.

LOG_DIR="/tmp/v28_az_logs"
mkdir -p $LOG_DIR

LOG_FILE="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"

echo "=== V28 AlphaZero训练启动 ==="
echo "日志: $LOG_FILE"
echo "开始时间: $(date)"
echo "================================"

/home/liurui/trump-venv/bin/python -m rl_dmc.trainer_v28_alphazero \
    --phase loop \
    --iterations 10 \
    --n_games 100 \
    --n_simulations 25 \
    --epochs 20 \
    --batch_size 256 \
    --lr 1e-3 \
    --l2_coef 1e-4 \
    --c_puct 1.5 \
    --device cuda \
    --save_dir rl_dmc/models_v28_az \
    --eval_games 50 \
    --buffer_size 5 \
    --log_file "$LOG_FILE" \
    2>&1 | tee "$LOG_FILE"

echo "=== 训练完成 ==="
echo "结束时间: $(date)"

"""V30端到端测试：heuristic自对弈200局 + 评估函数跑通"""
import sys, os
sys.path.insert(0, '/home/liurui/card-game-server')
sys.path.insert(0, '/home/liurui/rl_shengji_training')

from rl_shengji.env import ShengjiGame
from rl_dmc.trainer_v30_hybrid import get_heuristic_action
import numpy as np

def run_e2e_test():
    print("=" * 60)
    print("V30 端到端测试")
    print("=" * 60)

    # 1. 200局heuristic自对弈
    print("\n[1] heuristic自对弈200局...")
    illegal_count = 0
    total_steps = 0
    banker_wins = 0
    idle_wins = 0
    draws = 0
    score_dist = []  # 闲家得分分布
    avg_steps_list = []

    for game_i in range(200):
        g = ShengjiGame()
        bankers = list(g.room.bankers) if g.room.bankers else [0, 2]
        steps = 0

        for step in range(200):
            pid = g.get_current_player()
            if pid < 0:
                break
            actions = g.get_legal_actions(pid)
            if not actions:
                break
            action_idx = get_heuristic_action(g, pid, bankers)
            if action_idx < 0 or action_idx >= len(actions):
                illegal_count += 1
            g.step(action_idx)
            steps += 1

        total_steps += steps
        avg_steps_list.append(steps)

        # 结算
        payoffs = g.get_payoffs()
        banker_team_payoff = sum(payoffs[p] for p in bankers)
        idle_team_payoff = sum(payoffs[p] for p in range(4) if p not in bankers)

        score_now = g.room.score_now
        score_dist.append(score_now)

        if banker_team_payoff > idle_team_payoff + 0.1:
            banker_wins += 1
        elif idle_team_payoff > banker_team_payoff + 0.1:
            idle_wins += 1
        else:
            draws += 1

    print(f"  非法出牌: {illegal_count}/{total_steps} ({illegal_count/total_steps*100:.2f}%)")
    print(f"  庄家胜: {banker_wins} ({banker_wins/200*100:.1f}%)")
    print(f"  闲家胜: {idle_wins} ({idle_wins/200*100:.1f}%)")
    print(f"  平局: {draws}")
    print(f"  平均步数: {np.mean(avg_steps_list):.1f}")
    print(f"  闲家得分: mean={np.mean(score_dist):.1f}, std={np.std(score_dist):.1f}")
    print(f"  闲家得分分布: 0-40:{sum(1 for s in score_dist if s<40)}, 40-80:{sum(1 for s in score_dist if 40<=s<80)}, 80-120:{sum(1 for s in score_dist if 80<=s<120)}, 120+:{sum(1 for s in score_dist if s>=120)}")

    assert illegal_count == 0, f"有{illegal_count}次非法出牌！"
    assert idle_wins >= 200 * 0.15, f"闲家胜率{idle_wins/200*100:.0f}%过低"
    assert banker_wins >= 200 * 0.15, f"庄家胜率{banker_wins/200*100:.0f}%过低"
    print("  ✅ 自对弈测试通过")

    # 2. 评估函数跑通测试
    print("\n[2] 评估函数跑通测试...")
    from rl_dmc.trainer_v30_hybrid import AlphaZeroNetV30, evaluate_multilevel
    import torch

    device = 'cpu'
    model = AlphaZeroNetV30().to(device)

    results = evaluate_multilevel(model, n_games=20, n_simulations=5, device=device)
    print(f"  评估结果: {results}")
    print("  ✅ 评估函数跑通")

    print("\n" + "=" * 60)
    print("🎉 端到端测试全部通过！")
    print("=" * 60)

if __name__ == '__main__':
    run_e2e_test()

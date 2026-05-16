"""
train_5g.py — 5G-TSN 多频段 SAC-FSO 主训练脚本

基于原 train_200_flows.py 改造：
  1. 使用新的 5G 多频段环境 WTSNEnv5G
  2. 动作维度从 num_flows×2 → num_flows×3
  3. 状态维度动态计算
  4. 与原版相同的训练流程：SAC + 约束过滤经验池

用法:
  python train_5g.py --flows 10 --episodes 3000
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import time

from envs.wtsn_env import WTSNEnv5G
from envs.flow_data import generate_5g_flows, BAND_KEYS, print_band_summary
from agents.action_mapper import ActionMapper
from agents.sac_fso import SAC_FSO_Agent
from utils.replay_buffer import ConstraintReplayBuffer


def parse_args():
    parser = argparse.ArgumentParser(description="5G-TSN SAC-FSO 多频段调度训练")
    parser.add_argument("--flows", type=int, default=10, help="数据流数量")
    parser.add_argument("--episodes", type=int, default=500, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=256, help="batch大小")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--gamma", type=float, default=0.5, help="折扣因子")
    parser.add_argument("--lr", type=float, default=3e-4, help="学习率")
    return parser.parse_args()


def smooth(data, weight=0.9):
    """平滑函数"""
    last = data[0]
    smoothed = []
    for point in data:
        val = last * weight + (1 - weight) * point
        smoothed.append(val)
        last = val
    return smoothed


def train():
    args = parse_args()

    print("=" * 60)
    print("   5G-TSN 多频段 SAC-FSO 训练引擎 v2.0")
    print("=" * 60)
    print_band_summary()

    num_flows = args.flows
    max_episodes = args.episodes
    batch_size = args.batch_size
    seed = args.seed

    # 1. 生成5G多频段数据流
    print(f"[*] 生成 {num_flows} 个5G数据流...")
    flows = generate_5g_flows(num_flows, seed=seed)

    # 打印流统计
    types = [f["terminal_type"] for f in flows]
    print(f"    终端分布: 近距={types.count('near')}, 中距={types.count('mid')}, 远距={types.count('far')}")

    # 2. 初始化5G环境
    env = WTSNEnv5G(flows=flows)
    mapper = ActionMapper()

    state_dim = env.state_dim
    action_dim = num_flows * 3

    print(f"[*] 状态维度: {state_dim}")
    print(f"[*] 动作维度: {action_dim} ({num_flows} 流 × 3)")
    print(f"[*] 频段PRB组数: {env.band_prb_groups}")
    print()

    # 3. 初始化 SAC Agent & 经验池
    train_config = {
        "lr": args.lr,
        "gamma": args.gamma,
        "tau": 0.005,
    }
    agent = SAC_FSO_Agent(state_dim, num_flows, train_config)
    replay_buffer = ConstraintReplayBuffer(state_dim, action_dim, max_size=int(1e5))

    # 4. 日志记录
    rewards_history = []
    dmax_history = []
    util_history = []
    valid_count = 0
    start_training_size = batch_size

    print(f">>> 开始训练 ({max_episodes} episodes)")
    print("-" * 60)

    timer_start = time.time()

    for ep in range(1, max_episodes + 1):
        state = env.reset()

        # [A] Agent 输出连续动作 [0,1], shape (num_flows, 3)
        continuous_action = agent.select_action(state)

        # [B] Mapper 连续 → 离散
        ca_tensor = torch.FloatTensor(continuous_action).unsqueeze(0)
        discrete_action = mapper.map_action(ca_tensor, env.flows)[0].numpy()

        # [C] 环境 step
        D_jk, reward, done, info = env.step(discrete_action)
        next_state = env._get_state()

        # [D] 约束过滤存储
        if info.get("valid", False):
            valid_count += 1
            replay_buffer.add(state, continuous_action, reward, next_state, done, info)

        # [E] 网络更新 (每步4次更新, 加速收敛)
        if replay_buffer.size > start_training_size:
            for _ in range(4):
                critic_loss, actor_loss = agent.update(replay_buffer, batch_size)

        # 记录
        rewards_history.append(reward)
        dmax_history.append(info["D_max"])
        util_history.append(info.get("utilization", 0.0))

        # 进度打印
        if ep % 100 == 0:
            avg_r = np.mean(rewards_history[-100:])
            min_d = np.min([d for d in dmax_history[-100:] if d < 10.0] or [0])
            avg_u = np.mean(util_history[-100:])
            elapsed = time.time() - timer_start
            print(f"  Ep {ep:4d}/{max_episodes} | "
                  f"Reward={avg_r:>7.3f} | "
                  f"best_Dmax={min_d:>5.3f} | "
                  f"Util={avg_u:.2%} | "
                  f"Buffer={replay_buffer.size} | "
                  f"Time={elapsed:.1f}s")

    timer_end = time.time()
    print("-" * 60)
    print(f"训练完成! 总耗时: {timer_end - timer_start:.1f}s")
    print(f"合法调度次数: {valid_count}/{max_episodes}")
    print(f"全局最优 D_max: {np.min(dmax_history):.4f}")
    print(f"平均资源利用率: {np.mean(util_history):.2%}")

    # ---- 推理耗时测试 ----
    print("\n>>> 推理耗时测试...")
    test_state = env.reset()
    t0 = time.time()
    ca = agent.select_action(test_state)
    cat = torch.FloatTensor(ca).unsqueeze(0)
    da = mapper.map_action(cat, env.flows)[0].numpy()
    t1 = time.time()
    print(f"    单次推理耗时: {(t1-t0)*1000:.3f} ms")

    # ---- 绘制训练曲线 ----
    plot_results(rewards_history, dmax_history, util_history, max_episodes)


def plot_results(rewards, dmaxs, utils, max_ep):
    """绘制三面板训练曲线"""
    rewards = rewards[:max_ep]
    dmaxs = dmaxs[:max_ep]
    utils = utils[:max_ep]

    plt.figure(figsize=(14, 4))

    # 图1: Reward
    plt.subplot(1, 3, 1)
    plt.plot(rewards, alpha=0.3, color='#a0b0ff', label='Raw')
    plt.plot(smooth(rewards), color='darkblue', linewidth=2.5, label='Smoothed')
    plt.title("Training Reward (SAC-FSO 5G)")
    plt.xlabel("Episodes")
    plt.ylabel("Reward")
    plt.legend()
    plt.grid(alpha=0.3)

    # 图2: D_max
    plt.subplot(1, 3, 2)
    valid_dmax = [d for d in dmaxs if d < 10.0]
    if valid_dmax:
        plt.plot(valid_dmax, alpha=0.4, color='orange', label='Valid D_max')
        plt.plot(smooth(valid_dmax), color='red', linewidth=2.5, label='Smoothed')
    plt.axhline(y=1.0, color='green', linestyle='--', alpha=0.7, label='Capacity=1.0')
    plt.title("Normalized Max Slot Occupancy")
    plt.xlabel("Valid Allocations")
    plt.ylabel("D_max (norm)")
    plt.legend()
    plt.grid(alpha=0.3)

    # 图3: PRB利用率
    plt.subplot(1, 3, 3)
    valid_utils = [u for u in utils if u > 0]
    if valid_utils:
        plt.plot(valid_utils, alpha=0.4, color='green', label='Utilization')
        plt.plot(smooth(valid_utils), color='darkgreen', linewidth=2.5, label='Smoothed')
    plt.title("PRB Utilization Rate")
    plt.xlabel("Valid Allocations")
    plt.ylabel("Utilization")
    plt.ylim(0, 1.0)
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_curve_5g.png", dpi=300)
    print(f"\n[*] 训练曲线已保存为 training_curve_5g.png")
    plt.show()


if __name__ == "__main__":
    train()

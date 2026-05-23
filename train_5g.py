"""
train_5g.py — 5G-TSN 多频段 SAC-FSO 训练脚本 (v3: 逐流调度)

核心变更:
  1. 每个 episode 逐流调度: N步/episode, 每步排1个流
  2. Agent 看到占用矩阵逐步填充，学会时序规划
  3. 中间步 reward=0，终止步给完整三分量奖励
  4. 支持模型权重保存/加载
  5. gamma 默认改为 0.95（时序决策需要高折扣因子）

用法:
  python train_5g.py --flows 10 --episodes 3000
  python train_5g.py --flows 10 --episodes 1000 --gamma 0.95
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import time
import json

from envs.wtsn_env import WTSNEnv5G
from envs.flow_data import generate_5g_flows, BAND_KEYS, print_band_summary
from agents.action_mapper import ActionMapper
from agents.sac_fso import SAC_FSO_Agent
from utils.replay_buffer import ConstraintReplayBuffer


def parse_args():
    parser = argparse.ArgumentParser(description="5G-TSN SAC-FSO 多频段调度训练 (v3 逐流)")
    parser.add_argument("--flows", type=int, default=10, help="数据流数量")
    parser.add_argument("--episodes", type=int, default=500, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=256, help="batch大小")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--gamma", type=float, default=0.95, help="折扣因子(时序决策推荐0.95+)")
    parser.add_argument("--lr", type=float, default=3e-4, help="学习率")
    parser.add_argument("--save_dir", type=str, default="./models", help="模型保存目录")
    parser.add_argument("--load", type=str, default=None, help="加载已有模型路径")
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
    print("   5G-TSN 多频段 SAC-FSO 训练引擎 v3.0 (逐流调度)")
    print("=" * 60)
    print_band_summary()

    num_flows = args.flows
    max_episodes = args.episodes
    batch_size = args.batch_size
    seed = args.seed

    # 1. 生成5G多频段数据流
    print(f"[*] 生成 {num_flows} 个5G数据流...")
    flows = generate_5g_flows(num_flows, seed=seed)

    types = [f["terminal_type"] for f in flows]
    print(f"    终端分布: 近距={types.count('near')}, 中距={types.count('mid')}, 远距={types.count('far')}")

    # 2. 初始化5G环境
    env = WTSNEnv5G(flows=flows)
    mapper = ActionMapper()

    state_dim = env.state_dim
    action_dim = 3  # 逐流调度: 每步只输出(频段, 时间偏移, PRB数量)

    print(f"[*] 状态维度: {state_dim}")
    print(f"[*] 动作维度: {action_dim} (band, time_unit, prb_count)")
    print(f"[*] 训练范式: 每 episode {num_flows} 步, 每步调度1个流")
    print(f"[*] 理论最大吞吐量: {env.theoretical_max_throughput:,} bytes/超周期")
    print()

    # 3. 初始化 SAC Agent & 经验池
    train_config = {
        "lr": args.lr,
        "gamma": args.gamma,
        "tau": 0.005,
    }
    agent = SAC_FSO_Agent(state_dim, train_config)
    replay_buffer = ConstraintReplayBuffer(state_dim, action_dim, max_size=int(1e5))

    # 加载已有模型
    if args.load:
        checkpoint = torch.load(args.load, map_location=agent.device)
        agent.actor.load_state_dict(checkpoint["actor"])
        agent.critic.load_state_dict(checkpoint["critic"])
        agent.critic_target.load_state_dict(checkpoint["critic_target"])
        print(f"[*] 已加载模型: {args.load}")

    # 4. 日志记录
    rewards_history = []
    dmax_history = []
    throughput_history = []
    latency_history = []
    start_training_size = batch_size

    # 模型保存目录
    os.makedirs(args.save_dir, exist_ok=True)

    print(f">>> 开始训练 ({max_episodes} episodes, 每episode {num_flows}步)")
    print("-" * 60)

    # ---- 逐步统计 ----
    total_steps = 0

    timer_start = time.time()

    for ep in range(1, max_episodes + 1):
        state = env.reset()
        ep_total_reward = 0.0
        final_info = None

        # ---- 逐流调度: N 步 ----
        for flow_idx in range(num_flows):
            # [A] Agent 输出 (3,) 连续动作
            continuous_action = agent.select_action(state)

            # [B] Mapper: (3,) → (1,1,3) → 离散(频段,偏移,PRB数)
            ca_tensor = torch.FloatTensor(continuous_action).reshape(1, 1, 3)
            single_flow_data = [env.flows[flow_idx]]
            discrete_action = mapper.map_action(ca_tensor, single_flow_data)
            da_3d = discrete_action[0, 0].numpy()  # (3,)

            # [C] 环境逐步调度
            occ, reward, done, info = env.step_one_flow(da_3d, flow_idx)
            next_state = env._get_state()

            # [D] 存入经验池
            replay_buffer.add(state, continuous_action, reward, next_state, done)

            # [E] 网络更新（每步2次，让SAC及时学到失败样本）
            if replay_buffer.size > start_training_size:
                for _ in range(2):
                    critic_loss, actor_loss = agent.update(replay_buffer, batch_size)

            # [F] 记录
            total_steps += 1
            ep_total_reward += reward

            if info.get("valid", False):
                final_info = info
            else:
                # 非法动作：直接退出
                done = True

            state = next_state
            if done:
                break

        # ---- 记录指标 ----
        if final_info is not None:
            dmax_history.append(final_info.get("D_max", 0.0))
            throughput_history.append(final_info.get("throughput_ratio", 0.0))
            latency_history.append(final_info.get("latency_reliability", 0.0))
        else:
            dmax_history.append(99.9)
            throughput_history.append(0.0)
            latency_history.append(0.0)

        rewards_history.append(ep_total_reward)

        # ---- 进度打印 ----
        if ep % 100 == 0:
            avg_r = np.mean(rewards_history[-100:])
            min_d = np.min([d for d in dmax_history[-100:] if d < 10.0] or [0])
            avg_tp = np.mean([t for t in throughput_history[-100:] if t > 0] or [0])
            avg_lat = np.mean([l for l in latency_history[-100:] if l > 0] or [0])
            tp_bytes = avg_tp * env.theoretical_max_throughput / 6.0
            elapsed = time.time() - timer_start
            print(f"  Ep {ep:4d}/{max_episodes} | "
                  f"R={avg_r:>+7.4f} | "
                  f"Dmax={min_d:>5.3f} | "
                  f"TP={avg_tp:.2%} ({tp_bytes:>8.0f} B/ms) | "
                  f"Lat={avg_lat:.2%} | "
                  f"Buf={replay_buffer.size} | "
                  f"α={agent.alpha:.3f} | "
                  f"{elapsed:.0f}s")

    timer_end = time.time()
    print("-" * 60)
    print(f"训练完成! 总耗时: {timer_end - timer_start:.1f}s")
    print(f"总调度步数: {total_steps}")
    print(f"全局最优 D_max: {np.min(dmax_history):.4f}")
    best_tp = np.max(throughput_history)
    print(f"最佳吞吐量: {best_tp:.2%} "
          f"({best_tp * env.theoretical_max_throughput / 6.0:.0f} B/ms)")
    print(f"最佳时延可靠性: {np.max(latency_history):.2%}")
    final_tp = np.mean([t for t in throughput_history[-500:] if t > 0] or [0])
    print(f"终局平均奖励: {np.mean(rewards_history[-500:]):.4f}")
    print(f"终局平均吞吐量: {final_tp:.2%} "
          f"({final_tp * env.theoretical_max_throughput / 6.0:.0f} B/ms)")
    print(f"终局平均时延可靠: {np.mean([l for l in latency_history[-500:] if l > 0] or [0]):.2%}")
    print(f"最终 Alpha: {agent.alpha:.4f}")

    # ---- 保存模型 ----
    model_path = os.path.join(args.save_dir, f"sac_fso_{num_flows}flows_{max_episodes}ep.pt")
    torch.save({
        "actor": agent.actor.state_dict(),
        "critic": agent.critic.state_dict(),
        "critic_target": agent.critic_target.state_dict(),
        "state_dim": state_dim,
        "config": train_config,
        "episode": max_episodes,
        "final_reward": np.mean(rewards_history[-100:]),
        "best_dmax": float(np.min(dmax_history)),
    }, model_path)
    print(f"[*] 模型已保存: {model_path}")

    # 同时保存轻量actor权重（用于推理）
    actor_path = os.path.join(args.save_dir, f"actor_{num_flows}flows.pt")
    torch.save(agent.actor.state_dict(), actor_path)
    print(f"[*] Actor权重已保存: {actor_path}")

    # ---- 推理耗时测试 ----
    print("\n>>> 推理耗时测试 (单步)...")
    test_state = env.reset()
    t0 = time.time()
    for _ in range(100):
        ca = agent.select_action(test_state, deterministic=True)
    t1 = time.time()
    print(f"    100次推理平均耗时: {(t1-t0)/100*1000:.3f} ms/步")

    # ---- 绘制训练曲线 ----
    plot_results(rewards_history, dmax_history, throughput_history, latency_history,
                 max_episodes, env.theoretical_max_throughput)


def plot_results(rewards, dmaxs, throughputs, latencies, max_ep, max_tp):
    """绘制四面板训练曲线（吞吐量以实际 B/ms 显示）"""
    rewards = rewards[:max_ep]
    dmaxs = dmaxs[:max_ep]
    throughputs = throughputs[:max_ep]
    latencies = latencies[:max_ep]

    tp_to_raw = lambda r: r * max_tp / 6.0  # ratio → bytes/ms

    plt.figure(figsize=(16, 4))

    # 图1: Reward (episode总奖励)
    plt.subplot(1, 4, 1)
    plt.plot(rewards, alpha=0.3, color='#a0b0ff', label='Raw')
    plt.plot(smooth(rewards), color='darkblue', linewidth=2.5, label='Smoothed')
    plt.title("Episode Reward")
    plt.xlabel("Episodes")
    plt.ylabel("Reward")
    plt.legend()
    plt.grid(alpha=0.3)

    # 图2: D_max
    plt.subplot(1, 4, 2)
    valid_dmax = [d for d in dmaxs if d < 10.0]
    if valid_dmax:
        plt.plot(valid_dmax, alpha=0.4, color='orange', label='Valid D_max')
        plt.plot(smooth(valid_dmax), color='red', linewidth=2.5, label='Smoothed')
    plt.axhline(y=1.0, color='green', linestyle='--', alpha=0.7, label='Capacity=1.0')
    plt.title("Max Slot Occupancy (D_max)")
    plt.xlabel("Valid Episodes")
    plt.ylabel("D_max (norm)")
    plt.legend()
    plt.grid(alpha=0.3)

    # 图3: 吞吐量 (原始 B/ms)
    plt.subplot(1, 4, 3)
    valid_tp = [t for t in throughputs if t > 0]
    if valid_tp:
        raw_tp = [tp_to_raw(t) for t in valid_tp]
        plt.plot(raw_tp, alpha=0.4, color='green', label='Throughput')
        plt.plot(smooth(raw_tp), color='darkgreen', linewidth=2.5, label='Smoothed')
    plt.title("Throughput")
    plt.xlabel("Valid Episodes")
    plt.ylabel("Bytes/ms")
    max_raw = tp_to_raw(1.0)
    plt.ylim(0, max_raw * 1.1)
    plt.legend()
    plt.grid(alpha=0.3)

    # 图4: 时延可靠性
    plt.subplot(1, 4, 4)
    valid_lat = [l for l in latencies if l > 0]
    if valid_lat:
        plt.plot(valid_lat, alpha=0.4, color='purple', label='Latency Rel.')
        plt.plot(smooth(valid_lat), color='darkviolet', linewidth=2.5, label='Smoothed')
    plt.title("Latency Reliability")
    plt.xlabel("Valid Episodes")
    plt.ylabel("Reliability")
    plt.ylim(0, 1.0)
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_curve.png", dpi=300)
    print(f"\n[*] 训练曲线已保存为 training_curve.png (四面板)")
    plt.show()


if __name__ == "__main__":
    train()

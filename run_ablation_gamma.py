import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import numpy as np
import matplotlib.pyplot as plt

# 导入你写好的核心模块
from envs.wtsn_env import WTSNEnv
from agents.action_mapper import ActionMapper
from agents.sac_fso import SAC_FSO_Agent
from utils.replay_buffer import ConstraintReplayBuffer

def smooth(data, weight=0.92):
    """平滑函数，使得曲线对比更清晰"""
    last = data[0]
    smoothed = []
    for point in data:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed

def run_ablation_study():
    print("=== 开始 SAC-FSO 折扣因子 (Gamma) 消融实验 ===")
    
    gamma_values = [0.99, 0.7, 0.5]
    max_episodes = 3000  
    batch_size = 256
    all_rewards = {}

    for gamma in gamma_values:
        print(f"\n[*] ===========================================")
        print(f"[*] 正在训练模型: Gamma (折扣因子) = {gamma}")
        print(f"[*] ===========================================")
        
        # 每次循环初始化全新的环境和 Agent
        env = WTSNEnv()
        mapper = ActionMapper(num_links=env.config["num_links"])
        
        state_dim = len(env.reset())
        num_flows = env.num_flows
        action_dim = num_flows * 2 
        
        config = {
            "lr": 3e-4,
            "gamma": gamma,   # 核心控制变量
            "tau": 0.005,
        }
        
        agent = SAC_FSO_Agent(state_dim, num_flows, config)
        replay_buffer = ConstraintReplayBuffer(state_dim, action_dim, max_size=int(1e5))
        
        rewards_history = []
        
        for ep in range(1, max_episodes + 1):
            state = env.reset()
            continuous_action = agent.select_action(state)
            
            continuous_action_tensor = torch.FloatTensor(continuous_action).unsqueeze(0)
            discrete_action = mapper.map_action(continuous_action_tensor, env.flows)[0].numpy()
            
            D_jk, reward, done, info = env.step(discrete_action)
            next_state = env._get_state() if hasattr(env, '_get_state') else state 
            
            is_valid = info.get("valid", False)
            if is_valid:
                replay_buffer.add(state, continuous_action, reward, next_state, done, info)
                
            if replay_buffer.size > 256:
                for _ in range(3): 
                    agent.update(replay_buffer, batch_size)
                
            rewards_history.append(reward)
            
            if ep % 500 == 0:
                avg_reward = np.mean(rewards_history[-100:])
                print(f"Gamma {gamma} | Episode: {ep:4d}/3000 | 近100轮均Reward: {avg_reward:>8.4f}")
                
        all_rewards[gamma] = rewards_history

    # 绘制三线对比图
    plot_ablation_results(all_rewards)

def plot_ablation_results(all_rewards):
    print("\n=== 开始绘制消融实验对比图 (论文 Fig. 8 对标版) ===")
    
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 严格对齐论文 Fig. 8 的配色和线型
    styles = {
        0.99: {'color': '#1f77b4', 'linestyle': '-',  'label': r'$\gamma = 0.99$'},
        0.7:  {'color': '#ff7f0e', 'linestyle': '--', 'label': r'$\gamma = 0.7$'},
        0.5:  {'color': '#2ca02c', 'linestyle': '-.', 'label': r'$\gamma = 0.5$ (Optimal)'}
    }
    
    for gamma, rewards in all_rewards.items():
        smoothed_rewards = smooth(rewards, weight=0.95) 
        
        ax.plot(smoothed_rewards, 
                color=styles[gamma]['color'], 
                linestyle=styles[gamma]['linestyle'], 
                linewidth=2.0, 
                label=styles[gamma]['label'])

    ax.set_title("Rewards comparison between different discount factor", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Episodes", fontsize=12, fontweight='bold')
    ax.set_ylabel("Rewards", fontsize=12, fontweight='bold')
    
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, 3000)
    
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax.grid(True, linestyle='-', color='lightgray', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig("WTSN_Ablation_Gamma_PaperStyle.png", dpi=300)
    print("[*] 论文风格消融图已保存为 WTSN_Ablation_Gamma_PaperStyle.png！")
    plt.show()


if __name__ == "__main__":
    run_ablation_study()
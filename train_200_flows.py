import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 暴力解决 PyTorch 与画图库的 OMP 冲突
import torch
import numpy as np
# ... 后面的 import 保持不变
import torch
import numpy as np
import matplotlib.pyplot as plt

from envs.wtsn_env import WTSNEnv
from agents.action_mapper import ActionMapper
from agents.sac_fso import SAC_FSO_Agent
from utils.replay_buffer import ConstraintReplayBuffer

def train():
    print("=== 初始化 WTSN SAC-FSO 训练引擎 ===")
    
    # 1. 初始化环境与映射器
    env = WTSNEnv()
    mapper = ActionMapper(num_links=env.config["num_links"])
    
    # 获取状态维度和动作维度
    dummy_state = env.reset()
    state_dim = len(dummy_state)
    num_flows = env.num_flows
    action_dim = num_flows * 2 
    
    print(f"[*] 状态维度: {state_dim}, 动作流数量: {num_flows}")

    # 2. 初始化超参数 (对应原论文 Table 1)
    config = {
        "lr": 3e-4,
        "gamma": 0.5,
        "tau": 0.005,
    }
    batch_size = 256           # 
    max_episodes = 3000        # 
    start_training_size = 256  # 
    
    # 3. 实例化 Agent 和 经验池
    agent = SAC_FSO_Agent(state_dim, num_flows, config)
    replay_buffer = ConstraintReplayBuffer(state_dim, action_dim, max_size=int(1e5))
    
    # 记录日志的列表
    rewards_history = []
    dmax_history = []
    valid_count = 0
    
    print("\n>>> 开始训练")
    
    # 4. 主训练循环
    for ep in range(1, max_episodes + 1):
        state = env.reset()
        
        # [步骤 A] Agent 输出连续动作 [0, 1]
        continuous_action = agent.select_action(state)
        
        # [步骤 B] Mapper 将连续动作转为离散的链路和时隙
        # Mapper 接收 batch 维度，所以加一层 unsqueeze
        continuous_action_tensor = torch.FloatTensor(continuous_action).unsqueeze(0)
        discrete_action = mapper.map_action(continuous_action_tensor, env.flows)[0].numpy()
        
        # [步骤 C] 与环境交互
        D_jk, reward, done, info = env.step(discrete_action)
        # 获取最新的 state
        next_state = env._get_state() if hasattr(env, '_get_state') else state 
        
        # [步骤 D] 带约束过滤的经验存储
        is_valid = info.get("valid", False)
        if is_valid:
            valid_count += 1
            replay_buffer.add(state, continuous_action, reward, next_state, done, info)
            
        # [步骤 E] 如果缓冲池的合法数据足够，开始网络更新
        if replay_buffer.size > start_training_size:
            # 强化利用：每次环境走一步，我们让网络在历史经验池里抽样学习 2 次
            for _ in range(2):
                critic_loss, actor_loss = agent.update(replay_buffer, batch_size)
            
        # 记录日志 (为了画图，即使是非法的也记录，这样能看出探索过程)
        rewards_history.append(reward)
        dmax_history.append(info["D_max"])
        
        # 打印进度 (每 100 轮汇报一次)
        if ep % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            min_dmax = np.min(dmax_history[-100:])
            print(f"Episode: {ep:4d} | 近100轮均Reward: {avg_reward:>8.4f} | 历史最低 D_max: {min_dmax:>6.3f} ms | 缓冲池样本数: {replay_buffer.size}")

    print("\n=== 训练结束 ===")
    print(f"总计找到合法调度方案次数: {valid_count}")
    print(f"全局最优 D_max: {np.min(dmax_history):.4f} ms")
    

    # ========================================================
    # 【新增】Time Cost 推理耗时测试模块
    # ========================================================
    import time
    print("\n=== 开始测试 SAC-FSO 推理时间 (Time Cost) ===")
    
    # 随机重置一个全新的环境状态来测试
    test_state = env.reset()
    
    # 记录开始时间
    start_time = time.time()
    
    # 1. 神经网络大脑瞬间思考 (输出连续动作)
    continuous_action = agent.select_action(test_state)
    
    # 2. 动作映射器将连续动作转为离散排班
    continuous_action_tensor = torch.FloatTensor(continuous_action).unsqueeze(0)
    discrete_action = mapper.map_action(continuous_action_tensor, env.flows)[0].numpy()
    
    # 记录结束时间
    end_time = time.time()
    
    time_cost = end_time - start_time
    print(f"[*] 当前流数规模: {env.num_flows}")
    print(f"[*] SAC-FSO 单次在线推理耗时: {time_cost:.6f} 秒")
    # ========================================================

    # 5. 绘制收敛曲线 (复现原论文 Fig 9 的雏形)
    plot_results(rewards_history, dmax_history)

def plot_results(rewards, dmaxs):
    # ====== 新增截断逻辑：只取前 3000 轮对齐原论文 ======
    max_plot_episodes = 3000
    rewards = rewards[:max_plot_episodes]
    dmaxs = dmaxs[:max_plot_episodes]
    # ====================================================

    # 平滑处理函数，让曲线更好看
    def smooth(data, weight=0.9):
        last = data[0]
        smoothed = []
        for point in data:
            smoothed_val = last * weight + (1 - weight) * point
            smoothed.append(smoothed_val)
            last = smoothed_val
        return smoothed

    plt.figure(figsize=(12, 5))
    
    # 图1：Reward 曲线
    plt.subplot(1, 2, 1)
    plt.plot(rewards, alpha=0.3, color='#a0b0ff', label='Raw Reward') 
    plt.plot(smooth(rewards), color='darkblue', linewidth=2.5, label='Smoothed Reward')
    plt.title("Training Rewards (SAC-FSO)")
    plt.xlabel("Episodes")
    plt.ylabel("Reward")
    plt.xlim(0, max_plot_episodes) # 锁死 X 轴显示范围为 0-3000
    plt.legend()
    
    # 图2：D_max 曲线
    plt.subplot(1, 2, 2)
    # 过滤掉非法动作造成的 99.9，只看合法的 D_max 下降趋势
    valid_dmax = [d for d in dmaxs if d < 10.0] 
    if len(valid_dmax) > 0:
        plt.plot(valid_dmax, alpha=0.4, color='orange', label='Valid D_max')
        plt.plot(smooth(valid_dmax), color='red', linewidth=2.5, label='Smoothed D_max')
    plt.title("Max Slot Occupation (Lower is better)")
    plt.xlabel("Valid Allocations")
    plt.ylabel("D_max (ms)")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("training_curve.png", dpi=300) # 提高保存分辨率
    print(f"\n[*] 训练曲线已截断至 {max_plot_episodes} 轮")
    plt.show()

if __name__ == "__main__":
    train()
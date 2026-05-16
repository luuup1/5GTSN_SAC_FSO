import numpy as np
import torch
from envs.wtsn_env import WTSNEnv
from envs.flow_data import generate_large_scale_flows
from agents.action_mapper import ActionMapper
from agents.sac_fso import SAC_FSO_Agent

def evaluate_acceptance_rate():
    print("=== 开始 Acceptance Rate (接受率) 极限测试 ===")
    
    flow_scales = [10, 30, 50, 80, 100]  # 测试五种不同规模的流量
    test_episodes = 100          # 每种规模，测试 100 种不同的随机拓扑
    
    acceptance_rates = []
    
    # 模拟环境配置
    config = {"lr": 3e-4, "gamma": 0.5, "tau": 0.005}
    
    for num_flows in flow_scales:
        print(f"\n[*] 正在测试规模: {num_flows} 个流...")
        success_count = 0
        
        for test_idx in range(test_episodes):
            # 1. 动态生成【全新】的随机数据集 (不固定随机种子)
            # 为了体现随机性，这里我们直接生成随机流
            flows = generate_random_flows(num_flows, seed=test_idx)
            
            # 2. 初始化独立环境和映射器
            env = WTSNEnv()
            env.flows = flows
            env.num_flows = num_flows
            mapper = ActionMapper(num_links=env.config["num_links"])
            
            # 3. 实例化 Agent (这里模拟智能体的单次探索能力)
            state_dim = len(env.reset())
            agent = SAC_FSO_Agent(state_dim, num_flows, config)
            
            # 4. Agent 尝试给出调度动作
            state = env.reset()
            continuous_action = agent.select_action(state)
            
            # 5. 动作映射与环境检验
            continuous_action_tensor = torch.FloatTensor(continuous_action).unsqueeze(0)
            discrete_action = mapper.map_action(continuous_action_tensor, env.flows)[0].numpy()
            
            D_jk, reward, done, info = env.step(discrete_action)
            
            # 6. 统计是否找到了合法解 (D_max <= 0.8ms)
            if info.get("valid", False):
                success_count += 1
                
        # 计算该规模下的接受率
        rate = (success_count / test_episodes) * 100
        acceptance_rates.append(rate)
        print(f">>> 规模 {num_flows} 的调度成功率 (Acceptance Rate): {rate}%")
        
    # 打印最终结果供画图使用
    print("\n=== 测试完成！可以用于绘图的数据 ===")
    print(f"Flow Sizes: {flow_scales}")
    print(f"SAC-FSO Acceptance Rates (%): {acceptance_rates}")

def generate_random_flows(num_flows, seed):
    """为每一次测试生成独一无二的随机流 (极限压测版)"""
    np.random.seed(seed)
    flows = []
    periods = [1, 2, 3, 6]
    for i in range(num_flows):
        T = np.random.choice(periods)
        
        # === 核心修改：移除 scale_factor ===
        # 我们将每个包在 2.4GHz 的基础传输时延固定在 0.10 ~ 0.15 ms 之间
        # 这意味着一个 0.8ms 的槽位，极限状态下最多只能塞下 5~7 个这样的包
        delay_24g = np.random.uniform(0.10, 0.15) 
        
        # 5G 和 6G 频段速率更快，时延等比例缩小
        delay_5g = delay_24g * 0.65
        delay_6g = delay_24g * 0.55
        
        flows.append({"id": i, "T": int(T), "d": [delay_24g, delay_5g, delay_6g]})
    return flows

if __name__ == "__main__":
    evaluate_acceptance_rate()
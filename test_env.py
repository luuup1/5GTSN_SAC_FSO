import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


import numpy as np
from envs.wtsn_env import WTSNEnv
def test_environment():
    print("=== 开始 WTSN 环境引擎冒烟测试 ===\n")
    
    # 1. 实例化环境
    env = WTSNEnv()
    print(f"成功加载环境！共 {env.num_flows} 个数据流，超周期 {env.config['hyper_period']}ms，最大容量阈值 {env.config['W']}ms。")
    
    # 2. 生成一组合法的随机动作 (遵守偏移量小于周期的基础规则)
    action_matrix = np.zeros((env.num_flows, 2))
    for i, flow in enumerate(env.flows):
        link_idx = np.random.randint(0, env.config["num_links"]) # 随机选择链路 0, 1, 2
        offset = np.random.randint(0, flow["T"])                 # 偏移量 0 到 T-1
        action_matrix[i] = [link_idx, offset]
        
    print("\n>>> [生成的随机动作矩阵 (链路索引, 时隙偏移)]:")
    print(action_matrix)
    
    # 3. 将动作送入环境
    print("\n>>> [执行 env.step(action_matrix)]...")
    D_jk, reward, done, info = env.step(action_matrix)
    
    # 4. 打印校验结果
    print("\n=== 测试结果报告 ===")
    print(f"1. 动作是否合法 (Valid) : {info['valid']}")
    print(f"2. 最大时隙占用 (D_max) : {info['D_max']} ms")
    print(f"3. 获得奖励值   (Reward): {reward:.4f}")
    print(f"4. 回合是否结束 (Done)  : {done}")
    
    print("\n>>> [最终时隙占用矩阵 D_jk (行=链路, 列=时隙)]:")
    np.set_printoptions(precision=3, suppress=True) # 格式化输出，保留3位小数
    print(D_jk)

import torch
from agents.action_mapper import ActionMapper
from envs.wtsn_env import WTSNEnv

def test_action_mapper():
    print("\n=== 开始 Action Mapper 测试 ===")
    env = WTSNEnv()
    mapper = ActionMapper(num_links=env.config["num_links"])
    
    # 模拟 Actor 神经网络输出了一批数据: Batch Size = 2, 共有 10 个流，每个流 2 个参数 [0, 1]
    # 我们故意造几个极端值 (0.0, 0.999, 0.5) 看看会不会越界报错
    dummy_continuous_action = torch.tensor([
        # Batch 1 (模拟全是下边界或中间值)
        [[0.0, 0.0], [0.49, 0.49], [0.5, 0.5], [0.0, 0.0], [0.0, 0.0], 
         [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        # Batch 2 (模拟全是逼近 1.0 的上边界，测试越界保护)
        [[0.999, 0.999], [0.999, 0.999], [0.999, 0.999], [0.999, 0.999], [0.999, 0.999], 
         [0.999, 0.999], [0.999, 0.999], [0.999, 0.999], [0.999, 0.999], [0.999, 0.999]]
    ])
    
    mapped_action = mapper.map_action(dummy_continuous_action, env.flows)
    
    print("\n>>> 神经网络原始输出 (Batch 2):")
    print(dummy_continuous_action[1])
    
    print("\n>>> Mapper转换后的离散动作 (Batch 2):")
    print(mapped_action[1])
    print("\n请检查：第 2 列的时隙偏移，是否严格 < 对应流的周期 T（T从上往下依次是1,2,3,6,2,3,1,6,1,2）？如果是，说明映射器完美！")

if __name__ == "__main__":
    test_action_mapper()

# if __name__ == "__main__":
#     # 执行 3 次随机测试，观察不同动作下的环境反馈
#     for test_idx in range(1, 4):
#         print(f"\n" + "="*40)
#         print(f"        第 {test_idx} 次随机测试")
#         print("="*40)
#         test_environment()
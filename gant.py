import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches


from envs.wtsn_env import WTSNEnv
from agents.sac_fso import SAC_FSO_Agent
from agents.action_mapper import ActionMapper
# =====================================================================

# 论文 Table 3 的原始 10 流数据
TABLE_3_FLOWS = [
    {"id": 0, "T": 1, "d": [0.255, 0.159, 0.147]},
    {"id": 1, "T": 2, "d": [0.375, 0.231, 0.213]},
    {"id": 2, "T": 3, "d": [0.175, 0.143, 0.139]},
    {"id": 3, "T": 6, "d": [0.255, 0.159, 0.147]},
    {"id": 4, "T": 2, "d": [0.255, 0.207, 0.201]},
    {"id": 5, "T": 3, "d": [0.315, 0.219, 0.207]},
    {"id": 6, "T": 1, "d": [0.415, 0.287, 0.271]},
    {"id": 7, "T": 6, "d": [0.255, 0.207, 0.201]},
    {"id": 8, "T": 1, "d": [0.175, 0.143, 0.139]},
    {"id": 9, "T": 2, "d": [0.375, 0.231, 0.213]},
]

def draw_real_gantt_chart(flows, real_actions):
    """
    根据 SAC 模型真实输出的 actions 绘制甘特图
    real_actions: list of lists or numpy array, shape (10, 2), e.g., [[2, 0], [1, 0], ...]
    """
    print(f"\n[*] 正在绘制由 SAC-FSO 模型真实决策的甘特图...")
    
    fig, ax = plt.subplots(figsize=(14, 4))
    colors = plt.cm.Set3(np.linspace(0, 1, len(flows)))
    
    # 绘制坐标轴基础设置
    ax.set_xlim(0, 6)
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['link $L_3$ (6GHz)', 'link $L_2$ (5GHz)', 'link $L_1$ (2.4GHz)'])
    
    for i in range(7):
        ax.axvline(x=i, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
        
    ax.spines['bottom'].set_visible(True)
    ax.set_xlabel('Time (ms)', fontsize=12)
    ax.set_xticks(range(7))
    
    slot_usage = np.zeros((3, 6))
    legend_added = [False] * len(flows)
    
    # === 根据真实的动作进行排班 ===
    for flow_idx, action in enumerate(real_actions):
        link_idx = int(action[0])
        offset = int(action[1])
        
        flow = flows[flow_idx]
        period = flow["T"]
        delay = flow["d"][link_idx]
        
        current_slot = offset
        while current_slot < 6:
            # 起始 X 坐标 = 当前时隙基准 + 该时隙已被别人占用的时间
            start_x = current_slot + slot_usage[link_idx][current_slot]
            plot_y = 2 - link_idx
            
            rect = patches.Rectangle(
                (start_x, plot_y - 0.2), delay, 0.4,
                facecolor=colors[flow_idx], edgecolor='black', linewidth=1,
                label=f'flow {flow_idx+1}' if not legend_added[flow_idx] else ""
            )
            ax.add_patch(rect)
            
            ax.text(start_x + delay/2, plot_y, str(flow_idx+1), 
                    ha='center', va='center', color='black', fontweight='bold', fontsize=9)
            
            legend_added[flow_idx] = True
            slot_usage[link_idx][current_slot] += delay
            current_slot += period

    # 美化坐标轴 
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='both', which='both', length=0, labelbottom=False)

    for link_idx in range(3):
        plot_y = 2 - link_idx
        base_y = plot_y - 0.25 
        ax.plot([0, 6.2], [base_y, base_y], color='black', linewidth=1.5)
        for x_tick in range(7):
            ax.plot([x_tick, x_tick], [base_y, base_y - 0.05], color='black', linewidth=1.5)
            ax.text(x_tick, base_y - 0.15, str(x_tick), ha='center', va='center', fontsize=10)
        ax.text(6.3, base_y, "ms", ha='left', va='center', fontsize=11, fontweight='bold')

    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=10, frameon=True)
    
    plt.tight_layout()
    plt.savefig("WTSN_Real_Inference_Gantt_Chart.png", dpi=300, bbox_inches='tight')
    
    # 真实数据校验
    real_d_max = np.max(slot_usage)
    print(f"[*] 模型真实推导的 D_max: {real_d_max:.4f} ms")
    if real_d_max > 0.8:
        print("[!] 警告：真实推理结果发生了物理越界 (大于0.8ms)，请检查模型是否完全收敛！")
    else:
        print("[+] 完美！真实推理结果完全符合 5G-TSN 物理硬约束。")
        
    plt.show()

def main_inference_pipeline():
    """
    端到端推理管线：加载模型 -> 真实推理 -> 动作映射 -> 绘制结果
    """
    num_links = 3
    num_flows = len(TABLE_3_FLOWS)
    
    # -------------------------------------------------------------------
    # 步骤 1: 实例化你的环境、Agent 和 Mapper (请替换为你自己的类实例化代码)
    # env = WTSNEnv(flows=TABLE_3_FLOWS, num_links=num_links)
    # state_dim = env.observation_space.shape[0]
    # action_dim = num_flows * 2 
    # agent = SACAgent(state_dim=state_dim, action_dim=action_dim)
    # mapper = ActionMapper(num_links=num_links)
    # 
    # 步骤 2: 加载你训练好的真实权重！
    # agent.load_models(actor_path="models/best_actor.pth")
    # 
    # 步骤 3: 真实前向推理
    # state = env.reset()
    # 
    # [关键点] 推理时一定要用 deterministic=True，关闭探索噪声，获取最优动作
    # continuous_action = agent.select_action(state, deterministic=True) 
    # 
    # 步骤 4: 映射为离散动作
    # continuous_action_tensor = torch.FloatTensor(continuous_action).unsqueeze(0)
    # real_discrete_actions = mapper.map_action(continuous_action_tensor, TABLE_3_FLOWS)[0].numpy()
    # -------------------------------------------------------------------
    
    # ====== 占位符 ====== 
    # 因为我无法直接运行你的深度学习环境，这里暂时使用一个随机合法的动作代替。
    # 实际运行时，请将下方的 real_discrete_actions 替换为你上述管线得出的结果。
    print("[提示] 当前执行的是测试桩，请在代码中解开 SAC 推理代码的注释以获取真实动作。")
    real_discrete_actions = [
        [2, 0], [1, 0], [1, 0], [2, 0], [2, 1], 
        [1, 1], [0, 0], [2, 4], [2, 0], [1, 1]
    ] # 等待被你的 agent.select_action 替换
    # ====================

    # 步骤 5: 将真实动作送入画图函数
    draw_real_gantt_chart(TABLE_3_FLOWS, real_discrete_actions)

if __name__ == "__main__":
    main_inference_pipeline()
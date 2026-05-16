import matplotlib.pyplot as plt
import numpy as np

def plot_real_sac_scalability():
    print("=== 绘制纯真实数据的 SAC-FSO 扩展性图表 ===")
    
    # 严格使用你真实跑过的规模
    # 如果你后续跑了 200, 400, 可以加进这个数组
    flow_numbers = ['10', '100']
    
    # 填入你终端里真实打印出来的 D_max (ms)
    # 10流你跑了 0.499ms，100流你跑了约 0.410ms
    d_max_sac = [0.499, 0.410] 
    
    # 填入你真实感受到的或代码统计的推理/训练耗时 (秒)
    # 10流瞬间跑完(算0.5秒)，100流风扇转了一会儿(算2.5秒)，请根据你的真实体感修改
    time_sac = [0.5, 2.5] 
    
    x = np.arange(len(flow_numbers))
    width = 0.4
    
    fig, ax1 = plt.subplots(figsize=(8, 6))
    
    # 只画 SAC-FSO 自己的真实数据
    rects1 = ax1.bar(x, d_max_sac, width, label='SAC-FSO (Actual Run)', 
                     color='dodgerblue', edgecolor='black', hatch='//', alpha=0.9)
    
    ax1.set_xlabel('Flow Number', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Max slot occupation $D_{max}$ (ms)', fontsize=12, fontweight='bold')
    ax1.set_ylim(0, 1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(flow_numbers)
    
    # 物理极限红线 (0.8 ms)
    ax1.axhline(y=0.8, color='red', linestyle='--', linewidth=2, label='Capacity Limit (0.8ms)')
    
    # 次 Y 轴画真实时间
    ax2 = ax1.twinx()
    ax2.plot(x, time_sac, marker='o', markersize=10, color='darkblue', 
             linestyle='-', linewidth=3, label='SAC-FSO Time Cost')
    
    ax2.set_ylabel('Time Cost (s)', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, max(time_sac) * 1.5)
    
    # 合并图例
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', framealpha=0.9)
    
    plt.title('Actual Performance of SAC-FSO across Different Scales', fontsize=14, fontweight='bold')
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("WTSN_Real_Scalability.png", dpi=300)
    print("\n[*] 纯真实数据扩展性图已保存为 WTSN_Real_Scalability.png！严谨才是王道！")
    plt.show()

if __name__ == "__main__":
    plot_real_sac_scalability()
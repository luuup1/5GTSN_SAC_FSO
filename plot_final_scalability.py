import matplotlib.pyplot as plt
import numpy as np

def plot_three_bars_scalability():
    print("=== 绘制终极版 SAC-FSO 扩展性图表 [10, 100, 200] ===")
    
    flow_numbers = ['10', '100', '200']
    
    # =========================================
    # ==========================================
    d_max_sac = [0.499, 0.2429, 0.2330]   #  D_max (ms)
    time_sac  = [0.002, 0.0041, 0.0096]     # 耗时 (秒)
    
    x = np.arange(len(flow_numbers))
    width = 0.4
    
    fig, ax1 = plt.subplots(figsize=(9, 6))
    
    # 绘制 D_max 柱状图
    rects1 = ax1.bar(x, d_max_sac, width, label='SAC-FSO (Actual Run)', 
                     color='dodgerblue', edgecolor='black', hatch='//', alpha=0.9)
    
    ax1.set_xlabel('Flow Number', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Max slot occupation $D_{max}$ (ms)', fontsize=13, fontweight='bold')
    ax1.set_ylim(0, 1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(flow_numbers, fontsize=11)
    
    # 物理极限红线
    ax1.axhline(y=0.8, color='red', linestyle='--', linewidth=2.5, label='Capacity Limit (0.8ms)')
    
    # 绘制 Time Cost 折线图
    ax2 = ax1.twinx()
    ax2.plot(x, time_sac, marker='o', markersize=11, color='darkblue', 
             linestyle='-', linewidth=3, label='SAC-FSO Time Cost')
    
    ax2.set_ylabel('Time Cost (s)', fontsize=13, fontweight='bold')
    ax2.set_ylim(0, max(time_sac) * 1.5)
    
    # 合并图例
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', fontsize=11, framealpha=0.9)
    
    # 添加数值标签 
    for i, v in enumerate(d_max_sac):
        ax1.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    plt.title('Scalability Performance of SAC-FSO across Different Scales', fontsize=15, fontweight='bold', pad=15)
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    
    plt.tight_layout()
    plt.savefig("WTSN_Final_Scalability_200.png", dpi=300)
    print("\n[*] 终极版扩展性图表已保存为 WTSN_Final_Scalability_200.png！")
    plt.show()

if __name__ == "__main__":
    plot_three_bars_scalability()
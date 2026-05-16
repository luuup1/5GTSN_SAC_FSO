import matplotlib.pyplot as plt
import numpy as np

def plot_real_acceptance_rate():
    print("=== 绘制 SAC-FSO 接受率压测曲线 ===")
    

    flow_numbers = [10, 30, 50, 80, 100]
    acceptance_rates = [100.0, 23.0, 0.0, 0.0, 0.0]
    
    plt.figure(figsize=(8, 6))
    
    # 绘制真实曲线
    plt.plot(flow_numbers, acceptance_rates, marker='o', markersize=10, 
             linewidth=3, color='crimson', label='SAC-FSO (Actual Run)')
    
    # 画一条物理饱和区的警告阴影
    plt.axvspan(40, 100, color='gray', alpha=0.15, label='Physical Saturation Zone')
    
    plt.title('Acceptance Rate under Network Saturation Stress Test', fontsize=14, fontweight='bold')
    plt.xlabel('Number of Flows (Fixed Payload Size)', fontsize=12, fontweight='bold')
    plt.ylabel('Acceptance Rate (%)', fontsize=12, fontweight='bold')
    
    plt.ylim(-5, 105)
    plt.xlim(5, 105)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='upper right', fontsize=11)
    
    # 在 30 流的关键拐点加上数据标签
    plt.annotate('23.0%', xy=(30, 23), xytext=(35, 30),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6),
                 fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig("WTSN_Real_Acceptance_Rate.png", dpi=300)
    print("\n[*] 真实压测曲线已保存为 WTSN_Real_Acceptance_Rate.png！")
    plt.show()

if __name__ == "__main__":
    plot_real_acceptance_rate()
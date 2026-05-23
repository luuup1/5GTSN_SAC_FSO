"""
envs/flow_data.py — 5G-TSN 多频段数据流模型

核心变更（对比原WiFi版）：
1. 新增终端位置模型（距离基站的距离）
2. 三个频段差异化：900MHz / 2.1GHz / 3.5GHz（n78）
3. 基于距离和频率的简化CQI模拟
4. PRB资源池定义（频域资源维度）
5. 保留等时性约束和超周期概念

3GPP参考规范：TS 38.101-1, TS 38.211, TS 38.214
"""
import numpy as np

# ============================================================
# 一、频段参数定义（基于3GPP TS 38.101-1）
# ============================================================
# 注意：为防止与原版CONFIG冲突，这里用大写 BAND_CONFIGS
BAND_CONFIGS = {
    "n8_900MHz": {
        "band_name": "n8 (900MHz)",
        "scs_khz": 15,               # 子载波间隔 15kHz
        "numerology_mu": 0,          # μ=0
        "slot_duration_ms": 1.0,     # 时隙长 1ms
        "channel_bw_mhz": 10,        # 信道带宽 10MHz
        "prb_count": 52,             # 10MHz下PRB数量 ≈ 52
        "num_prb_groups": 4,         # 划分为4个PRB组（每组≈13个PRB）
        "base_delay_us": 50,         # 基准传输时延（us级，后续加比例）
        "max_distance_km": 3.0,      # 最大有效覆盖 3km
    },
    "n1_2_1GHz": {
        "band_name": "n1 (2.1GHz)",
        "scs_khz": 30,               # 子载波间隔 30kHz
        "numerology_mu": 1,          # μ=1
        "slot_duration_ms": 0.5,     # 时隙长 0.5ms
        "channel_bw_mhz": 20,        # 信道带宽 20MHz
        "prb_count": 106,            # 20MHz下PRB数量 ≈ 106
        "num_prb_groups": 6,         # 划分为6个PRB组（每组≈18个PRB）
        "base_delay_us": 30,
        "max_distance_km": 1.5,
    },
    "n78_3_5GHz": {
        "band_name": "n78 (3.5GHz)",
        "scs_khz": 30,               # 子载波间隔 30kHz
        "numerology_mu": 1,          # μ=1
        "slot_duration_ms": 0.5,     # 时隙长 0.5ms
        "channel_bw_mhz": 40,        # 信道带宽 40MHz
        "prb_count": 216,            # 40MHz下PRB数量 ≈ 216
        "num_prb_groups": 8,         # 划分为8个PRB组（每组≈27个PRB）
        "base_delay_us": 20,
        "max_distance_km": 1.0,
    },
}

BAND_KEYS = ["n8_900MHz", "n1_2_1GHz", "n78_3_5GHz"]  # 确定顺序
NUM_BANDS = len(BAND_KEYS)

# ============================================================
# 一.b  CQI→每RB字节映射（基于论文 Table 1）
# ============================================================
# 论文 Table 1: 3级SINR范围 → 调制方式 → 每RB字节数
# 这里将CQI 1-15映射到对应的SINR范围
# CQI 1-5  → SINR<10dB  → QPSK     → 4 bits/symbol → 84 bytes/RB
# CQI 6-10 → 10-20dB    → 16-QAM   → 12 bits/symbol → 252 bytes/RB
# CQI 11-15 → >20dB     → 64-QAM   → 20 bits/symbol → 420 bytes/RB
CQI_TO_BYTES_PER_RB = {
    "low": 84,     # CQI 1-5
    "mid": 252,    # CQI 6-10
    "high": 420,   # CQI 11-15
}

def cqi_to_bytes_per_rb(cqi_value):
    """CQI值 → 每RB承载字节数（论文Table 1三级映射）"""
    if cqi_value <= 5:
        return CQI_TO_BYTES_PER_RB["low"]
    elif cqi_value <= 10:
        return CQI_TO_BYTES_PER_RB["mid"]
    else:
        return CQI_TO_BYTES_PER_RB["high"]


def compute_max_throughput_per_hyperperiod():
    """
    计算一个超周期(6ms)内的理论最大吞吐量(bytes).
    假设所有PRB组满配且使用最高阶调制(64-QAM, 420 bytes/RB).
    """
    total = 0
    for bk in BAND_KEYS:
        bc = BAND_CONFIGS[bk]
        prb_groups = bc["num_prb_groups"]
        pbg = bc["prb_count"] // bc["num_prb_groups"]
        slot_ms = bc["slot_duration_ms"]
        num_slots_in_hyperperiod = int(6.0 / slot_ms)
        cap = prb_groups * pbg * CQI_TO_BYTES_PER_RB["high"] * num_slots_in_hyperperiod
        total += cap
    return total

# ============================================================
# 二、全局仿真配置（与原版兼容的超参数 + 5G新增参数）
# ============================================================
CONFIG = {
    # ---- 原有参数（保持兼容） ----
    "hyper_period": 6,               # 超周期 6ms
    "slot_unit": 1,                  # 时隙单位 1ms（用于TSN侧等时性展开）
    "num_slots": 6,                  # 超周期内时隙数
    "W": 0.8,                        # 单时隙容量上限 (ms)

    # ---- 5G新增参数 ----
    "num_bands": NUM_BANDS,          # 频段数 3
    "band_keys": BAND_KEYS,          # 频段键名列表
    "band_configs": BAND_CONFIGS,    # 频段参数字典

    # 统一的时间分辨率（mini-slot级）
    # 900MHz slot=1ms, 2.1GHz/3.5GHz slot=0.5ms
    # 取最小公约：0.5ms 为基本时间单元
    "base_time_unit_ms": 0.5,        # 基本时间单元 0.5ms
    "num_time_units": 12,            # hyper_period / base_time_unit = 12

    # 最大PRB组数（用于神经网络的固定维度）
    "max_prb_groups": 8,             # 取三个频段中最大的num_prb_groups

    # 奖励函数参数
    # 三分量加权: r = α·r_Dmax + β·r_throughput + γ·r_latency
    # α=0.1: D_max由硬约束自动控制,不须过度奖励
    # β=0.6: 吞吐量是核心目标,鼓励填满资源格
    # γ=0.3: 时延可靠性
    "reward_alpha": 0.1,           # D_max 分量权重（降低,避免保守）
    "reward_beta": 0.6,            # 吞吐量分量权重（提升,鼓励填满）
    "reward_gamma": 0.3,           # 时延可靠性分量权重
    # 理论最大吞吐量（用于归一化，启动时动态计算）
    "theoretical_max_throughput": compute_max_throughput_per_hyperperiod(),
}


# ============================================================
# 三、流生成函数（5G多频段版）
# ============================================================
def generate_5g_flows(num_flows, seed=42, bs_location=0.0):
    """
    生成5G多频段环境下的随机数据流

    参数:
        num_flows: 流数量
        seed: 随机种子
        bs_location: 基站位置（默认0）

    返回:
        flows: 流列表，每个流包含:
            - id: 流编号
            - T: 周期（ms）
            - terminal_distance: 终端到基站距离（km）
            - terminal_type: 终端类型 ('near'/'mid'/'far')
            - packet_size_bits: 包大小（bits）
            - delay_requirement: 时延要求（ms）
            - cqi_per_band: 三个频段的CQI值
            - base_delay_ms: 各频段的基础传输时延（ms）
    """
    np.random.seed(seed)

    # 终端距离分层（半径 0~500m）
    distances = np.random.uniform(0.01, 0.5, size=num_flows)  # km

    periods = [1, 2, 3, 6]  # ms

    # 负载等比缩放（与原版逻辑一致）
    # 10流时 delay ≈ 0.3ms (留充足余量让SAC探索), 100流时 delay ≈ 0.03ms
    delay_scale = 3.0 / num_flows

    flows = []
    for i in range(num_flows):
        T = np.random.choice(periods)
        dist_km = float(distances[i])

        # --- 确定终端类型 ---
        if dist_km < 0.15:
            terminal_type = "near"
        elif dist_km < 0.35:
            terminal_type = "mid"
        else:
            terminal_type = "far"

        # --- 模拟CQI（Channel Quality Indicator, 范围 1~15）---
        # CQI随距离增加而下降，随频率升高而下降
        cqi_per_band = {}
        for bk in BAND_KEYS:
            bc = BAND_CONFIGS[bk]
            # 简化路径损耗模拟：CQI与距离和频率成反比
            # 频段中心频率（GHz）
            freq_map = {"n8_900MHz": 0.9, "n1_2_1GHz": 2.1, "n78_3_5GHz": 3.5}
            freq_ghz = freq_map[bk]
            # 基准CQI 15，路径损耗因子：距离×频率×8
            # 系数8确保远距离(>0.4km)终端在3.5GHz的CQI显著下降
            # 示例: 0.5km@3.5GHz→CQI=1(QPSK), 0.5km@900MHz→CQI=11(64-QAM)
            path_loss_factor = dist_km * freq_ghz * 8.0
            cqi = max(1, min(15, int(15 - path_loss_factor)))
            cqi_per_band[bk] = cqi

        # --- 计算各频段的基础传输时延（v3 修正版）---
        # 每个频段的delay独立基于该频段的CQI计算，实现距离-频段匹配:
        #   近距离终端 → 高频段 CQI 高 → delay 低 → 应选高频
        #   远距离终端 → 高频段 CQI 低 → delay 高 → 应选低频
        # bandwidth factor: 900MHz=10MHz(基准), 2.1GHz=20MHz(0.6x), 3.5GHz=40MHz(0.4x)
        bw_factor = [1.0, 0.6, 0.4]
        base_delay_ms_list = []
        for b_idx, bk in enumerate(BAND_KEYS):
            cqi_val = cqi_per_band[bk]
            bprb = cqi_to_bytes_per_rb(cqi_val)  # 该频段该距离下的每RB字节数
            # delay ∝ 1/bytes_per_rb × bandwidth_factor
            # 420 = 最高阶调制(64-QAM)的字节/RB，用做归一化分母
            raw_delay = delay_scale * (420.0 / bprb) * bw_factor[b_idx]
            base_delay_ms_list.append(raw_delay)

        # --- 生成随机包大小（按比例缩放）---
        packet_size_bits = int(np.random.uniform(5, 15) * delay_scale / 0.5 * 1000)

        # --- 时延要求（ms），与周期T成正比 ---
        delay_req = T * np.random.uniform(0.6, 0.95)

        flow = {
            "id": i,
            "T": int(T),
            "terminal_distance": dist_km,
            "terminal_type": terminal_type,
            "packet_size_bits": packet_size_bits,
            "delay_requirement": delay_req,
            "cqi_per_band": cqi_per_band,
            "delay": base_delay_ms_list,  # 三个频段的传输时延，索引对应BAND_KEYS
        }
        flows.append(flow)

    return flows


# ============================================================
# 四、默认数据集
# ============================================================
# 生成默认的100流数据集（用于快速测试）
TABLE_3_FLOWS = generate_5g_flows(100)

# 小规模10流数据集（用于单元测试和甘特图）
TABLE_3_FLOWS_10 = generate_5g_flows(10, seed=42)


# ============================================================
# 五、工具函数
# ============================================================
def get_prb_group_size(band_key):
    """获取每个PRB组的实际PRB数量"""
    bc = BAND_CONFIGS[band_key]
    return bc["prb_count"] // bc["num_prb_groups"]


def get_max_prb_groups():
    """获取所有频段中的最大PRB组数（用于固定维度）"""
    return CONFIG["max_prb_groups"]


def print_band_summary():
    """打印频段参数摘要"""
    print("=" * 60)
    print("5G多频段参数总览")
    print("=" * 60)
    for bk in BAND_KEYS:
        bc = BAND_CONFIGS[bk]
        print(f"\n[{bk}]")
        print(f"  频段: {bc['band_name']}")
        print(f"  子载波间隔: {bc['scs_khz']}kHz, μ={bc['numerology_mu']}")
        print(f"  时隙时长: {bc['slot_duration_ms']}ms")
        print(f"  信道带宽: {bc['channel_bw_mhz']}MHz")
        print(f"  PRB总数: {bc['prb_count']}")
        print(f"  PRB组数: {bc['num_prb_groups']} (每组~{bc['prb_count'] // bc['num_prb_groups']} PRB)")
        print(f"  最大覆盖: {bc['max_distance_km']}km")
    print()


if __name__ == "__main__":
    print_band_summary()
    flows = generate_5g_flows(10)
    print("10流样本（前3个）：")
    for f in flows[:3]:
        print(f"  流{f['id']}: T={f['T']}ms, 距离={f['terminal_distance']:.3f}km, "
              f"类型={f['terminal_type']}, CQI={f['cqi_per_band']}, 时延={[round(d,4) for d in f['delay']]}")

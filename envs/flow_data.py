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
    "reward_delta": 1.0,
    "reward_zeta": -5.0,
    "reward_mu": 5.0,
    "reward_util_eta": 0.3,          # PRB利用率奖励系数（新增）
    "reward_dist_lambda": 0.2,       # 距离-频段匹配惩罚系数（新增）
    "reward_idle_penalty": 0.1,      # 空闲PRB惩罚系数（新增）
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
            # 基准CQI 15，路径损耗因子：距离×频率
            path_loss_factor = dist_km * freq_ghz * 3.0
            cqi = max(1, min(15, int(15 - path_loss_factor)))
            cqi_per_band[bk] = cqi

        # --- 计算各频段的基础传输时延 ---
        # 核心公式: delay_ms = delay_scale × (1 / CQI_ratio) × (频段速率因子)
        delay_band0 = delay_scale * (15.0 / max(cqi_per_band[BAND_KEYS[0]], 1))  # 900MHz 基准
        delay_band1 = delay_band0 * 0.65   # 2.1GHz 更快
        delay_band2 = delay_band0 * 0.55   # 3.5GHz 最快
        base_delay_ms_list = [delay_band0, delay_band1, delay_band2]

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

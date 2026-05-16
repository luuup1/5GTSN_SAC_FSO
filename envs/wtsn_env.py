"""
envs/wtsn_env.py — 5G-TSN 多频段调度环境

核心变更（对比原WiFi版）:
1. 资源格从1D时隙 → 2D (PRB组 × 时间单元)
2. 三种频段差异化容量（PRB组数不同）
3. 三层约束检查（截止时间/PRB容量/等时性）
4. 奖励函数新增：PRB利用率奖励 + 距离-频段匹配惩罚
5. 状态空间扩展：包含终端距离、CQI、三维资源占用矩阵

3GPP参考: TS 38.214 (调度), TS 38.211 (帧结构)
"""
import numpy as np
import math
from envs.flow_data import BAND_CONFIGS, BAND_KEYS, CONFIG as FLOW_CONFIG


class WTSNEnv5G:
    """
    5G-TSN 多频段调度环境

    核心抽象:
    - 3个频段 (900MHz, 2.1GHz, 3.5GHz)
    - 每个频段 P_f 个 PRB 组（抽象资源单元）
    - 超周期 6ms，划分为 12 个时间单元 (0.5ms/unit)
    - 等时性约束：流周期 T 决定其重复间隔

    资源占用模型:
      O[f][t] = 在 频段f, 时间单元t 上 所有流的累计资源占用
      占用 = prb_count × delay，表示占用了多少 PRB-ms 的资源
      约束: O[f][t] ≤ P_f × W  (该频段该时间单元的总容量)
    """

    def __init__(self, flows=None, config=None):
        # 数据流
        self.flows = flows if flows else self._default_flows()
        self.num_flows = len(self.flows)

        # 配置
        self.config = config if config else FLOW_CONFIG

        # 频段参数
        self.band_keys = self.config["band_keys"]
        self.num_bands = len(self.band_keys)
        self.num_time_units = self.config["num_time_units"]
        self.base_time_unit = self.config["base_time_unit_ms"]
        self.W = self.config["W"]
        self.hyper_period = self.config["hyper_period"]

        # 各频段的PRB组数
        self.band_prb_groups = [
            BAND_CONFIGS[bk]["num_prb_groups"] for bk in self.band_keys
        ]
        self.max_prb_groups = self.config["max_prb_groups"]

        # 各频段总容量 (PRB-ms): P_f × W
        self.band_capacities = [
            p * self.W for p in self.band_prb_groups
        ]

        # ---- 状态维度计算 ----
        # flow params: N*4 (period, distance, delay_req, packet_bits)
        # cqi: N*3
        # occupancy matrix: 3 × 12 × 8 = 288 (flattened)
        self.flow_param_dim = self.num_flows * 4
        self.cqi_dim = self.num_flows * 3
        self.occ_dim = self.num_bands * self.num_time_units * self.max_prb_groups
        self.state_dim = self.flow_param_dim + self.cqi_dim + self.occ_dim

        # 内部状态
        self.current_occupancy = None  # 3D: [band, time_unit, prb_group]

        # 奖励函数参数
        self.delta = self.config["reward_delta"]
        self.zeta = self.config["reward_zeta"]
        self.mu = self.config["reward_mu"]
        self.util_eta = self.config["reward_util_eta"]
        self.dist_lambda = self.config["reward_dist_lambda"]

    # ========================================================
    # 重置
    # ========================================================
    def reset(self):
        """重置环境，清空所有资源占用"""
        shape = (self.num_bands, self.num_time_units, self.max_prb_groups)
        self.current_occupancy = np.zeros(shape, dtype=np.float32)
        return self._get_state()

    # ========================================================
    # 核心 step
    # ========================================================
    def step(self, action_matrix):
        """
        执行调度动作（与原版WiFi约束模型保持一致）

        action_matrix: shape (num_flows, 3)
          [:, 0] = 频段索引 (0-2)
          [:, 1] = 时间单元偏移 (0-11)
          [:, 2] = PRB组数量 (1~band_prb_groups)

        约束（与原版一致的三项检查 + PRB容量检查）:
          1. delay < period         ← 流的传输时延必须小于周期（原版已有）
          2. 边界有效性检查           ← 动作值域保护
          3. 等时性 + 容量检查        ← 累计 PRB-group 时延 ≤ W（原版 D_jk ≤ W 的推广）
          4. PRB组数 ≤ 频段总数      ← 5G新增的频域容量

        注意: 不加入 offset-based 截止时间约束（原版无此约束）
              900MHz 偶数偏移约束改为奖励惩罚而非硬阻断
        """
        # 深拷贝当前占用矩阵用于约束检查
        occupancy_test = self.current_occupancy.copy()
        is_valid = True
        alignment_violations = 0  # 记录900MHz对齐违规数

        for i, flow in enumerate(self.flows):
            band_idx = int(action_matrix[i, 0])
            offset = int(action_matrix[i, 1])
            prb_count = int(action_matrix[i, 2])

            period = flow["T"]
            delay = flow["delay"][band_idx]

            # ---- 约束检查 1: 传输时延 < 周期 (同原版) ----
            if delay >= period:
                is_valid = False
                break

            # ---- 约束检查 2: 频段有效性 ----
            if band_idx < 0 or band_idx >= self.num_bands:
                is_valid = False
                break

            band_prb_groups = self.band_prb_groups[band_idx]

            # ---- 约束检查 3: PRB数量边界 ----
            if prb_count < 1 or prb_count > band_prb_groups:
                is_valid = False
                break

            # ---- 900MHz对齐检查 (软约束: 记录违规但不阻断) ----
            if band_idx == 0 and offset % 2 != 0:
                alignment_violations += 1

            # ---- 等时性展开 + 资源检查 (同原版, 但扩展到三维) ----
            current_tu = offset
            while current_tu < self.num_time_units:
                for g in range(prb_count):
                    occupancy_test[band_idx, current_tu, g] += delay
                    # 检查: 该PRB组累计时延 ≤ W (同原版 D_jk ≤ W)
                    if occupancy_test[band_idx, current_tu, g] > self.W:
                        is_valid = False
                        break
                if not is_valid:
                    break
                current_tu += self._period_to_time_units(period)

            if not is_valid:
                break

        # ---- 返回结果 ----
        if not is_valid:
            return occupancy_test, -1.0, True, {
                "D_max": 99.9,
                "valid": False,
                "utilization": 0.0,
                "distance_penalty": 0.0,
                "alignment_violations": alignment_violations,
            }

        # 动作合法 → 更新真正的占用矩阵
        self.current_occupancy = occupancy_test

        # ---- 计算 D_max (归一化后的最大资源占用率) ----
        # D_max = max_{f,t} [ sum_g O[f][t][g] / (P_f × W) ]
        d_max_raw = 0.0
        for f in range(self.num_bands):
            for t in range(self.num_time_units):
                total_usage = np.sum(self.current_occupancy[f, t, :])
                cap = self.band_capacities[f]
                utilization = total_usage / cap if cap > 0 else 0
                d_max_raw = max(d_max_raw, utilization)

        # ---- 奖励函数（对标原版: D_max 越小奖励越高） ----
        # 原版公式: r = delta * exp(zeta * D_max + mu)
        # D_max≈0 → 低延迟(最优) → 高奖励
        # D_max>1 → 超容(无效) → 惩罚
        reward_base = self.delta * math.exp(self.zeta * d_max_raw + self.mu)

        # 2. 超载惩罚 (D_max > 1.0 时急剧降低)
        overload_penalty = 0.0
        if d_max_raw > 1.0:
            overload_penalty = (d_max_raw - 1.0) * 2.0

        # 3. 距离-频段匹配惩罚
        dist_penalty = 0.0
        freq_map = {"n8_900MHz": 0.9, "n1_2_1GHz": 2.1, "n78_3_5GHz": 3.5}
        for i, flow in enumerate(self.flows):
            band_idx = int(action_matrix[i, 0])
            dist = flow["terminal_distance"]
            band_freq = freq_map[self.band_keys[band_idx]]
            if dist > 0.3 and band_freq > 2.0:
                dist_penalty += (dist - 0.3) * (band_freq - 2.0) * 0.5

        reward_dist = -self.dist_lambda * dist_penalty

        # 4. 900MHz 对齐违规惩罚
        reward_align = -0.05 * alignment_violations

        reward = reward_base - overload_penalty + reward_dist + reward_align

        D_max = d_max_raw  # 归一化值 [0~1+]，1.0 对应满容量

        info = {
            "D_max": D_max,
            "valid": True,
            "utilization": 0.0,  # 插件用, 后续可用更精确统计替换
            "distance_penalty": dist_penalty,
            "alignment_violations": alignment_violations,
            "reward_base": reward_base,
            "overload_penalty": overload_penalty,
            "reward_dist": reward_dist,
        }
        return self.current_occupancy.copy(), reward, False, info

    # ========================================================
    # 状态构建
    # ========================================================
    def _get_state(self):
        """
        构建 1D 状态向量

        结构: [flow_params(4N) | cqi(3N) | occupancy(288)]
        """
        # 1. 流参数: [period, distance, delay_req, packet_bits]
        params_list = []
        for f in self.flows:
            params_list.extend([
                f["T"] / self.hyper_period,               # 周期归一化
                f["terminal_distance"] / 0.5,              # 距离归一化(最大0.5km)
                f["delay_requirement"] / self.hyper_period,  # 时延要求归一化
                f["packet_size_bits"] / 100000.0,           # 包大小归一化(最大100Kb)
            ])

        # 2. CQI (归一化到 0~1)
        cqi_list = []
        for f in self.flows:
            for bk in self.band_keys:
                cqi_list.append(f["cqi_per_band"][bk] / 15.0)

        # 3. 资源占用矩阵 (展平)
        occ_flat = self.current_occupancy.flatten() / self.W  # 除以W归一化

        state = np.concatenate([
            np.array(params_list, dtype=np.float32),
            np.array(cqi_list, dtype=np.float32),
            occ_flat,
        ])
        return state

    # ========================================================
    # 工具函数
    # ========================================================
    def _period_to_time_units(self, period_ms):
        """将周期(ms)转换为时间单元数"""
        return int(period_ms / self.base_time_unit)

    def _default_flows(self):
        """默认流数据"""
        from envs.flow_data import TABLE_3_FLOWS
        return TABLE_3_FLOWS

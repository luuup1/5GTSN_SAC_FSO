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
from envs.flow_data import (
    BAND_CONFIGS, BAND_KEYS, CONFIG as FLOW_CONFIG,
    cqi_to_bytes_per_rb, get_prb_group_size,
    compute_max_throughput_per_hyperperiod,
)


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

        # 各频段每个PRB组的实际PRB数量
        self.prbs_per_group = [
            get_prb_group_size(bk) for bk in self.band_keys
        ]

        # ---- 吞吐量相关 ----
        self.theoretical_max_throughput = compute_max_throughput_per_hyperperiod()
        # 预查每个频段每个CQI对应的每PRB组字节数
        # cache[band_idx][cqi] = bytes_per_prb_group
        self.bytes_per_prb_group_cache = {}
        for bi, bk in enumerate(self.band_keys):
            pbg = self.prbs_per_group[bi]
            for cqi in range(1, 16):
                self.bytes_per_prb_group_cache[(bi, cqi)] = pbg * cqi_to_bytes_per_rb(cqi)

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

        # ---- 逐流调度累积状态 ----
        self._step_throughput_bytes = 0.0  # 当前episode已累积的吞吐量
        self._step_latency_ok = 0          # 当前episode已满足时延的流数
        self._step_count = 0               # 当前episode已调度流数

        # 奖励函数参数（三分量加权）
        self.reward_alpha = self.config["reward_alpha"]  # D_max 权重
        self.reward_beta = self.config["reward_beta"]    # 吞吐量权重
        self.reward_gamma = self.config["reward_gamma"]  # 时延权重

    # ========================================================
    # 重置
    # ========================================================
    def reset(self):
        """重置环境，清空所有资源占用和累积状态"""
        shape = (self.num_bands, self.num_time_units, self.max_prb_groups)
        self.current_occupancy = np.zeros(shape, dtype=np.float32)
        self._step_throughput_bytes = 0.0
        self._step_latency_ok = 0
        self._step_count = 0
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
        D_max = d_max_raw  # 归一化值 [0~1+]，1.0 对应满容量

        # ---- 计算吞吐量 total_bytes (超周期内总传输字节数) ----
        total_bytes = 0.0
        latency_satisfied = 0
        for i, flow in enumerate(self.flows):
            band_idx = int(action_matrix[i, 0])
            offset = int(action_matrix[i, 1])
            prb_count = int(action_matrix[i, 2])
            period = flow["T"]
            delay = flow["delay"][band_idx]
            delay_req = flow["delay_requirement"]

            # 该流在超周期内的重复次数
            period_tu = self._period_to_time_units(period)
            repetitions = 0
            tu = offset
            while tu < self.num_time_units:
                repetitions += 1
                tu += period_tu

            # 查 CQI → 每PRB组字节数
            cqi_val = flow["cqi_per_band"][self.band_keys[band_idx]]
            bytes_per_group = self.bytes_per_prb_group_cache.get(
                (band_idx, cqi_val),
                self.prbs_per_group[band_idx] * 84  # fallback: 最低阶QPSK
            )

            # 该流贡献的总字节 = 重复次数 × PRB组数 × 每PRB组字节
            total_bytes += repetitions * prb_count * bytes_per_group

            # ---- 时延可靠性检查：delay ≤ delay_requirement ----
            if delay <= delay_req:
                latency_satisfied += 1

        # 归一化吞吐量
        r_throughput = min(total_bytes / self.theoretical_max_throughput, 1.0)

        # 时延可靠性
        r_latency = latency_satisfied / self.num_flows

        # ---- 三分量奖励 ----
        # 分量 1: D_max → [0,1]，越大越差
        r_dmax = max(0.0, 1.0 - D_max)

        reward = (self.reward_alpha * r_dmax +
                  self.reward_beta * r_throughput +
                  self.reward_gamma * r_latency)

        info = {
            "D_max": D_max,
            "valid": True,
            "throughput_ratio": r_throughput,
            "throughput_bytes": total_bytes,
            "latency_reliability": r_latency,
            "r_dmax": r_dmax,
            "r_throughput": r_throughput,
            "r_latency": r_latency,
        }
        return self.current_occupancy.copy(), reward, False, info

    # ========================================================
    # 逐流调度（v3: 每步调度1个流，构建时序决策）
    # ========================================================
    def step_one_flow(self, action_3d, flow_idx):
        """
        每步调度一个流，更新占用矩阵并累积指标。

        action_3d: (band_idx, offset, prb_count) — 针对 flow_idx 的调度决策
        flow_idx: 当前要调度的流索引

        约束检查同 step()，但只检查一个流。
        奖励设计:
          - 中间步(flow_idx < N-1): reward=0 (累积状态，最终统一给奖励)
          - 终止步(flow_idx == N-1): 给出完整三分量奖励
          - 非法动作: reward=-1, done=True

        返回: (occupancy, reward, done, info)
        """
        flow = self.flows[flow_idx]
        band_idx = int(action_3d[0])
        offset = int(action_3d[1])
        prb_count = int(action_3d[2])

        period = flow["T"]
        delay = flow["delay"][band_idx]
        delay_req = flow["delay_requirement"]

        # ---- 约束检查 (在拷贝上操作，验证通过才提交) ----
        occ_test = self.current_occupancy.copy()

        # 1. delay < period
        if delay >= period:
            return occ_test, -1.0, True, {"valid": False, "flow_idx": flow_idx}

        # 2. 频段有效性
        if band_idx < 0 or band_idx >= self.num_bands:
            return occ_test, -1.0, True, {"valid": False, "flow_idx": flow_idx}

        band_prb_groups = self.band_prb_groups[band_idx]

        # 3. PRB数量边界
        if prb_count < 1 or prb_count > band_prb_groups:
            return occ_test, -1.0, True, {"valid": False, "flow_idx": flow_idx}

        # 4. 等时性展开 + 资源检查
        current_tu = offset
        while current_tu < self.num_time_units:
            for g in range(prb_count):
                occ_test[band_idx, current_tu, g] += delay
                if occ_test[band_idx, current_tu, g] > self.W:
                    return occ_test, -1.0, True, {"valid": False, "flow_idx": flow_idx}
            current_tu += self._period_to_time_units(period)

        # ---- 全部约束通过 → 提交占用 ----
        self.current_occupancy = occ_test
        self._step_count += 1

        # ---- 累积该流的贡献 ----
        # 吞吐量: 该流在超周期内的总传输字节
        period_tu = self._period_to_time_units(period)
        repetitions = 0
        tu = offset
        while tu < self.num_time_units:
            repetitions += 1
            tu += period_tu
        cqi_val = flow["cqi_per_band"][self.band_keys[band_idx]]
        bytes_per_group = self.bytes_per_prb_group_cache.get(
            (band_idx, cqi_val), self.prbs_per_group[band_idx] * 84
        )
        flow_bytes = repetitions * prb_count * bytes_per_group
        self._step_throughput_bytes += flow_bytes

        # 时延: 该流是否满足 delay ≤ delay_requirement
        if delay <= delay_req:
            self._step_latency_ok += 1

        # ---- 计算当前累计 D_max ----
        d_max_sofar = 0.0
        for f in range(self.num_bands):
            for t in range(self.num_time_units):
                total_u = np.sum(self.current_occupancy[f, t, :])
                cap = self.band_capacities[f]
                d_max_sofar = max(d_max_sofar, total_u / cap if cap > 0 else 0)

        is_last = (flow_idx == self.num_flows - 1)

        if is_last:
            # ---- 终止步: 完整三分量奖励 ----
            r_dmax = max(0.0, 1.0 - d_max_sofar)
            r_throughput = min(self._step_throughput_bytes / self.theoretical_max_throughput, 1.0)
            r_latency = self._step_latency_ok / self.num_flows
            reward = (self.reward_alpha * r_dmax +
                      self.reward_beta * r_throughput +
                      self.reward_gamma * r_latency)
            info = {
                "valid": True,
                "D_max": d_max_sofar,
                "throughput_ratio": r_throughput,
                "throughput_bytes": self._step_throughput_bytes,
                "latency_reliability": r_latency,
                "flow_idx": flow_idx,
            }
        else:
            # ---- 中间步: 小正奖励，鼓励持续合法调度 ----
            # 基于该流对吞吐量和时延的贡献
            step_tp_ratio = flow_bytes / self.theoretical_max_throughput
            step_lat_ok = 1.0 if delay <= delay_req else 0.0
            reward = 0.05 + 0.05 * (step_tp_ratio * 10) + 0.05 * step_lat_ok
            info = {
                "valid": True,
                "D_max": d_max_sofar,
                "flow_idx": flow_idx,
                "throughput_ratio": min(self._step_throughput_bytes / self.theoretical_max_throughput, 1.0),
                "latency_reliability": self._step_latency_ok / self.num_flows,
            }

        return self.current_occupancy.copy(), reward, is_last, info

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

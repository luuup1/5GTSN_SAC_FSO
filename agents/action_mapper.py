"""
agents/action_mapper.py — 5G-TSN三维动作映射器

将 Actor 输出的连续值 [0,1] 映射到离散调度决策:
  dim0: 频段选择 (0~2)
  dim1: 时间单元偏移 (0~11)
  dim2: PRB组数量 (1~band_prb_groups)

对比原版: 从2维动作 → 3维动作
"""
import torch
from envs.flow_data import BAND_CONFIGS, BAND_KEYS


class ActionMapper:
    def __init__(self):
        """初始化，读取频段PRB组信息"""
        self.band_keys = BAND_KEYS
        self.num_bands = len(self.band_keys)
        self.num_time_units = 12  # hyper_period(6ms) / base_time_unit(0.5ms)

        # 各频段的PRB组数
        self.band_prb_groups = [
            BAND_CONFIGS[bk]["num_prb_groups"] for bk in self.band_keys
        ]

    def map_action(self, continuous_action, flows_data):
        """
        将连续动作 [0,1] 映射为离散调度决策

        continuous_action: shape (batch_size, num_flows, 3)
          [:, :, 0] = 频段选择参数
          [:, :, 1] = 时间单元偏移参数
          [:, :, 2] = PRB数量参数

        flows_data: 流信息列表

        返回: mapped_action, shape (batch_size, num_flows, 3)
          [:, :, 0] = 频段索引 (int, 0~2)
          [:, :, 1] = 时间单元偏移 (int, 0~11)
          [:, :, 2] = PRB组数 (int, 1~band_prb_groups)
        """
        batch_size = continuous_action.shape[0]
        num_flows = continuous_action.shape[1]

        mapped_action = torch.zeros((batch_size, num_flows, 3), dtype=torch.int32)

        # ---- 1. 频段选择 ----
        band_probs = continuous_action[:, :, 0]
        band_indices = torch.floor(band_probs * self.num_bands).int()
        band_indices = torch.clamp(band_indices, 0, self.num_bands - 1)
        mapped_action[:, :, 0] = band_indices

        # ---- 2. 时间单元偏移 ----
        slot_probs = continuous_action[:, :, 1]
        time_unit_indices = torch.floor(slot_probs * self.num_time_units).int()
        time_unit_indices = torch.clamp(time_unit_indices, 0, self.num_time_units - 1)

        # 逐流处理：如果分配到900MHz(band=0)，强制偏移量为偶数
        for i in range(num_flows):
            for b in range(batch_size):
                band = int(mapped_action[b, i, 0].item())
                tu = int(time_unit_indices[b, i].item())
                if band == 0:
                    # 900MHz: 强制对齐到1ms边界 → 偶数偏移
                    tu = (tu // 2) * 2
                    # 边界保护: 最大偶数 ≤ 10
                    if tu >= self.num_time_units:
                        tu = self.num_time_units - 2
                mapped_action[b, i, 1] = tu

        # ---- 3. PRB数量 ----
        prb_probs = continuous_action[:, :, 2]
        for i in range(num_flows):
            # 获取该流的周期 T，用于计算需要的PRB数量
            period = flows_data[i]["T"]
            for b in range(batch_size):
                band = int(mapped_action[b, i, 0].item())
                max_prb = self.band_prb_groups[band]
                # PRB数量: [1, max_prb]，至少1个
                prb_count = torch.floor(prb_probs[b, i] * max_prb).int() + 1
                prb_count = torch.clamp(prb_count, 1, max_prb)
                mapped_action[b, i, 2] = prb_count

        return mapped_action

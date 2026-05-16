# MEMORY.md — 项目长期记忆

## 项目基本信息

- **项目名称**：WTSN_SAC_FSO
- **研究方向**：面向无线时间敏感网络（W-TSN）的深度强化学习调度算法
  - **原版WiFi-TSN**：3条无线链路（2.4GHz/5GHz/6GHz）
  - **5G多频段版**：3个5G频段（900MHz n8 / 2.1GHz n1 / 3.5GHz n78），PRB组概念
- **核心算法**：SAC-FSO（Soft Actor-Critic with Feasibility-aware Scheduling Optimization）
- **目标**：将多条无线数据流调度分配到时频资源格，满足物理硬约束（W=0.8ms），最小化最大时隙占用 D_max

## 技术架构

| 模块 | 文件 | 说明 |
|---|---|---|
| 智能体 | agents/sac_fso.py | SAC 主体，γ=0.5，自动熵调节，双 Q 网络 |
| 神经网络 | agents/models.py | Actor（FC 192）+ Twin Critic，Tanh+重参数化 |
| 动作映射 | agents/action_mapper.py | 连续 [0,1] → 离散 (band, time_unit, prb_count) |
| 仿真环境 | envs/wtsn_env.py | **WTSNEnv5G**：3频段×12时间单元×8PRB组，三维资源格 |
| 数据流 | envs/flow_data.py | **新增5G模型**：终端距离、CQI、频段参数、delay_scale=3/N |
| 经验池 | utils/replay_buffer.py | 带约束过滤，仅存 valid=True 的合法经验 |

## 关键超参数

- gamma = 0.5（论文推荐值），lr = 3e-4，tau = 0.005
- batch_size = 256，max_episodes = 3000，每步更新 4 次
- 奖励函数：r = exp(-5 × D_max + 5)，D_max 越小奖励指数增长
- 状态维度：动态计算（流参数4N + CQI 3N + 占用矩阵288）
- 动作维度：num_flows × 3（band, time_unit, prb_count）

## 实验结果记录

### 原版WiFi-TSN
- 10流 D_max = 0.499ms，100流 D_max = 0.2429ms，200流 D_max = 0.2330ms
- 接受率压测（固定包大小）：10流 100%，30流 23%，50流及以上趋于 0%

### 5G多频段版（新增）
- 10流2000轮训练：Reward 6→78（↑12x），D_max 0.30→0.057
- 合法调度率：76.7%
- 单次推理耗时：3.5ms

## 文件说明

- train_200_flows.py：原版WiFi-TSN训练脚本
- **train_5g.py**：5G多频段训练脚本（新增，支持 --flows/--episodes/--gamma）
- eval_acceptance_rate.py：接受率极限压测
- run_ablation_gamma.py：γ 消融实验（γ=0.99/0.7/0.5）
- gant.py：SAC 真实推理甘特图（待接入真实模型权重）
- gantt.py：固定最优解甘特图（论文 Fig.7）

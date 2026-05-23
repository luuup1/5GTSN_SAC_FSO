"""
agents/models.py — 5G-TSN SAC神经网络 (v3: 逐流调度)

核心变更（对比v2）:
  动作维度: num_flows × 3 → 3 (每步只排1个流)
  Actor: 输出3个连续值 (band, time_unit, prb_count)
  Critic: Twin Q, State+Action拼接 (action_dim=3)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.distributions import Normal


class ActorNetwork(nn.Module):
    def __init__(self, state_dim):
        super(ActorNetwork, self).__init__()
        # 每步只调度1个流 → 固定输出3维 (band, time_unit, prb_count)
        self.action_dim = 3

        self.fc1 = nn.Linear(state_dim, 192)

        self.mean_layer = nn.Linear(192, self.action_dim)
        self.log_std_layer = nn.Linear(192, self.action_dim)

    def forward(self, state):
        x = F.relu(self.fc1(state))

        mean = self.mean_layer(x)
        log_std = self.log_std_layer(x).clamp(-20, 2)
        std = log_std.exp()

        # 高斯采样 (重参数化)
        normal = Normal(mean, std)
        x_t = normal.rsample()

        # Tanh压缩到[-1,1]，再映射到[0,1]
        y_t = torch.tanh(x_t)
        action = (y_t + 1.0) / 2.0

        # 对数概率修正 (Tanh + 线性缩放)
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1 - y_t.pow(2) + 1e-6)
        log_prob -= math.log(0.5)
        log_prob = log_prob.sum(dim=1, keepdim=True)

        return action, log_prob  # action: (batch, 3)

    def get_action(self, state):
        """推理阶段，省去log_prob计算"""
        action, _ = self.forward(state)
        return action  # (batch, 3)


class CriticNetwork(nn.Module):
    def __init__(self, state_dim):
        super(CriticNetwork, self).__init__()
        self.action_dim = 3

        # Twin Q 网络
        self.q1_fc1 = nn.Linear(state_dim + self.action_dim, 192)
        self.q1_out = nn.Linear(192, 1)

        self.q2_fc1 = nn.Linear(state_dim + self.action_dim, 192)
        self.q2_out = nn.Linear(192, 1)

    def forward(self, state, action):
        # action: (batch, 3), 不用展平
        sa = torch.cat([state, action], dim=1)

        q1 = F.relu(self.q1_fc1(sa))
        q1 = self.q1_out(q1)

        q2 = F.relu(self.q2_fc1(sa))
        q2 = self.q2_out(q2)

        return q1, q2

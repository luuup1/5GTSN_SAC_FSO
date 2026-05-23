# agents/sac_fso.py — SAC-FSO智能体 (v3: 逐流调度版)
import torch
import torch.nn.functional as F
import numpy as np
from torch.optim import Adam
from agents.models import ActorNetwork, CriticNetwork


class SAC_FSO_Agent:
    def __init__(self, state_dim, config):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gamma = config.get("gamma", 0.99)  # 时序决策需要高γ
        self.tau = config.get("tau", 0.005)

        # 初始化 Actor 和 Critic (action_dim 硬编码为 3)
        self.actor = ActorNetwork(state_dim).to(self.device)
        self.critic = CriticNetwork(state_dim).to(self.device)
        self.critic_target = CriticNetwork(state_dim).to(self.device)

        # 同步 Target 网络参数
        self.critic_target.load_state_dict(self.critic.state_dict())

        # 优化器设置
        lr = config.get("lr", 3e-4)
        self.actor_optimizer = Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = Adam(self.critic.parameters(), lr=lr)

        # 自动调整温度系数 Alpha
        # 动作维度固定为3 → 目标熵 = -3
        self.target_entropy = -3.0
        # 初始alpha=log(0.05), 避免初始探索不足
        self.log_alpha = torch.tensor(np.log(0.05), requires_grad=True, device=self.device)
        self.alpha_optimizer = Adam([self.log_alpha], lr=lr)
        self.alpha = self.log_alpha.exp().item()

    def select_action(self, state, deterministic=False):
        """
        选择动作 (单流调度)
        state: 1D numpy array 或 2D tensor (batch, state_dim)
        返回: (3,) numpy array
        """
        if isinstance(state, np.ndarray):
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        else:
            state_tensor = state.unsqueeze(0).to(self.device) if state.dim() == 1 else state.to(self.device)

        with torch.no_grad():
            if deterministic:
                # 确定性推理: 取均值，不走采样
                x = F.relu(self.actor.fc1(state_tensor))
                mean = self.actor.mean_layer(x)
                action = torch.tanh(mean)
                action = (action + 1.0) / 2.0
            else:
                action = self.actor.get_action(state_tensor)

        return action.cpu().numpy()[0]  # (3,)

    def update(self, replay_buffer, batch_size):
        """核心训练逻辑"""
        state, action, reward, next_state, done = replay_buffer.sample(batch_size)

        with torch.no_grad():
            next_action, next_log_prob = self.actor(next_state)
            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_prob
            target_q = reward + (1 - done) * self.gamma * target_q

        # 更新 Critic
        current_q1, current_q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # 更新 Actor
        current_action, log_prob = self.actor(state)
        q1, q2 = self.critic(state, current_action)
        min_q = torch.min(q1, q2)
        actor_loss = (self.alpha * log_prob - min_q).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # 自动更新 Alpha
        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        # 限制alpha最小值0.05，防止熵塌陷导致策略僵化
        self.alpha = max(0.05, self.log_alpha.exp().item())

        # Target 网络软更新
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return critic_loss.item(), actor_loss.item()

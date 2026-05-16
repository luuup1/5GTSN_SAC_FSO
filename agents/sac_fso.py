# agents/sac_fso.py
import torch
import torch.nn.functional as F
from torch.optim import Adam
from agents.models import ActorNetwork, CriticNetwork

class SAC_FSO_Agent:
    def __init__(self, state_dim, num_flows, config):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gamma = config.get("gamma", 0.5) # 论文 6.3.1 节推荐 0.5
        self.tau = config.get("tau", 0.005)
        
        # 初始化 Actor 和 Critic
        self.actor = ActorNetwork(state_dim, num_flows).to(self.device)
        self.critic = CriticNetwork(state_dim, num_flows).to(self.device)
        self.critic_target = CriticNetwork(state_dim, num_flows).to(self.device)
        
        # 同步 Target 网络参数
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # 优化器设置 (学习率 3e-4)
        lr = config.get("lr", 3e-4)
        self.actor_optimizer = Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = Adam(self.critic.parameters(), lr=lr)
        
        # 自动调整温度系数 Alpha (公式 34)
        # 目标熵通常设为动作维度的负数
        self.target_entropy = -float(num_flows * 3) 
        # 初始化自适应 alpha 变量
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_optimizer = Adam([self.log_alpha], lr=lr)
        self.alpha = self.log_alpha.exp().item()

    def select_action(self, state):
        """
        与环境交互时选择动作 (增加了一维 Batch)
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action_matrix = self.actor.get_action(state_tensor)
        return action_matrix.cpu().numpy()[0] # 转回 numpy

    def update(self, replay_buffer, batch_size):
        """
        核心训练逻辑 (对应 Algorithm 1)
        """
        # 1. 从带约束过滤的缓冲池采样
        state, action, reward, next_state, done = replay_buffer.sample(batch_size)
        
        with torch.no_grad():
            # 2. 计算 Target Q 值 (公式 32 后半部分)
            next_action, next_log_prob = self.actor(next_state)
            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_prob
            target_q = reward + (1 - done) * self.gamma * target_q

        # 3. 更新 Critic 网络 (公式 32)
        current_q1, current_q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # 4. 更新 Actor 网络 (公式 33)
        current_action, log_prob = self.actor(state)
        q1, q2 = self.critic(state, current_action)
        min_q = torch.min(q1, q2)
        
        # 最大化 expected return (即最小化 -Q) 加上 最大化熵 (最小化 alpha * log_prob)
        actor_loss = (self.alpha * log_prob - min_q).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # 5. 自动更新温度系数 Alpha (公式 34)
        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        self.alpha = self.log_alpha.exp().item()

        # 6. Target 网络软更新 (Algorithm 1 第 25 行)
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
        return critic_loss.item(), actor_loss.item()
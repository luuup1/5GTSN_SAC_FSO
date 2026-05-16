# utils/replay_buffer.py
import torch
import numpy as np

class ConstraintReplayBuffer:
    def __init__(self, state_dim, action_dim, max_size=int(1e6)):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        
        self.state = np.zeros((max_size, state_dim), dtype=np.float32)
        # 注意：这里存的是连续动作 [0,1]，因为 SAC 网络训练需要梯度回传
        self.action = np.zeros((max_size, action_dim), dtype=np.float32) 
        self.reward = np.zeros((max_size, 1), dtype=np.float32)
        self.next_state = np.zeros((max_size, state_dim), dtype=np.float32)
        self.done = np.zeros((max_size, 1), dtype=np.float32)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def add(self, state, action, reward, next_state, done, info):
        """
        核心亮点：带约束过滤的存储机制
        """
        # 如果环境反馈该动作不合法(违背物理约束)，直接丢弃，不存入经验池！
        if not info.get("valid", False):
            return False # 存入失败
            
        # 如果合法，存入池中
        self.state[self.ptr] = state
        self.action[self.ptr] = action.flatten() # 展平存入
        self.reward[self.ptr] = reward
        self.next_state[self.ptr] = next_state
        self.done[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        return True # 存入成功

    def sample(self, batch_size):
        """
        随机采样一个 batch 供 SAC 训练
        """
        ind = np.random.randint(0, self.size, size=batch_size)
        
        return (
            torch.FloatTensor(self.state[ind]).to(self.device),
            torch.FloatTensor(self.action[ind]).to(self.device),
            torch.FloatTensor(self.reward[ind]).to(self.device),
            torch.FloatTensor(self.next_state[ind]).to(self.device),
            torch.FloatTensor(self.done[ind]).to(self.device)
        )
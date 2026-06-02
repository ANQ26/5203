"""
经验回放缓冲区模块
实现DQN经验回放、PPO缓冲区和多智能体缓冲区
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Union
from collections import deque
import random


class ReplayBuffer:
    """
    标准经验回放缓冲区
    用于DQN等离线强化学习算法
    """
    
    def __init__(
        self,
        capacity: int = 100000,
        batch_size: int = 256,
        device: Optional[torch.device] = None
    ):
        """
        初始化经验回放缓冲区
        
        Args:
            capacity: 缓冲区容量
            batch_size: 批次大小
            device: 计算设备
        """
        self.capacity = capacity
        self.batch_size = batch_size
        self.device = device if device else torch.device('cpu')
        
        # 使用deque实现循环缓冲区
        self.buffer = deque(maxlen=capacity)
        self.position = 0
    
    def push(
        self,
        state: np.ndarray,
        action: Union[int, np.ndarray],
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """
        存储一条经验
        
        Args:
            state: 当前状态
            action: 动作
            reward: 奖励
            next_state: 下一状态
            done: 是否终止
        """
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
    
    def sample(self) -> Tuple[torch.Tensor, ...]:
        """
        随机采样一批经验
        
        Returns:
            包含状态、动作、奖励、下一状态、终止标志的元组
        """
        batch = random.sample(self.buffer, min(self.batch_size, len(self.buffer)))
        
        states = torch.FloatTensor(np.array([t[0] for t in batch])).to(self.device)
        actions = torch.LongTensor(np.array([t[1] for t in batch])).to(self.device)
        rewards = torch.FloatTensor(np.array([t[2] for t in batch])).to(self.device)
        next_states = torch.FloatTensor(np.array([t[3] for t in batch])).to(self.device)
        dones = torch.FloatTensor(np.array([t[4] for t in batch])).to(self.device)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def clear(self):
        """清空缓冲区"""
        self.buffer.clear()


class PPOBuffer:
    """
    PPO专用缓冲区
    用于存储轨迹数据，支持GAE计算
    """
    
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        size: int,
        gamma: float = 0.99,
        lam: float = 0.95,
        device: Optional[torch.device] = None
    ):
        """
        初始化PPO缓冲区
        
        Args:
            obs_dim: 观测维度
            act_dim: 动作维度
            size: 缓冲区大小（每个智能体的步数）
            gamma: 折扣因子
            lam: GAE参数λ
            device: 计算设备
        """
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.size = size
        self.gamma = gamma
        self.lam = lam
        self.device = device if device else torch.device('cpu')
        
        # 初始化缓冲区
        self.obs_buf = np.zeros((size, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros((size, act_dim), dtype=np.float32) if act_dim > 1 else np.zeros(size, dtype=np.int64)
        self.adv_buf = np.zeros(size, dtype=np.float32)
        self.rew_buf = np.zeros(size, dtype=np.float32)
        self.ret_buf = np.zeros(size, dtype=np.float32)
        self.val_buf = np.zeros(size, dtype=np.float32)
        self.logp_buf = np.zeros(size, dtype=np.float32)
        
        self.ptr = 0
        self.path_start_idx = 0
    
    def store(
        self,
        obs: np.ndarray,
        act: Union[int, np.ndarray],
        rew: float,
        val: float,
        logp: float
    ):
        """
        存储一步数据
        
        Args:
            obs: 观测
            act: 动作
            rew: 奖励
            val: 价值估计
            logp: 对数概率
        """
        assert self.ptr < self.size
        
        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.val_buf[self.ptr] = val
        self.logp_buf[self.ptr] = logp
        
        self.ptr += 1
    
    def finish_path(self, last_val: float = 0.0):
        """
        完成一条轨迹，计算GAE和回报
        
        Args:
            last_val: 最后状态的价值估计（如果轨迹未终止）
        """
        path_slice = slice(self.path_start_idx, self.ptr)
        rews = np.append(self.rew_buf[path_slice], last_val)
        vals = np.append(self.val_buf[path_slice], last_val)
        
        # GAE计算
        deltas = rews[:-1] + self.gamma * vals[1:] - vals[:-1]
        self.adv_buf[path_slice] = self._discount_cumsum(deltas, self.gamma * self.lam)
        
        # 回报计算
        self.ret_buf[path_slice] = self._discount_cumsum(rews, self.gamma)[:-1]
        
        self.path_start_idx = self.ptr
    
    def _discount_cumsum(self, x: np.ndarray, discount: float) -> np.ndarray:
        """
        计算折扣累积和
        
        Args:
            x: 输入数组
            discount: 折扣因子
        
        Returns:
            折扣累积和
        """
        result = np.zeros_like(x)
        running_add = 0
        for t in reversed(range(len(x))):
            running_add = x[t] + discount * running_add
            result[t] = running_add
        return result
    
    def get(self) -> Dict[str, torch.Tensor]:
        """
        获取所有数据，用于训练
        
        Returns:
            包含所有数据的字典
        """
        assert self.ptr == self.size
        
        # 优势归一化
        adv_mean = np.mean(self.adv_buf)
        adv_std = np.std(self.adv_buf) + 1e-8
        self.adv_buf = (self.adv_buf - adv_mean) / adv_std
        
        data = {
            'obs': torch.as_tensor(self.obs_buf, dtype=torch.float32).to(self.device),
            'act': torch.as_tensor(self.act_buf, dtype=torch.long if self.act_dim == 1 else torch.float32).to(self.device),
            'ret': torch.as_tensor(self.ret_buf, dtype=torch.float32).to(self.device),
            'adv': torch.as_tensor(self.adv_buf, dtype=torch.float32).to(self.device),
            'logp': torch.as_tensor(self.logp_buf, dtype=torch.float32).to(self.device)
        }
        
        # 重置指针
        self.ptr = 0
        self.path_start_idx = 0
        
        return data
    
    def is_full(self) -> bool:
        """检查缓冲区是否已满"""
        return self.ptr >= self.size


class MultiAgentBuffer:
    """
    多智能体经验回放缓冲区
    支持存储多个智能体的经验
    """
    
    def __init__(
        self,
        num_agents: int,
        capacity: int = 100000,
        batch_size: int = 256,
        device: Optional[torch.device] = None
    ):
        """
        初始化多智能体缓冲区
        
        Args:
            num_agents: 智能体数量
            capacity: 缓冲区容量
            batch_size: 批次大小
            device: 计算设备
        """
        self.num_agents = num_agents
        self.capacity = capacity
        self.batch_size = batch_size
        self.device = device if device else torch.device('cpu')
        
        # 每个智能体独立的缓冲区
        self.buffers = [ReplayBuffer(capacity, batch_size, device) for _ in range(num_agents)]
        
        # 联合经验缓冲区（用于中心化训练）
        self.joint_buffer = deque(maxlen=capacity)
    
    def push(
        self,
        states: List[np.ndarray],
        actions: List[Union[int, np.ndarray]],
        rewards: List[float],
        next_states: List[np.ndarray],
        dones: List[bool],
        joint_state: Optional[np.ndarray] = None,
        global_reward: Optional[float] = None
    ):
        """
        存储多智能体经验
        
        Args:
            states: 各智能体的状态
            actions: 各智能体的动作
            rewards: 各智能体的奖励
            next_states: 各智能体的下一状态
            dones: 各智能体的终止标志
            joint_state: 联合状态（可选，用于中心化训练）
            global_reward: 全局奖励（可选）
        """
        # 存储各智能体的独立经验
        for i in range(self.num_agents):
            self.buffers[i].push(
                states[i], actions[i], rewards[i], next_states[i], dones[i]
            )
        
        # 存储联合经验
        joint_experience = {
            'states': states,
            'actions': actions,
            'rewards': rewards,
            'next_states': next_states,
            'dones': dones,
            'joint_state': joint_state,
            'global_reward': global_reward
        }
        self.joint_buffer.append(joint_experience)
    
    def sample_independent(self, agent_idx: int) -> Tuple[torch.Tensor, ...]:
        """
        从指定智能体的缓冲区采样
        
        Args:
            agent_idx: 智能体索引
        
        Returns:
            采样的经验元组
        """
        return self.buffers[agent_idx].sample()
    
    def sample_joint(self) -> List[Dict]:
        """
        采样联合经验
        
        Returns:
            联合经验列表
        """
        return random.sample(self.joint_buffer, min(self.batch_size, len(self.joint_buffer)))
    
    def sample_all(self) -> Tuple[List[Tuple], List[Dict]]:
        """
        采样所有智能体的经验和联合经验
        
        Returns:
            各智能体经验列表和联合经验列表
        """
        independent_samples = [self.buffers[i].sample() for i in range(self.num_agents)]
        joint_samples = self.sample_joint()
        
        return independent_samples, joint_samples
    
    def __len__(self) -> int:
        return min(len(buf) for buf in self.buffers)
    
    def clear(self):
        """清空所有缓冲区"""
        for buf in self.buffers:
            buf.clear()
        self.joint_buffer.clear()


class MultiAgentPPOBuffer:
    """
    多智能体PPO缓冲区
    支持多个智能体的轨迹存储和GAE计算
    """
    
    def __init__(
        self,
        num_agents: int,
        obs_dims: List[int],
        act_dims: List[int],
        size: int,
        gamma: float = 0.99,
        lam: float = 0.95,
        device: Optional[torch.device] = None
    ):
        """
        初始化多智能体PPO缓冲区
        
        Args:
            num_agents: 智能体数量
            obs_dims: 各智能体的观测维度
            act_dims: 各智能体的动作维度
            size: 缓冲区大小
            gamma: 折扣因子
            lam: GAE参数
            device: 计算设备
        """
        self.num_agents = num_agents
        self.obs_dims = obs_dims
        self.act_dims = act_dims
        self.size = size
        self.gamma = gamma
        self.lam = lam
        self.device = device if device else torch.device('cpu')
        
        # 为每个智能体创建独立的PPO缓冲区
        self.agent_buffers = [
            PPOBuffer(obs_dims[i], act_dims[i], size, gamma, lam, device)
            for i in range(num_agents)
        ]
        
        # 全局缓冲区（用于全局价值函数）
        self.global_val_buf = np.zeros(size, dtype=np.float32)
        self.global_rew_buf = np.zeros(size, dtype=np.float32)
        self.global_ret_buf = np.zeros(size, dtype=np.float32)
        self.global_adv_buf = np.zeros(size, dtype=np.float32)
        
        self.ptr = 0
        self.path_start_idx = 0
    
    def store(
        self,
        obs_list: List[np.ndarray],
        act_list: List[Union[int, np.ndarray]],
        rew_list: List[float],
        val_list: List[float],
        logp_list: List[float],
        global_val: Optional[float] = None,
        global_rew: Optional[float] = None
    ):
        """
        存储一步数据
        
        Args:
            obs_list: 各智能体的观测
            act_list: 各智能体的动作
            rew_list: 各智能体的奖励
            val_list: 各智能体的价值估计
            logp_list: 各智能体的对数概率
            global_val: 全局价值估计
            global_rew: 全局奖励
        """
        assert self.ptr < self.size
        
        # 存储各智能体的数据
        for i in range(self.num_agents):
            self.agent_buffers[i].store(
                obs_list[i], act_list[i], rew_list[i], val_list[i], logp_list[i]
            )
        
        # 存储全局数据
        if global_val is not None:
            self.global_val_buf[self.ptr] = global_val
        if global_rew is not None:
            self.global_rew_buf[self.ptr] = global_rew
        
        self.ptr += 1
    
    def finish_path(self, last_val_list: List[float] = None, last_global_val: float = 0.0):
        """
        完成轨迹
        
        Args:
            last_val_list: 各智能体最后状态的价值估计
            last_global_val: 全局最后状态的价值估计
        """
        if last_val_list is None:
            last_val_list = [0.0] * self.num_agents
        
        # 完成各智能体的轨迹
        for i in range(self.num_agents):
            self.agent_buffers[i].finish_path(last_val_list[i])
        
        # 完成全局轨迹
        path_slice = slice(self.path_start_idx, self.ptr)
        rews = np.append(self.global_rew_buf[path_slice], last_global_val)
        vals = np.append(self.global_val_buf[path_slice], last_global_val)
        
        deltas = rews[:-1] + self.gamma * vals[1:] - vals[:-1]
        self.global_adv_buf[path_slice] = self._discount_cumsum(deltas, self.gamma * self.lam)
        self.global_ret_buf[path_slice] = self._discount_cumsum(rews, self.gamma)[:-1]
        
        self.path_start_idx = self.ptr
    
    def _discount_cumsum(self, x: np.ndarray, discount: float) -> np.ndarray:
        """计算折扣累积和"""
        result = np.zeros_like(x)
        running_add = 0
        for t in reversed(range(len(x))):
            running_add = x[t] + discount * running_add
            result[t] = running_add
        return result
    
    def get(self) -> Tuple[List[Dict], Dict]:
        """
        获取所有数据
        
        Returns:
            各智能体数据列表和全局数据字典
        """
        # 获取各智能体数据
        agent_data = [buf.get() for buf in self.agent_buffers]
        
        # 处理全局数据
        adv_mean = np.mean(self.global_adv_buf)
        adv_std = np.std(self.global_adv_buf) + 1e-8
        self.global_adv_buf = (self.global_adv_buf - adv_mean) / adv_std
        
        global_data = {
            'ret': torch.as_tensor(self.global_ret_buf, dtype=torch.float32).to(self.device),
            'adv': torch.as_tensor(self.global_adv_buf, dtype=torch.float32).to(self.device)
        }
        
        # 重置
        self.ptr = 0
        self.path_start_idx = 0
        
        return agent_data, global_data
    
    def is_full(self) -> bool:
        """检查缓冲区是否已满"""
        return self.ptr >= self.size

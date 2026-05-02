"""
强化学习算法实现
包括DQN、PPO等核心算法，支持多智能体训练
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Dict, List, Optional, Tuple, Union
from copy import deepcopy

from .buffer import ReplayBuffer, PPOBuffer


class DQNAgent:
    """
    DQN智能体
    支持Double DQN、Dueling DQN等改进
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [128, 64],
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        target_update_freq: int = 1000,
        batch_size: int = 256,
        buffer_size: int = 100000,
        use_dueling: bool = True,
        use_double: bool = True,
        device: Optional[torch.device] = None
    ):
        """
        初始化DQN智能体
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            hidden_dims: 隐藏层维度
            learning_rate: 学习率
            gamma: 折扣因子
            epsilon_start: 初始探索率
            epsilon_end: 最小探索率
            epsilon_decay: 探索率衰减
            target_update_freq: 目标网络更新频率
            batch_size: 批次大小
            buffer_size: 缓冲区大小
            use_dueling: 是否使用Dueling DQN
            use_double: 是否使用Double DQN
            device: 计算设备
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dims = hidden_dims
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.batch_size = batch_size
        self.use_dueling = use_dueling
        self.use_double = use_double
        
        self.device = device if device else torch.device('cpu')
        self.total_steps = 0
        
        # 构建Q网络
        if use_dueling:
            self.q_net = self._build_dueling_q_network()
            self.target_q_net = self._build_dueling_q_network()
        else:
            self.q_net = self._build_q_network()
            self.target_q_net = self._build_q_network()
        
        # 同步目标网络
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.target_q_net.eval()
        
        # 优化器
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=learning_rate)
        
        # 经验回放
        self.buffer = ReplayBuffer(buffer_size, batch_size, self.device)
        
        # 将网络移到设备
        self.q_net.to(self.device)
        self.target_q_net.to(self.device)
    
    def _build_q_network(self) -> nn.Module:
        """构建标准Q网络"""
        layers = []
        input_dim = self.state_dim
        
        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        
        layers.append(nn.Linear(input_dim, self.action_dim))
        
        return nn.Sequential(*layers)
    
    def _build_dueling_q_network(self) -> nn.Module:
        """构建Dueling Q网络"""
        class DuelingQNetwork(nn.Module):
            def __init__(self, state_dim, action_dim, hidden_dims):
                super(DuelingQNetwork, self).__init__()
                
                # 共享特征层
                self.feature_layers = nn.Sequential()
                input_dim = state_dim
                for i, hidden_dim in enumerate(hidden_dims[:-1]):
                    self.feature_layers.add_module(f'linear_{i}', nn.Linear(input_dim, hidden_dim))
                    self.feature_layers.add_module(f'relu_{i}', nn.ReLU())
                    input_dim = hidden_dim
                
                # 价值流
                self.value_stream = nn.Sequential(
                    nn.Linear(hidden_dims[-2] if len(hidden_dims) > 1 else state_dim, hidden_dims[-1]),
                    nn.ReLU(),
                    nn.Linear(hidden_dims[-1], 1)
                )
                
                # 优势流
                self.advantage_stream = nn.Sequential(
                    nn.Linear(hidden_dims[-2] if len(hidden_dims) > 1 else state_dim, hidden_dims[-1]),
                    nn.ReLU(),
                    nn.Linear(hidden_dims[-1], action_dim)
                )
            
            def forward(self, x):
                features = self.feature_layers(x) if hasattr(self, 'feature_layers') else x
                value = self.value_stream(features)
                advantage = self.advantage_stream(features)
                
                # Q = V + (A - mean(A))
                q = value + (advantage - advantage.mean(dim=1, keepdim=True))
                return q
        
        return DuelingQNetwork(self.state_dim, self.action_dim, self.hidden_dims)
    
    def select_action(
        self,
        state: np.ndarray,
        evaluate: bool = False
    ) -> int:
        """
        选择动作
        
        Args:
            state: 当前状态
            evaluate: 是否为评估模式（不探索）
        
        Returns:
            action: 选择的动作
        """
        if not evaluate and np.random.random() < self.epsilon:
            # 探索：随机选择动作
            action = np.random.randint(self.action_dim)
        else:
            # 利用：选择Q值最大的动作
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_net(state_tensor)
                action = q_values.argmax(dim=1).item()
        
        return action
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """存储经验"""
        self.buffer.push(state, action, reward, next_state, done)
    
    def update(self) -> Dict[str, float]:
        """
        更新网络
        
        Returns:
            包含损失信息的字典
        """
        if len(self.buffer) < self.batch_size:
            return {'loss': 0.0}
        
        self.total_steps += 1
        
        # 采样经验
        states, actions, rewards, next_states, dones = self.buffer.sample()
        
        # 计算当前Q值
        current_q = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # 计算目标Q值
        with torch.no_grad():
            if self.use_double:
                # Double DQN: 使用当前网络选择动作，目标网络计算Q值
                next_actions = self.q_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_q_net(next_states).gather(1, next_actions).squeeze(1)
            else:
                # 标准DQN
                next_q = self.target_q_net(next_states).max(dim=1)[0]
            
            target_q = rewards + self.gamma * next_q * (1 - dones)
        
        # 计算损失
        loss = F.mse_loss(current_q, target_q)
        
        # 优化
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # 更新目标网络
        if self.total_steps % self.target_update_freq == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())
        
        # 衰减探索率
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        return {
            'loss': loss.item(),
            'epsilon': self.epsilon,
            'mean_q': current_q.mean().item()
        }
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'q_net': self.q_net.state_dict(),
            'target_q_net': self.target_q_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'total_steps': self.total_steps
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(checkpoint['q_net'])
        self.target_q_net.load_state_dict(checkpoint['target_q_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.total_steps = checkpoint['total_steps']


class PPOAgent:
    """
    PPO智能体
    支持离散和连续动作空间，支持中心化训练
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [128, 64],
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        ppo_epochs: int = 10,
        batch_size: int = 64,
        buffer_size: int = 2048,
        use_gae: bool = True,
        normalize_advantage: bool = True,
        device: Optional[torch.device] = None
    ):
        """
        初始化PPO智能体
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            hidden_dims: 隐藏层维度
            learning_rate: 学习率
            gamma: 折扣因子
            gae_lambda: GAE参数λ
            clip_epsilon: PPO裁剪参数ε
            value_coef: 价值损失系数
            entropy_coef: 熵正则系数
            ppo_epochs: PPO训练轮数
            batch_size: 批次大小
            buffer_size: 缓冲区大小
            use_gae: 是否使用GAE
            normalize_advantage: 是否归一化优势
            device: 计算设备
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dims = hidden_dims
        self.lr = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.use_gae = use_gae
        self.normalize_advantage = normalize_advantage
        
        self.device = device if device else torch.device('cpu')
        self.total_steps = 0
        
        # 构建策略网络和价值网络
        self.actor = self._build_actor_network()
        self.critic = self._build_critic_network()
        
        # 优化器
        self.optimizer = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=learning_rate
        )
        
        # PPO缓冲区
        self.buffer = PPOBuffer(
            state_dim, 1, buffer_size, gamma, gae_lambda, self.device
        )
        
        # 将网络移到设备
        self.actor.to(self.device)
        self.critic.to(self.device)
    
    def _build_actor_network(self) -> nn.Module:
        """构建策略网络（离散动作）"""
        layers = []
        input_dim = self.state_dim
        
        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(hidden_dim))
            input_dim = hidden_dim
        
        layers.append(nn.Linear(input_dim, self.action_dim))
        
        return nn.Sequential(*layers)
    
    def _build_critic_network(self) -> nn.Module:
        """构建价值网络"""
        layers = []
        input_dim = self.state_dim
        
        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(hidden_dim))
            input_dim = hidden_dim
        
        layers.append(nn.Linear(input_dim, 1))
        
        return nn.Sequential(*layers)
    
    def select_action(
        self,
        state: np.ndarray,
        evaluate: bool = False
    ) -> Tuple[int, float, float]:
        """
        选择动作
        
        Args:
            state: 当前状态
            evaluate: 是否为评估模式
        
        Returns:
            action: 选择的动作
            value: 价值估计
            log_prob: 动作的对数概率
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            # 策略网络输出
            logits = self.actor(state_tensor)
            
            if evaluate:
                # 评估模式：选择概率最大的动作
                action = logits.argmax(dim=1).item()
                log_prob = F.log_softmax(logits, dim=1)[0, action]
            else:
                # 训练模式：根据概率分布采样
                probs = F.softmax(logits, dim=1)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample().item()
                log_prob = dist.log_prob(torch.tensor([action]).to(self.device))[0]
            
            # 价值估计
            value = self.critic(state_tensor)[0, 0]
        
        return action, value.item(), log_prob.item()
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float
    ):
        """存储一步数据"""
        self.buffer.store(state, action, reward, value, log_prob)
    
    def finish_path(self, last_value: float = 0.0):
        """完成轨迹"""
        self.buffer.finish_path(last_value)
    
    def is_buffer_full(self) -> bool:
        """检查缓冲区是否已满"""
        return self.buffer.is_full()
    
    def update(self) -> Dict[str, float]:
        """
        更新网络
        
        Returns:
            包含损失信息的字典
        """
        if not self.buffer.is_full():
            return {'loss': 0.0}
        
        self.total_steps += 1
        
        # 获取数据
        data = self.buffer.get()
        
        obs = data['obs']
        act = data['act']
        ret = data['ret']
        adv = data['adv']
        logp_old = data['logp']
        
        # 记录损失
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        
        # PPO训练循环
        num_samples = len(obs)
        indices = np.arange(num_samples)
        
        for epoch in range(self.ppo_epochs):
            # 打乱数据
            np.random.shuffle(indices)
            
            # 批次训练
            for start in range(0, num_samples, self.batch_size):
                end = start + self.batch_size
                batch_idx = indices[start:end]
                
                batch_obs = obs[batch_idx]
                batch_act = act[batch_idx]
                batch_ret = ret[batch_idx]
                batch_adv = adv[batch_idx]
                batch_logp_old = logp_old[batch_idx]
                
                # 前向传播
                logits = self.actor(batch_obs)
                values = self.critic(batch_obs).squeeze(1)
                
                # 计算新的对数概率和熵
                probs = F.softmax(logits, dim=1)
                log_probs = F.log_softmax(logits, dim=1)
                new_logp = log_probs.gather(1, batch_act.unsqueeze(1)).squeeze(1)
                
                # 计算熵
                entropy = -(probs * log_probs).sum(dim=1).mean()
                
                # 策略损失（PPO Clip）
                ratio = torch.exp(new_logp - batch_logp_old)
                surr1 = ratio * batch_adv
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # 价值损失
                value_loss = F.mse_loss(values, batch_ret)
                
                # 总损失
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                
                # 优化
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    max_norm=0.5
                )
                self.optimizer.step()
                
                # 记录
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
        
        # 计算平均损失
        num_batches = (num_samples + self.batch_size - 1) // self.batch_size
        total_updates = self.ppo_epochs * num_batches
        
        return {
            'policy_loss': total_policy_loss / total_updates,
            'value_loss': total_value_loss / total_updates,
            'entropy': total_entropy / total_updates,
            'total_steps': self.total_steps
        }
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'total_steps': self.total_steps
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.total_steps = checkpoint['total_steps']


class SACAgent:
    """
    Soft Actor-Critic智能体
    适用于连续动作空间，最大熵强化学习
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        action_bound: float = 1.0,
        hidden_dims: List[int] = [256, 256],
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha: float = 0.2,
        auto_alpha: bool = True,
        batch_size: int = 256,
        buffer_size: int = 1000000,
        device: Optional[torch.device] = None
    ):
        """
        初始化SAC智能体
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            action_bound: 动作范围边界
            hidden_dims: 隐藏层维度
            learning_rate: 学习率
            gamma: 折扣因子
            tau: 软更新参数
            alpha: 熵系数
            auto_alpha: 是否自动调整alpha
            batch_size: 批次大小
            buffer_size: 缓冲区大小
            device: 计算设备
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_bound = action_bound
        self.hidden_dims = hidden_dims
        self.lr = learning_rate
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.auto_alpha = auto_alpha
        self.batch_size = batch_size
        
        self.device = device if device else torch.device('cpu')
        self.total_steps = 0
        
        # 构建网络
        # 策略网络（Actor）
        self.actor = self._build_actor_network()
        
        # 双Q网络（Critic）
        self.critic1 = self._build_critic_network()
        self.critic2 = self._build_critic_network()
        
        # 目标Q网络
        self.target_critic1 = self._build_critic_network()
        self.target_critic2 = self._build_critic_network()
        
        # 同步目标网络
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        
        # 自动调整alpha
        if auto_alpha:
            self.target_entropy = -action_dim  # 目标熵
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=learning_rate)
        
        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=learning_rate
        )
        
        # 经验回放
        self.buffer = ReplayBuffer(buffer_size, batch_size, self.device)
        
        # 移动到设备
        self.actor.to(self.device)
        self.critic1.to(self.device)
        self.critic2.to(self.device)
        self.target_critic1.to(self.device)
        self.target_critic2.to(self.device)
    
    def _build_actor_network(self) -> nn.Module:
        """构建策略网络（高斯策略）"""
        class GaussianActor(nn.Module):
            def __init__(self, state_dim, action_dim, hidden_dims, action_bound):
                super(GaussianActor, self).__init__()
                self.action_bound = action_bound
                
                # 共享层
                layers = []
                input_dim = state_dim
                for hidden_dim in hidden_dims:
                    layers.append(nn.Linear(input_dim, hidden_dim))
                    layers.append(nn.ReLU())
                    input_dim = hidden_dim
                
                self.shared = nn.Sequential(*layers)
                
                # 均值和对数标准差头
                self.mu = nn.Linear(input_dim, action_dim)
                self.log_std = nn.Linear(input_dim, action_dim)
                
                # 对数标准差限制
                self.log_std_min = -20
                self.log_std_max = 2
            
            def forward(self, state):
                x = self.shared(state)
                mu = self.mu(x)
                log_std = self.log_std(x)
                log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
                return mu, log_std
            
            def sample(self, state, deterministic=False, with_logprob=True):
                mu, log_std = self.forward(state)
                std = log_std.exp()
                
                if deterministic:
                    pi_action = torch.tanh(mu)
                else:
                    normal = torch.distributions.Normal(mu, std)
                    x_t = normal.rsample()
                    pi_action = torch.tanh(x_t)
                
                if with_logprob:
                    # 计算对数概率（重参数化技巧）
                    log_prob = normal.log_prob(x_t)
                    # 修正tanh变换
                    log_prob -= torch.log(1 - pi_action.pow(2) + 1e-6)
                    log_prob = log_prob.sum(1, keepdim=True)
                
                # 缩放动作范围
                pi_action = pi_action * self.action_bound
                
                return pi_action, log_prob
        
        return GaussianActor(self.state_dim, self.action_dim, self.hidden_dims, self.action_bound)
    
    def _build_critic_network(self) -> nn.Module:
        """构建Q网络"""
        class QNetwork(nn.Module):
            def __init__(self, state_dim, action_dim, hidden_dims):
                super(QNetwork, self).__init__()
                
                layers = []
                input_dim = state_dim + action_dim
                
                for hidden_dim in hidden_dims:
                    layers.append(nn.Linear(input_dim, hidden_dim))
                    layers.append(nn.ReLU())
                    input_dim = hidden_dim
                
                layers.append(nn.Linear(input_dim, 1))
                
                self.q = nn.Sequential(*layers)
            
            def forward(self, state, action):
                x = torch.cat([state, action], dim=1)
                return self.q(x)
        
        return QNetwork(self.state_dim, self.action_dim, self.hidden_dims)
    
    def select_action(
        self,
        state: np.ndarray,
        evaluate: bool = False
    ) -> np.ndarray:
        """
        选择动作
        
        Args:
            state: 当前状态
            evaluate: 是否为评估模式
        
        Returns:
            action: 选择的动作
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            if evaluate:
                action, _ = self.actor.sample(state_tensor, deterministic=True, with_logprob=False)
            else:
                action, _ = self.actor.sample(state_tensor, deterministic=False, with_logprob=False)
            
            action = action.cpu().numpy()[0]
        
        return action
    
    def store_transition(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """存储经验"""
        self.buffer.push(state, action, reward, next_state, done)
    
    def update(self) -> Dict[str, float]:
        """
        更新网络
        
        Returns:
            包含损失信息的字典
        """
        if len(self.buffer) < self.batch_size:
            return {'loss': 0.0}
        
        self.total_steps += 1
        
        # 采样经验
        states, actions, rewards, next_states, dones = self.buffer.sample()
        
        # 计算目标Q值
        with torch.no_grad():
            next_actions, next_log_probs = self.actor.sample(next_states)
            
            target_q1 = self.target_critic1(next_states, next_actions)
            target_q2 = self.target_critic2(next_states, next_actions)
            min_target_q = torch.min(target_q1, target_q2)
            
            # 目标Q值
            if self.auto_alpha:
                alpha = self.log_alpha.exp()
            else:
                alpha = self.alpha
            
            target_q = rewards.unsqueeze(1) + self.gamma * (1 - dones.unsqueeze(1)) * (
                min_target_q - alpha * next_log_probs
            )
        
        # 更新Critic
        current_q1 = self.critic1(states, actions)
        current_q2 = self.critic2(states, actions)
        
        q1_loss = F.mse_loss(current_q1, target_q)
        q2_loss = F.mse_loss(current_q2, target_q)
        q_loss = q1_loss + q2_loss
        
        self.critic_optimizer.zero_grad()
        q_loss.backward()
        self.critic_optimizer.step()
        
        # 更新Actor（延迟更新，这里每步都更新）
        for param in self.critic1.parameters():
            param.requires_grad = False
        for param in self.critic2.parameters():
            param.requires_grad = False
        
        new_actions, log_probs = self.actor.sample(states)
        q1_new = self.critic1(states, new_actions)
        q2_new = self.critic2(states, new_actions)
        min_q_new = torch.min(q1_new, q2_new)
        
        if self.auto_alpha:
            alpha = self.log_alpha.exp()
        else:
            alpha = self.alpha
        
        actor_loss = (alpha * log_probs - min_q_new).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # 恢复Critic的梯度
        for param in self.critic1.parameters():
            param.requires_grad = True
        for param in self.critic2.parameters():
            param.requires_grad = True
        
        # 自动调整alpha
        if self.auto_alpha:
            alpha_loss = -(self.log_alpha * (log_probs.detach() + self.target_entropy)).mean()
            
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            
            self.alpha = self.log_alpha.exp().item()
        
        # 软更新目标网络
        self._soft_update(self.target_critic1, self.critic1)
        self._soft_update(self.target_critic2, self.critic2)
        
        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': q_loss.item(),
            'q1_loss': q1_loss.item(),
            'q2_loss': q2_loss.item(),
            'alpha': self.alpha,
            'mean_q': min_q_new.mean().item()
        }
    
    def _soft_update(self, target: nn.Module, source: nn.Module):
        """软更新目标网络"""
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(
                target_param.data * (1.0 - self.tau) + source_param.data * self.tau
            )
    
    def save(self, path: str):
        """保存模型"""
        save_dict = {
            'actor': self.actor.state_dict(),
            'critic1': self.critic1.state_dict(),
            'critic2': self.critic2.state_dict(),
            'target_critic1': self.target_critic1.state_dict(),
            'target_critic2': self.target_critic2.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'alpha': self.alpha,
            'total_steps': self.total_steps
        }
        
        if self.auto_alpha:
            save_dict['log_alpha'] = self.log_alpha
            save_dict['alpha_optimizer'] = self.alpha_optimizer.state_dict()
        
        torch.save(save_dict, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic1.load_state_dict(checkpoint['critic1'])
        self.critic2.load_state_dict(checkpoint['critic2'])
        self.target_critic1.load_state_dict(checkpoint['target_critic1'])
        self.target_critic2.load_state_dict(checkpoint['target_critic2'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.alpha = checkpoint['alpha']
        self.total_steps = checkpoint['total_steps']
        
        if self.auto_alpha and 'log_alpha' in checkpoint:
            self.log_alpha = checkpoint['log_alpha']
            self.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer'])

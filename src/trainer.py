"""
训练器模块
整合所有组件，实现完整的训练和评估流程
"""

import sys
import os
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import Config, get_config
from src.simulation.env_wrapper import SumoEnvWrapper
from src.gnn.models import TrafficGNN, SpatioTemporalGNN
from src.gnn.graph_builder import GraphBuilder
from src.marl.algorithms import PPOAgent, DQNAgent
from src.marl.buffer import MultiAgentPPOBuffer
from src.reward.reward_function import HybridRewardFunction
from src.communication.communicator import (
    HybridCommunicator,
    DecentralizedCommunicator,
    CentralizedCommunicator
)


class TrafficSignalTrainer:
    """
    交通信号训练器
    整合GNN、MARL、通信模块，实现完整的训练流程
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        device: Optional[torch.device] = None
    ):
        """
        初始化训练器

        Args:
            config: 配置对象
            device: 计算设备
        """
        self.config = config if config else get_config()
        self.device = device if device else self._resolve_device()

        print(f"Using device: {self.device}")

    def _resolve_device(self) -> torch.device:
        """
        运行前自动校验GPU可用性，无GPU自动切换CPU运行
        """
        if not self.config.training.use_gpu:
            print("[设备检测] 配置指定使用CPU")
            return torch.device('cpu')

        if not torch.cuda.is_available():
            print("[设备检测] CUDA不可用，自动切换到CPU运行")
            return torch.device('cpu')

        try:
            test_tensor = torch.zeros(1, device='cuda')
            del test_tensor
            torch.cuda.empty_cache()
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"[设备检测] GPU可用: {gpu_name} ({gpu_mem:.1f}GB)")
            return torch.device('cuda')
        except Exception as e:
            print(f"[设备检测] GPU验证失败({e})，自动切换到CPU运行")
            return torch.device('cpu')
        
        # 初始化组件
        self._init_components()
        
        # 训练统计
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.evaluation_rewards: List[float] = []
        self.communication_stats: List[Dict] = []
        
        # 创建保存目录
        self.save_dir = os.path.join(
            self.config.training.save_dir,
            datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 保存配置
        self._save_config()
    
    def _init_components(self):
        """初始化所有组件"""
        # 1. 初始化环境
        print("Initializing SUMO environment...")
        self.env = SumoEnvWrapper(
            sumo_cfg=self.config.sumo.sumo_cfg,
            use_gui=self.config.sumo.use_gui,
            max_steps=self.config.sumo.max_steps
        )
        
        # 获取环境信息
        self.num_agents = self.env.num_tsc
        self.agent_ids = self.env.tsc_ids
        self.observation_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.n
        
        print(f"Number of agents: {self.num_agents}")
        print(f"Observation dimension: {self.observation_dim}")
        print(f"Action dimension: {self.action_dim}")
        
        # 2. 构建交通图
        print("Building traffic graph...")
        self.graph_builder = GraphBuilder()
        
        # 尝试从SUMO路网构建图
        if os.path.exists(self.config.sumo.net_file):
            self.traffic_graph = self.graph_builder.build_from_sumo(
                net_file=self.config.sumo.net_file,
                tls_ids=self.agent_ids
            )
        else:
            # 创建网格图作为备选
            grid_size = int(np.sqrt(self.num_agents))
            self.traffic_graph = self.graph_builder.build_grid(
                grid_size=grid_size,
                spacing=500.0
            )
        
        self.adjacency_matrix = self.traffic_graph.adjacency_matrix
        self.neighbors = self.traffic_graph.neighbors
        
        print(f"Graph built with {len(self.neighbors)} nodes")
        
        # 3. 初始化GNN模型
        print("Initializing GNN model...")
        
        if self.config.gnn.use_spatio_temporal:
            self.gnn = SpatioTemporalGNN(
                in_channels=self.observation_dim,
                hidden_channels=self.config.gnn.hidden_dim,
                out_channels=self.config.gnn.output_dim,
                num_layers=self.config.gnn.num_layers,
                num_heads=self.config.gnn.num_heads,
                dropout=self.config.gnn.dropout,
                use_gat=self.config.gnn.use_gat,
                temporal_window=self.config.gnn.temporal_window
            ).to(self.device)
        else:
            self.gnn = TrafficGNN(
                in_channels=self.observation_dim,
                hidden_channels=self.config.gnn.hidden_dim,
                out_channels=self.config.gnn.output_dim,
                num_agents=self.num_agents,
                num_layers=self.config.gnn.num_layers,
                num_heads=self.config.gnn.num_heads,
                dropout=self.config.gnn.dropout,
                use_gat=self.config.gnn.use_gat
            ).to(self.device)
        
        # GNN输出维度
        self.gnn_output_dim = self.config.gnn.output_dim
        
        # 4. 初始化MARL智能体
        print("Initializing MARL agents...")
        self.agents: Dict[str, Any] = {}
        
        # 输入维度：观察 + 通信消息
        input_dim = self.observation_dim + self.gnn_output_dim
        
        for agent_id in self.agent_ids:
            if self.config.marl.algorithm == 'PPO':
                agent = PPOAgent(
                    state_dim=input_dim,
                    action_dim=self.action_dim,
                    hidden_dim=self.config.marl.hidden_dim,
                    lr=self.config.marl.learning_rate,
                    gamma=self.config.marl.gamma,
                    gae_lambda=self.config.marl.gae_lambda,
                    clip_epsilon=self.config.marl.clip_epsilon,
                    value_coef=self.config.marl.value_coef,
                    entropy_coef=self.config.marl.entropy_coef,
                    device=self.device
                )
            elif self.config.marl.algorithm == 'DQN':
                agent = DQNAgent(
                    state_dim=input_dim,
                    action_dim=self.action_dim,
                    hidden_dim=self.config.marl.hidden_dim,
                    lr=self.config.marl.learning_rate,
                    gamma=self.config.marl.gamma,
                    epsilon_start=self.config.marl.epsilon_start,
                    epsilon_end=self.config.marl.epsilon_end,
                    epsilon_decay=self.config.marl.epsilon_decay,
                    use_double_dqn=self.config.marl.use_double_dqn,
                    use_dueling_dqn=self.config.marl.use_dueling_dqn,
                    device=self.device
                )
            else:
                raise ValueError(f"Unknown algorithm: {self.config.marl.algorithm}")
            
            self.agents[agent_id] = agent
        
        # 5. 初始化奖励函数
        print("Initializing reward function...")
        self.reward_function = HybridRewardFunction(
            local_weight=self.config.reward.local_weight,
            global_weight=self.config.reward.global_weight,
            fairness_weight=self.config.reward.fairness_weight,
            queue_penalty_weight=self.config.reward.queue_penalty_weight,
            wait_time_penalty_weight=self.config.reward.wait_time_penalty_weight,
            throughput_weight=self.config.reward.throughput_weight,
            use_normalization=self.config.reward.use_normalization,
            reward_clip=self.config.reward.reward_clip
        )
        
        # 6. 初始化通信器
        print("Initializing communicator...")
        
        comm_mode = self.config.communication.mode
        
        if comm_mode == 'decentralized':
            self.communicator = DecentralizedCommunicator(
                num_agents=self.num_agents,
                message_dim=self.gnn_output_dim,
                communication_freq=self.config.communication.frequency,
                max_neighbors=self.config.communication.max_neighbors,
                use_adaptive_communication=self.config.communication.adaptive,
                device=self.device
            )
        elif comm_mode == 'centralized':
            self.communicator = CentralizedCommunicator(
                num_agents=self.num_agents,
                message_dim=self.gnn_output_dim,
                communication_freq=self.config.communication.frequency,
                device=self.device
            )
        else:  # hybrid
            self.communicator = HybridCommunicator(
                num_agents=self.num_agents,
                message_dim=self.gnn_output_dim,
                communication_freq=self.config.communication.frequency,
                max_neighbors=self.config.communication.max_neighbors,
                use_adaptive_communication=self.config.communication.adaptive,
                device=self.device
            )
        
        # 设置邻接关系
        agent_id_to_idx = {aid: i for i, aid in enumerate(self.agent_ids)}
        idx_neighbors = {}
        for aid, nbrs in self.neighbors.items():
            idx = agent_id_to_idx.get(aid)
            if idx is not None:
                idx_neighbors[idx] = [agent_id_to_idx[n] for n in nbrs if n in agent_id_to_idx]
        
        self.communicator.set_adjacency(self.adjacency_matrix, idx_neighbors)
        
        # 7. 初始化经验回放缓冲区
        print("Initializing replay buffer...")
        self.buffer = MultiAgentPPOBuffer(
            agent_ids=self.agent_ids,
            state_dim=input_dim,
            buffer_size=self.config.marl.buffer_size,
            gamma=self.config.marl.gamma,
            gae_lambda=self.config.marl.gae_lambda
        )
        
        # 历史观察（用于时序GNN）
        self.observation_history: Dict[str, List[np.ndarray]] = {
            aid: [] for aid in self.agent_ids
        }
        
        print("All components initialized successfully!")
    
    def _get_gnn_embeddings(
        self,
        observations: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """
        获取GNN嵌入
        
        Args:
            observations: 观察字典
        
        Returns:
            GNN嵌入字典
        """
        # 转换为张量
        obs_list = []
        for aid in self.agent_ids:
            if aid in observations:
                obs_list.append(observations[aid])
            else:
                obs_list.append(np.zeros(self.observation_dim, dtype=np.float32))
        
        obs_tensor = torch.FloatTensor(np.array(obs_list)).to(self.device)
        
        # 邻接矩阵
        adj_tensor = torch.FloatTensor(self.adjacency_matrix).to(self.device)
        
        # 获取GNN输出
        with torch.no_grad():
            if isinstance(self.gnn, SpatioTemporalGNN):
                # 更新历史观察
                for i, aid in enumerate(self.agent_ids):
                    if aid in observations:
                        self.observation_history[aid].append(observations[aid].copy())
                        if len(self.observation_history[aid]) > self.config.gnn.temporal_window:
                            self.observation_history[aid].pop(0)
                
                # 构建时序输入
                temporal_inputs = []
                for aid in self.agent_ids:
                    hist = self.observation_history[aid]
                    # 填充
                    while len(hist) < self.config.gnn.temporal_window:
                        hist.insert(0, np.zeros(self.observation_dim, dtype=np.float32))
                    temporal_inputs.append(np.array(hist))
                
                temporal_tensor = torch.FloatTensor(np.array(temporal_inputs)).to(self.device)
                gnn_output = self.gnn(temporal_tensor, adj_tensor)
            else:
                gnn_output = self.gnn(obs_tensor, adj_tensor)
        
        # 转换为numpy
        embeddings = {}
        for i, aid in enumerate(self.agent_ids):
            embeddings[aid] = gnn_output[i].cpu().numpy()
        
        return embeddings
    
    def _select_actions(
        self,
        observations: Dict[str, np.ndarray],
        communication_messages: Dict[str, Optional[np.ndarray]],
        training: bool = True
    ) -> Tuple[Dict[str, int], Dict[str, Dict]]:
        """
        选择动作
        
        Args:
            observations: 观察字典
            communication_messages: 通信消息字典
            training: 是否训练模式
        
        Returns:
            动作字典和额外信息字典
        """
        actions = {}
        infos = {}
        
        for agent_id in self.agent_ids:
            if agent_id not in observations:
                continue
            
            obs = observations[agent_id]
            comm_msg = communication_messages.get(agent_id)
            
            # 组合观察和通信消息
            if comm_msg is not None:
                combined_obs = np.concatenate([obs, comm_msg])
            else:
                # 如果没有通信消息，使用零填充
                zero_msg = np.zeros(self.gnn_output_dim, dtype=np.float32)
                combined_obs = np.concatenate([obs, zero_msg])
            
            # 选择动作
            agent = self.agents[agent_id]
            
            if self.config.marl.algorithm == 'PPO':
                action, log_prob, value = agent.select_action(combined_obs, training=training)
                actions[agent_id] = int(action)
                infos[agent_id] = {
                    'log_prob': log_prob,
                    'value': value,
                    'combined_obs': combined_obs
                }
            else:  # DQN
                action = agent.select_action(combined_obs, training=training)
                actions[agent_id] = int(action)
                infos[agent_id] = {
                    'combined_obs': combined_obs
                }
        
        return actions, infos
    
    def _compute_rewards(
        self,
        env_info: Dict
    ) -> Tuple[Dict[str, float], Dict]:
        """
        计算奖励
        
        Args:
            env_info: 环境信息
        
        Returns:
            奖励字典和奖励组件信息
        """
        # 从环境信息提取所需数据
        traffic_light_data = env_info.get('traffic_light_data', {})
        
        # 构建每个路口的状态
        tlc_states = {}
        tlc_actions = {}
        
        for tls_id, data in traffic_light_data.items():
            tlc_states[tls_id] = {
                'queue_lengths': data.get('queue_lengths', {}),
                'wait_times': data.get('wait_times', {}),
                'lane_counts': data.get('lane_counts', {}),
                'current_phase': data.get('current_phase', 0)
            }
            tlc_actions[tls_id] = data.get('current_phase', 0)
        
        # 计算混合奖励
        rewards, reward_components = self.reward_function.compute_reward(
            tlc_states=tlc_states,
            tlc_actions=tlc_actions
        )
        
        return rewards, reward_components
    
    def _update_communication(self, env_info: Dict):
        """
        更新通信器的拥堵状态
        
        Args:
            env_info: 环境信息
        """
        traffic_light_data = env_info.get('traffic_light_data', {})
        
        # 计算每个路口的拥堵指数
        agent_id_to_idx = {aid: i for i, aid in enumerate(self.agent_ids)}
        congestion = {}
        
        for tls_id, data in traffic_light_data.items():
            if tls_id in agent_id_to_idx:
                idx = agent_id_to_idx[tls_id]
                queue_lengths = data.get('queue_lengths', {})
                if queue_lengths:
                    avg_queue = np.mean(list(queue_lengths.values()))
                    # 归一化到0-1
                    congestion[idx] = min(1.0, avg_queue / 20.0)
                else:
                    congestion[idx] = 0.0
        
        self.communicator.update_congestion(congestion)
    
    def train_episode(self, episode: int) -> Dict:
        """
        训练一个episode
        
        Args:
            episode: 当前episode编号
        
        Returns:
            episode统计信息
        """
        # 重置环境
        observations = self.env.reset()
        self.reward_function.reset()
        self.communicator.reset()
        self.observation_history = {aid: [] for aid in self.agent_ids}
        
        # 初始化episode统计
        episode_reward = 0.0
        episode_steps = 0
        reward_components_history = []
        
        done = False
        
        while not done and episode_steps < self.config.sumo.max_steps:
            # 1. 获取GNN嵌入
            gnn_embeddings = self._get_gnn_embeddings(observations)
            
            # 2. 执行通信
            # 转换为索引格式
            agent_id_to_idx = {aid: i for i, aid in enumerate(self.agent_ids)}
            idx_embeddings = {
                agent_id_to_idx[aid]: emb
                for aid, emb in gnn_embeddings.items()
                if aid in agent_id_to_idx
            }
            idx_observations = {
                agent_id_to_idx[aid]: obs
                for aid, obs in observations.items()
                if aid in agent_id_to_idx
            }
            
            comm_messages_idx = self.communicator.communicate_step(
                agent_embeddings=idx_embeddings,
                agent_states=idx_observations
            )
            
            # 转换回ID格式
            comm_messages = {}
            for aid, idx in agent_id_to_idx.items():
                comm_messages[aid] = comm_messages_idx.get(idx)
            
            # 3. 选择动作
            actions, action_infos = self._select_actions(
                observations=observations,
                communication_messages=comm_messages,
                training=True
            )
            
            # 4. 执行动作
            next_observations, rewards_env, done, info = self.env.step(actions)
            
            # 5. 计算混合奖励
            rewards, reward_components = self._compute_rewards(info)
            
            # 6. 更新通信器状态
            self._update_communication(info)
            
            # 7. 存储经验
            for agent_id in self.agent_ids:
                if agent_id in action_infos:
                    agent_info = action_infos[agent_id]
                    
                    if self.config.marl.algorithm == 'PPO':
                        self.buffer.add(
                            agent_id=agent_id,
                            state=agent_info['combined_obs'],
                            action=actions[agent_id],
                            reward=rewards.get(agent_id, 0.0),
                            next_state=None,  # PPO使用GAE，不需要next_state
                            done=done,
                            log_prob=agent_info['log_prob'],
                            value=agent_info['value']
                        )
                    else:  # DQN
                        # 构建下一状态
                        next_gnn_emb = self._get_gnn_embeddings(next_observations)
                        next_comm_msg = comm_messages.get(agent_id)
                        
                        if next_comm_msg is not None:
                            next_combined = np.concatenate([
                                next_observations.get(agent_id, np.zeros(self.observation_dim)),
                                next_comm_msg
                            ])
                        else:
                            next_combined = np.concatenate([
                                next_observations.get(agent_id, np.zeros(self.observation_dim)),
                                np.zeros(self.gnn_output_dim)
                            ])
                        
                        self.agents[agent_id].remember(
                            state=agent_info['combined_obs'],
                            action=actions[agent_id],
                            reward=rewards.get(agent_id, 0.0),
                            next_state=next_combined,
                            done=done
                        )
            
            # 8. 更新模型
            if self.config.marl.algorithm == 'PPO':
                if self.buffer.is_ready(self.config.marl.batch_size):
                    # 计算GAE
                    for agent_id in self.agent_ids:
                        self.buffer.compute_gae(agent_id)
                    
                    # 更新PPO
                    for _ in range(self.config.marl.ppo_epochs):
                        # 获取批数据
                        for agent_id in self.agent_ids:
                            batch = self.buffer.get_batch(agent_id, self.config.marl.batch_size)
                            if batch:
                                self.agents[agent_id].update(batch)
                    
                    # 清空缓冲区
                    self.buffer.clear()
            else:  # DQN
                for agent_id in self.agent_ids:
                    if len(self.agents[agent_id].buffer) >= self.config.marl.batch_size:
                        self.agents[agent_id].update(self.config.marl.batch_size)
            
            # 9. 更新统计
            episode_reward += sum(rewards.values()) / max(1, len(rewards))
            episode_steps += 1
            reward_components_history.append(reward_components)
            
            # 10. 更新观察
            observations = next_observations
            
            # 11. 目标网络更新（DQN）
            if self.config.marl.algorithm == 'DQN' and episode_steps % self.config.marl.target_update_freq == 0:
                for agent_id in self.agent_ids:
                    self.agents[agent_id].update_target_network()
        
        # 记录统计
        self.episode_rewards.append(episode_reward)
        self.episode_lengths.append(episode_steps)
        
        # 计算平均奖励组件
        avg_components = {}
        if reward_components_history:
            for key in reward_components_history[0]:
                values = [h.get(key, 0.0) for h in reward_components_history]
                avg_components[key] = np.mean(values)
        
        # 获取通信统计
        comm_stats = self.communicator.get_statistics()
        self.communication_stats.append(comm_stats)
        
        return {
            'episode': episode,
            'total_reward': episode_reward,
            'episode_length': episode_steps,
            'reward_components': avg_components,
            'communication_stats': comm_stats
        }
    
    def evaluate(self, num_episodes: int = 5) -> Dict:
        """
        评估模型
        
        Args:
            num_episodes: 评估episode数
        
        Returns:
            评估统计信息
        """
        eval_rewards = []
        eval_lengths = []
        
        for eval_ep in range(num_episodes):
            observations = self.env.reset()
            self.reward_function.reset()
            self.communicator.reset()
            self.observation_history = {aid: [] for aid in self.agent_ids}
            
            episode_reward = 0.0
            episode_steps = 0
            done = False
            
            while not done and episode_steps < self.config.sumo.max_steps:
                # 获取GNN嵌入
                gnn_embeddings = self._get_gnn_embeddings(observations)
                
                # 执行通信（评估时可能减少通信）
                agent_id_to_idx = {aid: i for i, aid in enumerate(self.agent_ids)}
                idx_embeddings = {
                    agent_id_to_idx[aid]: emb
                    for aid, emb in gnn_embeddings.items()
                    if aid in agent_id_to_idx
                }
                idx_observations = {
                    agent_id_to_idx[aid]: obs
                    for aid, obs in observations.items()
                    if aid in agent_id_to_idx
                }
                
                comm_messages_idx = self.communicator.communicate_step(
                    agent_embeddings=idx_embeddings,
                    agent_states=idx_observations
                )
                
                comm_messages = {}
                for aid, idx in agent_id_to_idx.items():
                    comm_messages[aid] = comm_messages_idx.get(idx)
                
                # 选择动作（确定性）
                actions, _ = self._select_actions(
                    observations=observations,
                    communication_messages=comm_messages,
                    training=False
                )
                
                # 执行动作
                next_observations, rewards_env, done, info = self.env.step(actions)
                
                # 计算奖励
                rewards, _ = self._compute_rewards(info)
                
                # 更新通信状态
                self._update_communication(info)
                
                episode_reward += sum(rewards.values()) / max(1, len(rewards))
                episode_steps += 1
                
                observations = next_observations
            
            eval_rewards.append(episode_reward)
            eval_lengths.append(episode_steps)
        
        # 记录评估结果
        self.evaluation_rewards.append(np.mean(eval_rewards))
        
        return {
            'mean_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'mean_length': np.mean(eval_lengths),
            'all_rewards': eval_rewards
        }
    
    def save_models(self, episode: int, is_best: bool = False):
        """
        保存模型
        
        Args:
            episode: 当前episode
            is_best: 是否是最佳模型
        """
        # 创建保存目录
        model_dir = os.path.join(self.save_dir, f'episode_{episode}')
        if is_best:
            model_dir = os.path.join(self.save_dir, 'best_model')
        
        os.makedirs(model_dir, exist_ok=True)
        
        # 保存GNN
        torch.save(
            self.gnn.state_dict(),
            os.path.join(model_dir, 'gnn.pth')
        )
        
        # 保存每个智能体
        for agent_id, agent in self.agents.items():
            torch.save(
                agent.get_state_dict(),
                os.path.join(model_dir, f'agent_{agent_id}.pth')
            )
        
        print(f"Models saved to {model_dir}")
    
    def load_models(self, model_dir: str):
        """
        加载模型
        
        Args:
            model_dir: 模型目录
        """
        # 加载GNN
        gnn_path = os.path.join(model_dir, 'gnn.pth')
        if os.path.exists(gnn_path):
            self.gnn.load_state_dict(torch.load(gnn_path, map_location=self.device))
            print(f"GNN loaded from {gnn_path}")
        
        # 加载每个智能体
        for agent_id, agent in self.agents.items():
            agent_path = os.path.join(model_dir, f'agent_{agent_id}.pth')
            if os.path.exists(agent_path):
                state_dict = torch.load(agent_path, map_location=self.device)
                agent.load_state_dict(state_dict)
                print(f"Agent {agent_id} loaded from {agent_path}")
    
    def _save_config(self):
        """保存配置到文件"""
        config_path = os.path.join(self.save_dir, 'config.json')
        
        # 转换为可序列化的字典
        config_dict = {
            'sumo': {
                'sumo_cfg': self.config.sumo.sumo_cfg,
                'net_file': self.config.sumo.net_file,
                'route_file': self.config.sumo.route_file,
                'max_steps': self.config.sumo.max_steps,
                'delta_time': self.config.sumo.delta_time,
                'use_gui': self.config.sumo.use_gui
            },
            'gnn': {
                'hidden_dim': self.config.gnn.hidden_dim,
                'output_dim': self.config.gnn.output_dim,
                'num_layers': self.config.gnn.num_layers,
                'num_heads': self.config.gnn.num_heads,
                'dropout': self.config.gnn.dropout,
                'use_gat': self.config.gnn.use_gat,
                'use_spatio_temporal': self.config.gnn.use_spatio_temporal,
                'temporal_window': self.config.gnn.temporal_window
            },
            'marl': {
                'algorithm': self.config.marl.algorithm,
                'hidden_dim': self.config.marl.hidden_dim,
                'learning_rate': self.config.marl.learning_rate,
                'gamma': self.config.marl.gamma,
                'batch_size': self.config.marl.batch_size,
                'buffer_size': self.config.marl.buffer_size
            },
            'reward': {
                'local_weight': self.config.reward.local_weight,
                'global_weight': self.config.reward.global_weight,
                'fairness_weight': self.config.reward.fairness_weight
            },
            'communication': {
                'mode': self.config.communication.mode,
                'frequency': self.config.communication.frequency,
                'max_neighbors': self.config.communication.max_neighbors,
                'adaptive': self.config.communication.adaptive
            },
            'training': {
                'num_episodes': self.config.training.num_episodes,
                'eval_frequency': self.config.training.eval_frequency,
                'save_frequency': self.config.training.save_frequency
            }
        }
        
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        print(f"Config saved to {config_path}")
    
    def train(self):
        """执行完整训练流程"""
        print("=" * 50)
        print("Starting training...")
        print(f"Number of episodes: {self.config.training.num_episodes}")
        print(f"Evaluation frequency: every {self.config.training.eval_frequency} episodes")
        print("=" * 50)
        
        best_reward = -float('inf')
        
        for episode in range(self.config.training.num_episodes):
            # 训练一个episode
            train_stats = self.train_episode(episode)
            
            # 打印训练信息
            print(f"Episode {episode + 1}/{self.config.training.num_episodes}")
            print(f"  Total Reward: {train_stats['total_reward']:.2f}")
            print(f"  Episode Length: {train_stats['episode_length']}")
            
            # 打印奖励组件
            comp = train_stats['reward_components']
            if comp:
                print(f"  Reward Components:")
                for key, value in comp.items():
                    print(f"    {key}: {value:.4f}")
            
            # 打印通信统计
            comm = train_stats['communication_stats']
            print(f"  Communication: {comm.get('total_messages_sent', 0)} messages sent")
            
            # 定期评估
            if (episode + 1) % self.config.training.eval_frequency == 0:
                print("\n" + "-" * 40)
                print("Evaluating model...")
                eval_stats = self.evaluate(num_episodes=3)
                print(f"  Mean Evaluation Reward: {eval_stats['mean_reward']:.2f}")
                print(f"  Std Evaluation Reward: {eval_stats['std_reward']:.2f}")
                
                # 保存最佳模型
                if eval_stats['mean_reward'] > best_reward:
                    best_reward = eval_stats['mean_reward']
                    print("  New best model! Saving...")
                    self.save_models(episode, is_best=True)
                
                print("-" * 40 + "\n")
            
            # 定期保存
            if (episode + 1) % self.config.training.save_frequency == 0:
                self.save_models(episode)
        
        # 保存最终模型
        self.save_models(self.config.training.num_episodes - 1)
        
        print("=" * 50)
        print("Training completed!")
        print(f"Best evaluation reward: {best_reward:.2f}")
        print(f"Models saved to: {self.save_dir}")
        print("=" * 50)
        
        return {
            'save_dir': self.save_dir,
            'best_reward': best_reward,
            'episode_rewards': self.episode_rewards,
            'evaluation_rewards': self.evaluation_rewards
        }
    
    def close(self):
        """关闭环境并释放GNN与通信模块显存资源"""
        if hasattr(self, 'env'):
            self.env.close()

        self._release_gpu_resources()

    def _release_gpu_resources(self):
        """训练结束自动释放GNN与通信模块显存资源"""
        import gc

        if hasattr(self, 'gnn'):
            self.gnn.cpu()
            del self.gnn

        if hasattr(self, 'communicator'):
            if hasattr(self.communicator, 'cpu'):
                self.communicator.cpu()
            del self.communicator

        if hasattr(self, 'agents'):
            for agent_id, agent in self.agents.items():
                if hasattr(agent, 'policy_net'):
                    agent.policy_net.cpu()
                if hasattr(agent, 'value_net'):
                    agent.value_net.cpu()
                if hasattr(agent, 'target_net'):
                    agent.target_net.cpu()
            self.agents.clear()

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print("[资源释放] GNN与通信模块显存已释放")

"""
通信器模块
实现去中心化、中心化和混合通信模式，支持自适应通信频率
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from collections import defaultdict
import time


@dataclass
class Message:
    """
    消息数据类
    用于智能体之间的通信
    """
    sender_id: int              # 发送者ID
    receiver_ids: List[int]     # 接收者ID列表
    timestamp: float            # 时间戳
    content: np.ndarray         # 消息内容（特征向量）
    message_type: str = 'state' # 消息类型：'state', 'action', 'reward', 'embedding'
    priority: float = 1.0       # 优先级（用于重要性排序）
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'sender_id': self.sender_id,
            'receiver_ids': self.receiver_ids,
            'timestamp': self.timestamp,
            'content': self.content,
            'message_type': self.message_type,
            'priority': self.priority
        }


@dataclass
class CommunicationLog:
    """
    通信日志类
    用于记录和分析通信效率
    """
    step: int                   # 仿真步
    sender_id: int              # 发送者ID
    receiver_ids: List[int]     # 接收者ID列表
    message_size: int           # 消息大小（字节）
    latency: float              # 延迟（秒）
    compression_ratio: float    # 压缩比
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'step': self.step,
            'sender_id': self.sender_id,
            'receiver_ids': self.receiver_ids,
            'message_size': self.message_size,
            'latency': self.latency,
            'compression_ratio': self.compression_ratio
        }


class Communicator:
    """
    通信器基类
    定义通信接口和基本功能
    """
    
    def __init__(
        self,
        num_agents: int,
        message_dim: int = 32,
        communication_freq: int = 1,
        max_neighbors: int = 4,
        communication_range: float = 800.0,
        use_adaptive_communication: bool = True,
        congestion_threshold: float = 0.7,
        device: Optional[torch.device] = None
    ):
        """
        初始化通信器
        
        Args:
            num_agents: 智能体数量
            message_dim: 消息维度
            communication_freq: 通信频率（每隔多少步通信一次）
            max_neighbors: 最大邻居数
            communication_range: 通信范围（米）
            use_adaptive_communication: 是否使用自适应通信
            congestion_threshold: 拥堵阈值（超过此值增加通信频率）
            device: 计算设备
        """
        self.num_agents = num_agents
        self.message_dim = message_dim
        self.communication_freq = communication_freq
        self.max_neighbors = max_neighbors
        self.communication_range = communication_range
        self.use_adaptive_communication = use_adaptive_communication
        self.congestion_threshold = congestion_threshold
        
        self.device = device if device else torch.device('cpu')
        
        # 邻接关系
        self.adjacency_matrix: Optional[np.ndarray] = None
        self.neighbors: Dict[int, List[int]] = defaultdict(list)
        
        # 消息缓冲区
        self.message_buffer: Dict[int, List[Message]] = defaultdict(list)
        self.received_messages: Dict[int, List[Message]] = defaultdict(list)
        
        # 通信统计
        self.communication_logs: List[CommunicationLog] = []
        self.total_messages_sent = 0
        self.total_messages_received = 0
        
        # 当前步
        self.current_step = 0
        
        # 拥堵状态
        self.agent_congestion: Dict[int, float] = {i: 0.0 for i in range(num_agents)}
    
    def set_adjacency(self, adjacency_matrix: np.ndarray, neighbors: Dict[int, List[int]]):
        """
        设置邻接关系
        
        Args:
            adjacency_matrix: 邻接矩阵
            neighbors: 邻居字典
        """
        self.adjacency_matrix = adjacency_matrix
        self.neighbors = neighbors
    
    def set_agent_positions(self, positions: Dict[int, Tuple[float, float]]):
        """
        设置智能体位置（用于基于距离的通信范围）
        
        Args:
            positions: 智能体位置字典
        """
        self.agent_positions = positions
    
    def update_congestion(self, agent_congestion: Dict[int, float]):
        """
        更新拥堵状态
        
        Args:
            agent_congestion: 各智能体的拥堵指数
        """
        self.agent_congestion = agent_congestion
    
    def _get_communication_freq(self, agent_id: int) -> int:
        """
        获取当前通信频率（支持自适应）
        
        Args:
            agent_id: 智能体ID
        
        Returns:
            通信频率
        """
        if not self.use_adaptive_communication:
            return self.communication_freq
        
        # 根据拥堵程度调整通信频率
        congestion = self.agent_congestion.get(agent_id, 0.0)
        
        if congestion > self.congestion_threshold:
            # 高拥堵：增加通信频率
            return max(1, self.communication_freq // 2)
        elif congestion > self.congestion_threshold * 0.5:
            # 中等拥堵：轻微增加
            return max(1, int(self.communication_freq * 0.75))
        else:
            # 低拥堵：使用基础频率
            return self.communication_freq
    
    def _should_communicate(self, agent_id: int) -> bool:
        """
        判断是否应该在当前步通信
        
        Args:
            agent_id: 智能体ID
        
        Returns:
            是否应该通信
        """
        freq = self._get_communication_freq(agent_id)
        return self.current_step % freq == 0
    
    def create_message(
        self,
        sender_id: int,
        content: np.ndarray,
        message_type: str = 'embedding',
        priority: float = 1.0
    ) -> Message:
        """
        创建消息
        
        Args:
            sender_id: 发送者ID
            content: 消息内容
            message_type: 消息类型
            priority: 优先级
        
        Returns:
            消息对象
        """
        # 确定接收者（邻居）
        receiver_ids = self.neighbors.get(sender_id, [])
        
        # 限制最大邻居数
        if len(receiver_ids) > self.max_neighbors:
            # 根据拥堵程度选择优先级高的邻居
            neighbor_congestion = {
                n: self.agent_congestion.get(n, 0.0)
                for n in receiver_ids
            }
            # 选择拥堵程度最高的邻居（需要更多协调）
            sorted_neighbors = sorted(
                receiver_ids,
                key=lambda n: neighbor_congestion[n],
                reverse=True
            )
            receiver_ids = sorted_neighbors[:self.max_neighbors]
        
        return Message(
            sender_id=sender_id,
            receiver_ids=receiver_ids,
            timestamp=time.time(),
            content=content,
            message_type=message_type,
            priority=priority
        )
    
    def send_message(self, message: Message):
        """
        发送消息
        
        Args:
            message: 消息对象
        """
        # 添加到发送缓冲区
        self.message_buffer[message.sender_id].append(message)
        
        # 立即发送给接收者（在仿真中可以模拟延迟）
        for receiver_id in message.receiver_ids:
            self.received_messages[receiver_id].append(message)
        
        # 更新统计
        self.total_messages_sent += 1
        
        # 记录日志
        log = CommunicationLog(
            step=self.current_step,
            sender_id=message.sender_id,
            receiver_ids=message.receiver_ids,
            message_size=message.content.nbytes if isinstance(message.content, np.ndarray) else 0,
            latency=0.0,  # 可以在更复杂的仿真中添加延迟
            compression_ratio=1.0
        )
        self.communication_logs.append(log)
    
    def receive_messages(self, agent_id: int, clear: bool = True) -> List[Message]:
        """
        接收消息
        
        Args:
            agent_id: 智能体ID
            clear: 是否清除缓冲区
        
        Returns:
            收到的消息列表
        """
        messages = self.received_messages.get(agent_id, [])
        
        if clear:
            self.received_messages[agent_id] = []
        
        self.total_messages_received += len(messages)
        
        return messages
    
    def aggregate_messages(
        self,
        messages: List[Message],
        aggregation_method: str = 'mean'
    ) -> Optional[np.ndarray]:
        """
        聚合收到的消息
        
        Args:
            messages: 消息列表
            aggregation_method: 聚合方法：'mean', 'weighted_mean', 'max', 'attention'
        
        Returns:
            聚合后的消息内容
        """
        if not messages:
            return None
        
        # 提取所有消息内容
        contents = np.array([msg.content for msg in messages])
        
        if aggregation_method == 'mean':
            return np.mean(contents, axis=0)
        
        elif aggregation_method == 'weighted_mean':
            # 根据优先级加权
            priorities = np.array([msg.priority for msg in messages])
            priorities = priorities / (np.sum(priorities) + 1e-8)
            return np.average(contents, axis=0, weights=priorities)
        
        elif aggregation_method == 'max':
            return np.max(contents, axis=0)
        
        elif aggregation_method == 'attention':
            # 简单的注意力机制：基于内容相似度
            if len(contents) == 1:
                return contents[0]
            
            # 计算相似度（使用第一个消息作为查询）
            query = contents[0]
            similarities = np.dot(contents, query) / (
                np.linalg.norm(contents, axis=1) * np.linalg.norm(query) + 1e-8
            )
            attention_weights = np.exp(similarities) / np.sum(np.exp(similarities))
            return np.sum(contents * attention_weights.reshape(-1, 1), axis=0)
        
        else:
            return np.mean(contents, axis=0)
    
    def step(self):
        """步进计数器"""
        self.current_step += 1
        
        # 定期清理旧消息
        if self.current_step % 100 == 0:
            self._cleanup_old_messages()
    
    def _cleanup_old_messages(self, max_age: int = 10):
        """
        清理过期消息
        
        Args:
            max_age: 最大保留步数
        """
        # 简单实现：保留最近的消息
        for agent_id in self.message_buffer:
            if len(self.message_buffer[agent_id]) > 100:
                self.message_buffer[agent_id] = self.message_buffer[agent_id][-50:]
        
        for agent_id in self.received_messages:
            if len(self.received_messages[agent_id]) > 100:
                self.received_messages[agent_id] = self.received_messages[agent_id][-50:]
    
    def get_statistics(self) -> Dict:
        """
        获取通信统计
        
        Returns:
            统计信息字典
        """
        return {
            'total_messages_sent': self.total_messages_sent,
            'total_messages_received': self.total_messages_received,
            'messages_per_step': self.total_messages_sent / max(1, self.current_step),
            'num_logs': len(self.communication_logs)
        }
    
    def reset(self):
        """重置状态"""
        self.message_buffer.clear()
        self.received_messages.clear()
        self.communication_logs.clear()
        self.total_messages_sent = 0
        self.total_messages_received = 0
        self.current_step = 0
        self.agent_congestion = {i: 0.0 for i in range(self.num_agents)}


class DecentralizedCommunicator(Communicator):
    """
    去中心化通信器
    每个智能体只与邻居通信，没有中央协调者
    """
    
    def __init__(
        self,
        num_agents: int,
        message_dim: int = 32,
        communication_freq: int = 1,
        max_neighbors: int = 4,
        communication_range: float = 800.0,
        use_adaptive_communication: bool = True,
        congestion_threshold: float = 0.7,
        device: Optional[torch.device] = None
    ):
        """
        初始化解中心化通信器
        """
        super().__init__(
            num_agents=num_agents,
            message_dim=message_dim,
            communication_freq=communication_freq,
            max_neighbors=max_neighbors,
            communication_range=communication_range,
            use_adaptive_communication=use_adaptive_communication,
            congestion_threshold=congestion_threshold,
            device=device
        )
        
        # 每个智能体独立的消息处理
        self.agent_message_processors: Dict[int, nn.Module] = {}
    
    def communicate_step(
        self,
        agent_embeddings: Dict[int, np.ndarray],
        agent_states: Dict[int, np.ndarray]
    ) -> Dict[int, Optional[np.ndarray]]:
        """
        执行一步通信
        
        Args:
            agent_embeddings: 各智能体的嵌入向量
            agent_states: 各智能体的状态
        
        Returns:
            各智能体收到的聚合消息
        """
        aggregated_messages: Dict[int, Optional[np.ndarray]] = {}
        
        # 第一阶段：发送消息
        for agent_id in range(self.num_agents):
            if not self._should_communicate(agent_id):
                continue
            
            # 创建并发送消息
            if agent_id in agent_embeddings:
                message = self.create_message(
                    sender_id=agent_id,
                    content=agent_embeddings[agent_id],
                    message_type='embedding',
                    priority=self.agent_congestion.get(agent_id, 0.5) + 0.5
                )
                self.send_message(message)
        
        # 第二阶段：接收和聚合消息
        for agent_id in range(self.num_agents):
            messages = self.receive_messages(agent_id, clear=True)
            
            if messages:
                # 聚合消息
                aggregated = self.aggregate_messages(
                    messages,
                    aggregation_method='weighted_mean'
                )
                aggregated_messages[agent_id] = aggregated
            else:
                aggregated_messages[agent_id] = None
        
        return aggregated_messages


class CentralizedCommunicator(Communicator):
    """
    中心化通信器
    有一个中央协调者收集所有信息并广播
    """
    
    def __init__(
        self,
        num_agents: int,
        message_dim: int = 32,
        communication_freq: int = 1,
        device: Optional[torch.device] = None
    ):
        """
        初始化中心化通信器
        """
        super().__init__(
            num_agents=num_agents,
            message_dim=message_dim,
            communication_freq=communication_freq,
            max_neighbors=num_agents,  # 中央协调者与所有智能体通信
            device=device
        )
        
        # 中央协调者状态
        self.global_state: Optional[np.ndarray] = None
        self.global_embedding: Optional[np.ndarray] = None
        
        # 中央聚合网络
        self.central_aggregator = nn.Sequential(
            nn.Linear(num_agents * message_dim, message_dim * 2),
            nn.ReLU(),
            nn.Linear(message_dim * 2, message_dim)
        )
    
    def communicate_step(
        self,
        agent_embeddings: Dict[int, np.ndarray],
        agent_states: Dict[int, np.ndarray]
    ) -> Dict[int, Optional[np.ndarray]]:
        """
        执行一步通信（中心化方式）
        
        Args:
            agent_embeddings: 各智能体的嵌入向量
            agent_states: 各智能体的状态
        
        Returns:
            各智能体收到的全局消息
        """
        if not self._should_communicate(0):  # 使用第一个智能体的频率作为全局频率
            return {i: None for i in range(self.num_agents)}
        
        # 第一阶段：收集所有智能体的信息
        all_embeddings = []
        for agent_id in range(self.num_agents):
            if agent_id in agent_embeddings:
                all_embeddings.append(agent_embeddings[agent_id])
            else:
                all_embeddings.append(np.zeros(self.message_dim, dtype=np.float32))
        
        # 第二阶段：中央协调者聚合
        stacked_embeddings = np.concatenate(all_embeddings)
        
        with torch.no_grad():
            stacked_tensor = torch.FloatTensor(stacked_embeddings).unsqueeze(0).to(self.device)
            global_embedding = self.central_aggregator(stacked_tensor)
            self.global_embedding = global_embedding.cpu().numpy()[0]
        
        # 第三阶段：广播全局信息给所有智能体
        aggregated_messages: Dict[int, Optional[np.ndarray]] = {}
        for agent_id in range(self.num_agents):
            # 每个智能体收到相同的全局信息
            aggregated_messages[agent_id] = self.global_embedding.copy()
            
            # 更新统计
            self.total_messages_sent += 1
            self.total_messages_received += 1
        
        return aggregated_messages


class HybridCommunicator(Communicator):
    """
    混合通信器
    结合去中心化和中心化通信的优点：
    - 正常情况下：去中心化通信（邻居间）
    - 高拥堵情况下：增加中心化协调
    """
    
    def __init__(
        self,
        num_agents: int,
        message_dim: int = 32,
        communication_freq: int = 1,
        max_neighbors: int = 4,
        communication_range: float = 800.0,
        use_adaptive_communication: bool = True,
        congestion_threshold: float = 0.7,
        centralization_threshold: float = 0.85,
        device: Optional[torch.device] = None
    ):
        """
        初始化混合通信器
        
        Args:
            centralization_threshold: 启用中心化通信的全局拥堵阈值
        """
        super().__init__(
            num_agents=num_agents,
            message_dim=message_dim,
            communication_freq=communication_freq,
            max_neighbors=max_neighbors,
            communication_range=communication_range,
            use_adaptive_communication=use_adaptive_communication,
            congestion_threshold=congestion_threshold,
            device=device
        )
        
        self.centralization_threshold = centralization_threshold
        
        # 去中心化通信器
        self.decentralized_comm = DecentralizedCommunicator(
            num_agents=num_agents,
            message_dim=message_dim,
            communication_freq=communication_freq,
            max_neighbors=max_neighbors,
            communication_range=communication_range,
            use_adaptive_communication=use_adaptive_communication,
            congestion_threshold=congestion_threshold,
            device=device
        )
        
        # 中心化通信器
        self.centralized_comm = CentralizedCommunicator(
            num_agents=num_agents,
            message_dim=message_dim,
            communication_freq=communication_freq,
            device=device
        )
        
        # 通信模式记录
        self.communication_mode_history: List[str] = []
    
    def _get_global_congestion(self) -> float:
        """
        获取全局拥堵程度
        
        Returns:
            全局拥堵指数（0-1）
        """
        if not self.agent_congestion:
            return 0.0
        
        congestion_values = list(self.agent_congestion.values())
        return np.mean(congestion_values)
    
    def set_adjacency(self, adjacency_matrix: np.ndarray, neighbors: Dict[int, List[int]]):
        """设置邻接关系"""
        super().set_adjacency(adjacency_matrix, neighbors)
        self.decentralized_comm.set_adjacency(adjacency_matrix, neighbors)
    
    def update_congestion(self, agent_congestion: Dict[int, float]):
        """更新拥堵状态"""
        super().update_congestion(agent_congestion)
        self.decentralized_comm.update_congestion(agent_congestion)
        self.centralized_comm.agent_congestion = agent_congestion
    
    def communicate_step(
        self,
        agent_embeddings: Dict[int, np.ndarray],
        agent_states: Dict[int, np.ndarray]
    ) -> Dict[int, Optional[np.ndarray]]:
        """
        执行一步混合通信
        
        Args:
            agent_embeddings: 各智能体的嵌入向量
            agent_states: 各智能体的状态
        
        Returns:
            各智能体收到的聚合消息
        """
        global_congestion = self._get_global_congestion()
        
        # 根据全局拥堵程度选择通信模式
        if global_congestion >= self.centralization_threshold:
            # 高拥堵：使用中心化通信
            mode = 'centralized'
            result = self.centralized_comm.communicate_step(agent_embeddings, agent_states)
            
            # 同步统计
            self.total_messages_sent += self.centralized_comm.total_messages_sent
            self.centralized_comm.total_messages_sent = 0
            
        else:
            # 正常情况：使用去中心化通信
            mode = 'decentralized'
            result = self.decentralized_comm.communicate_step(agent_embeddings, agent_states)
            
            # 同步统计
            self.total_messages_sent += self.decentralized_comm.total_messages_sent
            self.decentralized_comm.total_messages_sent = 0
        
        self.communication_mode_history.append(mode)
        self.current_step += 1
        
        return result
    
    def get_statistics(self) -> Dict:
        """获取通信统计"""
        stats = super().get_statistics()
        
        # 添加模式统计
        if self.communication_mode_history:
            centralized_count = sum(1 for m in self.communication_mode_history if m == 'centralized')
            decentralized_count = len(self.communication_mode_history) - centralized_count
            
            stats['centralized_communication_ratio'] = centralized_count / len(self.communication_mode_history)
            stats['decentralized_communication_ratio'] = decentralized_count / len(self.communication_mode_history)
        
        return stats
    
    def reset(self):
        """重置状态"""
        super().reset()
        self.decentralized_comm.reset()
        self.centralized_comm.reset()
        self.communication_mode_history.clear()

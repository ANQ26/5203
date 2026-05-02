"""
图神经网络模型实现
包括基础GNN模型、时空GNN模型和交通专用GNN模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple, Dict

from .layers import GATLayer, GCNLayer, TemporalAttentionLayer, SpatioTemporalConvolution


class GNNModel(nn.Module):
    """
    基础图神经网络模型
    支持GAT和GCN两种架构
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        model_type: str = 'GAT',
        num_heads: int = 4,
        dropout: float = 0.1,
        use_residual: bool = True
    ):
        """
        初始化GNN模型
        
        Args:
            input_dim: 输入特征维度
            hidden_dims: 隐藏层维度列表
            output_dim: 输出特征维度
            model_type: GNN类型 ('GAT' 或 'GCN')
            num_heads: GAT注意力头数量
            dropout: Dropout率
            use_residual: 是否使用残差连接
        """
        super(GNNModel, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.model_type = model_type
        self.num_heads = num_heads
        self.dropout = dropout
        self.use_residual = use_residual
        
        # 构建GNN层
        self.layers = nn.ModuleList()
        current_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            if model_type == 'GAT':
                # 对于GAT，最后一层不拼接，而是平均
                if i == len(hidden_dims) - 1:
                    layer = GATLayer(
                        current_dim, hidden_dim,
                        num_heads=num_heads,
                        dropout=dropout,
                        concat=False,  # 最后一层不拼接
                        use_residual=use_residual
                    )
                else:
                    layer = GATLayer(
                        current_dim, hidden_dim,
                        num_heads=num_heads,
                        dropout=dropout,
                        concat=True,
                        use_residual=use_residual
                    )
                # 对于拼接的GAT层，输出维度是 num_heads * hidden_dim
                current_dim = hidden_dim if (i == len(hidden_dims) - 1) else num_heads * hidden_dim
            else:  # GCN
                layer = GCNLayer(
                    current_dim, hidden_dim,
                    dropout=dropout,
                    use_residual=use_residual
                )
                current_dim = hidden_dim
            
            self.layers.append(layer)
        
        # 输出层
        self.output_layer = nn.Linear(current_dim, output_dim)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 节点特征张量，形状为 (batch_size, num_nodes, input_dim)
            adj: 邻接矩阵
            return_attention: 是否返回注意力权重（仅GAT）
        
        Returns:
            out: 输出特征张量，形状为 (batch_size, num_nodes, output_dim)
            attention_weights: 注意力权重列表（可选）
        """
        attention_weights = []
        
        for layer in self.layers:
            if self.model_type == 'GAT' and return_attention:
                x, attn = layer(x, adj, return_attention=True)
                attention_weights.append(attn)
            else:
                x = layer(x, adj)
        
        # 输出层
        out = self.output_layer(x)
        
        if return_attention and self.model_type == 'GAT':
            return out, attention_weights
        return out


class SpatioTemporalGNN(nn.Module):
    """
    时空图神经网络模型
    结合时序注意力和图卷积，捕捉交通状态的时空依赖
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_nodes: int,
        temporal_window: int = 5,
        num_gnn_layers: int = 2,
        num_temporal_heads: int = 4,
        num_gnn_heads: int = 4,
        gnn_type: str = 'GAT',
        dropout: float = 0.1
    ):
        """
        初始化时空GNN模型
        
        Args:
            input_dim: 输入特征维度（每个时间步）
            hidden_dim: 隐藏层维度
            output_dim: 输出特征维度
            num_nodes: 节点数量（路口数）
            temporal_window: 时间窗口大小
            num_gnn_layers: GNN层数
            num_temporal_heads: 时序注意力头数量
            num_gnn_heads: GNN注意力头数量
            gnn_type: GNN类型 ('GAT' 或 'GCN')
            dropout: Dropout率
        """
        super(SpatioTemporalGNN, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_nodes = num_nodes
        self.temporal_window = temporal_window
        self.num_gnn_layers = num_gnn_layers
        self.gnn_type = gnn_type
        
        # 输入投影层
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 时序注意力层
        self.temporal_attention = TemporalAttentionLayer(
            hidden_dim=hidden_dim,
            num_heads=num_temporal_heads,
            dropout=dropout,
            max_seq_length=temporal_window
        )
        
        # GNN层
        self.gnn_layers = nn.ModuleList()
        current_dim = hidden_dim
        
        for i in range(num_gnn_layers):
            if gnn_type == 'GAT':
                if i == num_gnn_layers - 1:
                    layer = GATLayer(
                        current_dim, hidden_dim,
                        num_heads=num_gnn_heads,
                        dropout=dropout,
                        concat=False
                    )
                else:
                    layer = GATLayer(
                        current_dim, hidden_dim,
                        num_heads=num_gnn_heads,
                        dropout=dropout,
                        concat=True
                    )
                current_dim = hidden_dim if (i == num_gnn_layers - 1) else num_gnn_heads * hidden_dim
            else:
                layer = GCNLayer(
                    current_dim, hidden_dim,
                    dropout=dropout
                )
                current_dim = hidden_dim
            self.gnn_layers.append(layer)
        
        # 时序融合层
        self.temporal_fusion = nn.Sequential(
            nn.Linear(temporal_window * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch_size, num_nodes, temporal_window, input_dim)
            adj: 邻接矩阵
            return_attention: 是否返回注意力权重
        
        Returns:
            out: 输出张量，形状为 (batch_size, num_nodes, output_dim)
        """
        batch_size, num_nodes, temporal_window, input_dim = x.size()
        
        # 输入投影
        x = x.view(batch_size * num_nodes, temporal_window, input_dim)
        x = self.input_projection(x)
        x = x.view(batch_size, num_nodes, temporal_window, -1)
        
        # 时序注意力
        x = self.temporal_attention(x)
        
        # 取最后一个时间步的表示用于GNN
        x_gnn = x[:, :, -1, :]  # (batch_size, num_nodes, hidden_dim)
        
        # GNN层
        for layer in self.gnn_layers:
            x_gnn = layer(x_gnn, adj)
        
        # 时序融合：将所有时间步的表示融合
        x_fusion = x.view(batch_size, num_nodes, temporal_window * self.hidden_dim)
        x_fusion = self.temporal_fusion(x_fusion)
        
        # 结合GNN输出和时序融合输出
        x_combined = x_gnn + x_fusion
        
        # 输出层
        out = self.output_layer(x_combined)
        
        return out


class TrafficGNN(nn.Module):
    """
    交通专用GNN模型
    针对交通信号控制优化设计
    """
    
    def __init__(
        self,
        config: Dict
    ):
        """
        初始化交通GNN模型
        
        Args:
            config: 配置字典，包含以下键：
                - input_dim: 输入特征维度
                - hidden_dim: 隐藏层维度
                - output_dim: 输出维度（动作维度或状态价值维度）
                - num_nodes: 节点数量（路口数）
                - gnn_type: GNN类型 ('GAT' 或 'GCN')
                - num_gnn_layers: GNN层数
                - num_heads: 注意力头数量
                - temporal_window: 时间窗口大小
                - use_temporal_attention: 是否使用时序注意力
                - dropout: Dropout率
        """
        super(TrafficGNN, self).__init__()
        
        self.config = config
        self.input_dim = config.get('input_dim', 16)
        self.hidden_dim = config.get('hidden_dim', 128)
        self.output_dim = config.get('output_dim', 4)
        self.num_nodes = config.get('num_nodes', 9)
        self.gnn_type = config.get('gnn_type', 'GAT')
        self.num_gnn_layers = config.get('num_gnn_layers', 2)
        self.num_heads = config.get('num_heads', 4)
        self.temporal_window = config.get('temporal_window', 5)
        self.use_temporal_attention = config.get('use_temporal_attention', True)
        self.dropout = config.get('dropout', 0.1)
        
        # 构建模型
        self._build_model()
        
        # 初始化
        self._init_weights()
    
    def _build_model(self):
        """构建模型架构"""
        # 输入编码层
        self.input_encoder = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout)
        )
        
        # 时序处理
        if self.use_temporal_attention:
            self.temporal_encoder = TemporalAttentionLayer(
                hidden_dim=self.hidden_dim,
                num_heads=self.num_heads,
                dropout=self.dropout,
                max_seq_length=self.temporal_window
            )
        
        # GNN层
        self.gnn_layers = nn.ModuleList()
        current_dim = self.hidden_dim
        
        for i in range(self.num_gnn_layers):
            if self.gnn_type == 'GAT':
                # 最后一层不拼接
                concat = i < self.num_gnn_layers - 1
                layer = GATLayer(
                    current_dim,
                    self.hidden_dim,
                    num_heads=self.num_heads,
                    dropout=self.dropout,
                    concat=concat
                )
                current_dim = self.hidden_dim if not concat else self.num_heads * self.hidden_dim
            else:
                layer = GCNLayer(
                    current_dim,
                    self.hidden_dim,
                    dropout=self.dropout
                )
                current_dim = self.hidden_dim
            self.gnn_layers.append(layer)
        
        # 动作头（用于策略网络）
        self.actor_head = nn.Sequential(
            nn.Linear(current_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim // 2, self.output_dim)
        )
        
        # 评论家头（用于价值网络）
        self.critic_head = nn.Sequential(
            nn.Linear(current_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim // 2, 1)
        )
        
        # 全局特征聚合（用于全局奖励和通信）
        self.global_aggregator = nn.Sequential(
            nn.Linear(current_dim * self.num_nodes, self.hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        )
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        mode: str = 'actor'
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        前向传播
        
        Args:
            x: 输入张量
               - 如果是时序输入: (batch_size, num_nodes, temporal_window, input_dim)
               - 如果是单步输入: (batch_size, num_nodes, input_dim)
            adj: 邻接矩阵
            mode: 模式 ('actor', 'critic', 'both')
        
        Returns:
            actor_output: 动作输出 (batch_size, num_nodes, output_dim)
            critic_output: 价值输出 (batch_size, num_nodes, 1) 或 (batch_size, 1)
        """
        # 处理输入形状
        if x.dim() == 4:
            # 时序输入
            batch_size, num_nodes, temporal_window, input_dim = x.size()
            
            # 输入编码
            x = x.view(batch_size * num_nodes, temporal_window, input_dim)
            x = self.input_encoder(x)
            x = x.view(batch_size, num_nodes, temporal_window, -1)
            
            # 时序注意力
            if self.use_temporal_attention:
                x = self.temporal_encoder(x)
            
            # 取最后一个时间步
            x = x[:, :, -1, :]
        else:
            # 单步输入
            batch_size, num_nodes, input_dim = x.size()
            x = self.input_encoder(x)
        
        # GNN层
        for layer in self.gnn_layers:
            x = layer(x, adj)
        
        # 计算输出
        actor_output = None
        critic_output = None
        
        if mode in ['actor', 'both']:
            actor_output = self.actor_head(x)
        
        if mode in ['critic', 'both']:
            # 局部价值
            local_critic = self.critic_head(x)
            
            # 全局价值
            x_flat = x.view(batch_size, -1)
            global_feature = self.global_aggregator(x_flat)
            global_critic = self.critic_head[:-1](global_feature.unsqueeze(1))
            global_critic = self.critic_head[-1](global_critic)
            
            # 结合局部和全局价值
            critic_output = {
                'local': local_critic,
                'global': global_critic,
                'combined': (local_critic + global_critic) / 2
            }
        
        if mode == 'actor':
            return actor_output
        elif mode == 'critic':
            return critic_output
        else:
            return actor_output, critic_output
    
    def get_embeddings(
        self,
        x: torch.Tensor,
        adj: torch.Tensor
    ) -> torch.Tensor:
        """
        获取节点嵌入（用于通信）
        
        Args:
            x: 输入张量
            adj: 邻接矩阵
        
        Returns:
            embeddings: 节点嵌入张量
        """
        with torch.no_grad():
            # 处理输入
            if x.dim() == 4:
                batch_size, num_nodes, temporal_window, input_dim = x.size()
                x = x.view(batch_size * num_nodes, temporal_window, input_dim)
                x = self.input_encoder(x)
                x = x.view(batch_size, num_nodes, temporal_window, -1)
                if self.use_temporal_attention:
                    x = self.temporal_encoder(x)
                x = x[:, :, -1, :]
            else:
                x = self.input_encoder(x)
            
            # GNN层
            for layer in self.gnn_layers:
                x = layer(x, adj)
        
        return x

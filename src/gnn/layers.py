"""
图神经网络层实现
包括GAT（图注意力网络）、GCN（图卷积网络）和时序注意力层
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class GATLayer(nn.Module):
    """
    图注意力网络层 (Graph Attention Network)
    基于论文 "Graph Attention Networks" (Veličković et al., 2018)
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        alpha: float = 0.2,
        concat: bool = True,
        use_residual: bool = True
    ):
        """
        初始化GAT层
        
        Args:
            in_features: 输入特征维度
            out_features: 输出特征维度（每个头）
            num_heads: 注意力头数量
            dropout: Dropout率
            alpha: LeakyReLU的负斜率
            concat: 是否拼接所有头的输出
            use_residual: 是否使用残差连接
        """
        super(GATLayer, self).__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.dropout = dropout
        self.alpha = alpha
        self.concat = concat
        self.use_residual = use_residual
        
        # 线性变换权重
        self.W = nn.Parameter(torch.zeros(size=(in_features, num_heads * out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        
        # 注意力权重
        self.a = nn.Parameter(torch.zeros(size=(num_heads, 2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        
        # LeakyReLU
        self.leakyrelu = nn.LeakyReLU(self.alpha)
        
        # 残差连接
        if use_residual and in_features != num_heads * out_features:
            self.residual = nn.Linear(in_features, num_heads * out_features)
        else:
            self.residual = None
    
    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 节点特征张量，形状为 (batch_size, num_nodes, in_features)
            adj: 邻接矩阵，形状为 (batch_size, num_nodes, num_nodes) 或 (num_nodes, num_nodes)
            return_attention: 是否返回注意力权重
        
        Returns:
            out: 输出特征张量
            attention_weights: 注意力权重（可选）
        """
        batch_size, num_nodes, in_features = x.size()
        
        # 线性变换
        h = torch.matmul(x, self.W)  # (batch_size, num_nodes, num_heads * out_features)
        h = h.view(batch_size, num_nodes, self.num_heads, self.out_features)
        h = h.permute(0, 2, 1, 3)  # (batch_size, num_heads, num_nodes, out_features)
        
        # 准备注意力计算
        # 对于每个头，计算所有节点对的组合
        h_repeat = h.repeat(1, 1, 1, num_nodes).view(
            batch_size, self.num_heads, num_nodes, num_nodes, self.out_features
        )
        h_repeat_transpose = h.permute(0, 1, 3, 2).repeat(1, 1, 1, num_nodes).view(
            batch_size, self.num_heads, num_nodes, num_nodes, self.out_features
        )
        h_repeat_transpose = h_repeat_transpose.permute(0, 1, 3, 2, 4)
        
        # 拼接特征
        concat_features = torch.cat([h_repeat, h_repeat_transpose], dim=-1)
        
        # 计算注意力分数
        attention_scores = torch.matmul(concat_features, self.a)  # (batch_size, num_heads, num_nodes, num_nodes, 1)
        attention_scores = attention_scores.squeeze(-1)  # (batch_size, num_heads, num_nodes, num_nodes)
        
        # 应用LeakyReLU
        attention_scores = self.leakyrelu(attention_scores)
        
        # 掩码：只考虑邻接节点
        if adj.dim() == 2:
            adj = adj.unsqueeze(0).unsqueeze(0)  # (1, 1, num_nodes, num_nodes)
        elif adj.dim() == 3:
            adj = adj.unsqueeze(1)  # (batch_size, 1, num_nodes, num_nodes)
        
        attention_scores = attention_scores.masked_fill(adj == 0, float('-inf'))
        
        # 应用softmax
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # 应用dropout
        attention_weights = F.dropout(attention_weights, self.dropout, training=self.training)
        
        # 计算输出
        out = torch.matmul(attention_weights, h)  # (batch_size, num_heads, num_nodes, out_features)
        
        # 处理输出
        if self.concat:
            out = out.permute(0, 2, 1, 3).contiguous()
            out = out.view(batch_size, num_nodes, self.num_heads * self.out_features)
        else:
            out = out.mean(dim=1)  # 平均所有头
        
        # 残差连接
        if self.use_residual:
            if self.residual is not None:
                residual = self.residual(x)
            else:
                residual = x
            out = out + residual
        
        # 应用激活函数
        out = F.elu(out)
        
        if return_attention:
            return out, attention_weights
        return out


class GCNLayer(nn.Module):
    """
    图卷积网络层 (Graph Convolutional Network)
    基于论文 "Semi-Supervised Classification with Graph Convolutional Networks" (Kipf et al., 2017)
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        dropout: float = 0.1,
        use_residual: bool = True,
        use_bias: bool = True
    ):
        """
        初始化GCN层
        
        Args:
            in_features: 输入特征维度
            out_features: 输出特征维度
            dropout: Dropout率
            use_residual: 是否使用残差连接
            use_bias: 是否使用偏置
        """
        super(GCNLayer, self).__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.use_residual = use_residual
        
        # 线性变换
        self.linear = nn.Linear(in_features, out_features, bias=use_bias)
        
        # 残差连接
        if use_residual and in_features != out_features:
            self.residual = nn.Linear(in_features, out_features)
        else:
            self.residual = None
        
        # 初始化
        nn.init.xavier_uniform_(self.linear.weight)
    
    @staticmethod
    def normalize_adj(adj: torch.Tensor) -> torch.Tensor:
        """
        对称归一化邻接矩阵
        A_hat = D^(-1/2) * (A + I) * D^(-1/2)
        
        Args:
            adj: 邻接矩阵，形状为 (num_nodes, num_nodes) 或 (batch_size, num_nodes, num_nodes)
        
        Returns:
            归一化后的邻接矩阵
        """
        # 添加自环
        if adj.dim() == 2:
            adj = adj + torch.eye(adj.size(0), device=adj.device)
        else:
            batch_size, num_nodes, _ = adj.size()
            adj = adj + torch.eye(num_nodes, device=adj.device).unsqueeze(0)
        
        # 计算度矩阵
        degree = adj.sum(dim=-1)
        degree_inv_sqrt = torch.pow(degree, -0.5)
        
        # 处理可能的inf
        degree_inv_sqrt = torch.where(
            torch.isinf(degree_inv_sqrt),
            torch.zeros_like(degree_inv_sqrt),
            degree_inv_sqrt
        )
        
        # 对称归一化
        if adj.dim() == 2:
            degree_inv_sqrt = torch.diag(degree_inv_sqrt)
            return torch.matmul(torch.matmul(degree_inv_sqrt, adj), degree_inv_sqrt)
        else:
            degree_inv_sqrt = degree_inv_sqrt.unsqueeze(-1)
            return degree_inv_sqrt * adj * degree_inv_sqrt.transpose(-1, -2)
    
    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        normalized: bool = False
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 节点特征张量，形状为 (batch_size, num_nodes, in_features)
            adj: 邻接矩阵
            normalized: 邻接矩阵是否已归一化
        
        Returns:
            out: 输出特征张量
        """
        batch_size, num_nodes, in_features = x.size()
        
        # 归一化邻接矩阵
        if not normalized:
            adj = self.normalize_adj(adj)
        
        # 线性变换
        x = self.linear(x)
        
        # 应用dropout
        x = F.dropout(x, self.dropout, training=self.training)
        
        # 图卷积
        if adj.dim() == 2:
            # 单个邻接矩阵，适用于所有batch
            out = torch.matmul(adj, x)
        else:
            # 每个batch有自己的邻接矩阵
            out = torch.matmul(adj, x)
        
        # 残差连接
        if self.use_residual:
            if self.residual is not None:
                residual = self.residual(x)
            else:
                residual = x
            out = out + residual
        
        # 激活函数
        out = F.relu(out)
        
        return out


class TemporalAttentionLayer(nn.Module):
    """
    时序注意力层
    用于捕捉交通状态的时序依赖
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        max_seq_length: int = 10
    ):
        """
        初始化时序注意力层
        
        Args:
            hidden_dim: 隐藏层维度
            num_heads: 注意力头数量
            dropout: Dropout率
            max_seq_length: 最大序列长度
        """
        super(TemporalAttentionLayer, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        assert self.head_dim * num_heads == hidden_dim, "hidden_dim must be divisible by num_heads"
        
        # Q、K、V线性变换
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        
        # 输出线性变换
        self.out = nn.Linear(hidden_dim, hidden_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # 位置编码
        self.position_encoding = nn.Parameter(torch.zeros(max_seq_length, hidden_dim))
        nn.init.xavier_uniform_(self.position_encoding)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch_size, num_nodes, seq_length, hidden_dim)
               或 (batch_size, seq_length, hidden_dim)
            mask: 注意力掩码，形状为 (batch_size, seq_length)
        
        Returns:
            out: 输出张量，形状与输入相同
        """
        # 处理输入形状
        if x.dim() == 4:
            batch_size, num_nodes, seq_length, hidden_dim = x.size()
            x = x.view(batch_size * num_nodes, seq_length, hidden_dim)
            reshaped = True
        else:
            batch_size, seq_length, hidden_dim = x.size()
            num_nodes = 1
            reshaped = False
        
        # 添加位置编码
        position_enc = self.position_encoding[:seq_length, :].unsqueeze(0)
        x = x + position_enc
        
        # 计算Q、K、V
        Q = self.query(x)  # (batch_size*num_nodes, seq_length, hidden_dim)
        K = self.key(x)
        V = self.value(x)
        
        # 分割为多头
        Q = Q.view(-1, seq_length, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K = K.view(-1, seq_length, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = V.view(-1, seq_length, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # 计算注意力分数
        attention_scores = torch.matmul(Q, K.transpose(-1, -2)) / torch.sqrt(
            torch.tensor(self.head_dim, dtype=torch.float32)
        )
        
        # 应用掩码
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)  # (batch_size, 1, 1, seq_length)
            attention_scores = attention_scores.masked_fill(mask == 0, float('-inf'))
        
        # 应用softmax和dropout
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 计算输出
        out = torch.matmul(attention_weights, V)
        
        # 拼接多头
        out = out.permute(0, 2, 1, 3).contiguous()
        out = out.view(-1, seq_length, self.num_heads * self.head_dim)
        
        # 输出线性变换
        out = self.out(out)
        
        # 残差连接和LayerNorm
        out = out + x
        out = F.layer_norm(out, out.size()[1:])
        
        # 恢复形状
        if reshaped:
            out = out.view(batch_size, num_nodes, seq_length, hidden_dim)
        
        return out


class SpatioTemporalConvolution(nn.Module):
    """
    时空卷积层
    结合图卷积和时序卷积，捕捉时空依赖
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        gnn_type: str = 'GAT',
        dropout: float = 0.1
    ):
        """
        初始化时空卷积层
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 时序卷积核大小
            gnn_type: GNN类型 ('GAT' 或 'GCN')
            dropout: Dropout率
        """
        super(SpatioTemporalConvolution, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        
        # 时序卷积
        self.temporal_conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=(1, kernel_size),
            padding=(0, kernel_size // 2)
        )
        self.temporal_conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=(1, kernel_size),
            padding=(0, kernel_size // 2)
        )
        
        # 图卷积
        if gnn_type == 'GAT':
            self.gnn = GATLayer(
                out_channels, out_channels,
                num_heads=4, dropout=dropout, concat=False
            )
        else:
            self.gnn = GCNLayer(
                out_channels, out_channels,
                dropout=dropout
            )
        
        # 批归一化
        self.batch_norm1 = nn.BatchNorm2d(out_channels)
        self.batch_norm2 = nn.BatchNorm2d(out_channels)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch_size, in_channels, num_nodes, seq_length)
            adj: 邻接矩阵
        
        Returns:
            out: 输出张量
        """
        batch_size, in_channels, num_nodes, seq_length = x.size()
        
        # 第一次时序卷积
        x = self.temporal_conv1(x)
        x = F.relu(x)
        x = self.batch_norm1(x)
        
        # 图卷积
        # 调整形状为 (batch_size, seq_length, num_nodes, out_channels)
        x_reshaped = x.permute(0, 3, 2, 1).contiguous()
        x_reshaped = x_reshaped.view(batch_size * seq_length, num_nodes, -1)
        
        # 应用GNN
        x_gcn = self.gnn(x_reshaped, adj)
        x_gcn = x_gcn.view(batch_size, seq_length, num_nodes, -1)
        
        # 调整回原来的形状
        x = x_gcn.permute(0, 3, 2, 1).contiguous()
        
        # 第二次时序卷积
        x = self.temporal_conv2(x)
        x = F.relu(x)
        x = self.batch_norm2(x)
        
        # Dropout
        x = self.dropout(x)
        
        return x

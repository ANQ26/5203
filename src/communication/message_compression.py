"""
消息压缩模块
实现PCA和自编码器压缩，减少通信开销
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class MessageCompressor:
    """
    消息压缩器基类
    定义压缩/解压缩接口
    """
    
    def __init__(
        self,
        input_dim: int,
        compressed_dim: int,
        device: Optional[torch.device] = None
    ):
        """
        初始化压缩器
        
        Args:
            input_dim: 输入维度
            compressed_dim: 压缩后的维度
            device: 计算设备
        """
        self.input_dim = input_dim
        self.compressed_dim = compressed_dim
        self.device = device if device else torch.device('cpu')
        
        # 统计信息
        self.total_compressions = 0
        self.total_original_size = 0
        self.total_compressed_size = 0
    
    def compress(self, message: np.ndarray) -> np.ndarray:
        """
        压缩消息
        
        Args:
            message: 原始消息
        
        Returns:
            压缩后的消息
        """
        raise NotImplementedError("Subclasses must implement compress method")
    
    def decompress(self, compressed_message: np.ndarray) -> np.ndarray:
        """
        解压缩消息
        
        Args:
            compressed_message: 压缩后的消息
        
        Returns:
            解压缩后的消息
        """
        raise NotImplementedError("Subclasses must implement decompress method")
    
    def compress_batch(self, messages: np.ndarray) -> np.ndarray:
        """
        批量压缩消息
        
        Args:
            messages: 批量消息 (batch_size, input_dim)
        
        Returns:
            压缩后的批量消息 (batch_size, compressed_dim)
        """
        return np.array([self.compress(m) for m in messages])
    
    def decompress_batch(self, compressed_messages: np.ndarray) -> np.ndarray:
        """
        批量解压缩消息
        
        Args:
            compressed_messages: 批量压缩消息 (batch_size, compressed_dim)
        
        Returns:
            解压缩后的批量消息 (batch_size, input_dim)
        """
        return np.array([self.decompress(m) for m in compressed_messages])
    
    def get_compression_ratio(self) -> float:
        """
        获取平均压缩比
        
        Returns:
            压缩比（越小表示压缩越有效）
        """
        if self.total_original_size == 0:
            return 1.0
        return self.total_compressed_size / self.total_original_size
    
    def reset(self):
        """重置统计"""
        self.total_compressions = 0
        self.total_original_size = 0
        self.total_compressed_size = 0


class PCACompressor(MessageCompressor):
    """
    PCA消息压缩器
    使用主成分分析进行线性压缩
    """
    
    def __init__(
        self,
        input_dim: int,
        compressed_dim: int,
        explained_variance_ratio: float = 0.95,
        use_dynamic_dim: bool = False,
        device: Optional[torch.device] = None
    ):
        """
        初始化PCA压缩器
        
        Args:
            input_dim: 输入维度
            compressed_dim: 压缩后的维度
            explained_variance_ratio: 目标解释方差比（用于动态维度）
            use_dynamic_dim: 是否根据方差自动选择压缩维度
            device: 计算设备
        """
        super().__init__(input_dim, compressed_dim, device)
        
        self.explained_variance_ratio = explained_variance_ratio
        self.use_dynamic_dim = use_dynamic_dim
        
        # PCA模型
        self.pca: Optional[PCA] = None
        self.scaler = StandardScaler()
        
        # 训练数据缓冲区
        self.training_buffer: List[np.ndarray] = []
        self.max_buffer_size = 1000
        
        # 是否已经拟合
        self.is_fitted = False
    
    def add_training_sample(self, message: np.ndarray):
        """
        添加训练样本
        
        Args:
            message: 消息样本
        """
        if len(self.training_buffer) < self.max_buffer_size:
            self.training_buffer.append(message.copy())
    
    def fit(self, force: bool = False):
        """
        拟合PCA模型
        
        Args:
            force: 是否强制重新拟合
        """
        if self.is_fitted and not force:
            return
        
        if len(self.training_buffer) < 10:
            return
        
        # 转换为numpy数组
        data = np.array(self.training_buffer)
        
        # 标准化
        data_scaled = self.scaler.fit_transform(data)
        
        # 确定压缩维度
        if self.use_dynamic_dim:
            # 先拟合所有成分
            temp_pca = PCA()
            temp_pca.fit(data_scaled)
            
            # 计算累计方差
            cumulative_variance = np.cumsum(temp_pca.explained_variance_ratio_)
            
            # 找到满足方差要求的最小维度
            self.compressed_dim = np.argmax(
                cumulative_variance >= self.explained_variance_ratio
            ) + 1
            self.compressed_dim = min(self.compressed_dim, self.input_dim - 1)
        
        # 拟合PCA
        self.pca = PCA(n_components=self.compressed_dim)
        self.pca.fit(data_scaled)
        
        self.is_fitted = True
        
        # 清空缓冲区
        self.training_buffer = []
    
    def compress(self, message: np.ndarray) -> np.ndarray:
        """
        压缩消息
        
        Args:
            message: 原始消息
        
        Returns:
            压缩后的消息
        """
        if not self.is_fitted:
            # 如果未拟合，使用降采样
            result = message[:self.compressed_dim] if len(message) >= self.compressed_dim else message
        else:
            # 标准化
            message_scaled = self.scaler.transform(message.reshape(1, -1))
            
            # PCA变换
            result = self.pca.transform(message_scaled)[0]
        
        # 更新统计
        self.total_compressions += 1
        self.total_original_size += message.nbytes
        self.total_compressed_size += result.nbytes
        
        return result
    
    def decompress(self, compressed_message: np.ndarray) -> np.ndarray:
        """
        解压缩消息
        
        Args:
            compressed_message: 压缩后的消息
        
        Returns:
            解压缩后的消息
        """
        if not self.is_fitted:
            # 如果未拟合，使用零填充
            result = np.zeros(self.input_dim, dtype=np.float32)
            result[:len(compressed_message)] = compressed_message
        else:
            # 逆PCA变换
            message_scaled = self.pca.inverse_transform(compressed_message.reshape(1, -1))
            
            # 逆标准化
            result = self.scaler.inverse_transform(message_scaled)[0]
        
        return result


class AutoencoderCompressor(MessageCompressor):
    """
    自编码器消息压缩器
    使用神经网络进行非线性压缩
    """
    
    def __init__(
        self,
        input_dim: int,
        compressed_dim: int,
        hidden_dims: List[int] = [64, 32],
        learning_rate: float = 1e-3,
        device: Optional[torch.device] = None
    ):
        """
        初始化自编码器压缩器
        
        Args:
            input_dim: 输入维度
            compressed_dim: 压缩后的维度
            hidden_dims: 隐藏层维度列表
            learning_rate: 学习率
            device: 计算设备
        """
        super().__init__(input_dim, compressed_dim, device)
        
        self.hidden_dims = hidden_dims
        self.learning_rate = learning_rate
        
        # 构建自编码器
        self._build_autoencoder()
        
        # 优化器
        self.optimizer = torch.optim.Adam(
            self.autoencoder.parameters(),
            lr=learning_rate
        )
        
        # 损失函数
        self.criterion = nn.MSELoss()
        
        # 训练数据缓冲区
        self.training_buffer: List[np.ndarray] = []
        self.max_buffer_size = 500
        self.batch_size = 32
    
    def _build_autoencoder(self):
        """构建自编码器网络"""
        # 编码器
        encoder_layers = []
        prev_dim = self.input_dim
        
        for hidden_dim in self.hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            encoder_layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        encoder_layers.append(nn.Linear(prev_dim, self.compressed_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # 解码器
        decoder_layers = []
        prev_dim = self.compressed_dim
        
        for hidden_dim in reversed(self.hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            decoder_layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(prev_dim, self.input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
        
        # 完整自编码器
        self.autoencoder = nn.Sequential(
            self.encoder,
            self.decoder
        )
        
        # 移动到设备
        self.encoder.to(self.device)
        self.decoder.to(self.device)
        self.autoencoder.to(self.device)
    
    def add_training_sample(self, message: np.ndarray):
        """
        添加训练样本
        
        Args:
            message: 消息样本
        """
        if len(self.training_buffer) < self.max_buffer_size:
            self.training_buffer.append(message.copy())
    
    def train_step(self) -> float:
        """
        执行一步训练
        
        Returns:
            损失值
        """
        if len(self.training_buffer) < self.batch_size:
            return 0.0
        
        # 随机采样
        indices = np.random.choice(
            len(self.training_buffer),
            self.batch_size,
            replace=False
        )
        
        batch = np.array([self.training_buffer[i] for i in indices])
        batch_tensor = torch.FloatTensor(batch).to(self.device)
        
        # 前向传播
        reconstructed = self.autoencoder(batch_tensor)
        loss = self.criterion(reconstructed, batch_tensor)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def compress(self, message: np.ndarray) -> np.ndarray:
        """
        压缩消息
        
        Args:
            message: 原始消息
        
        Returns:
            压缩后的消息
        """
        # 添加到训练缓冲区（用于在线学习）
        self.add_training_sample(message)
        
        # 执行训练（如果有足够数据）
        if len(self.training_buffer) >= self.batch_size:
            self.train_step()
        
        # 编码
        with torch.no_grad():
            message_tensor = torch.FloatTensor(message).unsqueeze(0).to(self.device)
            compressed = self.encoder(message_tensor)
            result = compressed.cpu().numpy()[0]
        
        # 更新统计
        self.total_compressions += 1
        self.total_original_size += message.nbytes
        self.total_compressed_size += result.nbytes
        
        return result
    
    def decompress(self, compressed_message: np.ndarray) -> np.ndarray:
        """
        解压缩消息
        
        Args:
            compressed_message: 压缩后的消息
        
        Returns:
            解压缩后的消息
        """
        with torch.no_grad():
            compressed_tensor = torch.FloatTensor(compressed_message).unsqueeze(0).to(self.device)
            reconstructed = self.decoder(compressed_tensor)
            result = reconstructed.cpu().numpy()[0]
        
        return result
    
    def save_model(self, path: str):
        """
        保存模型
        
        Args:
            path: 保存路径
        """
        torch.save({
            'encoder_state_dict': self.encoder.state_dict(),
            'decoder_state_dict': self.decoder.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'input_dim': self.input_dim,
            'compressed_dim': self.compressed_dim,
            'hidden_dims': self.hidden_dims
        }, path)
    
    def load_model(self, path: str):
        """
        加载模型
        
        Args:
            path: 加载路径
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.encoder.load_state_dict(checkpoint['encoder_state_dict'])
        self.decoder.load_state_dict(checkpoint['decoder_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        self.encoder.to(self.device)
        self.decoder.to(self.device)


class AdaptiveCompressor(MessageCompressor):
    """
    自适应消息压缩器
    根据消息重要性动态选择压缩率
    """
    
    def __init__(
        self,
        input_dim: int,
        base_compressed_dim: int = 16,
        max_compressed_dim: int = 32,
        min_compressed_dim: int = 4,
        importance_threshold: float = 0.5,
        device: Optional[torch.device] = None
    ):
        """
        初始化自适应压缩器
        
        Args:
            input_dim: 输入维度
            base_compressed_dim: 基础压缩维度
            max_compressed_dim: 最大压缩维度
            min_compressed_dim: 最小压缩维度
            importance_threshold: 重要性阈值
            device: 计算设备
        """
        super().__init__(input_dim, base_compressed_dim, device)
        
        self.base_compressed_dim = base_compressed_dim
        self.max_compressed_dim = max_compressed_dim
        self.min_compressed_dim = min_compressed_dim
        self.importance_threshold = importance_threshold
        
        # 不同压缩率的压缩器
        self.compressors: Dict[int, MessageCompressor] = {}
        
        # 预创建几个常用压缩器
        for dim in [min_compressed_dim, base_compressed_dim, max_compressed_dim]:
            if dim < input_dim:
                self.compressors[dim] = PCACompressor(
                    input_dim=input_dim,
                    compressed_dim=dim,
                    device=device
                )
    
    def _compute_importance(self, message: np.ndarray) -> float:
        """
        计算消息重要性
        
        Args:
            message: 消息
        
        Returns:
            重要性分数（0-1）
        """
        # 方法1: 基于方差
        variance = np.var(message)
        
        # 方法2: 基于L2范数
        norm = np.linalg.norm(message)
        
        # 方法3: 基于变化幅度
        abs_mean = np.mean(np.abs(message))
        
        # 综合评分
        importance = (variance * 0.3 + norm * 0.4 + abs_mean * 0.3)
        
        # 归一化
        importance = min(1.0, importance / 10.0)
        
        return importance
    
    def _select_compressed_dim(self, importance: float) -> int:
        """
        根据重要性选择压缩维度
        
        Args:
            importance: 重要性分数
        
        Returns:
            压缩维度
        """
        if importance >= self.importance_threshold:
            # 高重要性：使用较大维度（压缩率低）
            return self.max_compressed_dim
        elif importance >= self.importance_threshold * 0.5:
            # 中等重要性：使用基础维度
            return self.base_compressed_dim
        else:
            # 低重要性：使用小维度（压缩率高）
            return self.min_compressed_dim
    
    def compress(self, message: np.ndarray) -> np.ndarray:
        """
        自适应压缩消息
        
        Args:
            message: 原始消息
        
        Returns:
            压缩后的消息（前4位存储重要性，后续为实际内容）
        """
        # 计算重要性
        importance = self._compute_importance(message)
        
        # 选择压缩维度
        compressed_dim = self._select_compressed_dim(importance)
        
        # 获取对应压缩器
        if compressed_dim not in self.compressors:
            self.compressors[compressed_dim] = PCACompressor(
                input_dim=self.input_dim,
                compressed_dim=compressed_dim,
                device=self.device
            )
        
        compressor = self.compressors[compressed_dim]
        
        # 压缩
        compressed_content = compressor.compress(message)
        
        # 添加重要性和压缩维度信息（使用前两个元素）
        # 实际应用中可以使用更高效的编码方式
        result = np.zeros(compressed_dim + 2, dtype=np.float32)
        result[0] = importance
        result[1] = compressed_dim
        result[2:] = compressed_content
        
        # 更新统计
        self.total_compressions += 1
        self.total_original_size += message.nbytes
        self.total_compressed_size += result.nbytes
        
        return result
    
    def decompress(self, compressed_message: np.ndarray) -> np.ndarray:
        """
        解压缩自适应编码的消息
        
        Args:
            compressed_message: 压缩后的消息
        
        Returns:
            解压缩后的消息
        """
        # 提取信息
        importance = compressed_message[0]
        compressed_dim = int(compressed_message[1])
        compressed_content = compressed_message[2:2 + compressed_dim]
        
        # 获取对应压缩器
        if compressed_dim not in self.compressors:
            # 如果没有对应压缩器，使用零填充
            result = np.zeros(self.input_dim, dtype=np.float32)
            result[:len(compressed_content)] = compressed_content
            return result
        
        compressor = self.compressors[compressed_dim]
        
        # 解压缩
        return compressor.decompress(compressed_content)

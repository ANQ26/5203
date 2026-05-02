"""
智能体通信与去中心化控制模块
支持去中心化控制、智能体间通信、自适应通信频率等功能
"""

from .communicator import (
    Communicator,
    DecentralizedCommunicator,
    CentralizedCommunicator,
    HybridCommunicator,
    Message,
    CommunicationLog
)

from .message_compression import (
    MessageCompressor,
    PCACompressor,
    AutoencoderCompressor
)

__all__ = [
    'Communicator',
    'DecentralizedCommunicator',
    'CentralizedCommunicator',
    'HybridCommunicator',
    'Message',
    'CommunicationLog',
    'MessageCompressor',
    'PCACompressor',
    'AutoencoderCompressor'
]

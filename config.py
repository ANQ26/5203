"""
多智能体强化学习交通信号协同优化系统配置文件
"""
import os
import torch
from dataclasses import dataclass, field
from typing import List, Optional

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


@dataclass
class SUMOConfig:
    """SUMO仿真配置"""
    sumo_home: str = os.environ.get("SUMO_HOME", "C:/Program Files (x86)/Eclipse/Sumo")
    sumo_cfg: str = os.path.join(PROJECT_ROOT, "sumo_config", "simulation.sumocfg")
    net_file: str = os.path.join(PROJECT_ROOT, "sumo_config", "network.net.xml")
    route_file: str = os.path.join(PROJECT_ROOT, "sumo_config", "routes.rou.xml")
    use_gui: bool = False
    max_steps: int = 1000
    delta_time: float = 1.0
    seed: int = 42
    total_vehicles: int = 1000
    spawn_rate: float = 0.5
    min_green: int = 5
    max_green: int = 60
    yellow_time: int = 3
    red_time: int = 2


@dataclass
class GNNConfig:
    """图神经网络配置"""
    hidden_dim: int = 64
    output_dim: int = 32
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    use_gat: bool = True
    use_spatio_temporal: bool = True
    temporal_window: int = 5
    connection_threshold: float = 500.0


@dataclass
class MARLConfig:
    """多智能体强化学习配置"""
    algorithm: str = 'PPO'
    hidden_dim: int = 128
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    ppo_epochs: int = 10
    batch_size: int = 64
    buffer_size: int = 10000
    
    # DQN specific
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    target_update_freq: int = 100
    use_double_dqn: bool = True
    use_dueling_dqn: bool = True


@dataclass
class RewardConfig:
    """混合奖励机制配置"""
    local_weight: float = 0.6
    global_weight: float = 0.4
    fairness_weight: float = 0.2
    queue_penalty_weight: float = 1.0
    wait_time_penalty_weight: float = 0.5
    throughput_weight: float = 0.8
    switch_penalty: float = 0.1
    use_normalization: bool = True
    reward_clip: float = 10.0


@dataclass
class CommunicationConfig:
    """通信与去中心化控制配置"""
    mode: str = 'hybrid'
    frequency: int = 1
    max_neighbors: int = 4
    adaptive: bool = True
    compression_enabled: bool = True
    compression_rate: float = 0.5
    communication_range: float = 800.0
    congestion_threshold: float = 0.7


@dataclass
class TrainingConfig:
    """训练配置"""
    num_episodes: int = 100
    eval_frequency: int = 10
    save_frequency: int = 50
    use_gpu: bool = True
    save_dir: str = os.path.join(PROJECT_ROOT, "checkpoints")
    log_dir: str = os.path.join(PROJECT_ROOT, "logs")


@dataclass
class EvaluationConfig:
    """评估配置"""
    metrics: List[str] = field(default_factory=lambda: [
        'average_travel_time',
        'average_queue_length',
        'throughput',
        'delay'
    ])
    num_eval_episodes: int = 5


@dataclass
class Config:
    """整合所有配置"""
    sumo: SUMOConfig = field(default_factory=SUMOConfig)
    gnn: GNNConfig = field(default_factory=GNNConfig)
    marl: MARLConfig = field(default_factory=MARLConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    communication: CommunicationConfig = field(default_factory=CommunicationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    def create_directories(self):
        """创建必要的目录"""
        directories = [
            self.training.save_dir,
            self.training.log_dir,
            os.path.join(PROJECT_ROOT, "sumo_config"),
            os.path.join(PROJECT_ROOT, "checkpoints"),
        ]
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)


def get_config() -> Config:
    """获取配置实例"""
    config = Config()
    config.create_directories()
    return config


# 默认配置实例
_config: Optional[Config] = None


def default_config() -> Config:
    """获取默认配置（单例）"""
    global _config
    if _config is None:
        _config = get_config()
    return _config

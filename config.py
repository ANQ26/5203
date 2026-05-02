"""
多智能体强化学习交通信号协同优化系统配置文件
增强版本：解耦参数与配置，统一路径管理，支持环境变量
"""

import os
import json
import torch
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path

# 全局项目根目录缓存
_PROJECT_ROOT: Optional[str] = None
_CONFIG_INSTANCE: Optional['Config'] = None


def get_project_root() -> str:
    """
    获取项目根目录
    优先从环境变量读取，否则自动检测
    
    Returns:
        项目根目录绝对路径
    """
    global _PROJECT_ROOT
    
    if _PROJECT_ROOT is not None:
        return _PROJECT_ROOT
    
    env_root = os.environ.get('TRAFFIC_PROJECT_ROOT')
    if env_root and os.path.exists(env_root):
        _PROJECT_ROOT = os.path.abspath(env_root)
        return _PROJECT_ROOT
    
    current_file = Path(__file__).resolve()
    _PROJECT_ROOT = str(current_file.parent)
    return _PROJECT_ROOT


def set_project_root(path: str):
    """
    手动设置项目根目录
    
    Args:
        path: 项目根目录路径
    """
    global _PROJECT_ROOT
    if os.path.exists(path):
        _PROJECT_ROOT = os.path.abspath(path)


def get_env_var(name: str, default: Any = None, type_cast: type = None) -> Any:
    """
    从环境变量获取配置值
    
    Args:
        name: 环境变量名
        default: 默认值
        type_cast: 类型转换函数
    
    Returns:
        配置值
    """
    value = os.environ.get(name)
    if value is None:
        return default
    
    if type_cast is not None:
        try:
            if type_cast == bool:
                return value.lower() in ('true', '1', 'yes', 'on')
            return type_cast(value)
        except (ValueError, TypeError):
            return default
    
    return value


@dataclass
class PathConfig:
    """
    路径配置
    集中管理所有路径相关配置
    """
    project_root: str = ""
    
    sumo_config_dir: str = ""
    checkpoints_dir: str = ""
    logs_dir: str = ""
    results_dir: str = ""
    plots_dir: str = ""
    temp_dir: str = ""
    
    sumo_cfg: str = ""
    net_file: str = ""
    route_file: str = ""
    
    def __post_init__(self):
        if not self.project_root:
            self.project_root = get_project_root()
        self._init_default_paths()
    
    def _init_default_paths(self):
        """初始化默认路径"""
        root = self.project_root
        
        self.sumo_config_dir = self.sumo_config_dir or os.path.join(root, 'sumo_config')
        self.checkpoints_dir = self.checkpoints_dir or os.path.join(root, 'checkpoints')
        self.logs_dir = self.logs_dir or os.path.join(root, 'logs')
        self.results_dir = self.results_dir or os.path.join(root, 'results')
        self.plots_dir = self.plots_dir or os.path.join(root, 'plots')
        self.temp_dir = self.temp_dir or os.path.join(root, 'temp')
        
        self.sumo_cfg = self.sumo_cfg or os.path.join(self.sumo_config_dir, 'simulation.sumocfg')
        self.net_file = self.net_file or os.path.join(self.sumo_config_dir, 'network.net.xml')
        self.route_file = self.route_file or os.path.join(self.sumo_config_dir, 'routes.rou.xml')
    
    def create_directories(self) -> List[str]:
        """
        创建所有必要的目录
        
        Returns:
            创建的目录列表
        """
        dirs_to_create = [
            self.sumo_config_dir,
            self.checkpoints_dir,
            self.logs_dir,
            self.results_dir,
            self.plots_dir,
            self.temp_dir
        ]
        
        created = []
        for dir_path in dirs_to_create:
            if not os.path.exists(dir_path):
                try:
                    os.makedirs(dir_path, exist_ok=True)
                    created.append(dir_path)
                except OSError:
                    pass
        
        return created
    
    def validate(self) -> Tuple[bool, List[str]]:
        """
        验证路径配置
        
        Returns:
            (是否有效, 问题列表)
        """
        issues = []
        
        if not os.path.exists(self.project_root):
            issues.append(f"项目根目录不存在: {self.project_root}")
        
        sumo_files = [
            ('SUMO配置文件', self.sumo_cfg),
            ('路网文件', self.net_file),
            ('路由文件', self.route_file)
        ]
        
        for name, path in sumo_files:
            if not os.path.exists(path):
                issues.append(f"⚠  {name}不存在: {path}")
        
        return len(issues) == 0, issues
    
    def to_dict(self) -> Dict[str, str]:
        """转换为字典"""
        return asdict(self)


@dataclass
class SUMOConfig:
    """SUMO仿真配置"""
    sumo_home: str = ""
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
    
    def __post_init__(self):
        if not self.sumo_home:
            self.sumo_home = os.environ.get("SUMO_HOME", "")
        
        if not self.sumo_home:
            possible_paths = [
                "C:/Program Files (x86)/Eclipse/Sumo",
                "C:/Program Files/Eclipse/Sumo",
                "/usr/share/sumo",
                "/usr/local/share/sumo"
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    self.sumo_home = path
                    break
    
    @classmethod
    def from_env(cls) -> 'SUMOConfig':
        """从环境变量创建配置"""
        return cls(
            sumo_home=get_env_var('SUMO_HOME', ''),
            use_gui=get_env_var('SUMO_USE_GUI', False, bool),
            max_steps=get_env_var('SUMO_MAX_STEPS', 1000, int),
            seed=get_env_var('SUMO_SEED', 42, int)
        )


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
    
    @classmethod
    def from_env(cls) -> 'GNNConfig':
        """从环境变量创建配置"""
        return cls(
            hidden_dim=get_env_var('GNN_HIDDEN_DIM', 64, int),
            output_dim=get_env_var('GNN_OUTPUT_DIM', 32, int),
            num_layers=get_env_var('GNN_NUM_LAYERS', 2, int),
            num_heads=get_env_var('GNN_NUM_HEADS', 4, int),
            dropout=get_env_var('GNN_DROPOUT', 0.1, float),
            use_gat=get_env_var('GNN_USE_GAT', True, bool),
            use_spatio_temporal=get_env_var('GNN_USE_SPATIO_TEMPORAL', True, bool),
            temporal_window=get_env_var('GNN_TEMPORAL_WINDOW', 5, int)
        )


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
    
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    target_update_freq: int = 100
    use_double_dqn: bool = True
    use_dueling_dqn: bool = True
    
    @classmethod
    def from_env(cls) -> 'MARLConfig':
        """从环境变量创建配置"""
        return cls(
            algorithm=get_env_var('MARL_ALGORITHM', 'PPO'),
            hidden_dim=get_env_var('MARL_HIDDEN_DIM', 128, int),
            learning_rate=get_env_var('MARL_LR', 3e-4, float),
            gamma=get_env_var('MARL_GAMMA', 0.99, float),
            batch_size=get_env_var('MARL_BATCH_SIZE', 64, int),
            buffer_size=get_env_var('MARL_BUFFER_SIZE', 10000, int)
        )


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
    
    @classmethod
    def from_env(cls) -> 'RewardConfig':
        """从环境变量创建配置"""
        return cls(
            local_weight=get_env_var('REWARD_LOCAL_WEIGHT', 0.6, float),
            global_weight=get_env_var('REWARD_GLOBAL_WEIGHT', 0.4, float),
            fairness_weight=get_env_var('REWARD_FAIRNESS_WEIGHT', 0.2, float)
        )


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
    
    @classmethod
    def from_env(cls) -> 'CommunicationConfig':
        """从环境变量创建配置"""
        return cls(
            mode=get_env_var('COMM_MODE', 'hybrid'),
            frequency=get_env_var('COMM_FREQUENCY', 1, int),
            max_neighbors=get_env_var('COMM_MAX_NEIGHBORS', 4, int),
            adaptive=get_env_var('COMM_ADAPTIVE', True, bool)
        )


@dataclass
class TrainingConfig:
    """训练配置"""
    num_episodes: int = 100
    eval_frequency: int = 10
    save_frequency: int = 50
    use_gpu: bool = True
    device: str = ""
    
    def __post_init__(self):
        if not self.device:
            if self.use_gpu and torch.cuda.is_available():
                self.device = 'cuda'
            else:
                self.device = 'cpu'
    
    @classmethod
    def from_env(cls) -> 'TrainingConfig':
        """从环境变量创建配置"""
        use_gpu = get_env_var('TRAIN_USE_GPU', True, bool)
        return cls(
            num_episodes=get_env_var('TRAIN_NUM_EPISODES', 100, int),
            eval_frequency=get_env_var('TRAIN_EVAL_FREQ', 10, int),
            save_frequency=get_env_var('TRAIN_SAVE_FREQ', 50, int),
            use_gpu=use_gpu
        )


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
    render: bool = False
    
    @classmethod
    def from_env(cls) -> 'EvaluationConfig':
        """从环境变量创建配置"""
        return cls(
            num_eval_episodes=get_env_var('EVAL_NUM_EPISODES', 5, int),
            render=get_env_var('EVAL_RENDER', False, bool)
        )


@dataclass
class LoggingConfig:
    """日志配置"""
    level: str = 'INFO'
    use_file: bool = True
    use_console: bool = True
    max_file_size_mb: int = 10
    backup_count: int = 5
    format: str = 'standard'
    
    @classmethod
    def from_env(cls) -> 'LoggingConfig':
        """从环境变量创建配置"""
        return cls(
            level=get_env_var('LOG_LEVEL', 'INFO'),
            use_file=get_env_var('LOG_USE_FILE', True, bool),
            use_console=get_env_var('LOG_USE_CONSOLE', True, bool)
        )


@dataclass
class Config:
    """
    整合所有配置
    支持从环境变量、字典、JSON文件加载
    """
    
    paths: PathConfig = field(default_factory=PathConfig)
    sumo: SUMOConfig = field(default_factory=SUMOConfig)
    gnn: GNNConfig = field(default_factory=GNNConfig)
    marl: MARLConfig = field(default_factory=MARLConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    communication: CommunicationConfig = field(default_factory=CommunicationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    
    _initialized: bool = field(default=False, repr=False)
    
    def __post_init__(self):
        self._initialized = True
    
    @classmethod
    def from_env(cls) -> 'Config':
        """
        从环境变量创建配置
        
        Returns:
            配置实例
        """
        return cls(
            paths=PathConfig(),
            sumo=SUMOConfig.from_env(),
            gnn=GNNConfig.from_env(),
            marl=MARLConfig.from_env(),
            reward=RewardConfig.from_env(),
            communication=CommunicationConfig.from_env(),
            training=TrainingConfig.from_env(),
            evaluation=EvaluationConfig.from_env(),
            logging=LoggingConfig.from_env()
        )
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """
        从字典创建配置
        
        Args:
            config_dict: 配置字典
        
        Returns:
            配置实例
        """
        paths_config = config_dict.get('paths', {})
        if isinstance(paths_config, dict):
            paths = PathConfig(**paths_config)
        else:
            paths = paths_config
        
        return cls(
            paths=paths,
            sumo=SUMOConfig(**config_dict.get('sumo', {})),
            gnn=GNNConfig(**config_dict.get('gnn', {})),
            marl=MARLConfig(**config_dict.get('marl', {})),
            reward=RewardConfig(**config_dict.get('reward', {})),
            communication=CommunicationConfig(**config_dict.get('communication', {})),
            training=TrainingConfig(**config_dict.get('training', {})),
            evaluation=EvaluationConfig(**config_dict.get('evaluation', {})),
            logging=LoggingConfig(**config_dict.get('logging', {}))
        )
    
    @classmethod
    def from_json(cls, file_path: str) -> 'Config':
        """
        从JSON文件加载配置
        
        Args:
            file_path: JSON文件路径
        
        Returns:
            配置实例
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        
        Returns:
            配置字典
        """
        return {
            'paths': self.paths.to_dict(),
            'sumo': asdict(self.sumo),
            'gnn': asdict(self.gnn),
            'marl': asdict(self.marl),
            'reward': asdict(self.reward),
            'communication': asdict(self.communication),
            'training': asdict(self.training),
            'evaluation': asdict(self.evaluation),
            'logging': asdict(self.logging)
        }
    
    def to_json(self, file_path: str, indent: int = 2) -> bool:
        """
        保存配置到JSON文件
        
        Args:
            file_path: 文件路径
            indent: 缩进
        
        Returns:
            是否成功
        """
        try:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(self.to_dict(), f, indent=indent, default=str)
            return True
        except Exception:
            return False
    
    def update(self, overrides: Dict[str, Any]) -> 'Config':
        """
        用覆盖值更新配置
        
        Args:
            overrides: 覆盖值字典，支持嵌套键如 'training.num_episodes'
        
        Returns:
            更新后的配置（链式调用）
        """
        for key, value in overrides.items():
            if '.' in key:
                parts = key.split('.')
                if len(parts) == 2:
                    section, attr = parts
                    if hasattr(self, section):
                        section_obj = getattr(self, section)
                        if hasattr(section_obj, attr):
                            setattr(section_obj, attr, value)
            else:
                if hasattr(self, key):
                    setattr(self, key, value)
        
        return self
    
    def validate(self) -> Tuple[bool, List[str]]:
        """
        验证整个配置
        
        Returns:
            (是否有效, 问题列表)
        """
        all_issues = []
        
        valid, issues = self.paths.validate()
        if not valid:
            all_issues.extend(issues)
        
        if self.marl.algorithm not in ['PPO', 'DQN']:
            all_issues.append(f"不支持的算法: {self.marl.algorithm}")
        
        if self.communication.mode not in ['decentralized', 'centralized', 'hybrid']:
            all_issues.append(f"不支持的通信模式: {self.communication.mode}")
        
        if self.marl.batch_size <= 0:
            all_issues.append(f"batch_size必须大于0: {self.marl.batch_size}")
        
        if self.training.num_episodes <= 0:
            all_issues.append(f"num_episodes必须大于0: {self.training.num_episodes}")
        
        return len(all_issues) == 0, all_issues
    
    def create_directories(self) -> List[str]:
        """
        创建所有必要的目录
        
        Returns:
            创建的目录列表
        """
        return self.paths.create_directories()
    
    def get_device(self) -> torch.device:
        """
        获取PyTorch设备
        
        Returns:
            torch.device实例
        """
        return torch.device(self.training.device)


def get_config() -> Config:
    """
    获取默认配置实例
    
    Returns:
        配置实例
    """
    return Config()


def default_config() -> Config:
    """
    获取单例默认配置
    
    Returns:
        单例配置实例
    """
    global _CONFIG_INSTANCE
    if _CONFIG_INSTANCE is None:
        _CONFIG_INSTANCE = Config.from_env()
        _CONFIG_INSTANCE.create_directories()
    return _CONFIG_INSTANCE


def reset_default_config():
    """重置单例配置"""
    global _CONFIG_INSTANCE
    _CONFIG_INSTANCE = None


def create_config_from_args(args: Dict[str, Any]) -> Config:
    """
    从参数字典创建配置
    
    Args:
        args: 参数字典（通常来自argparse）
    
    Returns:
        配置实例
    """
    config = default_config()
    
    overrides = {}
    
    if 'algorithm' in args:
        overrides['marl.algorithm'] = args['algorithm']
    
    if 'gnn_type' in args:
        overrides['gnn.use_gat'] = args['gnn_type'] == 'GAT'
    
    if 'use_spatio_temporal' in args:
        overrides['gnn.use_spatio_temporal'] = args['use_spatio_temporal']
    
    if 'comm_mode' in args:
        overrides['communication.mode'] = args['comm_mode']
    
    if 'num_episodes' in args:
        overrides['training.num_episodes'] = args['num_episodes']
    
    if 'eval_frequency' in args:
        overrides['training.eval_frequency'] = args['eval_frequency']
    
    if 'save_frequency' in args:
        overrides['training.save_frequency'] = args['save_frequency']
    
    if 'num_eval_episodes' in args:
        overrides['evaluation.num_eval_episodes'] = args['num_eval_episodes']
    
    if 'use_gui' in args:
        overrides['sumo.use_gui'] = args['use_gui']
    
    if 'max_steps' in args:
        overrides['sumo.max_steps'] = args['max_steps']
    
    if 'use_gpu' in args:
        overrides['training.use_gpu'] = args['use_gpu']
    
    if 'force_cpu' in args and args['force_cpu']:
        overrides['training.use_gpu'] = False
    
    if 'log_level' in args:
        overrides['logging.level'] = args['log_level']
    
    config.update(overrides)
    
    if 'model_dir' in args and args['model_dir']:
        config.paths.checkpoints_dir = args['model_dir']
    
    return config

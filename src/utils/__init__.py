"""
工具模块
包含日志系统、环境检测、可视化、资源管理等工具
"""

from .logger import (
    setup_logger,
    get_logger,
    log_exception,
    log_execution_time,
    LoggerManager
)

from .environment_detector import (
    EnvironmentDetector,
    DetectionResult,
    detect_all_environments,
    get_environment_info
)

from .visualization import (
    TrainingVisualizer,
    MetricTracker,
    plot_training_curves,
    plot_congestion_metrics,
    plot_communication_stats,
    create_training_report
)

from .resource_manager import (
    ResourceManager,
    safe_context,
    cleanup_resources,
    get_memory_usage,
    get_gpu_memory_usage
)

from .path_manager import (
    PathManager,
    ensure_path_exists,
    get_default_paths,
    find_latest_checkpoint,
    sanitize_path
)

from .exceptions import (
    TrafficSignalException,
    EnvironmentError,
    ModelError,
    ConfigurationError,
    TrainingError,
    handle_exception,
    safe_execute
)

__all__ = [
    # Logger
    'setup_logger',
    'get_logger',
    'log_exception',
    'log_execution_time',
    'LoggerManager',
    
    # Environment Detector
    'EnvironmentDetector',
    'DetectionResult',
    'detect_all_environments',
    'get_environment_info',
    
    # Visualization
    'TrainingVisualizer',
    'MetricTracker',
    'plot_training_curves',
    'plot_congestion_metrics',
    'plot_communication_stats',
    'create_training_report',
    
    # Resource Manager
    'ResourceManager',
    'safe_context',
    'cleanup_resources',
    'get_memory_usage',
    'get_gpu_memory_usage',
    
    # Path Manager
    'PathManager',
    'ensure_path_exists',
    'get_default_paths',
    'find_latest_checkpoint',
    'sanitize_path',
    
    # Exceptions
    'TrafficSignalException',
    'EnvironmentError',
    'ModelError',
    'ConfigurationError',
    'TrainingError',
    'handle_exception',
    'safe_execute'
]

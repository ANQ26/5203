"""
异常处理模块
定义项目特定的异常类和便捷的异常处理函数
"""

import sys
import traceback
import logging
from typing import Optional, Callable, Any, Type, Tuple, List
from dataclasses import dataclass
from datetime import datetime

logger = logging.getLogger(__name__)


class TrafficSignalException(Exception):
    """
    项目基础异常类
    所有项目异常都应该继承此类
    """
    
    def __init__(
        self,
        message: str,
        error_code: str = "ERR_UNKNOWN",
        details: Optional[dict] = None,
        original_exception: Optional[Exception] = None
    ):
        """
        初始化异常
        
        Args:
            message: 错误消息
            error_code: 错误代码
            details: 详细信息字典
            original_exception: 原始异常
        """
        self.message = message
        self.error_code = error_code
        self.details = details or {}
        self.original_exception = original_exception
        self.timestamp = datetime.now()
        
        full_message = f"[{error_code}] {message}"
        super().__init__(full_message)
    
    def get_details(self) -> dict:
        """
        获取完整的错误详情
        
        Returns:
            错误详情字典
        """
        return {
            'error_code': self.error_code,
            'message': self.message,
            'timestamp': self.timestamp.isoformat(),
            'details': self.details,
            'original_type': type(self.original_exception).__name__ if self.original_exception else None,
            'original_message': str(self.original_exception) if self.original_exception else None
        }
    
    def log(self, logger_instance: Optional[logging.Logger] = None, level: int = logging.ERROR):
        """
        记录异常到日志
        
        Args:
            logger_instance: 日志器实例
            level: 日志级别
        """
        log = logger_instance or logger
        
        log.log(level, "=" * 60)
        log.log(level, f"异常: {type(self).__name__}")
        log.log(level, f"错误代码: {self.error_code}")
        log.log(level, f"消息: {self.message}")
        log.log(level, f"时间: {self.timestamp}")
        
        if self.details:
            log.log(level, f"详情:")
            for key, value in self.details.items():
                log.log(level, f"  {key}: {value}")
        
        if self.original_exception:
            log.log(level, f"原始异常: {type(self.original_exception).__name__}")
            log.log(level, f"原始消息: {str(self.original_exception)}")
        
        log.log(level, "=" * 60)


class ConfigurationError(TrafficSignalException):
    """
    配置错误异常
    用于配置文件错误、无效参数等
    """
    
    def __init__(
        self,
        message: str,
        config_key: Optional[str] = None,
        expected_value: Optional[str] = None,
        actual_value: Optional[str] = None,
        **kwargs
    ):
        details = kwargs.pop('details', {})
        
        if config_key:
            details['config_key'] = config_key
        if expected_value:
            details['expected_value'] = expected_value
        if actual_value:
            details['actual_value'] = actual_value
        
        super().__init__(
            message=message,
            error_code="ERR_CONFIG",
            details=details,
            **kwargs
        )


class EnvironmentError(TrafficSignalException):
    """
    环境错误异常
    用于缺少依赖、环境变量问题等
    """
    
    def __init__(
        self,
        message: str,
        missing_dependency: Optional[str] = None,
        environment_variable: Optional[str] = None,
        **kwargs
    ):
        details = kwargs.pop('details', {})
        
        if missing_dependency:
            details['missing_dependency'] = missing_dependency
        if environment_variable:
            details['environment_variable'] = environment_variable
        
        super().__init__(
            message=message,
            error_code="ERR_ENVIRONMENT",
            details=details,
            **kwargs
        )


class ModelError(TrafficSignalException):
    """
    模型错误异常
    用于模型加载失败、保存失败、推理错误等
    """
    
    def __init__(
        self,
        message: str,
        model_path: Optional[str] = None,
        model_type: Optional[str] = None,
        **kwargs
    ):
        details = kwargs.pop('details', {})
        
        if model_path:
            details['model_path'] = model_path
        if model_type:
            details['model_type'] = model_type
        
        super().__init__(
            message=message,
            error_code="ERR_MODEL",
            details=details,
            **kwargs
        )


class TrainingError(TrafficSignalException):
    """
    训练错误异常
    用于训练过程中的错误
    """
    
    def __init__(
        self,
        message: str,
        episode: Optional[int] = None,
        step: Optional[int] = None,
        agent_id: Optional[str] = None,
        **kwargs
    ):
        details = kwargs.pop('details', {})
        
        if episode is not None:
            details['episode'] = episode
        if step is not None:
            details['step'] = step
        if agent_id:
            details['agent_id'] = agent_id
        
        super().__init__(
            message=message,
            error_code="ERR_TRAINING",
            details=details,
            **kwargs
        )


class SimulationError(TrafficSignalException):
    """
    仿真错误异常
    用于SUMO仿真错误
    """
    
    def __init__(
        self,
        message: str,
        sumo_step: Optional[int] = None,
        traffic_light_id: Optional[str] = None,
        **kwargs
    ):
        details = kwargs.pop('details', {})
        
        if sumo_step is not None:
            details['sumo_step'] = sumo_step
        if traffic_light_id:
            details['traffic_light_id'] = traffic_light_id
        
        super().__init__(
            message=message,
            error_code="ERR_SIMULATION",
            details=details,
            **kwargs
        )


class CommunicationError(TrafficSignalException):
    """
    通信错误异常
    用于智能体间通信错误
    """
    
    def __init__(
        self,
        message: str,
        sender_id: Optional[int] = None,
        receiver_id: Optional[int] = None,
        **kwargs
    ):
        details = kwargs.pop('details', {})
        
        if sender_id is not None:
            details['sender_id'] = sender_id
        if receiver_id is not None:
            details['receiver_id'] = receiver_id
        
        super().__init__(
            message=message,
            error_code="ERR_COMMUNICATION",
            details=details,
            **kwargs
        )


def handle_exception(
    exception: Exception,
    logger_instance: Optional[logging.Logger] = None,
    reraise: bool = False,
    default_return: Any = None
) -> Any:
    """
    通用异常处理函数
    
    Args:
        exception: 异常对象
        logger_instance: 日志器
        reraise: 是否重新抛出
        default_return: 默认返回值
    
    Returns:
        default_return如果不重新抛出
    """
    log = logger_instance or logger
    
    # 如果是项目自定义异常，使用其log方法
    if isinstance(exception, TrafficSignalException):
        exception.log(log, logging.ERROR)
    else:
        # 处理标准异常
        log.error("=" * 60)
        log.error(f"捕获到未预期的异常: {type(exception).__name__}")
        log.error(f"消息: {str(exception)}")
        
        # 记录完整的堆栈跟踪
        log.error("堆栈跟踪:")
        tb_lines = traceback.format_exc().split('\n')
        for line in tb_lines:
            if line.strip():
                log.error(f"  {line}")
        
        log.error("=" * 60)
    
    if reraise:
        raise exception
    
    return default_return


def safe_execute(
    func: Callable,
    *args,
    logger_instance: Optional[logging.Logger] = None,
    default_return: Any = None,
    reraise_types: Tuple[Type[Exception], ...] = (),
    **kwargs
) -> Any:
    """
    安全执行函数的包装器
    
    Args:
        func: 要执行的函数
        *args: 位置参数
        logger_instance: 日志器
        default_return: 异常时的默认返回值
        reraise_types: 需要重新抛出的异常类型元组
        **kwargs: 关键字参数
    
    Returns:
        函数执行结果或default_return
    """
    try:
        return func(*args, **kwargs)
    except Exception as e:
        # 检查是否需要重新抛出
        if reraise_types and isinstance(e, reraise_types):
            raise
        
        # 处理异常
        return handle_exception(
            e,
            logger_instance=logger_instance,
            reraise=False,
            default_return=default_return
        )


def create_exception_context(
    context_message: str,
    logger_instance: Optional[logging.Logger] = None
) -> 'ExceptionContext':
    """
    创建异常上下文管理器
    
    Args:
        context_message: 上下文消息
        logger_instance: 日志器
    
    Returns:
        异常上下文管理器
    """
    return ExceptionContext(context_message, logger_instance)


class ExceptionContext:
    """
    异常上下文管理器
    用于在特定上下文中捕获和记录异常
    """
    
    def __init__(
        self,
        context_message: str,
        logger_instance: Optional[logging.Logger] = None,
        reraise: bool = False
    ):
        """
        初始化上下文管理器
        
        Args:
            context_message: 上下文消息
            logger_instance: 日志器
            reraise: 是否重新抛出异常
        """
        self.context_message = context_message
        self.logger = logger_instance or logger
        self.reraise = reraise
        self.exception_occurred = False
        self.caught_exception: Optional[Exception] = None
    
    def __enter__(self) -> 'ExceptionContext':
        return self
    
    def __exit__(
        self,
        exc_type: Optional[Type[Exception]],
        exc_val: Optional[Exception],
        exc_tb
    ) -> bool:
        if exc_type is not None:
            self.exception_occurred = True
            self.caught_exception = exc_val
            
            # 记录异常
            self.logger.error(f"在上下文中发生异常: {self.context_message}")
            
            if isinstance(exc_val, TrafficSignalException):
                exc_val.log(self.logger, logging.ERROR)
            else:
                self.logger.error(f"异常类型: {exc_type.__name__}")
                self.logger.error(f"异常消息: {exc_val}")
                
                # 记录堆栈
                import traceback
                tb_lines = traceback.format_exception(exc_type, exc_val, exc_tb)
                for line in tb_lines:
                    self.logger.error(f"  {line.strip()}")
            
            # 如果不重新抛出，返回True表示已处理
            return not self.reraise
        
        return False


def wrap_with_exception_handling(
    logger_instance: Optional[logging.Logger] = None,
    default_return: Any = None,
    reraise: bool = False
) -> Callable:
    """
    装饰器工厂：为函数添加异常处理
    
    Args:
        logger_instance: 日志器
        default_return: 异常时的默认返回值
        reraise: 是否重新抛出
    
    Returns:
        装饰器函数
    """
    def decorator(func: Callable) -> Callable:
        import functools
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                return handle_exception(
                    e,
                    logger_instance=logger_instance,
                    reraise=reraise,
                    default_return=default_return
                )
        
        return wrapper
    
    return decorator


def validate_config_value(
    value: Any,
    config_name: str,
    expected_type: Optional[Type] = None,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    allowed_values: Optional[List[Any]] = None,
    logger_instance: Optional[logging.Logger] = None
) -> bool:
    """
    验证配置值
    
    Args:
        value: 要验证的值
        config_name: 配置名称
        expected_type: 期望类型
        min_value: 最小值
        max_value: 最大值
        allowed_values: 允许的值列表
        logger_instance: 日志器
    
    Returns:
        是否有效
    """
    log = logger_instance or logger
    
    # 类型检查
    if expected_type and not isinstance(value, expected_type):
        log.error(f"配置 '{config_name}' 类型错误: 期望 {expected_type.__name__}, 实际 {type(value).__name__}")
        return False
    
    # 范围检查
    if min_value is not None and value < min_value:
        log.error(f"配置 '{config_name}' 值过小: {value}, 最小值 {min_value}")
        return False
    
    if max_value is not None and value > max_value:
        log.error(f"配置 '{config_name}' 值过大: {value}, 最大值 {max_value}")
        return False
    
    # 允许值检查
    if allowed_values is not None and value not in allowed_values:
        log.error(f"配置 '{config_name}' 值 '{value}' 不在允许列表中: {allowed_values}")
        return False
    
    return True

"""
日志系统模块
提供全局日志管理、异常捕获和性能追踪
"""

import logging
import sys
import os
import traceback
import time
import functools
from typing import Optional, Dict, Any, Callable
from datetime import datetime
from pathlib import Path
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler


class ColoredFormatter(logging.Formatter):
    """
    带颜色的日志格式化器
    在控制台中显示彩色日志
    """
    
    # ANSI颜色代码
    COLORS = {
        'DEBUG': '\033[36m',      # 青色
        'INFO': '\033[32m',       # 绿色
        'WARNING': '\033[33m',    # 黄色
        'ERROR': '\033[31m',      # 红色
        'CRITICAL': '\033[35m',   # 紫色
    }
    
    RESET = '\033[0m'
    
    def format(self, record: logging.LogRecord) -> str:
        # 格式化原始消息
        formatted = super().format(record)
        
        # 添加颜色（仅在控制台支持时）
        if sys.stdout.isatty() and record.levelname in self.COLORS:
            return f"{self.COLORS[record.levelname]}{formatted}{self.RESET}"
        
        return formatted


class LoggerManager:
    """
    日志管理器
    管理全局日志配置和多个日志器实例
    """
    
    _instance: Optional['LoggerManager'] = None
    _initialized: bool = False
    
    DEFAULT_LOG_LEVEL = logging.INFO
    DEFAULT_FORMAT = '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s'
    DEFAULT_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'
    
    def __new__(cls) -> 'LoggerManager':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._loggers: Dict[str, logging.Logger] = {}
        self._root_logger: Optional[logging.Logger] = None
        self._log_dir: Optional[str] = None
        self._initialized = True
    
    def setup(
        self,
        log_level: int = DEFAULT_LOG_LEVEL,
        log_dir: Optional[str] = None,
        log_file: Optional[str] = None,
        format_string: str = DEFAULT_FORMAT,
        date_format: str = DEFAULT_DATE_FORMAT,
        use_console: bool = True,
        use_file: bool = True,
        max_file_size: int = 10 * 1024 * 1024,  # 10MB
        backup_count: int = 5,
        colored_output: bool = True
    ) -> logging.Logger:
        """
        配置全局日志系统
        自动创建分级日志目录: logs/training/ 和 logs/errors/

        Args:
            log_level: 日志级别
            log_dir: 日志目录
            log_file: 日志文件名（如果未指定，自动生成）
            format_string: 日志格式字符串
            date_format: 日期格式
            use_console: 是否输出到控制台
            use_file: 是否输出到文件
            max_file_size: 单个日志文件最大大小
            backup_count: 保留的日志文件数
            colored_output: 是否使用彩色输出

        Returns:
            根日志器
        """
        self._log_dir = log_dir

        # 获取根日志器
        root_logger = logging.getLogger()
        root_logger.setLevel(log_level)

        # 清除现有处理器
        root_logger.handlers.clear()

        # 创建格式化器
        if colored_output:
            console_formatter = ColoredFormatter(format_string, date_format)
        else:
            console_formatter = logging.Formatter(format_string, date_format)

        file_formatter = logging.Formatter(format_string, date_format)

        # 添加控制台处理器
        if use_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(log_level)
            console_handler.setFormatter(console_formatter)
            root_logger.addHandler(console_handler)

        # 添加文件处理器（分级存储）
        if use_file and log_dir is not None:
            # 自动创建分级日志目录
            training_log_dir = os.path.join(log_dir, 'training')
            error_log_dir = os.path.join(log_dir, 'errors')
            os.makedirs(log_dir, exist_ok=True)
            os.makedirs(training_log_dir, exist_ok=True)
            os.makedirs(error_log_dir, exist_ok=True)

            # 生成日志文件名
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            if log_file is None:
                log_file = f'traffic_signal_{timestamp}.log'

            # 训练日志：记录所有级别
            training_log_path = os.path.join(training_log_dir, f'train_{timestamp}.log')
            training_handler = RotatingFileHandler(
                training_log_path,
                maxBytes=max_file_size,
                backupCount=backup_count,
                encoding='utf-8'
            )
            training_handler.setLevel(log_level)
            training_handler.setFormatter(file_formatter)
            root_logger.addHandler(training_handler)

            # 错误日志：仅记录 WARNING 及以上级别
            error_log_path = os.path.join(error_log_dir, f'error_{timestamp}.log')
            error_handler = RotatingFileHandler(
                error_log_path,
                maxBytes=max_file_size,
                backupCount=backup_count,
                encoding='utf-8'
            )
            error_handler.setLevel(logging.WARNING)
            error_handler.setFormatter(file_formatter)
            root_logger.addHandler(error_handler)

            # 主日志文件（兼容旧逻辑）
            main_log_path = os.path.join(log_dir, log_file)
            main_handler = RotatingFileHandler(
                main_log_path,
                maxBytes=max_file_size,
                backupCount=backup_count,
                encoding='utf-8'
            )
            main_handler.setLevel(log_level)
            main_handler.setFormatter(file_formatter)
            root_logger.addHandler(main_handler)

            print(f"日志文件将保存到: {main_log_path}")
            print(f"训练日志目录: {training_log_dir}")
            print(f"错误日志目录: {error_log_dir}")

        self._root_logger = root_logger

        # 记录系统信息
        root_logger.info("=" * 60)
        root_logger.info("交通信号协同优化系统 - 日志系统启动")
        root_logger.info(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        root_logger.info(f"日志级别: {logging.getLevelName(log_level)}")
        root_logger.info("=" * 60)

        return root_logger
    
    def get_logger(self, name: str) -> logging.Logger:
        """
        获取指定名称的日志器
        
        Args:
            name: 日志器名称
        
        Returns:
            日志器实例
        """
        if name not in self._loggers:
            self._loggers[name] = logging.getLogger(name)
        
        return self._loggers[name]
    
    def set_level(self, level: int):
        """
        设置全局日志级别
        
        Args:
            level: 日志级别
        """
        if self._root_logger:
            self._root_logger.setLevel(level)
        
        for logger in self._loggers.values():
            logger.setLevel(level)
    
    def shutdown(self):
        """关闭日志系统"""
        if self._root_logger:
            self._root_logger.info("日志系统关闭")
            logging.shutdown()


# 全局日志管理器实例
_logger_manager = LoggerManager()


def setup_logger(
    log_level: str = 'INFO',
    log_dir: Optional[str] = None,
    log_file: Optional[str] = None,
    **kwargs
) -> logging.Logger:
    """
    便捷函数：配置日志系统
    
    Args:
        log_level: 日志级别字符串 ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')
        log_dir: 日志目录
        log_file: 日志文件名
        **kwargs: 其他参数传递给 LoggerManager.setup
    
    Returns:
        根日志器
    """
    level_map = {
        'DEBUG': logging.DEBUG,
        'INFO': logging.INFO,
        'WARNING': logging.WARNING,
        'ERROR': logging.ERROR,
        'CRITICAL': logging.CRITICAL
    }
    
    level = level_map.get(log_level.upper(), logging.INFO)
    
    return _logger_manager.setup(
        log_level=level,
        log_dir=log_dir,
        log_file=log_file,
        **kwargs
    )


def get_logger(name: str) -> logging.Logger:
    """
    便捷函数：获取日志器
    
    Args:
        name: 日志器名称
    
    Returns:
        日志器实例
    """
    return _logger_manager.get_logger(name)


def log_exception(
    logger: Optional[logging.Logger] = None,
    level: int = logging.ERROR,
    include_traceback: bool = True,
    reraise: bool = False
) -> Callable:
    """
    装饰器：自动捕获并记录异常
    
    Args:
        logger: 日志器实例（如果为None，使用根日志器）
        level: 日志级别
        include_traceback: 是否包含堆栈跟踪
        reraise: 是否重新抛出异常
    
    Returns:
        装饰器函数
    """
    if logger is None:
        logger = logging.getLogger()
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                # 记录异常
                msg = f"函数 {func.__name__} 执行时发生异常: {type(e).__name__}: {str(e)}"
                
                if include_traceback:
                    logger.log(level, msg)
                    logger.log(level, "堆栈跟踪:")
                    for line in traceback.format_exc().split('\n'):
                        if line.strip():
                            logger.log(level, f"  {line}")
                else:
                    logger.log(level, msg)
                
                if reraise:
                    raise
                
                return None
        
        return wrapper
    
    return decorator


def log_execution_time(
    logger: Optional[logging.Logger] = None,
    level: int = logging.DEBUG,
    log_args: bool = False
) -> Callable:
    """
    装饰器：记录函数执行时间
    
    Args:
        logger: 日志器实例
        level: 日志级别
        log_args: 是否记录参数
    
    Returns:
        装饰器函数
    """
    if logger is None:
        logger = logging.getLogger()
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            
            try:
                result = func(*args, **kwargs)
                success = True
            except Exception as e:
                result = None
                success = False
                raise
            finally:
                end_time = time.time()
                duration_ms = (end_time - start_time) * 1000
                
                msg = f"函数 {func.__name__} 执行耗时: {duration_ms:.2f}ms"
                
                if log_args:
                    msg += f" | 参数: args={args[:3] if len(args) > 3 else args}, kwargs={kwargs}"
                
                if success:
                    logger.log(level, msg)
                else:
                    logger.log(level, f"{msg} (执行失败)")
            
            return result
        
        return wrapper
    
    return decorator


def log_exception_context(
    logger: logging.Logger,
    message: str,
    exception: Optional[Exception] = None,
    level: int = logging.ERROR
):
    """
    记录异常及其上下文信息
    
    Args:
        logger: 日志器
        message: 上下文消息
        exception: 异常对象
        level: 日志级别
    """
    logger.log(level, "=" * 60)
    logger.log(level, f"异常上下文: {message}")
    
    if exception:
        logger.log(level, f"异常类型: {type(exception).__name__}")
        logger.log(level, f"异常信息: {str(exception)}")
        
        # 记录堆栈跟踪
        logger.log(level, "堆栈跟踪:")
        tb_lines = traceback.format_exc().split('\n')
        for line in tb_lines:
            if line.strip():
                logger.log(level, f"  {line}")
    
    # 记录系统信息
    logger.log(level, f"系统信息:")
    logger.log(level, f"  Python版本: {sys.version}")
    logger.log(level, f"  平台: {sys.platform}")
    logger.log(level, f"  时间: {datetime.now().isoformat()}")
    logger.log(level, "=" * 60)


def create_component_logger(component_name: str) -> logging.Logger:
    """
    为特定组件创建日志器
    
    Args:
        component_name: 组件名称
    
    Returns:
        组件日志器
    """
    logger = get_logger(f"traffic_signal.{component_name}")
    
    # 添加组件标识过滤器
    class ComponentFilter(logging.Filter):
        def filter(self, record):
            record.component = component_name
            return True
    
    logger.addFilter(ComponentFilter())
    
    return logger

"""
资源管理模块
提供内存管理、GPU资源管理、安全上下文管理等功能
"""

import sys
import os
import gc
import signal
import atexit
import warnings
from typing import Optional, List, Dict, Any, Callable, ContextManager
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

# 尝试导入PyTorch
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


@dataclass
class MemorySnapshot:
    """
    内存快照
    """
    timestamp: datetime
    # CPU内存
    cpu_rss: int  # 驻留集大小（字节）
    cpu_vms: int  # 虚拟内存大小（字节）
    # GPU内存（如果可用）
    gpu_allocated: Optional[int] = None
    gpu_reserved: Optional[int] = None
    gpu_max_allocated: Optional[int] = None
    
    @staticmethod
    def _format_bytes(num_bytes: int) -> str:
        """格式化字节数"""
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if abs(num_bytes) < 1024.0:
                return f"{num_bytes:3.1f} {unit}"
            num_bytes /= 1024.0
        return f"{num_bytes:.1f} PB"
    
    def to_readable_dict(self) -> Dict[str, str]:
        """转换为人类可读的字典"""
        result = {
            'timestamp': self.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'cpu_rss': self._format_bytes(self.cpu_rss),
            'cpu_vms': self._format_bytes(self.cpu_vms),
        }
        
        if self.gpu_allocated is not None:
            result['gpu_allocated'] = self._format_bytes(self.gpu_allocated)
        if self.gpu_reserved is not None:
            result['gpu_reserved'] = self._format_bytes(self.gpu_reserved)
        if self.gpu_max_allocated is not None:
            result['gpu_max_allocated'] = self._format_bytes(self.gpu_max_allocated)
        
        return result


class ResourceManager:
    """
    资源管理器
    管理CPU/GPU内存、清理资源等
    """
    
    _instance: Optional['ResourceManager'] = None
    _registered_cleanups: List[Callable] = []
    
    def __new__(cls) -> 'ResourceManager':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._initialized = True
        self._snapshots: List[MemorySnapshot] = []
        self._peak_cpu_rss = 0
        self._peak_gpu_allocated = 0
        
        # 注册退出时清理
        atexit.register(self._cleanup_at_exit)
        
        # 注册信号处理器
        self._register_signal_handlers()
        
        logger.info("资源管理器已初始化")
    
    def _register_signal_handlers(self):
        """注册信号处理器"""
        def signal_handler(signum, frame):
            logger.warning(f"收到信号 {signum}，正在清理资源...")
            self.cleanup_all()
            sys.exit(128 + signum)
        
        # 尝试注册常见的终止信号
        for sig_name in ['SIGINT', 'SIGTERM', 'SIGBREAK']:
            try:
                sig = getattr(signal, sig_name, None)
                if sig:
                    signal.signal(sig, signal_handler)
            except (ValueError, AttributeError):
                pass
    
    def register_cleanup(self, cleanup_func: Callable):
        """
        注册清理函数
        
        Args:
            cleanup_func: 清理函数
        """
        if cleanup_func not in self._registered_cleanups:
            self._registered_cleanups.append(cleanup_func)
            logger.debug(f"注册清理函数: {cleanup_func.__name__}")
    
    def unregister_cleanup(self, cleanup_func: Callable):
        """
        注销清理函数
        
        Args:
            cleanup_func: 清理函数
        """
        if cleanup_func in self._registered_cleanups:
            self._registered_cleanups.remove(cleanup_func)
    
    def take_snapshot(self) -> MemorySnapshot:
        """
        拍摄当前内存快照
        
        Returns:
            内存快照
        """
        cpu_rss = 0
        cpu_vms = 0
        
        if PSUTIL_AVAILABLE:
            try:
                process = psutil.Process(os.getpid())
                memory_info = process.memory_info()
                cpu_rss = memory_info.rss
                cpu_vms = memory_info.vms
            except Exception as e:
                logger.debug(f"psutil获取内存信息失败: {e}，使用降级方式")
                cpu_rss, cpu_vms = self._fallback_memory_info()
        else:
            cpu_rss, cpu_vms = self._fallback_memory_info()
        
        gpu_allocated = None
        gpu_reserved = None
        gpu_max_allocated = None
        
        if TORCH_AVAILABLE and torch.cuda.is_available():
            gpu_allocated = torch.cuda.memory_allocated()
            gpu_reserved = torch.cuda.memory_reserved()
            gpu_max_allocated = torch.cuda.max_memory_allocated()
            
            if gpu_allocated > self._peak_gpu_allocated:
                self._peak_gpu_allocated = gpu_allocated
        
        if cpu_rss > self._peak_cpu_rss:
            self._peak_cpu_rss = cpu_rss
        
        snapshot = MemorySnapshot(
            timestamp=datetime.now(),
            cpu_rss=cpu_rss,
            cpu_vms=cpu_vms,
            gpu_allocated=gpu_allocated,
            gpu_reserved=gpu_reserved,
            gpu_max_allocated=gpu_max_allocated
        )
        
        self._snapshots.append(snapshot)
        
        if len(self._snapshots) > 1000:
            self._snapshots = self._snapshots[-500:]
        
        return snapshot
    
    @staticmethod
    def _fallback_memory_info():
        """
        降级方式获取进程内存信息
        当psutil不可用时使用操作系统基础方法

        Returns:
            (rss, vms) 字节数
        """
        rss = 0
        vms = 0

        # 方式1: Unix resource模块
        try:
            import resource
            usage = resource.getrusage(resource.RUSAGE_SELF)
            rss = usage.ru_maxrss * 1024
            vms = rss
        except (ImportError, AttributeError):
            pass

        # 方式2: Linux /proc/self/status
        if rss == 0:
            try:
                with open('/proc/self/status', 'r') as f:
                    for line in f:
                        if line.startswith('VmRSS:'):
                            rss = int(line.split()[1]) * 1024
                        elif line.startswith('VmSize:'):
                            vms = int(line.split()[1]) * 1024
            except (FileNotFoundError, PermissionError, ValueError):
                pass

        # 方式3: Windows ctypes调用GetProcessMemoryInfo
        if rss == 0 and sys.platform == 'win32':
            try:
                import ctypes
                from ctypes import wintypes

                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                counters = PROCESS_MEMORY_COUNTERS()
                counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
                handle = ctypes.windll.kernel32.GetCurrentProcess()
                if ctypes.windll.psapi.GetProcessMemoryInfo(
                    handle, ctypes.byref(counters), counters.cb
                ):
                    rss = counters.WorkingSetSize
                    vms = counters.PagefileUsage
            except Exception:
                pass

        # 方式4: Windows wmic (兜底)
        if rss == 0 and sys.platform == 'win32':
            try:
                import subprocess
                result = subprocess.run(
                    ['wmic', 'process', 'where', f'ProcessId={os.getpid()}',
                     'get', 'WorkingSetSize,PageFileUsage', '/format:list'],
                    capture_output=True, text=True, timeout=5
                )
                for line in result.stdout.strip().split('\n'):
                    line = line.strip()
                    if line.startswith('WorkingSetSize='):
                        rss = int(line.split('=')[1])
                    elif line.startswith('PageFileUsage='):
                        vms = int(line.split('=')[1]) * 1024
            except Exception:
                pass

        return rss, vms
    
    def log_memory_usage(self, label: str = ""):
        """
        记录当前内存使用情况
        
        Args:
            label: 标签
        """
        snapshot = self.take_snapshot()
        readable = snapshot.to_readable_dict()
        
        msg_parts = [f"内存使用情况 {label}:"]
        msg_parts.append(f"  CPU RSS: {readable['cpu_rss']}")
        
        if 'gpu_allocated' in readable:
            msg_parts.append(f"  GPU 已分配: {readable['gpu_allocated']}")
            msg_parts.append(f"  GPU 已保留: {readable['gpu_reserved']}")
        
        logger.info("\n".join(msg_parts))
    
    def cleanup_cpu_memory(self, force: bool = True):
        """
        清理CPU内存
        
        Args:
            force: 是否强制清理
        """
        # 运行垃圾回收
        gc.collect()
        
        if force:
            # 尝试更积极的清理
            gc.collect()
            gc.collect()
        
        logger.debug("CPU内存已清理")
    
    def cleanup_gpu_memory(self, empty_cache: bool = True, reset_peak: bool = False):
        """
        清理GPU内存
        
        Args:
            empty_cache: 是否清空CUDA缓存
            reset_peak: 是否重置峰值统计
        """
        if not TORCH_AVAILABLE:
            return
        
        if not torch.cuda.is_available():
            return
        
        # 运行垃圾回收
        gc.collect()
        
        if empty_cache:
            torch.cuda.empty_cache()
        
        if reset_peak:
            torch.cuda.reset_peak_memory_stats()
        
        logger.debug("GPU内存已清理")
    
    def cleanup_all(self, include_gpu: bool = True):
        """
        清理所有资源
        
        Args:
            include_gpu: 是否包括GPU
        """
        logger.info("开始清理所有资源...")
        
        # 运行注册的清理函数
        for cleanup_func in reversed(self._registered_cleanups):
            try:
                logger.debug(f"执行清理函数: {cleanup_func.__name__}")
                cleanup_func()
            except Exception as e:
                logger.warning(f"清理函数执行失败: {cleanup_func.__name__}, 错误: {e}")
        
        # 清理CPU内存
        self.cleanup_cpu_memory()
        
        # 清理GPU内存
        if include_gpu:
            self.cleanup_gpu_memory()
        
        logger.info("资源清理完成")
    
    def _cleanup_at_exit(self):
        """退出时的清理"""
        logger.info("程序退出，执行最终清理...")
        self.cleanup_all()
    
    def get_peak_usage(self) -> Dict[str, str]:
        """
        获取峰值内存使用
        
        Returns:
            峰值使用情况字典
        """
        def format_bytes(num_bytes: int) -> str:
            for unit in ['B', 'KB', 'MB', 'GB']:
                if num_bytes < 1024.0:
                    return f"{num_bytes:.1f} {unit}"
                num_bytes /= 1024.0
            return f"{num_bytes:.1f} TB"
        
        result = {
            'peak_cpu_rss': format_bytes(self._peak_cpu_rss)
        }
        
        if self._peak_gpu_allocated > 0:
            result['peak_gpu_allocated'] = format_bytes(self._peak_gpu_allocated)
        
        return result
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """
        获取详细的内存统计
        
        Returns:
            内存统计字典
        """
        stats = {
            'snapshot_count': len(self._snapshots),
            'peak_cpu_rss': self._peak_cpu_rss,
            'peak_gpu_allocated': self._peak_gpu_allocated,
        }
        
        if self._snapshots:
            latest = self._snapshots[-1]
            stats['current_cpu_rss'] = latest.cpu_rss
            stats['current_cpu_vms'] = latest.cpu_vms
            
            if latest.gpu_allocated is not None:
                stats['current_gpu_allocated'] = latest.gpu_allocated
                stats['current_gpu_reserved'] = latest.gpu_reserved
        
        return stats


# 全局资源管理器实例
_resource_manager: Optional[ResourceManager] = None


def get_resource_manager() -> ResourceManager:
    """
    获取全局资源管理器实例
    
    Returns:
        资源管理器
    """
    global _resource_manager
    if _resource_manager is None:
        _resource_manager = ResourceManager()
    return _resource_manager


def get_memory_usage() -> Dict[str, str]:
    """
    便捷函数：获取当前内存使用
    
    Returns:
        内存使用情况
    """
    rm = get_resource_manager()
    snapshot = rm.take_snapshot()
    return snapshot.to_readable_dict()


def get_gpu_memory_usage() -> Optional[Dict[str, str]]:
    """
    便捷函数：获取GPU内存使用
    
    Returns:
        GPU内存使用情况，不可用时返回None
    """
    if not TORCH_AVAILABLE or not torch.cuda.is_available():
        return None
    
    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    max_allocated = torch.cuda.max_memory_allocated()
    
    def format_bytes(num_bytes: int) -> str:
        for unit in ['B', 'KB', 'MB', 'GB']:
            if num_bytes < 1024.0:
                return f"{num_bytes:.1f} {unit}"
            num_bytes /= 1024.0
        return f"{num_bytes:.1f} TB"
    
    return {
        'allocated': format_bytes(allocated),
        'reserved': format_bytes(reserved),
        'max_allocated': format_bytes(max_allocated)
    }


@contextmanager
def safe_context(
    cleanup_callback: Optional[Callable] = None,
    log_memory: bool = False,
    label: str = ""
) -> ContextManager:
    """
    上下文管理器：安全执行代码块，确保清理
    
    Args:
        cleanup_callback: 清理回调函数
        log_memory: 是否记录内存
        label: 标签
    
    Yields:
        资源管理器
    """
    rm = get_resource_manager()
    
    if log_memory:
        rm.log_memory_usage(f"[开始] {label}")
    
    try:
        yield rm
    except Exception as e:
        logger.error(f"上下文中发生异常: {e}")
        raise
    finally:
        # 执行清理回调
        if cleanup_callback:
            try:
                cleanup_callback()
            except Exception as e:
                logger.warning(f"清理回调执行失败: {e}")
        
        # 清理内存
        rm.cleanup_cpu_memory()
        
        if log_memory:
            rm.log_memory_usage(f"[结束] {label}")


def cleanup_resources():
    """
    便捷函数：清理所有资源
    """
    rm = get_resource_manager()
    rm.cleanup_all()


class ResourceMonitor:
    """
    资源监控器
    定期监控资源使用
    """
    
    def __init__(self, interval_seconds: float = 10.0):
        """
        初始化监控器
        
        Args:
            interval_seconds: 监控间隔（秒）
        """
        self.interval_seconds = interval_seconds
        self._running = False
        self._thread = None
        self._rm = get_resource_manager()
    
    def start(self):
        """启动监控"""
        if self._running:
            return
        
        import threading
        
        self._running = True
        
        def monitor_loop():
            import time
            
            while self._running:
                self._rm.log_memory_usage("[定期监控]")
                time.sleep(self.interval_seconds)
        
        self._thread = threading.Thread(target=monitor_loop, daemon=True)
        self._thread.start()
        
        logger.info(f"资源监控器已启动，间隔: {self.interval_seconds}秒")
    
    def stop(self):
        """停止监控"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        
        logger.info("资源监控器已停止")
    
    def __enter__(self) -> 'ResourceMonitor':
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False

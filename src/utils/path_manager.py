"""
路径管理模块
提供路径创建、查找、验证等功能
"""

import os
import re
import glob
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class PathManager:
    """
    路径管理器
    管理项目相关的所有路径
    """
    
    # 默认子目录
    DEFAULT_SUBDIRS = [
        'sumo_config',
        'checkpoints',
        'logs',
        'results',
        'plots'
    ]
    
    def __init__(
        self,
        project_root: Optional[str] = None,
        auto_create: bool = True
    ):
        """
        初始化路径管理器
        
        Args:
            project_root: 项目根目录
            auto_create: 是否自动创建必要的目录
        """
        self.project_root = self._detect_project_root(project_root)
        self._paths: Dict[str, str] = {}
        
        # 初始化默认路径
        self._init_default_paths()
        
        if auto_create:
            self.create_required_directories()
    
    def _detect_project_root(self, provided_root: Optional[str]) -> str:
        """
        检测项目根目录
        
        Args:
            provided_root: 用户提供的根目录
        
        Returns:
            项目根目录路径
        """
        if provided_root and os.path.exists(provided_root):
            return os.path.abspath(provided_root)
        
        # 尝试从当前文件位置推断
        current_file = Path(__file__).resolve()
        
        for parent in current_file.parents:
            if (parent / 'config.py').exists() or (parent / 'main.py').exists():
                return str(parent)
            
            if (parent / 'src').exists():
                return str(parent)
        
        # 回退到当前工作目录
        cwd = os.getcwd()
        logger.warning(f"无法自动检测项目根目录，使用当前工作目录: {cwd}")
        return cwd
    
    def _init_default_paths(self):
        """初始化默认路径"""
        # 核心目录
        self._paths['project_root'] = self.project_root
        self._paths['src'] = os.path.join(self.project_root, 'src')
        self._paths['sumo_config'] = os.path.join(self.project_root, 'sumo_config')
        self._paths['checkpoints'] = os.path.join(self.project_root, 'checkpoints')
        self._paths['logs'] = os.path.join(self.project_root, 'logs')
        self._paths['results'] = os.path.join(self.project_root, 'results')
        self._paths['plots'] = os.path.join(self.project_root, 'plots')
        
        # SUMO配置文件
        self._paths['sumo_cfg'] = os.path.join(
            self._paths['sumo_config'], 'simulation.sumocfg'
        )
        self._paths['net_file'] = os.path.join(
            self._paths['sumo_config'], 'network.net.xml'
        )
        self._paths['route_file'] = os.path.join(
            self._paths['sumo_config'], 'routes.rou.xml'
        )
    
    def create_required_directories(self) -> bool:
        """
        创建所有必要的目录
        
        Returns:
            是否成功创建
        """
        try:
            for name, path in self._paths.items():
                if name in ['project_root', 'src']:
                    # 这些目录应该已存在
                    continue
                
                # 检查是否是目录路径（不是文件路径）
                if os.path.splitext(path)[1] in ['.xml', '.cfg', '.sumocfg']:
                    continue
                
                if not os.path.exists(path):
                    os.makedirs(path, exist_ok=True)
                    logger.info(f"创建目录: {path}")
            
            return True
        except Exception as e:
            logger.error(f"创建目录失败: {e}")
            return False
    
    def get_path(self, name: str) -> str:
        """
        获取路径
        
        Args:
            name: 路径名称
        
        Returns:
            路径字符串
        """
        if name not in self._paths:
            raise ValueError(f"未知的路径名称: {name}")
        
        return self._paths[name]
    
    def set_path(self, name: str, path: str):
        """
        设置自定义路径
        
        Args:
            name: 路径名称
            path: 路径值
        """
        self._paths[name] = os.path.abspath(path)
    
    def create_timestamped_dir(self, base_name: str) -> str:
        """
        创建带时间戳的目录
        
        Args:
            base_name: 基础名称
        
        Returns:
            创建的目录路径
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        dir_name = f"{base_name}_{timestamp}"
        
        base_path = self._paths.get('checkpoints', self.project_root)
        dir_path = os.path.join(base_path, dir_name)
        
        os.makedirs(dir_path, exist_ok=True)
        logger.info(f"创建时间戳目录: {dir_path}")
        
        return dir_path
    
    def find_latest_checkpoint(self, base_dir: Optional[str] = None) -> Optional[str]:
        """
        查找最新的检查点目录
        
        Args:
            base_dir: 基础搜索目录
        
        Returns:
            最新的检查点目录路径，未找到返回None
        """
        search_dir = base_dir or self._paths.get('checkpoints', self.project_root)
        
        if not os.path.exists(search_dir):
            logger.warning(f"检查点目录不存在: {search_dir}")
            return None
        
        # 查找所有可能的检查点目录
        candidates = []
        
        # 1. 查找带时间戳的目录
        timestamp_pattern = re.compile(r'.*_\d{8}_\d{6}')
        for item in os.listdir(search_dir):
            item_path = os.path.join(search_dir, item)
            if os.path.isdir(item_path):
                if timestamp_pattern.match(item):
                    candidates.append((item_path, item))
                elif item == 'best_model':
                    # best_model是高优先级
                    return item_path
        
        if not candidates:
            logger.warning(f"在 {search_dir} 中未找到检查点")
            return None
        
        # 按时间戳排序
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        return candidates[0][0]
    
    def validate_sumo_config(self) -> Tuple[bool, List[str]]:
        """
        验证SUMO配置
        
        Returns:
            (是否有效, 错误/警告列表)
        """
        issues = []
        
        # 检查SUMO配置文件
        sumo_cfg = self._paths.get('sumo_cfg', '')
        net_file = self._paths.get('net_file', '')
        route_file = self._paths.get('route_file', '')
        
        if not sumo_cfg or not os.path.exists(sumo_cfg):
            issues.append(f"⚠  SUMO配置文件不存在: {sumo_cfg}")
        
        if not net_file or not os.path.exists(net_file):
            issues.append(f"⚠  路网文件不存在: {net_file}")
        
        if not route_file or not os.path.exists(route_file):
            issues.append(f"⚠  路由文件不存在: {route_file}")
        
        if issues:
            issues.append("  将使用简化仿真模式")
            return False, issues
        
        return True, ["SUMO配置完整"]
    
    def get_all_paths(self) -> Dict[str, str]:
        """
        获取所有路径
        
        Returns:
            路径字典
        """
        return self._paths.copy()
    
    def cleanup_old_checkpoints(
        self,
        keep_latest: int = 5,
        base_dir: Optional[str] = None
    ) -> int:
        """
        清理旧的检查点
        
        Args:
            keep_latest: 保留最新的N个
            base_dir: 基础目录
        
        Returns:
            删除的目录数
        """
        search_dir = base_dir or self._paths.get('checkpoints', self.project_root)
        
        if not os.path.exists(search_dir):
            return 0
        
        # 收集所有检查点目录
        candidates = []
        timestamp_pattern = re.compile(r'.*_\d{8}_\d{6}')
        
        for item in os.listdir(search_dir):
            item_path = os.path.join(search_dir, item)
            if os.path.isdir(item_path) and timestamp_pattern.match(item):
                candidates.append((item_path, item))
        
        # 按时间戳排序（旧的在前）
        candidates.sort(key=lambda x: x[1])
        
        # 确定要删除的
        to_delete = candidates[:-keep_latest] if len(candidates) > keep_latest else []
        
        deleted_count = 0
        for path, _ in to_delete:
            try:
                shutil.rmtree(path)
                logger.info(f"删除旧检查点: {path}")
                deleted_count += 1
            except Exception as e:
                logger.warning(f"无法删除 {path}: {e}")
        
        return deleted_count


def ensure_path_exists(path: str, is_dir: bool = True) -> bool:
    """
    确保路径存在
    
    Args:
        path: 路径
        is_dir: 是否是目录
    
    Returns:
        是否成功
    """
    try:
        if is_dir:
            os.makedirs(path, exist_ok=True)
        else:
            # 确保父目录存在
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
        return True
    except Exception as e:
        logger.error(f"创建路径失败 {path}: {e}")
        return False


def get_default_paths(project_root: Optional[str] = None) -> Dict[str, str]:
    """
    获取默认路径字典
    
    Args:
        project_root: 项目根目录
    
    Returns:
        路径字典
    """
    manager = PathManager(project_root, auto_create=False)
    return manager.get_all_paths()


def find_latest_checkpoint(project_root: Optional[str] = None) -> Optional[str]:
    """
    便捷函数：查找最新检查点
    
    Args:
        project_root: 项目根目录
    
    Returns:
        检查点路径
    """
    manager = PathManager(project_root, auto_create=False)
    return manager.find_latest_checkpoint()


def sanitize_path(path: str, platform: Optional[str] = None) -> str:
    """
    清理和标准化路径
    
    Args:
        path: 原始路径
        platform: 目标平台
    
    Returns:
        标准化后的路径
    """
    # 替换反斜杠为正斜杠
    path = path.replace('\\', '/')
    
    # 解析环境变量
    path = os.path.expandvars(path)
    path = os.path.expanduser(path)
    
    # 规范化
    path = os.path.normpath(path)
    
    # 转换为绝对路径
    if not os.path.isabs(path):
        path = os.path.abspath(path)
    
    return path

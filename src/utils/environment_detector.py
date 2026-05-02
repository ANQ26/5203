"""
环境检测模块
自动检测GPU、SUMO、依赖库等运行环境
"""

import os
import sys
import platform
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DetectionResult:
    """
    环境检测结果
    """
    # 总体状态
    success: bool = False
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    
    # Python环境
    python_version: str = ""
    python_path: str = ""
    
    # GPU信息
    cuda_available: bool = False
    cuda_version: str = ""
    gpu_count: int = 0
    gpu_names: List[str] = field(default_factory=list)
    gpu_memory_total: List[int] = field(default_factory=list)
    
    # SUMO信息
    sumo_available: bool = False
    sumo_version: str = ""
    sumo_home: str = ""
    traci_available: bool = False
    sumolib_available: bool = False
    
    # 依赖库
    required_packages: Dict[str, bool] = field(default_factory=dict)
    optional_packages: Dict[str, bool] = field(default_factory=dict)
    
    # 路径信息
    project_root: str = ""
    sumo_config_dir: str = ""
    checkpoints_dir: str = ""
    logs_dir: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'success': self.success,
            'warnings': self.warnings,
            'errors': self.errors,
            'python': {
                'version': self.python_version,
                'path': self.python_path
            },
            'gpu': {
                'cuda_available': self.cuda_available,
                'cuda_version': self.cuda_version,
                'gpu_count': self.gpu_count,
                'gpu_names': self.gpu_names,
                'gpu_memory_total': self.gpu_memory_total
            },
            'sumo': {
                'available': self.sumo_available,
                'version': self.sumo_version,
                'home': self.sumo_home,
                'traci_available': self.traci_available,
                'sumolib_available': self.sumolib_available
            },
            'packages': {
                'required': self.required_packages,
                'optional': self.optional_packages
            },
            'paths': {
                'project_root': self.project_root,
                'sumo_config_dir': self.sumo_config_dir,
                'checkpoints_dir': self.checkpoints_dir,
                'logs_dir': self.logs_dir
            }
        }


class EnvironmentDetector:
    """
    环境检测器
    检测并验证运行环境
    """
    
    # 必需的Python包
    REQUIRED_PACKAGES = [
        ('numpy', 'np'),
        ('torch', None),
    ]
    
    # 可选的Python包
    OPTIONAL_PACKAGES = [
        ('matplotlib', None),
        ('seaborn', None),
        ('pandas', None),
        ('sklearn', 'scikit-learn'),
        ('torch_geometric', None),
    ]
    
    def __init__(self, project_root: Optional[str] = None):
        """
        初始化环境检测器
        
        Args:
            project_root: 项目根目录
        """
        self.project_root = project_root or self._detect_project_root()
        self.result = DetectionResult()
        self.result.project_root = self.project_root
    
    def _detect_project_root(self) -> str:
        """
        检测项目根目录
        
        Returns:
            项目根目录路径
        """
        # 尝试从当前模块位置推断
        current_file = Path(__file__).resolve()
        
        # 向上查找直到找到特定文件或目录
        for parent in current_file.parents:
            if (parent / 'config.py').exists() or (parent / 'main.py').exists():
                return str(parent)
            
            if (parent / 'src').exists() and (parent / 'sumo_config').exists():
                return str(parent)
        
        # 回退到当前工作目录
        return os.getcwd()
    
    def detect_python(self) -> bool:
        """
        检测Python环境
        
        Returns:
            是否成功检测
        """
        try:
            self.result.python_version = sys.version
            self.result.python_path = sys.executable
            
            # 检查Python版本
            version_info = sys.version_info
            if version_info.major < 3 or (version_info.major == 3 and version_info.minor < 8):
                self.result.warnings.append(
                    f"Python版本 {version_info.major}.{version_info.minor} 可能过旧，建议使用 Python 3.8+"
                )
            
            return True
        except Exception as e:
            self.result.errors.append(f"Python检测失败: {str(e)}")
            return False
    
    def detect_gpu(self) -> bool:
        """
        检测GPU环境
        
        Returns:
            是否成功检测
        """
        try:
            import torch
            
            self.result.cuda_available = torch.cuda.is_available()
            
            if self.result.cuda_available:
                self.result.cuda_version = torch.version.cuda or "Unknown"
                self.result.gpu_count = torch.cuda.device_count()
                
                for i in range(self.result.gpu_count):
                    gpu_name = torch.cuda.get_device_name(i)
                    self.result.gpu_names.append(gpu_name)
                    
                    # 获取GPU内存
                    try:
                        memory_info = torch.cuda.get_device_properties(i)
                        self.result.gpu_memory_total.append(memory_info.total_memory)
                    except:
                        self.result.gpu_memory_total.append(0)
                
                # 检查GPU内存
                for i, (name, mem) in enumerate(zip(self.result.gpu_names, self.result.gpu_memory_total)):
                    mem_gb = mem / (1024**3)
                    if mem_gb < 4:
                        self.result.warnings.append(
                            f"GPU {i} ({name}) 显存较小 ({mem_gb:.1f}GB)，可能影响训练性能"
                        )
            else:
                self.result.warnings.append(
                    "未检测到CUDA GPU，将使用CPU运行，训练可能较慢"
                )
            
            return True
        except ImportError:
            self.result.errors.append("PyTorch 未安装，无法检测GPU")
            return False
        except Exception as e:
            self.result.errors.append(f"GPU检测失败: {str(e)}")
            return False
    
    def detect_sumo(self) -> bool:
        """
        检测SUMO环境
        
        Returns:
            是否成功检测
        """
        try:
            # 检查SUMO_HOME环境变量
            self.result.sumo_home = os.environ.get('SUMO_HOME', '')
            
            # 尝试导入traci和sumolib
            try:
                import traci
                self.result.traci_available = True
            except ImportError:
                self.result.traci_available = False
            
            try:
                import sumolib
                self.result.sumolib_available = True
            except ImportError:
                self.result.sumolib_available = False
            
            # 尝试获取SUMO版本
            if self.result.traci_available:
                try:
                    # 注意：这里需要实际启动SUMO才能获取版本
                    # 我们尝试通过其他方式检测
                    pass
                except:
                    pass
            
            self.result.sumo_available = (
                self.result.traci_available and self.result.sumolib_available
            )
            
            if not self.result.sumo_available:
                missing = []
                if not self.result.traci_available:
                    missing.append('traci')
                if not self.result.sumolib_available:
                    missing.append('sumolib')
                
                self.result.warnings.append(
                    f"SUMO库 ({', '.join(missing)}) 未安装或不可用，将使用简化仿真模式"
                )
                
                # 检查SUMO_HOME
                if not self.result.sumo_home:
                    self.result.warnings.append(
                        "SUMO_HOME 环境变量未设置，如需使用SUMO请安装并设置"
                    )
            
            return True
        except Exception as e:
            self.result.errors.append(f"SUMO检测失败: {str(e)}")
            return False
    
    def detect_packages(self) -> bool:
        """
        检测Python包
        
        Returns:
            是否成功检测
        """
        try:
            # 检测必需包
            for package_name, import_name in self.REQUIRED_PACKAGES:
                actual_import = import_name or package_name
                
                try:
                    __import__(actual_import)
                    self.result.required_packages[package_name] = True
                except ImportError:
                    self.result.required_packages[package_name] = False
                    self.result.errors.append(f"必需包 '{package_name}' 未安装")
            
            # 检测可选包
            for package_name, import_name in self.OPTIONAL_PACKAGES:
                actual_import = import_name or package_name
                
                try:
                    __import__(actual_import)
                    self.result.optional_packages[package_name] = True
                except ImportError:
                    self.result.optional_packages[package_name] = False
            
            return True
        except Exception as e:
            self.result.errors.append(f"包检测失败: {str(e)}")
            return False
    
    def detect_paths(self) -> bool:
        """
        检测项目路径
        
        Returns:
            是否成功检测
        """
        try:
            # 检测SUMO配置目录
            sumo_config_dir = os.path.join(self.project_root, 'sumo_config')
            if os.path.exists(sumo_config_dir):
                self.result.sumo_config_dir = sumo_config_dir
                
                # 检查必要的配置文件
                required_files = ['simulation.sumocfg']
                for req_file in required_files:
                    file_path = os.path.join(sumo_config_dir, req_file)
                    if not os.path.exists(file_path):
                        self.result.warnings.append(
                            f"SUMO配置文件缺失: {file_path}"
                        )
            else:
                self.result.warnings.append(
                    f"SUMO配置目录不存在: {sumo_config_dir}"
                )
            
            # 检测检查点目录
            checkpoints_dir = os.path.join(self.project_root, 'checkpoints')
            if not os.path.exists(checkpoints_dir):
                try:
                    os.makedirs(checkpoints_dir, exist_ok=True)
                    self.result.checkpoints_dir = checkpoints_dir
                except Exception as e:
                    self.result.warnings.append(
                        f"无法创建检查点目录: {checkpoints_dir}, 错误: {e}"
                    )
            else:
                self.result.checkpoints_dir = checkpoints_dir
            
            # 检测日志目录
            logs_dir = os.path.join(self.project_root, 'logs')
            if not os.path.exists(logs_dir):
                try:
                    os.makedirs(logs_dir, exist_ok=True)
                    self.result.logs_dir = logs_dir
                except Exception as e:
                    self.result.warnings.append(
                        f"无法创建日志目录: {logs_dir}, 错误: {e}"
                    )
            else:
                self.result.logs_dir = logs_dir
            
            return True
        except Exception as e:
            self.result.errors.append(f"路径检测失败: {str(e)}")
            return False
    
    def run_all_checks(self) -> DetectionResult:
        """
        运行所有环境检测
        
        Returns:
            检测结果
        """
        # 按顺序运行检测
        self.detect_python()
        self.detect_packages()
        self.detect_gpu()
        self.detect_sumo()
        self.detect_paths()
        
        # 确定总体成功状态
        # 只要没有错误，就算成功（警告是允许的）
        self.result.success = len(self.result.errors) == 0
        
        # 检查必需包是否都已安装
        if not all(self.result.required_packages.values()):
            self.result.success = False
        
        return self.result
    
    def print_report(self):
        """
        打印环境检测报告
        """
        print("=" * 70)
        print("环境检测报告")
        print("=" * 70)
        
        # Python
        print("\n[Python 环境]")
        print(f"  版本: {self.result.python_version.split()[0]}")
        print(f"  路径: {self.result.python_path}")
        
        # GPU
        print("\n[GPU 环境]")
        if self.result.cuda_available:
            print(f"  CUDA可用: ✓")
            print(f"  CUDA版本: {self.result.cuda_version}")
            print(f"  GPU数量: {self.result.gpu_count}")
            
            for i, (name, mem) in enumerate(zip(self.result.gpu_names, self.result.gpu_memory_total)):
                mem_gb = mem / (1024**3)
                print(f"  GPU {i}: {name} ({mem_gb:.1f}GB)")
        else:
            print(f"  CUDA可用: ✗ (将使用CPU)")
        
        # SUMO
        print("\n[SUMO 环境]")
        status = "✓" if self.result.sumo_available else "✗ (简化模式)"
        print(f"  SUMO可用: {status}")
        print(f"  traci可用: {'✓' if self.result.traci_available else '✗'}")
        print(f"  sumolib可用: {'✓' if self.result.sumolib_available else '✗'}")
        if self.result.sumo_home:
            print(f"  SUMO_HOME: {self.result.sumo_home}")
        
        # 包
        print("\n[依赖包]")
        print("  必需包:")
        for pkg, installed in self.result.required_packages.items():
            status = "✓" if installed else "✗"
            print(f"    {pkg}: {status}")
        
        print("  可选包:")
        for pkg, installed in self.result.optional_packages.items():
            status = "✓" if installed else "○"
            print(f"    {pkg}: {status}")
        
        # 路径
        print("\n[项目路径]")
        print(f"  项目根目录: {self.result.project_root}")
        print(f"  SUMO配置: {self.result.sumo_config_dir or '未找到'}")
        print(f"  检查点: {self.result.checkpoints_dir or '未创建'}")
        print(f"  日志: {self.result.logs_dir or '未创建'}")
        
        # 警告
        if self.result.warnings:
            print("\n[警告]")
            for warning in self.result.warnings:
                print(f"  ⚠  {warning}")
        
        # 错误
        if self.result.errors:
            print("\n[错误]")
            for error in self.result.errors:
                print(f"  ✗ {error}")
        
        # 总体状态
        print("\n" + "=" * 70)
        if self.result.success:
            print("总体状态: ✓ 环境检测通过（有警告不影响运行）")
        else:
            print("总体状态: ✗ 环境检测失败，请解决错误后重试")
        print("=" * 70)


def detect_all_environments(project_root: Optional[str] = None) -> DetectionResult:
    """
    便捷函数：检测所有环境
    
    Args:
        project_root: 项目根目录
    
    Returns:
        检测结果
    """
    detector = EnvironmentDetector(project_root)
    return detector.run_all_checks()


def get_environment_info() -> Dict[str, Any]:
    """
    便捷函数：获取环境信息字典
    
    Returns:
        环境信息字典
    """
    result = detect_all_environments()
    return result.to_dict()


def check_environment_and_warn() -> bool:
    """
    检查环境并打印警告
    
    Returns:
        环境是否可用
    """
    result = detect_all_environments()
    result.print_report()
    return result.success


if __name__ == '__main__':
    check_environment_and_warn()

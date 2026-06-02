"""
SUMO环境包装器
提供与Gym兼容的接口，支持多智能体交通信号控制
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import sys
import os
import time
import logging
import traceback

# 尝试导入SUMO相关库
try:
    import traci
    import sumolib
    SUMO_AVAILABLE = True
except ImportError:
    SUMO_AVAILABLE = False
    print("Warning: SUMO/traci not available. Using simplified simulation.")

logger = logging.getLogger(__name__)

SUMO_MAX_RETRIES = 2


class ObservationSpace:
    """
    观察空间
    定义每个智能体的观察维度和范围
    """
    
    def __init__(
        self,
        num_lanes: int = 4,
        max_queue: int = 50,
        max_wait: float = 100.0
    ):
        """
        初始化观察空间
        
        Args:
            num_lanes: 每个路口的车道数
            max_queue: 最大排队长度
            max_wait: 最大等待时间
        """
        self.num_lanes = num_lanes
        self.max_queue = max_queue
        self.max_wait = max_wait
        
        # 观察维度:
        # - 每个车道的排队长度 (num_lanes)
        # - 每个车道的平均等待时间 (num_lanes)
        # - 每个车道的车辆数 (num_lanes)
        # - 当前相位 (1)
        # - 相位持续时间 (1)
        # 总计: 3 * num_lanes + 2
        
        self.shape = (3 * num_lanes + 2,)
        self.high = np.ones(self.shape)
        self.low = np.zeros(self.shape)
    
    def sample(self) -> np.ndarray:
        """随机采样观察"""
        return np.random.uniform(self.low, self.high)


class ActionSpace:
    """
    动作空间
    定义交通信号相位选择的离散动作空间
    """
    
    def __init__(self, num_phases: int = 4):
        """
        初始化动作空间
        
        Args:
            num_phases: 相位数量
        """
        self.n = num_phases
        self.shape = ()
    
    def sample(self) -> int:
        """随机采样动作"""
        return np.random.randint(0, self.n)


@dataclass
class TrafficLightState:
    """
    交通灯状态
    存储单个交通灯的完整状态信息
    """
    tls_id: str                  # 交通灯ID
    current_phase: int           # 当前相位
    phase_duration: float        # 当前相位持续时间
    queue_lengths: Dict[str, int]  # 各车道排队长度
    wait_times: Dict[str, float]    # 各车道平均等待时间
    lane_counts: Dict[str, int]     # 各车道车辆数
    lane_ids: List[str]          # 车道ID列表


class TrafficLightController:
    """
    交通灯控制器
    管理单个交通灯的状态和操作
    """
    
    def __init__(
        self,
        tls_id: str,
        lane_ids: List[str],
        num_phases: int = 4,
        min_phase_duration: int = 5,
        max_phase_duration: int = 60
    ):
        """
        初始化交通灯控制器
        
        Args:
            tls_id: 交通灯ID
            lane_ids: 受控车道ID列表
            num_phases: 相位数量
            min_phase_duration: 最小相位持续时间
            max_phase_duration: 最大相位持续时间
        """
        self.tls_id = tls_id
        self.lane_ids = lane_ids
        self.num_phases = num_phases
        self.min_phase_duration = min_phase_duration
        self.max_phase_duration = max_phase_duration
        
        # 当前状态
        self.current_phase = 0
        self.phase_duration = 0
        
        # 交通状态
        self.queue_lengths = {lane: 0 for lane in lane_ids}
        self.wait_times = {lane: 0.0 for lane in lane_ids}
        self.lane_counts = {lane: 0 for lane in lane_ids}
        
        # 历史记录
        self.action_history: List[int] = []
        self.reward_history: List[float] = []
    
    def reset(self):
        """重置状态"""
        self.current_phase = np.random.randint(0, self.num_phases)
        self.phase_duration = 0
        self.queue_lengths = {lane: 0 for lane in self.lane_ids}
        self.wait_times = {lane: 0.0 for lane in self.lane_ids}
        self.lane_counts = {lane: 0 for lane in self.lane_ids}
        self.action_history = []
        self.reward_history = []
    
    def set_phase(self, phase: int) -> bool:
        """
        设置相位
        
        Args:
            phase: 目标相位
        
        Returns:
            是否成功设置相位
        """
        # 检查相位是否有效
        if phase < 0 or phase >= self.num_phases:
            return False
        
        # 检查是否满足最小相位持续时间
        if phase != self.current_phase and self.phase_duration < self.min_phase_duration:
            return False
        
        # 切换相位
        if phase != self.current_phase:
            self.current_phase = phase
            self.phase_duration = 0
        
        return True
    
    def step(self, action: int, delta_time: float = 1.0):
        """
        执行一步
        
        Args:
            action: 动作（选择的相位）
            delta_time: 时间步长
        """
        # 尝试设置相位
        phase_changed = self.set_phase(action)
        
        # 更新相位持续时间
        self.phase_duration += delta_time
        
        # 限制最大相位持续时间
        if self.phase_duration >= self.max_phase_duration:
            # 强制切换到下一相位
            next_phase = (self.current_phase + 1) % self.num_phases
            self.current_phase = next_phase
            self.phase_duration = 0
        
        # 记录动作
        self.action_history.append(action)
    
    def get_state(self) -> TrafficLightState:
        """
        获取当前状态
        
        Returns:
            交通灯状态对象
        """
        return TrafficLightState(
            tls_id=self.tls_id,
            current_phase=self.current_phase,
            phase_duration=self.phase_duration,
            queue_lengths=self.queue_lengths.copy(),
            wait_times=self.wait_times.copy(),
            lane_counts=self.lane_counts.copy(),
            lane_ids=self.lane_ids.copy()
        )
    
    def get_observation(self, observation_space: ObservationSpace) -> np.ndarray:
        """
        获取观察向量
        
        Args:
            observation_space: 观察空间
        
        Returns:
            归一化的观察向量
        """
        obs = []
        
        # 排队长度（归一化）
        for lane in self.lane_ids:
            queue = self.queue_lengths.get(lane, 0)
            obs.append(min(queue / observation_space.max_queue, 1.0))
        
        # 等待时间（归一化）
        for lane in self.lane_ids:
            wait = self.wait_times.get(lane, 0.0)
            obs.append(min(wait / observation_space.max_wait, 1.0))
        
        # 车辆数（归一化，使用排队长度作为近似）
        for lane in self.lane_ids:
            count = self.lane_counts.get(lane, 0)
            obs.append(min(count / observation_space.max_queue, 1.0))
        
        # 当前相位（one-hot编码的简化版本）
        obs.append(self.current_phase / max(1, self.num_phases - 1))
        
        # 相位持续时间（归一化）
        obs.append(min(self.phase_duration / self.max_phase_duration, 1.0))
        
        # 填充或截断到正确长度
        target_len = observation_space.shape[0]
        if len(obs) < target_len:
            obs.extend([0.0] * (target_len - len(obs)))
        else:
            obs = obs[:target_len]
        
        return np.array(obs, dtype=np.float32)


class SumoEnvWrapper:
    """
    SUMO环境包装器
    提供与Gym兼容的多智能体环境接口
    """
    
    def __init__(
        self,
        sumo_cfg: Optional[str] = None,
        use_gui: bool = False,
        max_steps: int = 1000,
        delta_time: float = 1.0,
        num_tsc: int = 9,
        num_lanes_per_tsc: int = 4,
        num_phases: int = 4
    ):
        """
        初始化环境
        
        Args:
            sumo_cfg: SUMO配置文件路径
            use_gui: 是否使用GUI
            max_steps: 最大步数
            delta_time: 时间步长
            num_tsc: 交通灯数量（简化模式）
            num_lanes_per_tsc: 每个交通灯的车道数
            num_phases: 相位数量
        """
        self.sumo_cfg = sumo_cfg
        self.use_gui = use_gui
        self.max_steps = max_steps
        self.delta_time = delta_time
        
        # 环境模式
        self.use_sumo = SUMO_AVAILABLE and sumo_cfg is not None and os.path.exists(sumo_cfg)
        
        # 简化模式配置
        self.num_tsc = num_tsc
        self.num_lanes_per_tsc = num_lanes_per_tsc
        self.num_phases = num_phases
        
        # 观察空间和动作空间
        self.observation_space = ObservationSpace(num_lanes=num_lanes_per_tsc)
        self.action_space = ActionSpace(num_phases=num_phases)
        
        # 交通灯控制器
        self.controllers: Dict[str, TrafficLightController] = {}
        
        # 当前状态
        self.current_step = 0
        self.done = False
        
        # 初始化
        self._init_controllers()
        
        # 交通灯ID列表
        self.tsc_ids = list(self.controllers.keys())
        self.num_tsc = len(self.tsc_ids)
    
    def _init_controllers(self):
        """初始化交通灯控制器"""
        if self.use_sumo:
            # 使用真实SUMO环境
            self._init_sumo_controllers()
        else:
            # 使用简化仿真
            self._init_simple_controllers()
    
    def _init_simple_controllers(self):
        """初始化简化仿真的控制器"""
        for i in range(self.num_tsc):
            tls_id = f"tls_{i}"
            lane_ids = [f"lane_{i}_{j}" for j in range(self.num_lanes_per_tsc)]
            
            controller = TrafficLightController(
                tls_id=tls_id,
                lane_ids=lane_ids,
                num_phases=self.num_phases
            )
            
            self.controllers[tls_id] = controller
    
    def _init_sumo_controllers(self):
        """初始化SUMO控制器"""
        if not self.use_sumo:
            return
        
        # 启动SUMO
        self._start_sumo()
        
        # 获取所有交通灯
        tls_ids = traci.trafficlight.getIDList()
        
        for tls_id in tls_ids:
            # 获取受控车道
            controlled_lanes = traci.trafficlight.getControlledLanes(tls_id)
            
            # 去重
            lane_ids = list(set(controlled_lanes))
            
            # 获取相位数量
            programs = traci.trafficlight.getAllProgramLogics(tls_id)
            if programs:
                num_phases = len(programs[0].phases)
            else:
                num_phases = self.num_phases
            
            controller = TrafficLightController(
                tls_id=tls_id,
                lane_ids=lane_ids,
                num_phases=num_phases
            )
            
            self.controllers[tls_id] = controller
    
    def _start_sumo(self):
        """启动SUMO（自动重试2次，失败后优雅退出并留存报错）"""
        if not self.use_sumo:
            return

        sumo_cmd = [
            'sumo-gui' if self.use_gui else 'sumo',
            '-c', self.sumo_cfg,
            '--start',
            '--quit-on-end'
        ]

        last_error = None
        last_traceback = ""
        for attempt in range(1, SUMO_MAX_RETRIES + 2):
            try:
                logger.info(f"[SUMO启动] 第 {attempt} 次尝试...")
                traci.start(sumo_cmd)
                logger.info("[SUMO启动] 成功")
                return
            except Exception as e:
                last_error = e
                last_traceback = traceback.format_exc()
                error_msg = (
                    f"[SUMO启动] 第 {attempt} 次启动失败: {e}\n"
                    f"{last_traceback}"
                )
                logger.warning(error_msg)

                try:
                    traci.close()
                except Exception:
                    pass

                if attempt <= SUMO_MAX_RETRIES:
                    wait_time = attempt * 2
                    logger.info(f"[SUMO启动] 等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)

        error_log_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            'logs', 'errors', f'sumo_crash_{int(time.time())}.log'
        )
        os.makedirs(os.path.dirname(error_log_path), exist_ok=True)
        with open(error_log_path, 'w', encoding='utf-8') as f:
            f.write(f"SUMO启动失败 (共尝试 {SUMO_MAX_RETRIES + 1} 次)\n")
            f.write(f"命令: {' '.join(sumo_cmd)}\n")
            f.write(f"最后一次错误: {last_error}\n\n")
            f.write(last_traceback)

        logger.error(
            f"[SUMO启动] 经过 {SUMO_MAX_RETRIES + 1} 次尝试均失败，"
            f"错误日志已保存到: {error_log_path}"
        )
        raise RuntimeError(
            f"SUMO启动失败(重试{SUMO_MAX_RETRIES}次后)，"
            f"错误详情见: {error_log_path}"
        )
    
    def _close_sumo(self):
        """关闭SUMO"""
        if self.use_sumo:
            try:
                traci.close()
            except:
                pass
    
    def reset(self) -> Dict[str, np.ndarray]:
        """
        重置环境
        
        Returns:
            初始观察字典
        """
        self.current_step = 0
        self.done = False
        
        if self.use_sumo:
            # 重置SUMO
            self._close_sumo()
            self._init_sumo_controllers()
        else:
            # 重置简化仿真
            for controller in self.controllers.values():
                controller.reset()
            
            # 生成初始交通
            self._generate_initial_traffic()
        
        # 获取观察
        observations = {}
        for tls_id, controller in self.controllers.items():
            observations[tls_id] = controller.get_observation(self.observation_space)
        
        return observations
    
    def _generate_initial_traffic(self):
        """生成初始交通（简化仿真）"""
        for controller in self.controllers.values():
            # 随机生成排队长度
            for lane in controller.lane_ids:
                controller.queue_lengths[lane] = np.random.randint(0, 20)
                controller.lane_counts[lane] = controller.queue_lengths[lane] + np.random.randint(0, 10)
                controller.wait_times[lane] = np.random.uniform(0, 30)
    
    def _update_simple_traffic(self, actions: Dict[str, int]):
        """
        更新简化仿真的交通状态
        
        Args:
            actions: 动作字典
        """
        for tls_id, controller in self.controllers.items():
            action = actions.get(tls_id, controller.current_phase)
            
            # 执行动作
            controller.step(action, self.delta_time)
            
            # 根据相位更新交通
            phase = controller.current_phase
            
            # 简化模型：根据相位放行车辆
            for i, lane in enumerate(controller.lane_ids):
                # 假设偶数相位放行偶数车道，奇数相位放行奇数车道
                if (i % 2) == (phase % 2):
                    # 放行：减少排队
                    discharge_rate = np.random.uniform(1, 3)
                    controller.queue_lengths[lane] = max(0, 
                        controller.queue_lengths[lane] - discharge_rate
                    )
                    controller.lane_counts[lane] = max(0,
                        controller.lane_counts[lane] - discharge_rate * 0.5
                    )
                    
                    # 重置等待时间
                    if controller.queue_lengths[lane] <= 0:
                        controller.wait_times[lane] = 0
                else:
                    # 等待：增加排队
                    arrival_rate = np.random.uniform(0.5, 2)
                    controller.queue_lengths[lane] = min(50,
                        controller.queue_lengths[lane] + arrival_rate
                    )
                    controller.lane_counts[lane] = min(60,
                        controller.lane_counts[lane] + arrival_rate * 0.8
                    )
                    
                    # 增加等待时间
                    controller.wait_times[lane] += self.delta_time * (
                        1 + controller.queue_lengths[lane] / 10
                    )
    
    def _update_sumo_traffic(self, actions: Dict[str, int]):
        """
        更新SUMO的交通状态
        
        Args:
            actions: 动作字典
        """
        # 设置交通灯相位
        for tls_id, action in actions.items():
            if tls_id in self.controllers:
                controller = self.controllers[tls_id]
                
                # 尝试设置相位
                phase = int(action)
                controller.set_phase(phase)
                
                # 更新相位持续时间
                controller.phase_duration += self.delta_time
        
        # 执行SUMO步
        traci.simulationStep()
        
        # 更新状态
        for tls_id, controller in self.controllers.items():
            # 获取当前相位
            try:
                controller.current_phase = traci.trafficlight.getPhase(tls_id)
            except:
                pass
            
            # 更新车道状态
            for lane in controller.lane_ids:
                try:
                    # 排队长度
                    controller.queue_lengths[lane] = traci.lane.getLastStepHaltingNumber(lane)
                    
                    # 车辆数
                    controller.lane_counts[lane] = traci.lane.getLastStepVehicleNumber(lane)
                    
                    # 等待时间（使用平均速度近似）
                    speed = traci.lane.getLastStepMeanSpeed(lane)
                    if speed < 1.0:
                        controller.wait_times[lane] += self.delta_time
                    else:
                        controller.wait_times[lane] = max(0, controller.wait_times[lane] - self.delta_time)
                except:
                    pass
    
    def step(
        self,
        actions: Dict[str, int]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], bool, Dict]:
        """
        执行一步
        
        Args:
            actions: 动作字典（每个智能体的动作）
        
        Returns:
            (observations, rewards, done, info)
        """
        # 更新交通状态
        if self.use_sumo:
            self._update_sumo_traffic(actions)
        else:
            self._update_simple_traffic(actions)
        
        # 增加步数
        self.current_step += 1
        
        # 检查是否结束
        self.done = self.current_step >= self.max_steps
        
        # 获取观察
        observations = {}
        for tls_id, controller in self.controllers.items():
            observations[tls_id] = controller.get_observation(self.observation_space)
        
        # 计算奖励（简化版）
        rewards = {}
        traffic_light_data = {}
        
        for tls_id, controller in self.controllers.items():
            # 简单奖励：基于排队长度
            total_queue = sum(controller.queue_lengths.values())
            total_wait = sum(controller.wait_times.values())
            
            # 负奖励（惩罚拥堵）
            reward = - (total_queue * 0.1 + total_wait * 0.01)
            rewards[tls_id] = reward
            
            # 收集信息
            traffic_light_data[tls_id] = {
                'queue_lengths': controller.queue_lengths.copy(),
                'wait_times': controller.wait_times.copy(),
                'lane_counts': controller.lane_counts.copy(),
                'current_phase': controller.current_phase,
                'phase_duration': controller.phase_duration
            }
        
        # 构建信息字典
        info = {
            'step': self.current_step,
            'traffic_light_data': traffic_light_data
        }
        
        return observations, rewards, self.done, info
    
    def render(self, mode: str = 'human'):
        """
        渲染环境
        
        Args:
            mode: 渲染模式
        """
        if self.use_sumo:
            # SUMO GUI已自动渲染
            pass
        else:
            # 简化模式：打印信息
            print(f"Step: {self.current_step}")
            for tls_id, controller in self.controllers.items():
                total_queue = sum(controller.queue_lengths.values())
                print(f"  {tls_id}: Phase={controller.current_phase}, "
                      f"Queue={total_queue:.1f}, "
                      f"Duration={controller.phase_duration:.1f}")
    
    def close(self):
        """关闭环境"""
        self._close_sumo()


def create_simple_env(
    num_tsc: int = 9,
    grid_size: int = 3,
    max_steps: int = 1000
) -> SumoEnvWrapper:
    """
    创建简化仿真环境
    
    Args:
        num_tsc: 交通灯数量
        grid_size: 网格大小（用于构建邻居关系）
        max_steps: 最大步数
    
    Returns:
        环境对象
    """
    env = SumoEnvWrapper(
        sumo_cfg=None,
        use_gui=False,
        max_steps=max_steps,
        num_tsc=num_tsc
    )
    
    return env

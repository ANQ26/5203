"""
奖励函数实现
包括局部奖励、全局奖励、公平性奖励和混合奖励机制
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass


@dataclass
class RewardComponents:
    """
    奖励组件数据类
    用于存储和追踪各类型奖励的值
    """
    # 局部奖励组件
    queue_penalty: float = 0.0           # 排队长度惩罚
    wait_time_penalty: float = 0.0       # 等待时间惩罚
    delay_penalty: float = 0.0           # 延误惩罚
    throughput_reward: float = 0.0       # 通行效率奖励
    switch_penalty: float = 0.0          # 相位切换惩罚
    
    # 全局奖励组件
    global_congestion_penalty: float = 0.0  # 全局拥堵惩罚
    global_throughput_reward: float = 0.0   # 全局通行效率奖励
    
    # 公平性奖励组件
    fairness_reward: float = 0.0          # 公平性奖励
    
    # 组合奖励
    local_reward: float = 0.0             # 局部总奖励
    global_reward: float = 0.0            # 全局总奖励
    total_reward: float = 0.0             # 最终总奖励
    
    def to_dict(self) -> Dict[str, float]:
        """转换为字典"""
        return {
            'queue_penalty': self.queue_penalty,
            'wait_time_penalty': self.wait_time_penalty,
            'delay_penalty': self.delay_penalty,
            'throughput_reward': self.throughput_reward,
            'switch_penalty': self.switch_penalty,
            'global_congestion_penalty': self.global_congestion_penalty,
            'global_throughput_reward': self.global_throughput_reward,
            'fairness_reward': self.fairness_reward,
            'local_reward': self.local_reward,
            'global_reward': self.global_reward,
            'total_reward': self.total_reward
        }


class LocalRewardCalculator:
    """
    局部奖励计算器
    计算单个路口的局部奖励，关注局部通行效率
    """
    
    def __init__(
        self,
        queue_weight: float = 1.0,
        wait_time_weight: float = 0.5,
        delay_weight: float = 1.0,
        throughput_weight: float = 0.8,
        switch_penalty: float = 0.1,
        max_queue_length: float = 50.0,
        max_wait_time: float = 300.0,
        normalize: bool = True
    ):
        """
        初始化局部奖励计算器
        
        Args:
            queue_weight: 排队长度惩罚权重
            wait_time_weight: 等待时间惩罚权重
            delay_weight: 延误惩罚权重
            throughput_weight: 通行效率奖励权重
            switch_penalty: 相位切换惩罚
            max_queue_length: 最大排队长度（用于归一化）
            max_wait_time: 最大等待时间（用于归一化）
            normalize: 是否归一化奖励
        """
        self.queue_weight = queue_weight
        self.wait_time_weight = wait_time_weight
        self.delay_weight = delay_weight
        self.throughput_weight = throughput_weight
        self.switch_penalty = switch_penalty
        self.max_queue_length = max_queue_length
        self.max_wait_time = max_wait_time
        self.normalize = normalize
        
        # 历史状态追踪
        self.prev_queue_lengths: Dict[int, np.ndarray] = {}
        self.prev_phase: Dict[int, int] = {}
    
    def calculate(
        self,
        agent_idx: int,
        queue_lengths: np.ndarray,
        wait_times: np.ndarray,
        delays: np.ndarray,
        throughput: float,
        current_phase: int,
        previous_phase: Optional[int] = None
    ) -> Tuple[float, RewardComponents]:
        """
        计算局部奖励
        
        Args:
            agent_idx: 智能体索引
            queue_lengths: 各方向排队长度
            wait_times: 各方向等待时间
            delays: 各方向延误
            throughput: 当前步的通行量（通过的车辆数）
            current_phase: 当前相位
            previous_phase: 上一相位（用于检测切换）
        
        Returns:
            local_reward: 局部奖励值
            components: 奖励组件
        """
        components = RewardComponents()
        
        # 归一化参数
        norm_queue = self.max_queue_length if self.normalize else 1.0
        norm_wait = self.max_wait_time if self.normalize else 1.0
        
        # 1. 排队长度惩罚
        # 惩罚排队长度，使用平方惩罚来更严厉地惩罚长队列
        avg_queue = np.mean(queue_lengths)
        max_queue = np.max(queue_lengths)
        queue_penalty = -self.queue_weight * (
            0.7 * (avg_queue / norm_queue) ** 2 +
            0.3 * (max_queue / norm_queue) ** 2
        )
        components.queue_penalty = queue_penalty
        
        # 2. 等待时间惩罚
        avg_wait = np.mean(wait_times)
        max_wait = np.max(wait_times)
        wait_time_penalty = -self.wait_time_weight * (
            0.5 * (avg_wait / norm_wait) +
            0.5 * (max_wait / norm_wait)
        )
        components.wait_time_penalty = wait_time_penalty
        
        # 3. 延误惩罚
        avg_delay = np.mean(delays)
        delay_penalty = -self.delay_weight * (avg_delay / norm_wait)
        components.delay_penalty = delay_penalty
        
        # 4. 通行效率奖励
        # 奖励通过的车辆数
        throughput_reward = self.throughput_weight * (
            np.clip(throughput / 20.0, 0.0, 1.0) if self.normalize else throughput
        )
        components.throughput_reward = throughput_reward
        
        # 5. 相位切换惩罚
        # 惩罚频繁的相位切换
        if previous_phase is not None and current_phase != previous_phase:
            switch_penalty = -self.switch_penalty
        else:
            switch_penalty = 0.0
        components.switch_penalty = switch_penalty
        
        # 计算局部总奖励
        local_reward = (
            queue_penalty +
            wait_time_penalty +
            delay_penalty +
            throughput_reward +
            switch_penalty
        )
        components.local_reward = local_reward
        
        # 裁剪奖励范围
        local_reward = np.clip(local_reward, -10.0, 10.0)
        components.total_reward = local_reward
        
        return local_reward, components
    
    def reset(self, agent_idx: Optional[int] = None):
        """
        重置状态
        
        Args:
            agent_idx: 智能体索引，如果为None则重置所有
        """
        if agent_idx is not None:
            if agent_idx in self.prev_queue_lengths:
                del self.prev_queue_lengths[agent_idx]
            if agent_idx in self.prev_phase:
                del self.prev_phase[agent_idx]
        else:
            self.prev_queue_lengths.clear()
            self.prev_phase.clear()


class GlobalRewardCalculator:
    """
    全局奖励计算器
    计算整个路网的全局奖励，关注全局拥堵和整体效率
    """
    
    def __init__(
        self,
        congestion_weight: float = 1.0,
        global_throughput_weight: float = 0.8,
        max_global_queue: float = 500.0,
        normalize: bool = True
    ):
        """
        初始化全局奖励计算器
        
        Args:
            congestion_weight: 全局拥堵惩罚权重
            global_throughput_weight: 全局通行效率奖励权重
            max_global_queue: 最大全局排队长度（用于归一化）
            normalize: 是否归一化奖励
        """
        self.congestion_weight = congestion_weight
        self.global_throughput_weight = global_throughput_weight
        self.max_global_queue = max_global_queue
        self.normalize = normalize
        
        # 历史全局状态
        self.global_congestion_history: List[float] = []
    
    def calculate(
        self,
        all_queue_lengths: List[np.ndarray],
        all_wait_times: List[np.ndarray],
        total_throughput: float,
        num_agents: int
    ) -> Tuple[float, RewardComponents]:
        """
        计算全局奖励
        
        Args:
            all_queue_lengths: 所有智能体的排队长度列表
            all_wait_times: 所有智能体的等待时间列表
            total_throughput: 全局总通行量
            num_agents: 智能体数量
        
        Returns:
            global_reward: 全局奖励值
            components: 奖励组件
        """
        components = RewardComponents()
        
        # 1. 全局拥堵惩罚
        # 计算全局平均排队长度和最大排队长度
        all_queues = np.concatenate(all_queue_lengths)
        global_avg_queue = np.mean(all_queues)
        global_max_queue = np.max(all_queues)
        global_queue_sum = np.sum(all_queues)
        
        # 计算拥堵指数
        norm_queue = self.max_global_queue if self.normalize else 1.0
        congestion_index = (
            0.4 * (global_avg_queue / 30.0) +
            0.3 * (global_max_queue / 50.0) +
            0.3 * (global_queue_sum / norm_queue)
        )
        
        global_congestion_penalty = -self.congestion_weight * (
            congestion_index ** 1.5  # 非线性惩罚，更严厉地惩罚严重拥堵
        )
        components.global_congestion_penalty = global_congestion_penalty
        
        # 2. 全局通行效率奖励
        # 奖励全局通行量
        norm_throughput = num_agents * 20.0 if self.normalize else 1.0
        global_throughput_reward = self.global_throughput_weight * (
            total_throughput / norm_throughput
        )
        components.global_throughput_reward = global_throughput_reward
        
        # 计算全局总奖励
        global_reward = global_congestion_penalty + global_throughput_reward
        components.global_reward = global_reward
        components.total_reward = global_reward
        
        # 记录历史
        self.global_congestion_history.append(congestion_index)
        if len(self.global_congestion_history) > 100:
            self.global_congestion_history = self.global_congestion_history[-100:]
        
        return global_reward, components
    
    def get_average_congestion(self, window: int = 50) -> float:
        """
        获取最近一段时间的平均拥堵指数
        
        Args:
            window: 窗口大小
        
        Returns:
            平均拥堵指数
        """
        if not self.global_congestion_history:
            return 0.0
        
        recent = self.global_congestion_history[-window:]
        return np.mean(recent)
    
    def reset(self):
        """重置状态"""
        self.global_congestion_history.clear()


class FairnessRewardCalculator:
    """
    公平性奖励计算器
    用于平衡各路口的性能，防止某些路口被忽视
    """
    
    def __init__(
        self,
        fairness_weight: float = 0.3,
        fairness_type: str = 'gini',  # 'gini' or 'variance'
        max_fairness_penalty: float = 2.0
    ):
        """
        初始化公平性奖励计算器
        
        Args:
            fairness_weight: 公平性奖励权重
            fairness_type: 公平性度量类型 ('gini' 基尼系数 或 'variance' 方差)
            max_fairness_penalty: 最大公平性惩罚
        """
        self.fairness_weight = fairness_weight
        self.fairness_type = fairness_type
        self.max_fairness_penalty = max_fairness_penalty
    
    @staticmethod
    def calculate_gini_coefficient(values: np.ndarray) -> float:
        """
        计算基尼系数
        
        Args:
            values: 输入数组
        
        Returns:
            基尼系数（0表示完全公平，1表示完全不公平）
        """
        if len(values) == 0:
            return 0.0
        
        # 排序
        sorted_values = np.sort(values)
        n = len(values)
        
        # 计算累计和
        cumulative = np.cumsum(sorted_values)
        total = cumulative[-1]
        
        if total == 0:
            return 0.0
        
        # 计算基尼系数
        gini = (n + 1 - 2 * np.sum(cumulative) / total) / n
        
        return max(0.0, min(1.0, gini))
    
    def calculate(
        self,
        agent_performances: List[float],
        agent_queue_lengths: List[float]
    ) -> Tuple[float, RewardComponents]:
        """
        计算公平性奖励
        
        Args:
            agent_performances: 各智能体的性能指标（如奖励值）
            agent_queue_lengths: 各智能体的排队长度
        
        Returns:
            fairness_reward: 公平性奖励值
            components: 奖励组件
        """
        components = RewardComponents()
        
        performances = np.array(agent_performances)
        queues = np.array(agent_queue_lengths)
        
        # 计算不公平性度量
        if self.fairness_type == 'gini':
            # 使用排队长度的基尼系数
            if np.sum(queues) > 0:
                unfairness = self.calculate_gini_coefficient(queues)
            else:
                unfairness = 0.0
        else:  # variance
            # 使用归一化方差
            if len(queues) > 1:
                mean_queue = np.mean(queues)
                if mean_queue > 0:
                    var_queue = np.var(queues)
                    unfairness = min(1.0, var_queue / (mean_queue ** 2 + 1e-6))
                else:
                    unfairness = 0.0
            else:
                unfairness = 0.0
        
        # 公平性奖励 = -不公平性 * 权重
        # 当完全公平时奖励为0，不公平度越高惩罚越大
        fairness_reward = -self.fairness_weight * unfairness * self.max_fairness_penalty
        
        components.fairness_reward = fairness_reward
        components.total_reward = fairness_reward
        
        return fairness_reward, components


class HybridRewardFunction:
    """
    混合奖励函数
    结合局部奖励、全局奖励和公平性奖励，平衡局部效率与全局拥堵
    """
    
    def __init__(
        self,
        local_weight: float = 0.6,
        global_weight: float = 0.4,
        fairness_weight: float = 0.2,
        local_config: Optional[Dict] = None,
        global_config: Optional[Dict] = None,
        fairness_config: Optional[Dict] = None,
        reward_clip: float = 10.0,
        normalize_rewards: bool = True
    ):
        """
        初始化混合奖励函数
        
        Args:
            local_weight: 局部奖励权重
            global_weight: 全局奖励权重
            fairness_weight: 公平性奖励权重
            local_config: 局部奖励计算器配置
            global_config: 全局奖励计算器配置
            fairness_config: 公平性奖励计算器配置
            reward_clip: 奖励裁剪阈值
            normalize_rewards: 是否归一化奖励
        """
        self.local_weight = local_weight
        self.global_weight = global_weight
        self.fairness_weight = fairness_weight
        self.reward_clip = reward_clip
        self.normalize_rewards = normalize_rewards
        
        # 初始化各计算器
        local_config = local_config or {}
        global_config = global_config or {}
        fairness_config = fairness_config or {}
        
        self.local_calculator = LocalRewardCalculator(**local_config)
        self.global_calculator = GlobalRewardCalculator(**global_config)
        self.fairness_calculator = FairnessRewardCalculator(**fairness_config)
        
        # 奖励归一化统计
        self.reward_stats = {
            'local_mean': 0.0,
            'local_std': 1.0,
            'global_mean': 0.0,
            'global_std': 1.0,
            'count': 0
        }
    
    def calculate_step_rewards(
        self,
        agent_idx: int,
        local_info: Dict,
        global_info: Dict,
        num_agents: int
    ) -> Tuple[float, RewardComponents]:
        """
        计算单步奖励（单个智能体）
        
        Args:
            agent_idx: 智能体索引
            local_info: 局部信息字典，包含：
                - queue_lengths: 各方向排队长度
                - wait_times: 各方向等待时间
                - delays: 各方向延误
                - throughput: 通行量
                - current_phase: 当前相位
                - previous_phase: 上一相位
            global_info: 全局信息字典，包含：
                - all_queue_lengths: 所有智能体的排队长度
                - all_wait_times: 所有智能体的等待时间
                - total_throughput: 全局总通行量
            num_agents: 智能体总数
        
        Returns:
            total_reward: 总奖励值
            components: 奖励组件
        """
        components = RewardComponents()
        
        # 1. 计算局部奖励
        local_reward, local_components = self.local_calculator.calculate(
            agent_idx=agent_idx,
            queue_lengths=local_info['queue_lengths'],
            wait_times=local_info['wait_times'],
            delays=local_info['delays'],
            throughput=local_info['throughput'],
            current_phase=local_info['current_phase'],
            previous_phase=local_info.get('previous_phase')
        )
        
        # 2. 计算全局奖励
        global_reward, global_components = self.global_calculator.calculate(
            all_queue_lengths=global_info['all_queue_lengths'],
            all_wait_times=global_info['all_wait_times'],
            total_throughput=global_info['total_throughput'],
            num_agents=num_agents
        )
        
        # 3. 计算公平性奖励（基于所有智能体的性能）
        agent_performances = [
            np.mean(ql) for ql in global_info['all_queue_lengths']
        ]
        agent_queues = [
            np.mean(ql) for ql in global_info['all_queue_lengths']
        ]
        
        fairness_reward, fairness_components = self.fairness_calculator.calculate(
            agent_performances=agent_performances,
            agent_queue_lengths=agent_queues
        )
        
        # 更新组件
        components.queue_penalty = local_components.queue_penalty
        components.wait_time_penalty = local_components.wait_time_penalty
        components.delay_penalty = local_components.delay_penalty
        components.throughput_reward = local_components.throughput_reward
        components.switch_penalty = local_components.switch_penalty
        components.global_congestion_penalty = global_components.global_congestion_penalty
        components.global_throughput_reward = global_components.global_throughput_reward
        components.fairness_reward = fairness_components.fairness_reward
        
        # 归一化奖励（如果启用）
        if self.normalize_rewards:
            self._update_reward_stats(local_reward, global_reward)
            
            # Z-score归一化
            norm_local = (local_reward - self.reward_stats['local_mean']) / (self.reward_stats['local_std'] + 1e-8)
            norm_global = (global_reward - self.reward_stats['global_mean']) / (self.reward_stats['global_std'] + 1e-8)
            norm_fairness = fairness_reward  # 公平性奖励通常已经归一化
        else:
            norm_local = local_reward
            norm_global = global_reward
            norm_fairness = fairness_reward
        
        # 计算加权总奖励
        total_weight = self.local_weight + self.global_weight + self.fairness_weight
        
        total_reward = (
            self.local_weight * norm_local +
            self.global_weight * norm_global +
            self.fairness_weight * norm_fairness
        ) / total_weight
        
        # 裁剪奖励
        total_reward = np.clip(total_reward, -self.reward_clip, self.reward_clip)
        
        # 记录各部分奖励
        components.local_reward = local_reward
        components.global_reward = global_reward
        components.total_reward = total_reward
        
        return total_reward, components
    
    def calculate_multi_agent_rewards(
        self,
        all_local_infos: List[Dict],
        global_info: Dict,
        num_agents: int
    ) -> List[Tuple[float, RewardComponents]]:
        """
        计算所有智能体的奖励
        
        Args:
            all_local_infos: 所有智能体的局部信息列表
            global_info: 全局信息
            num_agents: 智能体数量
        
        Returns:
            奖励列表，每个元素为 (reward, components)
        """
        results = []
        
        for agent_idx in range(num_agents):
            local_info = all_local_infos[agent_idx]
            
            reward, components = self.calculate_step_rewards(
                agent_idx=agent_idx,
                local_info=local_info,
                global_info=global_info,
                num_agents=num_agents
            )
            
            results.append((reward, components))
        
        return results
    
    def _update_reward_stats(self, local_reward: float, global_reward: float):
        """
        更新奖励统计用于归一化
        
        Args:
            local_reward: 局部奖励
            global_reward: 全局奖励
        """
        count = self.reward_stats['count']
        
        # 增量更新均值和方差
        if count == 0:
            self.reward_stats['local_mean'] = local_reward
            self.reward_stats['global_mean'] = global_reward
            self.reward_stats['local_std'] = 1.0
            self.reward_stats['global_std'] = 1.0
        else:
            # 更新均值
            new_local_mean = (self.reward_stats['local_mean'] * count + local_reward) / (count + 1)
            new_global_mean = (self.reward_stats['global_mean'] * count + global_reward) / (count + 1)
            
            # 更新方差（使用Welford算法的简化版）
            local_var = self.reward_stats['local_std'] ** 2
            global_var = self.reward_stats['global_std'] ** 2
            
            new_local_var = (
                local_var * count +
                (local_reward - self.reward_stats['local_mean']) * (local_reward - new_local_mean)
            ) / (count + 1)
            
            new_global_var = (
                global_var * count +
                (global_reward - self.reward_stats['global_mean']) * (global_reward - new_global_mean)
            ) / (count + 1)
            
            self.reward_stats['local_mean'] = new_local_mean
            self.reward_stats['global_mean'] = new_global_mean
            self.reward_stats['local_std'] = np.sqrt(max(1e-6, new_local_var))
            self.reward_stats['global_std'] = np.sqrt(max(1e-6, new_global_var))
        
        self.reward_stats['count'] += 1
    
    def get_global_congestion_level(self) -> float:
        """
        获取当前全局拥堵水平
        
        Returns:
            拥堵水平指数（0-1）
        """
        return self.global_calculator.get_average_congestion()
    
    def reset(self):
        """重置所有计算器状态"""
        self.local_calculator.reset()
        self.global_calculator.reset()
        
        # 重置奖励统计（保留长期统计）
        # self.reward_stats = {
        #     'local_mean': 0.0,
        #     'local_std': 1.0,
        #     'global_mean': 0.0,
        #     'global_std': 1.0,
        #     'count': 0
        # }


class RewardFunction:
    """
    奖励函数基类
    提供简单的奖励计算接口
    """
    
    def __init__(self, reward_type: str = 'queue'):
        """
        初始化奖励函数
        
        Args:
            reward_type: 奖励类型 ('queue', 'wait', 'throughput', 'mixed')
        """
        self.reward_type = reward_type
    
    def calculate(
        self,
        queue_lengths: np.ndarray,
        wait_times: Optional[np.ndarray] = None,
        throughput: Optional[float] = None,
        **kwargs
    ) -> float:
        """
        计算奖励
        
        Args:
            queue_lengths: 排队长度
            wait_times: 等待时间
            throughput: 通行量
            **kwargs: 其他参数
        
        Returns:
            奖励值
        """
        if self.reward_type == 'queue':
            # 负的平均排队长度
            return -np.mean(queue_lengths)
        
        elif self.reward_type == 'wait':
            # 负的平均等待时间
            if wait_times is not None:
                return -np.mean(wait_times)
            return -np.mean(queue_lengths)
        
        elif self.reward_type == 'throughput':
            # 正的通行量
            if throughput is not None:
                return throughput
            return 0.0
        
        elif self.reward_type == 'mixed':
            # 混合奖励：-排队长度 + 通行量
            reward = -np.mean(queue_lengths)
            if throughput is not None:
                reward += throughput * 0.1
            return reward
        
        else:
            # 默认：负的排队长度
            return -np.mean(queue_lengths)
    
    def reset(self):
        """重置状态"""
        pass

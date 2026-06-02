"""
可视化模块
提供训练曲线、拥堵指标等可视化功能
"""

import os
import json
import logging
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np

# 尝试导入可视化库
try:
    import matplotlib
    matplotlib.use('Agg')  # 非交互式后端
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.gridspec import GridSpec
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import seaborn as sns
    SNS_AVAILABLE = True
except ImportError:
    SNS_AVAILABLE = False

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class MetricEntry:
    """
    指标条目
    """
    timestamp: datetime
    episode: int
    step: int
    # 奖励相关
    episode_reward: Optional[float] = None
    avg_reward: Optional[float] = None
    # 拥堵相关
    avg_queue_length: Optional[float] = None
    max_queue_length: Optional[float] = None
    avg_wait_time: Optional[float] = None
    total_throughput: Optional[float] = None
    # 通信相关
    messages_sent: Optional[int] = None
    comm_mode_ratio: Optional[float] = None
    # 性能相关
    fps: Optional[float] = None
    episode_duration: Optional[float] = None


class MetricTracker:
    """
    指标追踪器
    追踪训练过程中的各种指标
    """
    
    def __init__(self, save_dir: Optional[str] = None):
        """
        初始化指标追踪器
        
        Args:
            save_dir: 保存目录
        """
        self.save_dir = save_dir
        self.entries: List[MetricEntry] = []
        self.current_episode_data: Dict[str, Any] = {}
        
        # 聚合统计
        self.episode_rewards: List[float] = []
        self.evaluation_rewards: List[float] = []
        self.queue_lengths: List[List[float]] = []
        self.wait_times: List[List[float]] = []
        
        logger.info("指标追踪器已初始化")
    
    def start_episode(self, episode: int):
        """
        开始记录新的episode
        
        Args:
            episode: episode编号
        """
        self.current_episode_data = {
            'episode': episode,
            'start_time': datetime.now(),
            'rewards': [],
            'queue_lengths': [],
            'wait_times': [],
            'messages_sent': 0
        }
    
    def record_step(
        self,
        step: int,
        reward: Optional[float] = None,
        avg_queue: Optional[float] = None,
        max_queue: Optional[float] = None,
        avg_wait: Optional[float] = None,
        messages_sent: Optional[int] = None
    ):
        """
        记录一步数据
        
        Args:
            step: 步编号
            reward: 奖励
            avg_queue: 平均排队长度
            max_queue: 最大排队长度
            avg_wait: 平均等待时间
            messages_sent: 发送的消息数
        """
        if 'rewards' in self.current_episode_data and reward is not None:
            self.current_episode_data['rewards'].append(reward)
        
        if 'queue_lengths' in self.current_episode_data and avg_queue is not None:
            self.current_episode_data['queue_lengths'].append(avg_queue)
        
        if 'wait_times' in self.current_episode_data and avg_wait is not None:
            self.current_episode_data['wait_times'].append(avg_wait)
        
        if messages_sent is not None:
            self.current_episode_data['messages_sent'] += messages_sent
    
    def end_episode(
        self,
        episode_reward: Optional[float] = None,
        avg_queue: Optional[float] = None,
        max_queue: Optional[float] = None,
        avg_wait: Optional[float] = None,
        messages_sent: Optional[int] = None
    ):
        """
        结束episode
        
        Args:
            episode_reward: 总奖励
            avg_queue: 平均排队长度
            max_queue: 最大排队长度
            avg_wait: 平均等待时间
            messages_sent: 发送的消息数
        """
        data = self.current_episode_data
        episode = data.get('episode', 0)
        
        # 计算持续时间
        end_time = datetime.now()
        duration = (end_time - data.get('start_time', end_time)).total_seconds()
        
        # 计算平均奖励
        if episode_reward is None and 'rewards' in data:
            rewards = data['rewards']
            if rewards:
                episode_reward = sum(rewards)
        
        # 创建条目
        entry = MetricEntry(
            timestamp=end_time,
            episode=episode,
            step=len(data.get('queue_lengths', [])),
            episode_reward=episode_reward,
            avg_reward=np.mean(data['rewards']) if data.get('rewards') else None,
            avg_queue_length=avg_queue or (np.mean(data['queue_lengths']) if data.get('queue_lengths') else None),
            max_queue_length=max_queue,
            avg_wait_time=avg_wait or (np.mean(data['wait_times']) if data.get('wait_times') else None),
            messages_sent=messages_sent or data.get('messages_sent'),
            episode_duration=duration
        )
        
        self.entries.append(entry)
        
        # 保存到列表
        if episode_reward is not None:
            self.episode_rewards.append(episode_reward)
        
        if data.get('queue_lengths'):
            self.queue_lengths.append(data['queue_lengths'])
        
        if data.get('wait_times'):
            self.wait_times.append(data.get('wait_times'))
        
        logger.debug(f"Episode {episode} 记录完成: 奖励={episode_reward:.2f}, 持续时间={duration:.2f}s")
        
        return entry
    
    def record_evaluation(self, reward: float):
        """
        记录评估奖励
        
        Args:
            reward: 评估奖励
        """
        self.evaluation_rewards.append(reward)
        logger.info(f"评估结果记录: 奖励={reward:.2f}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        Returns:
            统计字典
        """
        stats = {
            'total_episodes': len(self.episode_rewards),
            'total_evaluations': len(self.evaluation_rewards),
        }
        
        if self.episode_rewards:
            rewards = np.array(self.episode_rewards)
            stats.update({
                'reward_mean': float(np.mean(rewards)),
                'reward_std': float(np.std(rewards)),
                'reward_max': float(np.max(rewards)),
                'reward_min': float(np.min(rewards)),
                'reward_last': float(rewards[-1]),
            })
        
        if self.evaluation_rewards:
            eval_rewards = np.array(self.evaluation_rewards)
            stats.update({
                'eval_reward_mean': float(np.mean(eval_rewards)),
                'eval_reward_std': float(np.std(eval_rewards)),
                'eval_reward_max': float(np.max(eval_rewards)),
            })
        
        return stats
    
    def save_to_file(self, filepath: Optional[str] = None) -> str:
        """
        保存指标到文件
        
        Args:
            filepath: 文件路径
        
        Returns:
            保存的路径
        """
        if filepath is None and self.save_dir:
            filepath = os.path.join(self.save_dir, 'metrics.json')
        
        if filepath is None:
            logger.warning("无法保存指标：未指定路径")
            return ""
        
        # 确保目录存在
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # 转换为可序列化格式
        data = {
            'statistics': self.get_statistics(),
            'episode_rewards': self.episode_rewards,
            'evaluation_rewards': self.evaluation_rewards,
            'entries': []
        }
        
        for entry in self.entries:
            entry_dict = {
                'timestamp': entry.timestamp.isoformat(),
                'episode': entry.episode,
                'step': entry.step,
            }
            
            # 只添加非None的值
            for key in ['episode_reward', 'avg_reward', 'avg_queue_length', 
                       'max_queue_length', 'avg_wait_time', 'messages_sent',
                       'episode_duration']:
                value = getattr(entry, key, None)
                if value is not None:
                    entry_dict[key] = float(value) if isinstance(value, (int, float)) else value
            
            data['entries'].append(entry_dict)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"指标已保存到: {filepath}")
        return filepath


class TrainingVisualizer:
    """
    训练可视化器
    生成各种训练相关的图表
    """
    
    def __init__(
        self,
        save_dir: Optional[str] = None,
        style: str = 'seaborn-v0_8'
    ):
        """
        初始化可视化器
        
        Args:
            save_dir: 保存目录
            style: matplotlib样式
        """
        self.save_dir = save_dir
        
        if MATPLOTLIB_AVAILABLE:
            try:
                plt.style.use(style)
            except:
                pass
        
        # 设置中文字体支持
        if MATPLOTLIB_AVAILABLE:
            plt.rcParams['font.sans-serif'] = [
                'SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans'
            ]
            plt.rcParams['axes.unicode_minus'] = False
        
        logger.info("训练可视化器已初始化")
    
    def _ensure_save_dir(self):
        """确保保存目录存在"""
        if self.save_dir and not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir, exist_ok=True)
    
    def plot_training_curves(
        self,
        episode_rewards: List[float],
        evaluation_rewards: Optional[List[float]] = None,
        eval_frequency: int = 10,
        window_size: int = 10,
        show: bool = False,
        save_filename: str = 'training_curves.png'
    ) -> Optional[str]:
        """
        绘制训练曲线
        
        Args:
            episode_rewards: 每episode的奖励列表
            evaluation_rewards: 评估奖励列表
            eval_frequency: 评估频率
            window_size: 移动平均窗口大小
            show: 是否显示
            save_filename: 保存文件名
        
        Returns:
            保存的文件路径
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("matplotlib不可用，无法绘制图表")
            return None
        
        self._ensure_save_dir()
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # 转换为numpy数组
        rewards = np.array(episode_rewards)
        episodes = np.arange(1, len(rewards) + 1)
        
        # 图1: 训练奖励曲线
        ax1 = axes[0]
        
        # 原始数据
        ax1.plot(episodes, rewards, 'b-', alpha=0.3, label='原始奖励')
        
        # 移动平均
        if len(rewards) >= window_size:
            window = np.ones(window_size) / window_size
            smoothed = np.convolve(rewards, window, mode='same')
            ax1.plot(episodes, smoothed, 'b-', linewidth=2, 
                    label=f'移动平均 (窗口={window_size})')
        
        # 评估点
        if evaluation_rewards and len(evaluation_rewards) > 0:
            eval_episodes = np.arange(eval_frequency, 
                                       len(rewards) + 1, 
                                       eval_frequency)
            eval_rewards = np.array(evaluation_rewards)
            
            # 确保长度匹配
            min_len = min(len(eval_episodes), len(eval_rewards))
            eval_episodes = eval_episodes[:min_len]
            eval_rewards = eval_rewards[:min_len]
            
            ax1.scatter(eval_episodes, eval_rewards, c='r', s=50, 
                       marker='o', zorder=5, label='评估奖励')
        
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('奖励')
        ax1.set_title('训练奖励曲线')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 图2: 统计信息
        ax2 = axes[1]
        
        if len(rewards) > 0:
            # 累积平均
            cumulative_avg = np.cumsum(rewards) / np.arange(1, len(rewards) + 1)
            ax2.plot(episodes, cumulative_avg, 'g-', linewidth=2, label='累积平均')
            
            # 滚动标准差
            if len(rewards) >= window_size:
                rolling_std = []
                for i in range(len(rewards)):
                    start = max(0, i - window_size + 1)
                    rolling_std.append(np.std(rewards[start:i+1]))
                rolling_std = np.array(rolling_std)
                
                ax2.fill_between(episodes, 
                                cumulative_avg - rolling_std,
                                cumulative_avg + rolling_std,
                                alpha=0.3, color='g', label='±1标准差')
        
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('累积平均奖励')
        ax2.set_title('累积奖励统计')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存
        filepath = None
        if self.save_dir:
            filepath = os.path.join(self.save_dir, save_filename)
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            logger.info(f"训练曲线已保存到: {filepath}")
        
        if show:
            plt.show()
        
        plt.close(fig)
        return filepath
    
    def plot_congestion_change_line(
        self,
        queue_lengths: List[List[float]],
        wait_times: Optional[List[List[float]]] = None,
        show: bool = False,
        save_filename: str = 'congestion_change_line.png'
    ) -> Optional[str]:
        """
        绘制路网拥堵变化折线图

        Args:
            queue_lengths: 每个episode各步的平均排队长度
            wait_times: 每个episode各步的平均等待时间
            show: 是否显示
            save_filename: 保存文件名

        Returns:
            保存的文件路径
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("matplotlib不可用，无法绘制拥堵变化折线图")
            return None

        self._ensure_save_dir()

        fig, ax1 = plt.subplots(1, 1, figsize=(12, 6))

        # 计算每个episode的平均排队长度
        avg_queues_per_episode = []
        for queues in queue_lengths:
            if queues:
                avg_queues_per_episode.append(np.mean(queues))

        episodes = np.arange(1, len(avg_queues_per_episode) + 1)

        ax1.plot(episodes, avg_queues_per_episode, 'r-o', linewidth=2,
                 markersize=4, label='平均排队长度')
        ax1.set_xlabel('Episode', fontsize=12)
        ax1.set_ylabel('平均排队长度 (辆)', fontsize=12, color='r')
        ax1.tick_params(axis='y', labelcolor='r')
        ax1.grid(True, alpha=0.3)

        # 如果有等待时间数据，绘制双轴
        if wait_times:
            avg_waits_per_episode = []
            for waits in wait_times:
                if waits:
                    avg_waits_per_episode.append(np.mean(waits))

            if avg_waits_per_episode:
                ax2 = ax1.twinx()
                ep_waits = np.arange(1, len(avg_waits_per_episode) + 1)
                ax2.plot(ep_waits, avg_waits_per_episode, 'b-s', linewidth=2,
                         markersize=4, label='平均延误时间')
                ax2.set_ylabel('平均延误时间 (秒)', fontsize=12, color='b')
                ax2.tick_params(axis='y', labelcolor='b')
                ax2.legend(loc='upper right')

        ax1.legend(loc='upper left')
        ax1.set_title('路网拥堵变化趋势', fontsize=14)

        plt.tight_layout()

        filepath = None
        if self.save_dir:
            filepath = os.path.join(self.save_dir, save_filename)
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            logger.info(f"路网拥堵变化折线图已保存到: {filepath}")

        if show:
            plt.show()

        plt.close(fig)
        return filepath

    def plot_training_metrics_summary(
        self,
        episode_rewards: List[float],
        queue_lengths: List[List[float]],
        wait_times: Optional[List[List[float]]] = None,
        show: bool = False,
        save_filename: str = 'training_metrics_summary.png'
    ) -> Optional[str]:
        """
        训练指标本地绘图保存（综合图）

        Args:
            episode_rewards: 每episode奖励
            queue_lengths: 每episode排队长度历史
            wait_times: 每episode等待时间历史
            show: 是否显示
            save_filename: 保存文件名

        Returns:
            保存的文件路径
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("matplotlib不可用，无法绘制训练指标")
            return None

        self._ensure_save_dir()

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('训练指标综合报告', fontsize=14, fontweight='bold')

        episodes = np.arange(1, len(episode_rewards) + 1)

        # 左上: 奖励曲线
        ax = axes[0, 0]
        ax.plot(episodes, episode_rewards, 'b-', alpha=0.4)
        window = min(10, len(episode_rewards))
        if window > 1:
            weights = np.ones(window) / window
            smoothed = np.convolve(episode_rewards, weights, mode='same')
            ax.plot(episodes, smoothed, 'b-', linewidth=2, label=f'移动平均(w={window})')
        ax.set_xlabel('Episode')
        ax.set_ylabel('奖励')
        ax.set_title('训练奖励')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 右上: 排队长度变化
        ax = axes[0, 1]
        avg_queues = [np.mean(q) for q in queue_lengths if q]
        if avg_queues:
            ep_q = np.arange(1, len(avg_queues) + 1)
            ax.plot(ep_q, avg_queues, 'r-o', markersize=3, linewidth=1.5)
        ax.set_xlabel('Episode')
        ax.set_ylabel('平均排队长度')
        ax.set_title('路网排队变化')
        ax.grid(True, alpha=0.3)

        # 左下: 等待时间变化
        ax = axes[1, 0]
        if wait_times:
            avg_waits = [np.mean(w) for w in wait_times if w]
            if avg_waits:
                ep_w = np.arange(1, len(avg_waits) + 1)
                ax.plot(ep_w, avg_waits, 'g-^', markersize=3, linewidth=1.5)
        ax.set_xlabel('Episode')
        ax.set_ylabel('平均等待时间 (秒)')
        ax.set_title('车辆延误变化')
        ax.grid(True, alpha=0.3)

        # 右下: 奖励分布
        ax = axes[1, 1]
        ax.hist(episode_rewards, bins=20, color='skyblue', edgecolor='navy', alpha=0.7)
        ax.axvline(np.mean(episode_rewards), color='r', linestyle='--',
                   label=f'平均={np.mean(episode_rewards):.1f}')
        ax.set_xlabel('奖励值')
        ax.set_ylabel('频数')
        ax.set_title('奖励分布')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        filepath = None
        if self.save_dir:
            filepath = os.path.join(self.save_dir, save_filename)
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            logger.info(f"训练指标综合图已保存到: {filepath}")

        if show:
            plt.show()

        plt.close(fig)
        return filepath

    def plot_congestion_metrics(
        self,
        queue_lengths: List[List[float]],
        wait_times: List[List[float]],
        show: bool = False,
        save_filename: str = 'congestion_metrics.png'
    ) -> Optional[str]:
        """
        绘制拥堵指标

        Args:
            queue_lengths: 排队长度列表（每个episode的每步排队长度）
            wait_times: 等待时间列表
            show: 是否显示
            save_filename: 保存文件名
        
        Returns:
            保存的文件路径
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("matplotlib不可用，无法绘制图表")
            return None
        
        self._ensure_save_dir()
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 计算聚合统计
        avg_queues = []
        max_queues = []
        avg_waits = []
        max_waits = []
        
        for queues in queue_lengths:
            if queues:
                avg_queues.append(np.mean(queues))
                max_queues.append(np.max(queues))
        
        for waits in wait_times:
            if waits:
                avg_waits.append(np.mean(waits))
                max_waits.append(np.max(waits))
        
        episodes = np.arange(1, len(avg_queues) + 1)
        
        # 图1: 平均排队长度
        ax1 = axes[0, 0]
        if avg_queues:
            ax1.plot(episodes, avg_queues, 'b-', linewidth=2)
            ax1.set_xlabel('Episode')
            ax1.set_ylabel('平均排队长度')
            ax1.set_title('平均排队长度变化')
            ax1.grid(True, alpha=0.3)
        
        # 图2: 最大排队长度分布
        ax2 = axes[0, 1]
        if max_queues:
            ax2.hist(max_queues, bins=20, color='orange', alpha=0.7, edgecolor='black')
            ax2.axvline(np.mean(max_queues), color='r', linestyle='--', 
                        label=f'平均={np.mean(max_queues):.1f}')
            ax2.set_xlabel('最大排队长度')
            ax2.set_ylabel('频数')
            ax2.set_title('最大排队长度分布')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # 图3: 平均等待时间
        ax3 = axes[1, 0]
        if avg_waits:
            ax3.plot(episodes, avg_waits, 'g-', linewidth=2)
            ax3.set_xlabel('Episode')
            ax3.set_ylabel('平均等待时间 (秒)')
            ax3.set_title('平均等待时间变化')
            ax3.grid(True, alpha=0.3)
        
        # 图4: 拥堵指标热力图（如果有足够数据）
        ax4 = axes[1, 1]
        if PANDAS_AVAILABLE and queue_lengths and len(queue_lengths) > 5:
            # 创建数据矩阵
            max_len = max(len(q) for q in queue_lengths)
            padded = []
            for q in queue_lengths:
                if len(q) < max_len:
                    padded.append(np.pad(q, (0, max_len - len(q)), mode='constant'))
                else:
                    padded.append(q[:max_len])
            
            data = np.array(padded)
            
            # 使用seaborn绘制热力图
            if SNS_AVAILABLE:
                sns.heatmap(data, cmap='YlOrRd', ax=ax4, cbar_kws={'label': '排队长度'})
            else:
                im = ax4.imshow(data, aspect='auto', cmap='YlOrRd')
                plt.colorbar(im, ax=ax4, label='排队长度')
            
            ax4.set_xlabel('仿真步')
            ax4.set_ylabel('Episode')
            ax4.set_title('排队长度热力图')
        else:
            # 显示简单的统计
            stats_text = "拥堵统计:\n"
            if avg_queues:
                stats_text += f"平均排队长度: {np.mean(avg_queues):.1f}\n"
                stats_text += f"最大排队长度: {max(max_queues):.1f}\n"
            if avg_waits:
                stats_text += f"平均等待时间: {np.mean(avg_waits):.1f}s\n"
                stats_text += f"最大等待时间: {max(max_waits):.1f}s"
            
            ax4.text(0.5, 0.5, stats_text, transform=ax4.transAxes,
                    ha='center', va='center', fontsize=12,
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
            ax4.set_title('拥堵统计摘要')
            ax4.axis('off')
        
        plt.tight_layout()
        
        # 保存
        filepath = None
        if self.save_dir:
            filepath = os.path.join(self.save_dir, save_filename)
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            logger.info(f"拥堵指标图表已保存到: {filepath}")
        
        if show:
            plt.show()
        
        plt.close(fig)
        return filepath
    
    def plot_communication_stats(
        self,
        messages_per_episode: List[int],
        comm_mode_ratio: Optional[List[float]] = None,
        show: bool = False,
        save_filename: str = 'communication_stats.png'
    ) -> Optional[str]:
        """
        绘制通信统计
        
        Args:
            messages_per_episode: 每episode发送的消息数
            comm_mode_ratio: 中心化通信模式比例
            show: 是否显示
            save_filename: 保存文件名
        
        Returns:
            保存的文件路径
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("matplotlib不可用，无法绘制图表")
            return None
        
        self._ensure_save_dir()
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        episodes = np.arange(1, len(messages_per_episode) + 1)
        
        # 图1: 消息数量变化
        ax1 = axes[0]
        ax1.bar(episodes, messages_per_episode, color='skyblue', edgecolor='navy')
        ax1.axhline(np.mean(messages_per_episode), color='r', linestyle='--',
                    label=f'平均={np.mean(messages_per_episode):.0f}')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('消息发送数')
        ax1.set_title('每Episode消息发送数量')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 图2: 通信模式比例
        ax2 = axes[1]
        if comm_mode_ratio:
            # 堆叠面积图
            centralized = np.array(comm_mode_ratio)
            decentralized = 1 - centralized
            
            ax2.stackplot(episodes, decentralized, centralized,
                         labels=['去中心化', '中心化'],
                         colors=['skyblue', 'orange'])
            ax2.set_xlabel('Episode')
            ax2.set_ylabel('比例')
            ax2.set_title('通信模式分布')
            ax2.legend(loc='upper right')
            ax2.grid(True, alpha=0.3)
        else:
            # 显示平均消息统计
            stats_text = f"总消息数: {sum(messages_per_episode):,}\n"
            stats_text += f"平均每Episode: {np.mean(messages_per_episode):.0f}\n"
            stats_text += f"最大: {max(messages_per_episode):,}"
            
            ax2.text(0.5, 0.5, stats_text, transform=ax2.transAxes,
                    ha='center', va='center', fontsize=12,
                    bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
            ax2.set_title('通信统计摘要')
            ax2.axis('off')
        
        plt.tight_layout()
        
        # 保存
        filepath = None
        if self.save_dir:
            filepath = os.path.join(self.save_dir, save_filename)
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            logger.info(f"通信统计图表已保存到: {filepath}")
        
        if show:
            plt.show()
        
        plt.close(fig)
        return filepath
    
    def create_training_report(
        self,
        tracker: MetricTracker,
        save_filename: str = 'training_report.png'
    ) -> Optional[str]:
        """
        创建完整的训练报告
        
        Args:
            tracker: 指标追踪器
            save_filename: 保存文件名
        
        Returns:
            保存的文件路径
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("matplotlib不可用，无法创建报告")
            return None
        
        self._ensure_save_dir()
        
        # 获取统计信息
        stats = tracker.get_statistics()
        
        # 创建大图
        fig = plt.figure(figsize=(16, 12))
        
        # 标题
        fig.suptitle('交通信号优化系统训练报告', fontsize=16, fontweight='bold')
        
        # 使用GridSpec布局
        gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # 1. 训练曲线
        ax1 = fig.add_subplot(gs[0, :])
        if tracker.episode_rewards:
            episodes = np.arange(1, len(tracker.episode_rewards) + 1)
            rewards = np.array(tracker.episode_rewards)
            
            ax1.plot(episodes, rewards, 'b-', alpha=0.4)
            
            # 移动平均
            window = min(10, len(rewards))
            if window > 0:
                weights = np.ones(window) / window
                smoothed = np.convolve(rewards, weights, mode='same')
                ax1.plot(episodes, smoothed, 'b-', linewidth=2)
            
            ax1.set_xlabel('Episode')
            ax1.set_ylabel('奖励')
            ax1.set_title('训练奖励曲线')
            ax1.grid(True, alpha=0.3)
        
        # 2. 统计摘要（文本）
        ax2 = fig.add_subplot(gs[1, 0])
        summary_text = "训练统计摘要\n"
        summary_text += "=" * 30 + "\n"
        summary_text += f"总Episode数: {stats.get('total_episodes', 0)}\n"
        summary_text += f"评估次数: {stats.get('total_evaluations', 0)}\n\n"
        
        if 'reward_mean' in stats:
            summary_text += f"训练奖励:\n"
            summary_text += f"  平均: {stats['reward_mean']:.2f}\n"
            summary_text += f"  标准差: {stats['reward_std']:.2f}\n"
            summary_text += f"  最大: {stats['reward_max']:.2f}\n"
            summary_text += f"  最小: {stats['reward_min']:.2f}\n"
        
        if 'eval_reward_mean' in stats:
            summary_text += f"\n评估奖励:\n"
            summary_text += f"  平均: {stats['eval_reward_mean']:.2f}\n"
            summary_text += f"  标准差: {stats['eval_reward_std']:.2f}\n"
        
        ax2.text(0.05, 0.95, summary_text, transform=ax2.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        ax2.set_title('统计摘要')
        ax2.axis('off')
        
        # 3. 奖励分布
        ax3 = fig.add_subplot(gs[1, 1])
        if tracker.episode_rewards:
            rewards = np.array(tracker.episode_rewards)
            ax3.hist(rewards, bins=20, color='skyblue', edgecolor='navy', alpha=0.7)
            ax3.axvline(stats.get('reward_mean', 0), color='r', linestyle='--',
                        label=f'平均={stats.get("reward_mean", 0):.1f}')
            ax3.set_xlabel('奖励值')
            ax3.set_ylabel('频数')
            ax3.set_title('奖励分布')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # 4. 时间戳信息
        ax4 = fig.add_subplot(gs[1, 2])
        time_info = f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        
        if tracker.entries:
            first_entry = tracker.entries[0]
            last_entry = tracker.entries[-1]
            time_info += f"\n训练时间范围:\n"
            time_info += f"  开始: {first_entry.timestamp.strftime('%H:%M:%S')}\n"
            time_info += f"  结束: {last_entry.timestamp.strftime('%H:%M:%S')}\n"
            
            # 计算总时长
            total_duration = (last_entry.timestamp - first_entry.timestamp).total_seconds()
            hours = int(total_duration // 3600)
            minutes = int((total_duration % 3600) // 60)
            time_info += f"\n总训练时长: {hours}小时 {minutes}分钟"
        
        ax4.text(0.05, 0.95, time_info, transform=ax4.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
        ax4.set_title('时间信息')
        ax4.axis('off')
        
        # 5. 配置摘要
        ax5 = fig.add_subplot(gs[2, :])
        config_text = "系统配置摘要\n"
        config_text += "=" * 50 + "\n"
        config_text += "注: 详细配置请查看config.py\n"
        
        ax5.text(0.5, 0.5, config_text, transform=ax5.transAxes,
                ha='center', va='center', fontsize=11,
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
        ax5.set_title('系统配置')
        ax5.axis('off')
        
        # 保存
        filepath = None
        if self.save_dir:
            filepath = os.path.join(self.save_dir, save_filename)
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            logger.info(f"训练报告已保存到: {filepath}")
        
        plt.close(fig)
        return filepath


# 便捷函数
def plot_training_curves(
    episode_rewards: List[float],
    save_dir: str,
    **kwargs
) -> Optional[str]:
    """便捷函数：绘制训练曲线"""
    visualizer = TrainingVisualizer(save_dir=save_dir)
    return visualizer.plot_training_curves(episode_rewards, **kwargs)


def plot_congestion_metrics(
    queue_lengths: List[List[float]],
    wait_times: List[List[float]],
    save_dir: str,
    **kwargs
) -> Optional[str]:
    """便捷函数：绘制拥堵指标"""
    visualizer = TrainingVisualizer(save_dir=save_dir)
    return visualizer.plot_congestion_metrics(queue_lengths, wait_times, **kwargs)


def plot_communication_stats(
    messages_per_episode: List[int],
    save_dir: str,
    **kwargs
) -> Optional[str]:
    """便捷函数：绘制通信统计"""
    visualizer = TrainingVisualizer(save_dir=save_dir)
    return visualizer.plot_communication_stats(messages_per_episode, **kwargs)


def create_training_report(
    tracker: MetricTracker,
    save_dir: str,
    **kwargs
) -> Optional[str]:
    """便捷函数：创建训练报告"""
    visualizer = TrainingVisualizer(save_dir=save_dir)
    return visualizer.create_training_report(tracker, **kwargs)


def plot_congestion_change_line(
    queue_lengths: List[List[float]],
    save_dir: str,
    wait_times: Optional[List[List[float]]] = None,
    **kwargs
) -> Optional[str]:
    """便捷函数：绘制路网拥堵变化折线图"""
    visualizer = TrainingVisualizer(save_dir=save_dir)
    return visualizer.plot_congestion_change_line(queue_lengths, wait_times=wait_times, **kwargs)


def plot_training_metrics_summary(
    episode_rewards: List[float],
    queue_lengths: List[List[float]],
    save_dir: str,
    wait_times: Optional[List[List[float]]] = None,
    **kwargs
) -> Optional[str]:
    """便捷函数：绘制训练指标综合图"""
    visualizer = TrainingVisualizer(save_dir=save_dir)
    return visualizer.plot_training_metrics_summary(
        episode_rewards, queue_lengths, wait_times=wait_times, **kwargs
    )

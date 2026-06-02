"""
分布式交通信号协同优化系统主程序
基于多智能体强化学习(MARL)和图神经网络(GNN)

增强版本特性：
- 全面异常捕获和日志记录
- 自动检测GPU、SUMO环境
- 训练曲线和拥堵指标可视化
- 优化资源释放
- 演示时实时效率指标打印
"""

import argparse
import sys
import os
import time
from datetime import datetime
from typing import Optional, Dict, Any, List

# 添加项目根目录到Python路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# 全局变量
_logger: Optional['logging.Logger'] = None
_resource_manager: Optional[Any] = None
_path_manager: Optional[Any] = None


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='分布式交通信号协同优化系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 训练模式
  python main.py --mode train --num_episodes 100
  
  # 评估模式（自动查找最新检查点）
  python main.py --mode eval --auto_find_model
  
  # 演示模式（带实时指标）
  python main.py --mode demo --use_gui --max_steps 500
  
  # 环境检测
  python main.py --mode env_check
        '''
    )
    
    # 模式选择
    parser.add_argument(
        '--mode',
        type=str,
        default='train',
        choices=['train', 'eval', 'test', 'demo', 'env_check'],
        help='运行模式: train(训练), eval(评估), test(测试), demo(演示), env_check(环境检测)'
    )
    
    # 日志配置
    parser.add_argument(
        '--log_level',
        type=str,
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='日志级别'
    )
    
    parser.add_argument(
        '--no_file_log',
        action='store_true',
        default=False,
        help='不保存日志到文件'
    )
    
    # 算法选择
    parser.add_argument(
        '--algorithm',
        type=str,
        default='PPO',
        choices=['PPO', 'DQN'],
        help='强化学习算法'
    )
    
    # GNN配置
    parser.add_argument(
        '--gnn_type',
        type=str,
        default='GAT',
        choices=['GAT', 'GCN'],
        help='图神经网络类型'
    )
    
    parser.add_argument(
        '--use_spatio_temporal',
        action='store_true',
        default=True,
        help='是否使用时空GNN'
    )
    
    # 通信模式
    parser.add_argument(
        '--comm_mode',
        type=str,
        default='hybrid',
        choices=['decentralized', 'centralized', 'hybrid'],
        help='通信模式'
    )
    
    # 训练配置
    parser.add_argument(
        '--num_episodes',
        type=int,
        default=50,
        help='训练episode数'
    )
    
    parser.add_argument(
        '--eval_frequency',
        type=int,
        default=10,
        help='评估频率（每多少episode评估一次）'
    )
    
    parser.add_argument(
        '--save_frequency',
        type=int,
        default=25,
        help='保存频率（每多少episode保存一次）'
    )
    
    # 评估/演示配置
    parser.add_argument(
        '--model_dir',
        type=str,
        default=None,
        help='加载模型的目录'
    )
    
    parser.add_argument(
        '--auto_find_model',
        action='store_true',
        default=False,
        help='自动查找最新的检查点'
    )
    
    parser.add_argument(
        '--num_eval_episodes',
        type=int,
        default=3,
        help='评估episode数'
    )
    
    # SUMO配置
    parser.add_argument(
        '--use_gui',
        action='store_true',
        default=False,
        help='是否使用SUMO GUI'
    )
    
    parser.add_argument(
        '--max_steps',
        type=int,
        default=500,
        help='每个episode的最大步数'
    )
    
    # 设备配置
    parser.add_argument(
        '--use_gpu',
        action='store_true',
        default=True,
        help='是否使用GPU（如果可用）'
    )
    
    parser.add_argument(
        '--force_cpu',
        action='store_true',
        default=False,
        help='强制使用CPU'
    )
    
    # 可视化
    parser.add_argument(
        '--no_visualization',
        action='store_true',
        default=False,
        help='禁用可视化输出'
    )
    
    # 演示模式
    parser.add_argument(
        '--demo_fps',
        type=float,
        default=10.0,
        help='演示模式的打印频率（每秒打印次数）'
    )
    
    return parser.parse_args()


def initialize_system(args):
    """
    初始化系统：日志、环境检测、资源管理
    
    Args:
        args: 命令行参数
    """
    global _logger, _resource_manager, _path_manager
    
    # 1. 初始化日志
    from src.utils.logger import setup_logger, get_logger
    
    log_dir = os.path.join(PROJECT_ROOT, 'logs')
    use_file_log = not args.no_file_log
    
    _logger = setup_logger(
        log_level=args.log_level,
        log_dir=log_dir if use_file_log else None,
        use_file=use_file_log,
        use_console=True
    )
    
    _logger.info("=" * 70)
    _logger.info("交通信号协同优化系统启动")
    _logger.info(f"启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    _logger.info(f"运行模式: {args.mode}")
    _logger.info("=" * 70)
    
    # 2. 初始化路径管理器
    from src.utils.path_manager import PathManager
    
    _path_manager = PathManager(PROJECT_ROOT, auto_create=True)
    _logger.info(f"项目根目录: {PROJECT_ROOT}")
    
    # 3. 环境检测
    _logger.info("\n[环境检测]")
    from src.utils.environment_detector import EnvironmentDetector, DetectionResult
    
    detector = EnvironmentDetector(PROJECT_ROOT)
    detection_result = detector.run_all_checks()
    detector.print_report()
    
    # 4. 初始化资源管理器
    from src.utils.resource_manager import get_resource_manager
    
    _resource_manager = get_resource_manager()
    _logger.info("\n[资源管理]")
    _logger.info("资源管理器已初始化")
    
    # 5. 记录初始内存使用
    try:
        memory_usage = _resource_manager.take_snapshot()
        _logger.info(f"初始内存使用: RSS={memory_usage.to_readable_dict().get('cpu_rss', 'N/A')}")
    except Exception as e:
        _logger.warning(f"获取内存使用失败: {e}")
    
    # 6. 检查是否有致命错误
    if not detection_result.success:
        _logger.warning("环境检测发现问题，但系统将尝试继续运行...")
    
    return detection_result


def update_config_from_args(args, detection_result):
    """
    从命令行参数和环境检测结果更新配置
    使用新的配置系统，简化更新逻辑
    
    Args:
        args: 命令行参数
        detection_result: 环境检测结果
    
    Returns:
        更新后的配置
    """
    from config import create_config_from_args, get_project_root
    
    args_dict = vars(args)
    
    config = create_config_from_args(args_dict)
    
    if args.force_cpu:
        config.training.use_gpu = False
        _logger.info("已强制使用CPU")
    elif not detection_result.cuda_available:
        config.training.use_gpu = False
        _logger.warning("CUDA不可用，将使用CPU运行")
    
    if not detection_result.sumo_available:
        _logger.info("SUMO不可用，将使用简化仿真模式")
    
    config.paths.project_root = get_project_root()
    config.paths.sumo_cfg = config.paths.sumo_cfg or os.path.join(
        config.paths.sumo_config_dir, 'simulation.sumocfg'
    )
    config.paths.net_file = config.paths.net_file or os.path.join(
        config.paths.sumo_config_dir, 'network.net.xml'
    )
    config.paths.route_file = config.paths.route_file or os.path.join(
        config.paths.sumo_config_dir, 'routes.rou.xml'
    )
    
    config.training.save_dir = config.paths.checkpoints_dir
    config.training.log_dir = config.paths.logs_dir
    
    config.sumo.sumo_cfg = config.paths.sumo_cfg
    
    valid, issues = config.validate()
    if not valid:
        _logger.warning("配置验证发现以下问题:")
        for issue in issues:
            _logger.warning(f"  - {issue}")
    
    created_dirs = config.create_directories()
    if created_dirs:
        _logger.info(f"已创建必要目录: {created_dirs}")
    
    return config


def resolve_model_path(args) -> Optional[str]:
    """
    解析模型路径，支持自动查找
    
    Args:
        args: 命令行参数
    
    Returns:
        模型路径或None
    """
    if args.model_dir:
        # 用户指定了路径
        if os.path.exists(args.model_dir):
            _logger.info(f"使用指定的模型目录: {args.model_dir}")
            return args.model_dir
        else:
            _logger.error(f"指定的模型目录不存在: {args.model_dir}")
            return None
    
    if args.auto_find_model:
        # 自动查找
        from src.utils.path_manager import find_latest_checkpoint
        
        latest = find_latest_checkpoint(PROJECT_ROOT)
        if latest:
            _logger.info(f"自动找到最新检查点: {latest}")
            return latest
        else:
            _logger.warning("未找到任何检查点")
            return None
    
    return None


@log_exception(reraise=False)
def run_training(args, config, detection_result):
    """
    运行训练流程
    
    Args:
        args: 命令行参数
        config: 配置对象
        detection_result: 环境检测结果
    """
    _logger.info("\n" + "=" * 70)
    _logger.info("训练模式")
    _logger.info("=" * 70)
    
    # 导入训练器
    from src.trainer import TrafficSignalTrainer
    
    # 创建训练器
    trainer = None
    
    try:
        _logger.info("初始化训练器...")
        trainer = TrafficSignalTrainer(config=config)
        
        # 注册清理函数
        _resource_manager.register_cleanup(trainer.close)
        
        # 执行训练
        _logger.info("开始训练...")
        results = trainer.train()
        
        _logger.info("\n" + "=" * 70)
        _logger.info("训练完成！")
        _logger.info(f"最佳评估奖励: {results['best_reward']:.2f}")
        _logger.info(f"模型保存目录: {results['save_dir']}")
        _logger.info("=" * 70)
        
        # 生成可视化
        if not args.no_visualization:
            try:
                generate_visualizations(trainer, args)
            except Exception as e:
                _logger.warning(f"生成可视化失败: {e}")
        
        return results
        
    except KeyboardInterrupt:
        _logger.warning("\n训练被用户中断")
        return None
        
    except Exception as e:
        _logger.error(f"训练过程中发生错误: {e}")
        _logger.error("堆栈跟踪:", exc_info=True)
        return None
        
    finally:
        # 确保资源释放
        if trainer:
            try:
                trainer.close()
                _resource_manager.unregister_cleanup(trainer.close)
            except:
                pass
        
        # 清理内存
        _resource_manager.cleanup_all()
        
        # 记录峰值内存使用
        peak_usage = _resource_manager.get_peak_usage()
        _logger.info(f"峰值内存使用: {peak_usage}")


@log_exception(reraise=False)
def run_evaluation(args, config, detection_result):
    """
    运行评估流程
    
    Args:
        args: 命令行参数
        config: 配置对象
        detection_result: 环境检测结果
    """
    _logger.info("\n" + "=" * 70)
    _logger.info("评估模式")
    _logger.info("=" * 70)
    
    # 解析模型路径
    model_path = resolve_model_path(args)
    
    if not model_path:
        _logger.error("无法获取模型路径，评估模式需要指定--model_dir或--auto_find_model")
        return None
    
    # 导入训练器
    from src.trainer import TrafficSignalTrainer
    
    trainer = None
    
    try:
        _logger.info("初始化训练器...")
        trainer = TrafficSignalTrainer(config=config)
        
        # 注册清理函数
        _resource_manager.register_cleanup(trainer.close)
        
        # 加载模型
        _logger.info(f"加载模型: {model_path}")
        trainer.load_models(model_path)
        
        # 执行评估
        _logger.info(f"执行 {args.num_eval_episodes} 个episode的评估...")
        
        # 增强的评估 - 使用实时指标打印
        eval_stats = run_enhanced_evaluation(trainer, args)
        
        _logger.info("\n" + "-" * 50)
        _logger.info("评估结果汇总:")
        _logger.info(f"  平均奖励: {eval_stats['mean_reward']:.2f} ± {eval_stats['std_reward']:.2f}")
        _logger.info(f"  平均episode长度: {eval_stats['mean_length']:.1f}")
        _logger.info(f"  所有奖励: {eval_stats['all_rewards']}")
        _logger.info("-" * 50)
        
        return eval_stats
        
    except Exception as e:
        _logger.error(f"评估过程中发生错误: {e}")
        _logger.error("堆栈跟踪:", exc_info=True)
        return None
        
    finally:
        if trainer:
            try:
                trainer.close()
                _resource_manager.unregister_cleanup(trainer.close)
            except:
                pass
        
        _resource_manager.cleanup_all()


def run_enhanced_evaluation(trainer, args) -> Dict[str, Any]:
    """
    运行增强的评估，包含实时指标打印
    
    Args:
        trainer: 训练器实例
        args: 命令行参数
    
    Returns:
        评估统计
    """
    all_rewards = []
    all_lengths = []
    
    for eval_ep in range(args.num_eval_episodes):
        _logger.info(f"\n--- 评估 Episode {eval_ep + 1}/{args.num_eval_episodes} ---")
        
        # 重置环境
        observations = trainer.env.reset()
        trainer.reward_function.reset()
        trainer.communicator.reset()
        
        episode_reward = 0.0
        episode_steps = 0
        done = False
        
        # 实时打印设置
        print_interval = max(1, int(args.max_steps / 20))  # 打印约20次
        last_print_time = time.time()
        
        # 累积指标
        total_queue_length = 0.0
        total_wait_time = 0.0
        total_messages = 0
        
        while not done and episode_steps < args.max_steps:
            # 获取GNN嵌入
            gnn_embeddings = trainer._get_gnn_embeddings(observations)
            
            # 执行通信
            agent_id_to_idx = {aid: i for i, aid in enumerate(trainer.agent_ids)}
            idx_embeddings = {
                agent_id_to_idx[aid]: emb
                for aid, emb in gnn_embeddings.items()
                if aid in agent_id_to_idx
            }
            idx_observations = {
                agent_id_to_idx[aid]: obs
                for aid, obs in observations.items()
                if aid in agent_id_to_idx
            }
            
            comm_messages_idx = trainer.communicator.communicate_step(
                agent_embeddings=idx_embeddings,
                agent_states=idx_observations
            )
            
            comm_messages = {}
            for aid, idx in agent_id_to_idx.items():
                comm_messages[aid] = comm_messages_idx.get(idx)
            
            # 选择动作（确定性）
            actions, _ = trainer._select_actions(
                observations=observations,
                communication_messages=comm_messages,
                training=False
            )
            
            # 执行动作
            next_observations, rewards_env, done, info = trainer.env.step(actions)
            
            # 计算奖励
            rewards, reward_components = trainer._compute_rewards(info)
            
            # 更新通信状态
            trainer._update_communication(info)
            
            # 累积奖励
            step_reward = sum(rewards.values()) / max(1, len(rewards))
            episode_reward += step_reward
            episode_steps += 1
            
            # 累积拥堵指标
            traffic_light_data = info.get('traffic_light_data', {})
            for tls_id, data in traffic_light_data.items():
                queues = data.get('queue_lengths', {})
                waits = data.get('wait_times', {})
                
                if queues:
                    total_queue_length += sum(queues.values()) / len(queues)
                if waits:
                    total_wait_time += sum(waits.values()) / len(waits)
            
            # 通信统计
            total_messages += trainer.communicator.total_messages_sent
            
            # 实时打印
            if episode_steps % print_interval == 0:
                current_time = time.time()
                fps = print_interval / (current_time - last_print_time) if (current_time - last_print_time) > 0 else 0
                last_print_time = current_time
                
                # 计算平均指标
                avg_queue = total_queue_length / episode_steps if episode_steps > 0 else 0
                avg_wait = total_wait_time / episode_steps if episode_steps > 0 else 0
                
                # 获取当前拥堵状态
                congestion_info = ""
                if traffic_light_data:
                    # 计算平均排队长度
                    all_queues = []
                    for data in traffic_light_data.values():
                        all_queues.extend(data.get('queue_lengths', {}).values())
                    if all_queues:
                        current_avg_queue = sum(all_queues) / len(all_queues)
                        congestion_info = f" | 当前平均排队: {current_avg_queue:.1f}"
                
                _logger.info(
                    f"  Step {episode_steps}/{args.max_steps} | "
                    f"奖励: {episode_reward:.2f} | "
                    f"平均排队: {avg_queue:.1f} | "
                    f"平均等待: {avg_wait:.1f}s | "
                    f"消息数: {total_messages}"
                    f"{congestion_info}"
                )
            
            observations = next_observations
        
        all_rewards.append(episode_reward)
        all_lengths.append(episode_steps)
        
        _logger.info(
            f"Episode {eval_ep + 1} 完成: "
            f"奖励={episode_reward:.2f}, "
            f"步数={episode_steps}, "
            f"平均排队={total_queue_length / max(1, episode_steps):.1f}"
        )
    
    return {
        'mean_reward': float(np.mean(all_rewards)) if all_rewards else 0.0,
        'std_reward': float(np.std(all_rewards)) if all_rewards else 0.0,
        'mean_length': float(np.mean(all_lengths)) if all_lengths else 0.0,
        'all_rewards': all_rewards
    }


def run_demo(args, config, detection_result):
    """
    运行演示流程（增强版，实时效率指标打印）
    
    Args:
        args: 命令行参数
        config: 配置对象
        detection_result: 环境检测结果
    """
    _logger.info("\n" + "=" * 70)
    _logger.info("演示模式（增强版）")
    _logger.info("=" * 70)
    
    # 强制使用GUI（如果可用）
    args.use_gui = True
    config.sumo.use_gui = True
    
    # 解析模型路径
    model_path = resolve_model_path(args)
    
    # 导入训练器
    from src.trainer import TrafficSignalTrainer
    
    trainer = None
    
    try:
        _logger.info("初始化训练器...")
        trainer = TrafficSignalTrainer(config=config)
        
        # 注册清理函数
        _resource_manager.register_cleanup(trainer.close)
        
        if model_path:
            _logger.info(f"加载模型: {model_path}")
            trainer.load_models(model_path)
        else:
            _logger.warning("未提供模型，将使用随机策略演示")
        
        # 执行演示
        _logger.info("开始演示...")
        run_enhanced_demo(trainer, args, has_model=model_path is not None)
        
    except KeyboardInterrupt:
        _logger.warning("\n演示被用户中断")
        
    except Exception as e:
        _logger.error(f"演示过程中发生错误: {e}")
        _logger.error("堆栈跟踪:", exc_info=True)
        
    finally:
        if trainer:
            try:
                trainer.close()
                _resource_manager.unregister_cleanup(trainer.close)
            except:
                pass
        
        _resource_manager.cleanup_all()


def run_enhanced_demo(trainer, args, has_model: bool):
    """
    运行增强的演示，包含实时效率指标打印
    实时打印每个路口排队长度、车辆延误关键指标

    Args:
        trainer: 训练器实例
        args: 命令行参数
        has_model: 是否有模型
    """
    import numpy as np

    print("\n" + "=" * 70)
    print("交通信号协同优化演示")
    print(f"{'使用训练好的模型' if has_model else '使用随机策略'}")
    print("=" * 70)
    print("\n实时指标说明:")
    print("  - Step: 当前仿真步数")
    print("  - 平均排队: 所有路口的平均排队车辆数")
    print("  - 总排队: 所有路口的排队车辆总数")
    print("  - 平均等待: 车辆平均等待时间（秒）")
    print("  - 最大延误: 单路口最大延误时间（秒）")
    print("  - 通信模式: 中心化/去中心化")
    print("  - 各路口详情: 每个路口排队长度与延误")
    print("=" * 70 + "\n")

    # 重置环境
    observations = trainer.env.reset()
    trainer.reward_function.reset()
    trainer.communicator.reset()

    done = False
    step = 0

    # 累积统计
    total_vehicles_passed = 0
    episode_start_time = time.time()

    # 打印控制
    print_interval = max(1, int(args.max_steps / 30))  # 打印约30次
    detail_interval = max(1, int(args.max_steps / 10))  # 详细信息打印约10次
    last_print_step = 0

    # 历史数据（用于计算吞吐量）
    previous_total_vehicles = 0

    while not done and step < args.max_steps:
        try:
            if has_model:
                # 使用模型
                gnn_embeddings = trainer._get_gnn_embeddings(observations)

                agent_id_to_idx = {aid: i for i, aid in enumerate(trainer.agent_ids)}
                idx_embeddings = {
                    agent_id_to_idx[aid]: emb
                    for aid, emb in gnn_embeddings.items()
                    if aid in agent_id_to_idx
                }
                idx_observations = {
                    agent_id_to_idx[aid]: obs
                    for aid, obs in observations.items()
                    if aid in agent_id_to_idx
                }

                comm_messages_idx = trainer.communicator.communicate_step(
                    agent_embeddings=idx_embeddings,
                    agent_states=idx_observations
                )

                comm_messages = {}
                for aid, idx in agent_id_to_idx.items():
                    comm_messages[aid] = comm_messages_idx.get(idx)

                # 选择动作
                actions, _ = trainer._select_actions(
                    observations=observations,
                    communication_messages=comm_messages,
                    training=False
                )
            else:
                # 随机策略
                actions = {
                    aid: trainer.env.action_space.sample()
                    for aid in trainer.agent_ids
                }

            # 执行动作
            next_observations, rewards_env, done, info = trainer.env.step(actions)

            # 计算奖励
            rewards, reward_components = trainer._compute_rewards(info)

            step += 1

            # 收集实时指标
            traffic_light_data = info.get('traffic_light_data', {})

            # 计算拥堵指标
            all_queues = []
            all_waits = []
            max_queue = 0
            max_delay = 0.0
            per_intersection_stats = {}

            for tls_id, data in traffic_light_data.items():
                queues = list(data.get('queue_lengths', {}).values())
                waits = list(data.get('wait_times', {}).values())

                all_queues.extend(queues)
                all_waits.extend(waits)

                tls_queue = sum(queues) if queues else 0
                tls_delay = max(waits) if waits else 0.0

                if queues:
                    max_queue = max(max_queue, max(queues))
                if waits:
                    max_delay = max(max_delay, max(waits))

                per_intersection_stats[tls_id] = {
                    'queue': tls_queue,
                    'avg_queue': np.mean(queues) if queues else 0,
                    'max_delay': tls_delay,
                    'avg_delay': np.mean(waits) if waits else 0
                }

            # 计算统计
            avg_queue = np.mean(all_queues) if all_queues else 0
            total_queue = sum(all_queues) if all_queues else 0
            avg_wait = np.mean(all_waits) if all_waits else 0

            # 计算通信模式
            comm_mode = "混合"
            if hasattr(trainer.communicator, 'communication_mode_history') and trainer.communicator.communication_mode_history:
                latest_mode = trainer.communicator.communication_mode_history[-1]
                if latest_mode == 'centralized':
                    comm_mode = "中心化"
                elif latest_mode == 'decentralized':
                    comm_mode = "去中心化"

            # 计算性能指标
            elapsed_time = time.time() - episode_start_time
            steps_per_second = step / elapsed_time if elapsed_time > 0 else 0

            # 实时打印
            if step % print_interval == 0:
                # 计算拥堵等级
                congestion_level = "低"
                if avg_queue > 15:
                    congestion_level = "高"
                elif avg_queue > 8:
                    congestion_level = "中"

                # 打印表头（周期性）
                if last_print_step == 0 or step % (print_interval * 5) == 0:
                    print("\n" + "-" * 95)
                    print(f"{'Step':<6} {'平均排队':<10} {'总排队':<10} {'平均延误':<10} "
                          f"{'最大延误':<10} {'拥堵等级':<10} {'通信模式':<10} {'性能':<15}")
                    print("-" * 95)

                print(f"{step:<6} {avg_queue:<10.1f} {total_queue:<10.0f} {avg_wait:<10.1f}s "
                      f"{max_delay:<10.1f}s {congestion_level:<10} {comm_mode:<10} "
                      f"{steps_per_second:.1f}步/秒")

                last_print_step = step

            # 详细打印每个路口的排队长度和延误（较低频率）
            if step % detail_interval == 0 and per_intersection_stats:
                print(f"\n  {'─'*60}")
                print(f"  [Step {step}] 各路口实时指标:")
                print(f"  {'路口ID':<12} {'排队总量':<10} {'平均排队':<10} "
                      f"{'平均延误':<12} {'最大延误':<10}")
                print(f"  {'─'*60}")
                for tls_id, stats in per_intersection_stats.items():
                    print(f"  {tls_id:<12} {stats['queue']:<10.0f} "
                          f"{stats['avg_queue']:<10.1f} "
                          f"{stats['avg_delay']:<12.1f}s "
                          f"{stats['max_delay']:<10.1f}s")
                print(f"  {'─'*60}\n")

            observations = next_observations

        except KeyboardInterrupt:
            print("\n\n用户中断演示...")
            break

    # 最终统计
    print("\n" + "=" * 95)
    print("演示结束！汇总统计:")
    print("-" * 95)
    print(f"  总仿真步数: {step}")
    print(f"  总仿真时间: {time.time() - episode_start_time:.1f} 秒")
    print(f"  平均性能: {step / max(1, time.time() - episode_start_time):.1f} 步/秒")
    print(f"  智能体数量: {trainer.num_agents}")
    print(f"  算法: {trainer.config.marl.algorithm}")
    print(f"  GNN类型: {'GAT' if trainer.config.gnn.use_gat else 'GCN'}")
    print(f"  通信模式: {trainer.config.communication.mode}")
    print("=" * 95)


def generate_visualizations(trainer, args):
    """
    生成训练可视化（训练指标本地绘图保存 + 路网拥堵变化折线图）

    Args:
        trainer: 训练器实例
        args: 命令行参数
    """
    if args.no_visualization:
        return

    _logger.info("\n[可视化]")
    _logger.info("正在生成训练可视化图表...")

    try:
        from src.utils.visualization import (
            TrainingVisualizer,
            MetricTracker
        )

        # 创建可视化器
        save_dir = trainer.save_dir if hasattr(trainer, 'save_dir') else os.path.join(PROJECT_ROOT, 'plots')
        visualizer = TrainingVisualizer(save_dir=save_dir)

        # 1. 训练曲线
        if trainer.episode_rewards:
            _logger.info("  绘制训练曲线...")
            visualizer.plot_training_curves(
                episode_rewards=trainer.episode_rewards,
                evaluation_rewards=trainer.evaluation_rewards,
                eval_frequency=args.eval_frequency,
                save_filename='training_curves.png'
            )

        # 2. 路网拥堵变化折线图
        if hasattr(trainer, 'metric_tracker') and trainer.metric_tracker.queue_lengths:
            _logger.info("  绘制路网拥堵变化折线图...")
            visualizer.plot_congestion_change_line(
                queue_lengths=trainer.metric_tracker.queue_lengths,
                wait_times=trainer.metric_tracker.wait_times,
                save_filename='congestion_change_line.png'
            )

        # 3. 训练指标综合图
        if hasattr(trainer, 'metric_tracker') and trainer.metric_tracker.queue_lengths:
            _logger.info("  绘制训练指标综合图...")
            visualizer.plot_training_metrics_summary(
                episode_rewards=trainer.episode_rewards,
                queue_lengths=trainer.metric_tracker.queue_lengths,
                wait_times=trainer.metric_tracker.wait_times,
                save_filename='training_metrics_summary.png'
            )

        # 4. 保存指标数据
        if hasattr(trainer, 'metric_tracker'):
            _logger.info("  保存指标数据...")
            trainer.metric_tracker.save_to_file()

            # 生成完整报告
            _logger.info("  生成训练报告...")
            visualizer.create_training_report(
                trainer.metric_tracker,
                save_filename='training_report.png'
            )

        _logger.info("可视化完成！")

    except ImportError as e:
        _logger.warning(f"可视化库未安装，跳过可视化: {e}")
    except Exception as e:
        _logger.warning(f"可视化生成失败: {e}")


def run_test(args):
    """
    运行测试流程
    
    Args:
        args: 命令行参数
    """
    _logger.info("\n" + "=" * 70)
    _logger.info("测试模式")
    _logger.info("=" * 70)
    
    # 测试组件
    _logger.info("\n[组件测试]")
    
    # 1. 测试配置
    _logger.info("  1. 测试配置...")
    try:
        from config import get_config
        config = get_config()
        _logger.info("    ✓ 配置加载成功")
    except Exception as e:
        _logger.error(f"    ✗ 配置测试失败: {e}")
    
    # 2. 测试GNN
    _logger.info("  2. 测试GNN...")
    try:
        import torch
        from src.gnn.models import TrafficGNN
        
        gnn = TrafficGNN(
            in_channels=16,
            hidden_channels=64,
            out_channels=32,
            num_agents=9,
            num_layers=2,
            num_heads=4
        )
        
        x = torch.randn(9, 16)
        adj = torch.eye(9)
        
        with torch.no_grad():
            output = gnn(x, adj)
        
        _logger.info(f"    ✓ GNN输出形状: {output.shape}")
    except Exception as e:
        _logger.error(f"    ✗ GNN测试失败: {e}")
    
    # 3. 测试MARL
    _logger.info("  3. 测试MARL...")
    try:
        import torch
        from src.marl.algorithms import PPOAgent, DQNAgent
        
        ppo = PPOAgent(state_dim=48, action_dim=4, hidden_dim=64)
        state = torch.randn(48).numpy()
        action, log_prob, value = ppo.select_action(state, training=False)
        _logger.info(f"    ✓ PPO动作选择: action={action}")
        
        dqn = DQNAgent(state_dim=48, action_dim=4, hidden_dim=64)
        action = dqn.select_action(state, training=False)
        _logger.info(f"    ✓ DQN动作选择: action={action}")
    except Exception as e:
        _logger.error(f"    ✗ MARL测试失败: {e}")
    
    # 4. 测试奖励函数
    _logger.info("  4. 测试奖励函数...")
    try:
        from src.reward.reward_function import HybridRewardFunction
        
        reward_fn = HybridRewardFunction()
        
        tlc_states = {
            'tls0': {
                'queue_lengths': {'lane0': 5, 'lane1': 3},
                'wait_times': {'lane0': 10.0, 'lane1': 5.0},
                'lane_counts': {'lane0': 8, 'lane1': 5},
                'current_phase': 0
            }
        }
        
        tlc_actions = {'tls0': 0}
        
        rewards, components = reward_fn.compute_reward(tlc_states, tlc_actions)
        
        _logger.info(f"    ✓ 奖励计算成功: rewards={list(rewards.values())}")
    except Exception as e:
        _logger.error(f"    ✗ 奖励函数测试失败: {e}")
    
    # 5. 测试通信器
    _logger.info("  5. 测试通信器...")
    try:
        import torch
        from src.communication.communicator import HybridCommunicator
        
        comm = HybridCommunicator(num_agents=9, message_dim=32)
        
        neighbors = {
            0: [1, 3], 1: [0, 2, 4], 2: [1, 5],
            3: [0, 4, 6], 4: [1, 3, 5, 7], 5: [2, 4, 8],
            6: [3, 7], 7: [4, 6, 8], 8: [5, 7]
        }
        comm.set_adjacency(torch.eye(9).numpy(), neighbors)
        
        embeddings = {i: torch.randn(32).numpy() for i in range(9)}
        observations = {i: torch.randn(16).numpy() for i in range(9)}
        
        messages = comm.communicate_step(embeddings, observations)
        
        _logger.info(f"    ✓ 通信执行成功，消息数: {comm.total_messages_sent}")
    except Exception as e:
        _logger.error(f"    ✗ 通信器测试失败: {e}")
    
    _logger.info("\n" + "=" * 70)
    _logger.info("测试完成！")
    _logger.info("=" * 70)


def run_env_check(args):
    """
    运行环境检测
    
    Args:
        args: 命令行参数
    """
    print("=" * 70)
    print("环境检测模式")
    print("=" * 70)
    
    from src.utils.environment_detector import EnvironmentDetector
    
    detector = EnvironmentDetector(PROJECT_ROOT)
    result = detector.run_all_checks()
    detector.print_report()
    
    # 附加信息
    print("\n" + "=" * 70)
    print("附加信息:")
    print("-" * 70)
    print(f"  项目根目录: {PROJECT_ROOT}")
    print(f"  Python路径: {sys.executable}")
    print(f"  Python版本: {sys.version.split()[0]}")
    
    # 检查目录结构
    print("\n  目录结构检查:")
    directories = ['src', 'sumo_config', 'checkpoints', 'logs', 'plots']
    for directory in directories:
        path = os.path.join(PROJECT_ROOT, directory)
        if os.path.exists(path):
            status = "✓"
            # 检查是否有内容
            try:
                items = len(os.listdir(path))
                status += f" ({items} 项)"
            except:
                pass
        else:
            status = "✗ (不存在)"
        
        print(f"    {directory}: {status}")
    
    print("=" * 70)
    
    if result.success:
        print("\n✓ 环境检测通过，系统可以运行！")
    else:
        print("\n⚠ 环境检测发现问题，但系统可能仍可运行（使用简化模式）")


def main():
    """主函数"""
    global _logger, _resource_manager
    
    # 解析参数
    args = parse_args()
    
    try:
        # 初始化系统
        detection_result = initialize_system(args)
        
        # 更新配置
        config = update_config_from_args(args, detection_result)
        
        # 根据模式运行
        if args.mode == 'train':
            run_training(args, config, detection_result)
            
        elif args.mode == 'eval':
            run_evaluation(args, config, detection_result)
            
        elif args.mode == 'test':
            run_test(args)
            
        elif args.mode == 'demo':
            run_demo(args, config, detection_result)
            
        elif args.mode == 'env_check':
            run_env_check(args)
        
        else:
            _logger.error(f"未知的运行模式: {args.mode}")
    
    except Exception as e:
        if _logger:
            _logger.critical(f"程序发生致命错误: {e}")
            _logger.critical("堆栈跟踪:", exc_info=True)
        else:
            print(f"程序发生致命错误: {e}")
            import traceback
            traceback.print_exc()
    
    finally:
        # 最终清理
        if _logger:
            _logger.info("\n" + "=" * 70)
            _logger.info("程序结束")
            _logger.info(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            _logger.info("=" * 70)
        
        if _resource_manager:
            try:
                _resource_manager.cleanup_all()
            except:
                pass


if __name__ == '__main__':
    # 导入numpy用于统计计算
    import numpy as np
    
    # 导入log_exception装饰器
    from src.utils.logger import log_exception
    
    main()

"""
分布式交通信号协同优化系统主程序
基于多智能体强化学习(MARL)和图神经网络(GNN)
"""

import argparse
import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='分布式交通信号协同优化系统'
    )
    
    # 模式选择
    parser.add_argument(
        '--mode',
        type=str,
        default='train',
        choices=['train', 'eval', 'test', 'demo'],
        help='运行模式: train(训练), eval(评估), test(测试), demo(演示)'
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
        default=100,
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
        default=50,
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
        '--num_eval_episodes',
        type=int,
        default=5,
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
        default=1000,
        help='每个episode的最大步数'
    )
    
    # 设备配置
    parser.add_argument(
        '--use_gpu',
        action='store_true',
        default=True,
        help='是否使用GPU'
    )
    
    return parser.parse_args()


def update_config_from_args(args):
    """
    从命令行参数更新配置
    
    Args:
        args: 命令行参数
    
    Returns:
        更新后的配置
    """
    from src.config import get_config, Config, SUMOConfig, GNNConfig, MARLConfig, CommunicationConfig, TrainingConfig
    
    config = get_config()
    
    # 更新SUMO配置
    config.sumo = SUMOConfig(
        sumo_cfg=config.sumo.sumo_cfg,
        net_file=config.sumo.net_file,
        route_file=config.sumo.route_file,
        max_steps=args.max_steps,
        delta_time=config.sumo.delta_time,
        use_gui=args.use_gui
    )
    
    # 更新GNN配置
    config.gnn = GNNConfig(
        hidden_dim=config.gnn.hidden_dim,
        output_dim=config.gnn.output_dim,
        num_layers=config.gnn.num_layers,
        num_heads=config.gnn.num_heads,
        dropout=config.gnn.dropout,
        use_gat=(args.gnn_type == 'GAT'),
        use_spatio_temporal=args.use_spatio_temporal,
        temporal_window=config.gnn.temporal_window
    )
    
    # 更新MARL配置
    config.marl = MARLConfig(
        algorithm=args.algorithm,
        hidden_dim=config.marl.hidden_dim,
        learning_rate=config.marl.learning_rate,
        gamma=config.marl.gamma,
        gae_lambda=config.marl.gae_lambda,
        clip_epsilon=config.marl.clip_epsilon,
        value_coef=config.marl.value_coef,
        entropy_coef=config.marl.entropy_coef,
        batch_size=config.marl.batch_size,
        buffer_size=config.marl.buffer_size,
        ppo_epochs=config.marl.ppo_epochs,
        epsilon_start=config.marl.epsilon_start,
        epsilon_end=config.marl.epsilon_end,
        epsilon_decay=config.marl.epsilon_decay,
        target_update_freq=config.marl.target_update_freq,
        use_double_dqn=config.marl.use_double_dqn,
        use_dueling_dqn=config.marl.use_dueling_dqn
    )
    
    # 更新通信配置
    config.communication = CommunicationConfig(
        mode=args.comm_mode,
        frequency=config.communication.frequency,
        max_neighbors=config.communication.max_neighbors,
        adaptive=config.communication.adaptive,
        compression_enabled=config.communication.compression_enabled,
        compression_rate=config.communication.compression_rate
    )
    
    # 更新训练配置
    config.training = TrainingConfig(
        num_episodes=args.num_episodes,
        eval_frequency=args.eval_frequency,
        save_frequency=args.save_frequency,
        use_gpu=args.use_gpu,
        save_dir=config.training.save_dir
    )
    
    return config


def run_training(args):
    """
    运行训练流程
    
    Args:
        args: 命令行参数
    """
    print("=" * 60)
    print("分布式交通信号协同优化系统 - 训练模式")
    print("=" * 60)
    
    # 更新配置
    config = update_config_from_args(args)
    
    # 导入训练器
    from src.trainer import TrafficSignalTrainer
    
    # 创建训练器
    trainer = TrafficSignalTrainer(config=config)
    
    try:
        # 执行训练
        results = trainer.train()
        
        print("\n训练完成！")
        print(f"最佳评估奖励: {results['best_reward']:.2f}")
        print(f"模型保存目录: {results['save_dir']}")
        
    except KeyboardInterrupt:
        print("\n训练被用户中断")
    except Exception as e:
        print(f"\n训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 关闭环境
        trainer.close()


def run_evaluation(args):
    """
    运行评估流程
    
    Args:
        args: 命令行参数
    """
    print("=" * 60)
    print("分布式交通信号协同优化系统 - 评估模式")
    print("=" * 60)
    
    if args.model_dir is None:
        print("错误: 评估模式需要指定--model_dir参数")
        return
    
    # 更新配置
    config = update_config_from_args(args)
    
    # 导入训练器
    from src.trainer import TrafficSignalTrainer
    
    # 创建训练器
    trainer = TrafficSignalTrainer(config=config)
    
    try:
        # 加载模型
        print(f"加载模型: {args.model_dir}")
        trainer.load_models(args.model_dir)
        
        # 执行评估
        print(f"执行 {args.num_eval_episodes} 个episode的评估...")
        eval_stats = trainer.evaluate(num_episodes=args.num_eval_episodes)
        
        print("\n" + "-" * 40)
        print("评估结果:")
        print(f"  平均奖励: {eval_stats['mean_reward']:.2f} ± {eval_stats['std_reward']:.2f}")
        print(f"  平均episode长度: {eval_stats['mean_length']:.1f}")
        print(f"  所有奖励: {eval_stats['all_rewards']}")
        print("-" * 40)
        
    except Exception as e:
        print(f"\n评估过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 关闭环境
        trainer.close()


def run_test(args):
    """
    运行测试流程
    
    Args:
        args: 命令行参数
    """
    print("=" * 60)
    print("分布式交通信号协同优化系统 - 测试模式")
    print("=" * 60)
    
    # 执行基础测试
    test_components()


def test_components():
    """测试各组件是否正常工作"""
    print("\n测试组件...")
    
    try:
        # 1. 测试配置
        print("  [1/5] 测试配置...")
        from src.config import get_config
        config = get_config()
        print("      ✓ 配置加载成功")
        
        # 2. 测试GNN
        print("  [2/5] 测试GNN...")
        import torch
        from src.gnn.models import TrafficGNN, SpatioTemporalGNN
        
        # 创建测试GNN
        gnn = TrafficGNN(
            in_channels=16,
            hidden_channels=64,
            out_channels=32,
            num_agents=9,
            num_layers=2,
            num_heads=4
        )
        
        # 创建测试输入
        x = torch.randn(9, 16)
        adj = torch.eye(9)
        adj[0, 1] = adj[1, 0] = 1
        adj[1, 2] = adj[2, 1] = 1
        
        with torch.no_grad():
            output = gnn(x, adj)
        
        print(f"      ✓ GNN输出形状: {output.shape}")
        
        # 3. 测试MARL
        print("  [3/5] 测试MARL...")
        from src.marl.algorithms import PPOAgent, DQNAgent
        
        # 测试PPO
        ppo = PPOAgent(state_dim=48, action_dim=4, hidden_dim=64)
        state = torch.randn(48).numpy()
        action, log_prob, value = ppo.select_action(state, training=False)
        print(f"      ✓ PPO动作选择成功: action={action}")
        
        # 测试DQN
        dqn = DQNAgent(state_dim=48, action_dim=4, hidden_dim=64)
        action = dqn.select_action(state, training=False)
        print(f"      ✓ DQN动作选择成功: action={action}")
        
        # 4. 测试奖励函数
        print("  [4/5] 测试奖励函数...")
        from src.reward.reward_function import HybridRewardFunction
        
        reward_fn = HybridRewardFunction()
        
        # 构建测试状态
        tlc_states = {
            'tls0': {
                'queue_lengths': {'lane0': 5, 'lane1': 3},
                'wait_times': {'lane0': 10.0, 'lane1': 5.0},
                'lane_counts': {'lane0': 8, 'lane1': 5},
                'current_phase': 0
            },
            'tls1': {
                'queue_lengths': {'lane0': 2, 'lane1': 1},
                'wait_times': {'lane0': 3.0, 'lane1': 1.0},
                'lane_counts': {'lane0': 4, 'lane1': 2},
                'current_phase': 1
            }
        }
        
        tlc_actions = {'tls0': 0, 'tls1': 1}
        
        rewards, components = reward_fn.compute_reward(tlc_states, tlc_actions)
        
        print(f"      ✓ 奖励计算成功:")
        for tls_id, reward in rewards.items():
            print(f"        {tls_id}: {reward:.4f}")
        
        # 5. 测试通信器
        print("  [5/5] 测试通信器...")
        from src.communication.communicator import (
            DecentralizedCommunicator,
            CentralizedCommunicator,
            HybridCommunicator
        )
        
        # 测试去中心化通信器
        comm = DecentralizedCommunicator(num_agents=9, message_dim=32)
        
        # 设置邻接关系
        adj = torch.eye(9).numpy()
        neighbors = {
            0: [1, 3],
            1: [0, 2, 4],
            2: [1, 5],
            3: [0, 4, 6],
            4: [1, 3, 5, 7],
            5: [2, 4, 8],
            6: [3, 7],
            7: [4, 6, 8],
            8: [5, 7]
        }
        comm.set_adjacency(adj, neighbors)
        
        # 创建测试嵌入
        embeddings = {i: torch.randn(32).numpy() for i in range(9)}
        observations = {i: torch.randn(16).numpy() for i in range(9)}
        
        # 执行通信
        messages = comm.communicate_step(embeddings, observations)
        
        print(f"      ✓ 通信器执行成功")
        print(f"        发送消息数: {comm.total_messages_sent}")
        
        print("\n" + "=" * 60)
        print("所有组件测试通过！")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n组件测试失败: {e}")
        import traceback
        traceback.print_exc()


def run_demo(args):
    """
    运行演示流程
    
    Args:
        args: 命令行参数
    """
    print("=" * 60)
    print("分布式交通信号协同优化系统 - 演示模式")
    print("=" * 60)
    
    # 强制使用GUI
    args.use_gui = True
    
    if args.model_dir is not None:
        print(f"\n加载模型并演示: {args.model_dir}")
        run_evaluation(args)
    else:
        print("\n无模型文件，执行随机策略演示...")
        
        # 更新配置
        config = update_config_from_args(args)
        
        from src.trainer import TrafficSignalTrainer
        
        trainer = TrafficSignalTrainer(config=config)
        
        try:
            # 执行一个episode的随机策略演示
            print("执行随机策略演示...")
            observations = trainer.env.reset()
            
            done = False
            step = 0
            
            while not done and step < config.sumo.max_steps:
                # 随机选择动作
                actions = {
                    aid: trainer.env.action_space.sample()
                    for aid in trainer.agent_ids
                }
                
                next_observations, rewards, done, info = trainer.env.step(actions)
                
                step += 1
                
                if step % 100 == 0:
                    print(f"  Step {step}")
            
            print(f"\n演示完成，共执行 {step} 步")
            
        except KeyboardInterrupt:
            print("\n演示被用户中断")
        except Exception as e:
            print(f"\n演示过程中发生错误: {e}")
            import traceback
            traceback.print_exc()
        finally:
            trainer.close()


def main():
    """主函数"""
    args = parse_args()
    
    if args.mode == 'train':
        run_training(args)
    elif args.mode == 'eval':
        run_evaluation(args)
    elif args.mode == 'test':
        run_test(args)
    elif args.mode == 'demo':
        run_demo(args)
    else:
        print(f"未知的运行模式: {args.mode}")


if __name__ == '__main__':
    main()

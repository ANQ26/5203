"""
组件测试脚本
验证各模块是否能正确导入和工作
"""

import sys
import os
import numpy as np

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_config():
    """测试配置模块"""
    print("[1/6] 测试配置模块...")
    try:
        from config import Config, get_config
        config = get_config()
        print(f"      ✓ 配置加载成功")
        print(f"      - SUMO配置: {config.sumo}")
        print(f"      - GNN配置: hidden_dim={config.gnn.hidden_dim}")
        print(f"      - MARL算法: {config.marl.algorithm}")
        return True
    except Exception as e:
        print(f"      ✗ 配置测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_environment():
    """测试环境模块"""
    print("\n[2/6] 测试环境模块...")
    try:
        from src.simulation.env_wrapper import (
            SumoEnvWrapper,
            ObservationSpace,
            ActionSpace,
            TrafficLightController
        )
        
        # 测试观察空间
        obs_space = ObservationSpace(num_lanes=4)
        print(f"      ✓ 观察空间: shape={obs_space.shape}")
        
        # 测试动作空间
        act_space = ActionSpace(num_phases=4)
        print(f"      ✓ 动作空间: n={act_space.n}")
        
        # 测试交通灯控制器
        controller = TrafficLightController(
            tls_id="test_tls",
            lane_ids=["lane_0", "lane_1", "lane_2", "lane_3"],
            num_phases=4
        )
        print(f"      ✓ 交通灯控制器创建成功")
        
        # 测试环境
        env = SumoEnvWrapper(
            sumo_cfg=None,
            use_gui=False,
            max_steps=100,
            num_tsc=9
        )
        print(f"      ✓ 环境创建成功")
        print(f"      - 智能体数量: {env.num_tsc}")
        print(f"      - 交通灯ID: {env.tsc_ids[:3]}...")
        
        # 测试重置
        obs = env.reset()
        print(f"      ✓ 环境重置成功，观察数: {len(obs)}")
        
        # 测试一步
        actions = {tls_id: 0 for tls_id in env.tsc_ids}
        next_obs, rewards, done, info = env.step(actions)
        print(f"      ✓ 环境步进成功")
        print(f"      - 奖励示例: {list(rewards.values())[:3]}")
        
        env.close()
        return True
    except Exception as e:
        print(f"      ✗ 环境测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gnn():
    """测试GNN模块"""
    print("\n[3/6] 测试GNN模块...")
    try:
        import torch
        from src.gnn.models import TrafficGNN, SpatioTemporalGNN
        from src.gnn.layers import GATLayer, GCNLayer
        from src.gnn.graph_builder import GraphBuilder, TrafficGraph
        
        # 测试GAT层
        gat_layer = GATLayer(in_channels=16, out_channels=32, heads=4)
        print(f"      ✓ GAT层创建成功")
        
        # 测试GCN层
        gcn_layer = GCNLayer(in_channels=16, out_channels=32)
        print(f"      ✓ GCN层创建成功")
        
        # 测试TrafficGNN模型
        gnn = TrafficGNN(
            in_channels=16,
            hidden_channels=64,
            out_channels=32,
            num_agents=9,
            num_layers=2,
            num_heads=4
        )
        print(f"      ✓ TrafficGNN创建成功")
        
        # 测试前向传播
        x = torch.randn(9, 16)
        adj = torch.eye(9)
        adj[0, 1] = adj[1, 0] = 1
        adj[1, 2] = adj[2, 1] = 1
        adj[0, 3] = adj[3, 0] = 1
        adj[1, 4] = adj[4, 1] = 1
        adj[2, 5] = adj[5, 2] = 1
        adj[3, 4] = adj[4, 3] = 1
        adj[4, 5] = adj[5, 4] = 1
        adj[3, 6] = adj[6, 3] = 1
        adj[4, 7] = adj[7, 4] = 1
        adj[5, 8] = adj[8, 5] = 1
        adj[6, 7] = adj[7, 6] = 1
        adj[7, 8] = adj[8, 7] = 1
        
        with torch.no_grad():
            output = gnn(x, adj)
        print(f"      ✓ GNN前向传播成功，输出形状: {output.shape}")
        
        # 测试时空GNN
        st_gnn = SpatioTemporalGNN(
            in_channels=16,
            hidden_channels=64,
            out_channels=32,
            num_layers=2,
            num_heads=4,
            temporal_window=5
        )
        print(f"      ✓ SpatioTemporalGNN创建成功")
        
        # 测试时空GNN前向传播
        x_st = torch.randn(9, 5, 16)
        with torch.no_grad():
            output_st = st_gnn(x_st, adj)
        print(f"      ✓ 时空GNN前向传播成功，输出形状: {output_st.shape}")
        
        # 测试图构建器
        builder = GraphBuilder()
        graph = builder.build_grid(grid_size=3, spacing=500.0)
        print(f"      ✓ 图构建成功，节点数: {len(graph.neighbors)}")
        
        return True
    except Exception as e:
        print(f"      ✗ GNN测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_marl():
    """测试MARL模块"""
    print("\n[4/6] 测试MARL模块...")
    try:
        import torch
        from src.marl.algorithms import PPOAgent, DQNAgent
        from src.marl.buffer import ReplayBuffer, PPOBuffer, MultiAgentPPOBuffer
        
        # 测试PPO智能体
        ppo_agent = PPOAgent(
            state_dim=48,
            action_dim=4,
            hidden_dim=128,
            lr=3e-4
        )
        print(f"      ✓ PPO智能体创建成功")
        
        # 测试动作选择
        state = torch.randn(48).numpy()
        action, log_prob, value = ppo_agent.select_action(state, training=True)
        print(f"      ✓ PPO动作选择成功: action={action}")
        
        # 测试DQN智能体
        dqn_agent = DQNAgent(
            state_dim=48,
            action_dim=4,
            hidden_dim=128,
            lr=3e-4
        )
        print(f"      ✓ DQN智能体创建成功")
        
        # 测试DQN动作选择
        action = dqn_agent.select_action(state, training=True)
        print(f"      ✓ DQN动作选择成功: action={action}")
        
        # 测试经验回放缓冲区
        replay_buffer = ReplayBuffer(capacity=1000, state_dim=48)
        print(f"      ✓ ReplayBuffer创建成功")
        
        # 测试PPO缓冲区
        ppo_buffer = PPOBuffer(capacity=1000, state_dim=48)
        print(f"      ✓ PPOBuffer创建成功")
        
        # 测试多智能体缓冲区
        ma_buffer = MultiAgentPPOBuffer(
            agent_ids=['tls_0', 'tls_1', 'tls_2'],
            state_dim=48,
            buffer_size=1000
        )
        print(f"      ✓ MultiAgentPPOBuffer创建成功")
        
        return True
    except Exception as e:
        print(f"      ✗ MARL测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_reward():
    """测试奖励函数模块"""
    print("\n[5/6] 测试奖励函数模块...")
    try:
        from src.reward.reward_function import (
            HybridRewardFunction,
            LocalRewardCalculator,
            GlobalRewardCalculator,
            FairnessRewardCalculator,
            RewardComponents
        )
        
        # 测试混合奖励函数
        reward_fn = HybridRewardFunction(
            local_weight=0.6,
            global_weight=0.4,
            fairness_weight=0.2
        )
        print(f"      ✓ HybridRewardFunction创建成功")
        
        # 构建测试状态
        tlc_states = {
            'tls_0': {
                'queue_lengths': {'lane0': 5, 'lane1': 3, 'lane2': 0, 'lane3': 2},
                'wait_times': {'lane0': 10.0, 'lane1': 5.0, 'lane2': 0.0, 'lane3': 3.0},
                'lane_counts': {'lane0': 8, 'lane1': 5, 'lane2': 1, 'lane3': 4},
                'current_phase': 0
            },
            'tls_1': {
                'queue_lengths': {'lane0': 2, 'lane1': 1, 'lane2': 3, 'lane3': 0},
                'wait_times': {'lane0': 3.0, 'lane1': 1.0, 'lane2': 5.0, 'lane3': 0.0},
                'lane_counts': {'lane0': 4, 'lane1': 2, 'lane2': 6, 'lane3': 1},
                'current_phase': 1
            }
        }
        
        tlc_actions = {'tls_0': 0, 'tls_1': 1}
        
        # 计算奖励
        rewards, components = reward_fn.compute_reward(tlc_states, tlc_actions)
        print(f"      ✓ 奖励计算成功")
        print(f"      - 奖励: {rewards}")
        print(f"      - 组件: {components}")
        
        # 测试各奖励计算器
        local_calc = LocalRewardCalculator()
        global_calc = GlobalRewardCalculator()
        fairness_calc = FairnessRewardCalculator()
        
        print(f"      ✓ 所有奖励计算器创建成功")
        
        return True
    except Exception as e:
        print(f"      ✗ 奖励函数测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_communication():
    """测试通信模块"""
    print("\n[6/6] 测试通信模块...")
    try:
        import torch
        from src.communication.communicator import (
            DecentralizedCommunicator,
            CentralizedCommunicator,
            HybridCommunicator,
            Message
        )
        from src.communication.message_compression import (
            PCACompressor,
            AutoencoderCompressor,
            AdaptiveCompressor
        )
        
        # 测试去中心化通信器
        dec_comm = DecentralizedCommunicator(
            num_agents=9,
            message_dim=32,
            communication_freq=1,
            max_neighbors=4
        )
        print(f"      ✓ DecentralizedCommunicator创建成功")
        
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
        dec_comm.set_adjacency(adj, neighbors)
        print(f"      ✓ 邻接关系设置成功")
        
        # 测试通信
        embeddings = {i: torch.randn(32).numpy() for i in range(9)}
        observations = {i: torch.randn(16).numpy() for i in range(9)}
        
        messages = dec_comm.communicate_step(embeddings, observations)
        print(f"      ✓ 通信执行成功")
        print(f"      - 发送消息数: {dec_comm.total_messages_sent}")
        
        # 测试中心化通信器
        cent_comm = CentralizedCommunicator(
            num_agents=9,
            message_dim=32
        )
        print(f"      ✓ CentralizedCommunicator创建成功")
        
        # 测试混合通信器
        hybrid_comm = HybridCommunicator(
            num_agents=9,
            message_dim=32,
            max_neighbors=4
        )
        print(f"      ✓ HybridCommunicator创建成功")
        
        # 测试消息压缩
        pca_comp = PCACompressor(
            input_dim=32,
            compressed_dim=16
        )
        print(f"      ✓ PCACompressor创建成功")
        
        # 测试自适应压缩
        adaptive_comp = AdaptiveCompressor(
            input_dim=32,
            base_compressed_dim=16,
            max_compressed_dim=24,
            min_compressed_dim=8
        )
        print(f"      ✓ AdaptiveCompressor创建成功")
        
        return True
    except Exception as e:
        print(f"      ✗ 通信模块测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("=" * 60)
    print("分布式交通信号协同优化系统 - 组件测试")
    print("=" * 60)
    
    results = {}
    
    # 运行所有测试
    results['config'] = test_config()
    results['environment'] = test_environment()
    results['gnn'] = test_gnn()
    results['marl'] = test_marl()
    results['reward'] = test_reward()
    results['communication'] = test_communication()
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("测试结果汇总:")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results.items():
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("所有测试通过！✓")
    else:
        print("部分测试失败，请检查错误信息。✗")
    print("=" * 60)
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

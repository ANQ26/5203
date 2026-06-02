"""
图构建器模块
用于从交通路网构建图结构，包括邻接矩阵、节点特征等
"""

import numpy as np
import torch
import networkx as nx
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass


@dataclass
class TrafficGraph:
    """
    交通图数据结构
    """
    # 基本信息
    num_nodes: int
    node_ids: List[str]
    
    # 图结构
    adjacency_matrix: np.ndarray  # 二进制邻接矩阵
    adjacency_matrix_weighted: Optional[np.ndarray]  # 加权邻接矩阵
    edge_index: Optional[np.ndarray]  # 边索引 (2, num_edges)
    
    # 节点信息
    node_positions: Optional[Dict[str, Tuple[float, float]]]  # 节点坐标
    node_features: Optional[np.ndarray]  # 节点特征
    
    # 路网信息
    incoming_edges: Optional[Dict[str, List[str]]]  # 每个节点的入边
    outgoing_edges: Optional[Dict[str, List[str]]]  # 每个节点的出边
    neighbors: Optional[Dict[str, List[str]]]  # 邻居节点
    
    # 距离矩阵
    distance_matrix: Optional[np.ndarray]  # 节点间距离矩阵


class GraphBuilder:
    """
    图构建器
    用于从SUMO路网或手动配置构建交通图
    """
    
    def __init__(
        self,
        connection_threshold: float = 500.0,
        use_road_connection: bool = True,
        use_distance_connection: bool = False
    ):
        """
        初始化图构建器
        
        Args:
            connection_threshold: 距离连接阈值（米）
            use_road_connection: 是否使用实际道路连接
            use_distance_connection: 是否使用距离阈值连接
        """
        self.connection_threshold = connection_threshold
        self.use_road_connection = use_road_connection
        self.use_distance_connection = use_distance_connection
        
        self.traffic_graph: Optional[TrafficGraph] = None
    
    def build_from_sumo(
        self,
        sumo_net,
        traffic_light_ids: Optional[List[str]] = None
    ) -> TrafficGraph:
        """
        从SUMO路网构建图
        
        Args:
            sumo_net: SUMO网络对象（sumolib.net.Net）
            traffic_light_ids: 交通灯ID列表，如果为None则使用所有交通灯
        
        Returns:
            traffic_graph: 交通图对象
        """
        import sumolib
        
        # 获取所有交通灯节点
        if traffic_light_ids is None:
            traffic_light_ids = [
                tls.getID() for tls in sumo_net.getTrafficLights()
            ]
        
        # 获取交通灯位置
        node_positions = {}
        for tl_id in traffic_light_ids:
            tls = sumo_net.getTrafficLight(tl_id)
            # 获取交通灯控制的路口
            controlled_nodes = tls.getNodes()
            if controlled_nodes:
                node = controlled_nodes[0]
                node_positions[tl_id] = (node.getCoord()[0], node.getCoord()[1])
            else:
                # 如果没有控制节点，使用默认位置
                node_positions[tl_id] = (0.0, 0.0)
        
        # 构建连接
        adjacency_matrix = np.zeros((len(traffic_light_ids), len(traffic_light_ids)), dtype=np.float32)
        node_id_to_idx = {tl_id: i for i, tl_id in enumerate(traffic_light_ids)}
        
        # 获取邻居信息
        incoming_edges = {tl_id: [] for tl_id in traffic_light_ids}
        outgoing_edges = {tl_id: [] for tl_id in traffic_light_ids}
        neighbors = {tl_id: [] for tl_id in traffic_light_ids}
        
        if self.use_road_connection:
            # 通过道路连接确定邻居
            for i, tl_id1 in enumerate(traffic_light_ids):
                tls1 = sumo_net.getTrafficLight(tl_id1)
                controlled_edges = set()
                
                # 获取交通灯控制的所有边
                for program in tls1.getPrograms():
                    for phase in program.getPhases():
                        pass  # 这里需要更复杂的逻辑来获取控制的边
                
                # 简化方法：通过入边和出边判断连接
                # 获取控制的节点
                controlled_nodes = tls1.getNodes()
                for node in controlled_nodes:
                    for edge in node.getIncoming():
                        incoming_edges[tl_id1].append(edge.getID())
                        # 检查这条边的起点是否是另一个交通灯
                        from_node = edge.getFromNode()
                        for tl_id2 in traffic_light_ids:
                            if tl_id1 == tl_id2:
                                continue
                            tls2 = sumo_net.getTrafficLight(tl_id2)
                            for node2 in tls2.getNodes():
                                if from_node.getID() == node2.getID():
                                    j = node_id_to_idx[tl_id2]
                                    adjacency_matrix[i, j] = 1.0
                                    adjacency_matrix[j, i] = 1.0
                                    if tl_id2 not in neighbors[tl_id1]:
                                        neighbors[tl_id1].append(tl_id2)
                                    if tl_id1 not in neighbors[tl_id2]:
                                        neighbors[tl_id2].append(tl_id1)
                    
                    for edge in node.getOutgoing():
                        outgoing_edges[tl_id1].append(edge.getID())
        
        # 如果启用距离连接
        if self.use_distance_connection:
            # 计算距离矩阵
            positions = np.array([node_positions[tl_id] for tl_id in traffic_light_ids])
            distance_matrix = np.zeros((len(traffic_light_ids), len(traffic_light_ids)))
            
            for i in range(len(traffic_light_ids)):
                for j in range(len(traffic_light_ids)):
                    if i != j:
                        dist = np.linalg.norm(positions[i] - positions[j])
                        distance_matrix[i, j] = dist
                        
                        if dist <= self.connection_threshold:
                            adjacency_matrix[i, j] = 1.0
                            adjacency_matrix[j, i] = 1.0
        else:
            distance_matrix = None
        
        # 添加自环
        np.fill_diagonal(adjacency_matrix, 1.0)
        
        # 构建边索引
        edge_index = np.array(np.where(adjacency_matrix > 0))
        
        # 创建交通图
        self.traffic_graph = TrafficGraph(
            num_nodes=len(traffic_light_ids),
            node_ids=traffic_light_ids,
            adjacency_matrix=adjacency_matrix,
            adjacency_matrix_weighted=None,
            edge_index=edge_index,
            node_positions=node_positions,
            node_features=None,
            incoming_edges=incoming_edges,
            outgoing_edges=outgoing_edges,
            neighbors=neighbors,
            distance_matrix=distance_matrix
        )
        
        return self.traffic_graph
    
    def build_manual_grid(
        self,
        grid_size: int = 3,
        node_spacing: float = 500.0
    ) -> TrafficGraph:
        """
        手动构建网格状交通图
        
        Args:
            grid_size: 网格大小（如3表示3x3）
            node_spacing: 节点间距（米）
        
        Returns:
            traffic_graph: 交通图对象
        """
        # 生成节点ID和位置
        node_ids = []
        node_positions = {}
        idx = 0
        
        for row in range(grid_size):
            for col in range(grid_size):
                node_id = f"TL_{row}_{col}"
                node_ids.append(node_id)
                x = col * node_spacing + node_spacing
                y = (grid_size - 1 - row) * node_spacing + node_spacing
                node_positions[node_id] = (x, y)
                idx += 1
        
        num_nodes = len(node_ids)
        node_id_to_idx = {node_id: i for i, node_id in enumerate(node_ids)}
        
        # 构建邻接矩阵
        adjacency_matrix = np.zeros((num_nodes, num_nodes), dtype=np.float32)
        neighbors = {node_id: [] for node_id in node_ids}
        
        # 网格连接：每个节点连接上下左右的邻居
        for row in range(grid_size):
            for col in range(grid_size):
                node_id = f"TL_{row}_{col}"
                i = node_id_to_idx[node_id]
                
                # 上邻居
                if row > 0:
                    neighbor_id = f"TL_{row-1}_{col}"
                    j = node_id_to_idx[neighbor_id]
                    adjacency_matrix[i, j] = 1.0
                    adjacency_matrix[j, i] = 1.0
                    neighbors[node_id].append(neighbor_id)
                    neighbors[neighbor_id].append(node_id)
                
                # 下邻居
                if row < grid_size - 1:
                    neighbor_id = f"TL_{row+1}_{col}"
                    j = node_id_to_idx[neighbor_id]
                    adjacency_matrix[i, j] = 1.0
                    adjacency_matrix[j, i] = 1.0
                    neighbors[node_id].append(neighbor_id)
                    neighbors[neighbor_id].append(node_id)
                
                # 左邻居
                if col > 0:
                    neighbor_id = f"TL_{row}_{col-1}"
                    j = node_id_to_idx[neighbor_id]
                    adjacency_matrix[i, j] = 1.0
                    adjacency_matrix[j, i] = 1.0
                    neighbors[node_id].append(neighbor_id)
                    neighbors[neighbor_id].append(node_id)
                
                # 右邻居
                if col < grid_size - 1:
                    neighbor_id = f"TL_{row}_{col+1}"
                    j = node_id_to_idx[neighbor_id]
                    adjacency_matrix[i, j] = 1.0
                    adjacency_matrix[j, i] = 1.0
                    neighbors[node_id].append(neighbor_id)
                    neighbors[neighbor_id].append(node_id)
        
        # 添加自环
        np.fill_diagonal(adjacency_matrix, 1.0)
        
        # 构建边索引
        edge_index = np.array(np.where(adjacency_matrix > 0))
        
        # 计算距离矩阵
        distance_matrix = np.zeros((num_nodes, num_nodes))
        positions = np.array([node_positions[node_id] for node_id in node_ids])
        
        for i in range(num_nodes):
            for j in range(num_nodes):
                distance_matrix[i, j] = np.linalg.norm(positions[i] - positions[j])
        
        # 创建交通图
        self.traffic_graph = TrafficGraph(
            num_nodes=num_nodes,
            node_ids=node_ids,
            adjacency_matrix=adjacency_matrix,
            adjacency_matrix_weighted=None,
            edge_index=edge_index,
            node_positions=node_positions,
            node_features=None,
            incoming_edges=None,
            outgoing_edges=None,
            neighbors=neighbors,
            distance_matrix=distance_matrix
        )
        
        return self.traffic_graph
    
    def build_weighted_adjacency(
        self,
        weight_type: str = 'distance',
        sigma: float = 300.0
    ) -> np.ndarray:
        """
        构建加权邻接矩阵
        
        Args:
            weight_type: 权重类型
                - 'distance': 基于距离的高斯核权重
                - 'traffic': 基于交通流量的权重（需要实时数据）
                - 'uniform': 均匀权重
            sigma: 高斯核带宽参数
        
        Returns:
            weighted_adj: 加权邻接矩阵
        """
        if self.traffic_graph is None:
            raise ValueError("Traffic graph not built yet. Call build_* method first.")
        
        adj = self.traffic_graph.adjacency_matrix.copy()
        num_nodes = self.traffic_graph.num_nodes
        
        if weight_type == 'distance':
            if self.traffic_graph.distance_matrix is None:
                # 如果没有距离矩阵，使用均匀权重
                weighted_adj = adj.astype(np.float32)
            else:
                # 高斯核权重
                dist_matrix = self.traffic_graph.distance_matrix
                weighted_adj = np.exp(-np.square(dist_matrix) / (2 * sigma**2))
                # 掩码：只保留邻接的连接
                weighted_adj = weighted_adj * adj
        elif weight_type == 'uniform':
            # 均匀权重
            weighted_adj = adj.astype(np.float32)
            # 归一化每个节点的权重和为1
            row_sums = weighted_adj.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            weighted_adj = weighted_adj / row_sums
        else:
            raise ValueError(f"Unknown weight type: {weight_type}")
        
        self.traffic_graph.adjacency_matrix_weighted = weighted_adj
        return weighted_adj
    
    def get_adjacency_tensor(
        self,
        device: Optional[torch.device] = None,
        weighted: bool = False
    ) -> torch.Tensor:
        """
        获取PyTorch张量格式的邻接矩阵
        
        Args:
            device: 目标设备
            weighted: 是否使用权重邻接矩阵
        
        Returns:
            adj_tensor: 邻接矩阵张量
        """
        if self.traffic_graph is None:
            raise ValueError("Traffic graph not built yet.")
        
        if weighted and self.traffic_graph.adjacency_matrix_weighted is not None:
            adj = self.traffic_graph.adjacency_matrix_weighted
        else:
            adj = self.traffic_graph.adjacency_matrix
        
        adj_tensor = torch.FloatTensor(adj)
        if device is not None:
            adj_tensor = adj_tensor.to(device)
        
        return adj_tensor
    
    def get_subgraph(
        self,
        node_ids: List[str],
        include_neighbors: bool = False,
        neighbor_hops: int = 1
    ) -> TrafficGraph:
        """
        获取子图（用于通信范围限制）
        
        Args:
            node_ids: 子图包含的节点ID
            include_neighbors: 是否包含邻居
            neighbor_hops: 邻居跳数
        
        Returns:
            subgraph: 子图对象
        """
        if self.traffic_graph is None:
            raise ValueError("Traffic graph not built yet.")
        
        # 收集所有需要的节点
        all_node_ids = set(node_ids)
        
        if include_neighbors and self.traffic_graph.neighbors is not None:
            current_hop = set(node_ids)
            for _ in range(neighbor_hops):
                next_hop = set()
                for node_id in current_hop:
                    for neighbor in self.traffic_graph.neighbors.get(node_id, []):
                        next_hop.add(neighbor)
                all_node_ids.update(next_hop)
                current_hop = next_hop
        
        all_node_ids = sorted(all_node_ids)
        num_nodes = len(all_node_ids)
        node_id_to_idx = {node_id: i for i, node_id in enumerate(all_node_ids)}
        
        # 提取子图邻接矩阵
        original_adj = self.traffic_graph.adjacency_matrix
        original_node_ids = self.traffic_graph.node_ids
        original_idx_to_id = {i: node_id for i, node_id in enumerate(original_node_ids)}
        
        sub_adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
        
        for i, node_id1 in enumerate(all_node_ids):
            original_idx1 = original_node_ids.index(node_id1)
            for j, node_id2 in enumerate(all_node_ids):
                original_idx2 = original_node_ids.index(node_id2)
                sub_adj[i, j] = original_adj[original_idx1, original_idx2]
        
        # 提取其他信息
        sub_positions = {}
        sub_neighbors = {}
        
        for node_id in all_node_ids:
            if self.traffic_graph.node_positions:
                sub_positions[node_id] = self.traffic_graph.node_positions.get(node_id, (0.0, 0.0))
            if self.traffic_graph.neighbors:
                # 只保留子图内的邻居
                sub_neighbors[node_id] = [
                    n for n in self.traffic_graph.neighbors.get(node_id, [])
                    if n in all_node_ids
                ]
        
        # 构建子图
        subgraph = TrafficGraph(
            num_nodes=num_nodes,
            node_ids=all_node_ids,
            adjacency_matrix=sub_adj,
            adjacency_matrix_weighted=None,
            edge_index=np.array(np.where(sub_adj > 0)),
            node_positions=sub_positions if sub_positions else None,
            node_features=None,
            incoming_edges=None,
            outgoing_edges=None,
            neighbors=sub_neighbors if sub_neighbors else None,
            distance_matrix=None
        )
        
        return subgraph
    
    def visualize_graph(
        self,
        save_path: Optional[str] = None,
        show_weights: bool = False
    ):
        """
        可视化交通图
        
        Args:
            save_path: 保存路径
            show_weights: 是否显示边权重
        """
        if self.traffic_graph is None:
            raise ValueError("Traffic graph not built yet.")
        
        import matplotlib.pyplot as plt
        
        # 创建NetworkX图
        G = nx.Graph()
        
        # 添加节点
        for i, node_id in enumerate(self.traffic_graph.node_ids):
            if self.traffic_graph.node_positions:
                pos = self.traffic_graph.node_positions[node_id]
                G.add_node(node_id, pos=pos)
            else:
                G.add_node(node_id)
        
        # 添加边
        adj = self.traffic_graph.adjacency_matrix
        for i in range(self.traffic_graph.num_nodes):
            for j in range(i + 1, self.traffic_graph.num_nodes):
                if adj[i, j] > 0:
                    node1 = self.traffic_graph.node_ids[i]
                    node2 = self.traffic_graph.node_ids[j]
                    
                    if show_weights and self.traffic_graph.adjacency_matrix_weighted is not None:
                        weight = self.traffic_graph.adjacency_matrix_weighted[i, j]
                        G.add_edge(node1, node2, weight=weight)
                    else:
                        G.add_edge(node1, node2)
        
        # 绘制
        plt.figure(figsize=(10, 10))
        
        if self.traffic_graph.node_positions:
            pos = {node_id: self.traffic_graph.node_positions[node_id] 
                   for node_id in self.traffic_graph.node_ids}
        else:
            pos = nx.spring_layout(G)
        
        # 绘制节点
        nx.draw_networkx_nodes(G, pos, node_size=500, node_color='lightblue')
        
        # 绘制边
        if show_weights and self.traffic_graph.adjacency_matrix_weighted is not None:
            edges = G.edges(data=True)
            weights = [d['weight'] for (_, _, d) in edges]
            nx.draw_networkx_edges(G, pos, width=weights, edge_color='gray')
        else:
            nx.draw_networkx_edges(G, pos, edge_color='gray')
        
        # 绘制标签
        nx.draw_networkx_labels(G, pos, font_size=10)
        
        plt.axis('equal')
        plt.title('Traffic Graph Visualization')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()

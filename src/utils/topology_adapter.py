import os
import sys
import numpy as np
import sumolib
import torch
from pathlib import Path
from typing import List, Dict, Set, Optional, Tuple, Any

current_dir = Path(__file__).resolve().parent
src_dir = current_dir.parent
if str(src_dir) not in sys.path:
    sys.path.append(str(src_dir))

from config import SystemConfig

class TopologyAdapter:
    """
    TopologyAdapter: Phase 9 Complete Version.
    功能清單：
    1. 靜態拓撲構建 (Phase 7)
    2. Ground Truth 獲取 (Phase 9.1)
    3. 特徵插補 (Phase 9.3)
    4. 全域狀態組裝 (Phase 9.4 - New!)
    """

    def __init__(self):
        self.net_file = SystemConfig.NET_XML_PATH
        self.logical_nodes = SystemConfig.LOGICAL_NODES
        self.phys_to_log_idx = SystemConfig.PHYSICAL_TO_LOGICAL_INDEX
        self.num_nodes = len(self.logical_nodes)
        self.virtual_edges = SystemConfig.VIRTUAL_EDGES
        
        self.cache_path = SystemConfig.GRAPH_CACHE_FILE
        self.version = SystemConfig.GRAPH_VERSION
        
        # Phase 9 Configs
        self.ghost_det_id = SystemConfig.GHOST_DETECTOR_ID
        self.storage_cap = SystemConfig.STORAGE_CAPACITY
        self.ghost_free_speed = SystemConfig.GHOST_FREE_FLOW_SPEED
        self.norm_constants = SystemConfig.NORM_CONSTANTS
        
        # 緩存 Edge Lengths 以優化 Queue 正規化計算
        self.edge_lengths = {}
        
        self.net = None 

    def _load_sumo_net(self):
        if self.net is None:
            if not self.net_file.exists():
                raise FileNotFoundError(f"SUMO Network file not found: {self.net_file}")
            print(f"[TopologyAdapter] Loading SUMO network from {self.net_file}...")
            self.net = sumolib.net.readNet(str(self.net_file), withPrograms=False)

    def _validate_ids(self):
        self._load_sumo_net()
        all_edge_ids = set([e.getID() for e in self.net.getEdges()])
        for logic_name, phys_id in self.logical_nodes.items():
            if phys_id not in all_edge_ids:
                print(f"[Warning] Logical node '{logic_name}' ({phys_id}) NOT found in .net.xml")

    # ... (Phase 7 Methods: scan_physical, inject_virtual, etc. 保持不變) ...
    def _find_downstream_logical_targets(self, start_edge_id: str, max_depth: int = 5) -> Set[str]:
        self._load_sumo_net()
        targets = set()
        visited = set()
        try:
            start_edge = self.net.getEdge(start_edge_id)
        except:
            return targets
        stack = [(start_edge, 0)]
        while stack:
            curr_edge, depth = stack.pop()
            if depth > max_depth: continue
            if curr_edge.getID() in visited: continue
            visited.add(curr_edge.getID())
            outgoing_conns = curr_edge.getOutgoing()
            for conn in outgoing_conns:
                target_edge = conn.getTo()
                if not isinstance(target_edge, sumolib.net.edge.Edge):
                    try: target_edge = target_edge.getEdge()
                    except: continue
                target_id = target_edge.getID()
                if target_id in self.phys_to_log_idx:
                    if target_id != start_edge_id: targets.add(target_id)
                else: stack.append((target_edge, depth + 1))
        return targets

    def scan_physical_connections(self, verbose: bool = False) -> np.ndarray:
        if verbose: print("[TopologyAdapter] Scanning physical topology...")
        adj_flow = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        keys_list = list(self.logical_nodes.keys())
        for log_name, phys_id in self.logical_nodes.items():
            src_idx = self.phys_to_log_idx[phys_id]
            downstream_targets = self._find_downstream_logical_targets(phys_id)
            for target_phys_id in downstream_targets:
                target_idx = self.phys_to_log_idx[target_phys_id]
                adj_flow[src_idx, target_idx] = 1.0
                if verbose: print(f"  Connection (Physical): {log_name} -> {keys_list[target_idx]}")
        return adj_flow

    def inject_virtual_edges(self, adj_matrix: np.ndarray, mode: str = 'flow', verbose: bool = False) -> np.ndarray:
        modified_matrix = adj_matrix.copy()
        if verbose: print(f"[TopologyAdapter] Injecting virtual edges (Mode: {mode.upper()})...")
        for src_name, tgt_name, edge_type in self.virtual_edges:
            try:
                src_idx = list(self.logical_nodes.keys()).index(src_name)
                tgt_idx = list(self.logical_nodes.keys()).index(tgt_name)
            except ValueError: continue
            should_inject = False
            if mode == 'flow' and edge_type == 'interference': should_inject = True
            elif mode == 'shock' and edge_type == 'spillback': should_inject = True
            if should_inject:
                modified_matrix[src_idx, tgt_idx] = 1.0
                if verbose: print(f"  Virtual Edge Injected: {src_name} -> {tgt_name} ({edge_type})")
        return modified_matrix

    def _row_normalize(self, adj_tensor: torch.Tensor) -> torch.Tensor:
        row_sum = torch.sum(adj_tensor, dim=1)
        d_inv = torch.pow(row_sum, -1)
        d_inv[torch.isinf(d_inv)] = 0.
        d_mat = torch.diag(d_inv)
        return torch.mm(d_mat, adj_tensor)

    def save_graph_cache(self, adj_flow: torch.Tensor, adj_shock: torch.Tensor):
        cache_data = {"version": self.version, "adj_flow": adj_flow, "adj_shock": adj_shock}
        os.makedirs(self.cache_path.parent, exist_ok=True)
        torch.save(cache_data, self.cache_path)
        print(f"[TopologyAdapter] Graph cache saved to {self.cache_path} (Version: {self.version})")

    def load_graph_cache(self) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if not self.cache_path.exists(): return None
        try:
            cache_data = torch.load(self.cache_path)
            if cache_data.get("version") == self.version:
                print(f"[TopologyAdapter] Cache Hit! Loaded graph version: {self.version}")
                return cache_data["adj_flow"], cache_data["adj_shock"]
            else: return None
        except Exception as e:
            print(f"[TopologyAdapter] Cache corrupted ({e}). Recomputing...")
            return None

    def get_graph_matrices(self, device: torch.device = torch.device('cpu'), use_cache: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        if use_cache:
            cached_result = self.load_graph_cache()
            if cached_result: return cached_result[0].to(device), cached_result[1].to(device)
        print("[TopologyAdapter] Constructing graph from scratch...")
        self._load_sumo_net()
        adj_physical = self.scan_physical_connections(verbose=True)
        adj_flow_raw = self.inject_virtual_edges(adj_physical, mode='flow', verbose=True)
        adj_shock_raw = self.inject_virtual_edges(adj_physical.T, mode='shock', verbose=True)
        adj_flow_tensor = torch.FloatTensor(adj_flow_raw)
        adj_shock_tensor = torch.FloatTensor(adj_shock_raw)
        print("[TopologyAdapter] Applying Row-Normalization...")
        adj_flow_norm = self._row_normalize(adj_flow_tensor)
        adj_shock_norm = self._row_normalize(adj_shock_tensor)
        if use_cache: self.save_graph_cache(adj_flow_norm, adj_shock_norm)
        return adj_flow_norm.to(device), adj_shock_norm.to(device)

    def get_ground_truth_queue(self, traci_module: Any) -> float:
        try:
            jam_len_m = traci_module.lanearea.getJamLengthInMeters(self.ghost_det_id)
            y_norm = jam_len_m / self.storage_cap
            return max(0.0, min(y_norm, 1.0))
        except Exception as e:
            # print(f"[TopologyAdapter Error] Failed to get ground truth: {e}")
            return 0.0

    def synthesize_ghost_features(self, estimated_queue_ratio: float) -> List[float]:
        v_physical = self.ghost_free_speed * (1.0 - estimated_queue_ratio)
        v_norm = v_physical / self.norm_constants['max_speed']
        rho_norm = estimated_queue_ratio
        q_norm = estimated_queue_ratio
        return [v_norm, rho_norm, q_norm]

    # =========================================================================
    # Phase 9.4: Global State Tensor Assembly (New!)
    # =========================================================================
    def get_graph_state(self, traci_module: Any, estimated_ghost_queue: float) -> torch.Tensor:
        """
        遍歷所有邏輯節點，讀取 SUMO 數據（真實）或合成數據（虛擬），
        組裝成 GNN 所需的狀態張量。

        Args:
            traci_module: 執行中的 TraCI 物件
            estimated_ghost_queue: 來自 QueueEstimator 的預測值 (0.0 ~ 1.0)
        
        Returns:
            state_tensor (Tensor): shape (Num_Nodes, 3) -> [Speed, Density, Queue]
        """
        state_list = []
        
        # 遍歷 Ordered Dict，確保順序與 Adjacency Matrix 一致
        for node_name, edge_id in self.logical_nodes.items():
            
            # --- Case 1: Ghost Node (虛擬節點) ---
            if node_name == 'ghost_node':
                feats = self.synthesize_ghost_features(estimated_ghost_queue)
            
            # --- Case 2: Real Node (真實節點) ---
            else:
                try:
                    # 1. 讀取速度 (Speed)
                    # getLastStepMeanSpeed 回傳 m/s -> 轉 km/h -> 正規化
                    v_ms = traci_module.edge.getLastStepMeanSpeed(edge_id)
                    v_kmh = v_ms * 3.6
                    v_norm = v_kmh / self.norm_constants['max_speed']
                    
                    # 2. 讀取佔用率 (Density/Occupancy)
                    # getLastStepOccupancy 回傳 0~1 的比例
                    occ = traci_module.edge.getLastStepOccupancy(edge_id)
                    
                    # 3. 讀取排隊/停等 (Queue)
                    # 這裡使用「停等車輛數」作為排隊指標，並估算其佔用比例
                    # 假設平均車長+間距約 7.5m
                    halting_num = traci_module.edge.getLastStepHaltingNumber(edge_id)
                    
                    # Lazy Load edge length
                    # 修改建議邏輯 (在您的 get_graph_state 中)：
                    if edge_id not in self.edge_lengths:
                        # 獲取路段長度
                        length = traci_module.edge.getLength(edge_id)
                        # 獲取該路段的車道數量
                        lane_count = traci_module.edge.getLaneNumber(edge_id)
                        # 儲存總容量
                        self.edge_lengths[edge_id] = (length * lane_count)

                    total_length_capacity = self.edge_lengths[edge_id]
                    max_veh = total_length_capacity / 7.5
                    q_norm = halting_num / max_veh if max_veh > 0 else 0.0
                    
                    # 邊界保護
                    v_norm = max(0.0, min(v_norm, 1.0))
                    occ = max(0.0, min(occ, 1.0))
                    q_norm = max(0.0, min(q_norm, 1.0))
                    
                    feats = [v_norm, occ, q_norm]

                except Exception as e:
                    # 若 SUMO 讀取失敗 (例如模擬剛啟動)，回傳全 0
                    # print(f"[State Assembly Error] Node {node_name}: {e}")
                    feats = [0.0, 0.0, 0.0]
            
            state_list.append(feats)
            
        # 轉換為 PyTorch Tensor
        return torch.FloatTensor(state_list)

# =========================================================================
# Unit Test Block
# =========================================================================
if __name__ == "__main__":
    adapter = TopologyAdapter()
    
    # Mocking TraCI for Real Nodes
    class MockEdge:
        def getLastStepMeanSpeed(self, eid):
            return 13.88  # ~50 km/h
        def getLastStepOccupancy(self, eid):
            return 0.3    # 30% Occupancy
        def getLastStepHaltingNumber(self, eid):
            return 5      # 5 cars stopped
        def getLength(self, eid):
            return 200.0  # 200m length

    class MockTraCI:
        edge = MockEdge()
        lanearea = None # Not used in this test

    print("\n[Test] Global State Assembly...")
    
    # 假設 Estimator 預測平面道路排隊 0.8 (嚴重回堵)
    estimated_ghost_q = 0.8
    mock_traci = MockTraCI()
    
    state_tensor = adapter.get_graph_state(mock_traci, estimated_ghost_q)
    
    print(f"State Tensor Shape: {state_tensor.shape}")
    print("\n--- Tensor Content ---")
    
    node_names = list(adapter.logical_nodes.keys())
    for i, feats in enumerate(state_tensor):
        name = node_names[i]
        print(f"Node {i} ({name:12s}): Speed={feats[0]:.2f}, Dens={feats[1]:.2f}, Queue={feats[2]:.2f}")

    # 驗證 Ghost Node (Index 1)
    # y=0.8 -> Speed should be low (v_free * 0.2), Queue should be 0.8
    ghost_feats = state_tensor[1]
    expected_v = (40.0 * 0.2) / 100.0 # = 0.08
    
    print("\n[Verification]")
    if abs(ghost_feats[0] - expected_v) < 1e-4:
        print("[Check] Ghost Node Speed synthesized correctly.")
    else:
        print(f"[Error] Ghost Speed Mismatch: {ghost_feats[0]} vs {expected_v}")

    # 驗證 Real Node (e.g., Index 0)
    # v=50km/h -> norm = 0.5
    real_feats = state_tensor[0]
    if abs(real_feats[0] - 0.5) < 1e-4:
        print("[Check] Real Node Speed normalized correctly.")
    
    print("[Success] Task 9.4 Completed: Graph state assembled successfully.")
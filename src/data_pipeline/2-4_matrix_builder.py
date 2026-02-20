import os
import json
import logging
import torch
import pandas as pd
import numpy as np

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/matrix_builder.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class PhysicsMatrixBuilder:
    """
    P101-2 子任務 2.4: 物理感知鄰接矩陣建構
    建立雙向非對稱鄰接矩陣:
    1. A_flow: 順流矩陣 (車流方向)
    2. A_shock: 逆流矩陣 (震波/回堵方向)
    """

    def __init__(self, nodes_file='data/processed/graph/nodes.csv', output_dir='data/processed/graph'):
        self.nodes_file = nodes_file
        self.output_dir = output_dir
        
        # 節點類型定義 (與 2.3 保持一致)
        self.TYPE_MAINLINE = 0
        self.TYPE_RAMP = 1
        self.TYPE_GHOST = 2
        
        # 物理參數
        self.MAINLINE_CONNECT_DIST = 1500.0  # 主線連接閾值 (1.5km)

        os.makedirs(self.output_dir, exist_ok=True)

    def build(self):
        """
        執行矩陣建構流程
        """
        if not os.path.exists(self.nodes_file):
            logger.error(f"Nodes file not found: {self.nodes_file}")
            return

        logger.info(f"Loading nodes from {self.nodes_file}...")
        df = pd.read_csv(self.nodes_file)
        
        # 1. 索引映射 (Index Mapping)
        # 將 VDID 映射到 0 ~ N-1 的整數索引
        # 這對於 GNN 的矩陣運算至關重要
        node_to_idx = {vdid: i for i, vdid in enumerate(df['VDID'])}
        idx_to_node = {i: vdid for vdid, i in node_to_idx.items()}
        
        num_nodes = len(df)
        logger.info(f"Total nodes to process: {num_nodes}")

        # 2. 矩陣初始化 (Matrix Initialization)
        # 使用 PyTorch Tensor 建立全零矩陣
        adj_flow = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
        adj_shock = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)

        # 輔助函式: 取得索引
        def get_idx(vdid):
            return node_to_idx.get(vdid)

        # 3. 主線連接 (Mainline-Mainline)
        # 邏輯: 依照里程排序，相鄰且距離夠近的節點建立連接
        mainline_df = df[df['NodeType'] == self.TYPE_MAINLINE].sort_values('Mileage')
        mainline_nodes = mainline_df.to_dict('records') # 轉為 list of dict 以方便迭代

        for i in range(len(mainline_nodes) - 1):
            u_node = mainline_nodes[i]
            v_node = mainline_nodes[i+1]
            
            # 計算 UTM 歐幾里得距離
            dist = np.sqrt((u_node['x_utm'] - v_node['x_utm'])**2 + (u_node['y_utm'] - v_node['y_utm'])**2)
            
            # 南下方向: 里程小 (上游) -> 里程大 (下游)
            # 若距離小於閾值 (避免跨越太遠的斷層)
            if dist < self.MAINLINE_CONNECT_DIST:
                u_idx = get_idx(u_node['VDID'])
                v_idx = get_idx(v_node['VDID'])
                
                # A_flow: 上游 -> 下游 (車流預測)
                adj_flow[u_idx, v_idx] = 1.0
                
                # A_shock: 下游 -> 上游 (回堵預警)
                adj_shock[v_idx, u_idx] = 1.0
                
                logger.debug(f"Connected Mainline: {u_node['VDID']} -> {v_node['VDID']} (Dist: {dist:.1f}m)")

        # 4. 匝道匯入 (Ramp-Mainline)
        # 邏輯: 尋找每個入口匝道最近的下游主線節點
        ramps = df[df['NodeType'] == self.TYPE_RAMP]
        
        for _, ramp in ramps.iterrows():
            # 簡單過濾: 只處理入口匝道 (Input) 或無法判斷的 (預設視為 Input 以捕捉回堵)
            # 如果 VDID 包含 '-O-' (Output)，則流向相反 (Mainline -> Ramp)，這裡暫專注於入口控制
            if '-O-' in ramp['VDID']:
                continue 

            # 尋找最近的主線下游 (Mileage > Ramp Mileage)
            # 因為是南下，匯入後會往里程數增加的方向走
            downstream_candidates = mainline_df[mainline_df['Mileage'] > ramp['Mileage']]
            
            if not downstream_candidates.empty:
                # 取里程最接近的一個 (即匯流後的第一個主線偵測器)
                m_down = downstream_candidates.iloc[0]
                
                r_idx = get_idx(ramp['VDID'])
                m_idx = get_idx(m_down['VDID'])
                
                # A_flow: 匝道 -> 主線 (匯入車流)
                adj_flow[r_idx, m_idx] = 1.0
                
                # A_shock: 主線 -> 匝道 (主線塞車導致匝道難以匯入)
                adj_shock[m_idx, r_idx] = 1.0
                
                logger.info(f"Connected Ramp Merge: {ramp['VDID']} -> {m_down['VDID']}")

        # 5. 平面交互 (Surface-Ramp) [關鍵步驟]
        # 邏輯: 連接 Ghost Node 與其對應的匝道
        ghosts = df[df['NodeType'] == self.TYPE_GHOST]
        
        for _, ghost in ghosts.iterrows():
            # 尋找對應的匝道 (在 2.3 中我們將 Ghost 的 Mileage 設為與 Ramp 相同)
            # 這裡尋找里程極度接近且為 Ramp 類型的節點
            target_ramps = df[
                (df['NodeType'] == self.TYPE_RAMP) & 
                (np.abs(df['Mileage'] - ghost['Mileage']) < 0.05) &
                (df['VDID'].str.contains('-I-')) # 確保連到入口匝道
            ]
            
            if not target_ramps.empty:
                # 通常只有一個，取第一個
                ramp = target_ramps.iloc[0]
                
                s_idx = get_idx(ghost['VDID']) # Surface (Ghost)
                r_idx = get_idx(ramp['VDID'])  # Ramp
                
                # A_flow: 平面 -> 匝道 (外部需求注入)
                adj_flow[s_idx, r_idx] = 1.0
                
                # A_shock: 匝道 -> 平面 (關鍵! 匝道排隊導致平面回堵)
                adj_shock[r_idx, s_idx] = 1.0
                
                logger.info(f"Connected Ghost Interaction: {ghost['VDID']} <-> {ramp['VDID']}")
            else:
                logger.warning(f"Ghost node {ghost['VDID']} has no matching Input Ramp!")

        # 6. 存檔 (Saving)
        # 儲存索引映射表 (JSON)
        index_file = os.path.join(self.output_dir, 'node_indices.json')
        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump(node_to_idx, f, indent=2, ensure_ascii=False)
            
        # 儲存矩陣 (PyTorch Tensor)
        flow_file = os.path.join(self.output_dir, 'adj_flow.pt')
        shock_file = os.path.join(self.output_dir, 'adj_shock.pt')
        
        torch.save(adj_flow, flow_file)
        torch.save(adj_shock, shock_file)
        
        logger.info(f"Matrices saved to {self.output_dir}")
        logger.info(f"Shape: {adj_flow.shape}")
        
        # 驗證檢查
        self._verify_matrix(adj_flow, "Flow", num_nodes)
        self._verify_matrix(adj_shock, "Shock", num_nodes)

    def _verify_matrix(self, matrix, name, n):
        """
        簡單驗證矩陣是否過於稀疏或全零
        """
        edge_count = torch.sum(matrix).item()
        density = edge_count / (n * n)
        if edge_count == 0:
            logger.warning(f"Warning: {name} Matrix is empty (All Zeros)!")
        else:
            logger.info(f"{name} Matrix has {int(edge_count)} edges. Density: {density:.4f}")

if __name__ == "__main__":
    builder = PhysicsMatrixBuilder()
    builder.build()
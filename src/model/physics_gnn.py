import sys
import torch
import torch.nn as nn
import numpy as np
import gymnasium as gym
from pathlib import Path
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# 動態調整路徑以確保能 import config
current_dir = Path(__file__).resolve().parent
src_dir = current_dir.parent
if str(src_dir) not in sys.path:
    sys.path.append(str(src_dir))

from config import SystemConfig
from utils.topology_adapter import TopologyAdapter

class PhysicsGNNExtractor(BaseFeaturesExtractor):
    """
    [Subtask 8 & 11.4] Physics-Informed ST-GNN (SB3 Compatible Feature Extractor)
    
    將我們設計的雙向圖卷積與 GRU 封裝為 SB3 的特徵提取器。
    輸出一個展平的特徵向量 (Flat Feature Vector)，交由 SB3 內建的 MLP 產生 Action 與 Value。
    """
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 64):
        # 呼叫父類初始化
        super(PhysicsGNNExtractor, self).__init__(observation_space, features_dim)
        # 預期 Observation Shape: (Seq_Len, Num_Nodes, In_Features)
        # 但也容許沒有序列維度的情況 (Num_Nodes, In_Features)
        obs_shape = observation_space.shape
        if len(obs_shape) == 3:
            self.seq_len = int(obs_shape[0])
            self.num_nodes = int(obs_shape[1])
            self.in_features = int(obs_shape[2])
        elif len(obs_shape) == 2:
            # 將單步視為序列長度為 1
            self.seq_len = 1
            self.num_nodes = int(obs_shape[0])
            self.in_features = int(obs_shape[1])
        else:
            raise ValueError(f"Unsupported observation_space.shape: {obs_shape}")
        self.hidden_dim = 16
        
        # 1. 取得拓撲圖矩陣 (確保與環境一致)
        adapter = TopologyAdapter()
        adj_f, adj_s = adapter.get_graph_matrices()
        self.register_buffer('adj_flow', torch.FloatTensor(adj_f))
        self.register_buffer('adj_shock', torch.FloatTensor(adj_s))
        
        # 2. 時序特徵提取 (Temporal GRU)
        self.gru = nn.GRU(self.in_features, self.hidden_dim, batch_first=True)
        
        # 3. 雙流向分離卷積 (Split Graph Conv)
        self.W_down = nn.Parameter(torch.FloatTensor(self.hidden_dim, self.hidden_dim))
        self.W_up = nn.Parameter(torch.FloatTensor(self.hidden_dim, self.hidden_dim))
        nn.init.xavier_uniform_(self.W_down)
        nn.init.xavier_uniform_(self.W_up)
        
        # 4. 門控融合 (Gated Fusion)
        self.W_gate = nn.Parameter(torch.FloatTensor(self.hidden_dim * 2, self.hidden_dim))
        self.b_gate = nn.Parameter(torch.FloatTensor(self.hidden_dim))
        nn.init.xavier_uniform_(self.W_gate)
        nn.init.zeros_(self.b_gate)
        
        # 5. 特徵壓縮 (Projection to features_dim)
        flattened_size = self.num_nodes * self.hidden_dim
        self.projection = nn.Sequential(
            nn.Linear(flattened_size, features_dim),
            nn.ReLU()
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # 支援兩種輸入張量形狀：
        # (Batch, Seq_Len, Num_Nodes, In_Features) 或 (Batch, Num_Nodes, In_Features)
        if observations.dim() == 4:
            B, T, N, F = observations.size()
        elif observations.dim() == 3:
            B, N, F = observations.size()
            T = 1
            observations = observations.unsqueeze(1)  # -> (B, 1, N, F)
        else:
            raise ValueError(f"Unexpected observations tensor shape: {tuple(observations.shape)}")
        
        # --- 子任務 8.1 & 8.2: 4D 張量處理與 GRU ---
        x_reshaped = observations.view(B * N, T, F)
        gru_out, _ = self.gru(x_reshaped)
        h_t = gru_out[:, -1, :] # 取最後一個時間點的隱藏狀態
        h_t = h_t.view(B, N, self.hidden_dim)
        
        # --- 子任務 8.3: 雙向卷積 ---
        support_down = torch.matmul(h_t, self.W_down)
        z_flow = torch.relu(torch.matmul(self.adj_flow, support_down))
        
        support_up = torch.matmul(h_t, self.W_up)
        z_shock = torch.relu(torch.matmul(self.adj_shock, support_up))
        
        # --- 子任務 8.4: 門控融合 ---
        h_cat = torch.cat([z_flow, z_shock], dim=-1)
        gate = torch.sigmoid(torch.matmul(h_cat, self.W_gate) + self.b_gate)
        h_final = gate * z_flow + (1 - gate) * z_shock
        
        # --- 展平並映射到 SB3 要求的維度 ---
        h_flat = h_final.view(B, -1)
        features = self.projection(h_flat)
        
        return features
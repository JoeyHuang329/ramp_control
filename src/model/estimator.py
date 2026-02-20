import sys
import torch
import torch.nn as nn
from pathlib import Path

# 動態調整路徑以確保能 import config
current_dir = Path(__file__).resolve().parent
src_dir = current_dir.parent
if str(src_dir) not in sys.path:
    sys.path.append(str(src_dir))

from config import SystemConfig

class QueueEstimator(nn.Module):
    """
    [Subtask 9.2] Latent State Estimator (隱變量估測器)
    
    Purpose:
    基於可觀測的匝道特徵 (Flow, Occupancy, Traffic Light)，
    預測不可觀測的平面道路排隊長度 (Ghost Node Queue)。
    
    Physics:
    Queue(t) ~ Integral(In_Flow - Out_Flow)
    由於排隊是時間累積的過程，使用 GRU 捕捉 Temporal Dependency 是必要的。
    """

    def __init__(self, input_dim=3, hidden_dim=32, seq_len=12):
        """
        Args:
            input_dim (int): 輸入特徵維度 [ramp_flow, ramp_occupancy, tls_state]
            hidden_dim (int): GRU 隱藏層維度 (輕量級，建議 32)
            seq_len (int): 觀察的時間窗口長度 (window size)
        """
        super(QueueEstimator, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        
        # 1. Temporal Encoder (時序編碼器)
        # 負責從歷史序列中提取「累積趨勢」
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )
        
        # 2. Regression Head (回歸頭)
        # 負責將隱藏狀態映射到 [0, 1] 的排隊比例
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()  # 關鍵：強制輸出範圍在 0~1 之間 (Normalized Queue)
        )
        
        # 初始化權重
        self._init_weights()
        
        print(f"[QueueEstimator] Initialized. Input={input_dim}, Hidden={hidden_dim}")

    def _init_weights(self):
        """Xavier Initialization for better convergence"""
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (Tensor): (Batch, Seq_Len, Input_Dim)
                        匝道入口的歷史觀測數據。
        
        Returns:
            y_pred (Tensor): (Batch, 1)
                             預測的正規化排隊長度 [0.0, 1.0]。
        """
        # 1. GRU Forward
        # out: (Batch, Seq, Hidden)
        # h_n: (1, Batch, Hidden)
        out, _ = self.gru(x)
        
        # 2. 取最後一個時間步的隱藏狀態
        # 這代表了「累積到當前時刻」的交通狀態
        last_hidden = out[:, -1, :]  # (Batch, Hidden)
        
        # 3. MLP Regression
        y_pred = self.mlp(last_hidden)  # (Batch, 1)
        
        return y_pred

# =========================================================================
# Unit Test Block
# =========================================================================
if __name__ == "__main__":
    torch.manual_seed(42)
    
    # 設定參數
    BATCH_SIZE = 4
    SEQ_LEN = 12  # 過去 12 個時間步 (例如 1 分鐘)
    INPUT_DIM = 3 # [Flow, Occupancy, TLS]
    
    try:
        # 實例化模型
        estimator = QueueEstimator(input_dim=INPUT_DIM, seq_len=SEQ_LEN)
        
        # 模擬輸入數據 (正規化後的特徵)
        # 假設 Flow, Occ, TLS 都在 0~1 之間
        dummy_input = torch.rand(BATCH_SIZE, SEQ_LEN, INPUT_DIM)
        print(f"\n[Test] Input Shape: {dummy_input.shape}")
        
        # 執行推論
        estimated_queue = estimator(dummy_input)
        
        print(f"[Test] Output Shape: {estimated_queue.shape}")
        print(f"[Test] Predicted Values:\n{estimated_queue.detach().numpy()}")
        
        # 驗證輸出範圍 (Sigmoid 約束)
        assert (estimated_queue >= 0).all() and (estimated_queue <= 1).all()
        print("[Success] Output is strictly within [0, 1].")
        
        # 測試梯度流動 (確保模型可訓練)
        dummy_target = torch.rand(BATCH_SIZE, 1)
        criterion = nn.MSELoss()
        loss = criterion(estimated_queue, dummy_target)
        loss.backward()
        print(f"[Test] Backward pass successful. Loss: {loss.item():.6f}")
        
        print("[Success] Task 9.2 Completed: QueueEstimator is ready.")

    except Exception as e:
        print(f"[Error] {e}")
        import traceback
        traceback.print_exc()
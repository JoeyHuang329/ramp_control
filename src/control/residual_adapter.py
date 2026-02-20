import sys
import numpy as np
from pathlib import Path

# 動態調整路徑以確保能 import config
current_dir = Path(__file__).resolve().parent
src_dir = current_dir.parent
if str(src_dir) not in sys.path:
    sys.path.append(str(src_dir))

from config import SystemConfig

class ResidualAdapter:
    """
    [Subtask 10.2] Residual Action Space Adapter
    
    Purpose:
    將 RL Agent 的無維度動作 (normalized action, [-1, 1]) 
    轉換為具備物理意義的流率修正量 (Delta Rate, veh/hr)，
    並疊加在 Base Controller (ALINEA) 的輸出上。
    
    Formula:
    R_final = Clip(R_base + Beta * A_rl, R_min, R_max)
    """

    def __init__(self):
        params = SystemConfig.CONTROL_PARAMS
        
        self.beta = params.get("residual_scale", 300) # Scaling Factor
        self.r_min = params.get("min_rate", 240)
        self.r_max = params.get("max_rate", 1800)
        
        print(f"[ResidualAdapter] Initialized. Beta (Scale)={self.beta}, Range=[{self.r_min}, {self.r_max}]")

    def fuse_action(self, base_rate: float, rl_action: float) -> float:
        """
        融合 ALINEA 與 RL 的決策。
        
        Args:
            base_rate (float): ALINEA 計算出的建議流率 (veh/hr)
            rl_action (float): RL Agent 輸出的原始動作 (通常在 -1.0 ~ 1.0 之間)
            
        Returns:
            final_rate (float): 最終執行流率 (veh/hr)，已做物理邊界限制。
        """
        # 1. 計算修正量 (Delta)
        # 物理意義: RL 認為應該比 ALINEA 多放或少放多少車
        delta = rl_action * self.beta
        
        # 2. 疊加 (Superposition)
        raw_final_rate = base_rate + delta
        
        # 3. 物理邊界防護 (Clamping)
        # 這是最後一道防線，確保最終指令不會違反物理限制 (例如負流率)
        final_rate = max(self.r_min, min(raw_final_rate, self.r_max))
        
        # Debug / Explainability (Optional)
        # print(f"  [Fusion] Base: {base_rate:.0f} + RL: {delta:.0f} ({rl_action:.2f}*B) -> Final: {final_rate:.0f}")
        
        return final_rate

    def get_scale(self):
        return self.beta

# =========================================================================
# Unit Test Block
# =========================================================================
if __name__ == "__main__":
    adapter = ResidualAdapter()
    
    print("\n[Test] Action Fusion Scenarios...")
    
    # 測試情境 1: RL 決定「加速放行」 (Action = +1.0)
    # ALINEA 說 1000，RL 覺得不夠，要 +300
    base = 1000.0
    rl_act = 1.0
    final = adapter.fuse_action(base, rl_act)
    print(f"Case 1 (Boost): Base={base}, RL={rl_act} -> Final={final}")
    assert final == 1300.0
    
    # 測試情境 2: RL 決定「強力限流」 (Action = -1.0)
    # ALINEA 說 500，RL 覺得太危險，要 -300 -> 200?
    # 但 Min Rate 是 240，所以應該被夾在 240
    base = 500.0
    rl_act = -1.0
    final = adapter.fuse_action(base, rl_act)
    print(f"Case 2 (Clamp Min): Base={base}, RL={rl_act} -> Final={final}")
    assert final == 240.0 # Clamped to r_min
    
    # 測試情境 3: RL 決定「躺平」 (Action = 0.0)
    # 應該完全等於 ALINEA
    base = 1200.0
    rl_act = 0.0
    final = adapter.fuse_action(base, rl_act)
    print(f"Case 3 (Neutral): Base={base}, RL={rl_act} -> Final={final}")
    assert final == 1200.0

    print("[Success] Task 10.2 Completed: Residual fusion works with boundary protection.")
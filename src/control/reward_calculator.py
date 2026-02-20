import sys
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Optional

# 動態調整路徑以確保能 import config
current_dir = Path(__file__).resolve().parent
src_dir = current_dir.parent
if str(src_dir) not in sys.path:
    sys.path.append(str(src_dir))

from config import SystemConfig

class RewardCalculator:
    """
    [Subtask 11.1, 11.2 & 11.3] Advanced Reward Component 
    Includes Soft Constraints, Numerical Guard, and L2 Action Smoothing.
    """

    def __init__(self):
        params = SystemConfig.REWARD_PARAMS
        
        self.w_eff = params.get("w_eff", 1.0)
        self.w_safe = params.get("w_safe", 2.0)
        self.w_smooth = params.get("w_smooth", 0.1)
        
        self.alpha = params.get("alpha", 5.0)
        self.L_cap = params.get("L_cap", 250.0)
        self.L_safe = params.get("L_safe", 100.0)
        self.v_free = params.get("v_free", 100.0)
        self.max_penalty = params.get("max_penalty", 50.0) 

    def calculate(self, 
                  mainline_speed: float, 
                  ramp_queue: float, 
                  action: float, 
                  prev_action: Optional[float] = None) -> Tuple[float, Dict[str, float]]:
        
        # 1. 效率獎勵 (Efficiency): v_norm = v_measured / v_limit
        speed_ratio = np.clip(mainline_speed / self.v_free, 0.0, 1.0)
        rew_eff = self.w_eff * speed_ratio
        
        # 2. 安全懲罰 (Safety Barrier)
        excess_queue = max(0.0, ramp_queue - self.L_safe)
        denominator = max(1.0, self.L_cap - self.L_safe)
        x = np.clip(excess_queue / denominator, 0.0, 1.0)
        
        raw_rew_safe = -self.w_safe * (np.exp(self.alpha * x) - 1.0)
        rew_safe = float(np.clip(raw_rew_safe, -self.max_penalty, 0.0))
        
        # 3. 平滑度懲罰 (Smoothness - Subtask 11.3)
        # 採用 L2 範數 (Squared Difference)，對劇烈震盪給予二次方懲罰
        rew_smooth = 0.0
        if prev_action is not None:
            action_diff_sq = (action - prev_action) ** 2
            rew_smooth = -self.w_smooth * action_diff_sq
            
        total_reward = rew_eff + rew_safe + rew_smooth
        
        info_dict = {
            "reward_total": float(total_reward),
            "reward_efficiency": float(rew_eff),
            "reward_safety": float(rew_safe),
            "reward_smoothness": float(rew_smooth),
            "metric_excess_ratio": float(x)
        }
        
        return float(total_reward), info_dict

# =========================================================================
# Unit Test Block
# =========================================================================
if __name__ == "__main__":
    calculator = RewardCalculator()
    
    print("\n[Test] Soft Constraint & Numerical Guard Evaluation...")
    
    # 情境 1: 輕微排隊但仍在安全範圍內 (L_queue = 80m < L_safe = 100m)
    # 預期：reward_safety 必須嚴格等於 0
    tot1, info1 = calculator.calculate(mainline_speed=90.0, ramp_queue=80.0, action=0.1, prev_action=0.1)
    print(f"\nCase 1 (Safe Zone): Speed=90km/h, Queue=80m (L_safe=100m)")
    print(f"Total Reward: {tot1:.4f} | Safety Penalty: {info1['reward_safety']:.4f}")
    assert info1['reward_safety'] == 0.0, "Penalty must be 0 in safe zone!"
    
    # 情境 2: 跨越警戒線 (L_queue = 150m)
    # 預期：開始產生合理的指數懲罰
    tot2, info2 = calculator.calculate(mainline_speed=80.0, ramp_queue=150.0, action=0.1, prev_action=0.1)
    print(f"\nCase 2 (Warning Zone): Speed=80km/h, Queue=150m")
    print(f"Total Reward: {tot2:.4f} | Safety Penalty: {info2['reward_safety']:.4f}")
    
    # 情境 3: 極端死鎖 (L_queue = 300m > L_cap = 250m)
    # 預期：懲罰會被 clip 在 -50.0，保護神經網路
    tot3, info3 = calculator.calculate(mainline_speed=20.0, ramp_queue=300.0, action=0.1, prev_action=0.1)
    print(f"\nCase 3 (Gridlock Crash): Speed=20km/h, Queue=300m (Exceeds L_cap)")
    print(f"Total Reward: {tot3:.4f} | Safety Penalty: {info3['reward_safety']:.4f}")
    assert info3['reward_safety'] == -calculator.max_penalty, "Numerical Guard failed!"
    
    print("\n[Success] Subtask 11.2 Logic Verified.")
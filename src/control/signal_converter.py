import sys
import numpy as np
from pathlib import Path
from typing import Tuple

# 動態調整路徑以確保能 import config
current_dir = Path(__file__).resolve().parent
src_dir = current_dir.parent
if str(src_dir) not in sys.path:
    sys.path.append(str(src_dir))

from config import SystemConfig

class SignalConverter:
    """
    [Subtask 10.3] Cycle-to-Green Conversion Logic
    
    Purpose:
    將控制層計算出的目標流率 (Target Flow Rate, veh/hr) 
    轉換為執行層所需的綠燈秒數 (Green Duration, seconds)。
    
    Physics:
    假設匝道飽和流率為 S (Saturation Flow)，週期為 C (Cycle)。
    若要維持流率 r，則綠燈時間 g 應滿足比例關係：
    r / S = g / C
    => g = (r / S) * C
    """

    def __init__(self):
        params = SystemConfig.CONTROL_PARAMS
        
        self.cycle_length = params.get("cycle_length", 60)       # 週期 C (秒)
        self.saturation_flow = params.get("saturation_flow", 1800) # 飽和流率 S (veh/hr)
        self.min_green = params.get("min_green", 5)             # 最小綠燈 (秒)
        
        # 驗證參數合理性
        if self.saturation_flow <= 0:
            raise ValueError(f"[SignalConverter] Invalid saturation flow: {self.saturation_flow}")
        
        print(f"[SignalConverter] Initialized. Cycle={self.cycle_length}s, SatFlow={self.saturation_flow}v/h, MinGreen={self.min_green}s")

    def convert_to_signal_plan(self, target_rate: float) -> Tuple[float, float]:
        """
        計算號誌時制計畫。
        
        Args:
            target_rate (float): 目標流率 (veh/hr)，通常來自 ResidualAdapter 的輸出。
            
        Returns:
            green_time (float): 綠燈持續時間 (秒)
            red_time (float): 紅燈持續時間 (秒)
        """
        # 1. 計算理論綠燈時間 (Theoretical Green)
        # 公式: g = (r / S) * C
        # 物理意義: 綠燈佔週期的比例，應等於目標流率佔飽和流率的比例
        green_ratio = target_rate / self.saturation_flow
        raw_green = green_ratio * self.cycle_length
        
        # 2. 最小綠燈保護 (Minimum Green Constraint)
        # 避免出現 0.5秒 這種無法執行的綠燈，或是過短的綠燈導致駕駛反應不及
        green_time = max(self.min_green, raw_green)
        
        # 3. 最大綠燈限制 (Maximum Green Constraint)
        # 綠燈時間不可能超過週期長度
        green_time = min(green_time, self.cycle_length)
        
        # 4. 計算紅燈時間 (Red Time)
        # r = C - g
        red_time = self.cycle_length - green_time
        
        # 保持時間精度為小數點後 1 位 (SUMO 支援 float duration)
        return round(green_time, 1), round(red_time, 1)

# =========================================================================
# Unit Test Block
# =========================================================================
if __name__ == "__main__":
    converter = SignalConverter()
    
    print("\n[Test] Signal Conversion Scenarios...")
    
    # 測試情境 1: 全速放行 (Target = 1800)
    # 預期: 綠燈應佔滿整個週期 (60s)
    rate_max = 1800.0
    g1, r1 = converter.convert_to_signal_plan(rate_max)
    print(f"Case 1 (Max Flow): Rate={rate_max} -> Green={g1}s, Red={r1}s")
    assert g1 == 60.0 and r1 == 0.0
    
    # 測試情境 2: 半速放行 (Target = 900)
    # 預期: 綠燈應為週期的一半 (30s)
    rate_half = 900.0
    g2, r2 = converter.convert_to_signal_plan(rate_half)
    print(f"Case 2 (Half Flow): Rate={rate_half} -> Green={g2}s, Red={r2}s")
    assert g2 == 30.0
    
    # 測試情境 3: 極低流率 (Target = 100)
    # 理論計算: (100/1800)*60 = 3.33秒
    # 但 Min Green = 5秒，所以應該被 Clamp 到 5秒
    rate_low = 100.0
    g3, r3 = converter.convert_to_signal_plan(rate_low)
    print(f"Case 3 (Min Guard): Rate={rate_low} -> Green={g3}s, Red={r3}s (Expected 5.0)")
    assert g3 == 5.0
    
    # 測試情境 4: 稍微超過 Min Green (Target = 240)
    # 理論計算: (240/1800)*60 = 8秒
    rate_typical_min = 240.0
    g4, r4 = converter.convert_to_signal_plan(rate_typical_min)
    print(f"Case 4 (Typical Min): Rate={rate_typical_min} -> Green={g4}s, Red={r4}s")
    assert g4 == 8.0

    print("[Success] Task 10.3 Completed: Flow rates correctly translated to seconds.")
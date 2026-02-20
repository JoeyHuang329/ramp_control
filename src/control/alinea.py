import sys
import numpy as np
from pathlib import Path

# 動態調整路徑以確保能 import config
current_dir = Path(__file__).resolve().parent
src_dir = current_dir.parent
if str(src_dir) not in sys.path:
    sys.path.append(str(src_dir))

from config import SystemConfig

class AlineaController:
    """
    [Subtask 10.1] Robust ALINEA Controller (Local Feedback Loop)
    
    Formula:
        r(k) = r(k-1) + K_R * (O_opt - O_out(k))
    
    特性:
    1. 積分控制 (Integral Action): 能夠消除穩態誤差。
    2. 邊界防護 (Clamping): 確保輸出的流率在物理可行範圍內。
    3. 狀態記憶 (Stateful): 記住上一次的決策 r(k-1)。
    """

    def __init__(self):
        # 1. 讀取配置參數
        # 【修復】使用 getattr 安全讀取，若 config.py 尚未更新此屬性，則回退至空字典
        params = getattr(SystemConfig, "CONTROL_PARAMS", {})
        
        self.K_R = params.get("alinea_kr", 70.0)
        self.O_opt = params.get("target_occupancy", 18.0) # 單位: %
        self.r_min = params.get("min_rate", 240)          # veh/hr
        self.r_max = params.get("max_rate", 1800)         # veh/hr
        
        # 2. 初始化狀態
        # 預設從最大流率開始，讓系統先洩洪，直到偵測到擁塞才開始限流
        self.prev_rate = self.r_max
        
        print(f"[ALINEA] Initialized. Kr={self.K_R}, Target={self.O_opt}%, Range=[{self.r_min}, {self.r_max}]")

    def reset(self):
        """重置控制器狀態 (例如在每個 Episode 開始時呼叫)"""
        self.prev_rate = self.r_max
        # print("[ALINEA] Controller state reset.")

    def compute_rate(self, measured_occupancy_pct: float) -> float:
        """
        計算下一時刻的匝道放行率。
        
        Args:
            measured_occupancy_pct (float): 下游偵測器的佔用率 (單位: %，範圍 0~100)
            
        Returns:
            rate (float): 計算出的流率 (veh/hr)，已做 Clamping。
        """
        # 1. 核心公式計算
        # r(k) = r(k-1) + Kr * (O_opt - O_meas)
        # 物理意義: 
        #   若 O_meas > O_opt (太擠)，誤差項為負 -> 流率 r 減少 (緊縮)
        #   若 O_meas < O_opt (太空)，誤差項為正 -> 流率 r 增加 (放寬)
        
        delta = self.K_R * (self.O_opt - measured_occupancy_pct)
        raw_rate = self.prev_rate + delta
        
        # 2. 邊界防護 (Clamping)
        # 這是工業級控制最重要的部分，防止積分飽和 (Integral Windup) 導致數值失控
        clamped_rate = max(self.r_min, min(raw_rate, self.r_max))
        
        # 3. 更新狀態
        self.prev_rate = clamped_rate
        
        # Debug 資訊 (可選)
        # print(f"  [ALINEA] Occ: {measured_occupancy_pct:.1f}% -> Delta: {delta:.1f} -> Raw: {raw_rate:.1f} -> Final: {clamped_rate:.1f}")
        
        return clamped_rate

    def get_current_rate(self) -> float:
        """獲取當前記憶的流率"""
        return self.prev_rate

# =========================================================================
# Unit Test Block
# =========================================================================
if __name__ == "__main__":
    controller = AlineaController()
    
    print("\n[Test] Simulating Traffic Scenario...")
    
    # 測試情境 1: 嚴重擁塞 (Occupancy = 30% > Target 18%)
    # 預期: 流率應該下降
    print(f"--- Step 1: Congestion (Occ=30%) ---")
    current_occ = 30.0
    r1 = controller.compute_rate(current_occ)
    print(f"Rate: {r1:.2f} (Should be < 1800)")
    
    # 測試情境 2: 持續擁塞
    # 預期: 流率繼續下降
    print(f"--- Step 2: Still Congested (Occ=30%) ---")
    r2 = controller.compute_rate(current_occ)
    print(f"Rate: {r2:.2f} (Should be < {r1:.2f})")
    
    # 測試情境 3: 恢復順暢 (Occupancy = 10% < Target 18%)
    # 預期: 流率應該回升
    print(f"--- Step 3: Free Flow (Occ=10%) ---")
    current_occ = 10.0
    r3 = controller.compute_rate(current_occ)
    print(f"Rate: {r3:.2f} (Should be > {r2:.2f})")
    
    # 測試情境 4: 邊界測試 (極端順暢)
    # 預期: 流率不應超過 r_max (1800)
    print(f"--- Step 4: Empty Road (Occ=0%) for multiple steps ---")
    for _ in range(5):
        r_last = controller.compute_rate(0.0)
    
    print(f"Final Rate: {r_last:.2f}")
    if r_last == 1800:
        print("[Success] Clamping works correctly (Max Limit).")
    else:
        print(f"[Error] Clamping failed. Expected 1800, got {r_last}")

    # 驗證邏輯
    # Step 1 Delta: 70 * (18 - 30) = -840. Initial 1800. r1 = 960.
    # Step 2 Delta: -840. r2 = 960 - 840 = 120. Clamped to 240 (Min).
    
    print("\n[Verification Calculation]")
    print(f"Step 1 Expected: 1800 + 70*(18-30) = 960. Got: {r1}")
    
    expected_r2_raw = 960 + 70*(18-30) # 960 - 840 = 120
    expected_r2_clamped = max(240, 120) # 240
    print(f"Step 2 Expected: 240 (Min Clamped). Got: {r2}")
    
    assert r1 == 960
    assert r2 == 240
    print("[Success] Task 10.1 Completed: Robust ALINEA is ready.")
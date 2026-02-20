import os
import logging
import pandas as pd
import numpy as np

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/demand_inferrer.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class PhysicsDemandInferrer:
    """
    P101-2 子任務 3.3: 基於物理守恆的逆推演算法
    核心目標: 從觀測到的流量 (Flow) 與佔有率 (Occupancy) 逆推真實需求 (Demand/Arrival Rate)。
    解決問題: 當匝道嚴重塞車時，流量會下降，但真實需求其實極大。
    """

    def __init__(self, 
                 input_file='data/processed/features/ramp_smoothed.csv',
                 output_dir='data/processed/features'):
        self.input_file = input_file
        self.output_dir = output_dir
        
        # 物理參數設定
        self.BETA = 1.0  # 壅塞放大因子 (Congestion Multiplier)
        
        # 邊界修正閾值
        self.CRITICAL_OCCUPANCY = 0.8       # 嚴重回堵判定標準 (Occupancy > 0.8)
        self.LOW_FLOW_THRESHOLD_HR = 300    # 車流不動判定標準 (veh/hr)
        self.SATURATION_FLOW_LANE_HR = 1800 # 單車道飽和流率 (veh/hr/lane)
        self.LANE_COUNT = 2                 # 竹北匝道有兩個入口線圈 (WS-1, WS-21)

        os.makedirs(self.output_dir, exist_ok=True)

    def execute(self):
        """
        執行逆推流程
        """
        if not os.path.exists(self.input_file):
            logger.error(f"Input file not found: {self.input_file}")
            return

        logger.info(f"Loading smoothed ramp data from {self.input_file}...")
        df = pd.read_csv(self.input_file)
        
        if 'DataCollectTime' in df.columns:
            df['DataCollectTime'] = pd.to_datetime(df['DataCollectTime'])
            df.set_index('DataCollectTime', inplace=True)

        # 1. 單位轉換 (Unit Conversion)
        # 原始數據 Total_Flow 是 veh/min (因為是 1分鐘聚合數據)
        # 參數閾值是 veh/hr，需統一轉為 veh/min 進行計算
        low_flow_min = self.LOW_FLOW_THRESHOLD_HR / 60.0
        saturation_flow_total_min = (self.SATURATION_FLOW_LANE_HR * self.LANE_COUNT) / 60.0
        
        logger.info(f"Parameters (veh/min): Low_Flow < {low_flow_min}, Saturation = {saturation_flow_total_min}")

        # 2. 基礎逆推公式 (Base Formula)
        # d_raw(t) = q(t) * (1 + beta * O(t))
        # 物理意義: 佔有率越高，隱藏在背後的排隊需求越多
        logger.info(f"Applying inverse formula with Beta={self.BETA}...")
        
        df['Inferred_Demand'] = df['Total_Flow'] * (1.0 + self.BETA * df['Occupancy_Norm'])

        # 3. 邊界修正 (Corner Case Handling)
        # 場景: 極端壅塞 (Gridlock)。佔有率很高，但流量很低 (車子動不了)。
        # 此時基礎公式會算出很小的需求 (e.g., 2 * (1+0.9) = 3.8)，這是錯的。
        # 修正: 強制設為飽和流率，代表外面有無限多車想進來。
        
        mask_gridlock = (df['Occupancy_Norm'] > self.CRITICAL_OCCUPANCY) & \
                        (df['Total_Flow'] < low_flow_min)
        
        gridlock_count = mask_gridlock.sum()
        
        if gridlock_count > 0:
            logger.warning(f"Detected {gridlock_count} gridlock intervals. Applying saturation correction...")
            # 取 max 確保不會修低了
            df.loc[mask_gridlock, 'Inferred_Demand'] = df.loc[mask_gridlock, 'Inferred_Demand'].apply(
                lambda x: max(x, saturation_flow_total_min)
            )
        else:
            logger.info("No gridlock intervals detected (Occupancy > 0.8 & Flow < 300 veh/hr).")

        # 4. 存檔
        # 只保留關鍵欄位
        output_cols = ['Total_Flow', 'Avg_Occupancy', 'Occupancy_Norm', 'Inferred_Demand']
        output_path = os.path.join(self.output_dir, 'inferred_surface_demand.csv')
        df[output_cols].to_csv(output_path, index=True)
        
        logger.info(f"Inverse inference complete. Saved to {output_path}")
        
        # 統計資訊輸出
        self._print_analysis(df, gridlock_count)

    def _print_analysis(self, df, gridlock_count):
        """
        輸出需求分析報告
        """
        print("-" * 60)
        print(f"Demand Inference Summary")
        print("-" * 60)
        
        avg_flow = df['Total_Flow'].mean()
        avg_demand = df['Inferred_Demand'].mean()
        max_demand = df['Inferred_Demand'].max()
        
        print(f"Metrics (veh/min):")
        print(f"  Avg Observed Flow:   {avg_flow:.2f}")
        print(f"  Avg Inferred Demand: {avg_demand:.2f} (+{(avg_demand - avg_flow)/avg_flow*100:.1f}%)")
        print(f"  Max Inferred Demand: {max_demand:.2f}")
        print("-" * 60)
        print(f"Gridlock Events Detected: {gridlock_count}")
        print(f"  (Intervals where Occupancy > {self.CRITICAL_OCCUPANCY} & Flow < {self.LOW_FLOW_THRESHOLD_HR} veh/hr)")
        print("-" * 60)
        print("First 5 rows of result:")
        print(df[['Total_Flow', 'Occupancy_Norm', 'Inferred_Demand']].head())
        print("-" * 60)

if __name__ == "__main__":
    inferrer = PhysicsDemandInferrer()
    inferrer.execute()
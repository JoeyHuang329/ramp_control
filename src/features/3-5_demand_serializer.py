import os
import logging
import pandas as pd
import numpy as np

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/demand_serializer.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class DemandSerializer:
    """
    P101-2 子任務 3.5: 輸出格式化
    目標: 將連續的時間序列轉換為 SUMO 可讀的「標準日需求曲線」。
    操作: 
    1. 將多天數據按「分鐘索引 (0-1439)」進行聚合平均。
    2. 單位轉換: veh/min -> veh/hr。
    3. 輸出標準 CSV 格式。
    """

    def __init__(self, 
                 input_file='data/processed/features/final_demand_profile.csv',
                 output_file='data/processed/surface_demand.csv'):
        self.input_file = input_file
        self.output_file = output_file
        
        # 確保輸出目錄存在
        output_dir = os.path.dirname(self.output_file)
        os.makedirs(output_dir, exist_ok=True)

    def execute(self):
        """
        執行序列化流程
        """
        if not os.path.exists(self.input_file):
            logger.error(f"Input file not found: {self.input_file}")
            return

        logger.info(f"Loading final demand profile from {self.input_file}...")
        df = pd.read_csv(self.input_file)
        
        if 'DataCollectTime' in df.columns:
            df['DataCollectTime'] = pd.to_datetime(df['DataCollectTime'])
        
        # 1. 特徵工程: 提取分鐘索引 (Time_Minute)
        # 我們要計算一個「平均日」的需求，所以將所有日期的同一分鐘聚合
        logger.info("Aggregating multi-day data into a standard daily profile...")
        
        df['Hour'] = df['DataCollectTime'].dt.hour
        df['Minute'] = df['DataCollectTime'].dt.minute
        df['Time_Minute'] = df['Hour'] * 60 + df['Minute']

        # 2. 聚合計算 (Aggregation)
        # 計算每一分鐘的平均需求 (Mean Demand)
        # Final_Demand 單位是 veh/min
        daily_profile = df.groupby('Time_Minute')['Final_Demand'].mean().reset_index()

        # 3. 單位轉換 (Unit Conversion)
        # SUMO 通常使用 veh/hr 作為 Flow 輸入
        # Demand_VehHr = Demand_VehMin * 60
        daily_profile['Demand_VehHr'] = daily_profile['Final_Demand'] * 60.0

        # 4. 格式整理
        # 確保 0~1439 分鐘都存在 (補齊 24 小時)
        full_idx = pd.DataFrame({'Time_Minute': range(1440)})
        final_output = pd.merge(full_idx, daily_profile, on='Time_Minute', how='left')
        
        # 若有缺漏分鐘 (例如原始數據每天都缺 03:00)，用線性插值填補
        final_output['Demand_VehHr'] = final_output['Demand_VehHr'].interpolate(method='linear').fillna(0)
        
        # 只保留需要的欄位
        final_output = final_output[['Time_Minute', 'Demand_VehHr']]
        
        # 四捨五入至小數點後 2 位
        final_output['Demand_VehHr'] = final_output['Demand_VehHr'].round(2)

        # 5. 存檔
        final_output.to_csv(self.output_file, index=False)
        
        logger.info(f"Serialization complete. Saved to {self.output_file}")
        
        # 輸出統計資訊 (這對 SUMO 設定非常重要)
        self._print_stats(final_output)

    def _print_stats(self, df):
        """
        輸出交通工程關鍵指標
        """
        peak_demand = df['Demand_VehHr'].max()
        peak_minute = df.loc[df['Demand_VehHr'].idxmax(), 'Time_Minute']
        peak_hour_str = f"{int(peak_minute // 60):02d}:{int(peak_minute % 60):02d}"
        
        # ADT (Average Daily Traffic) 估算
        # Sum(veh/hr * (1/60) hr) -> Sum(veh/min)
        total_daily_volume = (df['Demand_VehHr'] / 60.0).sum()
        
        print("-" * 60)
        print("Standard Daily Demand Profile Summary")
        print("-" * 60)
        print(f"Data Source: Aggregated average of all input days")
        print(f"Output File: {self.output_file}")
        print("-" * 60)
        print(f"Key Traffic Metrics:")
        print(f"  Peak Demand:       {peak_demand:.2f} veh/hr")
        print(f"  Peak Time:         {peak_hour_str}")
        print(f"  Est. Daily Volume: {int(total_daily_volume)} veh/day")
        print("-" * 60)
        print("Comparison with Capacity:")
        # 假設雙車道匝道設計容量約為 3200-3600 veh/hr
        capacity_threshold = 3200 
        if peak_demand > capacity_threshold:
             print(f"  WARNING: Peak demand exceeds typical ramp capacity ({capacity_threshold}).")
             print("  Expect severe queuing in simulation.")
        else:
             print(f"  Peak demand is within typical ramp capacity ({capacity_threshold}).")
        print("-" * 60)
        print("First 5 rows (Midnight):")
        print(df.head())
        print("-" * 60)

if __name__ == "__main__":
    serializer = DemandSerializer()
    serializer.execute()
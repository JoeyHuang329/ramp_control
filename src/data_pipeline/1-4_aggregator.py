import os
import glob
import logging
import numpy as np
import pandas as pd
from tqdm import tqdm

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/aggregator.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class VDAggregator:
    """
    P101-2 子任務 1.4: 斷面粒度聚合 (修正版)
    負責將 Lane-Level 的資料聚合為 Station-Level (VD-Level)，
    並計算加權平均速度、重車比例等關鍵特徵。
    """

    def __init__(self, input_dir='data/processed/1-3_cleaned', output_dir='data/processed/1-4_aggregated'):
        self.input_dir = input_dir
        self.output_dir = output_dir
        
        # 確保輸出目錄存在
        os.makedirs(self.output_dir, exist_ok=True)

    def aggregate_all(self):
        """
        遍歷 cleaned 目錄下的所有 Parquet 檔案進行聚合
        """
        parquet_files = sorted(glob.glob(os.path.join(self.input_dir, "*.parquet")))
        
        if not parquet_files:
            logger.warning(f"No parquet files found in {self.input_dir}")
            return

        print(f"Professor: Found {len(parquet_files)} files to aggregate.")
        
        for file_path in tqdm(parquet_files, desc="Aggregating Data", unit="file"):
            try:
                self._aggregate_single_file(file_path)
            except Exception as e:
                # 捕捉例外並記錄 Stack Trace 以便除錯，但不中斷迴圈
                logger.error(f"Error aggregating {file_path}: {e}", exc_info=True)

    def _aggregate_single_file(self, file_path):
        """
        針對單一檔案執行聚合邏輯
        """
        filename = os.path.basename(file_path)
        
        # 讀取經過 cleaning 的資料
        df = pd.read_parquet(file_path)
        
        # 1. 資料過濾：只保留標記為 Valid 的數據
        df = df[df['is_valid'] == True].copy()
        
        if df.empty:
            logger.warning(f"File {filename} is empty after filtering invalid records.")
            return

        # 2. 準備中間變數 (Vectorized Operations)
        # 計算單一車道的總流量 (用於加權)
        df['Lane_Total_Vol'] = df['Vol_S'] + df['Vol_L'] + df['Vol_T']
        
        # 計算動量 (Momentum) = 速度 * 流量
        df['Momentum'] = df['Speed_Corrected'] * df['Lane_Total_Vol']

        # 3. 執行 GroupBy 聚合
        agg_rules = {
            'LinkID': 'first',              # LinkID 對於同一個 VD 應該是一樣的
            'Lane_Total_Vol': 'sum',        # 分母: 總流量
            'Momentum': 'sum',              # 分子: 速度*流量
            'Occupancy': 'mean',            # 佔有率: 直接平均 (Average Occupancy)
            'Speed_Corrected': 'mean',      # 備用: 若總流量為0時的自由流速度平均
            'Vol_S': 'sum',                 # 各車種流量加總
            'Vol_L': 'sum',
            'Vol_T': 'sum'
        }

        # [教授修正重點]
        # 移除 **，直接傳入字典 agg_rules
        # 當 as_index=False 時，Keys 會自動保留為欄位名稱
        grouped = df.groupby(['DataCollectTime', 'VDID'], as_index=False).agg(agg_rules)

        # 4. 計算衍生指標 (Derived Metrics)
        
        # 4.1 加權平均速度 (Weighted Average Speed)
        # V_station = Sum(Speed_i * Vol_i) / Sum(Vol_i)
        mask_zero_vol = grouped['Lane_Total_Vol'] == 0
        
        grouped['Speed_Station'] = 0.0
        # 正常情況
        grouped.loc[~mask_zero_vol, 'Speed_Station'] = (
            grouped.loc[~mask_zero_vol, 'Momentum'] / grouped.loc[~mask_zero_vol, 'Lane_Total_Vol']
        )
        # 例外處理 (Volume=0): 使用 Speed_Corrected (自由流速度) 的算術平均
        grouped.loc[mask_zero_vol, 'Speed_Station'] = grouped.loc[mask_zero_vol, 'Speed_Corrected']

        # 4.2 車種分流與重車比例 (Vehicle Composition)
        grouped['Vol_Truck'] = grouped['Vol_L'] + grouped['Vol_T']
        
        grouped['Ratio_Truck'] = 0.0
        grouped.loc[~mask_zero_vol, 'Ratio_Truck'] = (
            grouped.loc[~mask_zero_vol, 'Vol_Truck'] / grouped.loc[~mask_zero_vol, 'Lane_Total_Vol']
        )

        # 5. 整理最終欄位 (Schema Definition)
        final_df = grouped[[
            'DataCollectTime', 
            'VDID', 
            'LinkID',
            'Lane_Total_Vol',   # Q_station
            'Speed_Station',    # V_station
            'Occupancy',        # O_station
            'Ratio_Truck'       # Composition
        ]].rename(columns={
            'Lane_Total_Vol': 'Total_Flow',
            'Speed_Station': 'Avg_Speed',
            'Occupancy': 'Avg_Occupancy',
            'Ratio_Truck': 'Heavy_Ratio'
        })

        # 6. 存檔
        output_path = os.path.join(self.output_dir, filename)
        final_df.to_parquet(output_path, index=False, compression='snappy')

if __name__ == "__main__":
    aggregator = VDAggregator()
    aggregator.aggregate_all()
    print("Phase 1.4 Complete. Data aggregated to Station-Level.")
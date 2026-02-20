import os
import logging
import pandas as pd
import numpy as np

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/signal_processor.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class RampSignalProcessor:
    """
    P101-2 子任務 3.2: 訊號平滑化與正規化
    負責對原始匝道數據進行移動平均 (Rolling Mean) 以消除高頻噪聲，
    並將佔有率正規化至 0.0 ~ 1.0 範圍。
    """

    def __init__(self, 
                 input_file='data/processed/features/ramp_ground_truth.csv',
                 output_dir='data/processed/features'):
        self.input_file = input_file
        self.output_dir = output_dir
        
        # 參數設定
        self.ROLLING_WINDOW = 5  # 5分鐘滑動視窗 (交通工程常用參數)
        self.OCCUPANCY_SCALE = 100.0 # 原始資料是 0-100%
        
        os.makedirs(self.output_dir, exist_ok=True)

    def process(self):
        """
        執行訊號處理流程
        """
        if not os.path.exists(self.input_file):
            logger.error(f"Input file not found: {self.input_file}")
            return

        logger.info(f"Loading raw time-series from {self.input_file}...")
        df = pd.read_csv(self.input_file)
        
        # 確保時間索引正確
        if 'DataCollectTime' in df.columns:
            df['DataCollectTime'] = pd.to_datetime(df['DataCollectTime'])
            df.set_index('DataCollectTime', inplace=True)
        
        logger.info(f"Raw data shape: {df.shape}")

        # 1. 移動平均 (Signal Smoothing)
        # 使用 center=False (預設)，代表 t時刻的值是 (t-4) 到 t 的平均
        # 這會引入輕微的相位延遲 (Phase Lag)，但在 5分鐘視窗下可接受
        # min_periods=1 確保開頭數據不會變成 NaN
        logger.info(f"Applying {self.ROLLING_WINDOW}-minute rolling mean smoothing...")
        
        df_smooth = df.copy()
        target_cols = ['Total_Flow', 'Avg_Occupancy', 'Avg_Speed']
        
        for col in target_cols:
            if col in df.columns:
                df_smooth[col] = df[col].rolling(window=self.ROLLING_WINDOW, min_periods=1).mean()

        # 2. 佔有率正規化 (Occupancy Normalization)
        # 將 0-100% 映射到 0.0-1.0，這對 GNN 和數值計算較友善
        logger.info("Normalizing occupancy (0-100 -> 0-1.0)...")
        if 'Avg_Occupancy' in df_smooth.columns:
            df_smooth['Occupancy_Norm'] = df_smooth['Avg_Occupancy'] / self.OCCUPANCY_SCALE
            
            # 邊界限制 (Clip): 物理上不應超過 1.0，也不應小於 0.0
            df_smooth['Occupancy_Norm'] = df_smooth['Occupancy_Norm'].clip(0.0, 1.0)

        # 3. 存檔
        output_path = os.path.join(self.output_dir, 'ramp_smoothed.csv')
        df_smooth.to_csv(output_path, index=True)
        
        logger.info(f"Signal processing complete. Saved to {output_path}")
        
        # 統計資訊輸出
        self._print_stats(df, df_smooth)

    def _print_stats(self, df_raw, df_smooth):
        """
        輸出處理前後的統計比較，確認平滑效果
        """
        print("-" * 60)
        print(f"Data Processing Summary ({self.input_file} -> ramp_smoothed.csv)")
        print("-" * 60)
        
        # 比較 Flow 的標準差 (Standard Deviation)，平滑後應該要變小
        std_raw = df_raw['Total_Flow'].std()
        std_smooth = df_smooth['Total_Flow'].std()
        
        print(f"Flow Noise Reduction (Std Dev):")
        print(f"  Raw:    {std_raw:.4f}")
        print(f"  Smooth: {std_smooth:.4f}")
        print(f"  Change: {(std_smooth - std_raw) / std_raw * 100:.2f}% (Negative means noise reduced)")
        print("-" * 60)
        
        # 顯示前幾筆正規化後的數據
        print("First 5 rows of processed data:")
        print(df_smooth[['Total_Flow', 'Avg_Occupancy', 'Occupancy_Norm']].head())
        print("-" * 60)

if __name__ == "__main__":
    processor = RampSignalProcessor()
    processor.process()
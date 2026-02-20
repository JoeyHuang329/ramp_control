import os
import glob
import logging
import pandas as pd
import numpy as np

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/mainline_corrector.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class MainlineCorrelationCorrector:
    """
    P101-2 子任務 3.4: 主線相關性校正
    目標: 當匝道數據缺失時，利用主線流量 (Mainline Flow) 進行推估。
    公式: d(t) ~ 0.15 * Q_main(t + 15min)
    """

    def __init__(self, 
                 ramp_file='data/processed/features/inferred_surface_demand.csv',
                 nodes_file='data/processed/graph/nodes.csv',
                 traffic_dir='data/processed/1-5_final',
                 output_dir='data/processed/features'):
        self.ramp_file = ramp_file
        self.nodes_file = nodes_file
        self.traffic_dir = traffic_dir
        self.output_dir = output_dir
        
        # 校正參數
        self.TARGET_MILEAGE = 91.0
        self.TIME_SHIFT_MIN = 15      # 領先主線 15 分鐘
        self.FLOW_RATIO = 0.15        # 匝道約為主線流量的 15%
        
        os.makedirs(self.output_dir, exist_ok=True)

    def execute(self):
        """
        執行校正流程
        """
        if not os.path.exists(self.ramp_file) or not os.path.exists(self.nodes_file):
            logger.error("Required input files missing.")
            return

        # 1. 讀取匝道需求 (Ramp Demand)
        logger.info(f"Loading ramp demand from {self.ramp_file}...")
        df_ramp = pd.read_csv(self.ramp_file)
        if 'DataCollectTime' in df_ramp.columns:
            df_ramp['DataCollectTime'] = pd.to_datetime(df_ramp['DataCollectTime'])
            df_ramp.set_index('DataCollectTime', inplace=True)

        # 2. 鎖定主線偵測器 (Identify Mainline Proxy)
        mainline_vd = self._find_nearest_mainline()
        if not mainline_vd:
            logger.error("Could not find a suitable Mainline VD near 91K.")
            return

        # 3. 提取主線流量 (Extract Mainline Flow)
        df_main = self._load_mainline_flow(mainline_vd)
        if df_main.empty:
            logger.warning("Mainline data extraction failed. Skipping correction.")
            return

        # 4. 合併與校正 (Merge and Correct)
        df_final = self._apply_correction(df_ramp, df_main)

        # 5. 存檔
        output_path = os.path.join(self.output_dir, 'final_demand_profile.csv')
        df_final.to_csv(output_path, index=True)
        
        logger.info(f"Correction complete. Saved to {output_path}")
        self._print_summary(df_ramp, df_final)

    def _find_nearest_mainline(self):
        """
        在 nodes.csv 中尋找 91K 附近的主線偵測器
        """
        df_nodes = pd.read_csv(self.nodes_file)
        
        # 篩選主線 (NodeType=0) 且位於 91K 附近
        # 優先選擇稍微下游一點點的點 (因為我們要做 t+15 的預測，下游更能反映匯流後的結果)
        mask = (
            (df_nodes['NodeType'] == 0) & 
            (df_nodes['Direction'] == 'S') &
            (df_nodes['Mileage'] >= self.TARGET_MILEAGE) # 91K 之後
        )
        
        candidates = df_nodes[mask].sort_values('Mileage')
        
        if candidates.empty:
            # 如果下游找不到，找最近的上游
            logger.warning("No downstream mainline found. Searching upstream...")
            mask_up = (df_nodes['NodeType'] == 0) & (df_nodes['Direction'] == 'S')
            candidates = df_nodes[mask_up].iloc[(df_nodes[mask_up]['Mileage'] - self.TARGET_MILEAGE).abs().argsort()]

        if candidates.empty:
            return None
            
        target_vd = candidates.iloc[0]['VDID']
        target_mile = candidates.iloc[0]['Mileage']
        logger.info(f"Selected Mainline Proxy: {target_vd} at {target_mile}K")
        return target_vd

    def _load_mainline_flow(self, target_vd):
        """
        讀取主線流量時序
        """
        parquet_files = sorted(glob.glob(os.path.join(self.traffic_dir, "*.parquet")))
        df_list = []
        
        logger.info(f"Extracting Mainline Flow for {target_vd}...")
        for file in parquet_files:
            try:
                df = pd.read_parquet(file)
                df_reset = df.reset_index()
                
                # 篩選目標 VD
                target_data = df_reset[df_reset['VDID'] == target_vd].copy()
                
                if not target_data.empty:
                    target_data = target_data[['DataCollectTime', 'Total_Flow']]
                    df_list.append(target_data)
            except Exception:
                continue
                
        if not df_list:
            return pd.DataFrame()
            
        df_res = pd.concat(df_list, ignore_index=True)
        df_res['DataCollectTime'] = pd.to_datetime(df_res['DataCollectTime'])
        df_res.set_index('DataCollectTime', inplace=True)
        df_res.rename(columns={'Total_Flow': 'Mainline_Flow'}, inplace=True)
        
        # 確保時序連續
        full_idx = pd.date_range(start=df_res.index.min(), end=df_res.index.max(), freq='1min')
        df_res = df_res.reindex(full_idx).interpolate(method='linear')
        
        return df_res

    def _apply_correction(self, df_ramp, df_main):
        """
        應用校正公式：d(t) = 0.15 * Q_main(t + 15)
        """
        # 合併兩個 DataFrames
        df_merged = df_ramp.join(df_main, how='left')
        
        # 建立替代特徵 (Fallback Feature)
        # shift(-15) 代表將未來的數據 (t+15) 移到現在 (t)
        # 物理意義: 主線在 8:15 的流量，可以用來推測 8:00 的匝道需求
        df_merged['Mainline_Shifted'] = df_merged['Mainline_Flow'].shift(-self.TIME_SHIFT_MIN)
        
        # 計算推估值
        df_merged['Fallback_Demand'] = df_merged['Mainline_Shifted'] * self.FLOW_RATIO
        
        # 填補缺失值 (NaN) 或 極低值 (例如 < 1，這在白天是不合理的)
        # 這裡主要針對 NaN 進行修補
        df_merged['Final_Demand'] = df_merged['Inferred_Demand'].fillna(df_merged['Fallback_Demand'])
        
        # 若 Inferred_Demand 為 0 (可能是線圈斷訊但沒產生 NaN)，也嘗試用 Fallback 修正
        # 但需小心深夜時段是真的 0。這裡暫時只修補 NaN，保持保守策略。
        
        # 填充 shift 造成的尾部 NaN
        df_merged['Final_Demand'] = df_merged['Final_Demand'].ffill()
        
        return df_merged

    def _print_summary(self, df_old, df_new):
        """
        輸出校正統計
        """
        nan_before = df_old['Inferred_Demand'].isna().sum()
        nan_after = df_new['Final_Demand'].isna().sum()
        
        print("-" * 60)
        print("Mainline Correlation Correction Summary")
        print("-" * 60)
        print(f"Total Data Points: {len(df_new)}")
        print(f"Missing Values (NaN) Before: {nan_before}")
        print(f"Missing Values (NaN) After:  {nan_after}")
        print(f"Filled Count: {nan_before - nan_after}")
        print("-" * 60)
        
        # 檢查是否有用到 Fallback 的地方
        # 如果原始資料很完美，這裡可能看不到差異
        correlation = df_new['Final_Demand'].corr(df_new['Mainline_Shifted'])
        print(f"Correlation (Ramp Demand vs Shifted Mainline): {correlation:.4f}")
        print("-" * 60)
        print("First 5 rows of Final Demand:")
        print(df_new[['Inferred_Demand', 'Mainline_Flow', 'Fallback_Demand', 'Final_Demand']].head())
        print("-" * 60)

if __name__ == "__main__":
    corrector = MainlineCorrelationCorrector()
    corrector.execute()
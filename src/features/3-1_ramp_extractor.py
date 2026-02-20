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
        logging.FileHandler("logs/ramp_extractor.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class RampTimeSeriesExtractor:
    """
    P101-2 子任務 3.1: 目標偵測器鎖定與時序提取
    負責從全路網數據中，精確提取「竹北入口匝道」的流量與佔有率時序，
    並進行線性插補以修復數據斷裂。
    """

    def __init__(self, 
                 nodes_file='data/processed/graph/nodes.csv',
                 traffic_dir='data/processed/1-5_final',
                 output_dir='data/processed/features'):
        self.nodes_file = nodes_file
        self.traffic_dir = traffic_dir
        self.output_dir = output_dir
        
        # 鎖定目標參數
        self.TARGET_MILEAGE = 91.0
        self.SEARCH_TOLERANCE = 1.0  # 搜尋範圍 +/- 1km
        
        os.makedirs(self.output_dir, exist_ok=True)

    def execute(self):
        """
        執行提取流程
        """
        # 1. 鎖定目標 VDID (Target Identification)
        target_vds = self._identify_target_vds()
        if not target_vds:
            logger.error("No target ramp VDs found. Aborting.")
            return

        # 2. 提取原始時序 (Raw Data Extraction)
        df_raw = self._extract_time_series(target_vds)
        if df_raw.empty:
            logger.error("Extracted data is empty.")
            return

        # 3. 聚合多車道數據 (Aggregation)
        # 一個匝道可能有多個線圈 (例如 WS-1, WS-21)，需合併為單一物理實體
        df_agg = self._aggregate_ramp_lanes(df_raw)

        # 4. 缺值填補 (Gap Filling)
        df_clean = self._fill_missing_data(df_agg)

        # 5. 存檔
        output_path = os.path.join(self.output_dir, 'ramp_ground_truth.csv')
        df_clean.to_csv(output_path, index=True) # Index is DataCollectTime
        
        logger.info(f"Ramp extraction complete. Saved to {output_path}")
        logger.info(f"Time range: {df_clean.index.min()} to {df_clean.index.max()}")
        logger.info(f"Total valid minutes: {len(df_clean)}")
        
        # 顯示前幾筆數據
        print(df_clean.head())

    def _identify_target_vds(self):
        """
        從 nodes.csv 中篩選出竹北入口匝道的 VDID 列表
        """
        if not os.path.exists(self.nodes_file):
            logger.error(f"Nodes file missing: {self.nodes_file}")
            return []

        logger.info("Scanning nodes for Zhubei On-Ramp...")
        df_nodes = pd.read_csv(self.nodes_file)

        # 篩選邏輯:
        # 1. 里程在 91K 附近
        # 2. NodeType == 1 (Ramp)
        # 3. VDID 包含 'I' (Input/On-Ramp) 或排除 'O' (Output/Off-Ramp)
        # 4. Direction == 'S' (南下)
        
        mask = (
            (df_nodes['NodeType'] == 1) &
            (df_nodes['Direction'] == 'S') &
            (df_nodes['Mileage'] >= self.TARGET_MILEAGE - self.SEARCH_TOLERANCE) &
            (df_nodes['Mileage'] <= self.TARGET_MILEAGE + self.SEARCH_TOLERANCE) &
            (df_nodes['VDID'].str.contains('-I-')) # 關鍵: 必須是入口
        )
        
        candidates = df_nodes[mask]
        
        if candidates.empty:
            logger.warning("No exact matches with '-I-'. Relaxing search to all Ramps near 91K excluding '-O-'...")
            mask_relaxed = (
                (df_nodes['NodeType'] == 1) &
                (df_nodes['Direction'] == 'S') &
                (df_nodes['Mileage'] >= self.TARGET_MILEAGE - self.SEARCH_TOLERANCE) &
                (df_nodes['Mileage'] <= self.TARGET_MILEAGE + self.SEARCH_TOLERANCE) &
                (~df_nodes['VDID'].str.contains('-O-')) # 排除出口
            )
            candidates = df_nodes[mask_relaxed]

        target_vds = candidates['VDID'].tolist()
        logger.info(f"Identified {len(target_vds)} target VDs: {target_vds}")
        return target_vds

    def _extract_time_series(self, target_vds):
        """
        從 Parquet 檔案中撈取指定 VD 的數據
        """
        parquet_files = sorted(glob.glob(os.path.join(self.traffic_dir, "*.parquet")))
        if not parquet_files:
            logger.error(f"No traffic data found in {self.traffic_dir}")
            return pd.DataFrame()

        logger.info(f"Extracting data from {len(parquet_files)} parquet files...")
        
        df_list = []
        for file in parquet_files:
            try:
                # 讀取 Parquet (包含 MultiIndex)
                df = pd.read_parquet(file)
                
                # 重設索引以便篩選 VDID
                df_reset = df.reset_index()
                
                # 篩選出目標 VD
                df_target = df_reset[df_reset['VDID'].isin(target_vds)].copy()
                
                # 只保留需要的欄位
                # Total_Flow: 流量 (q_out)
                # Avg_Occupancy: 佔有率 (O_ramp)
                # Avg_Speed: 速度 (輔助參考)
                keep_cols = ['DataCollectTime', 'VDID', 'Total_Flow', 'Avg_Occupancy', 'Avg_Speed']
                df_list.append(df_target[keep_cols])
                
            except Exception as e:
                logger.error(f"Error reading {file}: {e}")
                continue

        if not df_list:
            return pd.DataFrame()

        return pd.concat(df_list, ignore_index=True)

    def _aggregate_ramp_lanes(self, df):
        """
        聚合多車道數據：
        - 流量 (Total_Flow): 加總
        - 佔有率 (Avg_Occupancy): 平均
        - 速度 (Avg_Speed): 加權平均 (以流量為權重)
        """
        logger.info("Aggregating multiple lanes/sensors into single ramp metrics...")
        
        # 確保時間格式正確
        df['DataCollectTime'] = pd.to_datetime(df['DataCollectTime'])
        
        # 定義聚合邏輯
        # Momentum 用於計算平均速度
        df['Momentum'] = df['Total_Flow'] * df['Avg_Speed']
        
        grouped = df.groupby('DataCollectTime').agg({
            'Total_Flow': 'sum',        # 兩個線圈的流量加起來才是總匝道流量
            'Avg_Occupancy': 'mean',    # 佔有率取平均
            'Momentum': 'sum'
        })
        
        # 還原平均速度
        # 避免除以零
        mask_nonzero = grouped['Total_Flow'] > 0
        grouped['Avg_Speed'] = 0.0
        grouped.loc[mask_nonzero, 'Avg_Speed'] = (
            grouped.loc[mask_nonzero, 'Momentum'] / grouped.loc[mask_nonzero, 'Total_Flow']
        )
        
        # 移除中間變數
        grouped.drop(columns=['Momentum'], inplace=True)
        
        return grouped

    def _fill_missing_data(self, df):
        """
        線性插補填補遺漏時間點
        """
        # 建立完整的時間索引 (每分鐘一筆)
        start_time = df.index.min()
        end_time = df.index.max()
        
        full_idx = pd.date_range(start=start_time, end=end_time, freq='1min')
        
        # Reindex: 這會產生 NaN
        df_reindexed = df.reindex(full_idx)
        
        # 計算插補前的缺失數
        missing_before = df_reindexed['Total_Flow'].isna().sum()
        
        # 線性插值
        df_filled = df_reindexed.interpolate(method='linear')
        
        # 對於頭尾可能的 NaN，使用 ffill/bfill
        df_filled = df_filled.ffill().bfill()
        
        missing_after = df_filled['Total_Flow'].isna().sum()
        logger.info(f"Gap filling: {missing_before} missing points filled. Remaining NaNs: {missing_after}")
        
        # 命名索引
        df_filled.index.name = 'DataCollectTime'
        
        return df_filled

if __name__ == "__main__":
    extractor = RampTimeSeriesExtractor()
    extractor.execute()
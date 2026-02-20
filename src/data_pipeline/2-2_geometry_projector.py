import os
import logging
import pandas as pd
import numpy as np
from pyproj import Transformer

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/geometry_projector.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class GeometryProjector:
    """
    P101-2 子任務 2.2: 座標投影與幾何校正
    將 WGS84 經緯度轉換為 UTM Zone 51N (EPSG:32651) 平面座標 (單位: 公尺)。
    """

    def __init__(self, input_file='data/processed/graph/nodes.csv', output_dir='data/processed/graph'):
        self.input_file = input_file
        self.output_dir = output_dir
        
        # 座標系統定義
        self.SRC_CRS = "EPSG:4326"   # WGS84 經緯度
        self.TGT_CRS = "EPSG:32651"  # WGS84 / UTM zone 51N (Taiwan)

        # 建立轉換器 (always_xy=True 代表輸入順序為 Longitude, Latitude)
        self.transformer = Transformer.from_crs(self.SRC_CRS, self.TGT_CRS, always_xy=True)

    def process(self):
        """
        執行投影轉換與幾何校正
        """
        if not os.path.exists(self.input_file):
            logger.error(f"Input file not found: {self.input_file}")
            logger.error("Please run Subtask 2.1 (Graph Builder) first.")
            return

        logger.info(f"Loading nodes from {self.input_file}...")
        df = pd.read_csv(self.input_file)

        # 1. 執行投影轉換 (Projection)
        # 輸入: Lon, Lat -> 輸出: x_utm, y_utm
        logger.info(f"Projecting coordinates from {self.SRC_CRS} to {self.TGT_CRS}...")
        
        # 使用 apply 進行向量化轉換
        # 注意: transformer.transform(lon, lat)
        df['x_utm'], df['y_utm'] = self.transformer.transform(df['Lon'].values, df['Lat'].values)

        # 2. 物理檢核 (Geometry Sanity Check)
        # 我們計算相鄰節點的距離，並與里程數差值進行比較
        # 這可以幫助我們發現座標異常的節點
        self._verify_geometry(df)

        # 3. 存檔
        output_path = self.input_file # 直接覆蓋或存新檔，這裡選擇覆蓋以保持單一 source of truth
        df.to_csv(output_path, index=False)
        
        logger.info(f"Successfully projected {len(df)} nodes.")
        logger.info(f"Updated node attributes saved to {output_path}")
        
        # 顯示前幾筆結果
        print(df[['VDID', 'Mileage', 'x_utm', 'y_utm']].head())

    def _verify_geometry(self, df):
        """
        計算主線節點間的歐幾里得距離，驗證投影準確性。
        """
        # 簡單篩選主線節點 (假設 VDID 中包含 '-M-' 或不包含 'I'/'O' 的為類似主線)
        # 這裡為了通用性，我們只按里程排序後計算相鄰點距離
        df_sorted = df.sort_values('Mileage').copy()
        
        # 計算相鄰節點的 UTM 距離 (Euclidean Distance)
        # sqrt((x2-x1)^2 + (y2-y1)^2)
        diff_x = df_sorted['x_utm'].diff()
        diff_y = df_sorted['y_utm'].diff()
        df_sorted['dist_utm'] = np.sqrt(diff_x**2 + diff_y**2)
        
        # 計算相鄰節點的里程差 (Mileage Difference)
        # 1 Mile = 1000 meters (在台灣國道標示中 83K -> 84K)
        df_sorted['dist_mile'] = df_sorted['Mileage'].diff() * 1000.0
        
        # 計算誤差率
        # 注意：匝道節點的里程數可能跟主線一樣，導致 dist_mile=0 但 dist_utm > 0 (這是正常的)
        # 所以我們只檢查 dist_mile > 0.1 (大於100公尺) 的路段
        mask = df_sorted['dist_mile'] > 100
        
        if mask.any():
            check_df = df_sorted[mask]
            # Ratio = UTM距離 / 里程差
            # 國道通常比較直，這個比值應該接近 1.0 (0.9 ~ 1.1)
            # 如果比值很小 (例如 0.5)，代表道路極度彎曲或里程標記有跳躍
            ratios = check_df['dist_utm'] / check_df['dist_mile']
            
            avg_ratio = ratios.mean()
            logger.info(f"Geometry Check: Average UTM/Mileage Ratio = {avg_ratio:.4f}")
            
            if avg_ratio < 0.8 or avg_ratio > 1.2:
                logger.warning("Geometry Check Warning: The ratio between UTM distance and Mileage is unusual.")
                logger.warning("This might be due to winding roads or mixed Mainline/Ramp nodes.")
            else:
                logger.info("Geometry Check Passed: Projected distances align well with physical mileages.")

if __name__ == "__main__":
    projector = GeometryProjector()
    projector.process()
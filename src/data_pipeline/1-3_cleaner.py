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
        logging.FileHandler("logs/cleaner.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class VDCleaner:
    """
    P101-2 子任務 1.3: 異常值標記與物理過濾
    負責為原始數據建立 'Validity Mask' 並進行物理校正 (Physics-based Correction)。
    """

    def __init__(self, input_dir='data/processed/1-2_parsed', output_dir='data/processed/1-3_cleaned'):
        self.input_dir = input_dir
        self.output_dir = output_dir
        
        # 物理參數設定
        self.FREE_FLOW_SPEED = 100.0  # [km/h] 國道自由流速度預設值
        
        os.makedirs(self.output_dir, exist_ok=True)

    def clean_all(self):
        """
        遍歷 processed 目錄下的所有 Parquet 檔案進行清洗
        """
        parquet_files = sorted(glob.glob(os.path.join(self.input_dir, "*.parquet")))
        
        if not parquet_files:
            logger.warning(f"No parquet files found in {self.input_dir}")
            return

        print(f"Professor: Found {len(parquet_files)} files to clean. Applying physics rules...")
        
        for file_path in tqdm(parquet_files, desc="Cleaning Data", unit="file"):
            try:
                self._clean_single_file(file_path)
            except Exception as e:
                logger.error(f"Error cleaning {file_path}: {e}")

    def _clean_single_file(self, file_path):
        """
        針對單一檔案執行 4 大物理規則清洗
        """
        filename = os.path.basename(file_path)
        # 讀取數據
        df = pd.read_parquet(file_path)
        
        # 0. 前置處理：確保數值型別正確，並計算總流量
        # XML 解析出來的 Status 可能是字串，需轉為 int
        df['Status'] = pd.to_numeric(df['Status'], errors='coerce').fillna(-1).astype(int)
        
        # 計算該車道的總流量 (Total Volume)
        # 這是判斷 Rule C & D 的基礎
        df['Volume'] = df['Vol_S'] + df['Vol_L'] + df['Vol_T']

        # 初始化 Validity Mask
        df['is_valid'] = True

        # ==========================================
        # 規則 A (設備故障): Status != 0 -> Invalid
        # ==========================================
        # 常見代碼: 0=正常, 3=設備故障, 4=通訊中斷
        mask_status = (df['Status'] != 0)
        df.loc[mask_status, 'is_valid'] = False
        
        # ==========================================
        # 規則 B (通訊異常): Speed/Vol == -99 -> Invalid
        # ==========================================
        mask_comm_error = (df['Speed'] == -99) | (df['Occupancy'] == -99)
        df.loc[mask_comm_error, 'is_valid'] = False

        # ==========================================
        # 規則 C (物理矛盾 - 幽靈車): Vol == 0 但 Occ > 0
        # ==========================================
        # 物理意義：沒有車通過，線圈卻被佔用？
        # 可能原因：1. 車輛拋錨在線圈上 (極少見) 2. 線圈偵測飄移 (常見雜訊)
        # 處置：強制校正 Occupancy 為 0 (比起直接丟棄，校正能保留更多數據)
        mask_ghost = (df['Volume'] == 0) & (df['Occupancy'] > 0)
        
        # 記錄被校正的筆數 (可選)
        # n_ghost = mask_ghost.sum()
        
        # 執行校正
        df.loc[mask_ghost, 'Occupancy'] = 0.0
        
        # 若不想校正而是標記為無效，則使用：
        # df.loc[mask_ghost, 'is_valid'] = False

        # ==========================================
        # 規則 D (物理矛盾 - 靜止誤判): Vol == 0 且 Speed == 0
        # ==========================================
        # 物理意義：GNN 看到 Speed=0 會以為是「嚴重塞車(Gridlock)」。
        # 但如果 Volume 也是 0，其實是「凌晨沒車 (Free Flow)」。
        # 處置：新增 Speed_Corrected，填補自由流速度。
        
        mask_free_flow = (df['Volume'] == 0) & (df['Speed'] == 0)
        
        # 複製原始速度作為基底
        df['Speed_Corrected'] = df['Speed'].copy()
        
        # 填補自由流速度 (例如 100 km/h)
        # 這樣 GNN 看到這筆資料時，會知道這條路是順暢的
        df.loc[mask_free_flow, 'Speed_Corrected'] = self.FREE_FLOW_SPEED
        
        # 對於其他情況，若 Speed 被標記為無效 (-99)，為了避免 GNN 讀到 -99，
        # 我們也可以在這裡做簡單的填補 (例如填 0 或 上一筆)，
        # 但 P101-2 階段 3 會有更高級的插值，這裡先不動，或者暫時填 0 避免報錯。
        # 這裡我們只處理 Rule D 的特定的 0 -> 100 轉換。

        # ==========================================
        # 存檔
        # ==========================================
        # 輸出到 cleaned 資料夾，不覆蓋原始檔
        output_path = os.path.join(self.output_dir, filename)
        
        # 使用 Snappy 壓縮存檔
        df.to_parquet(output_path, index=False, compression='snappy')

if __name__ == "__main__":
    cleaner = VDCleaner()
    cleaner.clean_all()
    print("Phase 1.3 Complete. Data cleaned and validity masks applied.")
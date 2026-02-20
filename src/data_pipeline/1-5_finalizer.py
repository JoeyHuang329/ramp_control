import os
import glob
import logging
import pandas as pd
from tqdm import tqdm

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/finalizer.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class Phase1Finalizer:
    """
    P101-2 子任務 1.5: 時間對齊與資料儲存
    這是第一階段的「封裝」步驟。
    目標：確保所有產出檔案具備統一的 MultiIndex 結構，並以高效的 Parquet 格式儲存。
    """

    def __init__(self, input_dir='data/processed/1-4_aggregated', output_dir='data/processed/1-5_final'):
        self.input_dir = input_dir
        self.output_dir = output_dir
        
        # 確保輸出目錄存在
        os.makedirs(self.output_dir, exist_ok=True)

    def finalize_all(self):
        """
        遍歷 aggregated 目錄下的所有 Parquet 檔案進行最終封裝
        """
        parquet_files = sorted(glob.glob(os.path.join(self.input_dir, "*.parquet")))
        
        if not parquet_files:
            logger.warning(f"No parquet files found in {self.input_dir}. Did you run Phase 1.4?")
            return

        print(f"   Professor: Found {len(parquet_files)} aggregated files. Finalizing Phase 1 outputs...")
        
        for file_path in tqdm(parquet_files, desc="Finalizing Data", unit="file"):
            try:
                self._finalize_single_file(file_path)
            except Exception as e:
                logger.error(f"Error finalizing {file_path}: {e}")

    def _finalize_single_file(self, file_path):
        """
        執行時間對齊驗證、建立 MultiIndex 與 最終存檔
        """
        filename = os.path.basename(file_path)
        # 預期檔名: VD_202511XX.parquet -> 目標: vd_cleaned_202511XX.parquet
        #
        output_filename = filename.replace("VD_", "vd_cleaned_").lower()
        
        # 1. 讀取聚合後的資料
        df = pd.read_parquet(file_path)
        
        # 2. 時間正規化驗證 (Time Normalization Check)
        # 雖然 Parser 階段做過了，但為了嚴謹，這裡再次確保所有秒數歸零
        #
        if not pd.api.types.is_datetime64_any_dtype(df['DataCollectTime']):
             df['DataCollectTime'] = pd.to_datetime(df['DataCollectTime'])
        
        # Floor to minute (無條件捨去至分鐘)
        df['DataCollectTime'] = df['DataCollectTime'].dt.floor('min')

        # 3. 建立 MultiIndex (Indexing)
        # 設定 [DataCollectTime, VDID] 為雙重索引
        # 這讓資料在物理上以「時間塊」的方式排列，大幅加速 GNN 的 Batch 讀取
        #
        df.set_index(['DataCollectTime', 'VDID'], inplace=True)
        
        # 4. 排序索引 (Sort Index)
        # 這是效能關鍵：Parquet 的 Row Group 會依照 Index 排序
        # 這樣我們讀取 "08:00~08:05" 的資料時，硬碟讀取頭不用跳來跳去
        df.sort_index(inplace=True)

        # 5. 最終儲存 (Serialization)
        output_path = os.path.join(self.output_dir, output_filename)
        
        # engine='pyarrow', compression='snappy', index=True (保留 MultiIndex)
        # 注意：雖然 Parquet 原生不完全支援 MultiIndex，但 Pandas/PyArrow 會用 metadata 記錄它
        # 讀取時 pd.read_parquet() 會自動還原 Index
        df.to_parquet(output_path, engine='pyarrow', compression='snappy', index=True)
        
        # logger.info(f"Finalized {output_filename} with shape {df.shape}")

if __name__ == "__main__":
    finalizer = Phase1Finalizer()
    finalizer.finalize_all()
    print("   Phase 1 ALL TASKS Complete.")
    print("   Output Directory: data/processed/final/")
    print("   Format: MultiIndex [DataCollectTime, VDID], Parquet (Snappy)")
import os
import glob
import logging
import gzip
import pandas as pd
from lxml import etree
from tqdm import tqdm

# 0. 確保 log 目錄存在
os.makedirs("logs", exist_ok=True)

# 1. 建立 Log Handlers
# Error Handler: 只記錄 ERROR 以上的訊息
error_handler = logging.FileHandler("logs/error.log")
error_handler.setLevel(logging.ERROR)
error_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

# Info Handler: 記錄所有流程訊息
file_handler = logging.FileHandler("logs/parser.log")
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

# Stream Handler: 輸出到終端機
stream_handler = logging.StreamHandler()
stream_handler.setLevel(logging.INFO)
stream_handler.setFormatter(logging.Formatter('%(message)s'))

# 2. 設定 Root Logger
logging.basicConfig(
    level=logging.INFO,
    handlers=[error_handler, file_handler, stream_handler]
)

logger = logging.getLogger(__name__)

class VDStreamParser:
    """
    P101-2 第一階段實作：XML 串流解析與清洗
    將原始的 VDLive XML (巢狀) 轉換為 扁平化的 Parquet 格式。
    """

    def __init__(self, raw_dir='data/raw', output_dir='data/processed/1-2_parsed'):
        self.raw_dir = raw_dir
        self.output_dir = output_dir
        
        # P105 Namespace 定義
        self.ns = {'ns': 'http://traffic.transportdata.tw/standard/traffic/schema/'}
        
        os.makedirs(self.output_dir, exist_ok=True)

    def parse_all_dates(self):
        """
        主流程：遍歷所有日期資料夾，按日進行批次處理
        """
        # 搜尋 raw 目錄下的所有日期資料夾 (e.g., 20251101)
        date_folders = sorted(glob.glob(os.path.join(self.raw_dir, "*")))
        date_folders = [d for d in date_folders if os.path.isdir(d)]

        if not date_folders:
            logger.warning(f"No date directories found in {self.raw_dir}. Did you run the crawler?")
            return

        print(f"Professor: Found {len(date_folders)} date directories to process.")

        # 外層進度條：日期
        date_pbar = tqdm(date_folders, desc="Processing Dates", unit="day")
        
        for date_folder in date_pbar:
            date_str = os.path.basename(date_folder)
            date_pbar.set_postfix(current_date=date_str)
            
            # 執行該日期的處理
            self._process_single_date(date_folder, date_str)

    def _process_single_date(self, date_folder, date_str):
        """
        處理單一日期資料夾內的所有 XML 檔案，並聚合為一個 Parquet
        """
        xml_files = sorted(glob.glob(os.path.join(date_folder, "*.xml.gz")))
        
        if not xml_files:
            return

        daily_records = []
        
        # 內層進度條：該日期的檔案
        file_pbar = tqdm(xml_files, desc=f"  Parsing {date_str}", unit="file", leave=False)

        for xml_file in file_pbar:
            try:
                # 解析單一檔案
                records = self._parse_single_file(xml_file)
                daily_records.extend(records)
            except Exception as e:
                # 這裡只記錄嚴重錯誤，iterparse 內部的 xml 錯誤已被處理
                logger.error(f"Critical error in file {xml_file}: {e}")
                continue

        # 如果該天有資料，存成 Parquet
        if daily_records:
            self._save_to_parquet(daily_records, date_str)
        else:
            logger.warning(f"No valid records found for date {date_str}")

    def _parse_single_file(self, filepath):
        """
        P101-2 子任務 1.1: 高效串流解析器實作
        使用 iterparse 讀取並釋放記憶體
        """
        records = []
        f = None
        
        try:
            # 顯式處理 gzip 開啟
            if filepath.endswith('.gz'):
                f = gzip.open(filepath, 'rb')
            else:
                f = open(filepath, 'rb')

            # [修正點]：直接將 recover=True 傳給 iterparse，不使用 parser 參數
            # lxml 的 iterparse 會根據此參數自動建立容錯 parser
            context = etree.iterparse(
                f, 
                events=('end',), 
                tag=f"{{{self.ns['ns']}}}VDLive", 
                recover=True  # 啟用容錯模式，自動修復損壞的 XML
            )

            for event, elem in context:
                try:
                    # P101-2 子任務 1.2: 巢狀結構扁平化
                    flattened = self._flatten_vd_element(elem)
                    records.extend(flattened)
                except Exception as e:
                    logger.error(f"Error parsing element in {filepath}: {e}")
                finally:
                    # 關鍵：釋放記憶體
                    elem.clear()
                    while elem.getprevious() is not None:
                        del elem.getparent()[0]
            
            del context

        except etree.XMLSyntaxError as e:
            # P101-2 子任務 1.1: 例外處理 (Truncated file)
            # 因為開啟了 recover=True，大部分錯誤會被忽略，這裡捕捉的是無法恢復的嚴重錯誤
            logger.error(f"Corrupted XML file (skipped): {filepath} - {e}")
        except Exception as e:
            logger.error(f"Unexpected error parsing {filepath}: {e}")
        finally:
            if f:
                f.close()

        return records

    def _flatten_vd_element(self, vd_elem):
        """
        P101-2 子任務 1.2: 將巢狀 XML 展平為原子級資料 (List of Dicts)
        """
        records = []
        
        # Level 1: VD 基本資訊
        vdid = vd_elem.findtext('ns:VDID', default=None, namespaces=self.ns)
        status = vd_elem.findtext('ns:Status', default=None, namespaces=self.ns)
        collect_time = vd_elem.findtext('ns:DataCollectTime', default=None, namespaces=self.ns)

        # 遍歷 LinkFlows -> LinkFlow
        link_flows = vd_elem.find('ns:LinkFlows', self.ns)
        if link_flows is None:
            return []

        for link_flow in link_flows.findall('ns:LinkFlow', self.ns):
            # Level 2: Link ID
            link_id = link_flow.findtext('ns:LinkID', default=None, namespaces=self.ns)

            # 遍歷 Lanes
            lanes = link_flow.find('ns:Lanes', self.ns)
            if lanes is None:
                continue

            for lane in lanes.findall('ns:Lane', self.ns):
                # Level 3: Lane Info
                lane_id = lane.findtext('ns:LaneID', default=None, namespaces=self.ns)
                speed_text = lane.findtext('ns:Speed', default='-99', namespaces=self.ns)
                occupancy_text = lane.findtext('ns:Occupancy', default='-99', namespaces=self.ns)
                
                try:
                    speed = float(speed_text)
                    occupancy = float(occupancy_text)
                except ValueError:
                    speed, occupancy = -99.0, -99.0

                # Level 4: Vehicle Aggregation (物理聚合)
                vol_s, vol_l, vol_t = 0, 0, 0

                vehicles = lane.find('ns:Vehicles', self.ns)
                if vehicles is not None:
                    for vehicle in vehicles.findall('ns:Vehicle', self.ns):
                        v_type = vehicle.findtext('ns:VehicleType', default='', namespaces=self.ns)
                        vol_text = vehicle.findtext('ns:Volume', default='0', namespaces=self.ns)
                        try:
                            vol = int(vol_text)
                        except ValueError:
                            vol = 0

                        # 提取 Vol_S, Vol_L, Vol_T
                        if v_type == 'S':
                            vol_s += vol
                        elif v_type == 'L':
                            vol_l += vol
                        elif v_type == 'T':
                            vol_t += vol

                # 建構單筆紀錄
                records.append({
                    'VDID': vdid,
                    'DataCollectTime': collect_time,
                    'Status': status,
                    'LinkID': link_id,
                    'LaneID': lane_id,
                    'Speed': speed,
                    'Occupancy': occupancy,
                    'Vol_S': vol_s,
                    'Vol_L': vol_l,
                    'Vol_T': vol_t
                })
        
        return records

    def _save_to_parquet(self, records, date_str):
        """
        P101-2 子任務 1.5: 儲存格式與時間對齊
        """
        if not records:
            return

        df = pd.DataFrame(records)

        # 時間正規化: 無條件捨去至分鐘
        try:
            df['DataCollectTime'] = pd.to_datetime(df['DataCollectTime'], errors='coerce')
            df['DataCollectTime'] = df['DataCollectTime'].dt.floor('min')
        except Exception as e:
            logger.warning(f"Time parsing warning for date {date_str}: {e}")

        # 數值型別轉換
        numeric_cols = ['Speed', 'Occupancy', 'Vol_S', 'Vol_L', 'Vol_T']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        # 輸出路徑
        output_file = os.path.join(self.output_dir, f"VD_{date_str}.parquet")
        
        # 存檔
        try:
            df.to_parquet(output_file, index=False, compression='snappy')
        except Exception as e:
            logger.error(f"Failed to save parquet {output_file}: {e}")

if __name__ == "__main__":
    parser = VDStreamParser(
        raw_dir='data/raw',          
        output_dir='data/processed/1-2_parsered'  
    )
    
    print("Starting Phase 1: Streaming XML Parsing...")
    parser.parse_all_dates()
    print("Phase 1 Complete. Data is now flattened and physics-ready.")
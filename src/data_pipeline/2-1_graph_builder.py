import os
import re
import logging
import pandas as pd
from lxml import etree

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/graph_builder.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class StaticGraphBuilder:
    """
    P101-2 第二階段實作：靜態路網映射與拓撲篩選
    負責解析靜態 VD 資料 (VD.xml)，並建立圖神經網路的節點集合 V。
    """

    def __init__(self, raw_static_file='data/raw/VD_0000.xml', output_dir='data/processed/graph'):
        self.raw_static_file = raw_static_file
        self.output_dir = output_dir
        
        # P105 Namespace 定義 [cite: 1956-1958]
        self.ns = {'ns': 'http://traffic.transportdata.tw/standard/traffic/schema/'}
        
        # 篩選條件設定 [cite: 98-100]
        self.TARGET_ROAD_ID = "000010"    # 國道一號
        self.TARGET_DIR = "S"             # 南下
        self.TARGET_VD_TYPES = ['1', '2'] # 1:線圈, 2:微波
        
        # 里程範圍 (竹北交流道周邊: 湖口 83K ~ 新竹科園 95K) [cite: 103]
        self.MILE_START = 83.0
        self.MILE_END = 95.0

        os.makedirs(self.output_dir, exist_ok=True)

    def build_nodes(self):
        """
        執行子任務 2.1: 解析、過濾並產出 nodes.csv
        """
        if not os.path.exists(self.raw_static_file):
            logger.error(f"Static VD file not found: {self.raw_static_file}")
            logger.error("Please ensure Subtask 2.0 (Crawler) has been executed successfully.")
            return

        logger.info(f"Parsing static nodes from {self.raw_static_file}...")
        
        # 1. 解析 XML DOM [cite: 96]
        try:
            tree = etree.parse(self.raw_static_file)
            root = tree.getroot()
        except Exception as e:
            logger.error(f"Failed to parse XML: {e}")
            return

        nodes_data = []
        
        # 遍歷所有 VD 標籤
        # P105 結構: VDList -> VDs -> VD [cite: 1966-1967]
        vds_node = root.find('ns:VDs', self.ns)
        if vds_node is None:
            logger.error("No <VDs> tag found in XML. Check P105 schema definition.")
            return

        for vd_elem in vds_node.findall('ns:VD', self.ns):
            # 提取基礎屬性 (Level 1)
            vdid = vd_elem.findtext('ns:VDID', default='', namespaces=self.ns)
            road_id = vd_elem.findtext('ns:RoadID', default='', namespaces=self.ns)
            vd_type = vd_elem.findtext('ns:VDType', default='', namespaces=self.ns)
            location_mile_str = vd_elem.findtext('ns:LocationMile', default='0K+000', namespaces=self.ns)
            
            # 座標提取 (用於子任務 2.2 投影) [cite: 1986-1987]
            lon = vd_elem.findtext('ns:PositionLon', default='0.0', namespaces=self.ns)
            lat = vd_elem.findtext('ns:PositionLat', default='0.0', namespaces=self.ns)

            # 方向提取 (RoadDirection)
            # P105 範例顯示 RoadDirection 位於 DetectionLinks -> DetectionLink 下 [cite: 1977, 2007]
            road_dir = self._extract_direction(vd_elem)

            # 2. 邏輯篩選 (Filter Logic) [cite: 97-100]
            if road_id != self.TARGET_ROAD_ID:
                continue
            
            # 必須是南下 "S"
            if road_dir != self.TARGET_DIR:
                continue
            
            # 必須是線圈或微波
            if vd_type not in self.TARGET_VD_TYPES:
                continue

            # 3. 里程正規化 (Mileage Normalization) [cite: 102]
            mileage = self._parse_mileage(location_mile_str)
            if mileage < 0:
                continue
            
            # 4. 範圍鎖定 (Range Lock) [cite: 103]
            if self.MILE_START <= mileage <= self.MILE_END:
                nodes_data.append({
                    'VDID': vdid,
                    'RoadID': road_id,
                    'Direction': road_dir,
                    'VDType': vd_type,
                    'LocationMile_Str': location_mile_str,
                    'Mileage': mileage,
                    'Lon': float(lon),
                    'Lat': float(lat)
                })

        # 轉為 DataFrame
        df_nodes = pd.DataFrame(nodes_data)
        
        if df_nodes.empty:
            logger.warning("No nodes matched the filter criteria! Check RoadID/Direction settings or XML content.")
            return

        # 5. 物理檢核與排序 
        # 南下 (Southbound): 里程數應該由小到大 (83K -> 95K)
        # 依照里程排序確保拓撲順序正確
        df_nodes.sort_values(by='Mileage', ascending=True, inplace=True)
        
        # 重設索引
        df_nodes.reset_index(drop=True, inplace=True)

        # 6. 存檔
        output_path = os.path.join(self.output_dir, "nodes.csv")
        df_nodes.to_csv(output_path, index=False)
        
        logger.info(f"Successfully extracted {len(df_nodes)} nodes.")
        logger.info(f"Saved node attributes to {output_path}")
        
        # 顯示前幾筆資料供檢查
        print(df_nodes[['VDID', 'Mileage', 'Lon', 'Lat']].head())

    def _extract_direction(self, vd_elem):
        """
        從 DetectionLinks 中提取 RoadDirection
        P105 顯示 RoadDirection 包在 DetectionLink 裡面 [cite: 1973-1977]
        """
        detection_links = vd_elem.find('ns:DetectionLinks', self.ns)
        if detection_links is not None:
            # 只要有一個 Link 是 S，我們就認定這個 VD 服務南下車流
            for link in detection_links.findall('ns:DetectionLink', self.ns):
                direction = link.findtext('ns:RoadDirection', default='', namespaces=self.ns)
                if direction:
                    return direction
        return ""

    def _parse_mileage(self, mile_str):
        """
        將 "83K+500" 格式轉換為浮點數 83.5
        [cite: 102]
        """
        try:
            # 使用 Regex 提取 K 前後的數字
            match = re.match(r"(\d+)K\+(\d+)", mile_str)
            if match:
                k_val = float(match.group(1))
                m_val = float(match.group(2))
                return k_val + (m_val / 1000.0)
            else:
                # 處理例外格式 (如只有 "83K")
                match_simple = re.match(r"(\d+)K", mile_str)
                if match_simple:
                    return float(match_simple.group(1))
                return -1.0
        except Exception:
            return -1.0

if __name__ == "__main__":
    builder = StaticGraphBuilder()
    builder.build_nodes()
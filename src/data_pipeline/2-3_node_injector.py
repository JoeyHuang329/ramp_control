import os
import logging
import pandas as pd
import numpy as np
from lxml import etree

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/node_injector.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class NodeInjector:
    """
    P101-2 子任務 2.3: 異質節點識別與虛擬節點注入
    1. 補全 DetectionType (主線/匝道識別)。
    2. 識別竹北關鍵匝道。
    3. 注入 Ghost Intersection 節點以模擬平面道路交互。
    """

    def __init__(self, 
                 nodes_file='data/processed/graph/nodes.csv', 
                 raw_xml_file='data/raw/VD_0000.xml'):
        self.nodes_file = nodes_file
        self.raw_xml_file = raw_xml_file
        
        # P105 Namespace 定義
        self.ns = {'ns': 'http://traffic.transportdata.tw/standard/traffic/schema/'}
        
        # 節點類型定義 (對應 P101-2)
        self.TYPE_MAINLINE = 0
        self.TYPE_RAMP = 1
        self.TYPE_GHOST = 2
        
        # 關鍵匝道參數 (竹北交流道南下入口)
        self.TARGET_RAMP_MILEAGE = 91.0
        self.RAMP_SEARCH_TOLERANCE = 1.0 # 搜尋範圍 +/- 1km
        self.GHOST_OFFSET_DIST = 250.0   # 虛擬路口上游平移距離 (公尺)

    def process(self):
        """
        執行節點類型標記與幽靈節點注入
        """
        if not os.path.exists(self.nodes_file) or not os.path.exists(self.raw_xml_file):
            logger.error("Input files missing. Check Subtask 2.0 (Raw XML) and 2.2 (Projected Nodes).")
            return

        logger.info(f"Loading nodes from {self.nodes_file}...")
        df_nodes = pd.read_csv(self.nodes_file)

        # 1. 類型標記 (Node Typing)
        # 由於 2.1 階段沒有提取 DetectionType，這裡需要回查 XML
        vd_type_map = self._build_detection_type_map()
        
        logger.info("Mapping DetectionType to Node Types...")
        # 預設為 -1 (未知)
        df_nodes['NodeType'] = -1
        
        # 應用映射邏輯
        # P105: DetectionType 1=主線, 2=匝道
        # P101-2: Map to 0 (Mainline), 1 (Ramp)
        for idx, row in df_nodes.iterrows():
            vdid = row['VDID']
            det_type = vd_type_map.get(vdid)
            
            if det_type == '1': # Mainline
                df_nodes.at[idx, 'NodeType'] = self.TYPE_MAINLINE
            elif det_type == '2': # Ramp
                df_nodes.at[idx, 'NodeType'] = self.TYPE_RAMP
            else:
                # 其他類型 (如 3:路段中, 4:路口) 視情況處理，這裡暫歸類為 Ramp 或忽略
                # 為了安全，若在主線里程範圍內但非主線，暫設為 Ramp
                df_nodes.at[idx, 'NodeType'] = self.TYPE_RAMP

        # 2. 鎖定竹北匝道 (Target Ramp Identification)
        target_ramp = self._find_target_ramp(df_nodes)
        if target_ramp is None:
            logger.error("Failed to identify Zhubei Ramp. Ghost node injection aborted.")
            return

        logger.info(f"Identified Target Ramp: {target_ramp['VDID']} at {target_ramp['Mileage']}K")

        # 3. 虛擬節點注入 (Ghost Node Injection)
        ghost_node = self._create_ghost_node(target_ramp, df_nodes)
        
        # 將 Ghost Node 加入 DataFrame
        # 使用 pd.concat 替代 append (pandas 新版規範)
        df_ghost = pd.DataFrame([ghost_node])
        df_final = pd.concat([df_nodes, df_ghost], ignore_index=True)
        
        # 重新排序: 為了保持整潔，可以按里程排序，但 Ghost 的里程跟 Ramp 一樣
        # 我們希望 Ghost 在 Ramp 附近
        df_final.sort_values(by=['Mileage', 'NodeType'], inplace=True)
        
        # 4. 存檔
        df_final.to_csv(self.nodes_file, index=False)
        logger.info(f"Ghost node injected. Total nodes: {len(df_final)}")
        logger.info(f"Updated graph nodes saved to {self.nodes_file}")
        
        # 驗證輸出
        print(df_final[df_final['NodeType'] >= 1][['VDID', 'NodeType', 'Mileage', 'x_utm', 'y_utm']])

    def _build_detection_type_map(self):
        """
        解析 XML 建立 VDID -> DetectionType 的映射表
        """
        logger.info(f"Parsing {self.raw_xml_file} for DetectionType...")
        try:
            tree = etree.parse(self.raw_xml_file)
            root = tree.getroot()
            
            type_map = {}
            # 查找所有 VD 節點
            for vd in root.findall('.//ns:VD', self.ns):
                vdid = vd.findtext('ns:VDID', default='', namespaces=self.ns)
                dtype = vd.findtext('ns:DetectionType', default='', namespaces=self.ns)
                if vdid and dtype:
                    type_map[vdid] = dtype
            return type_map
        except Exception as e:
            logger.error(f"XML Parsing Error: {e}")
            return {}

    def _find_target_ramp(self, df):
        """
        尋找竹北入口匝道
        條件: Mileage ~ 91.0, NodeType = 1 (Ramp), 且 VDID 包含 'I' (Input) 或 'Loop'
        """
        # 篩選候選者
        candidates = df[
            (df['NodeType'] == self.TYPE_RAMP) & 
            (df['Mileage'] >= self.TARGET_RAMP_MILEAGE - self.RAMP_SEARCH_TOLERANCE) &
            (df['Mileage'] <= self.TARGET_RAMP_MILEAGE + self.RAMP_SEARCH_TOLERANCE)
        ].copy()

        if candidates.empty:
            return None

        # 優先尋找 VDID 包含 '-I-' (Input) 的節點
        input_ramps = candidates[candidates['VDID'].str.contains('-I-')]
        
        if not input_ramps.empty:
            # 取最接近 91.0K 的那個
            # idxmin() 找出差距最小的索引
            idx = (input_ramps['Mileage'] - self.TARGET_RAMP_MILEAGE).abs().idxmin()
            return input_ramps.loc[idx]
        
        # 若找不到明確的 '-I-'，則取任何最接近 91K 的 Ramp
        idx = (candidates['Mileage'] - self.TARGET_RAMP_MILEAGE).abs().idxmin()
        return candidates.loc[idx]

    def _create_ghost_node(self, ramp_node, all_nodes):
        """
        計算並生成幽靈節點資料
        幾何邏輯: 找到最近的主線上游節點，計算向量，往反方向(或平面路口方向)推移
        """
        ramp_x = ramp_node['x_utm']
        ramp_y = ramp_node['y_utm']
        
        # 尋找最近的主線上游節點 (Mileage < Ramp Mileage)
        # 用於計算 "流向向量"
        upstream_candidates = all_nodes[
            (all_nodes['NodeType'] == self.TYPE_MAINLINE) & 
            (all_nodes['Mileage'] < ramp_node['Mileage'])
        ]
        
        if not upstream_candidates.empty:
            # 取最後一個 (里程最大，離 Ramp 最近的上游)
            ref_node = upstream_candidates.iloc[-1]
            ref_x = ref_node['x_utm']
            ref_y = ref_node['y_utm']
            
            # 計算向量: 上游 -> 匝道 (這代表車流方向)
            vec_x = ramp_x - ref_x
            vec_y = ramp_y - ref_y
            norm = np.sqrt(vec_x**2 + vec_y**2)
            
            if norm > 0:
                # 幽靈節點應該在匝道入口的 "更上游"
                # 我們將向量反向，並延伸 250m
                # Ghost = Ramp - (Vector / Norm) * Offset
                # 物理意義: 模擬平面道路連接到匝道的那段路
                dir_x = vec_x / norm
                dir_y = vec_y / norm
                
                ghost_x = ramp_x - (dir_x * self.GHOST_OFFSET_DIST)
                ghost_y = ramp_y - (dir_y * self.GHOST_OFFSET_DIST)
            else:
                # 異常情況: 座標重疊
                ghost_x = ramp_x - self.GHOST_OFFSET_DIST
                ghost_y = ramp_y
        else:
            # 找不到上游參考點 (Ramp 可能是第一個節點)
            # 簡單向北/西平移 (假設南下路線大致往南)
            ghost_x = ramp_x
            ghost_y = ramp_y + self.GHOST_OFFSET_DIST

        # 建構 Ghost Node 資料
        return {
            'VDID': 'Ghost_Intersection_91K',
            'RoadID': 'Surface',
            'Direction': 'S',
            'VDType': 'Ghost',    # 特殊標記
            'LocationMile_Str': f"{ramp_node['Mileage']}K+Ghost",
            'Mileage': ramp_node['Mileage'], # 保持邏輯里程一致，方便排序
            'Lon': 0.0, # 經緯度不重要了，我們用 UTM
            'Lat': 0.0,
            'x_utm': ghost_x,
            'y_utm': ghost_y,
            'NodeType': self.TYPE_GHOST
        }

if __name__ == "__main__":
    injector = NodeInjector()
    injector.process()
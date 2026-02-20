import os
import sys
import sumolib
import logging
import xml.etree.ElementTree as ET
import xml.dom.minidom as minidom

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(name)s %(levelname)s %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("TrafficGen")

class TrafficGenerator:
    """
    P101-5 子任務 5.2: 智慧型車流生成
    
    技術核心：
    1. 不再硬編碼中間路段 ID，而是給定 起點/終點，由 sumolib 自動計算路徑。
    2. 注入台灣化駕駛參數 (tau=0.85, minGap=1.8)。
    3. 修正 guiShape 為 'truck' 以避開 trailer 錯誤。
    """
    def __init__(self, base_dir="simulation"):
        self.base_dir = base_dir
        self.net_file = "network/zhubei.net.xml"
        self.output_file = "network/zhubei.rou.xml"
        
        # 參數設定
        self.params = {
            "tau": "0.85",
            "minGap": "1.8",
            "accel": "2.9",
            "decel": "4.5",
            "sigma": "0.5"
        }
        
        # 流量定義 (Anchor Points)
        self.flows = [
            {
                "id": "flow_ramp_main",
                "from": "E_Upstream_Source_1", # 您指定的新起點
                "to": "E_Main_Down",           # 最終去向
                "number": 2200,                # 總流量 (veh/hr) - 設定稍高以測試壓力
                "begin": 0,
                "end": 3600,
                "type": "passenger"
            },
            {
                "id": "flow_cross_NS",
                "from": "E_Cross_North_In",
                "to": "E_Cross_South_Out",
                "number": 800,
                "begin": 0,
                "end": 3600,
                "type": "passenger"
            },
            {
                "id": "flow_cross_SN",
                "from": "E_Cross_South_In",
                "to": "E_Cross_North_Out",
                "number": 800,
                "begin": 0,
                "end": 3600,
                "type": "passenger"
            }
        ]

    def run(self):
        # 1. 載入地圖 (用於計算路徑)
        net = self._load_net()
        if not net: return

        # 2. 建立 XML 結構
        root = ET.Element("routes")
        
        # 3. 定義 vTypes
        self._add_vtypes(root)
        
        # 4. 定義 Flows (含自動路徑計算)
        self._add_flows(root, net)
        
        # 5. 輸出檔案
        self._save_file(root)

    def _load_net(self):
        net_path = os.path.join(self.base_dir, self.net_file)
        if not os.path.exists(net_path):
            logger.error(f"Network file not found: {net_path}")
            return None
        logger.info(f"Loading network for pathfinding: {net_path}...")
        return sumolib.net.readNet(net_path)

    def _add_vtypes(self, root):
        logger.info("Defining vehicle types with aggressive parameters...")
        
        # 定義 passenger (其實就是一般車，但參數激進)
        # 這裡將 guiShape 設為 passenger
        v_pass = ET.SubElement(root, "vType")
        v_pass.set("id", "passenger")
        v_pass.set("guiShape", "passenger")
        for k, v in self.params.items():
            v_pass.set(k, v)
            
        # 定義 truck (用來替代原本會報錯的 trailer)
        v_truck = ET.SubElement(root, "vType")
        v_truck.set("id", "truck")
        v_truck.set("vClass", "truck")
        v_truck.set("guiShape", "truck") # 關鍵修正
        for k, v in self.params.items():
            v_truck.set(k, v)
            
        # 雖然我們目前只用 passenger flow，但定義好 truck 備用是好習慣

    def _add_flows(self, root, net):
        logger.info("Calculating paths and generating flows...")
        
        for flow_def in self.flows:
            # 檢查起終點是否存在
            if not net.hasEdge(flow_def["from"]) or not net.hasEdge(flow_def["to"]):
                logger.error(f"Skipping flow {flow_def['id']}: Edge {flow_def['from']} or {flow_def['to']} missing.")
                continue
                
            start_edge = net.getEdge(flow_def["from"])
            end_edge = net.getEdge(flow_def["to"])
            
            # 計算最短路徑
            path = net.getShortestPath(start_edge, end_edge)
            
            if not path:
                logger.error(f"Skipping flow {flow_def['id']}: No connection found!")
                continue
                
            # 提取 Edge IDs
            edge_ids = [e.getID() for e in path[0]]
            route_id = f"route_{flow_def['id']}"
            
            # 建立 route 標籤
            r_elem = ET.SubElement(root, "route")
            r_elem.set("id", route_id)
            r_elem.set("edges", " ".join(edge_ids))
            
            # 建立 flow 標籤
            f_elem = ET.SubElement(root, "flow")
            f_elem.set("id", flow_def["id"])
            f_elem.set("type", flow_def["type"])
            f_elem.set("route", route_id)
            f_elem.set("begin", str(flow_def["begin"]))
            f_elem.set("end", str(flow_def["end"]))
            f_elem.set("number", str(flow_def["number"])) # 每小時總量
            
            logger.info(f"  Generated {flow_def['id']}: {len(edge_ids)} edges")

    def _save_file(self, root):
        output_path = os.path.join(self.base_dir, self.output_file)
        try:
            # 美化 XML
            xmlstr = minidom.parseString(ET.tostring(root)).toprettyxml(indent="    ")
            
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(xmlstr)
                
            file_size = os.path.getsize(output_path) / 1024
            print(f"--------------------------------------------------")
            print(f"FILE GENERATED: {output_path}")
            print(f"SIZE: {file_size:.2f} KB")
            print(f"INFO: Contains flows with pre-calculated paths (no gaps).")
            print(f"NOTE: vType shapes and physics parameters updated.")
            print(f"--------------------------------------------------")
            
        except Exception as e:
            logger.error(f"Failed to write output file: {e}")

if __name__ == "__main__":
    gen = TrafficGenerator()
    gen.run()
import os
import sys
import xml.etree.ElementTree as ET
import xml.dom.minidom as minidom
import logging

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(name)s %(levelname)s %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("SensorDeployer")

class SensorDeployer:
    """
    P101-5 子任務 6.2: E2 感測器佈署
    
    技術核心：
    1. 解析 .net.xml，根據關鍵字 ("Storage", "Cross...In") 搜尋目標路段。
    2. 提取真實物理長度 (length)，避免 SUMO 格式錯誤。
    3. 生成 e2_detectors.add.xml，並設定正確的相對輸出路徑 (../results/)。
    4. 更新 zhubei.sumocfg，掛載新的偵測器檔案。
    """
    def __init__(self, base_dir="simulation"):
        self.base_dir = base_dir
        
        # 輸入
        self.net_file = "network/zhubei.net.xml"
        self.config_file = "zhubei.sumocfg"
        
        # 輸出
        self.output_add_file = "network/e2_detectors.add.xml"
        # 關鍵修正：相對路徑跳出 network/ 資料夾
        self.sensor_output_path = "../results/e2_output.xml"
        
        # 目標關鍵字 (Substring matching)
        self.target_keywords = {
            "ramp_queue": ["Storage"],       # 抓取 E_Storage, E_Storage_1 等
            "cross_jam": ["Cross", "In"]     # 抓取 E_Cross_North_In 等 (需同時滿足)
        }

    def run(self):
        # 1. 解析地圖幾何
        lane_data = self._extract_lane_geometry()
        if not lane_data:
            return

        # 2. 生成偵測器檔案
        self._generate_detector_file(lane_data)

        # 3. 更新配置檔
        self._update_sumocfg()

    def _extract_lane_geometry(self):
        net_path = os.path.join(self.base_dir, self.net_file)
        if not os.path.exists(net_path):
            logger.error(f"Network file not found: {net_path}")
            return None

        logger.info(f"Scanning geometry in: {net_path}...")
        lane_data = [] # List of dict: {id, length, type}
        
        try:
            tree = ET.parse(net_path)
            root = tree.getroot()
            
            match_count = 0
            
            for edge in root.findall('edge'):
                eid = edge.get('id', '')
                
                # 判斷是否為目標 Edge
                is_target = False
                type_tag = ""
                
                # 檢查蓄車區
                if any(k in eid for k in self.target_keywords["ramp_queue"]):
                    is_target = True
                    type_tag = "ramp_queue"
                
                # 檢查橫向入口 (需同時包含 Cross 和 In)
                elif all(k in eid for k in self.target_keywords["cross_jam"]):
                    is_target = True
                    type_tag = "cross_jam"
                
                if is_target:
                    for lane in edge.findall('lane'):
                        lid = lane.get('id')
                        llength = lane.get('length')
                        lane_data.append({
                            "id": lid,
                            "length": llength,
                            "type": type_tag
                        })
                    match_count += 1
            
            logger.info(f"Found {match_count} target edges, containing {len(lane_data)} lanes.")
            return lane_data

        except Exception as e:
            logger.error(f"Failed to parse network: {e}")
            return None

    def _generate_detector_file(self, lane_data):
        logger.info("Generating E2 detectors...")
        
        root = ET.Element("additional")
        
        for item in lane_data:
            # 建立 E2 偵測器
            # id 命名: e2_{lane_id}
            det = ET.SubElement(root, "laneAreaDetector")
            det.set("id", f"e2_{item['id']}")
            det.set("lane", item['id'])
            det.set("pos", "0")
            det.set("length", item['length']) # 使用真實長度
            det.set("freq", "60")
            det.set("file", self.sensor_output_path) # 關鍵路徑修正
            det.set("friendlyPos", "true")
            
            # 方便 debug，加入註釋屬性 (SUMO 會忽略)
            det.set("name", item['type'])

        output_path = os.path.join(self.base_dir, self.output_add_file)
        try:
            # 美化 XML
            xmlstr = minidom.parseString(ET.tostring(root)).toprettyxml(indent="    ")
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(xmlstr)
                
            file_size = os.path.getsize(output_path) / 1024
            print(f"--------------------------------------------------")
            print(f"FILE GENERATED: {output_path}")
            print(f"SIZE: {file_size:.2f} KB")
            print(f"SENSORS: Deployed {len(lane_data)} E2 detectors.")
            print(f"PATH FIX: Output set to '{self.sensor_output_path}'")
            print(f"--------------------------------------------------")
            
        except Exception as e:
            logger.error(f"Failed to write additional file: {e}")

    def _update_sumocfg(self):
        config_path = os.path.join(self.base_dir, self.config_file)
        logger.info(f"Linking sensors to config: {config_path}...")
        
        try:
            tree = ET.parse(config_path)
            root = tree.getroot()
            
            input_node = root.find("input")
            if input_node is None: return

            add_node = input_node.find("additional-files")
            if add_node is None:
                add_node = ET.SubElement(input_node, "additional-files")
                add_node.set("value", "")
            
            # 取得目前的 additional files 列表
            current_files = add_node.get("value", "").split(",")
            current_files = [f.strip() for f in current_files if f.strip()]
            
            # 要加入的檔案路徑 (相對於 sumocfg)
            target_add_file = "network/e2_detectors.add.xml"
            
            if target_add_file not in current_files:
                current_files.append(target_add_file)
                new_value = ",".join(current_files)
                add_node.set("value", new_value)
                
                tree.write(config_path, encoding='UTF-8', xml_declaration=True)
                logger.info(f"  [UPDATED] Added '{target_add_file}' to configuration.")
                
                print(f"--------------------------------------------------")
                print(f"CONFIG UPDATED: {config_path}")
                print(f"ACTION: You can now run 'sumo-gui -c {config_path}' to test Gridlock & Sensors.")
                print(f"--------------------------------------------------")
            else:
                logger.info(f"  [SKIP] '{target_add_file}' is already linked.")

        except Exception as e:
            logger.error(f"Failed to update sumocfg: {e}")

if __name__ == "__main__":
    deployer = SensorDeployer()
    deployer.run()
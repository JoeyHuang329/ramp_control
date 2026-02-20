import os
import sys
import xml.dom.minidom as minidom
import logging

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(name)s %(levelname)s %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("ConfigGen")

class SumoConfigGenerator:
    """
    P101-5 子任務 5.3: 全域配置設定
    
    目標：
    生成 'zhubei.sumocfg'，整合新生成的正確地圖與車流。
    
    關鍵技術細節：
    1. <step-length value="0.5"/>: 配合 tau=0.85 的物理設定。
    2. <ignore-junction-blocker value="1"/>: 防止 Gridlock 導致模擬崩潰。
    """
    def __init__(self, base_dir="simulation"):
        self.base_dir = base_dir
        self.config_name = "zhubei.sumocfg"
        
        # 輸入檔案 (相對於 simulation/ 資料夾)
        self.net_file = "network/zhubei.net.xml"
        self.route_file = "network/zhubei.rou.xml"
        
        # 額外檔案 (如 Phase 4 留下的 E1 線圈，若存在則加入)
        self.add_file = "network/detectors.add.xml"
        
        # 輸出統計檔案
        self.output_dir = "results"
        self.tripinfo_file = "results/tripinfo.xml"
        self.summary_file = "results/summary.xml"

    def run(self):
        # 1. 檢查目錄結構
        self._check_directory_structure()
        
        # 2. 驗證必要檔案
        if not self._validate_inputs():
            return
        
        # 3. 建構 XML 內容
        config_content = self._build_xml_content()
        
        # 4. 寫入檔案
        output_path = os.path.join(self.base_dir, self.config_name)
        self._write_file(output_path, config_content)

    def _check_directory_structure(self):
        results_path = os.path.join(self.base_dir, self.output_dir)
        if not os.path.exists(results_path):
            os.makedirs(results_path)
            logger.info(f"Created output directory: {results_path}")

    def _validate_inputs(self):
        # 檢查核心檔案
        files_to_check = [self.net_file, self.route_file]
        all_exist = True
        for f in files_to_check:
            full_path = os.path.join(self.base_dir, f)
            if os.path.exists(full_path):
                logger.info(f"Verified input file: {f}")
            else:
                logger.error(f"Missing core file: {f}")
                all_exist = False
        return all_exist

    def _build_xml_content(self):
        # 檢查額外檔案是否存在
        additional_files = []
        add_full_path = os.path.join(self.base_dir, self.add_file)
        if os.path.exists(add_full_path):
            additional_files.append(self.add_file)
            logger.info(f"Found additional file: {self.add_file}")
        
        # 構建 XML 字串
        # 使用 f-string 手動構建以確保屬性順序與可讀性
        add_files_str = ",".join(additional_files)
        
        xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">
    <input>
        <net-file value="{self.net_file}"/>
        <route-files value="{self.route_file}"/>
        {'<additional-files value="' + add_files_str + '"/>' if additional_files else ''}
    </input>

    <output>
        <tripinfo-output value="{self.tripinfo_file}"/>
        <summary-output value="{self.summary_file}"/>
    </output>

    <time>
        <begin value="0"/>
        <end value="3600"/>
        <step-length value="0.5"/>
    </time>

    <processing>
        <ignore-junction-blocker value="1"/>
        <collision.action value="warn"/>
        <time-to-teleport value="300"/>
        <waiting-time-memory value="10000"/>
    </processing>

    <report>
        <verbose value="true"/>
        <no-warnings value="false"/>
        <log value="results/sumo.log"/>
    </report>

    <gui_only>
        <start value="true"/>
        <quit-on-end value="false"/>
    </gui_only>
</configuration>
"""
        return xml_content

    def _write_file(self, path, content):
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            
            file_size = os.path.getsize(path) / 1024
            print(f"--------------------------------------------------")
            print(f"FILE GENERATED: {path}")
            print(f"SIZE: {file_size:.2f} KB")
            print(f"CONFIG: step-length=0.5, ignore-junction-blocker=1")
            print(f"ACTION: You can now run 'sumo-gui -c {path}' to verify the base environment.")
            print(f"--------------------------------------------------")
            
        except Exception as e:
            logger.error(f"Failed to write config file: {e}")

if __name__ == "__main__":
    generator = SumoConfigGenerator()
    generator.run()
import os
import logging
import numpy as np

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/route_file_generator.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class SumoRouteGenerator:
    """
    P101-2 子任務 4.4: SUMO 路由檔生成
    目標: 將蒙地卡羅生成的車流寫入符合 SUMO 標準的 .rou.xml。
    關鍵技術:
    1. 拓撲對齊: 使用 Subtask 4.0 定義的標準化 Edge ID。
    2. 車流分流: 模擬竹北交流道來自西側 (縣政二路) 與東側 (高鐵/莊敬北路) 的雙向匯入。
    3. 物理參數: 寫入 vType 的物理限制 (長度、加減速)。
    """

    def __init__(self, 
                 input_file='data/processed/simulation/pulsed_arrival_rate.npy',
                 output_dir='simulation/network'): # 注意：輸出到 simulation/network 以配合 SUMO 執行
        self.input_file = input_file
        self.output_dir = output_dir
        
        # 車種比例 (與 4.3 保持一致)
        self.VEHICLE_PROBS = {'passenger': 0.85, 'truck': 0.10, 'trailer': 0.05}
        
        # 車流來源分流比例 (假設 60% 來自西側/縣政二路, 40% 來自東側/高鐵)
        # 這增加了模擬的空間異質性
        self.SOURCE_SPLIT = {'west': 0.60, 'east': 0.40}
        
        # 定義物理參數 (根據 Subtask 4.4 建議)
        # guiShape 用於視覺化區分
        self.VTYPES = {
            'passenger': 'accel="2.6" decel="4.5" length="4.5" minGap="2.5" maxSpeed="50" sigma="0.5" guiShape="passenger"',
            'truck':     'accel="1.3" decel="3.5" length="10.0" minGap="3.0" maxSpeed="35" sigma="0.7" guiShape="truck"',
            'trailer':   'accel="1.0" decel="3.0" length="16.0" minGap="4.0" maxSpeed="30" sigma="0.9" guiShape="trailer"'
        }
        
        # 定義路線 (對應 Subtask 4.0 修訂版地圖 ID)
        # 最終都匯入 E_Ramp_Unified -> E_Main_Merge -> E_Main_Down
        self.ROUTES = {
            'route_west': {
                'edges': 'E_Surface_West E_Ramp_A E_Ramp_Unified E_Main_Merge E_Main_Down',
                'color': '1,0,0' # 紅色代表西側車流
            },
            'route_east': {
                'edges': 'E_Surface_East E_Ramp_B E_Ramp_Unified E_Main_Merge E_Main_Down',
                'color': '0,0,1' # 藍色代表東側車流
            }
        }

        os.makedirs(self.output_dir, exist_ok=True)

    def execute(self):
        """
        執行生成流程
        """
        if not os.path.exists(self.input_file):
            logger.error(f"Input file not found: {self.input_file}")
            return

        logger.info(f"Loading arrival rates from {self.input_file}...")
        p_t = np.load(self.input_file)
        
        total_seconds = len(p_t)
        np.random.seed(42) # 固定種子確保與 4.3 結果一致
        
        # 準備 XML 內容
        xml_content = []
        xml_content.append('<?xml version="1.0" encoding="UTF-8"?>')
        xml_content.append('<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">')
        
        # 1. 寫入 vType 定義
        xml_content.append('    ')
        for v_id, v_attrs in self.VTYPES.items():
            xml_content.append(f'    <vType id="{v_id}" {v_attrs}/>')
        
        # 2. 寫入 Route 定義
        xml_content.append('    ')
        for r_id, r_info in self.ROUTES.items():
            xml_content.append(f'    <route id="{r_id}" edges="{r_info["edges"]}" color="{r_info["color"]}"/>')
        
        # 3. 生成車輛 (Re-running Monte Carlo logic for writing)
        xml_content.append('    ')
        logger.info(f"Generating vehicles for {total_seconds} seconds...")
        
        veh_counter = 0
        stats = {'passenger': 0, 'truck': 0, 'trailer': 0, 'route_west': 0, 'route_east': 0}
        
        for t in range(total_seconds):
            rate = p_t[t]
            
            # 決定生成數量 (同 4.3 邏輯)
            num_to_gen = 0
            if rate <= 1.0:
                if np.random.rand() < rate: num_to_gen = 1
            else:
                base = int(rate)
                if np.random.rand() < (rate - base): base += 1
                num_to_gen = base
            
            for _ in range(num_to_gen):
                # 屬性分配
                v_type = self._pick_type()
                r_id = self._pick_route()
                
                # 增加些微出發時間擾動
                depart = t + np.random.uniform(0, 0.99)
                
                # 構建車輛標籤
                # departSpeed="max" 模擬車輛急著上匝道
                # departLane="best" 讓 SUMO 自動選擇車道 (特別是雙車道匝道)
                veh_line = f'    <vehicle id="veh_{veh_counter}" type="{v_type}" route="{r_id}" depart="{depart:.2f}" departLane="best" departSpeed="max"/>'
                xml_content.append(veh_line)
                
                # 統計
                stats[v_type] += 1
                stats[r_id] += 1
                veh_counter += 1
        
        xml_content.append('</routes>')
        
        # 4. 寫入檔案
        output_path = os.path.join(self.output_dir, 'zhubei_pulse.rou.xml')
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(xml_content))
            
        logger.info(f"Successfully wrote {veh_counter} vehicles to {output_path}")
        self._print_stats(stats, veh_counter)

    def _pick_type(self):
        r = np.random.rand()
        cum = 0
        for v, p in self.VEHICLE_PROBS.items():
            cum += p
            if r < cum: return v
        return 'passenger'

    def _pick_route(self):
        r = np.random.rand()
        # west: 0.6, east: 0.4
        if r < self.SOURCE_SPLIT['west']:
            return 'route_west'
        else:
            return 'route_east'

    def _print_stats(self, stats, total):
        print("-" * 60)
        print("SUMO Route File Generation Summary")
        print("-" * 60)
        print(f"Total Vehicles: {total}")
        print(f"Output Path:    {os.path.join(self.output_dir, 'zhubei_pulse.rou.xml')}")
        print("-" * 60)
        print("Vehicle Types:")
        print(f"  Passenger: {stats['passenger']} ({stats['passenger']/total*100:.1f}%)")
        print(f"  Truck:     {stats['truck']} ({stats['truck']/total*100:.1f}%)")
        print(f"  Trailer:   {stats['trailer']} ({stats['trailer']/total*100:.1f}%)")
        print("-" * 60)
        print("Source Distribution (Spatial Heterogeneity):")
        print(f"  West (County Gov): {stats['route_west']} ({stats['route_west']/total*100:.1f}%)")
        print(f"  East (HSR Station):{stats['route_east']} ({stats['route_east']/total*100:.1f}%)")
        print("-" * 60)

if __name__ == "__main__":
    generator = SumoRouteGenerator()
    generator.execute()
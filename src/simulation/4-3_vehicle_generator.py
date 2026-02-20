import os
import logging
import numpy as np
import pandas as pd

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/vehicle_generator.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class VehicleGenerator:
    """
    P101-2 子任務 4.3: 蒙地卡羅採樣與車種分配
    目標: 根據波動機率 p(t) 生成具體的 SUMO 車輛 XML 定義。
    核心技術: 
    1. 蒙地卡羅採樣: 對每一秒進行伯努利試驗 (Bernoulli Trial)。
    2. 車種分配: 根據預設比例分配 Passenger, Truck, Trailer。
    """

    def __init__(self, 
                 input_file='data/processed/simulation/pulsed_arrival_rate.npy',
                 output_dir='data/processed/simulation'):
        self.input_file = input_file
        self.output_dir = output_dir
        
        # 車種比例設定 (Vehicle Composition)
        # 依據 Phase 1 分析結果概估 (或使用固定經驗值)
        self.VEHICLE_PROBS = {
            'passenger': 0.85, # 小客車
            'truck': 0.10,     # 大貨車
            'trailer': 0.05    # 聯結車
        }
        
        # SUMO 參數設定
        self.ROUTE_ID = "route_ramp_in" # 路由 ID (需與 .net.xml 對應)
        
        # 定義車種物理參數 (vType)
        # sigma: 駕駛不完美度 (0=完美, 1=隨機)
        # accel/decel: 加減速度 (m/s^2)
        # length: 車長 (m)
        self.VTYPES = {
            'passenger': 'accel="2.6" decel="4.5" length="4.5" minGap="2.5" maxSpeed="50" sigma="0.5"',
            'truck':     'accel="1.3" decel="3.5" length="10.0" minGap="3.0" maxSpeed="35" sigma="0.7"',
            'trailer':   'accel="1.0" decel="3.0" length="16.0" minGap="4.0" maxSpeed="30" sigma="0.9"'
        }

        os.makedirs(self.output_dir, exist_ok=True)

    def execute(self):
        """
        執行車輛生成流程
        """
        if not os.path.exists(self.input_file):
            logger.error(f"Input file not found: {self.input_file}")
            return

        logger.info(f"Loading pulsed arrival rate from {self.input_file}...")
        p_t = np.load(self.input_file)
        
        total_seconds = len(p_t)
        logger.info(f"Simulating {total_seconds} seconds of traffic generation...")

        # 1. 蒙地卡羅生成判定 (Monte Carlo Generation)
        # 生成 [0, 1) 的隨機數陣列
        # seed 設定為固定值以確保可重現性 (Reproducibility)
        np.random.seed(42) 
        random_values = np.random.rand(total_seconds)
        
        # 判定生成: r < p(t)
        # 注意: 如果 p(t) > 1，則 rand < p 必定成立，但這只會生成 1 輛車
        # 若 p(t) > 1 (極端擁擠)，我們需要生成多輛車 (Poisson 分佈概念)
        # 這裡採用簡化實作: 對於 p > 1，我們取整數部分必定生成，小數部分再隨機
        
        vehicles = []
        veh_id_counter = 0

        for t in range(total_seconds):
            rate = p_t[t]
            
            # 決定這一秒生成幾輛車 (Num Vehicles)
            num_to_gen = 0
            
            if rate <= 1.0:
                # 一般情況: 伯努利試驗
                if np.random.rand() < rate:
                    num_to_gen = 1
            else:
                # 擁擠情況 (Rate > 1.0): 必定生成 int(rate) 輛，剩餘小數部分再隨機
                base_count = int(rate)
                remainder = rate - base_count
                num_to_gen = base_count + (1 if np.random.rand() < remainder else 0)

            # 2. 車種分配與物件建立
            for _ in range(num_to_gen):
                v_type = self._assign_vehicle_type()
                
                # 稍微錯開出發時間 (depart)，避免同一秒疊在一起
                # 在 SUMO 中，depart 支援浮點數
                depart_time = t + np.random.uniform(0, 0.9)
                
                veh_data = {
                    'id': f"veh_{veh_id_counter}",
                    'type': v_type,
                    'depart': f"{depart_time:.2f}",
                    'departLane': "best", # 自動選擇車道
                    'departSpeed': "max", # 以最高速進入 (模擬衝進來的車隊)
                    'route': self.ROUTE_ID
                }
                vehicles.append(veh_data)
                veh_id_counter += 1

        logger.info(f"Generated {len(vehicles)} vehicles.")
        
        # 3. 輸出 XML (XML Serialization)
        self._write_xml(vehicles)

    def _assign_vehicle_type(self):
        """
        根據機率分配車種
        """
        r = np.random.rand()
        cumulative = 0.0
        for v_type, prob in self.VEHICLE_PROBS.items():
            cumulative += prob
            if r < cumulative:
                return v_type
        return 'passenger' # Fallback

    def _write_xml(self, vehicles):
        """
        寫入 SUMO .rou.xml 格式
        """
        output_path = os.path.join(self.output_dir, 'zhubei_pulse.rou.xml')
        
        logger.info(f"Writing XML to {output_path}...")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write('<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">\n')
            
            # 定義 vTypes
            f.write(f'    \n')
            for v_name, v_params in self.VTYPES.items():
                f.write(f'    <vType id="{v_name}" {v_params}/>\n')
            
            # 定義 Route (需與 .net.xml 的 Edge ID 對應)
            # 這裡假設入口是 E_Surface_West -> E_Surface_East -> E_Ramp_Unified
            # 實際 ID 需根據 Subtask 4.0 的 Netedit 結果調整
            # 這裡暫時填入 placeholder ID，之後需確認
            # 根據子任務 4.0 修訂版: E_Surface_West -> J_Surface_Ramp_Entry_A -> E_Ramp_A -> J_Ramp_Internal_Merge -> E_Ramp_Unified
            # 簡化版路由: 從 E_Surface_West 出發，最終到 E_Ramp_Unified
            f.write(f'    <route id="{self.ROUTE_ID}" edges="E_Surface_West E_Ramp_A E_Ramp_Unified"/>\n')
            
            # 寫入車輛資料
            f.write(f'    \n')
            for veh in vehicles:
                f.write(f'    <vehicle id="{veh["id"]}" type="{veh["type"]}" depart="{veh["depart"]}" departLane="{veh["departLane"]}" departSpeed="{veh["departSpeed"]}" route="{veh["route"]}"/>\n')
            
            f.write('</routes>\n')

        logger.info("XML generation complete.")
        
        # 統計資訊
        self._print_stats(vehicles)

    def _print_stats(self, vehicles):
        """
        輸出車種統計
        """
        df = pd.DataFrame(vehicles)
        total = len(df)
        type_counts = df['type'].value_counts()
        
        print("-" * 60)
        print("Vehicle Generation Summary")
        print("-" * 60)
        print(f"Total Vehicles Generated: {total}")
        print("-" * 60)
        print("Composition Breakdown:")
        for v_type in self.VEHICLE_PROBS.keys():
            count = type_counts.get(v_type, 0)
            percentage = (count / total * 100) if total > 0 else 0
            target_prob = self.VEHICLE_PROBS[v_type] * 100
            print(f"  {v_type.ljust(10)}: {count:5d} ({percentage:5.2f}%) [Target: {target_prob:.1f}%]")
        print("-" * 60)
        print(f"Output File: data/processed/simulation/zhubei_pulse.rou.xml")
        print("-" * 60)

if __name__ == "__main__":
    generator = VehicleGenerator()
    generator.execute()
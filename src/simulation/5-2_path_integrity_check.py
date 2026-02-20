import os
import sys
import sumolib
import logging

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(name)s %(levelname)s %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("PathCheck")

class PathIntegrityChecker:
    """
    P101-5 子任務 5.2 (前置): 路徑完整性檢查
    
    目的：
    針對使用者手動修改後的複雜拓撲 (碎路段)，驗證從「源頭」到「匝道」再到「主線」的連通性。
    這能避免生成了 rou 檔後，SUMO 卻報錯 "No connection"。
    """
    def __init__(self, net_file='simulation/network/zhubei.net.xml'):
        self.net_file = net_file
        
        # 定義關鍵錨點 (Anchors) - 根據您的描述
        # 只要定義頭尾，中間的 1, 2, Link 等讓程式自己找
        self.routes_to_check = [
            {
                "name": "Ramp_Flow_Route",
                "from": "E_Upstream_Source_1", # 您指定的最上游
                "to": "E_Main_Down"            # 主線下游 (匯流後)
            },
            {
                "name": "Cross_North_South",
                "from": "E_Cross_North_In",
                "to": "E_Cross_South_Out"
            },
            {
                "name": "Cross_South_North",
                "from": "E_Cross_South_In",
                "to": "E_Cross_North_Out"
            }
        ]

    def run(self):
        if not os.path.exists(self.net_file):
            logger.error(f"Network file not found: {self.net_file}")
            return

        logger.info(f"Loading network: {self.net_file}...")
        try:
            # 使用 sumolib 讀取地圖，這是 SUMO 官方的 python 庫，具備路徑計算功能
            net = sumolib.net.readNet(self.net_file)
        except Exception as e:
            logger.error(f"Failed to load network: {e}")
            return

        all_passed = True
        
        logger.info(">>> Verifying Connectivity...")
        
        for route in self.routes_to_check:
            start_edge_id = route["from"]
            end_edge_id = route["to"]
            
            # 檢查 Edge 是否存在
            if not net.hasEdge(start_edge_id) or not net.hasEdge(end_edge_id):
                logger.error(f"[{route['name']}] Edge missing in map! Check IDs: {start_edge_id} or {end_edge_id}")
                all_passed = False
                continue

            start_edge = net.getEdge(start_edge_id)
            end_edge = net.getEdge(end_edge_id)
            
            # 使用 Dijkstra 演算法尋找最短路徑
            path = net.getShortestPath(start_edge, end_edge)
            
            if path:
                # path 是一個 tuple: (edge_object_list, cost)
                edges = path[0]
                edge_ids = [e.getID() for e in edges]
                logger.info(f"[{route['name']}] Connection OK.")
                logger.info(f"    Path Sequence: {' -> '.join(edge_ids)}")
                
                # 特別檢查：是否包含關鍵的中間路段 (如 E_Storage_...)
                if "Ramp" in route['name']:
                    has_storage = any("Storage" in eid for eid in edge_ids)
                    if has_storage:
                        logger.info("    [Check] Path correctly passes through Storage segments.")
                    else:
                        logger.warning("    [Warning] Path found but does NOT pass through any 'Storage' edge. Check topology!")
            else:
                logger.error(f"[{route['name']}] NO PATH found from {start_edge_id} to {end_edge_id}!")
                logger.error("    Action: Open Netedit (F5 Mode) and check yellow connection lines.")
                all_passed = False

        if all_passed:
            print(f"--------------------------------------------------")
            print(f"STATUS: TOPOLOGY VERIFIED")
            print(f"INFO: All fragmented segments are correctly linked.")
            print(f"ACTION: Proceed to generate traffic.")
            print(f"--------------------------------------------------")

if __name__ == "__main__":
    checker = PathIntegrityChecker()
    checker.run()
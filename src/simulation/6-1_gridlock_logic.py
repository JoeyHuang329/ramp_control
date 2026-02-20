import os
import sys
import xml.etree.ElementTree as ET
import logging
from collections import deque

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(name)s %(levelname)s %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("GridlockLogic")

class GridlockLogicEnforcer:
    """
    P101-5 子任務 6.1: 死鎖邏輯設定 (Gridlock Logic)
    
    目標：
    修改 .net.xml，強制關閉 '源頭' 到 '蓄車區' 路徑上所有連接的 keepClear 屬性。
    這將迫使車輛在匝道回堵時駛入路口 (Box)，造成物理性的 Gridlock。
    
    技術核心：
    1. 建立地圖拓撲圖。
    2. BFS 搜尋 E_Upstream_Source_1 -> E_Storage_1 的路徑。
    3. 修改 XML 屬性並原地覆蓋存檔。
    """
    def __init__(self, base_dir="simulation"):
        self.base_dir = base_dir
        self.net_file = "network/zhubei.net.xml"
        
        # 定義邏輯起終點 (根據 5-2 輸出的路徑序列)
        # 起點：最上游
        self.start_edge = "E_Upstream_Source_1"
        # 終點：剛進入蓄車區的第一段 (即通過幽靈路口後的那一段)
        self.end_edge = "E_Storage_1"
        
        self.adjacency = {} 

    def run(self):
        net_path = os.path.join(self.base_dir, self.net_file)
        if not os.path.exists(net_path):
            logger.error(f"Network file not found: {net_path}")
            return

        logger.info(f"Loading network: {net_path}...")
        try:
            tree = ET.parse(net_path)
            root = tree.getroot()
        except Exception as e:
            logger.error(f"Failed to parse XML: {e}")
            return

        # 1. 建構圖
        self._build_graph(root)
        
        # 2. 尋找路徑
        path = self._find_path(self.start_edge, self.end_edge)
        
        if not path:
            logger.error(f"CRITICAL: No path found between {self.start_edge} and {self.end_edge}.")
            logger.error("Please verify Edge IDs in Netedit.")
            return

        # 3. 執行鎖定
        modified_count = self._apply_gridlock_logic(root, path)
        
        # 4. 存檔 (覆蓋原檔)
        if modified_count > 0:
            self._save_file(tree, net_path)
        else:
            logger.warning("No connections were modified. They might already be false.")

    def _build_graph(self, root):
        """解析 XML 建立 Adjacency List"""
        for conn in root.findall('connection'):
            f = conn.get('from')
            t = conn.get('to')
            
            # 過濾掉內部虛擬邊
            if f.startswith(":") or t.startswith(":"):
                continue

            if f not in self.adjacency:
                self.adjacency[f] = set()
            self.adjacency[f].add(t)

    def _find_path(self, start, end):
        """BFS 尋找最短路徑"""
        logger.info(f"Tracing topology path: {start} -> {end}")
        
        if start not in self.adjacency:
            logger.error(f"Start edge '{start}' has no outgoing connections.")
            return None

        queue = deque([(start, [start])])
        visited = set([start])
        
        while queue:
            current, path = queue.popleft()
            if current == end:
                logger.info(f"Path Discovered: {' -> '.join(path)}")
                return path
            
            if current in self.adjacency:
                for neighbor in self.adjacency[current]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, path + [neighbor]))
        return None

    def _apply_gridlock_logic(self, root, path):
        """沿著路徑將所有連接設為 keepClear=false"""
        logger.info(">>> Enforcing Gridlock Physics (Setting keepClear='false')...")
        count = 0
        
        # 遍歷路徑上的每一段 (u -> v)
        for i in range(len(path) - 1):
            u = path[i]
            v = path[i+1]
            
            # 在 XML 中找對應的 connection
            found_conn = False
            for conn in root.findall('connection'):
                if conn.get('from') == u and conn.get('to') == v:
                    found_conn = True
                    current_val = conn.get('keepClear', 'true') # 預設是 true
                    
                    # 強制設為 false
                    conn.set('keepClear', 'false')
                    
                    if current_val != 'false':
                        logger.info(f"  [LOCKED] {u} -> {v} (keepClear: {current_val} -> false)")
                        count += 1
            
            if not found_conn:
                logger.warning(f"  [WARNING] No connection tag found for {u} -> {v}")
        
        logger.info(f"Total connections modified: {count}")
        return count

    def _save_file(self, tree, output_path):
        try:
            tree.write(output_path, encoding='UTF-8', xml_declaration=True)
            
            file_size = os.path.getsize(output_path) / 1024
            print(f"--------------------------------------------------")
            print(f"FILE UPDATED: {output_path}")
            print(f"SIZE: {file_size:.2f} KB")
            print(f"LOGIC: Forced blocking enabled. Vehicles will now block the junction.")
            print(f"--------------------------------------------------")
            
        except Exception as e:
            logger.error(f"Failed to overwrite network file: {e}")

if __name__ == "__main__":
    enforcer = GridlockLogicEnforcer()
    enforcer.run()
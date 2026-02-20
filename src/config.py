import os
from pathlib import Path
from collections import OrderedDict

class SystemConfig:
    """SystemConfig: 專題 P301 的單一真值來源。"""
    
    BASE_DIR = Path(__file__).resolve().parent.parent
    SRC_DIR = BASE_DIR / "src"
    DATA_DIR = BASE_DIR / "data"
    SIM_DIR = SRC_DIR / "simulation"
    NET_DIR = SIM_DIR / "network"
    RESULT_DIR = SIM_DIR / "results"

    NET_XML_PATH = NET_DIR / "zhubei.net.xml"
    ROU_XML_PATH = NET_DIR / "zhubei.rou.xml"
    SUMO_CFG_PATH = SIM_DIR / "zhubei.sumocfg"

    GRAPH_CACHE_DIR = DATA_DIR / "processed" / "graph_cache"
    GRAPH_CACHE_FILE = GRAPH_CACHE_DIR / "adjacency.pt"
    GRAPH_VERSION = "v1.0_zhubei_initial"

    LOGICAL_NODES = OrderedDict([
        ("main_up", "E_Upstream_Source_1"),
        ("ghost_node", "E_Storage_1"),
        ("ramp_a", "E_Ramp_A"),
        ("ramp_unified", "E_Ramp_Unified"),
        ("ramp_remained", "E_Ramp_Unified_Remained"),
        ("main_merge", "E_Main_Merge"),
        ("after_merge", "E_afterMerge"),
        ("main_down", "E_Main_Down"),
    ])

    PHYSICAL_TO_LOGICAL_INDEX = {
        phys_id: idx for idx, (log_name, phys_id) in enumerate(LOGICAL_NODES.items())
    }

    VIRTUAL_EDGES = [
        ("ramp_unified", "main_down", "interference"),
        ("ramp_a", "ghost_node", "spillback"),
    ]

    MODEL_PARAMS = {
        "num_nodes": len(LOGICAL_NODES),
        "in_features": 3, 
        "hidden_dim": 64,
        "seq_len": 12,
        "batch_size": 32,
    }

    STORAGE_CAPACITY = 250.0 
    GHOST_DETECTOR_ID = "e2_ghost"
    GHOST_FREE_FLOW_SPEED = 40.0
    NORM_CONSTANTS = {
        'max_speed': 100.0,
        'max_density': 100.0
    }

    CONTROL_PARAMS = {
        "alinea_kr": 70.0,        
        "target_occupancy": 18.0, 
        "min_rate": 240,          
        "max_rate": 1800,         
        "residual_scale": 300,
        "cycle_length": 60,       
        "saturation_flow": 1800,  
        "min_green": 5            
    }

    # =========================================================================
    # 7. [Phase 10.4 & 11] Environment & TraCI Parameters
    # =========================================================================
    ENV_PARAMS = {
        "tls_id": "TLS_Ramp_Meter",       
        "downstream_edge": "E_Main_Down", 
        "ramp_edge": "E_Ramp_Unified",    
        "warmup_steps": 300,              
        "max_steps": 3600,                
        "tls_green_state": "GG",          # [修復] 改用字串強制控制，無視地圖檔限制
        "tls_yellow_state": "yy",         # [修復] 強制產生黃燈
        "tls_red_state": "rr",            # [修復] 強制紅燈
        "estimator_seq_len": 12           
    }

    # =========================================================================
    # 8. [Phase 11.1 Update] Reward Engineering Parameters
    # =========================================================================
    REWARD_PARAMS = {
        "w_eff": 1.0,           # 主線效率權重 (鼓勵維持主線高速)
        "w_safe": 2.0,          # 匝道/平面死鎖懲罰權重 (極端重要)
        "w_smooth": 0.1,        # 控制平滑度權重 (避免紅綠燈頻繁切換)
        
        # 指數懲罰函數 (Exponential Barrier) 的形狀參數
        "alpha": 5.0,           # 曲率參數：數值越大，逼近極限時懲罰越陡峭
        "L_cap": STORAGE_CAPACITY, # 儲車容量上限 (250m)，對應 config 既有變數
        "L_safe": 100.0,        # 安全排隊閾值 (目前為保留參數，供未來分段函數使用)
        "v_free": 100.0         # 主線自由流速 (km/h)，用於正規化效率獎勵
    }

    # =========================================================================
    # 9. [Phase 11.4 Update] PPO Agent & Training Parameters
    # =========================================================================
    PPO_PARAMS = {
        "learning_rate": 3e-4,
        "n_steps": 3600,             # 每次更新前收集的環境步數 (建議與 max_steps 一致)
        "batch_size": 128,           # 神經網路批次大小
        "n_epochs": 10,              # 每次更新的優化迭代次數
        "gamma": 0.99,               # 折扣因子
        "ent_coef": 0.01,            # 熵係數 (鼓勵探索，避免過早收斂)
        "tensorboard_log": str(BASE_DIR / "logs" / "ppo_tensorboard")
    }

    @classmethod
    def validate(cls):
        if not cls.NET_XML_PATH.exists():
            print(f"[Warning] Network file not found at: {cls.NET_XML_PATH}")
        if not cls.GRAPH_CACHE_DIR.exists():
            os.makedirs(cls.GRAPH_CACHE_DIR, exist_ok=True)

if __name__ == "__main__":
    SystemConfig.validate()
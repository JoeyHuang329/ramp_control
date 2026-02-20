import sys
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from collections import deque
import traci
import sumolib
import torch
from pathlib import Path

# 動態調整路徑
current_dir = Path(__file__).resolve().parent
src_dir = current_dir.parent
if str(src_dir) not in sys.path:
    sys.path.append(str(src_dir))

from config import SystemConfig
from utils.topology_adapter import TopologyAdapter
from control.alinea import AlineaController
from control.residual_adapter import ResidualAdapter
from control.signal_converter import SignalConverter
from control.reward_calculator import RewardCalculator
from model.estimator import QueueEstimator

class SumoRampEnv(gym.Env):
    """
    [Subtask 10.4 & 11.3] PPO Training Environment Wrapper
    整合 POMDP 狀態估測、多目標獎勵函數，並利用 State Override 解決 XML Phase 限制。
    """
    metadata = {'render_modes': ['human', 'none']}

    def __init__(self, render_mode='none'):
        super(SumoRampEnv, self).__init__()
        
        self.config = SystemConfig.ENV_PARAMS
        self.render_mode = render_mode
        self.sumo_cfg = str(SystemConfig.SUMO_CFG_PATH)
        
        self.topology_adapter = TopologyAdapter()
        self.alinea = AlineaController()
        self.res_adapter = ResidualAdapter()
        self.sig_converter = SignalConverter()
        self.reward_calc = RewardCalculator()
        
        self.seq_len = self.config.get("estimator_seq_len", 12)
        self.estimator = QueueEstimator(input_dim=3, hidden_dim=32, seq_len=self.seq_len)
        self.estimator.eval()
        
        self.history_buffer = deque(maxlen=self.seq_len)
        self.graph_history = deque(maxlen=self.seq_len)
        
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        num_nodes = len(SystemConfig.LOGICAL_NODES)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, 
            shape=(self.seq_len, num_nodes, 3), 
            dtype=np.float32
        )
        
        self.current_step = 0
        self.prev_action = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        try:
            traci.close()
        except traci.FatalTraCIError:
            pass

        sumo_binary = sumolib.checkBinary('sumo-gui' if self.render_mode == 'human' else 'sumo')
        traci.start([sumo_binary, "-c", self.sumo_cfg, "--no-step-log", "true", "--waiting-time-memory", "10000"])
        
        self.current_step = 0
        self.prev_action = None
        self.history_buffer.clear()
        self.graph_history.clear()
        
        warmup_steps = self.config.get("warmup_steps", 300)
        for _ in range(warmup_steps):
            traci.simulationStep()
            self._update_history_buffer()
            if _ >= warmup_steps - self.seq_len:
                self._update_graph_history()
                
        self.alinea.prev_rate = SystemConfig.CONTROL_PARAMS.get("max_rate", 1800)
        initial_state = self._get_current_state()
        
        return initial_state, {}

    def step(self, action):
        rl_action = float(np.clip(action[0], -1.0, 1.0))
        
        ds_edge = self.config["downstream_edge"]
        try:
            current_occ = traci.edge.getLastStepOccupancy(SystemConfig.LOGICAL_NODES[ds_edge]) * 100.0
        except Exception:
            current_occ = 0.0
            
        base_rate = self.alinea.compute_rate(current_occ)
        final_rate = self.res_adapter.fuse_action(base_rate, rl_action)
        green_time, red_time = self.sig_converter.convert_to_signal_plan(final_rate)
        
        tls_id = self.config["tls_id"]
        # [修復] 讀取狀態字串而非 Phase Index
        state_g = self.config.get("tls_green_state", "GG")
        state_y = self.config.get("tls_yellow_state", "yy")
        state_r = self.config.get("tls_red_state", "rr")
        
        # --- 週期執行邏輯 (State Override) ---
        # 1. 執行綠燈
        traci.trafficlight.setRedYellowGreenState(tls_id, state_g)
        for _ in range(int(green_time)):
            traci.simulationStep()
            self._update_history_buffer()
            self.current_step += 1
            
        if red_time > 0:
            # 2. 插入黃燈緩衝
            yellow_time = min(3, int(red_time))
            if yellow_time > 0:
                traci.trafficlight.setRedYellowGreenState(tls_id, state_y)
                for _ in range(yellow_time):
                    traci.simulationStep()
                    self._update_history_buffer()
                    self.current_step += 1
                    
            # 3. 執行剩餘的紅燈
            actual_red_time = max(0, int(red_time) - yellow_time)
            if actual_red_time > 0:
                traci.trafficlight.setRedYellowGreenState(tls_id, state_r)
                for _ in range(actual_red_time):
                    traci.simulationStep()
                    self._update_history_buffer()
                    self.current_step += 1
        # ------------------------------------

        next_state = self._get_current_state()
        
        try:
            main_edge_id = SystemConfig.LOGICAL_NODES[self.config["downstream_edge"]]
            mainline_speed = traci.edge.getLastStepMeanSpeed(main_edge_id) * 3.6
        except Exception:
            mainline_speed = SystemConfig.REWARD_PARAMS.get("v_free", 100.0)
            
        ramp_queue = self._get_ground_truth_queue()
        
        total_reward, reward_info = self.reward_calc.calculate(
            mainline_speed=mainline_speed,
            ramp_queue=ramp_queue,
            action=rl_action,
            prev_action=self.prev_action
        )
        
        self.prev_action = rl_action
        
        done = self.current_step >= self.config.get("max_steps", 3600)
        truncated = False
        
        info = {
            "base_rate": base_rate,
            "final_rate": final_rate,
            "green_time": green_time,
            "rl_action": rl_action,
            "mainline_speed": mainline_speed,
            "ground_truth_queue": ramp_queue
        }
        info.update(reward_info)
        
        return next_state, total_reward, done, truncated, info

    def _get_ground_truth_queue(self) -> float:
        try:
            det_id = SystemConfig.GHOST_DETECTOR_ID
            return traci.lanearea.getJamLengthInMeters(det_id)
        except Exception:
            try:
                edge_id = SystemConfig.LOGICAL_NODES["ghost_node"]
                halt_veh = traci.edge.getLastStepHaltingNumber(edge_id)
                return float(halt_veh * 7.5)
            except Exception:
                return 0.0

    def _update_history_buffer(self):
        try:
            ramp_id = SystemConfig.LOGICAL_NODES[self.config["ramp_edge"]]
            flow = traci.edge.getLastStepVehicleNumber(ramp_id) / 50.0 
            occ = traci.edge.getLastStepOccupancy(ramp_id)
            
            # [修復] 使用 getRedYellowGreenState 判斷是否為綠燈
            current_state = traci.trafficlight.getRedYellowGreenState(self.config["tls_id"])
            target_green = self.config.get("tls_green_state", "GG")
            tls_state = 1.0 if current_state == target_green else 0.0
            
            self.history_buffer.append([flow, occ, tls_state])
        except Exception:
            self.history_buffer.append([0.0, 0.0, 0.0])

    def _update_graph_history(self):
        while len(self.history_buffer) < self.seq_len:
            self.history_buffer.append([0.0, 0.0, 0.0])
        seq_tensor = torch.FloatTensor(list(self.history_buffer)).unsqueeze(0)
        with torch.no_grad():
            estimated_ghost_q = self.estimator(seq_tensor).item()
        state_matrix = self.topology_adapter.get_graph_state(traci, estimated_ghost_q)
        self.graph_history.append(state_matrix)

    def _get_current_state(self):
        self._update_graph_history()
        while len(self.graph_history) < self.seq_len:
            padding = np.zeros((len(SystemConfig.LOGICAL_NODES), 3), dtype=np.float32)
            self.graph_history.append(padding)
        return np.array(self.graph_history, dtype=np.float32)

    def close(self):
        try:
            traci.close()
        except:
            pass
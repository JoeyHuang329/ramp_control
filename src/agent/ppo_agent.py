import sys
import os
import torch
import numpy as np
import gymnasium as gym
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

current_dir = Path(__file__).resolve().parent
src_dir = current_dir.parent
if str(src_dir) not in sys.path:
    sys.path.append(str(src_dir))

from config import SystemConfig
from env.sumo_env import SumoRampEnv
from model.physics_gnn import PhysicsGNNExtractor

class TensorboardLoggingCallback(BaseCallback):
    """
    自定義 Callback：將詳細物理指標推送到 TensorBoard。
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        info = self.locals["infos"][0]
        
        if "reward_efficiency" in info:
            self.logger.record("reward_components/efficiency", info["reward_efficiency"])
            self.logger.record("reward_components/safety", info["reward_safety"])
            self.logger.record("reward_components/smoothness", info["reward_smoothness"])
            self.logger.record("physics/mainline_speed", info["mainline_speed"])
            self.logger.record("physics/ground_truth_queue", info["ground_truth_queue"])
            self.logger.record("control/rl_action_delta", info["rl_action"])
        return True

def train_ppo_agent(total_timesteps: int = 100000):
    """
    [Subtask 11.4] PPO Training Pipeline
    """
    print("\n[PPO Pipeline] Initializing Environment...")
    
    # 建立原生環境 (它已經原生輸出 3D 時空矩陣，不需要再 Wrapper 了！)
    env = SumoRampEnv(render_mode="none")
    
    ppo_cfg = SystemConfig.PPO_PARAMS
    
    # [動態修正 Warning] 確保 batch_size 能完美整除 n_steps
    n_steps = ppo_cfg["n_steps"]
    batch_size = ppo_cfg["batch_size"]
    if n_steps % batch_size != 0:
        batch_size = 120  # 3600 / 120 = 30 個完美的 Minibatch
        print(f"[Warning Fix] Auto-adjusted batch_size from {ppo_cfg['batch_size']} to {batch_size} to perfectly divide n_steps ({n_steps}).")
    
    print("[PPO Pipeline] Configuring Custom Policy with PhysicsGNN...")
    policy_kwargs = dict(
        features_extractor_class=PhysicsGNNExtractor,
        features_extractor_kwargs=dict(features_dim=64),
        net_arch=dict(pi=[64, 32], vf=[64, 32]) 
    )
    
    model = PPO(
        "MlpPolicy", 
        env, 
        policy_kwargs=policy_kwargs,
        learning_rate=ppo_cfg["learning_rate"],
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=ppo_cfg["n_epochs"],
        gamma=ppo_cfg["gamma"],
        ent_coef=ppo_cfg["ent_coef"],
        tensorboard_log=ppo_cfg["tensorboard_log"],
        verbose=1,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    print(f"\n[PPO Pipeline] Start Training for {total_timesteps} timesteps...")
    print(f"[Info] TensorBoard log directory: {ppo_cfg['tensorboard_log']}")
    print(f"[Info] Run 'tensorboard --logdir={ppo_cfg['tensorboard_log']}' to monitor.")
    
    custom_callback = TensorboardLoggingCallback()
    model.learn(total_timesteps=total_timesteps, callback=custom_callback)
    
    save_path = str(SystemConfig.BASE_DIR / "data" / "processed" / "ppo_physics_gnn")
    model.save(save_path)
    print(f"\n[PPO Pipeline] Training Complete! Model saved at {save_path}.zip")
    
    env.close()

if __name__ == "__main__":
    train_ppo_agent(total_timesteps=7200)
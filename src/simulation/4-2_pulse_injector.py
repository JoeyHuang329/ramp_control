import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/pulse_injector.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class PulseInjector:
    """
    P101-2 子任務 4.2: 虛擬紅綠燈波動注入
    目標: 在基礎到達率 lambda(t) 上疊加週期性波動，模擬上游號誌對車流的切割效果。
    核心技術: 
    1. 正弦波調變: p(t) = lambda(t) * (1 + A * sin(2*pi*t/T))
    2. 物理邊界修剪: 確保機率在 [0, 1] 之間。
    """

    def __init__(self, 
                 input_file='data/processed/simulation/baseline_arrival_rate.npy',
                 output_dir='data/processed/simulation'):
        self.input_file = input_file
        self.output_dir = output_dir
        
        # 波動參數 (Traffic Light Parameters)
        self.CYCLE_LENGTH = 90.0  # 週期 T (秒)，典型市區紅綠燈週期
        self.AMPLITUDE = 0.6      # 振幅 A (0.0~1.0)，強度設為 0.6 代表明顯的車隊效應
        
        # 為了增加隨機性，我們可以加入相位偏移 (Phase Shift)
        # 這樣每天的紅綠燈起始狀態不同，避免 RL 過度擬合特定時間點
        self.PHASE_SHIFT = np.random.uniform(0, 2 * np.pi) 

        os.makedirs(self.output_dir, exist_ok=True)

    def execute(self):
        """
        執行波動注入流程
        """
        if not os.path.exists(self.input_file):
            logger.error(f"Input file not found: {self.input_file}")
            return

        logger.info(f"Loading baseline probability from {self.input_file}...")
        lambda_t = np.load(self.input_file)
        
        total_steps = len(lambda_t)
        time_steps = np.arange(total_steps)

        # 1. 生成波動訊號 (Wave Generation)
        # Sin Wave: sin(2 * pi * t / T + phi)
        logger.info(f"Injecting signal fluctuation: T={self.CYCLE_LENGTH}s, A={self.AMPLITUDE}...")
        
        wave_signal = np.sin(2 * np.pi * time_steps / self.CYCLE_LENGTH + self.PHASE_SHIFT)
        
        # 2. 調變 (Modulation)
        # p_pulse(t) = lambda(t) * (1 + A * wave)
        # 物理意義: 綠燈時流量放大 (1+A)，紅燈時流量抑制 (1-A)
        p_pulsed = lambda_t * (1.0 + self.AMPLITUDE * wave_signal)

        # 3. 物理邊界修剪 (Clipping) [關鍵步驟]
        # 機率不可能小於 0 (負流量物理上不存在)
        # 機率大於 1 代表該秒必定有車 (甚至多輛)，Poisson 生成器會處理 >1 的情況，
        # 但為了數學嚴謹性，我們先 Clip 到 0 (下界)，上界保留 (允許 >1 代表高密度車隊)
        p_final = np.maximum(p_pulsed, 0.0)
        
        # 4. 存檔 (Saving)
        npy_path = os.path.join(self.output_dir, 'pulsed_arrival_rate.npy')
        np.save(npy_path, p_final)
        
        logger.info(f"Pulse injection complete.")
        logger.info(f"Pulsed data saved to {npy_path}")

        # 5. 驗證與視覺化 (Validation & Visualization)
        self._print_stats(lambda_t, p_final)
        self._save_comparison_plot(lambda_t, p_final)

    def _print_stats(self, original, pulsed):
        """
        輸出波動前後的統計比較
        """
        mean_orig = np.mean(original)
        mean_pulsed = np.mean(pulsed)
        max_pulsed = np.max(pulsed)
        
        # 計算波動造成的峰值增強因子
        peak_factor = max_pulsed / np.max(original) if np.max(original) > 0 else 0

        print("-" * 60)
        print("Signal Fluctuation Injection Summary")
        print("-" * 60)
        print(f"Parameters: Cycle={self.CYCLE_LENGTH}s, Amplitude={self.AMPLITUDE}")
        print("-" * 60)
        print(f"Total Traffic Volume Conservation:")
        print(f"  Original Mean: {mean_orig:.4f} veh/sec")
        print(f"  Pulsed Mean:   {mean_pulsed:.4f} veh/sec")
        print(f"  Difference:    {(mean_pulsed - mean_orig) / mean_orig * 100:.2f}%")
        print(f"  (Should be close to 0%, ensuring we didn't create/destroy traffic artificially)")
        print("-" * 60)
        print(f"Pulse Characteristics:")
        print(f"  Max Arrival Rate: {max_pulsed:.4f} veh/sec")
        print(f"  Peak Enhancement: {peak_factor:.2f}x (Local density increased by platooning)")
        print("-" * 60)

    def _save_comparison_plot(self, original, pulsed, sample_duration=600):
        """
        繪製前 10 分鐘的對比圖，確認波形正確
        """
        plt.figure(figsize=(12, 6))
        t = np.arange(sample_duration)
        
        plt.plot(t, original[:sample_duration], 'k--', label='Baseline (Smooth)', alpha=0.6)
        plt.plot(t, pulsed[:sample_duration], 'r-', label='Pulsed (Traffic Light)', linewidth=1.5)
        
        plt.title(f"Traffic Arrival Rate Modulation (First {sample_duration} sec)")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Expected Arrivals (lambda)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plot_path = os.path.join(self.output_dir, 'pulse_visualization.png')
        plt.savefig(plot_path)
        plt.close()
        logger.info(f"Visualization saved to {plot_path}")

if __name__ == "__main__":
    injector = PulseInjector()
    injector.execute()
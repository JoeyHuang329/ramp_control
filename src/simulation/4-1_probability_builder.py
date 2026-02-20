import os
import logging
import pandas as pd
import numpy as np

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/probability_builder.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class BaselineProbabilityBuilder:
    """
    P101-2 子任務 4.1: 基礎機率密度函數建構
    目標: 將每小時流量需求 D(t) 轉換為每秒到達率 lambda(t)。
    核心技術: 
    1. 單位轉換: veh/hr -> veh/sec (機率意義)
    2. 線性插值: 將 1440 分鐘的數據點展開為 86400 秒的連續函數。
    """

    def __init__(self, 
                 input_file='data/processed/surface_demand.csv',
                 output_dir='data/processed/simulation'):
        self.input_file = input_file
        self.output_dir = output_dir
        
        # 模擬參數
        self.SIMULATION_STEPS = 86400  # 一天 24 小時 * 60 分 * 60 秒
        
        os.makedirs(self.output_dir, exist_ok=True)

    def execute(self):
        """
        執行建構流程
        """
        if not os.path.exists(self.input_file):
            logger.error(f"Input file not found: {self.input_file}")
            return

        logger.info(f"Loading surface demand profile from {self.input_file}...")
        df_demand = pd.read_csv(self.input_file)
        
        # 1. 準備插值數據點 (Interpolation Points)
        # 原始數據: x=分鐘 (0, 1, ..., 1439), y=流量 (veh/hr)
        xp = df_demand['Time_Minute'].values * 60  # 將分鐘轉為秒 (0, 60, 120...)
        fp = df_demand['Demand_VehHr'].values      # 這是 D(t)

        # 為了讓插值能覆蓋到最後一秒 (86399)，我們需要確保 xp 包含終點
        # 簡單策略: 假設第 1440 分鐘(隔天0點)的需求等於第 0 分鐘的需求 (循環假設)
        if xp[-1] < self.SIMULATION_STEPS - 1:
            xp = np.append(xp, self.SIMULATION_STEPS)
            fp = np.append(fp, fp[0])

        # 2. 執行線性插值 (Linear Interpolation)
        # 目標: 產生 0 到 86399 秒的每一秒需求
        logger.info(f"Interpolating demand from {len(df_demand)} points to {self.SIMULATION_STEPS} seconds...")
        
        x_target = np.arange(self.SIMULATION_STEPS)
        d_t_interpolated = np.interp(x_target, xp, fp)

        # 3. 單位轉換與機率計算 (Unit Conversion)
        # lambda(t) = D(t) / 3600
        # 物理意義: 每秒有一輛車到達的期望值 (對於 Poisson 過程，這就是 lambda)
        lambda_t = d_t_interpolated / 3600.0

        # 4. 存檔 (Saving)
        # 儲存為 numpy array (.npy) 以便後續 Python 生成器快速讀取
        npy_path = os.path.join(self.output_dir, 'baseline_arrival_rate.npy')
        np.save(npy_path, lambda_t)
        
        # 儲存為 CSV 以便人類檢查 (每秒一筆太長，我們存每 60 秒一筆的採樣作為驗證)
        csv_path = os.path.join(self.output_dir, 'baseline_arrival_rate_check.csv')
        df_check = pd.DataFrame({
            'Second': x_target,
            'Demand_VehHr': d_t_interpolated,
            'Lambda_Sec': lambda_t
        })
        # 為了節省空間，CSV 只存每分鐘的快照，但 NPY 是全秒級的
        df_check.iloc[::60].to_csv(csv_path, index=False)

        logger.info(f"Probability construction complete.")
        logger.info(f"Binary data saved to {npy_path}")
        logger.info(f"Check file saved to {csv_path}")

        # 5. 統計與驗證 (Validation)
        self._print_stats(lambda_t, d_t_interpolated)

    def _print_stats(self, lambda_t, d_t):
        """
        輸出物理意義檢查
        """
        total_vehicles = np.sum(lambda_t)
        max_lambda = np.max(lambda_t)
        mean_lambda = np.mean(lambda_t)
        
        # 計算理論最小車頭時距 (Minimum Headway) at Peak
        # 如果 lambda = 0.5 (1800 veh/hr), min_headway = 2 sec
        min_headway = 1.0 / max_lambda if max_lambda > 0 else float('inf')

        print("-" * 60)
        print("Baseline Probability Construction Summary")
        print("-" * 60)
        print(f"Total Simulation Duration: {len(lambda_t)} seconds (24 hours)")
        print(f"Total Expected Vehicles:   {int(total_vehicles)}")
        print("-" * 60)
        print(f"Arrival Rate Statistics (Lambda):")
        print(f"  Mean: {mean_lambda:.4f} veh/sec")
        print(f"  Max:  {max_lambda:.4f} veh/sec (approx. {d_t.max():.2f} veh/hr)")
        print(f"  Min:  {np.min(lambda_t):.4f} veh/sec")
        print("-" * 60)
        print(f"Physical Consistency Check:")
        print(f"  At peak demand, a vehicle arrives every {min_headway:.2f} seconds.")
        if max_lambda > 1.0:
            print("  WARNING: Max Lambda > 1.0. This means > 3600 veh/hr.")
            print("  Physical interpretation: Multiple vehicles arriving in the SAME second.")
            print("  (This is handled by Poisson generation, but indicates extreme congestion).")
        else:
            print("  Lambda is within valid single-lane flow range (< 1.0).")
        print("-" * 60)

if __name__ == "__main__":
    builder = BaselineProbabilityBuilder()
    builder.execute()
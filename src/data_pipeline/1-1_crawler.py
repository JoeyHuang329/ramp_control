import os
import requests
import logging
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_fixed

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='crawler.log'
)
logger = logging.getLogger(__name__)

class HistoryCrawler:
    def __init__(self, base_dir='data/raw', max_workers=8):
        self.base_dir = base_dir
        self.max_workers = max_workers
        # P105 定義的基礎 URL [cite: 2124]
        self.base_url = "https://tisvcloud.freeway.gov.tw/history/motc20/VD"
        
        if not os.path.exists(self.base_dir):
            os.makedirs(self.base_dir)

    def generate_target_list(self, year=2025, month=11, start_hour=6, end_hour=10):
        """
        生成需要下載的任務列表
        條件：平日 (Mon-Fri), 06:00 - 10:00
        """
        tasks = []
        
        # 設定日期範圍: 2025/11/01 - 2025/11/30
        start_date = datetime(year, month, 1)
        # 簡單處理：往後推32天肯定跨月，再切回來
        for i in range(32):
            current_date = start_date + timedelta(days=i)
            if current_date.month != month:
                break
            
            # 排除週末 (0=Mon, 4=Fri, 5=Sat, 6=Sun)
            if current_date.weekday() > 4:
                continue

            date_str = current_date.strftime("%Y%m%d")
            
            # 生成每分鐘的檔案連結
            # P105 格式: .../20251101/VDLive_0600.xml.gz [cite: 2130]
            for h in range(start_hour, end_hour): # 6, 7, 8, 9 (不含10點整，或依需求含10點)
                for m in range(60):
                    time_str = f"{h:02d}{m:02d}"
                    file_name = f"VDLive_{time_str}.xml.gz"
                    
                    # 目標 URL
                    url = f"{self.base_url}/{date_str}/{file_name}"
                    
                    # 本地儲存路徑 (按日期分資料夾，比較整齊)
                    save_dir = os.path.join(self.base_dir, date_str)
                    save_path = os.path.join(save_dir, file_name)
                    
                    tasks.append({
                        'url': url,
                        'save_path': save_path,
                        'save_dir': save_dir
                    })
        return tasks

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
    def download_file(self, task):
        """
        下載單一檔案，具備重試機制
        """
        if not os.path.exists(task['save_dir']):
            os.makedirs(task['save_dir'], exist_ok=True)

        # 如果檔案已存在且大小不為0，跳過 (續傳功能)
        if os.path.exists(task['save_path']) and os.path.getsize(task['save_path']) > 0:
            return "Skipped"

        response = requests.get(task['url'], stream=True, timeout=10)
        if response.status_code == 200:
            with open(task['save_path'], 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            return "Downloaded"
        elif response.status_code == 404:
            # 某些特定分鐘可能沒有資料，這是正常的
            return "Not Found"
        else:
            raise Exception(f"Status {response.status_code}")

    def run(self):
        logger.info("Generating download tasks...")
        tasks = self.generate_target_list()
        logger.info(f"Total files to download: {len(tasks)}")
        
        print(f"開始下載 2025/11 平日 06:00-10:00 的 VD 資料，共 {len(tasks)} 個檔案...")
        
        # 使用 ThreadPoolExecutor 並發下載
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 建立 Future 物件
            futures = [executor.submit(self.download_file, task) for task in tasks]
            
            # 使用 tqdm 顯示統一進度條
            results = {
                "Downloaded": 0,
                "Skipped": 0,
                "Not Found": 0,
                "Error": 0
            }
            
            for future in tqdm(as_completed(futures), total=len(tasks), unit="file"):
                try:
                    res = future.result()
                    results[res] += 1
                except Exception as e:
                    results["Error"] += 1
                    logger.error(f"Download failed: {e}")

        print("\n下載完成報告:")
        print(f"成功下載: {results['Downloaded']}")
        print(f"已存在(跳過): {results['Skipped']}")
        print(f"404找不到: {results['Not Found']}")
        print(f"錯誤: {results['Error']}")

if __name__ == "__main__":
    crawler = HistoryCrawler()
    crawler.run()
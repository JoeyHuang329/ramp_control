import os
import requests
import gzip
import shutil
import logging
from tenacity import retry, stop_after_attempt, wait_fixed

# 設定 Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/static_crawler.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class StaticTopologyCrawler:
    """
    P101-2 子任務 2.0: 靜態拓撲爬蟲
    負責下載並解壓縮 VD 靜態資訊 (VD.xml)，作為路網建構的基礎。
    參照 P105 第 7 頁與第 27 頁規格。
    """

    def __init__(self, output_dir='data/raw'):
        self.output_dir = output_dir
        # P105 歷史資料庫基礎 URL
        self.base_url = "https://tisvcloud.freeway.gov.tw/history/motc20/VD"
        
        os.makedirs(self.output_dir, exist_ok=True)
        # 確保 logs 目錄存在
        os.makedirs("logs", exist_ok=True)

    def fetch_static_topology(self, target_date="20251101"):
        """
        下載指定日期的 VD 靜態檔案 (VD_0000.xml.gz)
        :param target_date: 格式 YYYYMMDD，預設為 20251101 (確保與動態資料時期一致)
        """
        # P105 第 27 頁定義的檔名格式: VD_0000.xml.gz
        file_name_gz = "VD_0000.xml.gz"
        file_name_xml = "VD_0000.xml"
        
        # 組合 URL: .../20251101/VD_0000.xml.gz
        url = f"{self.base_url}/{target_date}/{file_name_gz}"
        
        save_path_gz = os.path.join(self.output_dir, file_name_gz)
        save_path_xml = os.path.join(self.output_dir, file_name_xml)

        logger.info(f"Preparing to download static topology from: {url}")

        if os.path.exists(save_path_xml):
            logger.info(f"✅ Static file {file_name_xml} already exists. Skipping download.")
            return

        try:
            # 1. 下載 .gz 檔
            self._download_file(url, save_path_gz)
            
            # 2. 解壓縮為 .xml
            logger.info(f"Extracting {file_name_gz} to {file_name_xml}...")
            with gzip.open(save_path_gz, 'rb') as f_in:
                with open(save_path_xml, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            
            # 3. 清理 .gz 檔 (可選，保留 XML 即可)
            # os.remove(save_path_gz)
            
            logger.info(f"V Successfully prepared static topology: {save_path_xml}")

        except Exception as e:
            logger.error(f"X Failed to fetch static topology: {e}")
            # 失敗時清理殘留檔案
            if os.path.exists(save_path_gz): os.remove(save_path_gz)
            if os.path.exists(save_path_xml): os.remove(save_path_xml)

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(5))
    def _download_file(self, url, save_path):
        """
        執行下載，包含重試機制
        """
        response = requests.get(url, stream=True, timeout=30)
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            logger.info("Download completed.")
        elif response.status_code == 404:
            raise FileNotFoundError(f"File not found on server: {url}")
        else:
            raise ConnectionError(f"HTTP Error {response.status_code} for {url}")

if __name__ == "__main__":
    # 使用 2025/11/01 的靜態檔來代表整個 11 月的路網結構
    crawler = StaticTopologyCrawler()
    crawler.fetch_static_topology(target_date="20251101")
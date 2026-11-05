"""階段 1b：全市場下載（DESIGN §12.5）。

用法（專案根目錄）：.\\.venv\\Scripts\\python.exe scripts\\download.py [--limit N]
結束碼：0 全部完成、2 因額度或維護停止（重跑即續抓）、1 其他錯誤。
"""
import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from loguru import logger as finmind_logger

from fv import config, fetch
from fv.universe import load_universe


def setup_logging():
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(config.RAW_DIR / "_download.log", encoding="utf-8")],
    )
    # FinMind 套件每次請求都會用 loguru 印一行，關掉以免洗掉進度
    finmind_logger.remove()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="只抓前 N 檔，用來小量試跑")
    args = parser.parse_args(argv)
    setup_logging()

    try:
        token = config.get_token()
    except RuntimeError as e:
        print(e)
        return 1
    if fetch.in_maintenance(datetime.now()):
        print("FinMind 週日 00:00–07:00 維護中，請 07:00 後再執行")
        return 2

    stock_ids = load_universe()["stock_id"].tolist()[:args.limit]
    client = fetch.finmind_client(token)
    end = datetime.now().strftime("%Y-%m-%d")
    report = fetch.fetch_universe(client, stock_ids, list(config.DATASETS), config.START_DATE, end)

    failures = config.RAW_DIR / "_failures.csv"
    if report.failed:
        pd.DataFrame(report.failed, columns=["stock_id", "dataset", "error"]).to_csv(
            failures, index=False, encoding="utf-8-sig")
    elif failures.exists():
        failures.unlink()

    print(f"\n本次完成 {len(report.done)} 檔、已在快取 {len(report.skipped)} 檔、"
          f"失敗 {len(report.failed)} 項、剩下 {len(report.remaining)} 檔")
    if report.failed:
        print(f"失敗清單：{failures}（重跑會自動重試）")
    if report.stopped:
        print(f"{report.stop_reason}，稍後重跑即可續抓")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

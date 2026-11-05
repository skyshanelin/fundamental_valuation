"""FinMind 下載與快取（DESIGN §10、§12）。

一家公司一個 parquet；檔案存在就視為已下載。中斷或撞到額度上限後重跑即可續抓。
"""
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from fv import config

log = logging.getLogger(__name__)


class QuotaExceeded(Exception):
    """FinMind 回報已達請求額度上限。"""


def finmind_client(token, loader=None):
    """把 FinMind DataLoader 包成 client(dataset, data_id, start_date, end_date) -> DataFrame。

    例外訊息會把 token 換成 ***，額度上限轉成 QuotaExceeded。
    """
    if loader is None:
        from FinMind.data import DataLoader
        loader = DataLoader()
    loader.login_by_token(api_token=token)

    def client(dataset, data_id, start_date, end_date):
        try:
            return loader.get_data(dataset=dataset, data_id=data_id,
                                   start_date=start_date, end_date=end_date)
        except Exception as e:
            # 先用原始訊息判斷額度，再遮蔽 token；反過來的話遮蔽可能破壞關鍵字
            quota = "upper limit" in str(e)
            message = str(e).replace(token, "***")
            if quota:
                raise QuotaExceeded(message) from None
            raise RuntimeError(message) from None

    return client


def raw_path(dataset, stock_id, root=config.RAW_DIR):
    return Path(root) / config.DATASETS[dataset] / f"{stock_id}.parquet"


def fetch_stock(client, dataset, stock_id, start, end, root=config.RAW_DIR):
    """下載一家公司的一個 dataset；檔案已存在就不送請求。"""
    path = raw_path(dataset, stock_id, root)
    if path.exists():
        return path
    df = client(dataset, stock_id, start, end)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 先寫 .tmp 再改名，中斷時不會留下被當成「已完成」的半個檔案
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


class RateLimiter:
    """滑動一小時視窗內最多 max_per_hour 次請求（免費額度約 600，留 50 次餘裕）。"""

    def __init__(self, max_per_hour=550, clock=time.monotonic, sleep=time.sleep):
        self.max_per_hour = max_per_hour
        self.clock = clock
        self.sleep = sleep
        self.sent = deque()

    def wait(self):
        now = self.clock()
        while self.sent and now - self.sent[0] >= 3600:
            self.sent.popleft()
        if len(self.sent) >= self.max_per_hour:
            self.sleep(self.sent[0] + 3600 - now)
            self.sent.popleft()
        self.sent.append(self.clock())


def in_maintenance(moment):
    """FinMind 每週日 00:00–07:00 維護。"""
    return moment.weekday() == 6 and moment.hour < 7


@dataclass
class FetchReport:
    done: list = field(default_factory=list)       # 這次有抓、且全部成功的股票
    skipped: list = field(default_factory=list)    # 所有 dataset 都已在快取的股票
    remaining: list = field(default_factory=list)  # 停止時尚未處理完的股票
    failed: list = field(default_factory=list)     # (stock_id, dataset, 錯誤訊息)
    stopped: bool = False
    stop_reason: str = ""


def fetch_universe(client, stock_ids, datasets, start, end, root=config.RAW_DIR,
                   limiter=None, now=datetime.now):
    """外圈逐檔、內圈逐 dataset 下載。

    撞到額度上限或進入維護時段就整批停止；其他錯誤記入 failed 後繼續。
    """
    limiter = limiter or RateLimiter()
    report = FetchReport()
    total = len(stock_ids)
    for i, stock_id in enumerate(stock_ids):
        fetched = errors = 0
        for dataset in datasets:
            if raw_path(dataset, stock_id, root).exists():
                continue
            if in_maintenance(now()):
                return _stop(report, stock_ids[i:], "FinMind 週日 00:00–07:00 維護")
            limiter.wait()
            try:
                fetch_stock(client, dataset, stock_id, start, end, root)
                fetched += 1
            except QuotaExceeded:
                return _stop(report, stock_ids[i:], "撞到額度上限")
            except Exception as e:
                errors += 1
                report.failed.append((stock_id, dataset, str(e)))
                log.warning("[%d/%d] %s %s 失敗：%s", i + 1, total, stock_id, dataset, e)
        if errors:
            continue
        if fetched:
            report.done.append(stock_id)
            log.info("[%d/%d] %s 完成", i + 1, total, stock_id)
        else:
            report.skipped.append(stock_id)
    return report


def _stop(report, remaining, reason):
    report.stopped = True
    report.stop_reason = reason
    report.remaining = list(remaining)
    log.warning("%s，停止：完成 %d、剩 %d", reason, len(report.done), len(report.remaining))
    return report


def fetch_all(client, dataset, stock_ids, start, end, root=config.RAW_DIR,
              limiter=None, now=datetime.now):
    """單一 dataset 的 fetch_universe。"""
    return fetch_universe(client, stock_ids, [dataset], start, end, root, limiter, now)

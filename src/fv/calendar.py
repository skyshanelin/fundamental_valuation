"""財報季度 → 市值日（DESIGN §1）。"""
import shutil

import pandas as pd

from fv import config

# 季度 → (年份位移, 月, 日)：財報法定公布截止日
DEADLINES = {1: (0, 5, 15), 2: (0, 8, 14), 3: (0, 11, 14), 4: (1, 3, 31)}


def deadline(year, quarter):
    shift, month, day = DEADLINES[quarter]
    return pd.Timestamp(year + shift, month, day)


def target_date(year, quarter, trading_days):
    """截止日「之後」的第一個交易日；超出交易日曆時回傳 None。"""
    i = trading_days.searchsorted(deadline(year, quarter), side="right")
    return trading_days[i] if i < len(trading_days) else None


def load_trading_days():
    """讀 data/raw/trading_date.parquet；第一次使用時從 data/probe/（probe_1a.py 產生）複製過來。"""
    path = config.RAW_DIR / "trading_date.parquet"
    if not path.exists():
        shutil.copy(config.DATA_DIR / "probe" / "trading_date.parquet", path)
    return pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(path)["date"])).sort_values()

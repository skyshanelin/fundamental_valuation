"""月營收特徵（DESIGN §12.6）。

只用「法定公布截止日（次月 10 日）早於市值日」的月份。create_time 缺值多且有事後重抓的日期，不使用。
"""
import numpy as np
import pandas as pd

FEATURES = ["rev_3m", "rev_3m_yoy", "rev_12m"]
MAX_STALE_MONTHS = 2


def month_index(year, month):
    return year * 12 + month - 1


def revenue_series(raw):
    """月營收 → Series(index=月份序號)，附上每月的法定公布日。"""
    if raw.empty:
        return pd.Series(dtype=float), pd.DatetimeIndex([])
    df = raw.drop_duplicates(["revenue_year", "revenue_month"], keep="last")
    idx = month_index(df["revenue_year"].astype(int), df["revenue_month"].astype(int))
    s = pd.Series(df["revenue"].astype(float).to_numpy(), index=idx.to_numpy()).sort_index()
    # 月份序號 i 的營收在「i+1 月的 10 日」公布
    due = pd.to_datetime({"year": (s.index + 1) // 12, "month": (s.index + 1) % 12 + 1, "day": 10})
    return s, pd.DatetimeIndex(due)


def revenue_features(raw, target_date, series=None):
    """回傳 {rev_3m, rev_3m_yoy, rev_12m}；series 可傳入 revenue_series(raw) 的結果以免重算。"""
    s, due = series if series is not None else revenue_series(raw)
    nan = dict.fromkeys(FEATURES, np.nan)
    available = s[due < target_date]
    if available.empty:
        return nan
    latest = available.index.max()
    if month_index(target_date.year, target_date.month) - latest > MAX_STALE_MONTHS:
        return nan

    def total(end, n):
        return available.reindex(range(end - n + 1, end + 1)).sum(min_count=n)

    r3, r3_last_year = total(latest, 3), total(latest - 12, 3)
    return {
        "rev_3m": r3,
        "rev_3m_yoy": r3 / r3_last_year - 1 if r3_last_year > 0 else np.nan,
        "rev_12m": total(latest, 12),
    }

"""市值 = 收盤價 × 發行股數（DESIGN §4、§12.6）。"""
import numpy as np
import pandas as pd

JUMP = 1.5           # 單日變動超過 ±50% 視為跳動
REVERT_WINDOW = 60   # 60 筆內回到原水準才視為資料錯誤
REVERT_TOL = 0.05
MAX_SHARE_GAP_DAYS = 30
MAX_CLOSE_BACK = 5   # 停牌時最多往前找 5 個交易日
PAR_VALUE = 10
SUSPECT_RATIO = 2.0


def clean_shares(sh):
    """股權資料 → Series(index=日期, 發行股數)，清掉跳動後又回到原水準的區段。"""
    if sh.empty:  # 查無資料時快取的是沒有欄位的空檔
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    s = (sh.assign(date=pd.to_datetime(sh["date"])).sort_values("date")
           .set_index("date")["NumberOfSharesIssued"].astype(float))
    s = s[s > 0]
    values = s.to_numpy()
    keep = np.ones(len(values), dtype=bool)
    prev, i = (values[0] if len(values) else None), 1
    while i < len(values):
        ratio = values[i] / prev
        if ratio > JUMP or ratio < 1 / JUMP:
            back = next((j for j in range(i + 1, min(i + REVERT_WINDOW, len(values)))
                         if abs(values[j] / prev - 1) <= REVERT_TOL), None)
            if back is not None:
                keep[i:back] = False
                i = back
                continue
        prev = values[i]
        i += 1
    return s[keep]


def implied_shares(bs_wide):
    """資產負債表寬表 → Series(index=季末日, 普通股股本 ÷ 面額)。"""
    if "bs_OrdinaryShare" not in bs_wide:
        return pd.Series(dtype=float)
    end = pd.to_datetime({"year": bs_wide["year"], "month": bs_wide["quarter"] * 3, "day": 1}) + pd.offsets.MonthEnd(0)
    return pd.Series((bs_wide["bs_OrdinaryShare"] / PAR_VALUE).to_numpy(), index=end.to_numpy()).dropna().sort_index()


def shares_on(shares, implied, date):
    """回傳 (股數, 來源)：30 天內最近一筆股權資料，否則最近一季股本 ÷ 10。"""
    if not shares.empty:
        before = shares[shares.index <= date]
        if not before.empty and (date - before.index[-1]).days <= MAX_SHARE_GAP_DAYS:
            return before.iloc[-1], "shareholding"
    if not implied.empty:
        before = implied[implied.index <= date]
        if not before.empty:
            return before.iloc[-1], "capital_stock"
    return np.nan, None


def is_suspect(shares, implied, date):
    """股數與股本推算值相差超過 2 倍。"""
    if implied.empty:
        return False
    before = implied[implied.index <= date]
    if before.empty or not shares > 0:
        return False
    ratio = shares / before.iloc[-1]
    return bool(ratio > SUSPECT_RATIO or ratio < 1 / SUSPECT_RATIO)


def close_on(close, date, trading_days):
    """市值日收盤價；當天沒成交時往前找 5 個交易日內最近一筆，否則 NaN。"""
    if close.empty:
        return np.nan
    before = close[close.index <= date]
    if before.empty:
        return np.nan
    missed = trading_days.searchsorted(date, "right") - trading_days.searchsorted(before.index[-1], "right")
    return before.iloc[-1] if missed <= MAX_CLOSE_BACK else np.nan


def validate(table, threshold=0.01):
    """table 需有 market_cap、reference_market_cap 兩欄（同單位）。回傳 (table, 中位數, 是否通過)。"""
    table = table.assign(log_err=np.abs(np.log(table["market_cap"] / table["reference_market_cap"])))
    median = table["log_err"].median()
    return table, median, bool(median < threshold)

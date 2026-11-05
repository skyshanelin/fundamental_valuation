"""組出「公司 × 季」寬表 data/processed/panel.parquet（DESIGN §10、§12）。"""
import re
from collections import Counter

import numpy as np
import pandas as pd

from fv import config
from fv.calendar import target_date
from fv.market_value import clean_shares, close_on, implied_shares, is_suspect, shares_on
from fv.revenue import revenue_features, revenue_series
from fv.statements import BS_ITEMS, CF_ITEMS, IS_ITEMS, KEYS, add_ttm, decumulate, to_wide

FIRST_YEAR = 2015
FEATURE_PREFIXES = ("is_", "bs_", "cf_", "rev_")
# 由股價算出的欄位不得當特徵（DESIGN §7）
FORBIDDEN = re.compile(r"(^|_)(PER|PBR|PSR)($|_)|DividendYield|[Pp]rice|[Cc]lose|[Mm]arket")
TARGET_COLUMNS = {"log_mcap": "log_market_cap", "log_pb": "log_pb"}


def feature_columns(panel):
    return [c for c in panel.columns if c.startswith(FEATURE_PREFIXES)]


def read(root, folder, stock_id):
    return pd.read_parquet(root / folder / f"{stock_id}.parquet")


def stock_statements(root, stock_id):
    """三大財報合併成一家公司的寬表（以損益表的季度為主）；回傳 (寬表, 資產負債表) 或 None。"""
    income = to_wide(read(root, "financial_statements", stock_id), "is_", IS_ITEMS)
    if income.empty:
        return None
    income = add_ttm(income, [c for c in income.columns if c not in KEYS])
    balance = to_wide(read(root, "balance_sheet", stock_id), "bs_", BS_ITEMS)
    cash = to_wide(read(root, "cash_flows", stock_id), "cf_", CF_ITEMS)
    if not cash.empty:
        cash_cols = [c for c in cash.columns if c not in KEYS]
        cash = add_ttm(decumulate(cash, cash_cols), cash_cols)
    wide = income
    for other in (balance, cash):
        if not other.empty:
            wide = wide.merge(other, on=KEYS, how="left")
    return wide, balance


def build_stock(root, stock_id, trading_days, report):
    statements = stock_statements(root, stock_id)
    if statements is None:
        report["no_statements"] += 1
        return None
    wide, balance = statements
    wide = wide[wide["year"] >= FIRST_YEAR].copy()
    wide["target_date"] = [target_date(y, q, trading_days) for y, q in zip(wide["year"], wide["quarter"])]
    beyond = wide["target_date"].isna()
    report["dropped_beyond_calendar"] += int(beyond.sum())
    wide = wide[~beyond]
    if wide.empty:
        return None

    price = read(root, "price", stock_id)
    close = (pd.Series(price["close"].astype(float).to_numpy(), index=pd.to_datetime(price["date"]))
             if not price.empty else pd.Series(dtype=float))
    close = close[close > 0].sort_index()
    shares = clean_shares(read(root, "shareholding", stock_id))
    implied = implied_shares(balance) if not balance.empty else pd.Series(dtype=float)
    revenue = revenue_series(read(root, "month_revenue", stock_id))

    rows = []
    for date in wide["target_date"]:
        n, source = shares_on(shares, implied, date)
        row = {"close": close_on(close, date, trading_days), "shares": n, "shares_source": source,
               "shares_suspect": is_suspect(n, implied, date) if source == "shareholding" else False}
        row.update(revenue_features(None, date, series=revenue))
        rows.append(row)
    extra = pd.DataFrame(rows, index=wide.index)
    return pd.concat([wide, extra], axis=1)


def build_panel(universe, trading_days, root=config.RAW_DIR):
    """回傳 (panel, report)。report 記錄各原因丟掉的列數。"""
    report = Counter()
    frames = []
    for stock_id, industry in zip(universe["stock_id"], universe["industry"]):
        df = build_stock(root, stock_id, trading_days, report)
        if df is not None:
            frames.append(df.assign(industry=industry))
    panel = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=KEYS)

    if not panel.empty:
        no_close = panel["close"].isna()
        no_shares = panel["shares"].isna() & ~no_close
        report["dropped_no_close"] += int(no_close.sum())
        report["dropped_no_shares"] += int(no_shares.sum())
        panel = panel[~no_close & ~no_shares].copy()
    if panel.empty:
        return panel, report

    panel["market_cap"] = panel["close"] * panel["shares"]
    panel["log_market_cap"] = np.log(panel["market_cap"])
    equity = panel.get("bs_EquityAttributableToOwnersOfParent", pd.Series(np.nan, index=panel.index))
    panel["log_pb"] = np.log(panel["market_cap"] / equity.where(equity > 0))

    meta = ["stock_id", "industry", "year", "quarter", "target_date"]
    target = ["close", "shares", "shares_source", "shares_suspect", "market_cap", "log_market_cap", "log_pb"]
    panel = panel[meta + target + sorted(feature_columns(panel))].reset_index(drop=True)
    report["rows"] = len(panel)
    report["stocks"] = panel["stock_id"].nunique()
    report["shares_from_capital_stock"] = int((panel["shares_source"] == "capital_stock").sum())
    report["shares_suspect"] = int(panel["shares_suspect"].sum())
    return panel, report

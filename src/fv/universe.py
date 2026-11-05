"""股票清單：上市、排除金融與非普通股，每檔一個產業別（DESIGN §12.2、§12.5）。"""
import pandas as pd

from fv import config

EXCLUDED_INDUSTRIES = {"金融保險", "ETF", "存託憑證", "創新板股票", "創新版股票"}
# 大類產業：同一檔另有細類時改用細類
UMBRELLA_INDUSTRIES = {"電子工業", "化學生技醫療"}


def load_universe(info=None):
    if info is None:
        info = pd.read_parquet(config.RAW_DIR / "stock_info.parquet")
    df = info[(info["type"] == "twse") & info["stock_id"].str.fullmatch(r"[1-9]\d{3}")]

    excluded = df.loc[df["industry_category"].isin(EXCLUDED_INDUSTRIES), "stock_id"]
    df = df[~df["stock_id"].isin(excluded)]

    specific = df[~df["industry_category"].isin(UMBRELLA_INDUSTRIES)]
    umbrella_only = df[~df["stock_id"].isin(specific["stock_id"])]
    df = pd.concat([specific, umbrella_only])

    # 產業改名時取最新一列；日期缺值排最前面，不會被選中
    df = df.assign(date=pd.to_datetime(df["date"], errors="coerce"))
    df = df.sort_values(["stock_id", "date"], na_position="first").groupby("stock_id").tail(1)
    return (df.rename(columns={"industry_category": "industry"})
              [["stock_id", "stock_name", "industry"]].reset_index(drop=True))

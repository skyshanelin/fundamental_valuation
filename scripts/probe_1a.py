"""階段 1a 試抓：驗證 DESIGN §9 三項、實測檔案大小、確認現金流量表是否為累計數。

共約 20 次 FinMind 請求。結果印在畫面上，同時存到 data/probe/probe_1a.txt。
用法（專案根目錄）：.\\.venv\\Scripts\\python.exe scripts\\probe_1a.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from fv import config, fetch

PROBE_DIR = config.DATA_DIR / "probe"
STOCKS = ["2330", "2317"]
END_DATE = pd.Timestamp.today().strftime("%Y-%m-%d")
ONE_DAY = "2024-05-16"  # 2024 Q1 截止日 5/15 後第一個交易日

lines = []


def out(text=""):
    print(text)
    lines.append(str(text))


def try_request(label, func):
    """執行一次請求；失敗時只記錄訊息（client 已遮蔽 token），不中斷其他項目。"""
    try:
        return func()
    except fetch.QuotaExceeded as e:
        out(f"[{label}] 額度上限，整個試抓停止：{e}")
        raise
    except Exception as e:
        out(f"[{label}] 失敗：{e}")
        return None


def describe(label, df):
    if df is None:
        return
    if df.empty:
        out(f"[{label}] 0 列")
        return
    dates = f"，日期 {df['date'].min()} ~ {df['date'].max()}" if "date" in df else ""
    out(f"[{label}] {len(df)} 列{dates}")
    out(f"    欄位：{list(df.columns)}")


def main():
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    from FinMind.data import DataLoader
    loader = DataLoader()
    client = fetch.finmind_client(config.get_token(), loader=loader)  # 請求 1：登入

    out("== §9-3 額度 ==")
    out(f"每小時上限：{try_request('api_usage_limit', lambda: loader.api_usage_limit)}")  # 請求 2
    out(f"目前已用：{try_request('api_usage', lambda: loader.api_usage)}")  # 請求 3

    out("\n== 股票清單 ==")
    info = try_request("TaiwanStockInfo", lambda: client("TaiwanStockInfo", "", "", ""))  # 請求 4
    describe("TaiwanStockInfo", info)
    if info is not None and not info.empty:
        config.RAW_DIR.mkdir(parents=True, exist_ok=True)
        info.to_parquet(config.RAW_DIR / "stock_info.parquet", index=False)
        twse = info[info["type"] == "twse"]
        common = twse[twse["stock_id"].str.fullmatch(r"\d{4}")]
        out(f"    上市 4 碼：{common['stock_id'].nunique()} 檔；"
            f"排除金融保險業後：{common[common['industry_category'] != '金融保險業']['stock_id'].nunique()} 檔")
        out(f"    產業別：{sorted(common['industry_category'].unique())}")

    out("\n== 下市公司 ==")
    delist = try_request("TaiwanStockDelisting", lambda: client("TaiwanStockDelisting", "", "2015-01-01", END_DATE))  # 請求 5
    describe("TaiwanStockDelisting", delist)

    out("\n== 交易日 ==")
    days = try_request("TaiwanStockTradingDate", lambda: client("TaiwanStockTradingDate", "", "2015-01-01", END_DATE))  # 請求 6
    describe("TaiwanStockTradingDate", days)
    if days is not None and not days.empty:
        days.to_parquet(PROBE_DIR / "trading_date.parquet", index=False)

    out("\n== §9-1 官方市值（2330）==")
    mv = try_request("TaiwanStockMarketValue", lambda: client("TaiwanStockMarketValue", "2330", "2024-01-01", "2024-12-31"))  # 請求 7
    describe("TaiwanStockMarketValue", mv)
    if mv is not None and not mv.empty:
        mv.to_parquet(PROBE_DIR / "market_value_2330.parquet", index=False)

    out(f"\n== §9-3 單日全市場（{ONE_DAY}）==")
    day = try_request("TaiwanStockPrice 全市場", lambda: client("TaiwanStockPrice", "", ONE_DAY, ONE_DAY))  # 請求 8
    describe("TaiwanStockPrice 全市場", day)
    if day is not None and not day.empty:
        out(f"    股票數：{day['stock_id'].nunique()}")

    # 請求 9–20：2 檔 × 6 個 dataset，存進正式快取 data/raw/
    out("\n== 個股下載與檔案大小 ==")
    for stock_id in STOCKS:
        for dataset in config.DATASETS:
            path = try_request(f"{dataset} {stock_id}", lambda: fetch.fetch_stock(
                client, dataset, stock_id, config.START_DATE, END_DATE))
            if path is None:
                continue
            df = pd.read_parquet(path)
            out(f"[{dataset} {stock_id}] {len(df)} 列，{path.stat().st_size / 1024:.1f} KB")
            if stock_id == "2330":
                out(f"    欄位：{list(df.columns)}")

    out("\n== §9-2 發行股數欄位（2330 shareholding）==")
    sh = config.RAW_DIR / "shareholding" / "2330.parquet"
    if sh.exists():
        df = pd.read_parquet(sh)
        col = "NumberOfSharesIssued"
        out(f"含 {col}：{col in df.columns}")
        if col in df.columns:
            out(df[["date", col]].tail(3).to_string(index=False))

    out("\n== 現金流量表是否為年初累計（2330，2023 年各季）==")
    cf = config.RAW_DIR / "cash_flows" / "2330.parquet"
    if cf.exists():
        df = pd.read_parquet(cf)
        ops = df[df["date"].str.startswith("2023") & df["type"].str.contains("Operating", case=False)]
        out(ops[["date", "type", "value"]].to_string(index=False))

    out("\n== 損益表是否為單季（2330，2023 年各季營收）==")
    fs = config.RAW_DIR / "financial_statements" / "2330.parquet"
    if fs.exists():
        df = pd.read_parquet(fs)
        rev = df[df["date"].str.startswith("2023") & (df["type"] == "Revenue")]
        out(rev[["date", "type", "value"]].to_string(index=False))

    (PROBE_DIR / "probe_1a.txt").write_text("\n".join(lines), encoding="utf-8")
    out(f"\n結果已存到 {PROBE_DIR / 'probe_1a.txt'}")


if __name__ == "__main__":
    main()

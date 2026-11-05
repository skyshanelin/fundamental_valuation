"""階段 1c：市值驗證（DESIGN §4、§12.6）。

第一次執行：產生 data/validation/twse_mcap.csv 範本，並對 panel 做全面的股數自我檢查（不連網）。
填好範本後再執行：用 FinMind 抓各列日期的收盤價（每列 1 次請求），算出市值並與對照值比對。
用法（專案根目錄）：.\\.venv\\Scripts\\python.exe scripts\\validate_mcap.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

from fv import config, fetch
from fv.market_value import clean_shares, implied_shares, shares_on, validate
from fv.statements import BS_ITEMS, to_wide
from fv.universe import load_universe

REFERENCE = config.DATA_DIR / "validation" / "twse_mcap.csv"
# 大型股、傳產、有減資紀錄（1472）、由上櫃轉上市（1563）
STOCKS = ["2330", "2317", "2454", "1101", "2603", "2412", "1216", "1472", "1563", "2707"]


def self_check():
    """panel 每列的股數 vs 同季資產負債表「普通股股本 ÷ 10」。"""
    panel = pd.read_parquet(config.PROCESSED_DIR / "panel.parquet")
    rows = panel[(panel["shares_source"] == "shareholding") & (panel["bs_OrdinaryShare"] > 0)]
    err = np.abs(np.log(rows["shares"] / (rows["bs_OrdinaryShare"] / 10)))
    print("== 自我檢查：股權資料股數 vs 股本 ÷ 10 ==")
    print(f"比對 {len(rows)} 列；|log 差| 中位數 {err.median():.4f}；"
          f"超過 1%：{(err > 0.01).mean():.1%}；超過 10%：{(err > np.log(1.1)).mean():.1%}；"
          f"超過 2 倍：{(err > np.log(2)).mean():.2%}")
    print("（差異來自季末到市值日之間的增減資，以及面額不是 10 元的公司）\n")


def write_template():
    names = load_universe().set_index("stock_id")["stock_name"]
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"stock_id": STOCKS, "stock_name": [names.get(s, "") for s in STOCKS],
                  "date": "", "market_cap_yi": ""}).to_csv(REFERENCE, index=False, encoding="utf-8-sig")
    print(f"已產生範本 {REFERENCE}")
    print("請填入 date（YYYY-MM-DD，同一個交易日）與 market_cap_yi（市值，單位億元），存檔後再執行一次。")


def compare():
    ref = pd.read_csv(REFERENCE, dtype={"stock_id": str}, encoding="utf-8-sig").dropna(subset=["date", "market_cap_yi"])
    if ref.empty:
        print(f"{REFERENCE} 還沒填寫 date 與 market_cap_yi")
        return 1
    client = fetch.finmind_client(config.get_token())
    out = []
    for r in ref.itertuples():
        date = pd.Timestamp(r.date)
        price = client("TaiwanStockPrice", r.stock_id, r.date, r.date)
        close = float(price["close"].iloc[0]) if not price.empty else np.nan
        shares = clean_shares(pd.read_parquet(config.RAW_DIR / "shareholding" / f"{r.stock_id}.parquet"))
        balance = to_wide(pd.read_parquet(config.RAW_DIR / "balance_sheet" / f"{r.stock_id}.parquet"), "bs_", BS_ITEMS)
        n, source = shares_on(shares, implied_shares(balance), date)
        out.append({"stock_id": r.stock_id, "stock_name": r.stock_name, "date": r.date, "close": close,
                    "shares": n, "shares_source": source, "market_cap": close * n,
                    "reference_market_cap": float(r.market_cap_yi) * 1e8})
    table, median, passed = validate(pd.DataFrame(out))
    table["ours_yi"] = (table["market_cap"] / 1e8).round(0)
    table["ref_yi"] = (table["reference_market_cap"] / 1e8).round(0)
    print("== 與對照值比對 ==")
    print(table[["stock_id", "stock_name", "date", "close", "shares_source", "ours_yi", "ref_yi", "log_err"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nlog 誤差中位數 {median:.4f}（門檻 0.01）→ {'通過' if passed else '未通過，需回頭檢查股數來源'}")
    return 0 if passed else 2


def main():
    self_check()
    if not REFERENCE.exists():
        write_template()
        return 0
    return compare()


if __name__ == "__main__":
    sys.exit(main())

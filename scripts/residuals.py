r"""階段 4b 殘差分析：哪些公司被 LightGBM 持續高估、低估（DESIGN §15.1 Q45–Q47）。

讀 models/lgbm/results/predictions/lgbm_<target>.parquet（--stage test 的測試集預測），
殘差 = 實際 − 預測（正值 = 市場價格高於基本面估值，相對高估），先扣掉同季全體平均再排名。
扣除用到測試集資訊，只用於分析，不當成模型成績（Q46）。不訓練模型。
輸出 results/residuals_by_company_<target>.csv（每家公司一列，依相對殘差由高估到低估排序）。
用法（專案根目錄）：.\.venv\Scripts\python.exe scripts\residuals.py [--target log_mcap] [--min-quarters 8] [--top 20]
"""
import argparse
import sys

import numpy as np
import pandas as pd

from fv import config
from fv.analysis import lag_pairs, relative_residuals, safe_corr
from fv.universe import load_universe

ROOT = config.PROJECT_ROOT


def split_half(rows, companies):
    """前半段季度與後半段季度的公司平均相對殘差之相關：排名在兩段時間是否一致。"""
    periods = sorted(set(zip(rows["year"], rows["quarter"])))
    first = set(periods[: len(periods) // 2])
    in_first = [p in first for p in zip(rows["year"], rows["quarter"])]
    a = rows[in_first].groupby("stock_id")["rel_resid"].mean()
    b = rows[[not f for f in in_first]].groupby("stock_id")["rel_resid"].mean()
    both = companies.index.intersection(a.index).intersection(b.index)
    return safe_corr(a[both], b[both]), len(both), periods[0], periods[len(periods) // 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="log_mcap", choices=["log_mcap", "log_pb"])
    parser.add_argument("--min-quarters", type=int, default=8)
    parser.add_argument("--top", type=int, default=20, help="列出最高估、最低估各幾家")
    args = parser.parse_args()

    path = ROOT / "models" / "lgbm" / "results" / "predictions" / f"lgbm_{args.target}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，請先執行 models\\lgbm\\run.py --stage test")
    pred = pd.read_parquet(path).merge(load_universe(), on="stock_id", how="left")

    rows, companies = relative_residuals(pred, min_quarters=args.min_quarters)
    pairs = lag_pairs(rows, "rel_resid")
    pooled = safe_corr(pairs["prev"], pairs["curr"])
    half, n_half, p0, p1 = split_half(rows, companies)

    print(f"測試集 {len(rows)} 列、{rows['stock_id'].nunique()} 家；"
          f"季數 ≥ {args.min_quarters} 的公司 {len(companies)} 家")
    print(f"整體平均殘差（實際 − 預測）{rows['resid'].mean():+.3f}，扣掉同季平均後為 0")
    print(f"延續性：相鄰兩季相對殘差的相關 {pooled:.3f}（{len(pairs)} 對）；"
          f"各公司自相關中位數 {companies['autocorr'].median():.3f}")
    print(f"前後半段一致性：{p0[0]}Q{p0[1]} 起前半與 {p1[0]}Q{p1[1]} 起後半的"
          f"公司平均相對殘差相關 {half:.3f}（{n_half} 家）")
    print(f"公司平均相對殘差：標準差 {companies['mean_rel_resid'].std():.3f}；"
          f"|平均| > 0.5（約 1.65 倍）的公司 {int((companies['mean_rel_resid'].abs() > 0.5).sum())} 家")

    columns = ["stock_name", "industry", "n_quarters", "mean_rel_resid", "mean_resid", "autocorr"]
    show = companies[columns].rename(columns={"mean_rel_resid": "rel", "mean_resid": "raw", "n_quarters": "季數"})

    def fmt(v):
        return f"{v:+.3f}" if isinstance(v, float) and not np.isnan(v) else str(v)

    print(f"\n市場相對高估最多的 {args.top} 家（實際市值高於基本面估值）：")
    print(show.head(args.top).to_string(formatters={c: fmt for c in ("rel", "raw", "autocorr")}))
    print(f"\n市場相對低估最多的 {args.top} 家（實際市值低於基本面估值）：")
    print(show.tail(args.top).iloc[::-1].to_string(formatters={c: fmt for c in ("rel", "raw", "autocorr")}))

    out = companies.reset_index()
    out.insert(1, "rank_overvalued", np.arange(1, len(out) + 1))
    out = out[["stock_id", "rank_overvalued", *columns, "n_pairs"]]
    path_out = ROOT / "results" / f"residuals_by_company_{args.target}.csv"
    out.to_csv(path_out, index=False, float_format="%.4f", encoding="utf-8-sig")
    print(f"\nsave {path_out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

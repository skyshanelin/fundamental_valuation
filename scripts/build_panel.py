"""階段 1c：由 data/raw/ 建出 data/processed/panel.parquet（不連網）。

用法（專案根目錄）：.\\.venv\\Scripts\\python.exe scripts\\build_panel.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from fv import config
from fv.calendar import load_trading_days
from fv.panel import build_panel, feature_columns
from fv.universe import load_universe


def main():
    start = time.time()
    universe = load_universe()
    trading_days = load_trading_days()
    panel, report = build_panel(universe, trading_days)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(config.PROCESSED_DIR / "panel.parquet", index=False)

    features = feature_columns(panel)
    lines = [
        f"股票清單 {len(universe)} 家；交易日曆到 {trading_days[-1].date()}",
        f"panel：{report['rows']} 列、{report['stocks']} 家、{len(features)} 個特徵",
        f"季度範圍：{panel['year'].min()}Q{panel[panel.year == panel.year.min()].quarter.min()}"
        f" ~ {panel['year'].max()}Q{panel[panel.year == panel.year.max()].quarter.max()}",
        "",
        "丟掉的資料：",
        f"  沒有任何損益表的公司：{report['no_statements']} 家",
        f"  市值日超出交易日曆的季度：{report['dropped_beyond_calendar']} 列",
        f"  市值日前 5 個交易日內沒有收盤價：{report['dropped_no_close']} 列",
        f"  沒有股數：{report['dropped_no_shares']} 列",
        "",
        f"股數改用股本 ÷ 10：{report['shares_from_capital_stock']} 列",
        f"shares_suspect（與股本推算值差 2 倍以上）：{report['shares_suspect']} 列",
    ]
    suspect = panel[panel["shares_suspect"]]
    if not suspect.empty:
        lines.append("  " + ", ".join(sorted(suspect["stock_id"].unique())))
    lines += ["", "各特徵缺值比例（前 15 高）："]
    missing = panel[features].isna().mean().sort_values(ascending=False).head(15)
    lines += [f"  {name}: {ratio:.1%}" for name, ratio in missing.items()]

    text = "\n".join(lines)
    (config.PROCESSED_DIR / "build_report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n已存 {config.PROCESSED_DIR / 'panel.parquet'}（{time.time() - start:.0f} 秒）")


if __name__ == "__main__":
    main()

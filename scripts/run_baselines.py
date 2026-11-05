r"""階段 2：Baseline 1（產業 P/B）與 Baseline 2（OLS）（DESIGN §13）。

用法（專案根目錄）：.\.venv\Scripts\python.exe scripts\run_baselines.py [--target log_mcap]
驗證集：用 2015–2021 訓練；測試集：用 2015–2022 重新訓練（Q29）。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

from fv import config
from fv.baselines import IndustryPB
from fv.dataset import get_xy, load_panel, prepare, split
from fv.evaluate import metrics_by_year
from fv.models import make_ols

RESULTS = config.PROJECT_ROOT / "results"
MODELS = {"industry_pb": lambda X: IndustryPB(), "ols": make_ols}


def fit_predict(name, train, evaluate, target):
    X_train, y_train = get_xy(train, target)
    X_eval, y_eval = get_xy(evaluate, target)
    model = MODELS[name](X_train).fit(X_train, y_train)
    out = evaluate[["stock_id", "year", "quarter"]].assign(y=y_eval.to_numpy(), y_pred=model.predict(X_eval))
    return out, getattr(model, "fallback_", None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="log_mcap", choices=["log_mcap", "log_pb"])
    target = parser.parse_args().target

    df, report = prepare(load_panel(), target)
    parts = split(df)
    print(f"目標 {target}；排除 shares_suspect {report['shares_suspect']} 列、缺目標 {report['missing_target']} 列")
    print("  ".join(f"{k} {len(v)} 列" for k, v in parts.items()))

    (RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
    tables = []
    for name in MODELS:
        val, fb_val = fit_predict(name, parts["train"], parts["val"], target)
        test, fb_test = fit_predict(name, pd.concat([parts["train"], parts["val"]]), parts["test"], target)
        preds = pd.concat([val.assign(split="val"), test.assign(split="test")], ignore_index=True)
        preds.to_parquet(RESULTS / "predictions" / f"{name}_{target}.parquet", index=False)
        for split_name, p in (("val", val), ("test", test)):
            tables.append(metrics_by_year(p).assign(model=name, split=split_name, target=target))
        if fb_val is not None:
            print(f"{name} fallback：驗證 {fb_val}；測試 {fb_test}")

    table = pd.concat(tables, ignore_index=True)
    table = table[["target", "model", "split", "year", "rmse", "mae", "r2", "mape", "n"]]
    path = RESULTS / f"metrics_baselines_{target}.csv"
    table.to_csv(path, index=False, float_format="%.4f")
    print()
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n已存 {path}")


if __name__ == "__main__":
    main()

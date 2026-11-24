r"""LightGBM 學習曲線：訓練 / 驗證 RMSE 隨樹的數量變化，匯出成 csv 供作圖（報告用）。

用 best_params 在 train（2015–2021）訓練一次，再分別用前 k 棵樹預測 train 與 val（2022），
不必重訓。只用 train / val，不碰測試集。結果存成 results/curve_<target>.csv：
n_trees、train_rmse、val_rmse。
用法（專案根目錄）：.\.venv\Scripts\python.exe models\lgbm\curve.py [--target log_mcap] [--points 100]
"""
import argparse
import sys
from pathlib import Path

import model  # 同資料夾的 model.py
import pandas as pd

from fv.dataset import get_xy, load_panel, prepare, split
from fv.evaluate import metrics
from fv.tuning import load_params

RESULTS = Path(__file__).resolve().parent / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="log_mcap", choices=["log_mcap", "log_pb"])
    parser.add_argument("--points", type=int, default=100, help="曲線上取幾個點")
    args = parser.parse_args()

    best_path = RESULTS / f"best_params_{args.target}.json"
    if not best_path.exists():
        raise FileNotFoundError(f"找不到 {best_path}，請先執行 run.py --stage tune")
    params = load_params(best_path)

    df, _ = prepare(load_panel(), args.target)
    parts = split(df)
    X_train, y_train = get_xy(parts["train"], args.target)
    X_val, y_val = get_xy(parts["val"], args.target)

    print(f"參數 {params}", flush=True)
    pipe = model.build(X_train, params).fit(X_train, y_train)
    lgbm = pipe.named_steps["model"]
    Z_train = pipe.named_steps["pre"].transform(X_train)  # 和訓練時相同的前處理
    Z_val = pipe.named_steps["pre"].transform(X_val)

    total = params["n_estimators"]
    step = max(1, total // args.points)
    rows = []
    for k in list(range(step, total, step)) + [total]:
        rows.append({
            "n_trees": k,
            "train_rmse": metrics(y_train, lgbm.predict(Z_train, num_iteration=k))["rmse"],
            "val_rmse": metrics(y_val, lgbm.predict(Z_val, num_iteration=k))["rmse"],
        })
    curve = pd.DataFrame(rows)

    best = curve.loc[curve["val_rmse"].idxmin()]
    print(f"共 {total} 棵；val RMSE 最低在 {int(best['n_trees'])} 棵（{best['val_rmse']:.4f}），"
          f"最後一棵 {curve['val_rmse'].iloc[-1]:.4f}；train RMSE 最後 {curve['train_rmse'].iloc[-1]:.4f}")
    out = RESULTS / f"curve_{args.target}.csv"
    curve.to_csv(out, index=False, float_format="%.4f")
    print(f"save {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

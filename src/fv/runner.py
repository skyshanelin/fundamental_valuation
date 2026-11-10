"""三個模型資料夾共用的執行流程（DESIGN §14 Q37）。

--stage tune：只用 train（2015–2021）/ val（2022）調參，寫出分數表與最佳參數。
--stage test：讀最佳參數，用 2015–2022 重新訓練，評估測試集（2023 起）一次。
"""
import argparse
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import ParameterGrid

from fv.dataset import get_xy, load_panel, prepare, split
from fv.evaluate import metrics_by_year
from fv.tuning import load_params, save_params, tune


def run(module, folder, argv=None):
    """module 提供 GRID 與 build(X, params)；模型名稱取資料夾名（lgbm / mlp / knn）。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["tune", "test"])
    parser.add_argument("--target", default="log_mcap", choices=["log_mcap", "log_pb"])
    args = parser.parse_args(argv)
    name = Path(folder).name
    results = Path(folder) / "results"
    best_path = results / f"best_params_{args.target}.json"

    df, report = prepare(load_panel(), args.target)
    parts = split(df)
    print(f"目標 {args.target}；排除 shares_suspect {report['shares_suspect']} 列、"
          f"缺目標 {report['missing_target']} 列")

    if args.stage == "tune":
        print(f"[{name}] 調參，共 {len(ParameterGrid(module.GRID))} 組", flush=True)
        table, best = tune(module.build, module.GRID, parts["train"], parts["val"], args.target)
        print(f"[{name}] 最佳 {best}  val RMSE {table['rmse'].iloc[0]:.4f}", flush=True)
        results.mkdir(parents=True, exist_ok=True)
        table.assign(model=name).to_csv(results / f"tuning_{args.target}.csv", index=False, float_format="%.4f")
        save_params(best, best_path)
        print(f"已存 {best_path}")
        return

    if not best_path.exists():
        raise FileNotFoundError(f"找不到 {best_path}，請先執行 --stage tune")
    train_val = pd.concat([parts["train"], parts["val"]])
    X_train, y_train = get_xy(train_val, args.target)
    X_test, y_test = get_xy(parts["test"], args.target)
    (results / "predictions").mkdir(parents=True, exist_ok=True)
    start = time.time()
    model = module.build(X_train, load_params(best_path)).fit(X_train, y_train)
    pred = parts["test"][["stock_id", "year", "quarter"]].assign(y=y_test.to_numpy(), y_pred=model.predict(X_test))
    pred.to_parquet(results / "predictions" / f"{name}_{args.target}.parquet", index=False)
    table = metrics_by_year(pred).assign(target=args.target, model=name, split="test")
    print(f"[{name}] 測試 RMSE {table['rmse'].iloc[0]:.4f}  R² {table['r2'].iloc[0]:.4f}"
          f"（{time.time() - start:.0f} 秒）", flush=True)
    out = table[["target", "model", "split", "year", "rmse", "mae", "r2", "mape", "n"]]
    out.to_csv(results / f"metrics_{args.target}.csv", index=False, float_format="%.4f")
    print(f"已存 {results / f'metrics_{args.target}.csv'}")

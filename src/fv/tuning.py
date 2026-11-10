"""以固定驗證集調參（DESIGN §14 Q31）。介面只收 train / val，拿不到測試集。"""
import json
import time

import pandas as pd
from sklearn.model_selection import ParameterGrid

from fv.dataset import get_xy
from fv.evaluate import metrics


def tune(build, grid, train, val, target):
    """逐組參數：用 train 訓練、在 val 評分。回傳 (依 RMSE 排序的分數表, 最佳參數)。"""
    X_train, y_train = get_xy(train, target)
    X_val, y_val = get_xy(val, target)
    rows, candidates = [], []
    for params in ParameterGrid(grid):
        start = time.time()
        model = build(X_train, params).fit(X_train, y_train)
        score = metrics(y_val, model.predict(X_val))
        rows.append({"params": json.dumps(params, default=str), **score, "seconds": round(time.time() - start, 1)})
        candidates.append(params)
        print(f"    {rows[-1]['params']}  val RMSE {score['rmse']:.4f}  ({rows[-1]['seconds']} 秒)", flush=True)
    table = pd.DataFrame(rows)
    order = table["rmse"].to_numpy().argsort(kind="stable")
    return table.iloc[order].reset_index(drop=True), candidates[order[0]]


def save_params(best, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")


def load_params(path):
    """JSON 沒有 tuple，list 一律轉回 tuple（MLP 的 hidden_layer_sizes）。"""
    best = json.loads(path.read_text(encoding="utf-8"))
    return {k: tuple(v) if isinstance(v, list) else v for k, v in best.items()}

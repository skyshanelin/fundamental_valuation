r"""KNN 鄰居分析：驗證集每筆的鄰居有多少是同一家公司（DESIGN §14 Q40）。

用 train（2015–2021）訓練、查 val（2022）每筆的 K 個鄰居，參數讀 --stage tune 存的 best_params。
只用 train / val，調參期間可以隨時跑。結果印在畫面上，並存成 results/neighbors_<target>.csv。
用法（專案根目錄）：.\.venv\Scripts\python.exe models\knn\neighbors.py [--target log_mcap]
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


def neighbor_ids(pipe, X, train_ids):
    """回傳每筆的 K 個鄰居的 stock_id（列 = 查詢資料，欄 = 第 1 近、第 2 近…）。"""
    X_t = pipe.named_steps["pre"].transform(X)  # 先做和訓練時相同的前處理
    _, idx = pipe.named_steps["model"].kneighbors(X_t)  # 鄰居在訓練集裡的列號
    return train_ids[idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="log_mcap", choices=["log_mcap", "log_pb"])
    target = parser.parse_args().target

    best_path = RESULTS / f"best_params_{target}.json"
    if not best_path.exists():
        raise FileNotFoundError(f"找不到 {best_path}，請先執行 run.py --stage tune")
    params = load_params(best_path)

    df, _ = prepare(load_panel(), target)
    parts = split(df)
    train, val = parts["train"], parts["val"]
    X_train, y_train = get_xy(train, target)
    X_val, y_val = get_xy(val, target)

    pipe = model.build(X_train, params).fit(X_train, y_train)
    ids = neighbor_ids(pipe, X_val, train["stock_id"].to_numpy())
    same = ids == val["stock_id"].to_numpy()[:, None]  # True = 鄰居是同一家公司
    k = same.shape[1]

    pred = pipe.predict(X_val)
    first_same = same[:, 0]
    rows = [
        ("驗證集筆數", len(val)),
        ("K（鄰居數）", k),
        ("第 1 近的鄰居是同一家公司（比例）", first_same.mean()),
        (f"{k} 個鄰居全是同一家公司（比例）", same.all(axis=1).mean()),
        (f"{k} 個鄰居中同一家公司的平均個數", same.sum(axis=1).mean()),
        ("全部 val RMSE", metrics(y_val, pred)["rmse"]),
        ("第 1 近是同一家：筆數", int(first_same.sum())),
        ("第 1 近是同一家：val RMSE", metrics(y_val[first_same], pred[first_same])["rmse"]),
        ("第 1 近是別家：筆數", int((~first_same).sum())),
        ("第 1 近是別家：val RMSE", metrics(y_val[~first_same], pred[~first_same])["rmse"]),
    ]
    table = pd.DataFrame(rows, columns=["item", "value"]).assign(target=target, params=str(params))

    print(f"參數 {params}")
    for item, value in rows:
        print(f"  {item}：{value:.4f}" if isinstance(value, float) else f"  {item}：{value}")
    out = RESULTS / f"neighbors_{target}.csv"
    table.to_csv(out, index=False, float_format="%.4f", encoding="utf-8-sig")
    print(f"已存 {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

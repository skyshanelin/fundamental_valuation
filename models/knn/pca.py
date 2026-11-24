r"""KNN + PCA 實驗：前處理後先用 PCA 降維，再跑 KNN，和不降維比較（報告用）。

PCA 放在 Pipeline 裡，和補值、標準化一樣只用 train（2015–2021）fit，在 val（2022）評分。
只用 train / val，不碰測試集，也不會覆蓋 run.py 存的 best_params。
結果印在畫面上，並存成 results/pca_<target>.csv。
用法（專案根目錄）：.\.venv\Scripts\python.exe models\knn\pca.py [--target log_mcap]
"""
import argparse
import sys
from pathlib import Path

from sklearn.decomposition import PCA
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from fv.dataset import load_panel, prepare, split
from fv.models import make_pipeline
from fv.tuning import tune

RESULTS = Path(__file__).resolve().parent / "results"

GRID = {
    "n_components": [None, 10, 20, 50, 100],  # None = 不做 PCA，保留前處理後全部約 231 維
    "n_neighbors": [3, 6, 10],
    "weights": ["distance"],
}


def build(X, params):
    """前處理 →（PCA）→ KNN。n_components 給 PCA，其餘參數給 KNN。"""
    params = dict(params)
    n_components = params.pop("n_components")
    knn = KNeighborsRegressor(n_jobs=-1, **params)
    if n_components is None:
        return make_pipeline(X, knn)
    return make_pipeline(X, Pipeline([("pca", PCA(n_components=n_components, random_state=0)),
                                      ("knn", knn)]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="log_mcap", choices=["log_mcap", "log_pb"])
    target = parser.parse_args().target

    df, _ = prepare(load_panel(), target)
    parts = split(df)
    print(f"{len(ParameterGrid(GRID))} （null means no PCA）", flush=True)
    table, best = tune(build, GRID, parts["train"], parts["val"], target)
    print(f"[knn + PCA] best {best}  val RMSE {table['rmse'].iloc[0]:.4f}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"pca_{target}.csv"
    table.assign(model="knn_pca").to_csv(out, index=False, float_format="%.4f")
    print(f"save {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

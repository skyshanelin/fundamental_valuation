r"""把報告作圖要用的結果整理成一個 zip，上傳到 Colab 用 notebooks/report_figures.ipynb 畫圖。

各模型資料夾的結果檔同名（例如三個 tuning_log_mcap.csv），這裡改成不重複的檔名，
並把 params 欄（JSON 文字）拆成一般欄位、把五個模型的測試預測併成一張表。
只讀已經跑完的結果檔，不訓練模型。輸出到 data/figure_data/ 與 data/figure_data.zip（data/ 不進 git）。
用法（專案根目錄）：.\.venv\Scripts\python.exe scripts\collect_figure_data.py [--target log_mcap]
"""
import argparse
import json
import shutil
import sys

import pandas as pd

from fv import config
from fv.dataset import load_panel

ROOT = config.PROJECT_ROOT
MODELS = ["lgbm", "mlp", "knn"]
BASELINES = ["industry_pb", "ols"]
KEYS = ["stock_id", "year", "quarter"]


def expand_params(df):
    """params 欄是 JSON 文字，拆成每個參數一欄；list（MLP 隱藏層）轉成 "128-64" 這種文字。"""
    params = pd.DataFrame([json.loads(p) for p in df["params"]], index=df.index)
    for col in params.columns:
        if params[col].map(lambda v: isinstance(v, list)).any():
            params[col] = params[col].map(lambda v: "-".join(map(str, v)) if isinstance(v, list) else v)
    return pd.concat([params, df.drop(columns="params")], axis=1)


def curve(model, target):
    """讀 curve.py 的輸出；檔名可能被改過（例如 mlp_curve_log_mcap.csv），取資料夾裡最新的 *curve*_<target>.csv。"""
    files = sorted((ROOT / "models" / model / "results").glob(f"*curve*_{target}.csv"),
                   key=lambda f: f.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"models/{model}/results/ 裡沒有曲線檔，請先執行 models\\{model}\\curve.py")
    print(f"  {model} 曲線取自 {files[-1].name}")
    return pd.read_csv(files[-1])


def stage4(path, how_to_make):
    """階段 4 的結果檔；沒有時說明要先跑哪支程式。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，請先執行 {how_to_make}")
    return pd.read_csv(path, dtype={"stock_id": str})


def scores(target):
    """每個模型的驗證與測試整體 RMSE / MAE / R² / MAPE。"""
    base = pd.read_csv(ROOT / "results" / f"metrics_baselines_{target}.csv")
    rows = base[base["year"] == "all"][["model", "split", "rmse", "mae", "r2", "mape"]]
    frames = [rows]
    for m in MODELS:
        tuning = pd.read_csv(ROOT / "models" / m / "results" / f"tuning_{target}.csv")
        frames.append(tuning.iloc[[0]][["rmse", "mae", "r2", "mape"]].assign(model=m, split="val"))
        test = pd.read_csv(ROOT / "models" / m / "results" / f"metrics_{target}.csv")
        frames.append(test[test["year"] == "all"][["model", "split", "rmse", "mae", "r2", "mape"]])
    return pd.concat(frames, ignore_index=True)[["model", "split", "rmse", "mae", "r2", "mape"]]


def test_predictions(target):
    """五個模型的測試預測併成一張表：KEYS、industry、y，加上 pred_<模型>。"""
    merged = None
    for m in BASELINES + MODELS:
        if m in BASELINES:
            path = ROOT / "results" / "predictions" / f"{m}_{target}.parquet"
        else:
            path = ROOT / "models" / m / "results" / "predictions" / f"{m}_{target}.parquet"
        p = pd.read_parquet(path)
        if "split" in p.columns:
            p = p[p["split"] == "test"]
        p = p[KEYS + ["y", "y_pred"]].rename(columns={"y_pred": f"pred_{m}"})
        merged = p if merged is None else merged.merge(p.drop(columns="y"), on=KEYS, how="inner")
    industry = load_panel()[KEYS + ["industry"]]
    return merged.merge(industry, on=KEYS, how="left")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="log_mcap", choices=["log_mcap", "log_pb"])
    target = parser.parse_args().target

    out = config.DATA_DIR / "figure_data"
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "scores.csv": scores(target),
        "comparison_by_year.csv": pd.read_csv(ROOT / "results" / f"comparison_{target}.csv"),
        "test_predictions.csv": test_predictions(target),
        "lgbm_curve.csv": curve("lgbm", target),
        "mlp_curve.csv": curve("mlp", target),
        "knn_neighbors.csv": pd.read_csv(ROOT / "models" / "knn" / "results" / f"neighbors_{target}.csv"),
        "knn_pca.csv": expand_params(pd.read_csv(ROOT / "models" / "knn" / "results" / f"pca_{target}.csv")),
    }
    lgbm_results = ROOT / "models" / "lgbm" / "results"
    tables["lgbm_importance.csv"] = stage4(lgbm_results / f"importance_{target}.csv", r"models\lgbm\importance.py")
    tables["lgbm_importance_groups.csv"] = stage4(lgbm_results / f"importance_groups_{target}.csv",
                                                  r"models\lgbm\importance.py")
    tables["residuals_by_company.csv"] = stage4(ROOT / "results" / f"residuals_by_company_{target}.csv",
                                                r"scripts\residuals.py")
    for m in MODELS:
        tables[f"{m}_tuning.csv"] = expand_params(pd.read_csv(ROOT / "models" / m / "results" / f"tuning_{target}.csv"))

    for name, df in tables.items():
        df.to_csv(out / name, index=False, encoding="utf-8-sig")
        print(f"  {name:28} {len(df):>6} 列")
    zip_path = shutil.make_archive(str(out), "zip", out)
    print(f"save {zip_path}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

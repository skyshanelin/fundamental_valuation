r"""合併 baseline 與三個模型資料夾的測試分數（DESIGN §14.2）。

用法（專案根目錄）：.\.venv\Scripts\python.exe scripts\compare_models.py [--target log_mcap]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ["lgbm", "mlp", "knn"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="log_mcap", choices=["log_mcap", "log_pb"])
    target = parser.parse_args().target

    frames = [pd.read_csv(ROOT / "results" / f"metrics_baselines_{target}.csv")]
    for folder in FOLDERS:
        path = ROOT / "models" / folder / "results" / f"metrics_{target}.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
        else:
            print(f"缺 {path}，略過")
    table = pd.concat(frames, ignore_index=True)
    table = table[(table["split"] == "test")]
    table["year"] = table["year"].astype(str)
    out = ROOT / "results" / f"comparison_{target}.csv"
    table.to_csv(out, index=False, float_format="%.4f")
    overall = table[table["year"] == "all"].sort_values("rmse")
    columns = ["model", "rmse", "mae", "r2", "mape", "n"]
    print(overall[columns].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n已存 {out}")


if __name__ == "__main__":
    main()

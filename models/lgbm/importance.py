r"""LightGBM 特徵重要度（DESIGN §15，階段 4a）。

用 best_params 以 2015–2022 重新訓練（與 --stage test 相同），在測試集（2023 起）上計算：
- TreeSHAP：LightGBM 內建 predict(pred_contrib=True)，彙總到 100 個原始特徵＋產業，以及 6 個群組。
- 分組 permutation importance：每群一起打亂，看測試 RMSE 增加多少（預設 5 次、種子 42）。
這是解釋已定案的模型，不回頭調參（Q44）。輸出：
- results/importance_<target>.csv：原始特徵層（feature、group、shap_mean_abs、shap_mean、shap_share）
- results/importance_groups_<target>.csv：群組層（加上 permutation 的 RMSE 增加量）
用法（專案根目錄）：.\.venv\Scripts\python.exe models\lgbm\importance.py [--target log_mcap] [--repeats 5]
"""
import argparse
import sys
import time
from pathlib import Path

import model  # 同資料夾的 model.py
import pandas as pd

from fv.analysis import GROUPS, group_of, group_permutation, shap_by_feature
from fv.dataset import get_xy, load_panel, prepare, split
from fv.evaluate import metrics
from fv.tuning import load_params

RESULTS = Path(__file__).resolve().parent / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="log_mcap", choices=["log_mcap", "log_pb"])
    parser.add_argument("--repeats", type=int, default=5, help="permutation 每群打亂幾次")
    args = parser.parse_args()

    best_path = RESULTS / f"best_params_{args.target}.json"
    if not best_path.exists():
        raise FileNotFoundError(f"找不到 {best_path}，請先執行 run.py --stage tune")
    params = load_params(best_path)

    df, _ = prepare(load_panel(), args.target)
    parts = split(df)
    X_train, y_train = get_xy(pd.concat([parts["train"], parts["val"]]), args.target)
    X_test, y_test = get_xy(parts["test"], args.target)

    start = time.time()
    pipe = model.build(X_train, params).fit(X_train, y_train)
    print(f"參數 {params}；2015–2022 重新訓練 {time.time() - start:.0f} 秒；"
          f"測試 RMSE {metrics(y_test, pipe.predict(X_test))['rmse']:.4f}", flush=True)

    # TreeSHAP：在前處理後的特徵上算，再彙總回原始特徵與群組
    start = time.time()
    pre, lgbm = pipe.named_steps["pre"], pipe.named_steps["model"]
    contrib = lgbm.predict(pre.transform(X_test), pred_contrib=True)
    by_feature, by_group = shap_by_feature(contrib, pre.get_feature_names_out())
    print(f"SHAP 完成（{time.time() - start:.0f} 秒）；基準值 {contrib[0, -1]:.3f}", flush=True)

    # 分組 permutation：在原始 X 上整群打亂
    start = time.time()
    groups = {}
    for column in X_test.columns:
        groups.setdefault(group_of(column), []).append(column)
    perm, base = group_permutation(pipe, X_test, y_test, groups, n_repeats=args.repeats, seed=42)
    print(f"permutation 完成（{time.time() - start:.0f} 秒）；基準 RMSE {base:.4f}", flush=True)

    features = by_feature.rename(columns={"mean_abs": "shap_mean_abs", "mean": "shap_mean", "share": "shap_share"})
    features = features[["group", "shap_mean_abs", "shap_mean", "shap_share"]].reset_index()
    groups_table = (by_group.rename(columns={"mean_abs": "shap_mean_abs", "mean": "shap_mean", "share": "shap_share"})
                    .join(perm, how="outer").sort_values("shap_mean_abs", ascending=False).reset_index())
    groups_table.insert(1, "label", groups_table["group"].map(GROUPS))

    print("\n群組層（SHAP 平均 |貢獻|、permutation 的 RMSE 增加量）：")
    print(groups_table[["label", "n_columns", "shap_mean_abs", "shap_share", "rmse_increase", "rmse_increase_std"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n原始特徵 SHAP 前 15：")
    print(features.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, table in ((f"importance_{args.target}.csv", features),
                        (f"importance_groups_{args.target}.csv", groups_table)):
        table.to_csv(RESULTS / name, index=False, float_format="%.5f", encoding="utf-8-sig")
        print(f"save {RESULTS / name}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

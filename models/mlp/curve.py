r"""MLP 訓練曲線：每個 epoch 的訓練 loss 與 early stopping 的內部驗證分數，匯出成 csv（報告用）。

用 best_params 在 train（2015–2021）訓練一次，讀 sklearn 記錄的兩條曲線：
- train_loss：MLPRegressor.loss_curve_。在「標準化後的 y」上算，等於 平方誤差 / 2 + alpha 的 L2 懲罰，
  所以數值不是 RMSE，只看形狀（下降多快、何時變平）。
- inner_val_r2：MLPRegressor.validation_scores_。early stopping 從訓練資料切出 10% 算的 R²，
  不是 2022 驗證集。連續 n_iter_no_change（預設 10）輪沒有進步就停。
最後另算一次 2022 驗證集 RMSE，印在畫面上。只用 train / val，不碰測試集。
結果存成 results/curve_<target>.csv：epoch、train_loss、inner_val_r2。
用法（專案根目錄）：.\.venv\Scripts\python.exe models\mlp\curve.py [--target log_mcap]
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


def find_mlp(estimator):
    """從 build 回傳的物件找出 MLPRegressor（外層可能包了 TransformedTargetRegressor）。"""
    if hasattr(estimator, "regressor_"):
        estimator = estimator.regressor_
    return estimator.named_steps["model"]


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
    X_train, y_train = get_xy(parts["train"], target)
    X_val, y_val = get_xy(parts["val"], target)

    print(f"參數 {params}", flush=True)
    fitted = model.build(X_train, params).fit(X_train, y_train)
    mlp = find_mlp(fitted)
    scores = getattr(mlp, "validation_scores_", None) or [float("nan")] * len(mlp.loss_curve_)
    curve = pd.DataFrame({
        "epoch": range(1, len(mlp.loss_curve_) + 1),
        "train_loss": mlp.loss_curve_,
        "inner_val_r2": scores,
    })

    best = curve.loc[curve["inner_val_r2"].idxmax()] if curve["inner_val_r2"].notna().any() else None
    print(f"共訓練 {mlp.n_iter_} 個 epoch；最後 train loss {curve['train_loss'].iloc[-1]:.4f}")
    if best is not None:
        print(f"內部驗證 R² 最高在第 {int(best['epoch'])} 個 epoch（{best['inner_val_r2']:.4f}）")
    print(f"2022 驗證集 RMSE {metrics(y_val, fitted.predict(X_val))['rmse']:.4f}")
    out = RESULTS / f"curve_{target}.csv"
    curve.to_csv(out, index=False, float_format="%.6f")
    print(f"save {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

"""評估指標（DESIGN §6）：log 尺度 RMSE、MAE、R²；MAPE 在原始市值尺度。"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def metrics(y, y_pred):
    y, y_pred = np.asarray(y, dtype=float), np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, y_pred))),
        "mae": float(mean_absolute_error(y, y_pred)),
        "r2": float(r2_score(y, y_pred)) if len(y) > 1 else float("nan"),
        "mape": float(np.mean(np.abs(np.exp(y_pred - y) - 1))),  # 預測市值 / 實際市值 − 1
        "n": len(y),
    }


def metrics_by_year(df):
    """df 需有 year、y、y_pred；第一列是全部合計（year = "all"），之後逐年。"""
    rows = [{"year": "all", **metrics(df["y"], df["y_pred"])}]
    rows += [{"year": year, **metrics(g["y"], g["y_pred"])} for year, g in df.groupby("year")]
    return pd.DataFrame(rows)

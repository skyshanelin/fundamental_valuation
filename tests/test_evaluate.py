import numpy as np
import pandas as pd
import pytest

from fv.evaluate import metrics, metrics_by_year


# 測試 5
def test_perfect_prediction():
    y = np.array([20.0, 21.0, 22.0])
    m = metrics(y, y)
    assert m["rmse"] == 0 and m["mae"] == 0 and m["r2"] == 1 and m["mape"] == 0 and m["n"] == 3


def test_mape_on_original_scale():
    y = np.array([0.0, 0.0])
    pred = np.array([np.log(1.1), np.log(0.8)])  # 高估 10%、低估 20%
    assert metrics(y, pred)["mape"] == pytest.approx(0.15)
    assert metrics(y, pred)["rmse"] == pytest.approx(np.sqrt((np.log(1.1) ** 2 + np.log(0.8) ** 2) / 2))


def test_metrics_by_year():
    df = pd.DataFrame({"year": [2023, 2023, 2024], "y": [1.0, 2.0, 3.0], "y_pred": [1.0, 2.0, 4.0]})
    out = metrics_by_year(df)
    assert list(out["year"]) == ["all", 2023, 2024]
    assert out.set_index("year").loc[2023, "rmse"] == 0
    assert out.set_index("year").loc[2024, "mae"] == 1

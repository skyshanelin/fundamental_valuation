import numpy as np
import pandas as pd
import pytest

from fv.baselines import IndustryPB


def frame(industry, parent, equity):
    return pd.DataFrame({"industry": industry, "bs_EquityAttributableToOwnersOfParent": parent,
                         "bs_Equity": equity})


# 測試 4
def test_industry_pb_median_and_fallbacks():
    X = frame(["A", "A", "A", "B"], [100.0, 100.0, 100.0, 100.0], [100.0] * 4)
    pb = np.array([1.0, 2.0, 4.0, 8.0])
    y = pd.Series(np.log(pb * 100.0))
    model = IndustryPB().fit(X, y)
    assert model.industry_median_["A"] == pytest.approx(np.log(2.0))
    assert model.global_median_ == pytest.approx(np.log(np.sqrt(8.0)))  # log 尺度中位數 = (log2+log4)/2

    new = frame(["A", "Z", "A", "B"], [50.0, 50.0, -5.0, np.nan], [50.0, 50.0, 80.0, -1.0])
    pred = model.predict(new)
    assert pred[0] == pytest.approx(np.log(2.0 * 50))     # 正常
    assert pred[1] == pytest.approx(np.log(np.sqrt(8.0) * 50))     # 未見過產業 → 全體中位數
    assert pred[2] == pytest.approx(np.log(2.0 * 80))     # 母公司淨值 ≤ 0 → bs_Equity
    assert pred[3] == pytest.approx(np.median(y))         # 都不能用 → 訓練集 log 市值中位數
    assert model.fallback_ == {"unknown_industry": 1, "used_total_equity": 1, "no_equity": 1}


def test_fit_ignores_nonpositive_equity():
    X = frame(["A", "A"], [100.0, -1.0], [100.0, -1.0])
    y = pd.Series([np.log(200.0), 99.0])
    model = IndustryPB().fit(X, y)
    assert model.industry_median_["A"] == pytest.approx(np.log(2.0))

import numpy as np
import pandas as pd
import pytest

from fv.features import make_preprocessor, signed_log


# 測試 3
def test_signed_log():
    x = np.array([-100.0, -1.0, 0.0, 1.0, 100.0])
    out = signed_log(x)
    assert out[2] == 0
    assert out[3] == pytest.approx(np.log(2))
    assert out[1] == pytest.approx(-np.log(2))
    assert np.all(np.diff(out) > 0)


# 測試 2：補值中位數只來自訓練集
def test_preprocessor_fits_on_train_only():
    train = pd.DataFrame({"industry": ["A", "A", "B"], "is_Revenue": [0.0, 2.0, np.nan],
                          "rev_3m_yoy": [0.1, 0.2, 0.3]})
    test = pd.DataFrame({"industry": ["C", "A"], "is_Revenue": [np.nan, 1e12],
                         "rev_3m_yoy": [np.nan, 5.0]})
    pre = make_preprocessor(["is_Revenue", "rev_3m_yoy"]).fit(train)
    num = pre.named_transformers_["num"].named_steps["impute"]
    assert num.statistics_[0] == pytest.approx(np.median(signed_log(np.array([0.0, 2.0]))))
    ratio_impute = pre.named_transformers_["ratio"].named_steps["impute"]
    assert ratio_impute.statistics_[0] == pytest.approx(0.2)  # 比率欄不做 log
    out = pre.transform(test)
    assert np.isfinite(out).all()
    # 測試集缺值補成訓練集中位數 → 標準化後等於訓練集中位數的位置
    scaler = pre.named_transformers_["num"].named_steps["scale"]
    expected = (num.statistics_[0] - scaler.mean_[0]) / scaler.scale_[0]
    assert out[0, 0] == pytest.approx(expected)
    # 未見過的產業 C → one-hot 全 0
    names = list(pre.get_feature_names_out())
    ind = [i for i, n in enumerate(names) if n.startswith("cat__")]
    assert out[0, ind].sum() == 0

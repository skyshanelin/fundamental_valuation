"""分析工具：特徵分組、SHAP 彙總、分組 permutation importance、相對殘差（DESIGN §15.3）。"""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from fv.analysis import GROUPS, feature_groups, group_permutation, relative_residuals, shap_by_feature

NAMES = [
    "num__bs_Equity",
    "num__is_Revenue",
    "num__is_Revenue_ttm",
    "num__cf_CashFlowsFromOperatingActivities_ttm",
    "num__rev_12m",
    "num__missingindicator_bs_Equity",
    "num__missingindicator_is_Revenue_ttm",
    "ratio__rev_3m_yoy",
    "ratio__missingindicator_rev_3m_yoy",
    "cat__industry_半導體業",
    "cat__industry_水泥工業",
]


# 測試 1：欄名 → 原始特徵與群組
def test_feature_groups_maps_every_column_once():
    table = feature_groups(NAMES)
    assert list(table["column"]) == NAMES                 # 每一欄恰好一列，順序不變
    f = table.set_index("column")["feature"]
    g = table.set_index("column")["group"]
    assert f["num__missingindicator_bs_Equity"] == f["num__bs_Equity"] == "bs_Equity"
    assert f["ratio__missingindicator_rev_3m_yoy"] == "rev_3m_yoy"
    assert f["cat__industry_半導體業"] == f["cat__industry_水泥工業"] == "industry"
    assert g["num__bs_Equity"] == "balance_sheet"
    assert g["num__is_Revenue"] == "income_quarter"
    assert g["num__is_Revenue_ttm"] == g["num__missingindicator_is_Revenue_ttm"] == "income_ttm"
    assert g["num__cf_CashFlowsFromOperatingActivities_ttm"] == "cash_flow"
    assert g["num__rev_12m"] == g["ratio__rev_3m_yoy"] == "revenue"
    assert g["cat__industry_水泥工業"] == "industry"
    assert set(table["group"]) <= set(GROUPS)


def test_feature_groups_rejects_unknown_prefix():
    with pytest.raises(ValueError):
        feature_groups(["num__xx_Unknown"])


# 測試 2：SHAP 彙總保持可加性
def test_shap_by_feature_is_additive():
    rng = np.random.default_rng(0)
    contrib = rng.normal(size=(50, len(NAMES) + 1))       # 最後一欄是基準值（每列相同）
    contrib[:, -1] = 22.6
    prediction = contrib.sum(axis=1)
    by_feature, by_group = shap_by_feature(contrib, NAMES)

    assert by_feature["mean"].sum() + 22.6 == pytest.approx(prediction.mean())
    assert by_group["mean"].sum() + 22.6 == pytest.approx(prediction.mean())
    assert by_feature["share"].sum() == pytest.approx(1)
    assert by_group["share"].sum() == pytest.approx(1)
    assert by_feature["mean_abs"].is_monotonic_decreasing  # 依重要度排序
    # 同一特徵的數值欄與缺值指示欄先逐列相加，再取絕對值
    eq = contrib[:, NAMES.index("num__bs_Equity")] + contrib[:, NAMES.index("num__missingindicator_bs_Equity")]
    assert by_feature.loc["bs_Equity", "mean_abs"] == pytest.approx(np.abs(eq).mean())
    assert set(by_feature.loc[["bs_Equity"], "group"]) == {"balance_sheet"}


def test_shap_by_feature_checks_shape():
    with pytest.raises(ValueError):
        shap_by_feature(np.zeros((5, len(NAMES))), NAMES)  # 少了基準值那一欄


# 測試 3：分組 permutation importance
def fake_xy(n=2000, seed=0):
    """y 只和 useful 群有關；noise 群與 y 無關。"""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                      "c": rng.normal(size=n), "d": rng.normal(size=n)})
    y = pd.Series(3 * X["a"] + 2 * X["b"] + rng.normal(0, 0.1, n))
    return X, y


def test_group_permutation_ranks_useful_group_first():
    X, y = fake_xy()
    model = LinearRegression().fit(X, y)
    groups = {"useful": ["a", "b"], "noise": ["c", "d"]}
    table, base_rmse = group_permutation(model, X, y, groups, n_repeats=3, seed=0)
    assert base_rmse == pytest.approx(0.1, abs=0.02)
    assert table.index[0] == "useful"
    assert table.loc["useful", "rmse_increase"] > 3
    assert abs(table.loc["noise", "rmse_increase"]) < 0.01
    assert (table["rmse_increase_std"] >= 0).all()


def test_group_permutation_is_reproducible_and_leaves_x_alone():
    X, y = fake_xy()
    before = X.copy()
    model = LinearRegression().fit(X, y)
    groups = {"useful": ["a", "b"], "noise": ["c", "d"]}
    t1, _ = group_permutation(model, X, y, groups, n_repeats=3, seed=42)
    t2, _ = group_permutation(model, X, y, groups, n_repeats=3, seed=42)
    pd.testing.assert_frame_equal(t1, t2)
    pd.testing.assert_frame_equal(X, before)


# 測試 4：相對殘差（4b）
def fake_predictions():
    """A 一直被市場高估 +0.3、B 一直低估 −0.3、C 只有 2 季；每季另有全體 −0.2 的偏差。"""
    rows = []
    for year, quarter in [(2023, 1), (2023, 2), (2023, 3), (2023, 4)]:
        for stock, gap in (("A", 0.3), ("B", -0.3)):
            y = 25.0
            rows.append({"stock_id": stock, "year": year, "quarter": quarter, "y": y,
                         "y_pred": y - gap + 0.2})        # 殘差 = 實際 − 預測 = gap − 0.2
    for year, quarter in [(2023, 1), (2023, 2)]:
        rows.append({"stock_id": "C", "year": year, "quarter": quarter, "y": 24.0, "y_pred": 24.2})
    return pd.DataFrame(rows)


def test_relative_residuals_sign_and_quarter_mean():
    rows, companies = relative_residuals(fake_predictions(), min_quarters=3)
    assert rows["resid"].to_numpy() == pytest.approx((rows["y"] - rows["y_pred"]).to_numpy())  # 實際 − 預測
    assert rows.groupby(["year", "quarter"])["rel_resid"].mean().abs().max() < 1e-12            # 扣除後每季平均 0
    assert companies.loc["A", "mean_rel_resid"] > 0 > companies.loc["B", "mean_rel_resid"]       # A 相對高估
    assert companies.loc["A", "mean_resid"] == pytest.approx(0.1)                               # 未扣除：0.3 − 0.2
    assert list(companies.index) == ["A", "B"]                                                   # 由高估到低估
    assert "C" not in companies.index                                                            # 只有 2 季，排除
    assert companies.loc["A", "n_quarters"] == 4


def test_relative_residuals_autocorr_uses_consecutive_quarters():
    rng = np.random.default_rng(0)
    quarters = [(y, q) for y in (2023, 2024, 2025) for q in (1, 2, 3, 4)]
    resid = {"S": np.cumsum(rng.normal(0, 0.1, 12)),      # 隨機漫步：延續性高
             "T": rng.normal(0, 0.1, 12),                  # 每季獨立：延續性低
             "U": np.cumsum(rng.normal(0, 0.1, 12))}
    resid.update({f"F{i}": np.zeros(12) for i in range(20)})  # 背景公司，讓同季平均接近 0
    df = pd.DataFrame([{"stock_id": s, "year": y, "quarter": q, "y": 20 + r[i], "y_pred": 20.0}
                       for s, r in resid.items() for i, (y, q) in enumerate(quarters)])
    gap = df[~((df["stock_id"] == "U") & (df["year"] == 2024))]  # U 缺了 2024 一整年
    _, companies = relative_residuals(gap, min_quarters=4)
    assert companies.loc["S", "autocorr"] > 0.5 > companies.loc["T", "autocorr"]
    assert companies.loc["U", "n_pairs"] == 6             # 2023 有 3 對、2025 有 3 對；2023Q4→2025Q1 不算相鄰
    assert companies.loc["S", "n_pairs"] == 11

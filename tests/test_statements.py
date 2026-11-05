import numpy as np
import pandas as pd

from fv.statements import add_ttm, decumulate, to_wide


def raw(rows):
    return pd.DataFrame(rows, columns=["date", "stock_id", "type", "value", "origin_name"])


# 測試 2：丟掉 _per、一個公司季度一列
def test_to_wide_drops_percent_items_and_pivots():
    df = raw([
        ("2024-03-31", "2330", "TotalAssets", 100.0, "資產總計"),
        ("2024-03-31", "2330", "TotalAssets_per", 100.0, "資產總計"),
        ("2024-03-31", "2330", "Equity", 60.0, "權益總計"),
        ("2024-06-30", "2330", "TotalAssets", 110.0, "資產總計"),
    ])
    wide = to_wide(df, "bs_")
    assert wide.columns.tolist() == ["stock_id", "year", "quarter", "bs_Equity", "bs_TotalAssets"]
    assert wide[["year", "quarter"]].values.tolist() == [[2024, 1], [2024, 2]]
    assert wide["bs_TotalAssets"].tolist() == [100.0, 110.0]
    assert np.isnan(wide["bs_Equity"].iloc[1])


def test_to_wide_keeps_only_listed_items():
    df = raw([
        ("2024-03-31", "2330", "Revenue", 10.0, "營業收入"),
        ("2024-03-31", "2330", "PER", 20.0, "本益比"),
    ])
    assert to_wide(df, "is_", items=["Revenue"]).columns.tolist() == ["stock_id", "year", "quarter", "is_Revenue"]


def test_to_wide_empty():
    assert to_wide(raw([]), "is_").columns.tolist() == ["stock_id", "year", "quarter"]
    # 查無資料時快取的空檔沒有任何欄位
    assert to_wide(pd.DataFrame(), "is_").columns.tolist() == ["stock_id", "year", "quarter"]


def wide(rows, col="cf_X"):
    return pd.DataFrame(rows, columns=["stock_id", "year", "quarter", col])


# 測試 3：年初累計轉單季
def test_decumulate():
    w = wide([("2330", 2024, 1, 10.0), ("2330", 2024, 2, 25.0), ("2330", 2024, 3, 45.0),
              ("2330", 2024, 4, 70.0), ("2330", 2025, 1, 12.0)])
    assert decumulate(w, ["cf_X"])["cf_X"].tolist() == [10.0, 15.0, 20.0, 25.0, 12.0]


def test_decumulate_missing_previous_quarter_is_nan():
    w = wide([("2330", 2024, 2, 25.0), ("2330", 2024, 4, 70.0)])
    assert decumulate(w, ["cf_X"])["cf_X"].isna().all()


# 測試 4：連續 4 季才有 TTM
def test_add_ttm_requires_four_consecutive_quarters():
    w = wide([("2330", 2023, 3, 1.0), ("2330", 2023, 4, 2.0), ("2330", 2024, 1, 3.0),
              ("2330", 2024, 2, 4.0), ("2330", 2024, 4, 5.0),
              ("2317", 2024, 1, 1.0)], col="is_X")
    out = add_ttm(w, ["is_X"]).set_index(["stock_id", "year", "quarter"])["is_X_ttm"]
    assert out[("2330", 2024, 2)] == 10.0
    assert np.isnan(out[("2330", 2024, 1)])
    assert np.isnan(out[("2330", 2024, 4)])  # 缺 2024Q3
    assert np.isnan(out[("2317", 2024, 1)])

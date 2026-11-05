import numpy as np
import pandas as pd

from fv.dataset import get_xy, prepare, split


def fake_panel():
    rows = []
    for year in range(2015, 2026):
        for quarter in (1, 2, 3, 4):
            rows.append({"stock_id": "1101", "industry": "水泥工業", "year": year, "quarter": quarter,
                         "target_date": pd.Timestamp(year, 6, 1), "close": 20.0, "shares": 100.0,
                         "shares_source": "shareholding", "shares_suspect": False,
                         "market_cap": 2000.0, "log_market_cap": np.log(2000.0), "log_pb": 0.5,
                         "is_Revenue": 10.0, "bs_Equity": 500.0, "rev_3m_yoy": 0.1})
    return pd.DataFrame(rows)


# 測試 1：同一季只會在其中一份
def test_split_by_quarter_without_overlap():
    parts = split(fake_panel())
    keys = {name: set(zip(df["year"], df["quarter"])) for name, df in parts.items()}
    assert not keys["train"] & keys["val"]
    assert not keys["train"] & keys["test"]
    assert not keys["val"] & keys["test"]
    assert parts["train"]["year"].max() == 2021
    assert set(parts["val"]["year"]) == {2022}
    assert parts["test"]["year"].min() == 2023
    assert sum(len(df) for df in parts.values()) == len(fake_panel())


def test_prepare_drops_suspect_and_missing_target():
    panel = fake_panel()
    panel.loc[0, "shares_suspect"] = True
    panel.loc[1, "log_pb"] = np.nan
    df, report = prepare(panel, "log_pb")
    assert len(df) == len(panel) - 2
    assert report == {"shares_suspect": 1, "missing_target": 1}


# 測試 6：X 不含目標相關欄位
def test_get_xy_excludes_target_columns():
    X, y = get_xy(fake_panel(), "log_mcap")
    assert list(X.columns) == ["industry", "bs_Equity", "is_Revenue", "rev_3m_yoy"]
    assert y.name == "log_market_cap"

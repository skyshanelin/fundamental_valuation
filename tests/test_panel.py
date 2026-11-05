import numpy as np
import pandas as pd
import pytest

from fv.panel import FORBIDDEN, build_panel, feature_columns

DAYS = pd.bdate_range("2014-10-01", "2016-06-30")
QUARTER_ENDS = ["2015-03-31", "2015-06-30", "2015-09-30", "2015-12-31", "2016-03-31", "2016-06-30"]


def statement(rows):
    return pd.DataFrame(rows, columns=["date", "stock_id", "type", "value", "origin_name"])


@pytest.fixture
def raw_dir(tmp_path):
    """一家公司 1101、6 季的假資料。2015Q4 淨值為負。"""
    sid = "1101"
    fs, bs, cf = [], [], []
    for i, d in enumerate(QUARTER_ENDS):
        fs += [(d, sid, "Revenue", 100.0 + i, "營業收入"), (d, sid, "PER", 15.0, "本益比")]
        equity = -50.0 if d == "2015-12-31" else 500.0
        bs += [(d, sid, "OrdinaryShare", 1000.0, "普通股股本"),
               (d, sid, "EquityAttributableToOwnersOfParent", equity, "歸屬於母公司業主之權益合計"),
               (d, sid, "EquityAttributableToOwnersOfParent_per", 50.0, "")]
        cf += [(d, sid, "CashFlowsFromOperatingActivities", 10.0 * (int(d[5:7]) // 3), "營業活動")]
    price = pd.DataFrame({"date": DAYS.strftime("%Y-%m-%d"), "stock_id": sid, "close": 20.0})
    shares = pd.DataFrame({"date": DAYS.strftime("%Y-%m-%d"), "stock_id": sid,
                           "NumberOfSharesIssued": 100})
    periods = pd.period_range("2014-01", "2016-05", freq="M")
    revenue = pd.DataFrame({"date": [(p + 1).to_timestamp().strftime("%Y-%m-%d") for p in periods],
                            "stock_id": sid, "revenue": 30.0,
                            "revenue_year": [p.year for p in periods],
                            "revenue_month": [p.month for p in periods], "create_time": None})
    for folder, df in [("financial_statements", statement(fs)), ("balance_sheet", statement(bs)),
                       ("cash_flows", statement(cf)), ("price", price),
                       ("shareholding", shares), ("month_revenue", revenue)]:
        (tmp_path / folder).mkdir()
        df.to_parquet(tmp_path / folder / f"{sid}.parquet", index=False)
    return tmp_path


UNIVERSE = pd.DataFrame({"stock_id": ["1101"], "stock_name": ["台泥"], "industry": ["水泥工業"]})


@pytest.fixture
def panel(raw_dir):
    return build_panel(UNIVERSE, DAYS, root=raw_dir)[0]


# 測試 9：季度範圍、唯一鍵、市值日晚於截止日
def test_quarters_and_keys(panel):
    # 2016Q2 的市值日 8/15 超出交易日曆，要排除
    assert panel[["year", "quarter"]].values.tolist() == [[2015, 1], [2015, 2], [2015, 3], [2015, 4], [2016, 1]]
    assert not panel.duplicated(["stock_id", "year", "quarter"]).any()
    assert panel["target_date"].iloc[0] == pd.Timestamp("2015-05-18")  # 5/15 週五 → 5/18 週一
    assert panel["target_date"].iloc[3] == pd.Timestamp("2016-04-01")


def test_no_price_derived_features(panel):
    features = feature_columns(panel)
    assert features
    assert not [c for c in features if FORBIDDEN.search(c)]
    assert "close" not in features and "market_cap" not in features
    assert not [c for c in panel.columns if c.endswith("_per")]


def test_values(panel):
    row = panel.iloc[1]                               # 2015Q2
    assert row["industry"] == "水泥工業"
    assert row["market_cap"] == 2000.0               # 20 元 × 100 股
    assert row["log_market_cap"] == pytest.approx(np.log(2000.0))
    assert row["shares_source"] == "shareholding"
    assert not row["shares_suspect"]
    assert row["cf_CashFlowsFromOperatingActivities"] == 10.0   # 累計 20 − 10
    assert row["rev_3m"] == 90.0
    assert panel["is_Revenue_ttm"].tolist()[3] == 100 + 101 + 102 + 103


# 測試 10：淨值 ≤ 0 時 log_pb 為 NaN
def test_log_pb(panel):
    assert panel["log_pb"].iloc[0] == pytest.approx(np.log(2000.0 / 500.0))
    assert np.isnan(panel["log_pb"].iloc[3])


def test_report_counts_dropped_rows(raw_dir):
    (raw_dir / "price" / "1101.parquet").unlink()
    pd.DataFrame(columns=["date", "stock_id", "close"]).to_parquet(raw_dir / "price" / "1101.parquet")
    panel, report = build_panel(UNIVERSE, DAYS, root=raw_dir)
    assert panel.empty
    assert report["dropped_no_close"] == 5

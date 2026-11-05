import numpy as np
import pandas as pd
import pytest

from fv.market_value import clean_shares, close_on, shares_on, validate

DAYS = pd.bdate_range("2024-01-01", "2024-12-31")


def shareholding(values, start="2024-01-01"):
    dates = pd.bdate_range(start, periods=len(values))
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "NumberOfSharesIssued": values})


# 測試 6：清掉回跳的錯誤，保留真正的減資
def test_clean_shares_removes_reverting_spike():
    values = [1000] * 5 + [100] * 30 + [1001] * 5      # 少一位數 30 天後修正
    s = clean_shares(shareholding(values))
    assert len(s) == 10
    assert (s >= 1000).all()


def test_clean_shares_keeps_permanent_reduction():
    values = [1000] * 5 + [400] * 100                   # 減資後不回來
    s = clean_shares(shareholding(values))
    assert len(s) == 105
    assert s.iloc[-1] == 400


def test_clean_shares_keeps_change_that_reverts_too_late():
    values = [1000] * 5 + [100] * 70 + [1000] * 5       # 超過 60 筆才回來
    assert len(clean_shares(shareholding(values))) == 80


# 測試 7：30 天內沒有股權資料就改用股本 ÷ 10
def test_shares_on_prefers_shareholding():
    s = clean_shares(shareholding([500] * 10))
    implied = pd.Series([480.0], index=pd.to_datetime(["2023-12-31"]))
    assert shares_on(s, implied, pd.Timestamp("2024-01-20")) == (500, "shareholding")


def test_shares_on_falls_back_to_capital_stock():
    s = clean_shares(shareholding([500] * 10, start="2023-01-02"))  # 2023-01 之後就沒資料
    implied = pd.Series([480.0, 490.0, 495.0],
                        index=pd.to_datetime(["2023-12-31", "2024-03-31", "2024-06-30"]))
    assert shares_on(s, implied, pd.Timestamp("2024-05-16")) == (490.0, "capital_stock")


def test_shares_on_nothing_available():
    assert clean_shares(pd.DataFrame()).empty        # 快取的空檔沒有欄位
    empty = clean_shares(shareholding([]))
    shares, source = shares_on(empty, pd.Series(dtype=float), pd.Timestamp("2024-05-16"))
    assert np.isnan(shares) and source is None


# 測試 8：停牌往前找，超過 5 個交易日就放棄
def close_series(dates):
    return pd.Series(10.0, index=pd.to_datetime(dates))


def test_close_on_exact_day():
    assert close_on(close_series(["2024-05-16"]), pd.Timestamp("2024-05-16"), DAYS) == 10.0


def test_close_on_within_five_trading_days():
    # 5/9（週四）之後到 5/16 共有 5 個交易日沒成交
    assert close_on(close_series(["2024-05-09"]), pd.Timestamp("2024-05-16"), DAYS) == 10.0


def test_close_on_too_old_is_nan():
    assert np.isnan(close_on(close_series(["2024-05-08"]), pd.Timestamp("2024-05-16"), DAYS))


def test_close_on_no_price():
    assert np.isnan(close_on(pd.Series(dtype=float), pd.Timestamp("2024-05-16"), DAYS))


# 測試 11：log 誤差中位數 ≥ 0.01 判定失敗
def test_validate_passes_and_fails():
    good = pd.DataFrame({"market_cap": [100.0, 200.0, 300.0],
                         "reference_market_cap": [100.5, 199.0, 300.0]})
    table, median, passed = validate(good)
    assert median == pytest.approx(abs(np.log(100.0 / 100.5)))
    assert passed
    bad = good.assign(reference_market_cap=[110.0, 220.0, 300.0])
    assert not validate(bad)[2]

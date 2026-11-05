import numpy as np
import pandas as pd
import pytest

from fv.revenue import revenue_features


def months(start, n, value=lambda i: 100.0):
    """從 start（'YYYY-MM'）起連續 n 個月的營收。"""
    periods = pd.period_range(start, periods=n, freq="M")
    return pd.DataFrame({
        "date": [(p + 1).to_timestamp().strftime("%Y-%m-%d") for p in periods],
        "stock_id": "2330",
        "revenue": [value(i) for i in range(n)],
        "revenue_year": [p.year for p in periods],
        "revenue_month": [p.month for p in periods],
        "create_time": None,
    })


# 測試 5：只用法定公布日（次月 10 日）早於市值日的月份
def test_uses_only_months_published_before_target():
    raw = months("2023-01", 17, value=lambda i: float(i + 1))  # 2023-01 … 2024-05
    f = revenue_features(raw, pd.Timestamp("2024-05-16"))
    # 2024-04 營收在 5/10 公布可用；2024-05 營收 6/10 才公布不可用
    assert f["rev_3m"] == 14 + 15 + 16          # 2024-02、03、04
    assert f["rev_12m"] == sum(range(5, 17))    # 2023-05 … 2024-04
    assert f["rev_3m_yoy"] == pytest.approx((14 + 15 + 16) / (2 + 3 + 4) - 1)


def test_month_published_on_target_day_is_not_used():
    raw = months("2023-01", 16)                        # 到 2024-04，4 月營收 5/10 公布
    f = revenue_features(raw, pd.Timestamp("2024-05-10"))
    assert f["rev_3m"] == 300.0                        # 用的是 1–3 月，不含 4 月


def test_create_time_is_ignored():
    raw = months("2023-01", 16).assign(create_time="2026-01-01")  # 事後重抓的日期
    assert revenue_features(raw, pd.Timestamp("2024-05-16"))["rev_3m"] == 300.0


def test_stale_revenue_is_nan():
    raw = months("2023-01", 12)                        # 最後是 2023-12
    f = revenue_features(raw, pd.Timestamp("2024-05-16"))
    assert all(np.isnan(v) for v in f.values())


def test_missing_month_inside_window_is_nan():
    raw = months("2023-01", 16)
    raw = raw[~((raw.revenue_year == 2024) & (raw.revenue_month == 3))]
    f = revenue_features(raw, pd.Timestamp("2024-05-16"))
    assert np.isnan(f["rev_3m"]) and np.isnan(f["rev_12m"])


def test_empty_revenue():
    f = revenue_features(months("2023-01", 0), pd.Timestamp("2024-05-16"))
    assert set(f) == {"rev_3m", "rev_3m_yoy", "rev_12m"}
    assert all(np.isnan(v) for v in f.values())

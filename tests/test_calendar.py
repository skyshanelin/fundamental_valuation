import pandas as pd
import pytest

from fv.calendar import target_date

# 2024 年的平日當作交易日，再挖掉幾天模擬假日
DAYS = pd.bdate_range("2024-01-01", "2025-12-31").drop(pd.to_datetime(["2024-05-16", "2025-04-01"]))


# 測試 1：截止日之後的第一個交易日（截止日當天不算）
@pytest.mark.parametrize("year, quarter, expected", [
    (2024, 1, "2024-05-17"),  # 5/15 週三，5/16 挖掉當假日 → 5/17
    (2024, 2, "2024-08-15"),  # 8/14 週三是交易日，但不能選 → 8/15
    (2024, 3, "2024-11-15"),  # 11/14 週四 → 11/15 週五
    (2023, 4, "2024-04-01"),  # 次年 3/31 週日 → 4/1 週一
    (2024, 4, "2025-04-02"),  # 次年 3/31 週一；4/1 挖掉 → 4/2
])
def test_target_date(year, quarter, expected):
    assert target_date(year, quarter, DAYS) == pd.Timestamp(expected)


def test_target_date_beyond_calendar_is_none():
    assert target_date(2025, 4, DAYS) is None

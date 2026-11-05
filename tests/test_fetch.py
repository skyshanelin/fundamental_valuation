from datetime import datetime

import pandas as pd
import pytest

from fv import config, fetch


class FakeClient:
    """假的 FinMind client：記錄被呼叫的次數，回傳預先準備好的結果。"""

    def __init__(self, results):
        self.results = results  # stock_id -> DataFrame 或 Exception
        self.calls = []

    def __call__(self, dataset, data_id, start_date, end_date):
        self.calls.append(data_id)
        result = self.results[data_id]
        if isinstance(result, Exception):
            raise result
        return result


def sample_df(stock_id):
    return pd.DataFrame({"date": ["2024-01-02"], "stock_id": [stock_id], "close": [600.0]})


DATASET = "TaiwanStockPrice"


# 測試 1：檔案已存在時不送請求
def test_existing_file_is_skipped(tmp_path):
    client = FakeClient({"2330": sample_df("2330")})
    fetch.fetch_stock(client, DATASET, "2330", "2015-01-01", "2024-12-31", root=tmp_path)
    fetch.fetch_stock(client, DATASET, "2330", "2015-01-01", "2024-12-31", root=tmp_path)
    assert client.calls == ["2330"]


def test_saved_file_matches_download(tmp_path):
    client = FakeClient({"2330": sample_df("2330")})
    path = fetch.fetch_stock(client, DATASET, "2330", "2015-01-01", "2024-12-31", root=tmp_path)
    assert path == tmp_path / "price" / "2330.parquet"
    pd.testing.assert_frame_equal(pd.read_parquet(path), sample_df("2330"))


# 測試 2：撞額度上限就停止，不留 .tmp 或半成品
def test_quota_stops_batch_and_leaves_no_partial_file(tmp_path):
    client = FakeClient({
        "1101": sample_df("1101"),
        "1102": fetch.QuotaExceeded("upper limit"),
        "1103": sample_df("1103"),
    })
    report = fetch.fetch_all(client, DATASET, ["1101", "1102", "1103"],
                             "2015-01-01", "2024-12-31", root=tmp_path,
                             limiter=fetch.RateLimiter(sleep=lambda s: None), now=lambda: SATURDAY)
    assert client.calls == ["1101", "1102"]
    assert report.stopped
    assert report.done == ["1101"]
    assert report.remaining == ["1102", "1103"]
    files = sorted(p.name for p in (tmp_path / "price").iterdir())
    assert files == ["1101.parquet"]


def test_rerun_after_quota_continues_from_breakpoint(tmp_path):
    first = FakeClient({"1101": sample_df("1101"), "1102": fetch.QuotaExceeded("upper limit")})
    no_wait = fetch.RateLimiter(sleep=lambda s: None)
    fetch.fetch_all(first, DATASET, ["1101", "1102"], "2015-01-01", "2024-12-31",
                    root=tmp_path, limiter=no_wait, now=lambda: SATURDAY)
    second = FakeClient({"1101": sample_df("1101"), "1102": sample_df("1102")})
    report = fetch.fetch_all(second, DATASET, ["1101", "1102"], "2015-01-01", "2024-12-31",
                             root=tmp_path, limiter=no_wait, now=lambda: SATURDAY)
    assert second.calls == ["1102"]
    assert report.skipped == ["1101"]
    assert not report.stopped


# 測試 3：空結果存成空檔，重跑跳過
def test_empty_result_is_saved_and_skipped_on_rerun(tmp_path):
    client = FakeClient({"9999": pd.DataFrame()})
    path = fetch.fetch_stock(client, DATASET, "9999", "2015-01-01", "2024-12-31", root=tmp_path)
    assert path.exists()
    assert pd.read_parquet(path).empty
    fetch.fetch_stock(client, DATASET, "9999", "2015-01-01", "2024-12-31", root=tmp_path)
    assert client.calls == ["9999"]


# 限速：一小時內第 551 次請求要等
def test_rate_limiter_waits_after_hourly_budget():
    now = [0.0]
    waits = []

    def fake_sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    limiter = fetch.RateLimiter(max_per_hour=3, clock=lambda: now[0], sleep=fake_sleep)
    for _ in range(3):
        limiter.wait()
        now[0] += 10
    limiter.wait()
    assert waits == [3600 - 30]


# 週日 00:00–07:00 維護時段
@pytest.mark.parametrize("moment, expected", [
    (datetime(2026, 11, 1, 0, 0), True),    # 週日 00:00
    (datetime(2026, 11, 1, 6, 59), True),   # 週日 06:59
    (datetime(2026, 11, 1, 7, 0), False),   # 週日 07:00
    (datetime(2026, 10, 31, 3, 0), False),  # 週六
])
def test_maintenance_window(moment, expected):
    assert fetch.in_maintenance(moment) is expected


class DatasetClient:
    """依 (dataset, stock_id) 回傳結果，並記錄請求順序。"""

    def __init__(self, errors=None):
        self.errors = errors or {}
        self.calls = []

    def __call__(self, dataset, data_id, start_date, end_date):
        self.calls.append((data_id, dataset))
        error = self.errors.get((data_id, dataset))
        if error:
            raise error
        return sample_df(data_id)


TWO_DATASETS = ["TaiwanStockPrice", "TaiwanStockMonthRevenue"]
SATURDAY = datetime(2026, 10, 31, 12, 0)


def run_universe(client, stock_ids, root, now=lambda: SATURDAY):
    return fetch.fetch_universe(client, stock_ids, TWO_DATASETS, "2015-01-01", "2024-12-31",
                                root=root, limiter=fetch.RateLimiter(sleep=lambda s: None), now=now)


# 1b 測試 4：外圈逐檔、內圈逐 dataset
def test_fetch_universe_is_stock_major(tmp_path):
    client = DatasetClient()
    report = run_universe(client, ["1101", "2330"], tmp_path)
    assert client.calls == [("1101", "TaiwanStockPrice"), ("1101", "TaiwanStockMonthRevenue"),
                            ("2330", "TaiwanStockPrice"), ("2330", "TaiwanStockMonthRevenue")]
    assert report.done == ["1101", "2330"]
    assert not report.stopped


# 1b 測試 5：撞額度上限停止，remaining 從當下這檔算起
def test_fetch_universe_quota_stops(tmp_path):
    client = DatasetClient({("2330", "TaiwanStockMonthRevenue"): fetch.QuotaExceeded("upper limit")})
    report = run_universe(client, ["1101", "2330", "2454"], tmp_path)
    assert report.stopped
    assert report.done == ["1101"]
    assert report.remaining == ["2330", "2454"]
    assert ("2454", "TaiwanStockPrice") not in client.calls


# 1b 測試 6：跑到一半進入維護時段就停止
def test_fetch_universe_stops_when_maintenance_starts(tmp_path):
    moments = iter([SATURDAY, SATURDAY, datetime(2026, 11, 1, 0, 0)])
    client = DatasetClient()
    report = run_universe(client, ["1101", "2330"], tmp_path, now=lambda: next(moments))
    assert report.stopped
    assert report.done == ["1101"]
    assert report.remaining == ["2330"]
    assert len(client.calls) == 2


# 1b 測試 7：單一錯誤記錄後繼續
def test_fetch_universe_records_error_and_continues(tmp_path):
    client = DatasetClient({("1101", "TaiwanStockPrice"): RuntimeError("boom")})
    report = run_universe(client, ["1101", "2330"], tmp_path)
    assert report.failed == [("1101", "TaiwanStockPrice", "boom")]
    assert report.done == ["2330"]
    assert ("1101", "TaiwanStockMonthRevenue") in client.calls
    assert not (tmp_path / "price" / "1101.parquet").exists()


# 1b 測試 8：重跑只補抓缺的
def test_fetch_universe_rerun_fetches_only_missing(tmp_path):
    run_universe(DatasetClient({("1101", "TaiwanStockPrice"): RuntimeError("boom")}),
                 ["1101", "2330"], tmp_path)
    client = DatasetClient()
    report = run_universe(client, ["1101", "2330"], tmp_path)
    assert client.calls == [("1101", "TaiwanStockPrice")]
    assert report.done == ["1101"]
    assert report.skipped == ["2330"]


# 測試 9：token 不出現在例外訊息
def test_token_is_scrubbed_from_client_errors():
    token = "secret-token-123"

    class BrokenLoader:
        def login_by_token(self, api_token):
            pass

        def get_data(self, **kwargs):
            raise RuntimeError(f"bad request ?token={token}")

    client = fetch.finmind_client(token, loader=BrokenLoader())
    with pytest.raises(RuntimeError) as info:
        client(DATASET, "2330", "2015-01-01", "2024-12-31")
    assert token not in str(info.value)


def test_quota_message_becomes_quota_exceeded():
    class QuotaLoader:
        def login_by_token(self, api_token):
            pass

        def get_data(self, **kwargs):
            raise Exception("Requests reach the upper limit. https://finmindtrade.com/")

    client = fetch.finmind_client("t", loader=QuotaLoader())
    with pytest.raises(fetch.QuotaExceeded):
        client(DATASET, "2330", "2015-01-01", "2024-12-31")


def test_get_token_missing_does_not_leak(monkeypatch):
    monkeypatch.delenv("FINMIND_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="FINMIND_TOKEN"):
        config.get_token()


def test_get_token_reads_env(monkeypatch):
    monkeypatch.setenv("FINMIND_TOKEN", "abc")
    assert config.get_token() == "abc"

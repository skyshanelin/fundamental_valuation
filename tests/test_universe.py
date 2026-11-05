import pandas as pd

from fv.universe import load_universe


def info(rows):
    return pd.DataFrame(rows, columns=["industry_category", "stock_id", "stock_name", "type", "date"])


# 測試 1：任一列屬於排除產業，整檔排除
def test_excluded_industries_drop_whole_stock():
    df = info([
        ("水泥工業", "1101", "台泥", "twse", "2024-01-02"),
        ("金融保險", "2881", "富邦金", "twse", "2024-01-02"),
        ("其他", "2881", "富邦金", "twse", "2024-01-02"),
        ("ETF", "0050", "元大台灣50", "twse", "2024-01-02"),
        ("存託憑證", "9105", "泰金寶-DR", "twse", "2024-01-02"),
        ("創新板股票", "2254", "巨鎧精密", "twse", "2024-01-02"),
        ("創新版股票", "6987", "某創新", "twse", "2024-01-02"),
    ])
    assert load_universe(df)["stock_id"].tolist() == ["1101"]


# 測試 2：上櫃、0 開頭、5 碼以上都排除
def test_only_twse_four_digit_codes():
    df = info([
        ("水泥工業", "1101", "台泥", "twse", "2024-01-02"),
        ("半導體業", "5347", "世界", "tpex", "2024-01-02"),
        ("其他", "0056", "高股息", "twse", "2024-01-02"),
        ("其他", "00878", "國泰永續", "twse", "2024-01-02"),
        ("其他", "910322", "康師傅", "twse", "2024-01-02"),
    ])
    assert load_universe(df)["stock_id"].tolist() == ["1101"]


# 測試 3：每檔一列；去掉大類後取最新日期
def test_one_row_per_stock_with_specific_latest_industry():
    df = info([
        ("電子工業", "2330", "台積電", "twse", "2024-01-02"),
        ("半導體業", "2330", "台積電", "twse", "2020-06-03"),
        ("觀光事業", "2707", "晶華", "twse", "2020-06-03"),
        ("觀光餐旅", "2707", "晶華", "twse", "2024-01-02"),
        ("化學生技醫療", "1720", "生達", "twse", "2024-01-02"),
        ("生技醫療業", "1720", "生達", "twse", "2020-06-03"),
        ("電子工業", "2399", "只有大類", "twse", "2024-01-02"),
    ])
    result = load_universe(df).set_index("stock_id")["industry"].to_dict()
    assert result == {"1720": "生技醫療業", "2330": "半導體業", "2399": "電子工業", "2707": "觀光餐旅"}


def test_missing_date_does_not_win():
    df = info([
        ("觀光餐旅", "2707", "晶華", "twse", "2024-01-02"),
        ("觀光事業", "2707", "晶華", "twse", None),
    ])
    assert load_universe(df)["industry"].tolist() == ["觀光餐旅"]


def test_output_columns():
    df = info([("水泥工業", "1101", "台泥", "twse", "2024-01-02")])
    assert load_universe(df).columns.tolist() == ["stock_id", "stock_name", "industry"]

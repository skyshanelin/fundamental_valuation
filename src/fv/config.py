import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

START_DATE = "2015-01-01"

# FinMind dataset -> data/raw/ 底下的子資料夾（DESIGN §10）
DATASETS = {
    "TaiwanStockFinancialStatements": "financial_statements",
    "TaiwanStockBalanceSheet": "balance_sheet",
    "TaiwanStockCashFlowsStatement": "cash_flows",
    "TaiwanStockMonthRevenue": "month_revenue",
    "TaiwanStockPrice": "price",
    "TaiwanStockShareholding": "shareholding",
}


def get_token():
    """從環境變數讀 FinMind token；錯誤訊息只說沒設定，不印任何值。"""
    token = os.environ.get("FINMIND_TOKEN")
    if not token:
        raise RuntimeError("環境變數 FINMIND_TOKEN 未設定")
    return token

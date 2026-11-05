"""財報 long format → 「公司 × 季」寬表（DESIGN §7、§12.6）。"""
import pandas as pd

KEYS = ["stock_id", "year", "quarter"]
QUARTER_OF_MONTH = {3: 1, 6: 2, 9: 3, 12: 4}

# 抽樣 215 家中 ≥ 90% 公司都有的科目（2026-11-02 實測）
IS_ITEMS = [
    "Revenue", "CostOfGoodsSold", "GrossProfit", "OperatingExpenses", "OperatingIncome",
    "TotalNonoperatingIncomeAndExpense", "PreTaxIncome", "TAX", "IncomeFromContinuingOperations",
    "IncomeAfterTaxes", "EquityAttributableToOwnersOfParent", "OtherComprehensiveIncome",
    "TotalConsolidatedProfitForThePeriod", "EPS",
]
BS_ITEMS = [
    "CashAndCashEquivalents", "CurrentFinancialAssetsAtFairvalueThroughProfitOrLoss",
    "AccountsReceivableNet", "Inventories", "OtherCurrentAssets", "CurrentAssets",
    "PropertyPlantAndEquipment", "RightOfUseAsset", "IntangibleAssets", "DeferredTaxAssets",
    "OtherNoncurrentAssets", "NoncurrentAssets", "TotalAssets",
    "ShorttermBorrowings", "AccountsPayable", "OtherPayables", "CurrentTaxLiabilities",
    "OtherCurrentLiabilities", "CurrentLiabilities", "OtherNoncurrentLiabilities",
    "NoncurrentLiabilities", "Liabilities",
    "OrdinaryShare", "CapitalStock", "CapitalSurplus", "LegalReserve",
    "UnappropriatedRetainedEarningsAaccumulatedDeficit", "RetainedEarnings", "OtherEquityInterest",
    "EquityAttributableToOwnersOfParent", "Equity",
]
# 不含期初 / 期末現金餘額（時點數字）與和損益表重複的稅前淨利
CF_ITEMS = [
    "CashFlowsFromOperatingActivities", "NetCashInflowFromOperatingActivities",
    "CashReceivedThroughOperations", "TotalIncomeLossItems", "Depreciation", "AmortizationExpense",
    "InterestExpense", "InterestIncome", "PayTheInterest", "ReceivableIncrease", "InventoryIncrease",
    "AccountsPayable", "OtherNonCurrentLiabilitiesIncrease", "PropertyAndPlantAndEquipment",
    "CashProvidedByInvestingActivities", "DecreaseInShortTermLoans", "RentalPrincipalRepayments",
    "CashFlowsProvidedFromFinancingActivities", "CashBalancesIncrease",
]


def to_wide(raw, prefix, items=None):
    """依 type pivot 成寬表；丟掉 _per（佔總資產百分比）科目，欄名加上 prefix。"""
    if raw.empty:  # 查無資料時快取的是沒有欄位的空檔
        return pd.DataFrame(columns=KEYS)
    df = raw[~raw["type"].str.endswith("_per")]
    if items is not None:
        df = df[df["type"].isin(items)]
    if df.empty:
        return pd.DataFrame(columns=KEYS)
    date = pd.to_datetime(df["date"])
    df = df.assign(year=date.dt.year, quarter=date.dt.month.map(QUARTER_OF_MONTH))
    df = df.dropna(subset=["quarter"]).astype({"quarter": int})
    wide = df.pivot_table(index=KEYS, columns="type", values="value", aggfunc="last")
    wide.columns = [f"{prefix}{c}" for c in wide.columns]
    return wide.reset_index()


def decumulate(wide, cols):
    """年初累計 → 單季：Q1 不變，Qn = 累計 n − 累計 n−1；缺前一季時為 NaN。"""
    w = wide.sort_values(KEYS).reset_index(drop=True)
    by_year = w.groupby(["stock_id", "year"])
    previous = by_year[cols].shift()
    consecutive = by_year["quarter"].shift() == w["quarter"] - 1
    single = (w[cols] - previous).where(consecutive, axis=0)
    w[cols] = w[cols].where(w["quarter"] == 1, single, axis=0)
    return w


def add_ttm(wide, cols):
    """近四季合計，欄名加 _ttm；不是連續 4 季時為 NaN。"""
    w = wide.sort_values(KEYS).reset_index(drop=True)
    by_stock = w.groupby("stock_id")
    total = by_stock[cols].rolling(4, min_periods=4).sum().reset_index(level=0, drop=True)
    index = w["year"] * 4 + w["quarter"]
    span = index - by_stock["year"].shift(3) * 4 - by_stock["quarter"].shift(3)
    ttm = total.where(span == 3, axis=0)
    ttm.columns = [f"{c}_ttm" for c in cols]
    return pd.concat([w, ttm], axis=1)

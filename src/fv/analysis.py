"""階段 4 分析：特徵分組、SHAP 彙總、分組 permutation importance（DESIGN §15）。"""
import numpy as np
import pandas as pd

from fv.evaluate import metrics

# 群組代號 → 報告用的說明；順序也是表格的預設順序
GROUPS = {
    "balance_sheet": "資產負債表",
    "income_quarter": "損益表（單季）",
    "income_ttm": "損益表（近四季）",
    "cash_flow": "現金流量表",
    "revenue": "月營收",
    "industry": "產業",
}
MISSING = "missingindicator_"


def original_feature(column):
    """前處理後的欄名 → 原始特徵名。num__x、num__missingindicator_x 都還原成 x；產業 one-hot 一律是 industry。"""
    name = column.split("__", 1)[-1]
    if name.startswith("industry_"):
        return "industry"
    return name.removeprefix(MISSING)


def group_of(feature):
    """原始特徵名 → 群組（DESIGN §15.1 Q43，依前綴判斷）。"""
    if feature == "industry":
        return "industry"
    if feature.startswith("bs_"):
        return "balance_sheet"
    if feature.startswith("is_"):
        return "income_ttm" if feature.endswith("_ttm") else "income_quarter"
    if feature.startswith("cf_"):
        return "cash_flow"
    if feature.startswith("rev_"):
        return "revenue"
    raise ValueError(f"不認得的特徵前綴：{feature}")


def feature_groups(names):
    """前處理後的欄名 → 每欄一列的對照表（column、feature、group），順序與 names 相同。"""
    features = [original_feature(c) for c in names]
    return pd.DataFrame({"column": list(names), "feature": features, "group": [group_of(f) for f in features]})


def summarize(per_row):
    """逐列的貢獻表 → 平均 |貢獻|、平均貢獻（有正負）、占比，依平均 |貢獻| 由大到小。"""
    mean_abs = per_row.abs().mean()
    table = pd.DataFrame({"mean_abs": mean_abs, "mean": per_row.mean(), "share": mean_abs / mean_abs.sum()})
    return table.sort_values("mean_abs", ascending=False)


def shap_by_feature(contrib, names):
    """把 LightGBM pred_contrib 的輸出彙總到原始特徵與群組。

    contrib 的欄數 = len(names) + 1，最後一欄是基準值（期望預測）。
    同一原始特徵（或同一群組）的欄位先逐列相加再取絕對值，數值欄與缺值指示欄的效果才不會互相抵銷不計。
    回傳 (欄位層表, 群組層表)；欄位層表多一欄 group。
    """
    contrib = np.asarray(contrib, dtype=float)
    if contrib.ndim != 2 or contrib.shape[1] != len(names) + 1:
        raise ValueError(f"contrib 應有 {len(names) + 1} 欄（{len(names)} 個特徵 + 基準值），實際是 {contrib.shape}")
    mapping = feature_groups(names)
    values = pd.DataFrame(contrib[:, :-1], columns=list(names))

    per_feature = values.T.groupby(mapping["feature"].to_numpy()).sum().T
    by_feature = summarize(per_feature)
    by_feature["group"] = [group_of(f) for f in by_feature.index]
    by_feature.index.name = "feature"

    per_group = values.T.groupby(mapping["group"].to_numpy()).sum().T
    by_group = summarize(per_group)
    by_group.index.name = "group"
    return by_feature, by_group


def group_permutation(model, X, y, groups, n_repeats=5, seed=42):
    """分組 permutation importance：每群的欄位用同一個列順序一起打亂，看 RMSE 增加多少。

    model 是已訓練好、吃原始 X 的模型（例如整條 Pipeline）。不改動傳入的 X。
    回傳 (表：index = 群組，rmse_increase、rmse_increase_std、n_columns，依增加量由大到小；基準 RMSE)。
    """
    rng = np.random.default_rng(seed)
    base = metrics(y, model.predict(X))["rmse"]
    rows = {}
    for name, columns in groups.items():
        increases = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            order = rng.permutation(len(X))
            shuffled[columns] = X[columns].iloc[order].to_numpy()   # 同一列順序，保留群內相關
            increases.append(metrics(y, model.predict(shuffled))["rmse"] - base)
        rows[name] = {"rmse_increase": float(np.mean(increases)), "rmse_increase_std": float(np.std(increases)),
                      "n_columns": len(columns)}
    table = pd.DataFrame.from_dict(rows, orient="index").sort_values("rmse_increase", ascending=False)
    table.index.name = "group"
    return table, base


def lag_pairs(rows, column):
    """同一家公司「相鄰兩季」的 (前一季, 後一季) 值；中間缺季的不算相鄰。"""
    r = rows.assign(period=rows["year"] * 4 + rows["quarter"]).sort_values(["stock_id", "period"])
    prev = r.groupby("stock_id")[[column, "period"]].shift(1)
    adjacent = (r["period"] - prev["period"]) == 1
    return pd.DataFrame({"stock_id": r["stock_id"], "prev": prev[column], "curr": r[column]})[adjacent]


def safe_corr(a, b, min_pairs=3):
    """相關係數；對數太少或其中一邊完全不變時回傳 NaN（不跳警告）。"""
    if len(a) < min_pairs or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def relative_residuals(pred_df, min_quarters=8):
    """相對殘差（DESIGN §15.1 Q45–Q47）。

    pred_df 需有 stock_id、year、quarter、y、y_pred（可另有 industry、stock_name 等，會照抄到公司表）。
    殘差 = 實際 − 預測（正值 = 市場價格高於基本面估值）；相對殘差 = 殘差 − 同一季全體的平均殘差。
    回傳 (逐列表：加上 resid、rel_resid；
          公司表：index = stock_id，n_quarters、mean_rel_resid、mean_resid、autocorr、n_pairs，
                  只留季數 ≥ min_quarters 的公司，依 mean_rel_resid 由高估到低估排序)。
    autocorr 是同公司相鄰兩季相對殘差的相關係數；相鄰對數少於 3 時為 NaN。
    """
    rows = pred_df.copy()
    rows["resid"] = rows["y"] - rows["y_pred"]
    rows["rel_resid"] = rows["resid"] - rows.groupby(["year", "quarter"])["resid"].transform("mean")

    extra = [c for c in rows.columns if c not in {"stock_id", "year", "quarter", "y", "y_pred", "resid", "rel_resid"}]
    by_stock = rows.groupby("stock_id")
    companies = pd.DataFrame({
        "n_quarters": by_stock.size(),
        "mean_rel_resid": by_stock["rel_resid"].mean(),
        "mean_resid": by_stock["resid"].mean(),
    })
    for column in extra:
        companies[column] = by_stock[column].first()

    pairs = lag_pairs(rows, "rel_resid")
    grouped = pairs.groupby("stock_id")
    companies["n_pairs"] = grouped.size().reindex(companies.index, fill_value=0)
    corr = grouped.apply(lambda g: safe_corr(g["prev"], g["curr"]), include_groups=False)
    companies["autocorr"] = corr.reindex(companies.index)

    companies = companies[companies["n_quarters"] >= min_quarters]
    return rows, companies.sort_values("mean_rel_resid", ascending=False)

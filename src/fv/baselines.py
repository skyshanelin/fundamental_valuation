"""Baseline 1：同產業 P/B 中位數 × 淨值（DESIGN §5、§13 Q23–Q24）。"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

PARENT = "bs_EquityAttributableToOwnersOfParent"
TOTAL = "bs_Equity"


def positive_log(series):
    return np.log(series.where(series > 0))


class IndustryPB(BaseEstimator, RegressorMixin):
    """log(市值) = 產業 log(P/B) 中位數 + log(淨值)。中位數只用 fit 的資料（訓練集）算。"""

    def fit(self, X, y):
        log_pb = np.asarray(y) - positive_log(X[PARENT]).to_numpy()
        valid = np.isfinite(log_pb)
        by_industry = (X.loc[valid, "industry"].to_frame().assign(log_pb=log_pb[valid])
                       .groupby("industry")["log_pb"].median())
        self.industry_median_ = by_industry.to_dict()
        self.global_median_ = float(np.median(log_pb[valid]))
        self.target_median_ = float(np.median(y))
        return self

    def predict(self, X):
        parent = positive_log(X[PARENT])
        total = positive_log(X[TOTAL])
        log_equity = parent.fillna(total)
        pb = X["industry"].map(self.industry_median_)
        self.fallback_ = {
            "unknown_industry": int(pb.isna().sum()),
            "used_total_equity": int((parent.isna() & total.notna()).sum()),
            "no_equity": int(log_equity.isna().sum()),
        }
        pred = pb.fillna(self.global_median_) + log_equity
        return pred.fillna(self.target_median_).to_numpy()

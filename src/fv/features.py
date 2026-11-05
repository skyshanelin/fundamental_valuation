"""特徵前處理：signed log → 補值 → 標準化，產業 one-hot（DESIGN §7、§13）。"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RATIO_COLUMNS = ["rev_3m_yoy"]  # 已經是比率，不做 log


def signed_log(x):
    """sign(x)·log(1+|x|)：處理虧損等負值，同時壓縮金額的尺度。"""
    return np.sign(x) * np.log1p(np.abs(x))


def numeric_steps(log):
    steps = [("log", FunctionTransformer(signed_log, feature_names_out="one-to-one"))] if log else []
    steps += [("impute", SimpleImputer(strategy="median", add_indicator=True)),
              ("scale", StandardScaler())]
    return Pipeline(steps)


def make_preprocessor(numeric_cols):
    """只定義步驟；fit 時才從資料學補值中位數與標準化參數，所以只能用訓練集 fit。"""
    amount = [c for c in numeric_cols if c not in RATIO_COLUMNS]
    ratio = [c for c in numeric_cols if c in RATIO_COLUMNS]
    return ColumnTransformer([
        ("num", numeric_steps(log=True), amount),
        ("ratio", numeric_steps(log=False), ratio),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["industry"]),
    ], sparse_threshold=0)

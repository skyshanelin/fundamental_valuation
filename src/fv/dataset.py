"""載入 panel、排除不可用的列、依時間切分（DESIGN §6、§13）。"""
import pandas as pd

from fv import config
from fv.panel import TARGET_COLUMNS, feature_columns

TRAIN_LAST_YEAR = 2021
VAL_YEAR = 2022


def load_panel(path=None):
    return pd.read_parquet(path or config.PROCESSED_DIR / "panel.parquet")


def prepare(panel, target):
    """排除 shares_suspect 與缺目標值的列；回傳 (df, 各原因排除的列數)。"""
    column = TARGET_COLUMNS[target]
    suspect = panel["shares_suspect"].astype(bool)
    missing = panel[column].isna() & ~suspect
    report = {"shares_suspect": int(suspect.sum()), "missing_target": int(missing.sum())}
    return panel[~suspect & ~missing].reset_index(drop=True), report


def split(df):
    """依財報年度切分；同一個 (year, quarter) 只會在其中一份。"""
    return {
        "train": df[df["year"] <= TRAIN_LAST_YEAR],
        "val": df[df["year"] == VAL_YEAR],
        "test": df[df["year"] > VAL_YEAR],
    }


def get_xy(df, target):
    """X = industry + 財報 / 營收特徵；目標相關欄位（close、shares、market_cap、log_*）不進 X。"""
    X = df[["industry"] + sorted(feature_columns(df))]
    return X, df[TARGET_COLUMNS[target]]

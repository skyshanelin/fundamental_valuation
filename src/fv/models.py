"""模型 pipeline：前處理（只用訓練集 fit）+ 迴歸模型（DESIGN §5、§13）。"""
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from fv.features import make_preprocessor


def numeric_columns(X):
    return [c for c in X.columns if c != "industry"]


def make_ols(X):
    """Baseline 2：最小平方法線性迴歸。共線欄位由 lstsq 取最小範數解，係數不解讀。"""
    return Pipeline([("pre", make_preprocessor(numeric_columns(X))), ("model", LinearRegression())])

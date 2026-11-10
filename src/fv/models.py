"""模型 pipeline：共用前處理（只用訓練集 fit）+ 迴歸模型（DESIGN §5、§13、§14）。"""
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from fv.features import make_preprocessor


def numeric_columns(X):
    return [c for c in X.columns if c != "industry"]


def make_pipeline(X, estimator):
    """前處理 + 模型包成一個 Pipeline；fit 時前處理只看到傳進來的訓練資料。"""
    return Pipeline([("pre", make_preprocessor(numeric_columns(X))), ("model", estimator)])


def make_ols(X):
    """Baseline 2：最小平方法線性迴歸。共線欄位由 lstsq 取最小範數解，係數不解讀。"""
    return make_pipeline(X, LinearRegression())

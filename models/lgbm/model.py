"""模型 A：LightGBM（Boosting 樹）。

Gradient boosting 依序加入小樹，每棵新樹去擬合目前預測的殘差（負梯度），
learning_rate 控制每棵樹的貢獻；n_estimators × learning_rate 大致決定總學習量。
num_leaves 控制每棵樹的複雜度，min_child_samples 是葉節點最少樣本數（防過擬合）。
"""
from lightgbm import LGBMRegressor

from fv.models import make_pipeline

GRID = {
    "n_estimators": [8000, 12000],
    "learning_rate": [0.1],
    "num_leaves": [7, 10],
    "min_child_samples": [10],
    "colsample_bytree": [0.5, 0.7, 1.0],
}


def build(X, params):
    lgbm = LGBMRegressor(n_jobs=-1, random_state=42, verbosity=-1, **params)
    return make_pipeline(X, lgbm)
   

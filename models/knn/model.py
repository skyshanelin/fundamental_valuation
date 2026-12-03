"""模型 C：KNN 迴歸。

以標準化後財報特徵的歐氏距離找最近的 k 筆，取其 log 市值的（距離加權）平均，
相當於用「財報最像的公司」當可比公司。無法外插到訓練資料的範圍之外。
"""
from sklearn.neighbors import KNeighborsRegressor

from fv.models import make_pipeline

GRID = {
    "n_neighbors": [3,4,5,6,7,8,9,10],
    "weights": ["uniform", "distance"],
}


def build(X, params):
    knn = KNeighborsRegressor(n_jobs=-1, **params)
    return make_pipeline(X, knn)

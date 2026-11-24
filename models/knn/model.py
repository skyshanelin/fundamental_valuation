"""模型 C：K 近鄰迴歸（KNN，instance-based）。

預測一家公司時，在訓練資料裡找財報特徵（標準化後）歐氏距離最近的 k 筆，
取它們 log 市值的平均，等於「用財報最像的公司當可比公司」（對照 Baseline 1 用同產業）。
weights="distance" 讓越近的鄰居權重越大。KNN 對尺度敏感，所以共用前處理的標準化很重要；
它無法預測超出訓練資料範圍的值（例如規模最大的公司會偏低）。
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

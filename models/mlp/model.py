"""模型 B：前饋式神經網路 MLP（DESIGN §5.1）。

relu 隱藏層 + adam；不能吃 NaN 且對尺度敏感，所以依賴前處理的補值與標準化。
early_stopping 只從訓練資料切 10% 判斷何時停止；alpha（L2）與層數用 2022 驗證集挑。
"""
from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from fv.models import make_pipeline

GRID = {
    "hidden_layer_sizes": [(64,), (64, 32), (64, 32, 16), (128,), (128, 64), (128, 64, 32)],
    "alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1],
}


def build(X, params):
    mlp = MLPRegressor(activation="relu", solver="adam", max_iter=500, early_stopping=True,
                             random_state=42, **params)
    pipeline = make_pipeline(X, mlp)
    return TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler())

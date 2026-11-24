"""模型 B：基礎 ANN（前饋式神經網路，DESIGN §5.1）。

MLPRegressor：輸入 → 隱藏層（relu）→ 輸出一個數值，用 adam 最小化平方誤差。
神經網路不吃 NaN、對尺度敏感，所以前處理的補值與標準化對它特別重要。
early_stopping 只從「訓練資料」切 10% 出來判斷何時停止；alpha 是 L2 正則強度，
alpha 與層數用 2022 驗證集挑。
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

"""階段 3：三個模型資料夾、調參與 runner（DESIGN §14.3）。"""
import json

import numpy as np
import pandas as pd
import pytest

from fv.models import make_pipeline
from fv.runner import run
from fv.tuning import load_params, save_params, tune
from models.knn import model as knn
from models.lgbm import model as lgbm
from models.mlp import model as mlp

ALL = [(lgbm, "lgbm"), (mlp, "mlp"), (knn, "knn")]


def fake_panel(n_stocks=30, seed=0):
    """log 市值 ≈ log 淨值 + 雜訊；每年 4 季，2019–2024。"""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_stocks):
        base = rng.uniform(10, 14)
        for year in range(2019, 2025):
            for quarter in (1, 2, 3, 4):
                equity = np.exp(base + rng.normal(0, 0.1))
                rows.append({"stock_id": f"{1000 + s}", "industry": "AB"[s % 2], "year": year,
                             "quarter": quarter, "shares_suspect": False,
                             "log_market_cap": np.log(equity) + 0.5 + rng.normal(0, 0.05),
                             "log_pb": 0.5, "bs_Equity": equity,
                             "is_Revenue": equity * rng.uniform(0.2, 0.4) if rng.random() > 0.1 else np.nan,
                             "rev_3m_yoy": rng.normal(0, 0.1)})
    return pd.DataFrame(rows)


def xy(df):
    from fv.dataset import get_xy
    return get_xy(df, "log_mcap")


def first_params(module, name):
    from sklearn.model_selection import ParameterGrid
    params = ParameterGrid(module.GRID)[0]
    if name == "lgbm":
        params = {**params, "n_estimators": 20}
    return params


# 測試 1：三種模型都能 fit / predict
@pytest.mark.parametrize("module,name", ALL)
def test_every_model_fits_and_predicts(module, name):
    X, y = xy(fake_panel())
    pred = module.build(X, first_params(module, name)).fit(X, y).predict(X)
    assert len(pred) == len(X) and np.isfinite(pred).all()


# 測試 4：固定種子下結果可重現
@pytest.mark.parametrize("module,name", [(lgbm, "lgbm"), (mlp, "mlp")])
def test_seeded_models_are_reproducible(module, name):
    X, y = xy(fake_panel())
    params = first_params(module, name)
    a = module.build(X, params).fit(X, y).predict(X)
    b = module.build(X, params).fit(X, y).predict(X)
    np.testing.assert_allclose(a, b, rtol=1e-12)  # 多核心加總順序不同，只差浮點誤差


# 測試 2：tune 選驗證 RMSE 最低的參數
def test_tune_picks_lowest_validation_rmse():
    from sklearn.dummy import DummyRegressor
    df = fake_panel()
    train, val = df[df.year <= 2021], df[df.year == 2022]

    def build(X, params):  # constant 越接近驗證集平均，RMSE 越低
        return make_pipeline(X, DummyRegressor(strategy="constant", constant=params["c"]))

    target_mean = float(val["log_market_cap"].mean())
    grid = {"c": [0.0, target_mean, target_mean + 5]}
    table, best = tune(build, grid, train, val, "log_mcap")
    assert best == {"c": target_mean}
    assert len(table) == 3 and table["rmse"].is_monotonic_increasing  # 依 RMSE 排序


# 測試 5：JSON 存讀，tuple 還原
def test_params_roundtrip(tmp_path):
    params = {"hidden_layer_sizes": (64, 32), "alpha": 1e-3, "max_features": "sqrt"}
    path = tmp_path / "best.json"
    save_params(params, path)
    assert json.loads(path.read_text(encoding="utf-8"))["hidden_layer_sizes"] == [64, 32]
    assert load_params(path) == params


# 測試 3：沒有 best_params 時 test 階段報錯；tune → test 完整流程
def test_runner_requires_tuning_before_test(tmp_path, monkeypatch):
    import fv.runner
    monkeypatch.setattr(fv.runner, "load_panel", lambda: fake_panel())
    folder = tmp_path / "knn"  # runner 用資料夾名當模型名
    small = type("M", (), {"GRID": {"n_neighbors": [5, 10]}, "build": knn.build})
    with pytest.raises(FileNotFoundError):
        run(small, folder, ["--stage", "test"])
    run(small, folder, ["--stage", "tune"])
    assert (folder / "results" / "best_params_log_mcap.json").exists()
    run(small, folder, ["--stage", "test"])
    metrics = pd.read_csv(folder / "results" / "metrics_log_mcap.csv")
    assert set(metrics["split"]) == {"test"}
    preds = pd.read_parquet(folder / "results" / "predictions" / "knn_log_mcap.parquet")
    assert preds["year"].min() == 2023  # 只有測試集

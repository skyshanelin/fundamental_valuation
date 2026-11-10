"""測試 7：用真實 panel 抽樣跑完兩個 baseline。沒有 data/ 時 skip。"""
import numpy as np
import pytest

from fv import config

PANEL = config.PROCESSED_DIR / "panel.parquet"
pytestmark = pytest.mark.skipif(not PANEL.exists(), reason="沒有 data/processed/panel.parquet")


def test_baselines_on_real_sample():
    from fv.baselines import IndustryPB
    from fv.dataset import get_xy, load_panel, prepare, split
    from fv.models import make_ols

    panel = load_panel()
    stocks = panel["stock_id"].drop_duplicates().sample(40, random_state=0)
    df, _ = prepare(panel[panel["stock_id"].isin(stocks)], "log_mcap")
    parts = split(df)
    X_train, y_train = get_xy(parts["train"], "log_mcap")
    X_test, _ = get_xy(parts["test"], "log_mcap")
    for model in (IndustryPB(), make_ols(X_train)):
        pred = model.fit(X_train, y_train).predict(X_test)
        assert len(pred) == len(X_test)
        assert np.isfinite(pred).all()


def test_stage3_models_on_real_sample():
    from sklearn.model_selection import ParameterGrid

    from fv.dataset import get_xy, load_panel, prepare, split
    from models.knn import model as knn
    from models.lgbm import model as lgbm
    from models.mlp import model as mlp

    panel = load_panel()
    stocks = panel["stock_id"].drop_duplicates().sample(40, random_state=0)
    df, _ = prepare(panel[panel["stock_id"].isin(stocks)], "log_mcap")
    parts = split(df)
    X_train, y_train = get_xy(parts["train"], "log_mcap")
    X_val, _ = get_xy(parts["val"], "log_mcap")
    models = [(lgbm, "lgbm"), (mlp, "mlp"), (knn, "knn")]
    for module, name in models:
        params = ParameterGrid(module.GRID)[0]
        if name == "lgbm":
            params = {**params, "n_estimators": 20}
        pred = module.build(X_train, params).fit(X_train, y_train).predict(X_val)
        assert np.isfinite(pred).all(), name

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


def test_stage4a_importance_on_real_sample():
    """DESIGN §15.3 測試 5（4a 部分）：真實資料抽樣跑完 SHAP 彙總與分組 permutation。"""
    from lightgbm import LGBMRegressor

    from fv.analysis import GROUPS, group_of, group_permutation, shap_by_feature
    from fv.dataset import get_xy, load_panel, prepare, split
    from fv.models import make_pipeline

    panel = load_panel()
    stocks = panel["stock_id"].drop_duplicates().sample(40, random_state=0)
    df, _ = prepare(panel[panel["stock_id"].isin(stocks)], "log_mcap")
    parts = split(df)
    X_train, y_train = get_xy(parts["train"], "log_mcap")
    X_test, y_test = get_xy(parts["test"], "log_mcap")
    pipe = make_pipeline(X_train, LGBMRegressor(n_estimators=20, verbosity=-1, random_state=42)).fit(X_train, y_train)

    contrib = pipe.named_steps["model"].predict(pipe.named_steps["pre"].transform(X_test), pred_contrib=True)
    by_feature, by_group = shap_by_feature(contrib, pipe.named_steps["pre"].get_feature_names_out())
    assert by_feature["mean"].sum() + contrib[0, -1] == pytest.approx(pipe.predict(X_test).mean())
    assert set(by_group.index) <= set(GROUPS)

    groups = {}
    for column in X_test.columns:
        groups.setdefault(group_of(column), []).append(column)
    table, base = group_permutation(pipe, X_test, y_test, groups, n_repeats=1, seed=0)
    assert set(table.index) == set(groups) and np.isfinite(table["rmse_increase"]).all()


def test_stage4b_residuals_on_real_predictions():
    """DESIGN §15.3 測試 5（4b 部分）：用 LightGBM 的真實測試預測跑相對殘差。預測檔不進 git，沒有時 skip。"""
    import pandas as pd

    from fv.analysis import relative_residuals

    path = config.PROJECT_ROOT / "models" / "lgbm" / "results" / "predictions" / "lgbm_log_mcap.parquet"
    if not path.exists():
        pytest.skip("沒有 LightGBM 測試預測（先跑 models/lgbm/run.py --stage test）")
    pred = pd.read_parquet(path)
    rows, companies = relative_residuals(pred, min_quarters=8)
    assert len(rows) == len(pred)
    assert rows.groupby(["year", "quarter"])["rel_resid"].mean().abs().max() < 1e-9
    assert (companies["n_quarters"] >= 8).all() and companies["mean_rel_resid"].is_monotonic_decreasing

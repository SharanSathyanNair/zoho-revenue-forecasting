"""Forecasts use only past weeks, and split into parts that add up."""

import shutil

import numpy as np
import pytest

import backtest
import revenue_model

ORIGIN = 100
HORIZON = 4



@pytest.fixture
def no_data_files(root, tmp_path, monkeypatch):
    """Run where the data files are missing, so no model can read them."""
    (tmp_path / "models").mkdir()
    shutil.copy(root / "models/best_xgb_params.json", tmp_path / "models")
    monkeypatch.chdir(tmp_path)


def predict(weekly, models):
    result = backtest.run_backtest(weekly, [ORIGIN], models, horizon=HORIZON)
    return result["predicted"].to_numpy()


def multiply_revenue(weekly, rows, factor):
    changed = weekly.copy()
    numbers = changed.columns.drop("week")
    changed[numbers] = changed[numbers].astype(float)
    changed.loc[changed.index[rows], numbers] *= factor
    return changed


@pytest.mark.parametrize("model", list(backtest.MODELS))
def test_changing_future_weeks_leaves_the_forecast_unchanged(
    model, weekly, no_data_files
):
    original = predict(weekly, [model])
    future_changed = multiply_revenue(weekly, slice(ORIGIN, None), 3)
    past_changed = multiply_revenue(weekly, slice(0, ORIGIN), 3)

    np.testing.assert_array_equal(predict(future_changed, [model]), original)

    # Without this, a model that ignores its input would also pass.
    assert not np.allclose(predict(past_changed, [model]), original)


def test_dashboard_can_use_every_backtested_model():
    assert set(revenue_model.DEPLOYABLE) == set(backtest.MODELS)


@pytest.mark.parametrize("model", list(revenue_model.DEPLOYABLE))
def test_components_multiply_back_to_the_backtested_forecast(
    model, weekly, no_data_files
):
    known = weekly.head(ORIGIN)

    parts = revenue_model.forecast_components(known, HORIZON, model=model)
    product = (
        np.exp(parts["trend"])
        * np.exp(parts["season"])
        * np.exp(parts["correction"])
    )

    np.testing.assert_allclose(product, parts["weekly_revenue"], rtol=1e-9)
    np.testing.assert_allclose(
        product, backtest.MODELS[model](known, HORIZON), rtol=1e-6
    )

"""
Revenue forecasting models used by the backtest and the dashboard.

trend_season : Ridge regression on log revenue with a linear trend
               and a smooth yearly season.
hybrid       : the same model plus an XGBoost correction, trained on
               the errors the first model made at earlier dates.
prophet      : the existing Prophet model, split into trend and season.

The remaining models come from backtest.py, so the dashboard can use
whichever model scores best.

Every forecast uses only the rows passed in.
"""

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

# ==========================================================
# Configuration
# ==========================================================

RIDGE_ALPHA: float = 0.1
FOURIER_PAIRS: int = 3
DAYS_PER_YEAR: float = 365.25

# The correction learns from forecasts made at every earlier week with
# at least this much history, up to this many weeks ahead.
MIN_INNER_WEEKS: int = 60
MAX_TRAINED_HORIZON: int = 26
MIN_ORIGINS_PER_HORIZON: int = 8

# Weeks over which the correction fades to zero past the trained horizons.
FADE_WEEKS: int = 13

# Fixed and strongly regularised. The tuned parameters in
# models/best_xgb_params.json are not used: they were chosen on later weeks.
XGB_PARAMS: dict = {
    "n_estimators": 100,
    "learning_rate": 0.05,
    "max_depth": 2,
    "min_child_weight": 30,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 20.0,
    "random_state": 42,
    "n_jobs": 1,
    "tree_method": "hist",
}


# ==========================================================
# Input Validation
# ==========================================================

def prepare_history(
    weekly: pd.DataFrame,
    horizon: int,
) -> tuple[pd.Series, np.ndarray]:
    """
    Validate the inputs and return the weeks and log revenue.
    """

    if horizon < 1:
        raise ValueError("Horizon must be at least 1 week.")

    if len(weekly) < 2:
        raise ValueError("At least 2 weeks of history are required.")

    history = weekly[["week", "weekly_revenue"]].copy()
    history["week"] = pd.to_datetime(history["week"])
    history = history.sort_values("week").reset_index(drop=True)

    if not (history["week"].diff().dropna() == pd.Timedelta(weeks=1)).all():
        raise ValueError("Weeks must be consecutive, without gaps or duplicates.")

    revenue = history["weekly_revenue"].to_numpy(dtype=float)

    if not (np.isfinite(revenue) & (revenue > 0)).all():
        raise ValueError("Weekly revenue must be positive and not missing.")

    return history["week"], np.log(revenue)


# ==========================================================
# Trend and Season Model
# ==========================================================

def build_design(weeks: pd.Series, horizon: int) -> np.ndarray:
    """
    Build the trend and season columns for the history and the
    following `horizon` weeks.
    """

    dates = pd.date_range(
        weeks.iloc[0],
        periods=len(weeks) + horizon,
        freq="7D",
    )

    trend = np.arange(len(dates)) * 7 / DAYS_PER_YEAR
    angle = 2 * np.pi * dates.dayofyear.to_numpy() / DAYS_PER_YEAR

    columns = [trend]

    for pair in range(1, FOURIER_PAIRS + 1):
        columns.append(np.sin(pair * angle))
        columns.append(np.cos(pair * angle))

    return np.column_stack(columns)


def fit_trend_season(
    design: np.ndarray,
    log_revenue: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit on the known weeks and return the log-scale trend and season
    for every row of `design`, including the future rows.
    """

    known = len(log_revenue)
    model = Ridge(alpha=RIDGE_ALPHA).fit(design[:known], log_revenue)

    trend = model.intercept_ + design[:, 0] * model.coef_[0]
    season = design[:, 1:] @ model.coef_[1:]

    return trend, season


# ==========================================================
# XGBoost Correction
# ==========================================================

def correction_features(
    design: np.ndarray,
    log_revenue: np.ndarray,
    base: np.ndarray,
    horizons: np.ndarray,
) -> np.ndarray:
    """
    Describe a forecast using only what was known when it was made:
    how far ahead it looks, the time of year of the target week and
    how the base model has been missing recently.
    """

    known = len(log_revenue)
    residuals = log_revenue - base[:known]

    recent = [
        residuals[-1],
        residuals[-4:].mean(),
        residuals[-12:].mean(),
        residuals[-26:].mean(),
    ]

    season = design[known - 1 + horizons, 1:3]

    return np.column_stack(
        [horizons, season, np.tile(recent, (len(horizons), 1))]
    )


def forecast_correction(
    design: np.ndarray,
    log_revenue: np.ndarray,
    base: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """
    Learn the base model's out-of-sample errors and predict them for
    the next `horizon` weeks, on the log scale.
    """

    known = len(log_revenue)

    # Long horizons need enough earlier forecasts to learn from.
    trained_horizon = min(
        MAX_TRAINED_HORIZON,
        known - MIN_INNER_WEEKS - MIN_ORIGINS_PER_HORIZON + 1,
    )

    if trained_horizon < 1:
        return np.zeros(horizon)

    features, errors = [], []

    for origin in range(MIN_INNER_WEEKS, known):

        steps = np.arange(1, min(trained_horizon, known - origin) + 1)
        targets = origin - 1 + steps

        past = log_revenue[:origin]
        inner_base = np.add(*fit_trend_season(design, past))

        features.append(correction_features(design, past, inner_base, steps))
        errors.append(log_revenue[targets] - inner_base[targets])

    model = XGBRegressor(**XGB_PARAMS)
    model.fit(np.vstack(features), np.concatenate(errors))

    steps = np.arange(1, horizon + 1)
    capped = np.minimum(steps, trained_horizon)

    # Past the trained horizons, hold the last correction and fade it out.
    future = correction_features(design, log_revenue, base, steps)
    future[:, 0] = capped
    fade = np.clip(1 - (steps - capped) / FADE_WEEKS, 0, 1)

    return model.predict(future).astype(float) * fade


# ==========================================================
# Other Models
# ==========================================================

def prophet_parts(
    weekly: pd.DataFrame,
    future_weeks: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Refit Prophet and return its log-scale trend and season.

    Prophet adds its season in rupees, so the season here is the log
    ratio of the full forecast to the trend.
    """

    # Imported on use because Prophet is slow to load.
    from prophet_model import (
        make_predictions,
        prepare_prophet_data,
        train_prophet,
    )

    for name in ("prophet", "cmdstanpy"):
        logging.getLogger(name).setLevel(logging.ERROR)

    model = train_prophet(prepare_prophet_data(weekly))
    predicted, forecast = make_predictions(
        model, pd.DataFrame({"ds": future_weeks})
    )

    trend = log_forecast(forecast["trend"].to_numpy(), "prophet")

    return trend, log_forecast(predicted, "prophet") - trend


def log_forecast(forecast: np.ndarray, model: str) -> np.ndarray:
    """
    Take logs, refusing forecasts that are not positive.
    """

    forecast = np.asarray(forecast, dtype=float)

    if not (np.isfinite(forecast) & (forecast > 0)).all():
        raise ValueError(f"{model} gave a forecast that is not positive.")

    return np.log(forecast)


def backtest_model(
    name: str,
) -> Callable[[pd.DataFrame, int], np.ndarray]:
    """
    Return a forecaster that runs the model of that name in backtest.py.
    """

    def forecast(weekly: pd.DataFrame, horizon: int) -> np.ndarray:

        # Imported on use because backtest.py also uses this module.
        from backtest import MODELS

        return MODELS[name](weekly, horizon)

    return forecast


# ==========================================================
# Forecasts
# ==========================================================

def forecast_components(
    weekly: pd.DataFrame,
    horizon: int,
    model: str = "hybrid",
) -> pd.DataFrame:
    """
    Forecast revenue and split it into trend, season and correction.

    The three parts are on the log scale:
    exp(trend + season + correction) equals weekly_revenue.

    Models without a natural split put the whole forecast in trend.
    """

    if model not in DEPLOYABLE:
        raise ValueError(
            f"Unknown model: {model}. Choose from {sorted(DEPLOYABLE)}."
        )

    weeks, log_revenue = prepare_history(weekly, horizon)
    known = len(log_revenue)

    future_weeks = pd.date_range(
        weeks.iloc[-1] + pd.Timedelta(weeks=1),
        periods=horizon,
        freq="7D",
    )

    season = np.zeros(horizon)
    correction = np.zeros(horizon)

    if model in ("trend_season", "hybrid"):
        design = build_design(weeks, horizon)
        trend, season = fit_trend_season(design, log_revenue)

        if model == "hybrid":
            correction = forecast_correction(
                design, log_revenue, trend + season, horizon
            )

        trend, season = trend[known:], season[known:]

    else:
        history = weekly.assign(week=pd.to_datetime(weekly["week"]))
        history = history.sort_values("week").reset_index(drop=True)

        if model == "prophet":
            trend, season = prophet_parts(history, future_weeks)
        else:
            trend = log_forecast(DEPLOYABLE[model](history, horizon), model)

    return pd.DataFrame(
        {
            "week": future_weeks,
            "weekly_revenue": np.exp(trend + season + correction),
            "trend": trend,
            "season": season,
            "correction": correction,
        }
    )


def trend_season_forecast(weekly: pd.DataFrame, horizon: int) -> np.ndarray:
    """
    Forecast weekly revenue in rupees from trend and season only.
    """

    return forecast_components(
        weekly, horizon, model="trend_season"
    )["weekly_revenue"].to_numpy()


def hybrid_forecast(weekly: pd.DataFrame, horizon: int) -> np.ndarray:
    """
    Forecast weekly revenue in rupees with the XGBoost correction added.
    """

    return forecast_components(
        weekly, horizon, model="hybrid"
    )["weekly_revenue"].to_numpy()


def prophet_forecast(weekly: pd.DataFrame, horizon: int) -> np.ndarray:
    """
    Forecast weekly revenue in rupees with Prophet.
    """

    return forecast_components(
        weekly, horizon, model="prophet"
    )["weekly_revenue"].to_numpy()


# The same names as MODELS in backtest.py.
DEPLOYABLE: dict[str, Callable[[pd.DataFrame, int], np.ndarray]] = {
    "last_value": backtest_model("last_value"),
    "mean_8w": backtest_model("mean_8w"),
    "same_week_last_year": backtest_model("same_week_last_year"),
    "xgboost_current": backtest_model("xgboost_current"),
    "arima": backtest_model("arima"),
    "prophet": prophet_forecast,
    "trend_season": trend_season_forecast,
    "hybrid": hybrid_forecast,
}

"""
One rolling backtest for every revenue model.

Each model is refitted at many past dates ("origins"), sees only the weeks
known at that date, and forecasts the next 26 weeks. All models are scored
on the same weeks, next to three simple baselines.

    python backtest.py                    development origins, freezes the choice
    python backtest.py --models arima     development origins, prints only
    python backtest.py --final            holdout, forecast ranges, recent check

An origin is the number of weeks known when the forecast is made.

The model with the lowest development error is used, whichever it is,
baselines included. The holdout only confirms; it never changes the choice.

Limits to keep in mind when quoting the numbers:
- The candidate list was widened from trend_season and hybrid to all models
  after seeing development results, but before the holdout was run.
- The data is simulated.
- The holdout weeks were already looked at in an earlier benchmark that
  suggested the trend and season model, so they are not a fully unseen test.
- Forecasts from nearby origins cover many of the same weeks, so the number
  of independent observations is much smaller than n_origins.
- best_xgb_params.json was tuned on weeks after most origins, which favours
  xgboost_current.
- Origins before week 104 have under two years of history, so yearly
  patterns are weakly identified there (Prophet warns about this).
"""

import argparse
import contextlib
import io
import json
import math
import os
import time
import warnings
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# ==========================================================
# Configuration
# ==========================================================

INPUT_FILE = "data/weekly_business_metrics.csv"
OUTPUT_DIR = "outputs"

PREDICTIONS_FILE = "backtest_predictions.csv"
METRICS_FILE = "backtest_metrics.csv"
RANGES_FILE = "forecast_ranges.csv"
SELECTION_FILE = "model_selection.json"

MAX_HORIZON = 26
REPORT_HORIZONS = (1, 4, 12, 26)
SEASON_WEEKS = 52
RANGE_LEVEL = 0.80

# Bridge origins only calibrate the forecast ranges.
DEVELOPMENT_ORIGINS = tuple(range(80, 131, 2))
BRIDGE_ORIGINS = tuple(range(132, 155, 2))
HOLDOUT_ORIGINS = tuple(range(156, 183, 2))
RECENT_ORIGINS = tuple(range(200, 208))

RECENT_MISS_WARNING = 5

MAX_WORKERS = 6
RANDOM_STATE = 42

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)

PREDICTION_COLUMNS = [
    "model",
    "split",
    "origin_week",
    "horizon",
    "week",
    "actual",
    "predicted",
]

# ==========================================================
# Load Data
# ==========================================================


def load_weekly() -> pd.DataFrame:
    """Load the weekly metrics, one row per consecutive week."""
    path = Path(INPUT_FILE)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

    weekly = pd.read_csv(path, parse_dates=["week"])

    return check_weekly(weekly)


def check_weekly(weekly: pd.DataFrame) -> pd.DataFrame:
    """Sort by week and refuse gaps, because lags are counted in rows."""
    weekly = weekly.sort_values("week").reset_index(drop=True)

    if not (weekly["week"].diff().dropna() == pd.Timedelta(days=7)).all():
        raise ValueError("Weeks must be unique and exactly 7 days apart.")

    if (weekly["weekly_revenue"] <= 0).any():
        raise ValueError("Weekly revenue must be positive.")

    return weekly


# ==========================================================
# Baselines
# ==========================================================


def last_value_forecast(weekly: pd.DataFrame, horizon: int) -> np.ndarray:
    """Repeat the last known week."""
    return np.full(horizon, weekly["weekly_revenue"].iloc[-1])


def mean_8w_forecast(weekly: pd.DataFrame, horizon: int) -> np.ndarray:
    """Repeat the average of the last eight weeks."""
    return np.full(horizon, weekly["weekly_revenue"].tail(8).mean())


def same_week_last_year_forecast(
    weekly: pd.DataFrame,
    horizon: int,
) -> np.ndarray:
    """Repeat the revenue from 52 weeks earlier."""
    if len(weekly) < SEASON_WEEKS:
        raise ValueError(f"Needs at least {SEASON_WEEKS} weeks of history.")

    last_year = weekly["weekly_revenue"].tail(SEASON_WEEKS).to_numpy()

    return np.resize(last_year, horizon)


# ==========================================================
# Existing Models
# ==========================================================


def build_model_ready(weekly: pd.DataFrame) -> pd.DataFrame:
    """Build the model_ready_data.csv columns from the rows passed in."""
    import feature_engineering as features

    df = weekly.copy()

    df = features.create_revenue_features(df)
    df = features.create_customer_features(df)
    df = features.create_invoice_features(df)
    df = features.create_payment_features(df)
    df = features.create_calendar_features(df)

    return features.clean_dataset(df)


def xgboost_current_forecast(
    weekly: pd.DataFrame,
    horizon: int,
) -> np.ndarray:
    """Refit the original XGBoost model and forecast week by week."""
    from forecast_engine import recursive_forecast
    from train_xgboost import build_model, load_parameters, prepare_features

    history = build_model_ready(weekly)
    X, y = prepare_features(history)

    model = build_model(load_parameters())
    model.set_params(n_jobs=1)
    model.fit(X, y)

    forecast = recursive_forecast(model, history, horizon)

    return forecast["weekly_revenue"].to_numpy(dtype=float)


def arima_forecast(weekly: pd.DataFrame, horizon: int) -> np.ndarray:
    """Choose the ARIMA order and refit on the rows passed in."""
    from arima_model import train_arima

    # train_arima prints every order it tries.
    with contextlib.redirect_stdout(io.StringIO()):
        model = train_arima(weekly["weekly_revenue"].reset_index(drop=True))

    return np.asarray(model.predict(n_periods=horizon), dtype=float)


def prophet_forecast(weekly: pd.DataFrame, horizon: int) -> np.ndarray:
    """Refit Prophet on the rows passed in."""
    import logging

    from prophet_model import (
        make_predictions,
        prepare_prophet_data,
        train_prophet,
    )

    # Prophet repeats its short-history warning for every early origin.
    for name in ("prophet", "cmdstanpy"):
        logging.getLogger(name).setLevel(logging.ERROR)

    model = train_prophet(prepare_prophet_data(weekly))
    future = pd.DataFrame(
        {
            "ds": pd.date_range(
                weekly["week"].iloc[-1] + pd.Timedelta(days=7),
                periods=horizon,
                freq="7D",
            )
        }
    )
    predictions, _ = make_predictions(model, future)

    return np.asarray(predictions, dtype=float)


# ==========================================================
# New Models
# ==========================================================

# revenue_model is imported on use, so --models works without it.


def trend_season_forecast(weekly: pd.DataFrame, horizon: int) -> np.ndarray:
    """Trend and season model from revenue_model.py."""
    import revenue_model

    return revenue_model.trend_season_forecast(weekly, horizon)


def hybrid_forecast(weekly: pd.DataFrame, horizon: int) -> np.ndarray:
    """Trend and season model with the XGBoost correction."""
    import revenue_model

    return revenue_model.hybrid_forecast(weekly, horizon)


# ==========================================================
# Model List
# ==========================================================

MODELS: dict[str, Callable[[pd.DataFrame, int], np.ndarray]] = {
    "last_value": last_value_forecast,
    "mean_8w": mean_8w_forecast,
    "same_week_last_year": same_week_last_year_forecast,
    "xgboost_current": xgboost_current_forecast,
    "arima": arima_forecast,
    "prophet": prophet_forecast,
    "trend_season": trend_season_forecast,
    "hybrid": hybrid_forecast,
}

BASELINES = ("last_value", "mean_8w", "same_week_last_year")

# ==========================================================
# Backtest
# ==========================================================


def split_name(origin: int) -> str:
    """Name the split an origin belongs to."""
    if origin in DEVELOPMENT_ORIGINS:
        return "development"
    if origin in BRIDGE_ORIGINS:
        return "bridge"
    if origin in HOLDOUT_ORIGINS:
        return "holdout"
    if origin in RECENT_ORIGINS:
        return "recent"

    return "other"


def forecast_origin(
    forecaster: Callable[[pd.DataFrame, int], np.ndarray],
    known: pd.DataFrame,
    horizon: int,
) -> tuple[np.ndarray, float]:
    """Run one forecaster on the known weeks only, and time it."""
    start = time.perf_counter()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        predicted = np.asarray(forecaster(known, horizon), dtype=float)

    if predicted.shape != (horizon,) or not np.isfinite(predicted).all():
        raise ValueError(
            f"Expected {horizon} finite values, got shape {predicted.shape}."
        )

    return predicted, time.perf_counter() - start


def run_backtest(
    weekly: pd.DataFrame,
    origins: Iterable[int],
    models: Mapping[str, Callable] | Iterable[str],
    horizon: int = MAX_HORIZON,
    workers: int = 1,
) -> pd.DataFrame:
    """
    Forecast from every origin with every model.

    `models` is a dictionary of forecasters or a list of names from MODELS.
    A forecaster receives a copy of the known weeks and nothing else. With
    more than one worker, later weeks are never sent to the process that
    makes the forecast. Total seconds per model are in result.attrs.
    """
    if not isinstance(models, Mapping):
        models = {name: MODELS[name] for name in models}

    weekly = check_weekly(weekly)
    origins = list(origins)

    if not origins or not models:
        raise ValueError("Give at least one origin and one model.")

    if min(origins) < 1 or max(origins) + horizon > len(weekly):
        raise ValueError(
            f"Origins must leave {horizon} known weeks to compare with."
        )

    tasks = [(name, origin) for origin in origins for name in models]
    results = {}

    if workers == 1:
        for name, origin in tasks:
            results[name, origin] = forecast_origin(
                models[name], weekly.iloc[:origin].copy(), horizon
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    forecast_origin,
                    models[name],
                    weekly.iloc[:origin].copy(),
                    horizon,
                ): (name, origin)
                for name, origin in tasks
            }
            try:
                for future in as_completed(futures):
                    results[futures[future]] = future.result()
            except Exception:
                pool.shutdown(cancel_futures=True)
                raise

    frames = []
    seconds = dict.fromkeys(models, 0.0)

    for name in models:
        for origin in origins:
            predicted, elapsed = results[name, origin]
            future_weeks = weekly.iloc[origin : origin + horizon]
            seconds[name] += elapsed

            frames.append(
                pd.DataFrame(
                    {
                        "model": name,
                        "split": split_name(origin),
                        "origin_week": weekly["week"].iloc[origin - 1],
                        "horizon": np.arange(1, horizon + 1),
                        "week": future_weeks["week"].to_numpy(),
                        "actual": future_weeks["weekly_revenue"].to_numpy(),
                        "predicted": predicted,
                    }
                )
            )

    predictions = pd.concat(frames, ignore_index=True)[PREDICTION_COLUMNS]
    predictions.attrs["seconds"] = seconds

    return predictions


# ==========================================================
# Metrics
# ==========================================================


def summarise(predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Score each model at 1, 4, 12 and 26 weeks.

    bias_pct is the average signed error; positive means too high.
    """
    rows = predictions[predictions["horizon"].isin(REPORT_HORIZONS)]
    summary = []

    for (model, split, horizon), group in rows.groupby(
        ["model", "split", "horizon"], sort=False
    ):
        error = group["predicted"] - group["actual"]
        relative = error / group["actual"]

        summary.append(
            {
                "model": model,
                "split": split,
                "horizon": horizon,
                "n_origins": len(group),
                "mape": relative.abs().mean() * 100,
                "bias_pct": relative.mean() * 100,
                "rmse": math.sqrt((error**2).mean()),
            }
        )

    return pd.DataFrame(summary)


def mean_mape(metrics: pd.DataFrame, split: str) -> pd.Series:
    """Average the MAPE over the four reported horizons."""
    rows = metrics[metrics["split"] == split]

    return rows.groupby("model", sort=False)["mape"].mean()


def paired_difference(
    predictions: pd.DataFrame,
    split: str,
    model: str,
    reference: str,
    horizon: int,
) -> tuple[float, float, float]:
    """
    Mean MAPE difference, model minus reference, with a rough 90% interval.

    Uses a moving-block bootstrap over origins because neighbouring
    forecasts share weeks. At 12 and 26 weeks the blocks can be shorter than
    the overlap, so the interval is probably too narrow there.
    """
    rows = predictions[
        (predictions["split"] == split) & (predictions["horizon"] == horizon)
    ]
    error = (rows["predicted"] / rows["actual"] - 1).abs() * 100
    table = rows.assign(error=error).pivot(
        index="origin_week", columns="model", values="error"
    )
    difference = (table[model] - table[reference]).to_numpy()

    # Origins are two weeks apart; at least three blocks must fit.
    n = len(difference)
    block = max(1, min(math.ceil(horizon / 2), n // 3))
    rng = np.random.default_rng(RANDOM_STATE)
    starts = rng.integers(0, n - block + 1, size=(4000, math.ceil(n / block)))
    index = (starts[:, :, None] + np.arange(block)).reshape(4000, -1)[:, :n]
    low, high = np.quantile(difference[index].mean(axis=1), [0.05, 0.95])

    return difference.mean(), low, high


# ==========================================================
# Forecast Ranges
# ==========================================================


def horizon_ranges(
    predictions: pd.DataFrame,
    model: str,
    level: float = RANGE_LEVEL,
) -> pd.DataFrame:
    """
    Measure how far actual revenue fell from the forecast at each horizon.

    Bounds are predicted * exp(-log_halfwidth) and exp(+log_halfwidth).
    typical_error_pct is the MAPE. Uses every row passed in for `model`.
    """
    rows = predictions[predictions["model"] == model]

    if rows.empty:
        raise ValueError(f"No predictions for model '{model}'.")

    if (rows["predicted"] <= 0).any():
        raise ValueError("Ranges need positive forecasts.")

    ranges = []

    for horizon, group in rows.groupby("horizon"):
        n = len(group)
        # Rounding stops floating-point noise from raising the rank by one.
        rank = math.ceil(round((n + 1) * level, 9))

        if rank > n:
            raise ValueError(
                f"{n} origins are too few for a {level:.0%} range."
            )

        misses = np.sort(np.abs(np.log(group["actual"] / group["predicted"])))
        relative = (group["predicted"] / group["actual"] - 1).abs()

        ranges.append(
            {
                "horizon": horizon,
                "level": level,
                "log_halfwidth": misses[rank - 1],
                "typical_error_pct": relative.mean() * 100,
                "n_origins": n,
            }
        )

    ranges = pd.DataFrame(ranges)
    ranges["log_halfwidth"] = ranges["log_halfwidth"].cummax()

    return ranges


def inside_range(
    predictions: pd.DataFrame,
    ranges: pd.DataFrame,
) -> pd.Series:
    """Mark the rows whose actual revenue fell inside the range."""
    halfwidth = predictions["horizon"].map(
        ranges.set_index("horizon")["log_halfwidth"]
    )

    if halfwidth.isna().any():
        raise ValueError("No range was measured for some horizons.")

    miss = np.abs(np.log(predictions["actual"] / predictions["predicted"]))

    return miss <= halfwidth


# ==========================================================
# Model Choice
# ==========================================================


def choose_model(metrics: pd.DataFrame) -> dict:
    """
    Pick the best model of all, and the best baseline, on development only.

    When a baseline wins, both names are the same and beats_baseline_* is
    False, because a model cannot beat itself.
    """
    scores = mean_mape(metrics, "development")
    selected = scores.idxmin()
    baseline = scores[list(BASELINES)].idxmin()

    return {
        "selected_model": selected,
        "best_baseline": baseline,
        "beats_baseline_dev": bool(scores[selected] < scores[baseline]),
        "beats_baseline_holdout": None,
        "holdout_coverage": None,
        "recent_misses": None,
        "recent_weeks": None,
        "holdout_run_at": None,
    }


# ==========================================================
# Save and Load Results
# ==========================================================


def save_results(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    ranges: pd.DataFrame,
    selection: dict,
) -> None:
    """Write the four backtest outputs."""
    folder = Path(OUTPUT_DIR)
    folder.mkdir(exist_ok=True)

    predictions.to_csv(folder / PREDICTIONS_FILE, index=False)
    metrics.to_csv(folder / METRICS_FILE, index=False)
    ranges.to_csv(folder / RANGES_FILE, index=False)

    with open(folder / SELECTION_FILE, "w") as f:
        json.dump(selection, f, indent=4)


def load_selection() -> dict | None:
    """Load the frozen choice, or None before the first run."""
    path = Path(OUTPUT_DIR) / SELECTION_FILE

    if not path.exists():
        return None

    with open(path, "r") as f:
        return json.load(f)


def load_development_predictions(weekly: pd.DataFrame) -> pd.DataFrame:
    """Load the development predictions and check the data is unchanged."""
    predictions = pd.read_csv(
        Path(OUTPUT_DIR) / PREDICTIONS_FILE,
        parse_dates=["origin_week", "week"],
    )
    predictions = predictions[predictions["split"] == "development"]

    current = predictions["week"].map(
        weekly.set_index("week")["weekly_revenue"]
    )

    if not np.allclose(current, predictions["actual"]):
        raise RuntimeError(
            "The weekly data changed after the development run. "
            "Run python backtest.py again first."
        )

    return predictions


# ==========================================================
# Summary
# ==========================================================


def print_metrics(metrics: pd.DataFrame, split: str) -> None:
    """Print MAPE and bias per model and horizon, best model first."""
    rows = metrics[metrics["split"] == split]
    mape = rows.pivot(index="model", columns="horizon", values="mape")
    bias = rows.pivot(index="model", columns="horizon", values="bias_pct")
    average = mape.mean(axis=1).sort_values()

    print(f"\n{split.capitalize()}: average error (MAPE %), bias in brackets")
    print("-" * 74)
    print(
        f"{'Model':<21}"
        + "".join(f"{f'{h} wk':>13}" for h in mape.columns)
        + "  Mean"
    )

    for model in average.index:
        cells = "".join(
            f"{f'{mape.loc[model, h]:.1f} ({bias.loc[model, h]:+.1f})':>13}"
            for h in mape.columns
        )
        print(f"{model:<21}{cells}{average[model]:>6.1f}")

    print(f"Origins per cell: {rows['n_origins'].min()} (overlapping)")


def print_comparison(
    predictions: pd.DataFrame,
    split: str,
    model: str,
    reference: str,
) -> None:
    """Print the paired error difference at each reported horizon."""
    if model == reference:
        print(f"\n{model} is itself a baseline, so there is nothing to compare.")
        return

    print(f"\n{model} minus {reference}, MAPE points (rough 90% interval)")

    for horizon in REPORT_HORIZONS:
        mean, low, high = paired_difference(
            predictions, split, model, reference, horizon
        )
        note = "" if low > 0 or high < 0 else "  not clearly different"
        print(f"{horizon:>3} wk: {mean:+5.1f} ({low:+.1f} to {high:+.1f}){note}")


def print_timings(predictions: pd.DataFrame, elapsed: float) -> None:
    """Print total model time and wall time."""
    seconds = predictions.attrs["seconds"]
    slowest = sorted(seconds.items(), key=lambda item: -item[1])

    print("\nModel seconds: " + ", ".join(f"{n} {s:.1f}" for n, s in slowest))
    print(f"Elapsed: {elapsed:.0f} seconds")


# ==========================================================
# Runs
# ==========================================================


def run_development(weekly: pd.DataFrame, names: list[str] | None) -> None:
    """Score models on the development origins and freeze the choice."""
    start = time.perf_counter()
    predictions = run_backtest(
        weekly,
        DEVELOPMENT_ORIGINS,
        names or MODELS,
        workers=MAX_WORKERS,
    )
    metrics = summarise(predictions)

    print_metrics(metrics, "development")
    print_timings(predictions, time.perf_counter() - start)

    if names:
        print("\nOnly some models were run, so nothing was saved.")
        return

    selection = choose_model(metrics)
    print_comparison(
        predictions,
        "development",
        selection["selected_model"],
        selection["best_baseline"],
    )

    frozen = load_selection()

    if frozen and frozen["holdout_run_at"]:
        print(
            f"\nThe holdout was run at {frozen['holdout_run_at']}, so the "
            f"choice stays {frozen['selected_model']}. Nothing was saved."
        )
        return

    ranges = horizon_ranges(predictions, selection["selected_model"])
    save_results(predictions, metrics, ranges, selection)

    print(f"\nSelected model : {selection['selected_model']}")
    print(f"Best baseline  : {selection['best_baseline']}")
    print(f"Beats baseline : {selection['beats_baseline_dev']} (development)")


def run_final(weekly: pd.DataFrame) -> None:
    """Score the holdout once, then measure the production ranges."""
    selection = load_selection()

    if selection is None:
        raise RuntimeError("Run python backtest.py first.")

    if selection["holdout_run_at"]:
        raise RuntimeError(
            f"The holdout was already run at {selection['holdout_run_at']}."
        )

    start = time.perf_counter()
    selected = selection["selected_model"]
    baseline = selection["best_baseline"]
    development = load_development_predictions(weekly)

    holdout = run_backtest(
        weekly, HOLDOUT_ORIGINS, MODELS, workers=MAX_WORKERS
    )
    bridge = run_backtest(
        weekly, BRIDGE_ORIGINS, [selected], workers=MAX_WORKERS
    )
    recent = run_backtest(weekly, RECENT_ORIGINS, [selected], horizon=1)

    # Bridge and recent weeks have one model, so they are not scored.
    metrics = summarise(pd.concat([development, holdout], ignore_index=True))
    scores = mean_mape(metrics, "holdout")

    # Coverage is tested with ranges that never saw a holdout week.
    chosen = holdout[holdout["model"] == selected]
    covered = inside_range(chosen, horizon_ranges(development, selected))

    calibration = pd.concat([development, bridge, holdout], ignore_index=True)
    ranges = horizon_ranges(calibration, selected)
    misses = int((~inside_range(recent, ranges)).sum())

    selection.update(
        beats_baseline_holdout=bool(scores[selected] < scores[baseline]),
        holdout_coverage=round(float(covered.mean()), 4),
        recent_misses=misses,
        recent_weeks=len(recent),
        holdout_run_at=datetime.now().isoformat(timespec="seconds"),
    )

    predictions = pd.concat([calibration, recent], ignore_index=True)
    save_results(predictions, metrics, ranges, selection)

    print_metrics(metrics, "holdout")
    print_comparison(holdout, "holdout", selected, baseline)
    print_timings(holdout, time.perf_counter() - start)

    print(f"\nSelected model    : {selected} (chosen on development)")
    print(f"Beats {baseline} : {selection['beats_baseline_holdout']} (holdout)")
    print(
        f"Range coverage    : {covered.mean():.0%} of holdout weeks, "
        f"target {RANGE_LEVEL:.0%}"
    )

    for horizon in REPORT_HORIZONS:
        share = covered[chosen["horizon"] == horizon].mean()
        print(f"{horizon:>16} wk : {share:.0%}")

    print(f"Recent misses     : {misses} of {len(recent)} weeks")

    if misses >= RECENT_MISS_WARNING:
        print("Warning: recent weeks fall outside the range too often.")

    print(
        "\nThe holdout weeks were seen in an earlier benchmark, and the "
        "origins overlap.\nThe data is simulated."
    )


# ==========================================================
# Main
# ==========================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backtest every revenue model on the same weeks."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS),
        help="score only these models on development, without saving",
    )
    mode.add_argument(
        "--final",
        action="store_true",
        help="run the holdout once, after the choice is frozen",
    )
    args = parser.parse_args()

    # Workers inherit these, so six processes do not fight over the CPU.
    for variable in THREAD_VARIABLES:
        os.environ[variable] = "1"

    weekly = load_weekly()

    try:
        if args.final:
            run_final(weekly)
        else:
            run_development(weekly, args.models)
    except RuntimeError as e:
        raise SystemExit(str(e)) from e


if __name__ == "__main__":
    main()

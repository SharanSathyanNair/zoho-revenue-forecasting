"""
Forecast Engine

Refits the selected revenue model on every known week and
forecasts future weekly revenue until a user-specified week
or month. Also holds the recursive XGBoost forecast that the
backtest scores as "xgboost_current".
"""

import json

import pandas as pd
import numpy as np

from pathlib import Path

from revenue_model import DEPLOYABLE, forecast_components

# ==========================================================
# Configuration
# ==========================================================

DATA_FILE = "data/weekly_business_metrics.csv"
SELECTION_FILE = "outputs/model_selection.json"
RANGES_FILE = "outputs/forecast_ranges.csv"
OUTPUT_FILE = "outputs/future_forecast.csv"

# Used only until backtest.py has chosen a model.
DEFAULT_MODEL = "trend_season"

TREND_WINDOW = 8

# ==========================================================
# Load Dataset
# ==========================================================

def load_dataset():

    data_path = Path(DATA_FILE)

    if not data_path.exists():
        raise FileNotFoundError("weekly_business_metrics.csv not found.")

    df = pd.read_csv(
        data_path,
        parse_dates=["week"],
    )

    df = df.sort_values("week").reset_index(drop=True)

    return df

# ==========================================================
# Load Backtest Results
# ==========================================================

def load_backtest():
    """
    Load the model choice and the measured forecast ranges.

    Either is None when backtest.py has not written it. Ranges
    belong to the chosen model, so they are not used without it.
    """

    selection_path = Path(SELECTION_FILE)
    ranges_path = Path(RANGES_FILE)

    if not selection_path.exists():
        return None, None

    with open(selection_path, "r") as f:
        selection = json.load(f)

    if not ranges_path.exists():
        return selection, None

    return selection, pd.read_csv(ranges_path)

# ==========================================================
# Weighted Moving Average
# ==========================================================

def weighted_recent_average(series, window=TREND_WINDOW):

    recent = series.tail(window).to_numpy()

    if len(recent) == 0:
        return 0.0

    weights = np.arange(1, len(recent) + 1)
    weights = weights / weights.sum()

    return np.average(
        recent,
        weights=weights,
    )

# ==========================================================
# Safe Lag
# ==========================================================

def safe_lag(series, lag):

    if len(series) < lag:
        return series.iloc[0]

    return series.iloc[-lag]


# ==========================================================
# Forecast Horizon
# ==========================================================

def calculate_forecast_horizon(
    last_week,
    forecast_type,
    weeks=None,
    target_month=None,
    target_year=None,
):

    if forecast_type == "weeks":
        return weeks

    target_date = (
        pd.Timestamp(
            year=target_year,
            month=target_month,
            day=1,
        )
        + pd.offsets.MonthEnd(0)
    )

    horizon = (
        (target_date - last_week).days // 7
    )

    return max(1, horizon)
# ==========================================================
# Generate Next Week
# ==========================================================

def generate_next_week(history):

    latest = history.iloc[-1].copy()

    next_week = latest.copy()

    next_week["week"] = latest["week"] + pd.Timedelta(days=7)

    return next_week
# ==========================================================
# Update Future Features
# ==========================================================

def update_business_features(history, next_week):

    # ------------------------------------------------------
    # Customer Trend
    # ------------------------------------------------------

    next_week["active_customers_lag_1"] = weighted_recent_average(
            history["active_customers_lag_1"]   
    )

    next_week["customer_trend_4"] = weighted_recent_average(
            history["customer_trend_4"]
    )

    next_week["revenue_per_customer_lag_1"] = weighted_recent_average(
            history["revenue_per_customer_lag_1"]
    )

    next_week["new_customers_lag_1"] = weighted_recent_average(
            history["new_customers_lag_1"]
    )

    # ------------------------------------------------------
    # Invoice Trend
    # ------------------------------------------------------

    next_week["invoice_count_lag_1"] = weighted_recent_average(
        history["invoice_count_lag_1"]
    )

    next_week["average_invoice_lag_1"] = weighted_recent_average(
        history["average_invoice_lag_1"]
    )

    next_week["invoice_trend_4"] = weighted_recent_average(
        history["invoice_trend_4"]
    )

    next_week["invoice_growth"] = weighted_recent_average(
        history["invoice_growth"]
    )

    # ------------------------------------------------------
    # Payment Trend
    # ------------------------------------------------------

    next_week["payment_lag_1"] = weighted_recent_average(
        history["payment_lag_1"]
    )

    next_week["average_payment_lag_1"] = weighted_recent_average(
        history["average_payment_lag_1"]
    )

    next_week["payment_trend_4"] = weighted_recent_average(
        history["payment_trend_4"]
    )

    next_week["collection_rate_lag_1"] = weighted_recent_average(
        history["collection_rate_lag_1"]
    )

    next_week["outstanding_lag_1"] = weighted_recent_average(
        history["outstanding_lag_1"]
    )

    next_week["payment_count_lag_1"] = weighted_recent_average(
        history["payment_count_lag_1"]
    )

    # ------------------------------------------------------
    # Calendar Features
    # ------------------------------------------------------

    month = next_week["week"].month
    week = next_week["week"].isocalendar().week

    next_week["month_sin"] = np.sin(
        2 * np.pi * month / 12
    )

    next_week["month_cos"] = np.cos(
        2 * np.pi * month / 12
    )

    next_week["week_sin"] = np.sin(
        2 * np.pi * week / 52
    )

    next_week["week_cos"] = np.cos(
        2 * np.pi * week / 52
    )

    return next_week
# ==========================================================
# Update Revenue Features
# ==========================================================

def update_revenue_features(history, next_week):

    revenue = history["weekly_revenue"]

    next_week["lag_1"] = safe_lag(revenue, 1)
    next_week["lag_2"] = safe_lag(revenue, 2)
    next_week["lag_4"] = safe_lag(revenue, 4)
    next_week["lag_8"] = safe_lag(revenue, 8)
    next_week["lag_12"] = safe_lag(revenue, 12)
    next_week["lag_26"] = safe_lag(revenue, 26)

    next_week["rolling_mean_4"] = revenue.tail(4).mean()
    next_week["rolling_std_4"] = revenue.tail(4).std()

    next_week["rolling_mean_8"] = revenue.tail(8).mean()
    next_week["rolling_std_8"] = revenue.tail(8).std()

    next_week["rolling_mean_12"] = revenue.tail(12).mean()
    next_week["rolling_std_12"] = revenue.tail(12).std()

    next_week["ema_4"] = (
        revenue.ewm(span=4, adjust=False)
        .mean()
        .iloc[-1]
    )

    next_week["ema_12"] = (
        revenue.ewm(span=12, adjust=False)
        .mean()
        .iloc[-1]
    )

    next_week["revenue_vs_4w_avg"] = (
        next_week["lag_1"] /
        next_week["rolling_mean_4"]
    )

    next_week["revenue_vs_8w_avg"] = (
        next_week["lag_1"] /
        next_week["rolling_mean_8"]
    )

    next_week["revenue_growth_4w"] = (
        next_week["lag_1"] /
        next_week["lag_4"]
    ) - 1

    next_week["revenue_acceleration"] = (
        next_week["lag_1"] -
        next_week["lag_2"]
    )

    next_week["revenue_deviation"] = (
        next_week["lag_1"] -
        next_week["rolling_mean_12"]
    )

    next_week["rolling_cv_4"] = (
        next_week["rolling_std_4"] /
        next_week["rolling_mean_4"]
    )

    return next_week

# ==========================================================
# Recursive Forecast
# ==========================================================

def recursive_forecast(
    model,
    history,
    forecast_horizon,
):

    history = history.copy()

    forecasts = []

    for _ in range(forecast_horizon):

      # ------------------------------------------------------
      # Generate next week
      # ------------------------------------------------------

      next_week = generate_next_week(history)

      # ------------------------------------------------------
      # Update business trend features
      # ------------------------------------------------------

      next_week = update_business_features(
          history,
          next_week,
      )

      # ------------------------------------------------------
      # Update revenue features
      # ------------------------------------------------------

      next_week = update_revenue_features(
          history,
          next_week,
      )

      # ------------------------------------------------------
      # Prepare feature vector
      # ------------------------------------------------------

      X = (
          pd.DataFrame([next_week])
          .drop(
              columns=[
                  "week",
                  "weekly_revenue",
              ],
              errors="ignore",
          )
      )

      # ------------------------------------------------------
      # Predict revenue
      # ------------------------------------------------------

      prediction = float(
          model.predict(X)[0]
      )

      next_week["weekly_revenue"] = prediction

      # ------------------------------------------------------
      # Save prediction
      # ------------------------------------------------------

      forecasts.append(
          next_week.copy()
      )

      # ------------------------------------------------------
      # Append prediction to history
      # ------------------------------------------------------

      history = pd.concat(
          [
              history,
              pd.DataFrame([next_week]),
          ],
          ignore_index=True,
      )

    return pd.DataFrame(forecasts)

# ==========================================================
# Forecast Range
# ==========================================================

def add_forecast_range(forecast, ranges):
    """
    Add bounds measured by the backtest at each distance.

    Weeks beyond the backtested distance get no bounds.
    """

    forecast = forecast.copy()

    halfwidth = np.nan

    if ranges is not None:
        halfwidth = (
            pd.Series(np.arange(1, len(forecast) + 1), index=forecast.index)
            .map(ranges.set_index("horizon")["log_halfwidth"])
        )

    forecast["lower_bound"] = forecast["weekly_revenue"] * np.exp(-halfwidth)
    forecast["upper_bound"] = forecast["weekly_revenue"] * np.exp(halfwidth)

    return forecast

# ==========================================================
# Forecast Summary
# ==========================================================

def print_forecast_summary(forecast):

    print("\n==========================================")
    print("Forecast Summary")
    print("==========================================")

    print(f"Forecast Weeks : {len(forecast)}")
    print(f"Start Week     : {forecast.iloc[0]['week'].date()}")
    print(f"End Week       : {forecast.iloc[-1]['week'].date()}")

    print()

    print(
        f"Final Revenue  : "
        f"{forecast.iloc[-1]['weekly_revenue']:,.2f}"
    )

    tested = forecast.dropna(subset=["lower_bound"])

    if tested.empty:
        print("Range          : none, run python backtest.py")
    else:
        last = tested.iloc[-1]

        print(f"Range Week     : {last['week'].date()}")
        print(f"Lower Bound    : {last['lower_bound']:,.2f}")
        print(f"Upper Bound    : {last['upper_bound']:,.2f}")

    print("==========================================")

# ==========================================================
# Save Forecast
# ==========================================================

def save_forecast(forecast_df):

    Path("outputs").mkdir(exist_ok=True)

    forecast_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    return forecast_df

# ==========================================================
# Run Forecast
# ==========================================================

def run_forecast(
    forecast_type="weeks",
    weeks=26,
    target_month=None,
    target_year=None,
    save=True,
):

    selection, ranges = load_backtest()

    model = selection["selected_model"] if selection else DEFAULT_MODEL

    if model not in DEPLOYABLE:
        raise ValueError(
            f"The selected model '{model}' is not available in "
            f"revenue_model.py. Available: {', '.join(DEPLOYABLE)}."
        )

    history = load_dataset()

    horizon = calculate_forecast_horizon(
        last_week=history.iloc[-1]["week"],
        forecast_type=forecast_type,
        weeks=weeks,
        target_month=target_month,
        target_year=target_year,
    )

    forecast = add_forecast_range(
        forecast_components(history, horizon, model=model),
        ranges,
    )

    forecast = forecast[
        [
            "week",
            "weekly_revenue",
            "lower_bound",
            "upper_bound",
            "trend",
            "season",
            "correction",
        ]
    ]

    if save:
        save_forecast(forecast)

    return forecast
# ==========================================================
# Main
# ==========================================================

def main():

    print("\nStarting Forecast Engine...\n")

    forecast = run_forecast(
        forecast_type="weeks",
        weeks=26,
    )

    print_forecast_summary(forecast)


if __name__ == "__main__":
    main()
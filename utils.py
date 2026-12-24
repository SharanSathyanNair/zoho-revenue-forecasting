from pathlib import Path

import pandas as pd
import streamlit as st

from cash_flow import cash_flow_forecast, open_invoices
from forecast_engine import (
    DATA_FILE,
    DEFAULT_MODEL,
    RANGES_FILE,
    SELECTION_FILE,
    run_forecast,
)

INVOICES_FILE = "data/invoices.csv"
PAYMENTS_FILE = "data/customerpayments.csv"

MAX_WEEKS = 52
RECENT_MISS_WARNING = 5

# ==========================================================
# Cached Loading
# ==========================================================


def file_versions(*paths):
    """
    Modification times, passed to the cached functions so that
    the dashboard refreshes when a file changes.
    """

    return tuple(
        Path(path).stat().st_mtime_ns if Path(path).exists() else None
        for path in paths
    )


@st.cache_data
def _read_csv(path, date_columns, versions):

    return pd.read_csv(path, parse_dates=date_columns)


def load_history():

    history = _read_csv(DATA_FILE, ["week"], file_versions(DATA_FILE))

    return history.sort_values("week").reset_index(drop=True)


@st.cache_data
def _run_forecast(versions, **settings):

    # Only the command line writes the forecast to a file.
    return run_forecast(save=False, **settings)


def get_forecast(
    forecast_type,
    value,
):

    versions = file_versions(DATA_FILE, SELECTION_FILE, RANGES_FILE)

    if forecast_type == "Weeks":

        return _run_forecast(
            versions,
            forecast_type="weeks",
            weeks=value,
        )

    history = load_history()

    last_date = history.iloc[-1]["week"]

    target_date = (
        last_date +
        pd.DateOffset(months=value)
    )

    forecast = _run_forecast(
        versions,
        forecast_type="months",
        target_month=target_date.month,
        target_year=target_date.year,
    )

    return forecast.head(MAX_WEEKS)


@st.cache_data
def _run_cash_flow(as_of, versions):

    invoices = pd.read_csv(INVOICES_FILE, parse_dates=["date", "due_date"])
    payments = pd.read_csv(PAYMENTS_FILE, parse_dates=["date"])

    unpaid = open_invoices(invoices, payments, as_of)["outstanding"].sum()

    return cash_flow_forecast(invoices, payments, as_of), unpaid


def get_cash_flow(history):
    """
    Expected cash and total unpaid at the end of the last known week.
    """

    as_of = history.iloc[-1]["week"] + pd.Timedelta(days=6)

    cash, unpaid = _run_cash_flow(
        as_of,
        file_versions(INVOICES_FILE, PAYMENTS_FILE),
    )

    return cash, unpaid, as_of


# ==========================================================
# Formatting
# ==========================================================


def format_rupees(value):
    """
    Whole rupees with Indian digit grouping: ₹12,34,567.
    """

    digits = str(abs(round(value)))
    head, tail = digits[:-3], digits[-3:]

    groups = []

    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]

    sign = "-" if round(value) < 0 else ""

    return f"{sign}₹{','.join([*groups, tail])}"


def format_short(value):
    """
    Rounded for reading: ₹15.9 crore or ₹78.8 lakh.
    """

    sign = "-" if value < 0 else ""
    lakh = round(abs(value) / 100_000, 1)

    if lakh >= 100:
        return f"{sign}₹{abs(value) / 10_000_000:.1f} crore"

    if lakh >= 1:
        return f"{sign}₹{lakh:.1f} lakh"

    return format_rupees(value)


def format_period(period):
    """
    2025-12 becomes Dec 2025 and 2025Q4 becomes Q4 2025.
    """

    if "Q" in period:
        year, quarter = period.split("Q")
        return f"Q{quarter} {year}"

    return pd.Period(period, freq="M").strftime("%b %Y")


def format_range(row):

    if pd.isna(row["lower_bound"]):
        return "Not backtested"

    return (
        f"{format_rupees(row['lower_bound'])} to "
        f"{format_rupees(row['upper_bound'])}"
    )


def readable_name(name):

    return name.replace("_", " ")


# ==========================================================
# Dashboard Figures
# ==========================================================


def growth_on_last_year(history, forecast):
    """
    Forecast total against the same weeks 52 weeks earlier, in
    percent. None when some of those weeks are not in the history.
    """

    last_year = (
        history.set_index("week")["weekly_revenue"]
        .reindex(forecast["week"] - pd.Timedelta(weeks=52))
    )

    if last_year.isna().any():
        return None

    return (forecast["weekly_revenue"].sum() / last_year.sum() - 1) * 100


def forecast_headline(total, growth, horizon_label):
    """
    The forecast in one plain sentence.
    """

    headline = f"Expect about {format_short(total)} over the next {horizon_label}"

    if growth is None:
        return f"{headline}."

    if abs(growth) < 0.05:
        return f"{headline}, about the same as the same weeks last year."

    return (
        f"{headline}, {abs(growth):.1f}% "
        f"{'more' if growth > 0 else 'less'} than the same weeks last year."
    )


def best_and_weakest(periods):
    """
    Index of the best and the weakest full period, or None when
    there are fewer than two full periods to compare.
    """

    full = periods.loc[~periods["is_partial"], "total"]

    if len(full) < 2:
        return None

    return full.idxmax(), full.idxmin()


def typical_error(ranges, horizon):
    """
    Average backtest error at one distance, or None if not tested.
    """

    if ranges is None:
        return None

    row = ranges[ranges["horizon"] == horizon]

    return None if row.empty else row.iloc[0]["typical_error_pct"]


def model_headline(selection):
    """
    One plain sentence on how far to trust the forecast. The
    details behind it are in model_note.
    """

    if selection is None:
        return (
            "This forecast has not been tested on past weeks yet, so treat "
            "it as a rough guide. Run `python backtest.py` to test it."
        )

    rule = (
        "the best simple rule "
        f"({readable_name(selection['best_baseline'])})"
    )

    development = selection.get("beats_baseline_dev")
    holdout = selection.get("beats_baseline_holdout")

    if development is False or holdout is False:
        return (
            "Treat this forecast with caution: in a test on past weeks it "
            f"was no more accurate than {rule}."
        )

    if development and holdout:
        return (
            "In both tests on past weeks, this forecast was more accurate "
            f"than {rule}."
        )

    return (
        "In a first test on past weeks, this forecast was more accurate "
        f"than {rule}. The final check has not been run yet."
    )


def model_note(selection):
    """
    Say which model is used and how it did against the best simple
    baseline. Returns the text and whether it should be a warning.
    """

    if selection is None:
        return (
            f"Model: **{readable_name(DEFAULT_MODEL)}**. It has not been "
            "backtested yet, so no range or typical error is shown. "
            "Run `python backtest.py` to measure it.",
            True,
        )

    baseline = readable_name(selection["best_baseline"])

    # None means the test has not been run.
    outcomes = {
        True: "beat it",
        False: "did not beat it",
        None: "not run yet",
    }

    development = selection.get("beats_baseline_dev")
    holdout = selection.get("beats_baseline_holdout")

    note = (
        f"Model: **{readable_name(selection['selected_model'])}**. "
        f"Best simple baseline: **{baseline}**. "
        f"Development test: **{outcomes[development]}**. "
        f"Final check on held-back weeks: **{outcomes[holdout]}**."
    )

    failed = development is False or holdout is False

    if failed:
        note += (
            " Treat this forecast with caution: the simple baseline was at "
            "least as accurate in a test."
        )

    coverage = selection.get("holdout_coverage")

    if coverage is not None:
        note += (
            f" In the final check, {coverage:.0%} of weeks fell inside "
            "the forecast range."
        )

    return note, failed


def drift_warning(selection):
    """
    Warn when recent weeks fell outside the range too often.
    """

    misses = (selection or {}).get("recent_misses")

    if misses is None or misses < RECENT_MISS_WARNING:
        return None

    return (
        f"Revenue fell outside the one-week forecast range in {misses} of "
        f"the last {selection['recent_weeks']} weeks. The forecast may no "
        "longer fit how the business is behaving."
    )

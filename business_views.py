"""
Business views built on the weekly metrics and the revenue forecast.

This module provides:
- What-if scenarios (customer loss and price change)
- A breakdown of why revenue changed
- Monthly and quarterly totals
"""

import numpy as np
import pandas as pd

# ==========================================================
# Configuration
# ==========================================================

WEEKS_PER_YEAR: int = 52

SCENARIO_COLUMNS: dict[str, str] = {
    "weekly_revenue": "scenario_revenue",
    "lower_bound": "scenario_lower",
    "upper_bound": "scenario_upper",
}

# ==========================================================
# What-If Scenario
# ==========================================================


def apply_scenario(
    forecast: pd.DataFrame,
    customer_loss_pct: float = 0,
    price_change_pct: float = 0,
) -> pd.DataFrame:
    """
    Scale the forecast for a customer loss and a price change.

    Assumes the customers who leave are average ones and that the price
    change does not affect demand. Missing bounds stay missing.
    """

    if not 0 <= customer_loss_pct <= 100:
        raise ValueError("customer_loss_pct must be between 0 and 100.")

    if not price_change_pct >= -100:
        raise ValueError("price_change_pct cannot be below -100.")

    factor = (1 - customer_loss_pct / 100) * (1 + price_change_pct / 100)

    scenario = forecast.copy()

    for source, target in SCENARIO_COLUMNS.items():
        scenario[target] = scenario[source].astype(float) * factor

    return scenario


# ==========================================================
# Why Did It Change?
# ==========================================================


def _window_drivers(
    weekly: pd.DataFrame,
    end: pd.Timestamp,
    weeks: int,
) -> tuple[np.ndarray, float]:
    """Drivers and total revenue for the `weeks` weeks ending at `end`."""

    start = end - pd.Timedelta(weeks=weeks - 1)
    window = weekly[weekly["week"].between(start, end)]

    if len(window) != weeks:
        raise ValueError(
            f"Need {weeks} weeks from {start.date()} to {end.date()}; "
            f"found {len(window)}."
        )

    revenue = window["weekly_revenue"].sum()
    invoice_count = window["invoice_count"].sum()
    customer_weeks = window["active_customers"].sum()

    if min(revenue, invoice_count, customer_weeks) <= 0:
        raise ValueError(
            "Revenue, invoices and active customers must be above zero "
            "in both periods."
        )

    drivers = np.array(
        [
            customer_weeks / weeks,
            invoice_count / customer_weeks,
            revenue / invoice_count,
        ]
    )

    return drivers, float(revenue)


def explain_change(
    weekly: pd.DataFrame,
    weeks: int = 4,
    compare: str = "previous",
) -> pd.DataFrame:
    """
    Split the change in total revenue between three drivers.

    Compares the latest `weeks` weeks with the `weeks` before them
    ("previous") or with the same weeks 52 weeks earlier ("last_year").
    Weekly revenue = active customers x invoices per customer per week
    x average invoice. `impact` is in rupees over the whole window, and
    the impacts add up to the change in total revenue (log-mean
    decomposition). This is arithmetic, not proof of cause.
    """

    if weeks < 1:
        raise ValueError("weeks must be at least 1.")

    if compare == "previous":
        gap = weeks
    elif compare == "last_year":
        gap = WEEKS_PER_YEAR
    else:
        raise ValueError("compare must be 'previous' or 'last_year'.")

    end = weekly["week"].max()

    after, revenue_after = _window_drivers(weekly, end, weeks)
    before, revenue_before = _window_drivers(
        weekly, end - pd.Timedelta(weeks=gap), weeks
    )

    change = revenue_after - revenue_before
    log_change = np.log(after / before)
    total_log_change = np.log(revenue_after / revenue_before)

    log_mean = (
        revenue_before
        if np.isclose(total_log_change, 0.0, atol=1e-12)
        else change / total_log_change
    )

    return pd.DataFrame(
        {
            "driver": [
                "Active customers",
                "Invoices per customer",
                "Average invoice",
            ],
            "before": before,
            "after": after,
            "impact": log_mean * log_change,
        }
    )


# ==========================================================
# Monthly and Quarterly Totals
# ==========================================================


def period_totals(
    weekly: pd.DataFrame,
    forecast: pd.DataFrame,
    freq: str = "M",
) -> pd.DataFrame:
    """
    Add up actual and forecast revenue by calendar month or quarter.

    A week belongs to the period that contains its Monday. A period is
    partial when some of its Mondays are in neither input. No range is
    given, because weekly ranges cannot simply be added together.
    """

    if freq not in ("M", "Q"):
        raise ValueError("freq must be 'M' or 'Q'.")

    if forecast["week"].isin(weekly["week"]).any():
        raise ValueError("Forecast weeks overlap the actual weeks.")

    combined = pd.concat(
        [
            weekly[["week", "weekly_revenue"]].assign(source="actual"),
            forecast[["week", "weekly_revenue"]].assign(source="forecast"),
        ],
        ignore_index=True,
    )
    combined["period"] = combined["week"].dt.to_period(freq)

    grouped = combined.groupby(["period", "source"])["weekly_revenue"]
    sources = ["actual", "forecast"]
    revenue = grouped.sum().unstack(fill_value=0.0)
    counts = grouped.size().unstack(fill_value=0)
    revenue = revenue.reindex(columns=sources, fill_value=0.0)
    counts = counts.reindex(columns=sources, fill_value=0)

    mondays = pd.date_range(
        revenue.index.min().start_time,
        revenue.index.max().end_time,
        freq="W-MON",
    ).to_period(freq)
    weeks_expected = mondays.value_counts().reindex(revenue.index)

    return pd.DataFrame(
        {
            "period": revenue.index.astype(str),
            "actual": revenue["actual"].to_numpy(),
            "forecast": revenue["forecast"].to_numpy(),
            "total": revenue.sum(axis=1).to_numpy(),
            "weeks_actual": counts["actual"].to_numpy(),
            "weeks_forecast": counts["forecast"].to_numpy(),
            "is_partial": (
                counts.sum(axis=1) < weeks_expected
            ).to_numpy(),
        }
    )

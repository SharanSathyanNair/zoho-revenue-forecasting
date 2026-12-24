"""Scenario arithmetic, reasons for a change, and period totals."""

import numpy as np
import pandas as pd
import pytest

import business_views


def make_forecast(weekly, weeks) -> pd.DataFrame:
    start = weekly["week"].max() + pd.Timedelta(weeks=1)
    return pd.DataFrame(
        {
            "week": pd.date_range(start, periods=weeks, freq="7D"),
            "weekly_revenue": np.arange(1, weeks + 1) * 1000.0,
        }
    )


@pytest.mark.parametrize("weeks", [4, 12])
@pytest.mark.parametrize("compare, gap", [("previous", None), ("last_year", 52)])
def test_driver_impacts_add_up_to_the_change(weekly, weeks, compare, gap):
    revenue = weekly["weekly_revenue"].to_numpy()
    end = len(revenue) - (gap or weeks)
    change = revenue[-weeks:].sum() - revenue[end - weeks : end].sum()

    drivers = business_views.explain_change(weekly, weeks, compare)

    assert abs(change) > 1
    assert drivers["impact"].sum() == pytest.approx(change, rel=1e-9)


def test_change_is_credited_to_the_driver_that_moved():
    # Twice the customers, with the same invoices each and the same prices.
    table = pd.DataFrame(
        {
            "week": pd.date_range("2024-01-01", periods=2, freq="7D"),
            "active_customers": [10, 20],
            "invoice_count": [5, 10],
            "weekly_revenue": [500.0, 1000.0],
        }
    )

    drivers = business_views.explain_change(table, weeks=1).set_index("driver")

    assert drivers["impact"].to_dict() == pytest.approx(
        {
            "Active customers": 500,
            "Invoices per customer": 0,
            "Average invoice": 0,
        }
    )


@pytest.mark.parametrize("freq", ["M", "Q"])
def test_period_totals_reconcile_with_the_weeks(weekly, freq):
    forecast = make_forecast(weekly, 26)

    totals = business_views.period_totals(weekly, forecast, freq)

    assert totals["period"].is_unique
    assert totals["weeks_actual"].sum() == len(weekly)
    assert totals["weeks_forecast"].sum() == 26
    assert totals["actual"].sum() == pytest.approx(
        weekly["weekly_revenue"].sum()
    )
    assert totals["forecast"].sum() == pytest.approx(
        forecast["weekly_revenue"].sum()
    )
    assert totals["total"].to_numpy() == pytest.approx(
        (totals["actual"] + totals["forecast"]).to_numpy()
    )


def test_week_belongs_to_the_month_of_its_monday():
    # The week of 30 September ends in October. September 2024 has five
    # Mondays and only two are given, so it is partial.
    weekly = pd.DataFrame(
        {
            "week": pd.to_datetime(["2024-09-23", "2024-09-30"]),
            "weekly_revenue": [100.0, 10.0],
        }
    )
    forecast = pd.DataFrame(
        {
            "week": pd.date_range("2024-10-07", periods=4, freq="7D"),
            "weekly_revenue": 1.0,
        }
    )

    totals = business_views.period_totals(weekly, forecast, "M")

    assert totals["period"].tolist() == ["2024-09", "2024-10"]
    assert totals["total"].tolist() == [110, 4]
    assert totals["is_partial"].tolist() == [True, False]


def test_scenario_arithmetic_keeps_missing_ranges_missing():
    forecast = pd.DataFrame(
        {
            "weekly_revenue": [1000.0, 2000.0],
            "lower_bound": [800.0, np.nan],
            "upper_bound": [1200.0, np.nan],
        }
    )

    # 5% fewer customers and 10% higher prices: 0.95 * 1.10 = 1.045.
    result = business_views.apply_scenario(forecast, 5, 10)

    assert result["scenario_revenue"].tolist() == pytest.approx([1045, 2090])
    assert result["scenario_lower"].iloc[0] == pytest.approx(836)
    assert result["scenario_upper"].iloc[0] == pytest.approx(1254)
    assert result[["scenario_lower", "scenario_upper"]].iloc[1].isna().all()
    pd.testing.assert_frame_equal(result[forecast.columns], forecast)

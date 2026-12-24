"""
Cash-flow forecast from invoices that have already been issued.

This module provides:
- Open invoices as they stood on any past date
- Expected weekly cash from those open invoices
- A backtest against the "everyone pays on the due date" baseline

Invoices and payments dated after the as-of date are dropped before
anything is calculated. The invoice columns `status` and `amount_paid`
are never read, because they hold the final outcome of each invoice.
Future sales are not included.
"""

import numpy as np
import pandas as pd

# ==========================================================
# Configuration
# ==========================================================

DAYS_PER_WEEK: int = 7
FORECAST_WEEKS: int = 12
MIN_HISTORY_DAYS: int = 90

# Sunday that closes the last complete revenue week.
DEFAULT_AS_OF: pd.Timestamp = pd.Timestamp("2025-12-28")

INVOICE_COLUMNS: list[str] = [
    "invoice_id",
    "customer_id",
    "date",
    "due_date",
    "total",
]

# ==========================================================
# Known Ledger
# ==========================================================


def _known_ledger(
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    as_of: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """
    Keep only what was known at the end of the as-of day.

    Every forecast reads its data through this function.
    """

    as_of = pd.Timestamp(as_of).normalize()
    next_day = as_of + pd.Timedelta(days=1)

    known_invoices = invoices.loc[
        invoices["date"] < next_day, INVOICE_COLUMNS
    ].reset_index(drop=True)

    if known_invoices.empty:
        raise ValueError(f"No invoices dated on or before {as_of.date()}.")

    if not known_invoices["invoice_id"].is_unique:
        raise ValueError("Invoice IDs must be unique.")

    known_payments = payments.loc[
        payments["date"] < next_day, ["invoice_id", "date", "amount"]
    ]

    # Payments on invoices issued after the as-of date drop out here.
    known_payments = known_payments.merge(
        known_invoices[["invoice_id", "date"]],
        on="invoice_id",
        how="inner",
        suffixes=("", "_invoice"),
        validate="many_to_one",
    )

    return known_invoices, known_payments, as_of


def _days_between(
    start: pd.Series,
    end: pd.Series | pd.Timestamp,
) -> np.ndarray:
    """Whole days from start to end, never below zero."""

    return (end - start).dt.days.clip(lower=0).to_numpy()


def _balances(
    known_invoices: pd.DataFrame,
    known_payments: pd.DataFrame,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """Unpaid balance of every known invoice that is not settled."""

    paid = known_payments.groupby("invoice_id")["amount"].sum()

    open_df = known_invoices.copy()
    open_df["paid_to_date"] = (
        open_df["invoice_id"].map(paid).fillna(0.0).round(2)
    )
    open_df["outstanding"] = (
        open_df["total"] - open_df["paid_to_date"]
    ).round(2)
    open_df["age_days"] = _days_between(open_df["date"], as_of)

    return (
        open_df[open_df["outstanding"] > 0]
        .sort_values(["date", "invoice_id"])
        .reset_index(drop=True)
    )


# ==========================================================
# Open Invoices
# ==========================================================


def open_invoices(
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    as_of: pd.Timestamp = DEFAULT_AS_OF,
) -> pd.DataFrame:
    """
    List the invoices that were unpaid or part-paid on the as-of date.
    """

    return _balances(*_known_ledger(invoices, payments, as_of))


# ==========================================================
# Collection Rates
# ==========================================================


def _unpaid_curve(
    known_invoices: pd.DataFrame,
    known_payments: pd.DataFrame,
    as_of: pd.Timestamp,
) -> np.ndarray:
    """
    Share of invoice value still unpaid at the end of each day of age.

    The collection rate for age d is the cash received at age d divided
    by the balance still unpaid just before it. Only invoices at least
    d days old count, so every age window used is fully observed.
    """

    invoice_age = _days_between(known_invoices["date"], as_of)
    size = invoice_age.max() + 1

    payment_age = _days_between(
        known_payments["date_invoice"], known_payments["date"]
    )
    payer_age = _days_between(known_payments["date_invoice"], as_of)
    amount = known_payments["amount"].to_numpy(dtype=float)

    billed = np.bincount(
        invoice_age,
        weights=known_invoices["total"].to_numpy(dtype=float),
        minlength=size,
    )
    received = np.bincount(payment_age, weights=amount, minlength=size)
    received_by_payer = np.bincount(payer_age, weights=amount, minlength=size)

    # Balance unpaid just before age d, for invoices aged d or more.
    # Invoices younger than d can only have paid before age d, so
    # subtracting all of their cash leaves the older invoices' cash.
    billed_old_enough = billed[::-1].cumsum()[::-1]
    paid_before = (received - received_by_payer).cumsum()
    paid_before = np.concatenate(([0.0], paid_before[:-1]))
    unpaid_before = billed_old_enough - paid_before

    rate = np.divide(
        received,
        unpaid_before,
        out=np.zeros(size),
        where=unpaid_before > 0.005,
    ).clip(0.0, 1.0)

    return np.cumprod(1.0 - rate)


# ==========================================================
# Forecast
# ==========================================================


def cash_flow_forecast(
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    as_of: pd.Timestamp = DEFAULT_AS_OF,
    weeks: int = FORECAST_WEEKS,
) -> pd.DataFrame:
    """
    Expected weekly cash from invoices open on the as-of date.

    Each `week` is the first day of a seven-day block. The first block
    starts the day after the as-of date.
    """

    known_invoices, known_payments, as_of = _known_ledger(
        invoices, payments, as_of
    )
    open_df = _balances(known_invoices, known_payments, as_of)

    return _expected_cash(
        known_invoices, known_payments, open_df, as_of, weeks
    )


def _expected_cash(
    known_invoices: pd.DataFrame,
    known_payments: pd.DataFrame,
    open_df: pd.DataFrame,
    as_of: pd.Timestamp,
    weeks: int,
) -> pd.DataFrame:
    """Apply the measured collection rates to the open balances."""

    if weeks < 1:
        raise ValueError("weeks must be at least 1.")

    history_days = (as_of - known_invoices["date"].min()).days

    if history_days < MIN_HISTORY_DAYS:
        raise ValueError(
            f"At least {MIN_HISTORY_DAYS} days of invoices are needed "
            f"to measure collection rates; found {history_days}."
        )

    unpaid = _unpaid_curve(known_invoices, known_payments, as_of)

    # Total balance by age, then the share collected in each week ahead.
    balance = np.bincount(
        open_df["age_days"],
        weights=open_df["outstanding"],
        minlength=len(unpaid),
    )
    ages = np.flatnonzero(balance)
    steps = np.arange(weeks + 1) * DAYS_PER_WEEK

    # Beyond the oldest age ever seen, no further cash is assumed.
    curve = unpaid[np.minimum(ages[:, None] + steps, len(unpaid) - 1)]
    start = curve[:, :1]
    still_unpaid = np.divide(
        curve, start, out=np.ones_like(curve), where=start > 0
    )

    # abs() only removes rounding noise around zero; the curve never rises.
    expected = np.abs(np.diff(balance[ages] @ still_unpaid)).round(2)

    return pd.DataFrame(
        {
            "week": as_of + pd.Timedelta(days=1)
            + pd.to_timedelta(steps[:-1], unit="D"),
            "expected_cash": expected,
            "cumulative_cash": expected.cumsum(),
        }
    )


# ==========================================================
# Backtest
# ==========================================================


def backtest_cash_flow(
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    as_of_dates: list[pd.Timestamp],
    weeks: int = FORECAST_WEEKS,
) -> pd.DataFrame:
    """
    Compare forecast and actual cash over the next `weeks` weeks.

    One row per as-of date, as totals over the whole window. The
    baseline assumes every open invoice is paid in full on its due
    date, and expects nothing from invoices already past due. `actual`
    counts only invoices issued by the as-of date. It is missing when
    the payment records end before the window does.
    """

    last_payment = payments["date"].max()
    invoice_dates = invoices.set_index("invoice_id")["date"]
    issued_on = payments["invoice_id"].map(invoice_dates)
    rows = []

    for date in as_of_dates:
        known_invoices, known_payments, as_of = _known_ledger(
            invoices, payments, date
        )
        open_df = _balances(known_invoices, known_payments, as_of)
        forecast = _expected_cash(
            known_invoices, known_payments, open_df, as_of, weeks
        )

        first_day = as_of + pd.Timedelta(days=1)
        end = first_day + pd.Timedelta(weeks=weeks)

        received = payments.loc[
            (payments["date"] >= first_day)
            & (payments["date"] < end)
            & (issued_on < first_day),
            "amount",
        ].sum()
        covered = last_payment >= end - pd.Timedelta(days=1)

        due = open_df["due_date"].between(first_day, end, inclusive="left")

        rows.append(
            {
                "as_of": as_of,
                "weeks": weeks,
                "actual": received if covered else np.nan,
                "predicted": forecast["expected_cash"].sum(),
                "due_date_baseline": open_df.loc[due, "outstanding"].sum(),
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "as_of",
            "weeks",
            "actual",
            "predicted",
            "due_date_baseline",
        ],
    )

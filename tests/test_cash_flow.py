"""The cash forecast uses only what was known on the as-of date."""

import pandas as pd
import pytest

import cash_flow

DAY_0 = pd.Timestamp("2024-01-01")


def day(number) -> pd.Timestamp:
    return DAY_0 + pd.Timedelta(days=number)


def make_invoices(*rows) -> pd.DataFrame:
    """Rows of (invoice_id, day issued, total)."""
    return pd.DataFrame(
        [
            {
                "invoice_id": invoice,
                "customer_id": "C1",
                "date": day(issued),
                "due_date": day(issued + 30),
                "total": float(total),
            }
            for invoice, issued, total in rows
        ]
    )


def make_payments(*rows) -> pd.DataFrame:
    """Rows of (invoice_id, day paid, amount)."""
    return pd.DataFrame(
        [
            {"invoice_id": invoice, "date": day(paid), "amount": float(amount)}
            for invoice, paid, amount in rows
        ]
    )


def test_open_invoices_match_a_hand_computed_example():
    invoices = make_invoices(
        ("part_paid", 0, 100),
        ("settled", 5, 70),
        ("paid_later", 10, 50),
        ("issued_later", 21, 999),
    )
    payments = make_payments(
        ("part_paid", 8, 30),
        ("part_paid", 20, 10),  # on the as-of day, so it counts
        ("part_paid", 21, 60),  # a day too late to be known
        ("settled", 9, 70),
        ("paid_later", 25, 50),
        ("issued_later", 26, 999),
    )

    result = cash_flow.open_invoices(invoices, payments, as_of=day(20))

    assert result["invoice_id"].tolist() == ["part_paid", "paid_later"]
    assert result["paid_to_date"].tolist() == [40, 0]
    assert result["outstanding"].tolist() == [60, 50]
    assert result["age_days"].tolist() == [20, 10]


def test_expected_cash_matches_a_hand_computed_example():
    # The only history: half of an invoice was paid at age 10 days.
    # So half of each younger invoice is expected at age 10, then nothing.
    invoices = make_invoices(
        ("old", 0, 100),
        ("age_3", 97, 200),  # reaches age 10 on the 7th day ahead: week 1
        ("age_2", 98, 40),  # reaches age 10 on the 8th day ahead: week 2
    )
    payments = make_payments(("old", 10, 50))

    result = cash_flow.cash_flow_forecast(
        invoices, payments, as_of=day(100), weeks=3
    )

    assert result["week"].tolist() == [day(101), day(108), day(115)]
    assert result["expected_cash"].tolist() == pytest.approx([100, 20, 0])
    assert result["cumulative_cash"].tolist() == pytest.approx([100, 120, 120])


def test_later_payments_and_final_status_do_not_change_the_forecast(root):
    invoices = pd.read_csv(
        root / "data/invoices.csv", parse_dates=["date", "due_date"]
    )
    payments = pd.read_csv(
        root / "data/customerpayments.csv", parse_dates=["date"]
    )
    as_of = pd.Timestamp("2025-06-29")

    changed_invoices = invoices.assign(status="Changed", amount_paid=-1.0)
    later_invoices = invoices["date"] > as_of
    changed_invoices.loc[later_invoices, "total"] *= 5

    later = payments["date"] > as_of
    changed_payments = payments.copy()
    changed_payments.loc[later, "amount"] *= 5
    changed_payments = changed_payments.drop(payments.index[later][::3])

    assert later.any() and later_invoices.any()

    for function in (cash_flow.open_invoices, cash_flow.cash_flow_forecast):
        before = function(invoices, payments, as_of)
        after = function(changed_invoices, changed_payments, as_of)

        assert not before.empty
        pd.testing.assert_frame_equal(before, after)

    # An earlier payment must matter, or the check above proves nothing.
    earlier = payments.copy()
    earlier.loc[~later, "amount"] *= 0.5
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(
            cash_flow.cash_flow_forecast(invoices, payments, as_of),
            cash_flow.cash_flow_forecast(invoices, earlier, as_of),
        )

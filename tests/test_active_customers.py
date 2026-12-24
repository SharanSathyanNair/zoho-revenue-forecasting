"""Active customers must be counted as they stood in each week."""

import pandas as pd
import pytest

import aggregate


def customers(*rows) -> pd.DataFrame:
    table = pd.DataFrame(
        rows, columns=["customer_id", "created_time", "inactive_date", "status"]
    )
    return table.assign(
        created_time=pd.to_datetime(table["created_time"]),
        inactive_date=pd.to_datetime(table["inactive_date"]),
    )


def test_weekly_file_matches_an_independent_count(root, weekly):
    source = pd.read_csv(
        root / "data/customers.csv",
        parse_dates=["created_time", "inactive_date"],
    )

    # Joined so far minus left so far, instead of filtering each week.
    joined = source["created_time"].sort_values()
    left = source["inactive_date"].dropna().sort_values()
    expected = joined.searchsorted(
        weekly["week"], side="right"
    ) - left.searchsorted(weekly["week"], side="right")

    assert len(left) > 0
    assert weekly["active_customers"].iloc[0] == expected[0]
    assert weekly["active_customers"].tolist() == expected.tolist()


def test_customer_who_left_later_still_counts_in_earlier_weeks():
    table = customers(
        ("stays", "2024-01-01", None, "active"),
        ("leaves", "2024-01-01", "2024-01-15", "inactive"),
        ("joins", "2024-01-22", None, "active"),
    )
    calendar = pd.DataFrame(
        {"week": pd.date_range("2024-01-01", periods=4, freq="7D")}
    )

    result = aggregate.aggregate_active_customers(table, calendar)

    # The customer is no longer active in the week of inactive_date.
    assert result["active_customers"].tolist() == [2, 2, 1, 2]


def test_missing_inactive_date_column_gives_a_clear_error(
    tmp_path, monkeypatch
):
    path = tmp_path / "customers.csv"
    path.write_text("customer_id,created_time,status\nC1,2024-01-01,active\n")
    monkeypatch.setattr(aggregate, "CUSTOMERS_FILE", str(path))

    with pytest.raises(ValueError, match="no 'inactive_date' column"):
        aggregate.load_data()

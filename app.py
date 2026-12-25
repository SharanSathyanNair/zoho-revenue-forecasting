import streamlit as st

from business_views import apply_scenario, explain_change, period_totals

from components import (
    FRONTEND,
    apply_page_style,
    cash_chart,
    driver_chart,
    forecast_chart,
    hero,
    load_library,
    metric_row,
    period_chart,
    revenue_screen,
    scenario_chart,
    section_start,
    show_table,
    split,
    title_line,
)

from forecast_engine import load_backtest

from utils import (
    best_and_weakest,
    drift_warning,
    forecast_headline,
    format_period,
    format_range,
    format_rupees,
    format_short,
    get_cash_flow,
    get_forecast,
    growth_on_last_year,
    load_history,
    model_headline,
    model_note,
    typical_error,
)

# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="Zoho Revenue Forecasting",
    page_icon=str(FRONTEND / "icon.svg"),
    layout="wide",
)

apply_page_style()

title_line()

# The controls sit below the screen, but the text above it needs their
# values first, so each part of the page gets its place here.
top = st.container(key="top", height=690, border=False)
rail = st.container(key="rail", height=154, border=False)

# ==========================================================
# Horizon
# ==========================================================

type_column, value_column = rail.columns([1, 4])

forecast_type = type_column.radio(
    "Forecast Type",
    [
        "Weeks",
        "Months",
    ],
    horizontal=True,
)

if forecast_type == "Weeks":

    forecast_value = value_column.slider(
        "Weeks Ahead",
        min_value=1,
        max_value=52,
        value=26,
    )

else:

    forecast_value = value_column.slider(
        "Months Ahead",
        min_value=1,
        max_value=12,
        value=6,
    )

# ==========================================================
# Load Data
# ==========================================================

history = load_history()

selection, ranges = load_backtest()

try:
    forecast = get_forecast(
        forecast_type=forecast_type,
        value=forecast_value,
    )
except ValueError as e:
    st.error(f"No forecast could be made. {e}")
    st.stop()

horizon = len(forecast)
horizon_label = "1 week" if horizon == 1 else f"{horizon} weeks"

has_untested_weeks = forecast["lower_bound"].isna().any()

# ==========================================================
# Headline, Screen and Key Weeks
# ==========================================================

warning = drift_warning(selection)

if warning:
    top.warning(warning)

growth = growth_on_last_year(history, forecast)
error = typical_error(ranges, horizon)

forecast_total = forecast["weekly_revenue"].sum()

with top:

    hero(
        f"Forecast for the next {horizon_label}",
        forecast_total,
        forecast_headline(forecast_total, growth, horizon_label),
    )

    revenue_screen(history, forecast)

latest = history.iloc[-1]

facts = [
    {
        "label": f"Latest week, {latest['week']:%d %b}",
        "value": format_short(latest["weekly_revenue"]),
        "help": (
            f"Week of {latest['week']:%d %b %Y}. "
            f"Exactly {format_rupees(latest['weekly_revenue'])}."
        ),
    },
]

if horizon > 1:

    for name, row in [
        ("Peak", forecast.loc[forecast["weekly_revenue"].idxmax()]),
        ("Lowest", forecast.loc[forecast["weekly_revenue"].idxmin()]),
    ]:

        facts.append(
            {
                "label": f"{name} week, {row['week']:%d %b}",
                "value": format_short(row["weekly_revenue"]),
                "help": (
                    f"Forecast for the week of {row['week']:%d %b %Y}. "
                    f"Exactly {format_rupees(row['weekly_revenue'])}. "
                    f"Range: {format_range(row)}."
                ),
            }
        )

facts.append(
    {
        "label": f"Typical error at {horizon_label}",
        "value": "Not backtested" if error is None else f"{error:.1f}%",
        "help": (
            "How far off, on average, past forecasts were for a single "
            "week this far ahead. It is not the error of the total."
        ),
    }
)

metric_row(facts, "facts")

(
    forecast_tab,
    period_tab,
    cash_tab,
    scenario_tab,
    change_tab,
) = st.tabs(
    [
        "Forecast",
        "Monthly and quarterly",
        "Cash from invoices",
        "What if?",
        "Why did it change?",
    ]
)

# ==========================================================
# Forecast
# ==========================================================

with forecast_tab:

    note, needs_caution = model_note(selection)

    with section_start("forecast", "Week by week"):

        if needs_caution:
            st.warning(model_headline(selection))
        else:
            st.markdown(model_headline(selection))

    history_shown = st.radio(
        "History shown",
        [
            "Last 12 months",
            "All history",
        ],
        horizontal=True,
    )

    forecast_chart(
        history if history_shown == "All history" else history.tail(52),
        forecast,
    )

    notes, table = split("forecast_table")

    with notes:

        st.caption(
            "Point at a chart, tap it, or use the arrow keys for exact values."
        )

        if ranges is not None:

            st.caption(
                f"The shaded range is wide enough to have held about "
                f"{ranges['level'].iloc[0]:.0%} of past forecast errors at each "
                f"distance. It stops at {ranges['horizon'].max()} weeks, the "
                "longest distance tested; later weeks are not backtested."
            )

        with st.expander("How this forecast was tested"):
            st.markdown(note)

        st.download_button(
            label="Download Forecast CSV",
            icon=":material/download:",
            data=forecast.to_csv(index=False),
            file_name="forecast.csv",
            mime="text/csv",
        )

    with table:

        show_table(
            {
                "Week": forecast["week"].dt.strftime("%d %b %Y"),
                "Predicted Revenue": forecast["weekly_revenue"].map(format_rupees),
                "Range": forecast.apply(format_range, axis=1),
            },
            label="Forecast by week",
        )

# ==========================================================
# Monthly and Quarterly Totals
# ==========================================================

with period_tab:

    section_start("periods", "Monthly and quarterly totals")

    period_type = st.radio(
        "Totals by",
        [
            "Month",
            "Quarter",
        ],
        horizontal=True,
    )

    periods = period_totals(history, forecast, freq=period_type[0])

    # The forecast periods and the twelve before them.
    first_forecast = int(periods["weeks_forecast"].gt(0).argmax())
    periods = periods.iloc[max(0, first_forecast - 12):]

    period_chart(periods, best_and_weakest(periods), period_type[0])

    notes, table = split("period_table")

    with notes:

        st.caption(
            "Each week counts towards the month its Monday falls in. Quarters "
            "are calendar quarters. A partial period is missing some of its "
            "weeks, so do not compare it with a full one. Full months have four "
            "or five weeks, which affects which is best or weakest."
            + (
                " Totals include forecast weeks that are not backtested."
                if has_untested_weeks
                else ""
            )
        )

    with table:

        show_table(
            {
                "Period": periods["period"].map(format_period),
                "Actual": periods["actual"].map(format_rupees),
                "Forecast": periods["forecast"].map(format_rupees),
                "Total": periods["total"].map(format_rupees),
                "Complete": periods["is_partial"].map(
                    {True: "Partial", False: "Full"}
                ),
            },
            label="Totals by period",
        )

# ==========================================================
# Cash from Invoices
# ==========================================================

with cash_tab:

    cash, unpaid, as_of = get_cash_flow(history)

    weeks_with_cash = int(cash["expected_cash"].gt(0).sum())

    with section_start("cash", "Cash from invoices"):

        metric_row(
            [
                {
                    "label": f"Unpaid invoices on {as_of:%d %b %Y}",
                    "value": format_short(unpaid),
                    "help": f"Exactly {format_rupees(unpaid)}.",
                },
                {
                    "label": f"Expected in the next {len(cash)} weeks",
                    "value": format_short(cash["expected_cash"].sum()),
                    "help": f"Exactly {format_rupees(cash['expected_cash'].sum())}.",
                },
            ],
            key="cash_sums",
        )

    st.info(
        "This is cash from invoices already issued. Future sales are "
        f"excluded, so it fades out after about {weeks_with_cash} weeks. "
        "That is not a prediction that cash will stop.",
        icon=":material/info:",
    )

    cash_chart(cash)

    notes, table = split("cash_table")

    with notes:

        st.caption(
            "Based on how quickly invoices of each age were paid in the past. "
            "The unpaid balance that is not expected here is mostly on old "
            "invoices, which have rarely been paid."
        )

    with table:

        show_table(
            {
                "Week starting": cash["week"].dt.strftime("%d %b %Y"),
                "Expected cash": cash["expected_cash"].map(format_rupees),
                "Running total": cash["cumulative_cash"].map(format_rupees),
            },
            label="Expected cash by week",
        )

# ==========================================================
# What If?
# ==========================================================

with scenario_tab:

    section_start("scenario", "What if customers leave, or prices change?").markdown(
        "Move a slider to see what it would do to the forecast."
    )

    controls, totals = split("scenario_controls")

    customer_loss = controls.slider(
        "Customers lost (%)",
        min_value=0,
        max_value=50,
        value=0,
    )

    price_change = controls.slider(
        "Price change (%)",
        min_value=-30,
        max_value=30,
        value=0,
    )

    scenario = apply_scenario(forecast, customer_loss, price_change)

    scenario_total = scenario["scenario_revenue"].sum()
    difference = scenario_total - forecast_total

    with totals:

        metric_row(
            [
                {
                    "label": f"Forecast, next {horizon_label}",
                    "value": format_short(forecast_total),
                    "help": f"Exactly {format_rupees(forecast_total)}.",
                },
                {
                    "label": f"What-if, next {horizon_label}",
                    "value": format_short(scenario_total),
                    "help": f"Exactly {format_rupees(scenario_total)}.",
                },
                {
                    "label": "Difference",
                    "value": format_short(difference),
                    "help": f"Exactly {format_rupees(difference)}.",
                },
            ],
            # The key names the colour of the difference.
            key="scenario_sums_"
            + ("up" if difference > 0 else "down" if difference < 0 else "same"),
        )

    scenario_chart(scenario)

    st.caption(
        "Assumes that average customers leave, that the change applies from "
        "the first forecast week, and that price does not affect demand. "
        "In practice, a price rise may also lose customers."
        + (
            " Weeks without a shaded range are not backtested."
            if has_untested_weeks
            else ""
        )
    )

# ==========================================================
# Why Did It Change?
# ==========================================================

with change_tab:

    lead = section_start("drivers", "Why did it change?")

    compare_column, weeks_column = split("driver_controls")

    compare = compare_column.radio(
        "Compare with",
        [
            "Previous period",
            "Same weeks last year",
        ],
        horizontal=True,
    )

    change_weeks = weeks_column.select_slider(
        "Weeks in each period",
        options=[4, 8, 12, 26],
    )

    is_previous = compare == "Previous period"

    drivers = explain_change(
        history,
        weeks=change_weeks,
        compare="previous" if is_previous else "last_year",
    )

    change = drivers["impact"].sum()
    latest_total = history["weekly_revenue"].tail(change_weeks).sum()
    change_pct = change / (latest_total - change) * 100

    biggest = drivers.loc[drivers["impact"].abs().idxmax()]

    lead.markdown(
        f"Revenue in the latest {change_weeks} weeks was "
        f"**{format_short(latest_total)}**, "
        f"{'up' if change >= 0 else 'down'} "
        f"**{format_short(abs(change))}** ({change_pct:+.1f}%) on the "
        f"{'previous period' if is_previous else 'same weeks last year'}. "
        f"The biggest driver was **{biggest['driver'].lower()}**."
    )

    driver_chart(drivers)

    formats = [
        "{:,.1f}".format,
        "{:.2f}".format,
        format_rupees,
    ]

    notes, table = split("driver_table")

    with notes:

        st.caption(
            "Customers and invoices per customer are weekly averages. The "
            "effects add up to the total change. They show where the change "
            "came from, not what caused it."
            + (
                " Part of it may be the normal seasonal pattern; compare with "
                "last year to check."
                if is_previous
                else ""
            )
        )

    with table:

        show_table(
            {
                "Driver": drivers["driver"],
                "Before": [f(v) for f, v in zip(formats, drivers["before"])],
                "After": [f(v) for f, v in zip(formats, drivers["after"])],
                "Effect on revenue": drivers["impact"].map(format_rupees),
            },
            label="Drivers of the change",
            wrap=True,
        )

load_library()

import base64
import json
import math
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from utils import format_period, format_range, format_rupees, format_short

FRONTEND = Path(__file__).parent / "frontend"

LAKH, CRORE = 100_000, 10_000_000

HINT = "Point, tap or use the arrow keys for exact values."

# ==========================================================
# Files Sent to the Browser
# ==========================================================

# Everything comes from the frontend folder, so the dashboard needs no
# network. Colours and sizes are in frontend/theme.css.


def read_text(name):

    return (FRONTEND / name).read_text(encoding="utf-8")


def page_style():
    """
    The style rules as one sheet, and the font as another.
    """

    font_name = "vendor/anek-latin/AnekLatin.ttf"
    font = base64.b64encode((FRONTEND / font_name).read_bytes()).decode()

    sheets = "\n".join(
        read_text(name)
        for name in [
            "theme.css",
            "streamlit.css",
            "page.css",
            "screen.css",
            "charts.css",
        ]
    )

    # The font is large, so it comes on its own and the rules need not wait.
    font_face, rules = sheets.split("/* Rules */", 1)

    return (
        f"<style>{rules}</style>",
        "<style>{}</style>".format(
            font_face.replace(font_name, f"data:font/ttf;base64,{font}")
        ),
    )


def library_script():
    """
    library.js with the text of the modules it loads.
    """

    sources = {
        "charts": read_text("charts.js"),
        "screen": read_text("screen.js"),
        "loadThree": read_text("vendor/three/load-three.js"),
        "threeCore": read_text("vendor/three/three.core.min.js"),
        "threeModule": read_text("vendor/three/three.module.min.js"),
    }

    return f"const SOURCES = {json.dumps(sources)};\n{read_text('library.js')}"


def mount_place(name, loading, failed):

    return (
        f'<div class="mount" data-place="{name}">'
        f'<p class="mount-note" data-failed="{failed}">{loading}</p></div>'
    )


PAGE_RULES, FONT_STYLE = page_style()

# The large libraries never change, so Streamlit sends this component once
# and afterwards only a short reference to it. The two components below
# carry nothing but their data.
library_component = st.components.v2.component(
    "revenue_library",
    js=library_script(),
)

screen_component = st.components.v2.component(
    "revenue_screen",
    html=mount_place(
        "screen",
        "Loading the picture of every week.",
        "The picture of every week could not be drawn. "
        "The exact amounts are in the tables below.",
    ),
    js=read_text("mount.js"),
    isolate_styles=False,
)

chart_component = st.components.v2.component(
    "revenue_chart",
    html=mount_place(
        "chart",
        "Loading the chart.",
        "The chart could not be drawn. The other figures on this page "
        "are not affected.",
    ),
    js=read_text("mount.js"),
    isolate_styles=False,
)


def apply_page_style():

    st.html(FONT_STYLE)


def load_library():
    """
    Load the drawing code. Called last, so that the text and tables never
    wait for it.
    """

    with st.container(key="library"):
        library_component(key="library_component")


# ==========================================================
# Page Parts
# ==========================================================


def title_line():

    # The rules travel with the title, so nothing is ever shown without them.
    st.html(
        f"""
        <div class="posh titleline">
            <h1>Zoho Revenue Forecasting</h1>
            <p class="notice">Simulated data. Not a real business.</p>
            {PAGE_RULES}
        </div>
        """
    )


def hero(label, value, headline):
    """
    The main number, with the sentence that explains it.
    """

    st.html(
        f"""
        <section class="posh headline" aria-label="{escape(label)}">
            <p class="total" title="{format_rupees(value)}"
            >{format_short(value)}</p>
            <div>
                <p class="sentence">{escape(headline)}</p>
                <p class="simulated">The data in this dashboard is simulated.
                It does not describe a real business.</p>
            </div>
        </section>
        """
    )


def split(key):
    """
    Two columns, five parts to seven, which every section shares.
    """

    return st.container(key=f"split_{key}").columns([5, 7])


def section_start(key, title):
    """
    A section's heading. Returns the wider column beside it.
    """

    heading, beside = split(f"{key}_start")
    heading.header(title, anchor=False)

    return beside.container(key=f"lead_{key}")


def metric_row(metrics, key):
    """
    Show one row of figures, each a dictionary of st.metric arguments.
    """

    with st.container(key=key):

        for column, metric in zip(st.columns(len(metrics)), metrics):
            column.metric(**metric)


def show_table(columns, label, wrap=False):
    """
    Show a table from a dictionary of column name to values. `label`
    names the scrolling area for screen readers. `wrap` lets long names
    in the first column break on a phone.
    """

    quiet = {"Not backtested", "Full", "₹0"}

    head = "".join(f'<th scope="col">{escape(name)}</th>' for name in columns)

    rows = "".join(
        "<tr>{}</tr>".format(
            "".join(
                f'<th scope="row">{escape(text)}</th>'
                if column == 0
                else f'<td class="quiet">{escape(text)}</td>'
                if text in quiet
                else f"<td>{escape(text)}</td>"
                for column, text in enumerate(row)
            )
        )
        for row in zip(*columns.values())
    )

    st.html(
        f"""
        <div class="posh tablewrap" tabindex="0" role="region"
            aria-label="{escape(label)}">
            <table class="table{" wrap" if wrap else ""}">
                <thead><tr>{head}</tr></thead>
                <tbody>{rows}</tbody>
            </table>
        </div>
        """
    )


# ==========================================================
# Data for the Charts
# ==========================================================

# The browser only draws. Every word and amount it shows is made here, and
# the shapes are described at the top of frontend/charts.js.


def nice_axis(low, high, unit, room=0.0):
    """A round lower limit and at most five ticks, in `unit` rupees."""
    spread = (high - low) or unit
    low, high = (low - room * spread) / unit, (high + room * spread) / unit
    low = max(low, 0)
    step = next(
        s * 10**p for p in range(-3, 9) for s in (1, 2, 2.5, 5)
        if math.floor(high / (s * 10**p)) - math.floor(low / (s * 10**p)) <= 4
    )
    first, last = math.floor(low / step), math.floor(high / step)
    return {
        "min": first * step * unit,
        "max": high * unit,
        "ticks": [
            {"value": n * step * unit, "label": f"{n * step:g}"}
            for n in range(first, last + 1)
        ],
    }


def week_ticks(weeks):
    """Month starts, or the weeks themselves for a short chart."""
    if len(weeks) <= 10:
        days, cycle, label = list(weeks), 1, "%d %b"
    else:
        days = list(pd.date_range(weeks.min(), weeks.max(), freq="MS"))
        cycle, label = 12, "%b"
    return {
        "tick_cycle": cycle,
        "x_ticks": [
            {"date": f"{d:%Y-%m-%d}", "label": f"{d:{label}}", "year_label": f"{d:%Y}",
             "position": pd.Period(d, "M").ordinal if cycle == 12 else n}
            for n, d in enumerate(days)
        ],
    }


def number(value):
    return None if pd.isna(value) else float(value)


def range_text(low, high):
    if pd.isna(low):
        return "Not backtested"
    return f"Range {format_range({'lower_bound': low, 'upper_bound': high})}"


def forecast_data(history, forecast):
    amounts = pd.concat([history["weekly_revenue"], forecast["weekly_revenue"],
                         forecast["lower_bound"], forecast["upper_bound"]]).dropna()
    y = nice_axis(amounts.min(), amounts.max(), LAKH, room=0.1)
    items = [
        {"key": f"{r.week:%Y-%m-%d}", "series": "actual", "value": number(r.weekly_revenue),
         "lower": None, "upper": None, "value_label": f"Actual {format_rupees(r.weekly_revenue)}",
         "name_label": f"Week of {r.week:%d %b %Y}", "detail_label": ""}
        for r in history.itertuples()
    ] + [
        {"key": f"{r.week:%Y-%m-%d}", "series": "forecast", "value": number(r.weekly_revenue),
         "lower": number(r.lower_bound), "upper": number(r.upper_bound),
         "value_label": f"Forecast {format_rupees(r.weekly_revenue)}",
         "name_label": f"Week of {r.week:%d %b %Y}",
         "detail_label": range_text(r.lower_bound, r.upper_bound)}
        for r in forecast.itertuples()
    ]
    marks = []
    if len(forecast) > 1:
        revenue = forecast["weekly_revenue"]
        for name, index, side in (("Peak", revenue.idxmax(), "above"),
                                  ("Lowest", revenue.idxmin(), "below")):
            row = forecast.loc[index]
            marks.append({"key": f"{row['week']:%Y-%m-%d}", "side": side,
                          "label": f"{name} {format_short(row['weekly_revenue'])}"})
    starts = f"{y['min'] / LAKH:g}"
    count = f"{len(forecast)} week{'s' if len(forecast) > 1 else ''}"
    return {
        "aria_label": f"Line chart of weekly revenue: {len(history)} actual weeks, "
                      f"then a forecast of {count}.",
        "hint_label": HINT,
        "axis_label": "₹ lakh a week" + (
            "" if y["min"] == 0 else f". The axis starts at {starts}, not zero."),
        "start_key": f"{forecast['week'].iloc[0]:%Y-%m-%d}",
        "y": y,
        **week_ticks(pd.concat([history["week"], forecast["week"]])),
        "labels": {"actual": "Actual", "forecast": "Forecast", "start": "Forecast starts",
                   "range": "Range", "untested": "Not backtested"},
        "marks": marks,
        "items": items,
    }


def scenario_data(scenario, max_factor=1.3):
    """`max_factor` is the largest what-if effect the sliders allow."""
    top = scenario[["weekly_revenue", "upper_bound"]].max().max() * max_factor
    return {
        "aria_label": "Line chart comparing the original weekly forecast with the what-if.",
        "hint_label": HINT,
        "axis_label": "₹ lakh a week",
        "y": nice_axis(0, top, LAKH),
        **week_ticks(scenario["week"]),
        "labels": {"original": "Original forecast", "whatif": "What-if",
                   "range": "What-if range", "untested": "Not backtested"},
        "items": [
            {"key": f"{r.week:%Y-%m-%d}", "original": number(r.weekly_revenue),
             "whatif": number(r.scenario_revenue), "lower": number(r.scenario_lower),
             "upper": number(r.scenario_upper), "value_label": f"What-if {format_rupees(r.scenario_revenue)}",
             "name_label": f"Week of {r.week:%d %b %Y}",
             "detail_label": f"Original {format_rupees(r.weekly_revenue)}. "
                             + range_text(r.scenario_lower, r.scenario_upper)}
            for r in scenario.itertuples()
        ],
    }


def period_data(periods, highlights, freq):
    """`periods` as sliced in app.py, before format_period is applied."""
    items = []
    for r in periods.itertuples():
        period = pd.Period(r.period, freq)
        parts = []
        if r.actual and r.forecast:
            parts.append(f"Actual {format_rupees(r.actual)}, forecast {format_rupees(r.forecast)}.")
        if r.is_partial:
            parts.append("Partial: some of its weeks are missing.")
        kind = "Total" if r.actual and r.forecast else (
            "Actual" if r.actual else "Forecast")
        items.append({
            "key": r.period, "position": period.ordinal,
            "tick_label": f"{period:%b}" if freq == "M" else f"Q{period.quarter}",
            "year_label": str(period.year), "actual": number(r.actual),
            "forecast": number(r.forecast), "is_partial": bool(r.is_partial),
            "value_label": f"{kind} {format_rupees(r.total)}",
            "name_label": format_period(r.period),
            "detail_label": " ".join(parts),
        })
    marks = [] if highlights is None else [
        {"key": periods.loc[index, "period"], "side": "above",
         "label": f"{name} {format_short(periods.loc[index, 'total'])}"}
        for name, index in zip(("Best", "Weakest"), highlights)
    ]
    return {
        "aria_label": f"Column chart of {'monthly' if freq == 'M' else 'quarterly'} revenue, "
                      "actual then forecast.",
        "hint_label": HINT, "axis_label": "₹ crore",
        "unit": freq, "tick_cycle": 12 if freq == "M" else 4,
        "y": nice_axis(0, periods["total"].max(), CRORE),
        "labels": {"actual": "Actual", "forecast": "Forecast", "partial": "Partial"},
        "marks": marks, "items": items,
    }


def cash_data(cash):
    return {
        "aria_label": "Column chart of cash expected each week from invoices already issued.",
        "hint_label": HINT,
        "axis_label": "₹ lakh a week, from invoices issued but not yet paid",
        "y": nice_axis(0, cash["expected_cash"].max(), LAKH),
        "items": [
            {"key": f"{r.week:%Y-%m-%d}", "tick_label": f"{r.week:%d %b}",
             "year_label": f"{r.week:%Y}", "value": number(r.expected_cash),
             "amount_label": format_short(r.expected_cash),
             "value_label": f"Expected cash {format_rupees(r.expected_cash)}",
             "name_label": f"Week of {r.week:%d %b %Y}",
             "detail_label": f"Running total {format_rupees(r.cumulative_cash)}"}
            for r in cash.itertuples()
        ],
    }


def driver_data(drivers):
    formats = ["{:,.1f}".format, "{:.2f}".format, format_rupees]
    sign = lambda text, value: f"+{text}" if value > 0 else text  # noqa: E731
    return {
        "aria_label": "Bar chart of what raised or lowered revenue.",
        "hint_label": HINT, "axis_label": "Effect on revenue",
        "x": {"max": float(drivers["impact"].abs().max())},
        "items": [
            {"key": r.driver, "impact": number(r.impact),
             "impact_label": sign(format_short(r.impact), r.impact),
             "before_label": f"Before {f(r.before)}", "after_label": f"After {f(r.after)}",
             "value_label": sign(format_rupees(r.impact), r.impact), "name_label": r.driver,
             "detail_label": f"Before {f(r.before)}, after {f(r.after)}"}
            for f, r in zip(formats, drivers.itertuples())
        ],
    }

def screen_data(history, forecast):
    """
    Every week for the 3D screen, described in frontend/screen.js.
    """

    def week(row):

        return {
            "week": f"{row.week:%Y-%m-%d}",
            "value": number(row.weekly_revenue),
            "week_label": f"week of {row.week:%d %b %Y}",
            "value_label": format_rupees(row.weekly_revenue),
        }

    heights = nice_axis(0, history["weekly_revenue"].max(), LAKH)

    return {
        "actual": [week(row) for row in history.itertuples()],
        "forecast": [
            {
                **week(row),
                "lower": number(row.lower_bound),
                "upper": number(row.upper_bound),
                "range_label": format_range(row._asdict()),
            }
            for row in forecast.itertuples()
        ],
        "marks": [
            {"value": tick["value"], "label": f"₹{tick['label']} lakh"}
            for tick in heights["ticks"]
            if tick["value"] > 0
        ],
    }


# ==========================================================
# Charts
# ==========================================================


def show_chart(kind, view):

    chart_component(key=f"{kind}_chart", data={"kind": kind, "view": view})


def revenue_screen(history, forecast):

    screen_component(
        key="revenue_screen",
        data={"kind": "screen", "view": screen_data(history, forecast)},
    )


def forecast_chart(history, forecast):

    show_chart("forecast", forecast_data(history, forecast))


def period_chart(periods, highlights, freq):

    show_chart("periods", period_data(periods, highlights, freq))


def cash_chart(cash):

    show_chart("cash", cash_data(cash))


def scenario_chart(scenario):

    show_chart("scenario", scenario_data(scenario))


def driver_chart(drivers):

    show_chart("drivers", driver_data(drivers))

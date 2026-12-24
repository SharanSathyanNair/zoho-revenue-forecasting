import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import format_rupees, format_short

# ==========================================================
# Colours
# ==========================================================

# One accent for the forecast, a quieter blue for actuals, and gold
# only for highlights. The page colours are in .streamlit/config.toml.
ACTUAL_COLOR = "#5f8fd0"
FORECAST_COLOR = "#f2704f"
SCENARIO_COLOR = "#1fa58f"
HIGHLIGHT_COLOR = "#f0c35a"
TEXT_COLOR = "#e9eef7"
MUTED_COLOR = "#9fb0ca"
GRID_COLOR = "#26344f"

RUPEES_PER_LAKH = 100_000

# ==========================================================
# Page Style and Script
# ==========================================================

# Only stable hooks are used: data-testid and st-key classes.
PAGE_STYLE = """
<style>
.hero {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 1rem 3rem;
    padding: 1.75rem 2rem;
    border: 1px solid #26344f;
    border-left: 4px solid #f2704f;
    border-radius: 1rem;
    background: linear-gradient(160deg, #1a2740, #111b2e 70%);
    box-shadow: 0 1px 0 #34466a inset, 0 22px 40px -22px #000;
}
.hero-label { color: #9fb0ca; font-size: 0.95rem; }
.hero-number {
    font-family: Bahnschrift, "DIN Alternate", "Avenir Next", "Segoe UI",
        sans-serif;
    font-size: clamp(2.6rem, 6.5vw, 4.5rem);
    font-weight: 600;
    line-height: 1.1;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}
.hero-text { flex: 1 1 18rem; font-size: 1.2rem; line-height: 1.5; }
.simulated { color: #f0c35a; font-size: 0.95rem; margin-top: 0.5rem; }

[data-testid="stColumn"]:has([data-testid="stMetric"]) {
    perspective: 700px;
}
[data-testid="stMetric"] {
    background: linear-gradient(160deg, #1a2740, #111b2e);
    border-color: #26344f;
    box-shadow: 0 1px 0 #34466a inset, 0 14px 24px -14px #000;
}
.st-key-peak_card [data-testid="stMetric"] {
    border-top: 3px solid #f0c35a;
}

/* Two cards per row on a phone. */
@media (max-width: 640px) {
    .st-key-summary_cards [data-testid="stColumn"] {
        flex: 1 1 40%;
        min-width: 40%;
    }
    .st-key-summary_cards [data-testid="stMetricLabel"] *,
    .st-key-summary_cards [data-testid="stMetricValue"] * {
        white-space: normal;
        overflow: visible;
    }
}

/* On a phone, swiping up or down over a chart scrolls the page. */
[data-testid="stPlotlyChart"] .gl-container,
[data-testid="stPlotlyChart"] .gl-container * {
    touch-action: pan-y !important;
}

@media (prefers-reduced-motion: no-preference) {
    [data-testid="stMetric"] {
        transition: transform 0.25s ease-out, box-shadow 0.25s ease-out;
    }
    [data-testid="stMetric"]:hover {
        transform: rotateX(6deg) rotateY(-7deg) translateY(-3px);
        box-shadow: 0 1px 0 #34466a inset, 14px 24px 32px -14px #000;
    }
}
</style>
"""

# Reports a narrow screen so the charts can fit it, keeps the angle a
# chart was turned to, lets a phone scroll past the charts and plays
# the opening motion once per page load. The page is complete without
# it: every effect starts from finished content and ends by restoring it.
PAGE_SCRIPT = """
export default function ({ setStateValue }) {
    const narrow = matchMedia("(max-width: 640px)");
    const report = () => setStateValue("narrow", narrow.matches);

    if (window.revenueNarrow !== narrow.matches) report();
    window.revenueNarrow = narrow.matches;
    narrow.onchange = () => {
        window.revenueNarrow = narrow.matches;
        window.revenueViews = {};
        report();
    };

    if (window.revenueIntroPlayed) return;
    window.revenueIntroPlayed = true;

    keepViews();
    allowSwipes();

    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    const enter = (element, delay) => element.animate(
        [
            { opacity: 0, transform: "translateY(14px)" },
            { opacity: 1, transform: "none" },
        ],
        { duration: 500, delay, easing: "ease-out", fill: "backwards" },
    );

    const countUp = (element) => {
        const final = element.textContent;
        const match = final.match(/[0-9.]+(?= )/);
        if (!match) return;

        const start = performance.now();
        let done = false;

        const step = (now) => {
            if (done) return;
            const time = Math.min(Math.max(now - start, 0) / 1100, 1);
            const value = Number(match[0]) * (1 - (1 - time) ** 3);
            element.textContent = final.replace(match[0], value.toFixed(1));
            if (time < 1) requestAnimationFrame(step);
        };

        requestAnimationFrame(step);
        setTimeout(() => { done = true; element.textContent = final; }, 1300);
    };

    // A narrow screen gets its own, shorter chart a moment after the
    // first one, so wait for the chart that will stay.
    const drawChart = (deadline = Date.now() + 15000) => {
        const chart = document.querySelector(
            ".st-key-forecast_chart .js-plotly-plot"
        );
        const height = narrow.matches ? 400 : 500;
        const plot = chart?.querySelector(".svg-container");

        if (plot && chart._fullLayout?.scene?._scene?.glplot
            && chart._fullLayout.height === height) {
            plot.animate(
                [
                    { clipPath: "inset(0 100% 0 0)" },
                    { clipPath: "inset(0 0 0 0)" },
                ],
                { duration: 1600, easing: "ease-in-out" },
            );
        } else if (Date.now() < deadline) {
            setTimeout(() => drawChart(deadline), 50);
        }
    };

    // Streamlit adds the page piece by piece, so wait for each part.
    const whenReady = (selector, action, deadline = Date.now() + 15000) => {
        const elements = document.querySelectorAll(selector);
        if (elements.length) elements.forEach(action);
        else if (Date.now() < deadline) {
            setTimeout(() => whenReady(selector, action, deadline), 50);
        }
    };

    whenReady(".hero", (hero) => enter(hero, 0));
    whenReady(".hero-number", countUp);
    whenReady(
        ".st-key-summary_cards [data-testid='stMetric']",
        (card, i) => enter(card, 120 + i * 80),
    );
    drawChart();
}

// Streamlit rebuilds a chart when its numbers change, which would turn
// it back to the starting angle. If Plotly's internals ever change,
// the angle is simply not restored.
function keepViews() {
    window.revenueViews = {};
    const watched = new WeakSet();

    const watch = (chart) => {
        const key = chart.closest("[class*='st-key-']")?.className
            .match(/st-key-\\S+_chart/)?.[0];
        const scene = chart._fullLayout?.scene?._scene;
        if (!key || !scene?.glplot || !scene.setViewport) return;
        watched.add(chart);

        const view = window.revenueViews[key];
        if (view) {
            Object.assign(chart.layout.scene, structuredClone(view));
            Object.assign(chart._fullLayout.scene, structuredClone(view));
            scene.setViewport(structuredClone(view));
        }

        const save = (camera) => {
            const { aspectratio } = chart._fullLayout.scene;
            window.revenueViews[key] = JSON.parse(
                JSON.stringify({ camera, aspectratio })
            );
        };

        chart.on("plotly_relayout", () =>
            save(chart._fullLayout.scene.camera)
        );

        // Plotly does not report turns made by touch. A swipe also turns
        // a chart a long way, so stop before it is seen edge-on.
        chart.addEventListener("touchend", () => setTimeout(() => {
            const camera = scene.getCamera();
            const { x, y } = camera.eye;
            const turn = Math.atan2(x, -y);
            const limit = Math.PI / 4;

            if (Math.abs(turn) > limit) {
                const kept = Math.sign(turn) * limit;
                camera.eye.x = Math.hypot(x, y) * Math.sin(kept);
                camera.eye.y = -Math.hypot(x, y) * Math.cos(kept);
                scene.setViewport({
                    camera,
                    aspectratio: chart._fullLayout.scene.aspectratio,
                });
            }

            save(camera);
        }, 50));
    };

    const check = () => {
        document.querySelectorAll(".js-plotly-plot").forEach((chart) => {
            if (!watched.has(chart)) watch(chart);
        });
    };

    new MutationObserver(check).observe(document.body, {
        childList: true,
        subtree: true,
    });
    check();
}

// Plotly claims every touch. Hide mostly vertical swipes from it, so
// they scroll the page; sideways swipes still turn the chart.
function allowSwipes() {
    let start = null;
    let vertical = null;

    window.addEventListener("touchstart", (event) => {
        const touch = event.touches[0];
        const inChart = event.target.closest?.(".gl-container");
        start = inChart && event.touches.length === 1
            ? [touch.clientX, touch.clientY]
            : null;
        vertical = null;
    }, { capture: true, passive: true });

    window.addEventListener("touchmove", (event) => {
        if (!start) return;
        const touch = event.touches[0];
        vertical ??= Math.abs(touch.clientY - start[1])
            > Math.abs(touch.clientX - start[0]);
        if (vertical) event.stopPropagation();
    }, { capture: true, passive: true });
}
"""

page_script = st.components.v2.component(
    "page_script",
    js=PAGE_SCRIPT,
)


def apply_page_style():

    st.html(PAGE_STYLE)


def run_page_script():

    page_script(key="page_script", on_narrow_change=lambda: None)


def is_narrow():

    return bool(st.session_state.get("page_script", {}).get("narrow"))


def hero(label, value, headline):
    """
    The main number, with the sentence that explains it.
    """

    st.html(
        f"""
        <div class="hero">
            <div>
                <div class="hero-label">{label}</div>
                <div class="hero-number" title="{format_rupees(value)}"
                >{format_short(value)}</div>
            </div>
            <div class="hero-text">
                {headline}
                <div class="simulated">
                    The data in this dashboard is simulated.
                    It does not describe a real business.
                </div>
            </div>
        </div>
        """
    )


# ==========================================================
# Cards and Tables
# ==========================================================


def metric_cards(cards):
    """
    Show one row of cards, each a dictionary of st.metric arguments.
    A card's optional "key" names its container for styling.
    """

    for column, card in zip(st.columns(len(cards)), cards):

        options = dict(card)

        with column.container(key=options.pop("key", None)):
            st.metric(border=True, **options)


def show_table(columns):
    """
    Show a table from a dictionary of column name to values.
    """

    st.dataframe(
        pd.DataFrame(columns),
        hide_index=True,
    )


# ==========================================================
# 3D Building Blocks
# ==========================================================

# Every chart uses the same space: x runs along the page, z is the
# amount in lakh and y is depth, from 0 at the front to 1 at the back.


def add_mesh(fig, points, faces, text, name, color, opacity=1.0, legend=True):

    x, y, z = np.transpose(points)
    i, j, k = np.transpose(faces)

    fig.add_trace(
        go.Mesh3d(
            x=x,
            y=y,
            z=z,
            i=i,
            j=j,
            k=k,
            text=text,
            hoverinfo="text",
            name=name,
            legendgroup=name,
            showlegend=legend,
            color=color,
            opacity=opacity,
            flatshading=True,
            lighting=dict(ambient=0.75, diffuse=0.5, specular=0.05),
        )
    )


def add_strip(fig, x, near, far, text, name, color, opacity, legend=False):
    """
    Fill between two edges, each a (depth, heights) pair.
    """

    x = np.asarray(x, dtype=float)
    text = list(text)
    edges = [(depth, np.asarray(z, dtype=float)) for depth, z in (near, far)]

    # A single week still needs some width to be visible.
    if len(x) == 1:
        x = np.array([x[0] - 0.3, x[0] + 0.3])
        text = text * 2
        edges = [(depth, np.repeat(z, 2)) for depth, z in edges]

    size = len(x)

    points = [
        (x[n], depth, z[n]) for depth, z in edges for n in range(size)
    ]

    faces = [
        face
        for n in range(size - 1)
        for face in [
            (n, n + 1, size + n),
            (n + 1, size + n + 1, size + n),
        ]
    ]

    add_mesh(fig, points, faces, text * 2, name, color, opacity, legend)


def add_line(fig, x, revenue, text, name, color, dash="solid"):
    """
    Draw a line as a ribbon: a sharp front edge with some depth.
    """

    lakh = revenue / RUPEES_PER_LAKH

    add_strip(fig, x, (0, lakh), (1, lakh), text, name, color, 0.55)

    fig.add_trace(
        go.Scatter3d(
            x=x,
            y=np.zeros(len(lakh)),
            z=lakh,
            mode="lines",
            line=dict(width=6, color=color, dash=dash),
            text=text,
            hoverinfo="text",
            name=name,
            legendgroup=name,
        )
    )


def add_bars(fig, x, amounts, text, name, color, bottoms=None):
    """
    Draw solid blocks that start at zero, or on top of `bottoms`.
    """

    if bottoms is None:
        bottoms = np.zeros(len(amounts))

    # The six sides of a block, two triangles each.
    sides = np.array(
        [
            (0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
            (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
        ]
    )

    points, faces, labels = [], [], []

    for center, amount, bottom, label in zip(x, amounts, bottoms, text):

        if amount == 0:
            continue

        faces.extend(sides + len(points))
        labels.extend([label] * 8)

        for z in (bottom, bottom + amount):
            points.extend(
                (center + dx, y, z / RUPEES_PER_LAKH)
                for dx, y in [(-0.36, 0), (0.36, 0), (0.36, 1), (-0.36, 1)]
            )

    if points:
        add_mesh(fig, points, faces, labels, name, color)


def point_label(
    x,
    revenue,
    text,
    color=TEXT_COLOR,
    offset=-30,
    align="center",
):
    """
    A label for a point on the front of the chart, `offset` pixels
    below it, or above it when negative.
    """

    return dict(
        x=x,
        y=0,
        z=revenue / RUPEES_PER_LAKH,
        text=text,
        font=dict(color=color, size=13),
        arrowcolor=color,
        arrowwidth=1,
        arrowhead=0,
        ax=0,
        ay=offset,
        xanchor=align,
        bgcolor="rgba(12,20,34,0.75)",
    )


def show_3d(fig, x, x_labels, heights, key, labels=(), all_x=False):
    """
    Show a figure with the scene and starting camera that every
    chart shares. `heights` is the lowest and highest amount.
    """

    narrow = is_narrow()

    x = list(x)
    x_labels = list(x_labels)

    # A few labels are enough; hover gives the rest.
    count = len(x) if all_x else min(len(x), 3 if narrow else 6)
    shown = np.unique(np.linspace(0, len(x) - 1, count).astype(int))

    x_axis = [
        {
            **point_label(x[n], heights[0], x_labels[n], MUTED_COLOR),
            "showarrow": False,
            "yanchor": "top",
            "yshift": -4,
        }
        for n in shown
    ]

    hidden = dict(
        title="",
        showbackground=False,
        showspikes=False,
        zeroline=False,
        color=MUTED_COLOR,
        gridcolor=GRID_COLOR,
    )

    fig.update_layout(
        height=400 if narrow else 500,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Source Sans, sans-serif",
            color=TEXT_COLOR,
            size=14,
        ),
        hoverlabel=dict(
            bgcolor="#152036",
            bordercolor=MUTED_COLOR,
            font=dict(color=TEXT_COLOR, size=14),
        ),
        legend=dict(
            orientation="h",
            x=0.5,
            y=0 if narrow else 1,
            xanchor="center",
            yanchor="bottom" if narrow else "top",
            bgcolor="rgba(0,0,0,0)",
        ),
        annotations=[
            dict(
                x=0,
                y=1,
                xref="paper",
                yref="paper",
                text="Amounts in ₹ lakh",
                font=dict(color=MUTED_COLOR),
                showarrow=False,
            )
        ],
        scene=dict(
            xaxis=dict(
                hidden,
                showticklabels=False,
                showgrid=False,
                range=[min(x) - 0.6, max(x) + 0.6],
            ),
            yaxis=dict(hidden, visible=False, range=[0, 1]),
            zaxis=dict(
                hidden,
                nticks=6,
                tickfont=dict(size=13),
                range=[amount / RUPEES_PER_LAKH for amount in heights],
            ),
            aspectmode="manual",
            aspectratio=(
                dict(x=1.35, y=0.2, z=1.05)
                if narrow
                else dict(x=3.1, y=0.35, z=1.3)
            ),
            camera=dict(
                projection=dict(type="orthographic"),
                eye=dict(x=-0.35, y=-2, z=0.45),
            ),
            annotations=[*x_axis, *labels],
        ),
    )

    st.plotly_chart(
        fig,
        theme=None,
        key=key,
        # Dragging rotates, so one button to go back is enough.
        config={
            "displaylogo": False,
            "modeBarButtons": [["resetCameraLastSave3d"]],
        },
    )


def bar_heights(amounts):
    """
    Zero to the tallest bar, with room for a label at either end. Below
    zero the axis names need room too.
    """

    low, high = min(0, amounts.min()), max(0, amounts.max())
    room = (high - low) * 0.15 or RUPEES_PER_LAKH

    return low - 2 * room if low < 0 else 0, high + room


def line_heights(*series):
    """
    Lowest to highest amount, with room for labels.
    """

    amounts = pd.concat(series)
    room = (amounts.max() - amounts.min()) * 0.15 or RUPEES_PER_LAKH

    return amounts.min() - room, amounts.max() + room


def week_position(weeks):

    return (weeks - pd.Timestamp("2022-01-03")) / pd.Timedelta(weeks=1)


def hover_text(weeks, amounts, name, lower=None, upper=None):

    text = [
        f"<b>{format_rupees(amount)}</b><br>{name}<br>Week of {week:%d %b %Y}"
        for week, amount in zip(weeks, amounts)
    ]

    if lower is None:
        return text

    return [
        f"{line}<br>Range: {format_rupees(low)} to {format_rupees(high)}"
        for line, low, high in zip(text, lower, upper)
    ]


# ==========================================================
# Line Charts
# ==========================================================


def forecast_chart(history, forecast):

    fig = go.Figure()

    tested = forecast[forecast["lower_bound"].notna()]
    untested = forecast[forecast["lower_bound"].isna()]

    if not tested.empty:

        add_strip(
            fig,
            week_position(tested["week"]),
            (0, tested["lower_bound"] / RUPEES_PER_LAKH),
            (0, tested["upper_bound"] / RUPEES_PER_LAKH),
            hover_text(
                tested["week"],
                tested["weekly_revenue"],
                "Forecast",
                tested["lower_bound"],
                tested["upper_bound"],
            ),
            "Forecast range",
            FORECAST_COLOR,
            0.22,
            legend=True,
        )

    # Each part starts at the last point of the one before it.
    previous = history.head(0)

    for part, name, color, dash in [
        (history, "Actual", ACTUAL_COLOR, "solid"),
        (tested, "Forecast", FORECAST_COLOR, "solid"),
        (untested, "Forecast, not backtested", FORECAST_COLOR, "dot"),
    ]:

        if part.empty:
            continue

        joined = pd.concat([previous.tail(1), part], ignore_index=True)
        text = hover_text(joined["week"], joined["weekly_revenue"], name)

        if len(joined) > len(part):
            text[0] = hover_text(
                previous["week"].tail(1),
                previous["weekly_revenue"].tail(1),
                previous_name,
            )[0]

        add_line(
            fig,
            week_position(joined["week"]),
            joined["weekly_revenue"],
            text,
            name,
            color,
            dash,
        )

        previous, previous_name = part, name

    weeks = pd.concat([history["week"], forecast["week"]])

    low, high = line_heights(
        history["weekly_revenue"],
        forecast["weekly_revenue"],
        tested["lower_bound"],
        tested["upper_bound"],
    )

    # The point where the forecast begins, its peak and its low.
    start = week_position(forecast["week"].iloc[0])

    fig.add_trace(
        go.Scatter3d(
            x=[start, start],
            y=[0, 0],
            z=[low / RUPEES_PER_LAKH, high / RUPEES_PER_LAKH],
            mode="lines",
            line=dict(width=3, color=MUTED_COLOR, dash="dash"),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    labels = [
        {
            **point_label(start, low, "Forecast starts", MUTED_COLOR),
            "showarrow": False,
            "xanchor": "right",
            "yanchor": "bottom",
        }
    ]

    if len(forecast) > 1:

        first, last = weeks.iloc[0], weeks.iloc[-1]
        revenue = forecast["weekly_revenue"]
        peak = forecast.loc[revenue.idxmax()]
        lowest = forecast.loc[revenue.idxmin()]

        for row, name, color, offset in [
            (peak, "Peak", HIGHLIGHT_COLOR, -30),
            (lowest, "Lowest", TEXT_COLOR, 30),
        ]:

            near_edge = (row["week"] - first) / (last - first) > 0.93

            labels.append(
                point_label(
                    week_position(row["week"]),
                    row["weekly_revenue"],
                    f"<b>{name}</b> {format_short(row['weekly_revenue'])}",
                    color,
                    offset,
                    "right" if near_edge else "center",
                )
            )

    show_3d(
        fig,
        week_position(weeks),
        weeks.dt.strftime("%b %Y"),
        (low, high),
        "forecast_chart",
        labels,
    )


def scenario_chart(scenario):

    fig = go.Figure()

    x = week_position(scenario["week"])
    tested = scenario[scenario["scenario_lower"].notna()]

    if not tested.empty:

        add_strip(
            fig,
            week_position(tested["week"]),
            (0, tested["scenario_lower"] / RUPEES_PER_LAKH),
            (0, tested["scenario_upper"] / RUPEES_PER_LAKH),
            hover_text(
                tested["week"],
                tested["scenario_revenue"],
                "What-if",
                tested["scenario_lower"],
                tested["scenario_upper"],
            ),
            "What-if range",
            SCENARIO_COLOR,
            0.22,
            legend=True,
        )

    for column, name, color in [
        ("weekly_revenue", "Forecast", FORECAST_COLOR),
        ("scenario_revenue", "What-if", SCENARIO_COLOR),
    ]:

        add_line(
            fig,
            x,
            scenario[column],
            hover_text(scenario["week"], scenario[column], name),
            name,
            color,
        )

    show_3d(
        fig,
        x,
        scenario["week"].dt.strftime("%d %b %y"),
        line_heights(
            scenario["weekly_revenue"],
            scenario["scenario_revenue"],
            tested["scenario_lower"],
            tested["scenario_upper"],
        ),
        "scenario_chart",
    )


# ==========================================================
# Bar Charts
# ==========================================================


def period_chart(periods, highlights):
    """
    Totals by period. `highlights` holds the index of the best and
    the weakest period, or is None.
    """

    fig = go.Figure()

    x = pd.Series(range(len(periods)), index=periods.index)
    bottoms = np.zeros(len(periods))

    for column, name, color in [
        ("actual", "Actual", ACTUAL_COLOR),
        ("forecast", "Forecast", FORECAST_COLOR),
    ]:

        add_bars(
            fig,
            x,
            periods[column],
            [
                f"<b>{format_rupees(amount)}</b><br>{name}<br>{period}"
                for amount, period in zip(periods[column], periods["period"])
            ],
            name,
            color,
            bottoms,
        )

        bottoms = periods[column]

    labels = []

    if highlights:

        best, weakest = highlights
        totals = periods["total"]

        # The weakest label sits above its neighbours, with a line down
        # to its bar, and the best label sits higher still.
        neighbours = totals.loc[weakest - 4: weakest + 4].max()

        fig.add_trace(
            go.Scatter3d(
                x=[x[weakest]] * 2,
                y=[0, 0],
                z=[
                    totals[weakest] / RUPEES_PER_LAKH,
                    neighbours / RUPEES_PER_LAKH,
                ],
                mode="lines",
                line=dict(width=3, color=TEXT_COLOR),
                hoverinfo="skip",
                showlegend=False,
            )
        )

        labels = [
            point_label(
                x[best],
                totals[best],
                f"<b>Best</b> {format_short(totals[best])}",
                HIGHLIGHT_COLOR,
                -56,
            ),
            point_label(
                x[weakest],
                neighbours,
                f"<b>Weakest</b> {format_short(totals[weakest])}",
                TEXT_COLOR,
                -28,
            ),
        ]

    show_3d(
        fig,
        x,
        periods["period"],
        bar_heights(periods["total"]),
        "period_chart",
        labels,
    )


def cash_chart(cash):

    fig = go.Figure()

    x = range(len(cash))

    add_bars(
        fig,
        x,
        cash["expected_cash"],
        hover_text(cash["week"], cash["expected_cash"], "Expected cash"),
        "Expected cash",
        ACTUAL_COLOR,
    )

    show_3d(
        fig,
        x,
        cash["week"].dt.strftime("%d %b %y"),
        bar_heights(cash["expected_cash"]),
        "cash_chart",
    )


def driver_chart(drivers):

    fig = go.Figure()

    impact = drivers["impact"]
    biggest = impact.abs().idxmax()

    for index, driver in drivers.iterrows():

        is_biggest = index == biggest

        add_bars(
            fig,
            [index],
            [driver["impact"]],
            [f"<b>{format_rupees(driver['impact'])}</b><br>{driver['driver']}"],
            driver["driver"],
            HIGHLIGHT_COLOR if is_biggest else ACTUAL_COLOR,
        )

    show_3d(
        fig.update_traces(showlegend=False),
        drivers.index,
        drivers["driver"].str.replace(" ", "<br>", n=1),
        bar_heights(impact),
        "driver_chart",
        [
            point_label(
                index,
                amount,
                format_short(amount),
                HIGHLIGHT_COLOR if index == biggest else TEXT_COLOR,
                -30 if amount >= 0 else 30,
            )
            for index, amount in impact.items()
        ],
        all_x=True,
    )

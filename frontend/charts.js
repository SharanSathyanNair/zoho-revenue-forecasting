/*
 * Five flat SVG charts for the revenue dashboard. No imports, no libraries.
 *
 *   mountChart(root, kind, data, options) -> { update(data), destroy() }
 *
 * kind     "forecast" | "periods" | "cash" | "scenario" | "drivers"
 * options  { entrance: false }  never play the first-view animation
 *          { id: "name" }       remembers the first view per id, not per kind
 *          { onError: (error) => {} }  told when the data cannot be drawn;
 *                               without it the last good drawing stays
 *
 * Every word and amount arrives as text in a *_label field; raw numbers are
 * only used for drawing. A missing number is null.
 *
 * SHARED BY EVERY KIND
 *   aria_label   "Line chart of weekly revenue, ..."   name for screen readers
 *   hint_label   "Point, tap or use the arrow keys for exact values."
 *                read out by screen readers, not shown
 *   axis_label   "₹ lakh a week. The axis starts at 40, not zero."
 *   start_key    key selected first by keyboard (optional; default first item)
 *   items        in reading order; every item has
 *                { key, name_label, value_label, detail_label }, which fill the
 *                readout: "Week of 29 Dec 2025 | Forecast ₹64,23,193 | Range ..."
 *   y            { min, max, ticks: [{ value, label }] }        (not drivers)
 *
 * forecast  items: { key: "2025-12-29", series: "actual" | "forecast",
 *                    value, lower, upper }           key is the week's Monday
 *           x_ticks: [{ date: "2026-01-01", label: "Jan", year_label: "2026",
 *                       position: 672 }], tick_cycle: 12
 *           labels: { actual, forecast, start, range, untested }
 *           marks: [{ key, label: "Peak ₹65.1 lakh", side: "above" | "below" }]
 *                  at most one "above" and one "below"
 * scenario  items: { key: week, original, whatif, lower, upper }
 *           x_ticks, tick_cycle as above; labels: { original, whatif, range, untested }
 *           Send the same y for every slider position: that fixes the axis.
 * periods   unit: "M" | "Q"; tick_cycle: 12 | 4
 *           items: { key: "2025-12", position: 671, tick_label: "Dec",
 *                    year_label: "2025", actual, forecast, is_partial }
 *           labels: { actual, forecast, partial }; marks: [{ key,
 *                    label: "Best ₹3.7 crore", side: "above" }] or []
 * cash      items: { key: week, tick_label: "29 Dec", year_label, value,
 *                    amount_label: "₹45.0 lakh" }
 * drivers   x: { max }  one limit for both directions
 *           items: { key, impact, impact_label: "+₹34.2 lakh",
 *                    before_label, after_label }     name_label names the row
 *
 * tick_cycle is how many ticks make a year (12 months, 4 quarters, or 1 for
 * weekly ticks), and position counts them, so thinned labels keep January.
 *
 * Example:
 *   { "aria_label": "Expected cash by week", "hint_label": "Point ...",
 *     "axis_label": "₹ lakh a week",
 *     "y": { "min": 0, "max": 5000000, "ticks": [{ "value": 0, "label": "0" }] },
 *     "items": [{ "key": "2025-12-29", "tick_label": "29 Dec",
 *       "year_label": "2025", "value": 4503915.96, "amount_label": "₹45.0 lakh",
 *       "value_label": "₹45,03,916", "name_label": "Week of 29 Dec 2025",
 *       "detail_label": "Running total ₹45,03,916" }] }
 */

const SVG = "http://www.w3.org/2000/svg";
const WEEK = 604800000;
const GLIDE = 300;
const SLIDER_GLIDE = 200;
const LINE_ENTRANCE = 420;
const BAR_ENTRANCE = 320;
const TEXT_HEIGHT = 18;

const seenThisVisit = new Set();

const weekOf = (date) => Date.parse(`${date.slice(0, 10)}T00:00:00Z`) / WEEK;
const isNumber = (value) => typeof value === "number" && Number.isFinite(value);
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const round = (value) => Math.round(value * 100) / 100;

/** cubic-bezier(.2, .7, .1, 1): a well-made door closing. */
function ease(progress) {
    if (progress <= 0) return 0;
    if (progress >= 1) return 1;
    let low = 0;
    let high = 1;
    for (let i = 0; i < 22; i += 1) {
        const t = (low + high) / 2;
        const x = 0.6 * t * (1 - t) ** 2 + 0.3 * t * t * (1 - t) + t ** 3;
        if (x < progress) low = t; else high = t;
    }
    const t = (low + high) / 2;
    return 2.1 * t * (1 - t) ** 2 + 3 * t * t * (1 - t) + t ** 3;
}

// ==========================================================
// Label Placement
// ==========================================================

/** Finds free places for labels beside the drawn data. */
function createPlacer(area) {
    const BIN = 3;
    const tops = [];
    const bottoms = [];
    const boxes = [];
    let avoided = null;

    const cover = (x0, x1, top, bottom) => {
        for (let bin = Math.floor(x0 / BIN); bin <= Math.floor(x1 / BIN); bin += 1) {
            tops[bin] = Math.min(tops[bin] ?? Infinity, top);
            bottoms[bin] = Math.max(bottoms[bin] ?? -Infinity, bottom);
        }
    };

    const line = (points) => {
        points.forEach(([x, y], i) => {
            cover(x, x, y, y);
            if (!i) return;
            const [px, py] = points[i - 1];
            for (let at = px; at < x; at += BIN) {
                const between = py + ((y - py) * (at - px)) / (x - px);
                cover(at, at, between, between);
            }
        });
    };

    const hit = (box) => boxes.find((other) => box.x0 < other.x1
        && box.x1 > other.x0 && box.y0 < other.y1 && box.y1 > other.y0);

    const tryPlace = ({ width, x0, x1, prefer, anchor, target, span, gap = 8, pull = 0.35 },
        side, roomy) => {
        const up = side === "above";
        let low = Math.max(area.x0, anchor ? anchor.x - width + 8 : x0);
        const high = Math.min(area.x1 - width, anchor ? anchor.x - 8 : x1 - width);
        low = Math.min(low, high);
        if (low < area.x0) low = area.x0;

        let best = null;
        for (let left = low; left <= Math.max(high, low); left += 5) {
            const middle = left + width / 2;
            const point = anchor ?? (target && {
                x: clamp(middle, ...span), y: target(clamp(middle, ...span)),
            });
            if (point && Math.abs(point.x - middle) > width / 2) continue;
            let edge = point ? point.y : up ? Infinity : -Infinity;
            for (let bin = Math.floor((left - 4) / BIN);
                bin <= Math.floor((left + width + 4) / BIN); bin += 1) {
                edge = up
                    ? Math.min(edge, tops[bin] ?? Infinity)
                    : Math.max(edge, bottoms[bin] ?? -Infinity);
            }
            if (!Number.isFinite(edge)) continue;

            // A label beside its point needs space for a line back to it.
            const space = roomy && anchor && Math.abs(middle - anchor.x) > 14 ? gap + 9 : gap;
            let y0 = up ? edge - space - TEXT_HEIGHT : edge + space;
            let box;
            for (let tries = 0; tries < 8; tries += 1) {
                box = { x0: left - 5, x1: left + width + 5, y0, y1: y0 + TEXT_HEIGHT };
                const other = hit(box);
                if (!other) break;
                y0 = up ? other.y0 - TEXT_HEIGHT - 1 : other.y1 + 1;
                box = null;
            }
            if (!box || y0 < area.y0 || y0 + TEXT_HEIGHT > area.y1) continue;

            const distance = point
                ? up ? point.y - box.y1 : box.y0 - point.y
                : 0;
            const leader = point && distance > 14 ? {
                x: point.x,
                box: {
                    x0: point.x - 3,
                    x1: point.x + 3,
                    y0: up ? box.y1 : point.y,
                    y1: up ? point.y : box.y0,
                },
            } : null;
            if (leader && hit(leader.box)) continue;

            const lift = space - gap + (up ? edge - box.y1 : box.y0 - edge);
            const crosses = avoided !== null && left - 4 < avoided && left + width + 4 > avoided;
            const cost = Math.abs(middle - prefer) * pull + lift + distance * 0.5
                + (crosses ? 60 : 0);
            if (!best || cost < best.cost) best = { cost, left, box, leader, up, crosses };
        }
        return best;
    };

    return {
        area,
        cover,
        line,
        block: (box) => boxes.push(box),
        /** A vertical rule that labels cross only when they must. */
        avoid: (x) => { avoided = x; },
        place(options) {
            const other = options.side === "above" ? "below" : "above";
            let found = tryPlace(options, options.side, true)
                ?? tryPlace(options, options.side, false)
                ?? (options.oneSide ? null : tryPlace(options, other, true));
            // On that rule a label could be read as part of the past, so it moves
            // to the other side or is left out.
            if (found?.crosses && options.optional) {
                found = tryPlace(options, other, true);
                if (found?.crosses) return null;
            }
            // With no room for a line back, it must stand mostly over its weeks.
            if (!found && options.id === "untested"
                && options.span[1] - options.span[0] > options.width / 2) {
                found = [options.side, other]
                    .map((side) => tryPlace({ ...options, target: null }, side, false))
                    .find((spot) => spot && !spot.crosses);
            }
            if (!found) return null;
            boxes.push(found.box);
            if (found.leader) boxes.push(found.leader.box);
            return {
                x: found.left,
                y: found.box.y0 + 14,
                leader: Boolean(found.leader),
                leaderShift: found.leader ? found.leader.x - found.left : 0,
                up: found.up,
            };
        },
    };
}

/** The densest set of tick labels that fits, counted from January. */
function thinTicks(ticks, cycle, measure, left, right) {
    const steps = cycle === 12 ? [1, 2, 3, 6, 12]
        : cycle === 4 ? [1, 2, 4] : [1, 2, 3, 4, 6, 8, 13, 26];
    let shown = [];
    for (const step of steps) {
        shown = ticks
            .filter((tick) => ((tick.position % step) + step) % step === 0)
            .map((tick) => ({ ...tick, half: measure(tick.label, "rc-tick") / 2 }))
            .filter(({ x, half }) => x - half >= left && x + half <= right);
        const fits = shown.every((tick, i) => !i
            || tick.x - tick.half - 9 >= shown[i - 1].x + shown[i - 1].half);
        if (fits) break;
    }

    // The year is named once, under the first label that belongs to it.
    const years = shown.filter((tick, i) => !i
        || tick.year_label !== shown[i - 1].year_label);
    years.forEach((tick, i) => {
        const half = measure(tick.year_label, "rc-tick") / 2;
        const next = years[i + 1];
        if (next && next.x - tick.x < half * 2 + 9) return;
        if (tick.x - half < left || tick.x + half > right) return;
        tick.showYear = true;
    });
    return shown;
}

// ==========================================================
// Chart Kinds
// ==========================================================

/*
 * A layout holds `target`, the numbers that can glide, and `draw`, which
 * paints any mixture of old and new numbers. Data stays in rupees and weeks;
 * the scales (ax + bx * week, ay + by * rupees) glide with it, so a moving
 * mark is always in the right place on the axis being shown.
 */

function frame(data, width, height, measure, { head, foot = 48 }) {
    const gutter = Math.max(
        ...data.y.ticks.map((tick) => measure(tick.label, "rc-tick")), 0,
    ) + 12;
    return { x0: gutter, x1: width - 2, y0: head, y1: height - foot, width, height };
}

function setScales(target, plot, xLow, xHigh, yLow, yHigh, headroom = 0) {
    const bx = (plot.x1 - plot.x0) / (xHigh - xLow || 1);
    const by = -(plot.y1 - plot.y0 - headroom) / (yHigh - yLow || 1);
    target.set("ax", plot.x0 - bx * xLow).set("bx", bx);
    target.set("ay", plot.y1 - by * yLow).set("by", by);
    return {
        x: (value) => target.get("ax") + bx * value,
        y: (value) => target.get("ay") + by * value,
    };
}

function drawAxes(pen, g, plot, data, ticks) {
    data.y.ticks.forEach((tick) => {
        const y = g("ay") + g("by") * tick.value;
        if (y < plot.y0 - 20 || y > plot.y1 + 1) return;
        if (y < plot.y1 - 1) {
            pen("grid", `grid${tick.value}`, "line", "rc-grid",
                { x1: plot.x0, x2: plot.x1, y1: y, y2: y });
        }
        pen("grid", `tick${tick.value}`, "text", "rc-tick",
            { x: plot.x0 - 12, y: y + 5, "text-anchor": "end" }, tick.label);
    });
    pen("axis", "base", "line", "rc-base",
        { x1: plot.x0, x2: plot.x1, y1: plot.y1, y2: plot.y1 });

    ticks.forEach((tick) => {
        const x = g("ax") + g("bx") * tick.at;
        if (x < plot.x0 - 1 || x > plot.x1 + 1) return;
        pen("axis", `x${tick.position}`, "text", "rc-tick",
            { x, y: plot.y1 + 20, "text-anchor": "middle" }, tick.label);
        if (tick.showYear) {
            pen("axis", `year${tick.position}`, "text", "rc-tick",
                { x, y: plot.y1 + 39, "text-anchor": "middle" }, tick.year_label);
        }
    });
}

function drawLabels(pen, g, labels) {
    labels.forEach((label) => {
        const x = g(`lx:${label.id}`);
        const y = g(`ly:${label.id}`);
        if (label.leader) {
            const at = label.fixed
                ? g("ax") + g("bx") * label.fixed.x
                : x + label.leaderShift;
            const to = g("ay") + g("by") * (label.fixed
                ? g(label.fixed.valueKey) ?? label.fixed.value
                : label.valueAt((at - g("ax")) / g("bx")));
            pen("notes", `leader:${label.id}`, "line", "rc-leader", {
                x1: at,
                x2: at,
                y1: label.up ? y + 5 : y - 15,
                y2: label.up ? Math.max(to - 5, y + 5) : Math.min(to + 5, y - 15),
            });
        }
        pen("text", `label:${label.id}`, "text", `rc-label rc-${label.tone}`,
            { x, y }, label.text);
    });
}

/** Places labels one by one; a label without a free place is left out. */
function placeLabels(target, placer, measure, wanted) {
    const labels = [];
    wanted.forEach((label) => {
        if (!label?.text) return;
        const width = measure(label.text, "rc-label");
        const spot = placer.place({ ...label, width });
        if (!spot) return;
        target.set(`lx:${label.id}`, spot.x).set(`ly:${label.id}`, spot.y);
        labels.push({ ...label, ...spot, width });
    });
    return labels;
}

/** Every order of a short list; a longer one is left as it is. */
const orders = (list) => (list.length < 2 || list.length > 4 ? [list]
    : list.flatMap((item, i) => orders(list.filter((_, j) => j !== i))
        .map((rest) => [item, ...rest])));

const pathOf = (points) => points
    .map(([x, y], i) => `${i ? "L" : "M"}${round(x)} ${round(y)}`).join("");

/** Value of a series between two weeks, for the end of a leader line. */
const between = (points, week) => {
    const after = points.findIndex((point) => point.at >= week);
    if (after <= 0) return (after ? points.at(-1) : points[0]).value;
    const [a, b] = [points[after - 1], points[after]];
    return a.value + ((b.value - a.value) * (week - a.at)) / (b.at - a.at);
};

/** Forecast and what-if: lines over weeks, with a range band. */
function lineLayout(data, width, measure, kind, previous) {
    const isScenario = kind === "scenario";
    const height = width < 600 ? 340 : 440;
    const plot = frame(data, width, height, measure, { head: isScenario ? 12 : 30 });
    const target = new Map([["r", 1]]);
    const mainField = isScenario ? "whatif" : "value";

    const items = data.items.map((item) => ({ ...item, at: weekOf(item.key) }));
    items.forEach((item) => {
        [mainField, "original", "lower", "upper"].forEach((field) => {
            if (isNumber(item[field])) target.set(`${field}:${item.key}`, item[field]);
        });
    });

    const first = items[0].at - 0.5;
    let last = items.at(-1).at + 0.5;

    // A few forecast weeks can be too narrow for the labels, so these stand
    // beside the last week and the axis leaves room for them.
    const ahead = isScenario ? [] : items.filter((item) => item.series === "forecast");
    const perWeek = (plot.x1 - plot.x0) / (last - first);
    const isShort = ahead.length > 0 && ahead.length < items.length
        && (ahead.length === 1
            || ahead.length * perWeek < measure(data.labels.range, "rc-label") + 14);
    const end = isShort ? ahead.at(-1) : null;
    const hasRange = (item) => isNumber(item.lower) && isNumber(item.upper);
    const lastTested = ahead.findLast(hasRange);
    const beside = end ? [
        ["forecast", data.labels.forecast, "forecast"],
        lastTested && ["range", data.labels.range, "forecast"],
        !hasRange(end) && ["untested", data.labels.untested, "quiet"],
    ].filter(Boolean) : [];
    if (end) {
        const room = 18 + Math.max(...beside.map(([, text]) => measure(text, "rc-label")));
        const share = Math.min(room / (plot.x1 - plot.x0), 0.4);
        last = Math.max(last, (end.at - share * first) / (1 - share));
    }
    const scale = setScales(target, plot, first, last, data.y.min, data.y.max,
        26);

    // Weeks that are leaving stay until they have slid past the edge.
    const keys = new Set(items.map((item) => item.key));
    const leaving = (previous?.drawn ?? []).filter((item) => !keys.has(item.key));

    const ticks = thinTicks(
        data.x_ticks.map((tick) => ({ ...tick, at: weekOf(tick.date) }))
            .filter((tick) => tick.at >= first && tick.at <= last)
            .map((tick) => ({ ...tick, x: scale.x(tick.at) })),
        data.tick_cycle, measure, 0, width,
    );

    const expected = isScenario
        ? items : items.filter((item) => item.series === "forecast");
    const actual = isScenario
        ? [] : items.filter((item) => item.series === "actual");
    const tested = expected.filter((item) => isNumber(item.lower) && isNumber(item.upper));
    const untested = expected.filter((item) => !tested.includes(item));
    const start = expected.length && actual.length ? expected[0].at - 0.5 : null;

    let labels = [];
    try {
        const placer = createPlacer({ x0: plot.x0 + 4, x1: plot.x1, y0: 0, y1: plot.y1 - 3 });
        const spot = (item, field = mainField) => [scale.x(item.at), scale.y(item[field])];
        placer.line(items.map((item) => spot(item)));
        if (isScenario) placer.line(items.map((item) => spot(item, "original")));
        ["lower", "upper"].forEach((edge) => {
            placer.line(tested.map((item) => spot(item, edge)));
        });

        const wanted = [];
        if (start !== null) {
            const text = data.labels.start;
            const x = scale.x(start);
            const size = measure(text, "rc-label");
            const left = x + 8 + size <= plot.x1 ? x + 8 : x - 8 - size;
            target.set("lx:start", left).set("ly:start", 14);
            labels.push({ id: "start", text, tone: "quiet", width: size });
            placer.block({ x0: left - 5, x1: left + size + 5, y0: 0, y1: 20 });
            placer.avoid(x);
        }

        let top = 0;
        beside.forEach(([id, text, tone]) => {
            const [x, y] = spot(end);
            const size = measure(text, "rc-label");
            const left = x + 14;
            if (id === "forecast") top = y + 5;
            else top = Math.max(top + 20, id === "range" ? scale.y(lastTested.lower) + 5 : 0);
            target.set(`lx:${id}`, left).set(`ly:${id}`, top);
            labels.push({ id, text, tone, width: size });
            placer.block({ x0: left - 5, x1: left + size + 5, y0: top - 14, y1: top + 6 });
        });

        (data.marks ?? []).forEach((mark) => {
            const item = items.find((other) => other.key === mark.key);
            if (!item) return;
            const [x, y] = spot(item);
            wanted.push({
                id: mark.side,
                text: mark.label,
                tone: "ink",
                side: mark.side,
                oneSide: true,
                anchor: { x, y },
                prefer: x,
                fixed: {
                    x: item.at,
                    value: item[mainField],
                    valueKey: `${mainField}:${item.key}`,
                },
            });
        });

        const along = (id, text, tone, points, field, side, share, leader) => {
            if (!points.length || beside.some(([other]) => other === id)) return;
            const track = points.map((item) => ({ at: item.at, value: item[field] }));
            const x0 = scale.x(points[0].at);
            const x1 = scale.x(points.at(-1).at);
            const valueAt = (week) => between(track, week);
            const half = measure(text, "rc-label") / 2;
            wanted.push({
                id,
                text,
                tone,
                side,
                x0: x0 - half,
                x1: x1 + half,
                prefer: x0 + (x1 - x0) * share,
                target: leader
                    ? (x) => scale.y(valueAt((x - target.get("ax")) / target.get("bx")))
                    : null,
                span: [x0, x1],
                optional: id !== "actual",
                valueAt,
            });
        };

        if (isScenario) {
            const sum = (field) => items.reduce((total, item) => total + item[field], 0);
            const above = sum("whatif") >= sum("original");
            along("whatif", data.labels.whatif, "whatif", items, "whatif",
                above ? "above" : "below", 0.72, true);
            along("original", data.labels.original, "forecast", items, "original",
                above ? "below" : "above", 0.3, true);
            along("range", data.labels.range, "whatif", tested, "upper",
                above ? "above" : "below", 0.1, false);
        } else {
            along("forecast", data.labels.forecast, "forecast", expected, "value",
                "above", 0.5, true);
            along("actual", data.labels.actual, "actual", actual, "value",
                "above", 0.4, false);
            along("range", data.labels.range, "forecast", tested, "lower",
                "below", 0.7, false);
        }
        along("untested", data.labels.untested, "quiet", untested, mainField,
            "below", 0.5, true);
        labels = labels.concat(placeLabels(target, placer, measure, wanted));
    } catch (error) {
        console.error("Chart labels could not be placed.", error);
    }

    const layout = {
        height,
        plot,
        target,
        items,
        drawn: items,
        leaving,
        labels,
        marksAt: (item) => scale.x(item.at),
        draw(pen, g, selected, busy) {
            const shown = busy && leaving.length
                ? [...items, ...leaving].sort((a, b) => a.at - b.at) : items;
            layout.drawn = shown;
            const px = (week) => g("ax") + g("bx") * week;
            const py = (value) => g("ay") + g("by") * value;
            const at = (item, field = mainField) => [
                px(item.at), py(g(`${field}:${item.key}`) ?? item[field]),
            ];

            drawAxes(pen, g, plot, data, ticks);

            const future = isScenario
                ? shown : shown.filter((item) => item.series === "forecast");
            const past = shown.filter((item) => item.series === "actual");
            const withRange = future.filter((item) => isNumber(item.lower)
                && isNumber(item.upper));
            const without = future.filter((item) => !withRange.includes(item));
            const tone = isScenario ? "whatif" : "forecast";

            // Only the expected part is uncovered from left to right.
            const from = isScenario || !future.length ? plot.x0 : px(future[0].at - 1);
            pen.clip("reveal", from, 0, (plot.x1 - from) * g("r"), height);
            pen.clip("plot", plot.x0, 0, plot.x1 - plot.x0, height);

            if (withRange.length) {
                // A single week still needs some width to be visible.
                const single = withRange.length === 1;
                const edge = (field) => withRange.flatMap((item) => {
                    const [x, y] = at(item, field);
                    const half = Math.min(Math.abs(g("bx")) * 0.35, 14);
                    return single ? [[x - half, y], [x + half, y]] : [[x, y]];
                });
                const upper = edge("upper");
                const lower = edge("lower");
                pen("reveal", "band", "path", `rc-band rc-${tone}`,
                    { d: `${pathOf([...upper, ...[...lower].reverse()])}Z` });
                pen("reveal", "upper", "path", `rc-edge rc-${tone}`, { d: pathOf(upper) });
                pen("reveal", "lower", "path", `rc-edge rc-${tone}`, { d: pathOf(lower) });
            }

            if (selected) {
                const x = px(selected.at);
                pen("reveal0", "guide", "line", "rc-guide",
                    { x1: x, x2: x, y1: isScenario ? 4 : 24, y2: plot.y1 });
            }

            const gridTop = isScenario ? 4 : 0;
            if (start !== null) {
                const x = px(start);
                pen("axis", "start", "line", "rc-start",
                    { x1: x, x2: x, y1: gridTop, y2: plot.y1 });
            }

            if (past.length > 1) {
                pen("plot", "past", "path", "rc-line rc-actual",
                    { d: pathOf(past.map((item) => at(item))) });
            }

            // Each part starts at the last point of the one before it.
            const testedLine = [...past.slice(-1), ...withRange];
            if (withRange.length && testedLine.length > 1) {
                pen("reveal", "tested", "path", `rc-line rc-${tone}`,
                    { d: pathOf(testedLine.map((item) => at(item))) });
            }
            const untestedLine = [
                ...(withRange.length ? withRange : past).slice(-1), ...without,
            ];
            if (without.length && untestedLine.length > 1) {
                pen("reveal", "untested", "path", `rc-line rc-dotted rc-${tone}`,
                    { d: pathOf(untestedLine.map((item) => at(item))) });
            }
            if (isScenario && shown.length > 1) {
                pen("plot", "original", "path", "rc-line rc-original",
                    { d: pathOf(shown.map((item) => at(item, "original"))) });
            }
            if (future.length === 1) {
                const [x, y] = at(future[0]);
                if (isScenario) {
                    const [ox, oy] = at(future[0], "original");
                    pen("marks", "one-original", "path", "rc-line rc-original",
                        { d: pathOf([[ox - 22, oy], [ox + 22, oy]]) });
                }
                pen("marks", "one", "circle", `rc-dot rc-${tone}`, { cx: x, cy: y, r: 4.5 });
            }

            drawLabels(pen, g, labels);

            (data.marks ?? []).forEach((mark) => {
                const item = items.find((other) => other.key === mark.key);
                if (!item || !labels.some((label) => label.id === mark.side)) return;
                const [x, y] = at(item);
                if (x < plot.x0 - 1 || x > plot.x1 + 1) return;
                pen("marks", `mark:${mark.side}`, "circle", `rc-dot rc-${tone}`,
                    { cx: x, cy: y, r: 4 });
            });

            if (selected) {
                const color = isScenario ? "whatif" : selected.series;
                if (isScenario) {
                    const [x, y] = at(selected, "original");
                    pen("marks", "chosen-original", "circle", "rc-dot rc-forecast",
                        { cx: x, cy: y, r: 4.5 });
                }
                const [x, y] = at(selected);
                pen("marks", "chosen", "circle", `rc-dot rc-${color}`,
                    { cx: x, cy: y, r: 5.5 });
            }
        },
    };
    return layout;
}

/** Weekly cash where columns would be too narrow for their amounts: rows. */
function cashRowLayout(data, width, measure, amountWidth) {
    const rowHeight = 36;
    const height = rowHeight * data.items.length;
    const items = data.items.map((item, i) => ({ ...item, at: i }));
    const x0 = Math.max(...items.map((item) => measure(item.tick_label, "rc-tick"))) + 14;
    const plot = { x0, x1: width, y0: 0, y1: height, width, height };
    const reach = Math.max(width - x0 - amountWidth - 12, 20);
    const target = new Map([["ax", x0], ["bx", reach / (data.y.max || 1)]]);
    items.forEach((item) => {
        target.set(`v:${item.key}`, item.value).set(`r:${item.key}`, 1);
    });

    return {
        height,
        plot,
        target,
        items,
        labels: [],
        unit: "cash-rows",
        vertical: true,
        marksAt: (item) => (item.at + 0.5) * rowHeight,
        draw(pen, g, selected) {
            const base = g("ax");
            if (selected) {
                const y = selected.at * rowHeight;
                pen("back", "chosen", "rect", "rc-chosen",
                    { x: 0, width, y, height: rowHeight });
                pen("axis", "foot", "line", "rc-foot",
                    { x1: base, x2: base, y1: y, y2: y + rowHeight });
            }
            items.forEach((item) => {
                const middle = (item.at + 0.5) * rowHeight;
                const length = g("bx") * g(`v:${item.key}`);
                const seen = length * g(`r:${item.key}`);
                if (seen > 0) {
                    const end = base + Math.max(seen - 0.75, 1.5);
                    pen("columns", `cash:${item.key}`, "path", "rc-cash", {
                        d: pathOf([[base, middle - 11], [end, middle - 11],
                            [end, middle + 11], [base, middle + 11]]),
                    });
                }
                pen("text", `date:${item.key}`, "text", "rc-tick",
                    { x: 0, y: middle + 5 }, item.tick_label);
                pen("text", `amount:${item.key}`, "text", "rc-label rc-ink",
                    { x: base + length + 9, y: middle + 5 }, item.amount_label);
            });
            pen("axis", "base", "line", "rc-base",
                { x1: base, x2: base, y1: 0, y2: height });
        },
    };
}

/** Monthly or quarterly totals, and weekly cash: columns from zero. */
function columnLayout(data, width, measure, kind) {
    const isCash = kind === "cash";
    const narrow = width < 600;
    const height = narrow ? 340 : 420;
    const target = new Map();

    const items = data.items.map((item, i) => ({
        ...item,
        at: isCash ? weekOf(item.key) : item.position,
        parts: isCash ? [item.value, 0] : [item.actual, item.forecast],
        order: i,
    }));

    const plot = frame(data, width, height, measure, { head: isCash ? 6 : 34 });
    const slot = (plot.x1 - plot.x0) / items.length;
    const amountWidth = isCash
        ? Math.max(...items.map((item) => measure(item.amount_label, "rc-label"))) : 0;
    if (isCash && amountWidth + 8 > slot) {
        return cashRowLayout(data, width, measure, amountWidth);
    }
    const headroom = isCash ? 30 : 60;
    const scale = setScales(target, plot, items[0].at - 0.5, items.at(-1).at + 0.5,
        data.y.min, data.y.max, headroom);
    const thickness = Math.min(slot * 0.74, isCash ? 64 : 58, Math.max(slot - 2, 1));

    items.forEach((item) => {
        item.total = item.parts[0] + item.parts[1];
        target.set(`a:${item.key}`, item.parts[0]);
        target.set(`f:${item.key}`, item.parts[1]);
        target.set(`r:${item.key}`, 1);
    });

    const ticks = thinTicks(
        items.map((item) => ({
            at: item.at,
            x: scale.x(item.at),
            position: isCash ? item.order : item.position,
            label: item.tick_label,
            year_label: item.year_label,
        })),
        isCash ? 1 : data.tick_cycle, measure, 0, width,
    );

    const spans = [];
    let labels = [];
    if (!isCash) {
        try {
            // A ruled line above the columns says which are actual.
            [["actual", 0], ["forecast", 1]].forEach(([tone, part]) => {
                const covered = items.filter((item) => item.parts[part] > 0);
                if (!covered.length) return;
                const mixed = (item) => item.parts[0] > 0 && item.parts[1] > 0;
                const from = covered[0].at - (part && mixed(covered[0]) ? 0 : 0.5);
                const to = covered.at(-1).at + (!part && mixed(covered.at(-1)) ? 0 : 0.5);
                spans.push({ tone, from, to });
                const text = data.labels[tone];
                const size = measure(text, "rc-label");
                target.set(`lx:${tone}`, clamp(scale.x(from) + 1, plot.x0, plot.x1 - size));
                target.set(`ly:${tone}`, 15);
                labels.push({ id: tone, text, tone, width: size });
            });

            const wanted = items.filter((item) => item.is_partial).map((item) => ({
                id: `partial:${item.key}`,
                text: data.labels.partial,
                tone: "quiet",
                side: "above",
                oneSide: true,
                anchor: { x: scale.x(item.at), y: scale.y(item.total) },
                prefer: scale.x(item.at),
                fixed: { x: item.at, value: item.total },
            }));
            (data.marks ?? []).forEach((mark, i) => {
                const item = items.find((other) => other.key === mark.key);
                if (!item) return;
                wanted.push({
                    id: `mark:${i}`,
                    text: mark.label,
                    tone: "ink",
                    side: "above",
                    oneSide: true,
                    anchor: { x: scale.x(item.at), y: scale.y(item.total) },
                    prefer: scale.x(item.at),
                    fixed: { x: item.at, value: item.total },
                });
            });

            // At most three labels: try each order and keep the fullest result.
            const attempt = (order) => {
                const placer = createPlacer(
                    { x0: plot.x0 + 2, x1: plot.x1, y0: plot.y0, y1: plot.y1 },
                );
                items.forEach((item) => {
                    const x = scale.x(item.at);
                    placer.cover(x - thickness / 2, x + thickness / 2,
                        scale.y(item.total), plot.y1);
                });
                const spots = new Map();
                return { spots, labels: placeLabels(spots, placer, measure, order) };
            };
            // Moving the highlights left makes room for "Partial" at the edge.
            const shifted = wanted.map((label) => (label.tone === "ink"
                ? { ...label, prefer: label.prefer - 60, pull: 1 } : label));
            const best = [...orders(wanted), ...orders(shifted)].map(attempt)
                .reduce((a, b) => (b.labels.length > a.labels.length ? b : a));
            best.spots.forEach((value, key) => target.set(key, value));
            labels = labels.concat(best.labels);
        } catch (error) {
            console.error("Chart labels could not be placed.", error);
        }
    }

    return {
        height,
        plot,
        target,
        items,
        labels,
        unit: data.unit ?? kind,
        marksAt: (item) => scale.x(item.at),
        draw(pen, g, selected) {
            const px = (value) => g("ax") + g("bx") * value;
            const py = (value) => g("ay") + g("by") * value;

            if (selected) {
                const half = slot / 2;
                const x = px(selected.at);
                pen("back", "chosen", "rect", "rc-chosen",
                    { x: x - half, width: slot, y: plot.y0, height: plot.y1 - plot.y0 });
                pen("axis", "foot", "line", "rc-foot",
                    { x1: x - half, x2: x + half, y1: plot.y1, y2: plot.y1 });
            }
            drawAxes(pen, g, plot, data, ticks);

            items.forEach((item) => {
                const x = px(item.at) - thickness / 2;
                const low = g(`a:${item.key}`);
                const total = low + g(`f:${item.key}`);
                const seen = total * g(`r:${item.key}`);
                const middle = Math.min(low, seen);
                const column = (id, tone, from, to) => {
                    if (to <= from) return;
                    pen("columns", `${id}:${item.key}`, "rect", `rc-column rc-${tone}`,
                        { x, width: thickness, y: py(to), height: py(from) - py(to) });
                };
                if (isCash) {
                    // An outline: issued, but not received yet.
                    if (seen > 0) {
                        const top = Math.min(py(seen), plot.y1 - 1.5);
                        pen("columns", `cash:${item.key}`, "path", "rc-cash", {
                            d: pathOf([[x + 0.75, plot.y1], [x + 0.75, top + 0.75],
                                [x + thickness - 0.75, top + 0.75],
                                [x + thickness - 0.75, plot.y1]]),
                        });
                    }
                    const at = px(item.at);
                    const y = py(total) - 9;
                    pen("text", `amount:${item.key}`, "text", "rc-label rc-ink",
                        { x: at, y, "text-anchor": "middle" }, item.amount_label);
                    return;
                }
                column("actual", "actual", 0, middle);
                column("forecast", "forecast", middle, seen);
                if (item.is_partial && seen > 0) {
                    pen("columns", `hatch:${item.key}`, "rect", "rc-hatch", {
                        x,
                        width: thickness,
                        y: py(seen),
                        height: py(0) - py(seen),
                        fill: pen.hatch,
                    });
                }
            });

            spans.forEach((span) => {
                pen("axis", `span:${span.tone}`, "line", `rc-span rc-${span.tone}`,
                    { x1: px(span.from) + 1, x2: px(span.to) - 1, y1: 24, y2: 24 });
            });
            drawLabels(pen, g, labels);
        },
    };
}

/** Signed effects on revenue: horizontal bars from a centre zero line. */
function driverLayout(data, width, measure) {
    const narrow = width < 720;
    const rowHeight = narrow ? 96 : 76;
    const height = rowHeight * data.items.length + 2;
    const target = new Map();
    const items = data.items.map((item, i) => ({ ...item, at: i }));

    const widest = (field, cls) => Math.max(
        ...items.map((item) => measure(item[field], cls)),
    );
    const side = narrow ? 0
        : Math.max(widest("name_label", "rc-name-text"),
            widest("before_label", "rc-label"), widest("after_label", "rc-label")) + 40;
    const plot = { x0: side, x1: width - side, y0: 0, y1: height, width, height };
    const zero = (plot.x0 + plot.x1) / 2;
    const room = widest("impact_label", "rc-amount") + 14;
    const reach = Math.max((plot.x1 - plot.x0) / 2 - room, 20);
    target.set("ax", zero).set("bx", reach / (data.x.max || 1));
    items.forEach((item) => {
        target.set(`v:${item.key}`, item.impact).set(`r:${item.key}`, 1);
    });

    return {
        height,
        plot,
        target,
        items,
        labels: [],
        vertical: true,
        marksAt: (item) => (item.at + 0.5) * rowHeight,
        draw(pen, g, selected) {
            if (selected) {
                pen("back", "chosen", "rect", "rc-chosen",
                    { x: 0, width, y: selected.at * rowHeight, height: rowHeight });
            }
            items.forEach((item) => {
                const top = item.at * rowHeight;
                const value = g(`v:${item.key}`);
                const end = g("ax") + g("bx") * value * g(`r:${item.key}`);
                const labelAt = g("ax") + g("bx") * value;
                const middle = top + (narrow ? 70 : rowHeight / 2);
                const thick = narrow ? 26 : 32;
                const up = item.impact >= 0;

                if (item.at) {
                    pen("grid", `rule:${item.key}`, "line", "rc-grid",
                        { x1: 0, x2: width, y1: top, y2: top });
                }
                pen("columns", `bar:${item.key}`, "rect",
                    `rc-column rc-${up ? "up" : "down"}`, {
                        x: Math.min(g("ax"), end),
                        width: Math.abs(end - g("ax")),
                        y: middle - thick / 2,
                        height: thick,
                    });
                pen("text", `amount:${item.key}`, "text",
                    `rc-amount rc-${up ? "up" : "down"}-text`, {
                        x: labelAt + (up ? 10 : -10),
                        y: middle + 6,
                        "text-anchor": up ? "start" : "end",
                    }, item.impact_label);
                pen("text", `name:${item.key}`, "text", "rc-name-text",
                    { x: narrow ? 4 : 12, y: narrow ? top + 24 : middle + 6 },
                    item.name_label);
                pen("text", `before:${item.key}`, "text", "rc-label rc-quiet", {
                    x: narrow ? 4 : width - 12,
                    y: narrow ? top + 45 : middle - 5,
                    "text-anchor": narrow ? "start" : "end",
                }, item.before_label);
                pen("text", `after:${item.key}`, "text", "rc-label rc-quiet", {
                    x: narrow ? 4 + measure(item.before_label, "rc-label") + 16 : width - 12,
                    y: narrow ? top + 45 : middle + 15,
                    "text-anchor": narrow ? "start" : "end",
                }, item.after_label);
                pen("axis", `zero:${item.key}`, "line", "rc-base", {
                    x1: g("ax"),
                    x2: g("ax"),
                    y1: middle - thick / 2 - 7,
                    y2: middle + thick / 2 + 7,
                });
            });
        },
    };
}

const LAYOUTS = {
    forecast: lineLayout,
    scenario: lineLayout,
    periods: columnLayout,
    cash: columnLayout,
    drivers: driverLayout,
};

// ==========================================================
// Mounting
// ==========================================================

const LAYERS = ["back", "grid", "reveal", "reveal0", "axis", "plot", "columns",
    "notes", "marks", "text"];
const CLIPPED = { reveal: "reveal", plot: "plot" };

/** Keeps SVG elements by name and only touches what changed. */
function createPen(svg, uid) {
    const make = (tag, parent, attributes = {}) => {
        const element = document.createElementNS(SVG, tag);
        Object.entries(attributes).forEach(([k, v]) => element.setAttribute(k, v));
        parent.append(element);
        return element;
    };

    const defs = make("defs", svg);
    const pattern = make("pattern", defs, {
        id: `${uid}-hatch`,
        width: 7,
        height: 7,
        patternUnits: "userSpaceOnUse",
        patternTransform: "rotate(45)",
    });
    make("rect", pattern, { width: 3, height: 7, class: "rc-hatch-line" });
    const clips = {};
    ["reveal", "plot"].forEach((name) => {
        const clip = make("clipPath", defs, { id: `${uid}-${name}` });
        clips[name] = make("rect", clip, { x: -10, y: -10, width: 1e5, height: 1e5 });
    });
    const layers = Object.fromEntries(LAYERS.map((name) => [name,
        make("g", svg, CLIPPED[name] ? { "clip-path": `url(#${uid}-${name})` } : {})]));

    const nodes = new Map();
    let used = new Set();

    const pen = (layer, key, tag, cls, attributes, text) => {
        const id = `${layer}/${key}`;
        used.add(id);
        let node = nodes.get(id);
        if (!node) {
            node = { element: make(tag, layers[layer]), values: {} };
            node.element.dataset.key = key;
            nodes.set(id, node);
        }
        const all = { ...attributes, class: cls };
        Object.keys(node.values).forEach((name) => {
            if (name in all) return;
            node.element.removeAttribute(name);
            delete node.values[name];
        });
        Object.entries(all).forEach(([name, raw]) => {
            const value = typeof raw === "number" ? round(raw) : raw;
            if (node.values[name] === value) return;
            node.values[name] = value;
            node.element.setAttribute(name, value);
        });
        if (text !== undefined && node.text !== text) {
            node.text = text;
            node.element.textContent = text;
        }
    };
    pen.hatch = `url(#${uid}-hatch)`;
    pen.clip = (name, x, y, width, height) => {
        // Half a line's width of slack, so strokes at the edge stay whole.
        Object.entries({ x: x - 2, y: y - 2, width: Math.max(width + 4, 0), height: height + 4 })
            .forEach(([k, v]) => clips[name].setAttribute(k, round(v)));
    };
    pen.begin = () => { used = new Set(); };
    pen.end = () => {
        nodes.forEach((node, id) => {
            if (used.has(id)) return;
            node.element.remove();
            nodes.delete(id);
        });
    };
    return pen;
}

export function mountChart(root, kind, data, options = {}) {
    const buildLayout = LAYOUTS[kind];
    if (!buildLayout) throw new Error(`Unknown chart kind: ${kind}`);

    const uid = `rc${Math.random().toString(36).slice(2, 9)}`;
    const html = (tag, cls, parent) => {
        const element = document.createElement(tag);
        element.className = cls;
        parent.append(element);
        return element;
    };

    const box = html("div", "rc", root);
    box.dataset.kind = kind;
    const readout = html("div", "rc-readout", box);
    const readSpans = ["name", "value", "detail"].map((part) => [
        `${part}_label`, html("span", `rc-read-${part}`, readout),
    ]);
    const sizer = html("div", "rc-sizer", box);
    sizer.setAttribute("aria-hidden", "true");
    const axisText = html("p", "rc-axis-label", box);
    const stage = html("div", "rc-stage", box);
    stage.tabIndex = 0;
    // Arrow keys belong to the chart, so screen readers must pass them on.
    stage.setAttribute("role", "application");
    stage.setAttribute("aria-roledescription", "chart");
    const svg = document.createElementNS(SVG, "svg");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("focusable", "false");
    stage.append(svg);
    const live = html("div", "rc-live", box);
    live.setAttribute("aria-live", "polite");
    live.setAttribute("aria-atomic", "true");

    const pen = createPen(svg, uid);
    const ruler = document.createElementNS(SVG, "text");
    ruler.setAttribute("visibility", "hidden");
    svg.append(ruler);
    let widths = new Map();
    const measure = (text, cls) => {
        const id = `${cls}|${text}`;
        if (!widths.has(id)) {
            ruler.setAttribute("class", cls);
            ruler.textContent = text;
            const length = ruler.getComputedTextLength();
            // Text in a closed tab measures 0, which must not be remembered.
            if (!length) return 0;
            widths.set(id, length);
        }
        return widths.get(id);
    };

    const calm = matchMedia("(prefers-reduced-motion: reduce)");
    const seenId = `revenue-chart-seen:${options.id ?? kind}`;
    const stopListening = new AbortController();
    const { signal } = stopListening;

    let layout = null;
    let current = new Map();
    let motion = null;
    let width = 0;
    let isWaiting = false;
    let chosenKey = null;
    let liveTimer = 0;
    let entrance = null;

    // ---------------------------------------------- Drawing

    const chosen = () => layout?.items.find((item) => item.key === chosenKey);

    const paint = () => {
        pen.begin();
        layout.draw(pen, (key) => current.get(key), chosen(), Boolean(motion));
        pen.end();
    };

    const settle = () => {
        if (motion) {
            cancelAnimationFrame(motion.frame);
            clearTimeout(motion.timer);
            motion = null;
        }
        current = new Map(layout.target);
        paint();
    };

    /** Glide `current` to the layout's target. `delays` staggers some keys. */
    const glide = (duration, delays = new Map()) => {
        if (motion) {
            cancelAnimationFrame(motion.frame);
            clearTimeout(motion.timer);
        }
        const moves = [];
        layout.target.forEach((to, key) => {
            const from = current.get(key) ?? to;
            current.set(key, from);
            if (from !== to) moves.push({ key, from, to, delay: delays.get(key) ?? 0 });
        });
        if (!moves.length || duration <= 0) {
            settle();
            return;
        }

        const length = duration + Math.max(...moves.map((move) => move.delay));
        const started = performance.now();
        const run = { frame: 0, timer: 0 };
        motion = run;

        const step = (now) => {
            if (motion !== run) return;
            const elapsed = Math.max(now - started, 0);
            if (elapsed >= length) {
                settle();
                return;
            }
            try {
                moves.forEach(({ key, from, to, delay }) => {
                    current.set(key, from + (to - from) * ease((elapsed - delay) / duration));
                });
                paint();
                run.frame = requestAnimationFrame(step);
            } catch (error) {
                console.error("Chart motion stopped.", error);
                settle();
            }
        };
        // A page in the background gets no frames, so also finish by clock.
        run.timer = setTimeout(settle, length + 250);
        step(started);
    };

    const show = (duration) => {
        const previous = layout;
        const next = buildLayout(data, width, measure, kind, motion || duration
            ? previous : null);
        layout = next;
        stage.style.height = `${layout.height}px`;
        svg.setAttribute("viewBox", `0 0 ${width} ${layout.height}`);

        if (!previous || !duration || calm.matches) {
            settle();
            return;
        }

        if (previous.unit !== layout.unit) current = new Map();
        const before = current;
        current = new Map();
        const delays = new Map();
        layout.target.forEach((to, key) => {
            const isNewColumn = key.startsWith("r:") && !before.has(key);
            current.set(key, isNewColumn ? 0 : before.get(key) ?? to);
        });
        (layout.leaving ?? []).forEach((item) => {
            ["value", "whatif", "original", "lower", "upper"].forEach((field) => {
                const key = `${field}:${item.key}`;
                if (before.has(key)) current.set(key, before.get(key));
            });
        });
        glide(duration, delays);
    };

    // ---------------------------------------------- First View

    const wasSeen = () => {
        if (seenThisVisit.has(seenId)) return true;
        try {
            return sessionStorage.getItem(seenId) !== null;
        } catch {
            return false;
        }
    };

    const revealKeys = () => [...layout.target.keys()]
        .filter((key) => key === "r" || key.startsWith("r:"));

    const endEntrance = () => {
        entrance?.observer.disconnect();
        clearTimeout(entrance?.timer);
        entrance = null;
    };

    const playEntrance = () => {
        endEntrance();
        seenThisVisit.add(seenId);
        try {
            sessionStorage.setItem(seenId, "1");
        } catch { /* Private windows may refuse; the module remembers. */ }
        if (calm.matches) {
            settle();
            return;
        }
        const keys = revealKeys();
        const gap = kind === "drivers" || keys.length < 2
            ? 0 : Math.min(24, 120 / (keys.length - 1));
        keys.forEach((key) => current.set(key, 0));
        glide(keys[0] === "r" ? LINE_ENTRANCE : BAR_ENTRANCE,
            new Map(keys.map((key, i) => [key, i * gap])));
    };

    /** Covers the data only once the chart is coming into view. */
    const awaitEntrance = () => {
        if (options.entrance === false || calm.matches || wasSeen()
            || typeof IntersectionObserver === "undefined") return;
        const observer = new IntersectionObserver((entries) => {
            const entry = entries.at(-1);
            if (!entrance || !entry.isIntersecting || !layout) return;
            if (entry.intersectionRatio >= 0.25) {
                playEntrance();
            } else if (!entrance.timer) {
                revealKeys().forEach((key) => current.set(key, 0));
                paint();
                entrance.timer = setTimeout(playEntrance, 1200);
            }
        }, { threshold: [0, 0.25] });
        entrance = { observer, timer: 0 };
        observer.observe(stage);
    };

    // ---------------------------------------------- Selection

    /** What the readout names until a point is chosen. */
    const resting = () => {
        const items = data?.items ?? [];
        if (kind === "forecast") {
            return items.findLast((item) => item.series === "actual") ?? items[0];
        }
        if (kind === "periods") {
            return items.findLast((item) => item.actual > 0 && !(item.forecast > 0))
                ?? items[0];
        }
        if (kind === "drivers") {
            return items.reduce((most, item) => (
                Math.abs(item.impact) > Math.abs(most.impact) ? item : most), items[0]);
        }
        return items[0];
    };

    /**
     * Reserves the height of the tallest readout at this width. Only items
     * that no other item exceeds in every part need to be laid out.
     */
    const reserveReadout = () => {
        const pen2d = document.createElement("canvas").getContext("2d");
        const wide = readSpans.map(([field, span]) => {
            const style = getComputedStyle(span);
            pen2d.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
            return data.items.map((item) => pen2d.measureText(item[field] ?? "").width);
        });
        let tallest = [];
        data.items.forEach((_, i) => {
            const covers = (a, b) => wide.every((widths) => widths[a] >= widths[b]);
            if (tallest.some((other) => covers(other, i))) return;
            tallest = tallest.filter((other) => !covers(i, other));
            tallest.push(i);
        });
        const samples = tallest.map((i) => {
            const sample = html("div", "rc-readout", sizer);
            readSpans.forEach(([field, span]) => {
                html("span", span.className, sample).textContent = data.items[i][field] ?? "";
            });
            return sample;
        });
        const height = Math.max(...samples.map((sample) => sample.offsetHeight));
        sizer.textContent = "";
        if (height) readout.style.minHeight = `${height}px`;
    };

    const showReadout = () => {
        const item = chosen() ?? resting();
        readSpans.forEach(([field, span]) => { span.textContent = item?.[field] ?? ""; });
        axisText.textContent = data.axis_label ?? "";
        stage.setAttribute("aria-label",
            [data.aria_label, data.hint_label].filter(Boolean).join(" "));
    };

    const select = (key) => {
        if (key === chosenKey) return;
        chosenKey = key;
        showReadout();
        if (layout) paint();

        // Speak once the selection rests, not for every week passed over.
        clearTimeout(liveTimer);
        liveTimer = setTimeout(() => {
            const item = chosen();
            live.textContent = item
                ? [item.name_label, item.value_label, item.detail_label]
                    .filter(Boolean).join(". ")
                : "";
        }, 180);
    };

    const selectAt = (event) => {
        if (!layout) return;
        const bounds = stage.getBoundingClientRect();
        const at = layout.vertical
            ? event.clientY - bounds.top : event.clientX - bounds.left;
        let nearest = null;
        layout.items.forEach((item) => {
            const distance = Math.abs(layout.marksAt(item) - at);
            if (!nearest || distance < nearest.distance) nearest = { item, distance };
        });
        if (nearest) select(nearest.item.key);
    };

    // Touch: the browser keeps vertical swipes (touch-action: pan-y) and
    // cancels the pointer, so only taps and sideways drags select.
    let touchStart = null;
    stage.addEventListener("pointerdown", (event) => {
        touchStart = event.pointerType === "mouse"
            ? null : { x: event.clientX, y: event.clientY };
    }, { signal });
    stage.addEventListener("pointermove", (event) => {
        if (event.pointerType === "mouse") {
            selectAt(event);
        } else if (touchStart && !layout?.vertical
            && Math.abs(event.clientX - touchStart.x) > 8
            && Math.abs(event.clientX - touchStart.x)
                > Math.abs(event.clientY - touchStart.y)) {
            selectAt(event);
        }
    }, { signal });
    ["pointerup", "pointercancel"].forEach((name) => {
        stage.addEventListener(name, () => { touchStart = null; }, { signal });
    });
    stage.addEventListener("click", selectAt, { signal });

    const startKey = () => layout.items
        .find((item) => item.key === data.start_key)?.key ?? layout.items[0].key;

    stage.addEventListener("keydown", (event) => {
        if (!layout?.items.length || event.ctrlKey || event.metaKey || event.altKey) return;
        const index = layout.items.findIndex((item) => item.key === chosenKey);
        const last = layout.items.length - 1;
        const moves = {
            ArrowLeft: -1,
            ArrowRight: 1,
            ...(layout.vertical ? { ArrowUp: -1, ArrowDown: 1 } : {}),
        };
        if (event.key in moves) {
            select(index < 0 ? startKey()
                : layout.items[clamp(index + moves[event.key], 0, last)].key);
        } else if (event.key === "Home") {
            select(layout.items[0].key);
        } else if (event.key === "End") {
            select(layout.items[last].key);
        } else if (event.key === "Escape" && chosenKey !== null) {
            select(null);
        } else {
            return;
        }
        event.preventDefault();
    }, { signal });

    stage.addEventListener("focus", () => {
        if (!layout?.items.length || chosen()) return;
        if (stage.matches(":focus-visible")) select(startKey());
    }, { signal });

    // ---------------------------------------------- Size, Fonts, Data

    const refresh = (duration) => {
        const empty = !data?.items?.length;
        box.classList.toggle("rc-none", empty);
        // Nothing can be measured in a closed tab, so `resize` draws the
        // latest data when the chart is on the page again.
        isWaiting = !empty && width > 0 && !stage.clientWidth;
        if (isWaiting) return;
        if (!empty && width) {
            show(duration);
            reserveReadout();
        }
        showReadout();
    };

    const resize = () => {
        const next = Math.round(stage.clientWidth);
        if (!next || (next === width && !isWaiting)) return;
        const isFirst = !width;
        width = next;
        try {
            refresh(0);
            if (isFirst && layout) awaitEntrance();
        } catch (error) {
            console.error("Chart could not be drawn.", error);
            options.onError?.(error);
        }
    };

    const sizes = new ResizeObserver(resize);
    sizes.observe(stage);
    calm.addEventListener("change", () => {
        if (calm.matches && layout) {
            endEntrance();
            settle();
        }
    }, { signal });
    document.fonts?.addEventListener("loadingdone", () => {
        widths = new Map();
        if (layout && !motion) refresh(0);
    }, { signal });
    resize();
    showReadout();

    return {
        update(nextData) {
            const lastData = data;
            data = nextData;
            try {
                if (entrance) {
                    endEntrance();
                    seenThisVisit.add(seenId);
                }
                // New data shows the rest of an entrance at once.
                if (layout) {
                    revealKeys().forEach((key) => {
                        if (current.has(key)) current.set(key, 1);
                    });
                }
                refresh(kind === "scenario" ? SLIDER_GLIDE : GLIDE);
            } catch (error) {
                if (options.onError) {
                    options.onError(error);
                    return;
                }
                console.error("Chart kept its last good data.", error);
                data = lastData;
                try {
                    refresh(0);
                } catch { /* The last drawing stays on the page. */ }
            }
        },
        destroy() {
            stopListening.abort();
            endEntrance();
            sizes.disconnect();
            clearTimeout(liveTimer);
            if (motion) {
                cancelAnimationFrame(motion.frame);
                clearTimeout(motion.timer);
                motion = null;
            }
            box.remove();
        },
    };
}

/**
 * The lacquered screen: weekly revenue as ranks of upright fins.
 *
 * Finished weeks are polished silver that darkens with age, forecast weeks are
 * ice-blue crystal, on black. Each rank is 52 weeks, counted back from the last finished week, so every fin
 * stands in line with the same week a year earlier. All fins share one height
 * scale that starts at zero, seen through a parallel (orthographic) camera, so
 * equal values are equally tall anywhere in the scene.
 *
 *   const screen = await mountScreen(root, data, { THREE });
 *   screen.update(nextData);
 *   screen.destroy();
 *
 * data.actual    [{ week, value, week_label, value_label }]
 * data.forecast  [{ ..., lower, upper, range_label }]  lower/upper may be null
 * data.ranks     optional [{ label, from, to }]        names for the ranks
 * data.marks     optional [{ value, label }]           height marks
 *
 * Every amount shown is a ready-made label. Nothing here formats money.
 */

const YEAR = 52;
const MAX_RANKS = 4;
const DAY = 86_400_000;
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const RAD = Math.PI / 180;

const VIEWS = { angled: { yaw: -15 * RAD }, faceOn: { yaw: 0 } };
const PITCH = 23 * RAD;
const YAW_MIN = -34 * RAD;
const YAW_MAX = 0;

/* Seen from above, ranks lined up behind each other read as one stacked bar.
   So the last few degrees before face on turn the screen into a plain front
   view: the camera comes down to the floor, the forecast and the year before
   it stand side by side on one baseline, and older years are gone. The angle
   alone decides how far that has gone, so it can be stopped or reversed
   anywhere. */
const FACE_FROM = -9 * RAD;
const faceAt = (yaw) => {
    const part = Math.min(1, Math.max(0, 1 - yaw / FACE_FROM));
    return part * part * (3 - 2 * part);
};
const isFace = (yaw) => yaw > FACE_FROM / 2;
const mix = (from, to, part) => from + (to - from) * part;

/** Below this width, in pixels, the phone layout applies. */
const NARROW = 640;

/** The opening may start this long after mounting, in milliseconds. Later than that it would only be in the way. */
const OPENING_BY = 3500;
/** A frame that takes longer than this, once warm, means the opening could not run smoothly. */
const SLOW_FRAME = 120;
/** WebGL gets this long to be ready before the flat rows take its place. */
const READY_BY = 15_000;

const OPENED = "lacquered-screen.opened";
let openedHere = false;

/* ---------- Easing ---------- */

function bezier(x1, y1, x2, y2) {
    const axis = (a, b, t) => ((1 - 3 * b + 3 * a) * t + (3 * b - 6 * a)) * t * t + 3 * a * t;
    return (x) => {
        if (x <= 0) return 0;
        if (x >= 1) return 1;
        let low = 0, high = 1, t = x;
        for (let i = 0; i < 24; i += 1) {
            if (axis(x1, x2, t) < x) low = t; else high = t;
            t = (low + high) / 2;
        }
        return axis(y1, y2, t);
    };
}
const close = bezier(.2, .7, .1, 1);
const turn = bezier(.6, 0, .15, 1);

/** A number that glides to its target from wherever it is now. */
class Glide {
    constructor(value) { this.value = this.from = this.to = value; this.start = 0; this.time = 0; this.ease = close; }
    go(to, now, time = 0, delay = 0, ease = close) {
        if (to === this.to && (this.value === to || this.time)) return;
        this.from = this.value; this.to = to; this.start = now + delay; this.time = time; this.ease = ease;
        if (time + delay <= 0) this.set(to);
    }
    set(value) { this.value = this.from = this.to = value; this.time = 0; }
    /** Moves to `now`; true while there is more to come. */
    step(now) {
        if (!this.time) return false;
        const part = (now - this.start) / this.time;
        if (part >= 1) { this.set(this.to); return false; }
        this.value = this.from + (this.to - this.from) * this.ease(Math.max(0, part));
        return true;
    }
    hurry(now, time) {
        if (!this.time) return;
        this.from = this.value; this.start = now; this.time = time; this.ease = close;
    }
}

/* ---------- Data ---------- */

const dayOf = (week) => Math.round(Date.parse(`${String(week).slice(0, 10)}T00:00:00Z`) / DAY);
const isNumber = (value) => typeof value === "number" && Number.isFinite(value);

/** Places every week in a rank and a column. */
function arrange(data) {
    const clean = (rows, kind) => (rows ?? [])
        .filter((row) => isNumber(row.value) && Number.isFinite(dayOf(row.week)))
        .map((row) => ({ ...row, kind, day: dayOf(row.week), key: String(row.week).slice(0, 10) }))
        .sort((a, b) => a.day - b.day);

    const actual = clean(data.actual, "actual");
    const forecast = clean(data.forecast, "forecast");
    if (!actual.length && !forecast.length) throw new Error("No weeks to show");

    const lastDay = actual.length ? actual.at(-1).day : forecast[0].day - 7;
    const blocks = actual.length
        ? Math.min(MAX_RANKS, Math.floor(Math.round((lastDay - actual[0].day) / 7) / YEAR) + 1)
        : 0;

    const points = [];
    for (const point of actual) {
        const back = Math.round((lastDay - point.day) / 7);
        const block = Math.floor(back / YEAR);
        if (block < blocks) points.push({ ...point, rank: blocks - 1 - block, col: YEAR - 1 - (back % YEAR) });
    }
    for (const point of forecast) {
        const col = Math.round((point.day - lastDay) / 7) - 1;
        if (col >= 0) points.push({ ...point, rank: blocks, col });
    }

    const byPlace = new Map(points.map((point) => [`${point.rank}:${point.col}`, point]));
    points.forEach((point, index) => {
        point.index = index;
        point.earlier = byPlace.get(`${point.rank - 1}:${point.col}`);
        point.later = byPlace.get(`${point.rank + 1}:${point.col}`);
        // A 53rd forecast week is a year after the first forecast week.
        if (point.col >= YEAR) point.earlier = byPlace.get(`${point.rank}:${point.col - YEAR}`);
    });

    // The columns always cover a full year, so a longer forecast never
    // changes the size of the fins already standing.
    const cols = Math.max(YEAR, ...points.map((point) => point.col + 1));
    const ranks = [];
    for (let rank = 0; rank < blocks; rank += 1) {
        const end = lastDay - 7 * YEAR * (blocks - 1 - rank);
        ranks.push({ kind: "actual", label: rankName(data.ranks, end - 7 * (YEAR - 1), end) });
    }
    ranks.push({ kind: "forecast", label: "Forecast" });

    const top = Math.max(...points.filter((p) => p.kind === "actual" || !actual.length).map((p) => p.value));
    const marks = (data.marks ?? []).filter((mark) => isNumber(mark.value) && mark.value > 0 && mark.value <= top).slice(0, 4);
    if (!marks.length) {
        const peak = points.reduce((best, p) => (p.kind === "actual" && (!best || p.value > best.value) ? p : best), null);
        if (peak) marks.push({ value: peak.value, label: `Highest ${peak.value_label}` });
    }
    return { points, byPlace, cols, ranks, top, marks, lastDay };
}

function rankName(named, from, to) {
    const middle = (from + to) / 2;
    const match = (named ?? []).find((rank) => dayOf(rank.from) <= middle && middle <= dayOf(rank.to));
    if (match) return String(match.label);
    const year = (day) => new Date(day * DAY).getUTCFullYear();
    if (year(from + 21) === year(to - 21)) return String(year(middle));
    const end = new Date(to * DAY);
    return `To ${MONTHS[end.getUTCMonth()]} ${end.getUTCFullYear()}`;
}

function monthStarts(model) {
    const starts = [];
    let previous = null;
    for (let col = 0; col < model.cols; col += 1) {
        const month = new Date((model.lastDay + 7 * (col + 1)) * DAY).getUTCMonth();
        if (month !== previous) starts.push({ col, label: MONTHS[month] });
        previous = month;
    }
    if (starts.length > 1 && starts[1].col - starts[0].col < 3) starts.shift();
    return starts;
}

/** Every month, or every 2nd, 3rd, 4th: the first even step that leaves room. `space` is pixels per column. */
function monthStep(count, space) {
    return [1, 2, 3, 4, 6].find((step) => step * 4 * space >= 40) ?? count;
}

/* ---------- Small DOM helpers ---------- */

function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
}
function svgEl(tag, attributes) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    return node;
}

/** A colour from the page's palette, as "#rrggbb", or the approved value if there is none. */
function tint(node, name, fallback) {
    const value = getComputedStyle(node).getPropertyValue(name).trim();
    return /^#[0-9a-f]{6}$/i.test(value) ? value : fallback;
}

/* ---------- The component ---------- */

export async function mountScreen(root, data, options = {}) {
    let model = arrange(data);
    let painter = null;
    let hovered = null;
    let pinned = null;
    let dead = false;
    let faceOn = false;

    const undo = [];
    const listen = (target, type, handler, settings) => {
        target.addEventListener(type, handler, settings);
        undo.push(() => target.removeEventListener(type, handler, settings));
    };

    const box = el("div", "ls");
    const bar = el("div", "ls-bar");
    const readout = el("div", "ls-readout");
    const viewGroup = el("div", "ls-view");
    viewGroup.setAttribute("role", "group");
    viewGroup.setAttribute("aria-label", "View of the screen");
    const buttons = { angled: el("button", "", "Angled"), faceOn: el("button", "", "Face on") };
    for (const button of Object.values(buttons)) { button.type = "button"; viewGroup.append(button); }
    const stage = el("div", "ls-stage");
    stage.tabIndex = 0;
    stage.setAttribute("role", "slider");
    stage.setAttribute("aria-label", "Weekly revenue, one bar per week. Left and right arrows change the week, up and down arrows change the year.");
    bar.append(readout, viewGroup);
    box.append(bar, stage);
    root.replaceChildren(box);

    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
    const isNarrow = () => box.classList.contains("ls-narrow");
    const narrow = () => {
        const before = isNarrow();
        return box.classList.toggle("ls-narrow", box.clientWidth < NARROW) !== before;
    };
    narrow();

    /* Selection */

    const chosen = () => {
        const key = hovered ?? pinned;
        return key ? reachable().find((point) => point.key === key) : undefined;
    };
    /** Face on shows the forecast and the year before it; only those can be chosen. */
    const reachable = () => (faceOn ? model.points.filter((point) => point.rank >= model.ranks.length - 2) : model.points);

    function drawReadout() {
        const point = chosen();
        const inOrder = model.points.length - 1;
        stage.setAttribute("aria-valuemin", String(reachable()[0].index));
        stage.setAttribute("aria-valuemax", String(inOrder));
        readout.classList.toggle("ls-forecast", point?.kind === "forecast");
        if (!point) {
            const before = model.ranks.at(-2);
            stage.setAttribute("aria-valuenow", String(inOrder));
            stage.setAttribute("aria-valuetext", "No week chosen");
            const key = el("ul", "ls-key");
            // On phones, face on names its rows once, directly above the bars.
            const inStage = faceOn && before && isNarrow();
            const rows = faceOn && before
                ? [["", `${before.label}, a year earlier`], ["ls-k-wood", "Forecast"]]
                : [["", "Finished week"], ["ls-k-wood", "Forecast week"]];
            if (model.points.some((p) => isNumber(p.lower) && isNumber(p.upper))) rows.push(["ls-k-rod", "Forecast range"]);
            const untested = model.points.find((p) => p.kind === "forecast" && !isNumber(p.lower) && p.range_label);
            if (untested && rows.length > 2) rows.push(["ls-k-none", `No range: ${untested.range_label.toLowerCase()}`]);
            for (const [name, text] of inStage ? rows.slice(rows.length > 3 ? 3 : rows.length) : rows) {
                const item = el("li", name);
                const swatch = el("i");
                swatch.setAttribute("aria-hidden", "true");
                item.append(swatch, text);
                key.append(item);
            }
            readout.replaceChildren(key, el("p", "ls-hint", "Point at a bar, tap it, or use the arrow keys."));
            return;
        }
        const week = el("div", "ls-week");
        week.append(el("b", "", point.kind === "forecast" ? "Forecast" : "Actual"), ` ${point.week_label}`);
        const lines = [];
        if (point.kind === "forecast" && point.range_label) {
            lines.push(isNumber(point.lower) ? `Range ${point.range_label}` : point.range_label);
        }
        if (point.earlier) lines.push(`A year earlier ${point.earlier.value_label}`);
        readout.replaceChildren(week, el("div", "ls-value", point.value_label), ...lines.map((line) => el("div", "ls-more", line)));
        stage.setAttribute("aria-valuenow", String(point.index));
        stage.setAttribute("aria-valuetext", [`${point.kind === "forecast" ? "Forecast" : "Actual"}, ${point.week_label}`, point.value_label, ...lines].join(". "));
    }

    function choose(point, how) {
        const before = chosen()?.key;
        if (how === "hover") hovered = point?.key ?? null;
        else { pinned = point?.key ?? null; hovered = null; }
        if (chosen()?.key === before) return;
        drawReadout();
        painter?.select(chosen(), how === "key");
    }

    /* Input */

    let drag = null;
    const at = (event) => {
        const area = stage.getBoundingClientRect();
        return painter?.pick(event.clientX - area.left, event.clientY - area.top);
    };
    listen(stage, "pointerdown", (event) => {
        if (event.button !== 0) return;
        painter?.hurry();
        drag = { id: event.pointerId, x: event.clientX, y: event.clientY, yaw: painter?.yaw?.(), turning: false };
    });
    listen(stage, "pointermove", (event) => {
        if (drag?.id === event.pointerId) {
            const dx = event.clientX - drag.x;
            if (!drag.turning && painter?.turnTo && Math.abs(dx) > 5) {
                drag.turning = true;
                // Measure from here, so the first turn does not jump.
                drag.x = event.clientX;
                drag.yaw = painter.yaw();
                stage.setPointerCapture(event.pointerId);
                stage.classList.add("ls-turning");
                return;
            }
            if (drag.turning && painter?.turnTo) {
                const wanted = drag.yaw - dx * 0.14 * RAD;
                painter.turnTo(wanted);
                // At a limit, measure from here, so turning back answers at once.
                if (painter.yaw() !== wanted) { drag.x = event.clientX; drag.yaw = painter.yaw(); }
                markView();
                return;
            }
        }
        if (event.pointerType === "mouse" || event.pointerType === "pen") choose(at(event), "hover");
    });
    const letGo = (event) => {
        if (drag?.id !== event.pointerId) return;
        const tapped = !drag.turning && event.type === "pointerup"
            && Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 8;
        const turned = drag.turning;
        drag = null;
        stage.classList.remove("ls-turning");
        if (turned) { painter?.settle?.(); markView(); }
        if (!tapped) return;
        const point = at(event);
        choose(point && point.key === pinned ? null : point, "tap");
    };
    listen(stage, "pointerup", letGo);
    listen(stage, "pointercancel", letGo);
    listen(stage, "pointerleave", (event) => { if (event.pointerType !== "touch") choose(null, "hover"); });

    listen(stage, "keydown", (event) => {
        if (event.altKey || event.ctrlKey || event.metaKey) return;
        const points = reachable();
        const now = chosen();
        const near = (step) => points[points.indexOf(now) + step] ?? now;
        const visible = (point) => (points.includes(point) ? point : now);
        const start = points.find((point) => point.kind === "forecast") ?? points.at(-1);
        const next = {
            ArrowLeft: () => (now ? near(-1) : start),
            ArrowRight: () => (now ? near(1) : start),
            ArrowUp: () => (now ? visible(now.earlier) : start),
            ArrowDown: () => (now ? visible(now.later) : start),
            Home: () => points[0],
            End: () => points.at(-1),
            Escape: () => null,
        }[event.key];
        if (!next || (event.key === "Escape" && !now)) return;
        event.preventDefault();
        painter?.hurry();
        choose(next(), "key");
    });

    const markView = () => {
        const yaw = painter?.yawTarget?.();
        for (const [name, button] of Object.entries(buttons)) {
            button.setAttribute("aria-pressed", String(Math.abs((yaw ?? 9) - VIEWS[name].yaw) < 0.004));
        }
        const face = yaw !== undefined && isFace(yaw);
        if (face === faceOn) return;
        // A week from an older year is put aside, and comes back with that year.
        faceOn = face;
        hovered = null;
        drawReadout();
        painter?.select(chosen(), true);
    };
    for (const [name, button] of Object.entries(buttons)) {
        listen(button, "click", () => { painter?.turnTo?.(VIEWS[name].yaw, true); markView(); });
    }

    /* Painter: WebGL if possible, flat rows otherwise */

    const shared = { stage, box, reduced, options };
    function useFlat(reason) {
        if (dead) return;
        if (reason) console.info("Lacquered screen: showing flat rows.", reason?.message ?? reason);
        painter?.destroy();
        box.classList.remove("ls-3d");
        box.classList.add("ls-flat");
        painter = flatPainter(shared, model);
        faceOn = false;
        drawReadout();
        painter.select(chosen(), true);
    }
    box.classList.add("ls-3d");
    if (options.THREE) {
        try { painter = solidPainter(shared, model, useFlat); } catch (error) { useFlat(error); }
    } else useFlat("Three.js was not supplied.");
    markView();
    drawReadout();

    const resize = new ResizeObserver(() => { if (narrow()) drawReadout(); painter?.resize(); });
    resize.observe(stage);

    // The bars are already standing, drawn as plain shapes. WebGL takes over
    // from them once it is warm.
    try { await painter.ready; } catch (error) { useFlat(error); }

    return {
        update(next) {
            if (dead) return;
            const fresh = arrange(next);
            const same = fresh.lastDay === model.lastDay && fresh.cols === model.cols
                && fresh.ranks.length === model.ranks.length;
            model = fresh;
            if (!chosen()) { hovered = null; if (!chosen()) pinned = null; }
            drawReadout();
            painter?.hurry();
            painter?.update(model, same);
            painter?.select(chosen(), true);
        },
        destroy() {
            if (dead) return;
            dead = true;
            resize.disconnect();
            undo.forEach((off) => off());
            painter?.destroy();
            painter = null;
            box.remove();
        },
    };
}

/* ---------- Labels over the scene ---------- */

function labelLayer(stage) {
    let live = [];
    return {
        reset(items) {
            live.forEach((item) => item.node.remove());
            live = items.map((item) => {
                const node = el("span", `ls-label ${item.className ?? ""}`, item.text);
                if (item.more) node.append(el("span", "ls-soft", item.more));
                node.setAttribute("aria-hidden", "true");
                stage.append(node);
                return { ...item, node };
            });
            live.forEach((item) => { item.width = item.node.offsetWidth; });
            return live;
        },
        clear() { live.forEach((item) => item.node.remove()); live = []; },
    };
}

/* ---------- WebGL ---------- */

/**
 * The first WebGL context of a visit waits for the browser to start its
 * graphics process, which can hold up the page for a second. A worker does
 * that waiting instead. It is only a head start: any failure is ignored.
 */
function wakeGraphics() {
    return new Promise((done) => {
        let worker = null;
        const finish = () => { clearTimeout(limit); worker?.terminate(); done(); };
        const limit = setTimeout(finish, 2000);
        try {
            const url = URL.createObjectURL(new Blob([
                "try { const gl = new OffscreenCanvas(1, 1).getContext('webgl2', { powerPreference: 'low-power' }); gl.clear(gl.COLOR_BUFFER_BIT); gl.finish(); } catch {} postMessage(0);",
            ], { type: "text/javascript" }));
            worker = new Worker(url);
            URL.revokeObjectURL(url);
            worker.onmessage = worker.onerror = finish;
        } catch { finish(); }
    });
}

function solidPainter({ stage, box, reduced, options }, firstModel, onLost) {
    const { THREE } = options;
    let model = firstModel;
    const made = [];
    const keep = (thing) => { made.push(thing); return thing; };

    const canvas = document.createElement("canvas");
    canvas.setAttribute("aria-hidden", "true");
    let renderer = null;
    /** True once the canvas has taken over from the plain shapes. */
    let live = false;

    function makeRenderer() {
        const context = canvas.getContext("webgl2", { alpha: true, antialias: true, depth: true, stencil: false, powerPreference: "low-power" });
        if (!context) throw new Error("WebGL is not available");
        renderer = new THREE.WebGLRenderer({ canvas, context, alpha: true, antialias: true });
        renderer.setClearColor(0x000000, 0);
        // Colours are chosen for the screen, so no tone curve bends them.
        renderer.toneMapping = THREE.NoToneMapping;
        // Checked by hand after the first frame: Three.js would also log harmless compiler notes.
        renderer.debug.checkShaderErrors = false;
        sizeRenderer();
    }
    function sizeRenderer() {
        if (!renderer) return;
        renderer.setPixelRatio(Math.min(2, Math.max(1.5, window.devicePixelRatio || 1)));
        renderer.setSize(layout.width, layout.height, false);
    }

    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 600);

    /* Light is worked out in the bar shader: one key light and a dark studio to
       reflect, so there is no environment map to prepare. Shadows would not
       show on black, so each fin stands on its own faint reflection instead. */
    const ink = tint(box, "--ls-ink", "#f2f4f7");
    const wall = tint(box, "--ls-wall", "#08090b");
    const LIGHT = { azimuth: -12, height: 40 };
    const lightAngle = { azimuth: new Glide(LIGHT.azimuth), height: new Glide(LIGHT.height) };

    /* Shared shader values */
    const uniforms = {
        uTall: { value: 10 },
        uSlim: { value: new THREE.Vector2(0.4, 1.15) },
        uRank: { value: new Array(8).fill(1) },
        // Opening: how far the light has travelled along each rank, 0 to 1.
        uPass: { value: new Array(8).fill(1) },
        uCols: { value: 1 },
        uMarks: { value: new Array(4).fill(-1) },
        uRanks: { value: 5 },
        uFace: { value: 0 },
        // Newest finished year first.
        uYears: { value: ["#c3cad6", "#949caa", "#6b7280", "#4a505c"].map((color, age) => new THREE.Color(tint(box, `--ls-year-${age}`, color))) },
        uInk: { value: new THREE.Color(ink) },
        uFocus: { value: 0 },
        uEye: { value: new THREE.Vector3(0, 0, 1) },
        uLight: { value: new THREE.Vector3(0, 0, 1) },
    };
    const rankLight = Array.from({ length: 8 }, () => new Glide(1));
    const rankPass = Array.from({ length: 8 }, () => new Glide(1));

    const finShape = keep(finGeometry(THREE));
    // Both materials are the same shader, so it is compiled once.
    const barMaterial = (isWood) => keep(new THREE.ShaderMaterial({
        vertexShader: FIN_VERTEX,
        fragmentShader: FIN_FRAGMENT,
        uniforms: { ...uniforms, uWood: { value: isWood }, uIce: { value: new THREE.Color(tint(box, "--ls-forecast", "#4cc2ff")) } },
    }));
    const lacquer = barMaterial(false);
    const wood = barMaterial(true);

    // Range marks are drawn in plain ink inside a dark casing, so they read on
    // blue, on silver and on black.
    const rodMaterial = keep(new THREE.MeshBasicMaterial({ toneMapped: false }));
    const rodShape = keep(new THREE.BoxGeometry(1, 1, 1));

    const floorShape = keep(new THREE.PlaneGeometry(1, 1));
    floorShape.rotateX(-Math.PI / 2);
    const smudge = keep(contactTexture(THREE));
    const flat = { alphaMap: smudge, transparent: true, depthWrite: false, toneMapped: false, premultipliedAlpha: true, dithering: true };
    // A soft pool of light on the floor. One instance, so it shares the contact shader.
    const floorMaterial = keep(new THREE.MeshBasicMaterial({ ...flat, color: 0x4d6078 }));
    const floor = new THREE.InstancedMesh(floorShape, floorMaterial, 1);
    floor.setMatrixAt(0, new THREE.Matrix4());
    floor.position.y = -0.02;
    floor.renderOrder = -2;
    floor.frustumCulled = false;
    scene.add(floor);

    const contactMaterial = keep(new THREE.MeshBasicMaterial({ ...flat, color: wall }));

    /* Fins. One state per place in the screen, so the same column can be
       found again when the horizon changes. */
    let fins = [];
    let group = null;
    let layout = null;

    const placeKey = (point) => `${point.rank}:${point.col}`;

    function buildFins() {
        dropFins();
        group = new THREE.Group();
        const lacquerPlaces = model.points.filter((p) => p.kind === "actual");
        const forecastRank = model.ranks.length - 1;
        const make = (count, material) => {
            const mesh = new THREE.InstancedMesh(finShape.clone(), material, count);
            for (const name of ["aHigh", "aPick", "aSeed", "aRank", "aFresh"]) {
                const attribute = new THREE.InstancedBufferAttribute(new Float32Array(count), 1);
                if (name !== "aSeed" && name !== "aRank") attribute.setUsage(THREE.DynamicDrawUsage);
                mesh.geometry.setAttribute(name, attribute);
            }
            mesh.frustumCulled = false;
            // The same fins upside down, faded by the shader: the reflection in the floor.
            const mirror = new THREE.InstancedMesh(mesh.geometry, material, count);
            mirror.instanceMatrix = mesh.instanceMatrix;
            mirror.scale.y = -1;
            mirror.frustumCulled = false;
            group.add(mesh, mirror);
            return mesh;
        };
        fins = [];
        const lacquerMesh = lacquerPlaces.length ? make(lacquerPlaces.length, lacquer) : null;
        lacquerPlaces.forEach((point, slot) => {
            fins.push({ mesh: lacquerMesh, slot, rank: point.rank, col: point.col, place: placeKey(point) });
        });
        const woodMesh = make(model.cols, wood);
        for (let col = 0; col < model.cols; col += 1) {
            fins.push({ mesh: woodMesh, slot: col, rank: forecastRank, col, place: `${forecastRank}:${col}`, wood: true });
        }
        const rods = new THREE.InstancedMesh(rodShape, rodMaterial, model.cols * 6);
        rods.frustumCulled = false;
        const rodInk = new THREE.Color(ink), rodCase = new THREE.Color(wall);
        for (let slot = 0; slot < model.cols * 6; slot += 1) rods.setColorAt(slot, slot < model.cols * 3 ? rodInk : rodCase);
        const contacts = new THREE.InstancedMesh(floorShape, contactMaterial, fins.length);
        contacts.frustumCulled = false;
        contacts.renderOrder = -1;
        group.add(rods, contacts);
        group.userData = { rods, contacts, woodMesh, lacquerMesh };

        fins.forEach((fin, index) => {
            fin.index = index;
            fin.high = new Glide(0);
            fin.pick = new Glide(0);
            // White as it leaves the floor, then it cools to its own blue. Opening only.
            fin.fresh = new Glide(0);
            fin.up = new Glide(0);
            fin.down = new Glide(0);
            const { aSeed, aRank } = fin.mesh.geometry.attributes;
            aSeed.setX(fin.slot, ((fin.col * 12.9898 + fin.rank * 78.233) * 43758.5453) % 1);
            aRank.setX(fin.slot, fin.rank);
        });
        scene.add(group);
    }

    function dropFins() {
        if (!group) return;
        scene.remove(group);
        const { rods, contacts, woodMesh, lacquerMesh } = group.userData;
        for (const mesh of [woodMesh, lacquerMesh]) { mesh?.geometry.dispose(); mesh?.dispose(); }
        rods.dispose();
        contacts.dispose();
        group = null;
    }

    /** Sends every fin towards the data. `timing(fin, order, count, adding)` gives [time, delay]. */
    function aim(now, timing) {
        const changes = [];
        for (const fin of fins) {
            const point = model.byPlace.get(fin.place);
            const goal = {
                high: point ? point.value / model.top : 0,
                up: point && isNumber(point.upper) ? (point.upper - point.value) / model.top : 0,
                down: point && isNumber(point.lower) ? (point.value - point.lower) / model.top : 0,
            };
            if (["high", "up", "down"].some((name) => fin[name].to !== goal[name])) changes.push({ fin, goal });
        }
        const adding = changes.filter(({ fin, goal }) => goal.high >= fin.high.to);
        const removing = changes.filter(({ fin, goal }) => goal.high < fin.high.to).reverse();
        for (const list of [adding, removing]) {
            list.forEach(({ fin, goal }, order) => {
                const [time, delay, rodTime = time, rodDelay = delay] = timing(order, list.length, fin);
                fin.high.go(goal.high, now, time, delay);
                fin.up.go(goal.up, now, rodTime, rodDelay);
                fin.down.go(goal.down, now, rodTime, rodDelay);
            });
        }
    }

    const matrix = new THREE.Matrix4();
    function writeFins() {
        const { rods, contacts, woodMesh, lacquerMesh } = group.userData;
        const tall = layout.tall;
        const [slim, deep] = uniforms.uSlim.value.toArray();
        const rodWidth = mix(layout.rod, layout.rodFace, face);
        const front = deep / 2 + rodWidth / 2;
        const put = (mesh, slot, x, y, z, sx, sy, sz) => {
            matrix.makeScale(sx, sy, sz).setPosition(x, y, z);
            mesh.setMatrixAt(slot, matrix);
        };
        // While one fin is chosen, the others step back.
        uniforms.uFocus.value = fins.reduce((most, fin) => Math.max(most, fin.pick.value), 0) / 0.35;
        for (const fin of fins) {
            const x = finX(fin.col, fin.rank), z = layout.z(fin.rank);
            const high = Math.max(0, fin.high.value);
            put(fin.mesh, fin.slot, x, 0, z, 1, 1, 1);
            fin.mesh.geometry.attributes.aHigh.setX(fin.slot, high);
            fin.mesh.geometry.attributes.aPick.setX(fin.slot, fin.pick.value);
            fin.mesh.geometry.attributes.aFresh.setX(fin.slot, fin.fresh.value);
            const grounded = Math.min(1, high * 12);
            put(contacts, fin.index, x + 0.1, 0.004, z + 0.1, (slim + 2.4) * grounded, 1, (deep + 2.6) * grounded);
            if (!fin.wood) continue;
            const up = fin.up.value * tall, down = fin.down.value * tall, middle = high * tall;
            const shown = up + down > 0.0001;
            const cap = shown ? Math.min(mix(0.78, slim, face), rodWidth * 4.4) : 0;
            const line = shown ? rodWidth : 0;
            put(rods, fin.slot * 3, x, middle + (up - down) / 2, z + front, line, shown ? up + down : 0, line);
            put(rods, fin.slot * 3 + 1, x, middle + up - line / 2, z + front, cap, line, line);
            put(rods, fin.slot * 3 + 2, x, middle - down + line / 2, z + front, cap, line, line);
            // The casing: the same three bars, a little larger, just behind.
            const rim = shown ? (layout.small ? 0.24 * (1 - face) : 0.12 * (1 - 0.75 * face)) : 0, first = (model.cols + fin.slot) * 3, back = z + deep / 2;
            put(rods, first, x, middle + (up - down) / 2, back, line + rim, shown ? up + down + rim : 0, 0.02);
            put(rods, first + 1, x, middle + up - line / 2, back, cap + rim, line + rim, 0.02);
            put(rods, first + 2, x, middle - down + line / 2, back, cap + rim, line + rim, 0.02);
        }
        for (const mesh of [woodMesh, lacquerMesh, rods, contacts]) if (mesh) mesh.instanceMatrix.needsUpdate = true;
        for (const mesh of [woodMesh, lacquerMesh]) {
            if (!mesh) continue;
            mesh.geometry.attributes.aHigh.needsUpdate = true;
            mesh.geometry.attributes.aPick.needsUpdate = true;
            mesh.geometry.attributes.aFresh.needsUpdate = true;
            mesh.geometry.attributes.aSeed.needsUpdate = mesh.geometry.attributes.aRank.needsUpdate = !mesh.userData.sent;
            mesh.userData.sent = true;
        }
    }

    /* Camera. The projection is worked out here as well, because labels,
       picking and framing all need it. */
    const view = { yaw: new Glide(VIEWS.angled.yaw) };
    let frame = null;
    let face = 0;

    /** Face on, the year before steps to the left and the forecast to the right. */
    const finX = (col, rank) => {
        const fromFront = model.ranks.length - 1 - rank;
        return layout.x(col) + (fromFront === 0 ? layout.aside : fromFront === 1 ? -layout.aside : 0) * face;
    };

    const project = (x, y, z) => [
        frame.cx + (x * frame.cos + -z * frame.sin) * frame.scale,
        frame.cy - (-x * frame.sin * frame.sinP + y * frame.cosP - z * frame.cos * frame.sinP) * frame.scale,
    ];

    /** The room a forecast fin may need, so that a new horizon fits without moving the camera. */
    function roomFor(col, spare) {
        const last = model.byPlace.get(`${model.ranks.length - 2}:${Math.min(col, YEAR - 1)}`);
        const now = model.byPlace.get(`${model.ranks.length - 1}:${col}`);
        return Math.max((last?.value ?? 0) * spare, now?.upper ?? now?.value ?? 0) / model.top;
    }

    function bounds(yaw, tall, gap) {
        const pitch = PITCH * (1 - faceAt(yaw));
        const cos = Math.cos(yaw), sin = Math.sin(yaw), cosP = Math.cos(pitch), sinP = Math.sin(pitch);
        const spare = mix(1.24, 1.08, faceAt(yaw));
        const out = [Infinity, -Infinity, Infinity, -Infinity];
        const half = (model.ranks.length - 1) / 2;
        const add = (col, high, rank) => {
            const x = col - (model.cols - 1) / 2, z = (rank - half) * gap;
            const h = x * cos - z * sin, v = -x * sin * sinP + high * tall * cosP - z * cos * sinP;
            out[0] = Math.min(out[0], h); out[1] = Math.max(out[1], h);
            out[2] = Math.min(out[2], v); out[3] = Math.max(out[3], v);
        };
        for (const point of model.points) if (point.kind === "actual") { add(point.col, 0, point.rank); add(point.col, point.value / model.top, point.rank); }
        for (let col = 0; col < model.cols; col += 1) { add(col, 0, model.ranks.length - 1); add(col, roomFor(col, spare), model.ranks.length - 1); }
        return out;
    }

    function measure() {
        const width = Math.max(1, stage.clientWidth), height = Math.max(1, stage.clientHeight);
        const small = width < NARROW;
        const margin = small ? { left: 34, right: 58, top: 10, bottom: 34 } : { left: 70, right: 92, top: 22, bottom: 40 };
        // The oldest year is named at the far left: leave room for its label.
        margin.left = Math.max(margin.left, (labels[0]?.width ?? 0) + (small ? 6 : 24));
        margin.right = Math.max(margin.right, ...labels.filter((item) => item.type === "mark").map((item) => item.width + (small ? 6 : 24)));
        // Height and spacing in fin widths, chosen so that the angled view
        // fills the stage at any shape. One value for every fin.
        let tall = 10, gap = 4;
        const spread = small ? 0.2 : 0.25;
        for (let i = 0; i < 12; i += 1) {
            const [l, r, b, t] = bounds(VIEWS.angled.yaw, tall, gap);
            const scale = (width - margin.left - margin.right) / (r - l);
            const spare = (height - margin.top - margin.bottom) / scale - (t - b);
            tall = Math.max(4, tall + spare * 0.5);
            gap = Math.max(1.8, tall * spread / Math.sin(PITCH));
        }
        const rows = model.ranks.length;
        // Face on has room for taller fins, below the readout. Still one scale for every fin.
        const names = labels.filter((item) => item.type === "name");
        const faceMargin = small
            ? { ...margin, left: 8, top: 34 }
            : { ...margin, left: Math.max(margin.left, ...names.map((item) => item.width + 32)), top: 116 };
        const [l, r, , t] = bounds(0, 1, gap);
        const tallFace = (height - faceMargin.top - faceMargin.bottom) / (t * (width - faceMargin.left - faceMargin.right) / (r - l));
        layout = {
            width, height, margin, faceMargin, small, tall, gap, tallAngled: tall, tallFace,
            slim: small ? [0.62, 1.3] : [0.5, 1.45],
            // Face on: bar width, and how far each of a pair stands from the middle.
            // Phones get a wider gap, so that two bars never touch.
            slimFace: small ? 0.35 : 0.37, aside: small ? 0.235 : 0.21,
            // Face on, a phone's bars are two pixels wide: a hairline mark leaves their tops in sight.
            rod: small ? 0.17 : 0.1, rodFace: small ? 0.11 : 0.1,
            x: (col) => col - (model.cols - 1) / 2,
            z: (rank) => (rank - (rows - 1) / 2) * gap,
        };
        uniforms.uRanks.value = rows;
        uniforms.uCols.value = model.cols;
        uniforms.uMarks.value = [0, 1, 2, 3].map((i) => (model.marks[i] ? model.marks[i].value / model.top : -1));
        sizeRenderer();

        const depth = (rows - 1) * gap / 2 + 4;
        floor.scale.set(model.cols * 1.25, 1, depth * 3);
    }

    function aimCamera() {
        const yaw = view.yaw.value, pitch = PITCH * (1 - face);
        const [l, r, b, t] = bounds(yaw, layout.tall, layout.gap);
        const { width, height } = layout;
        const margin = {};
        for (const side of ["left", "right", "top", "bottom"]) margin[side] = mix(layout.margin[side], layout.faceMargin[side], face);
        const scale = Math.min((width - margin.left - margin.right) / (r - l), (height - margin.top - margin.bottom) / (t - b));
        const cx = margin.left + (width - margin.left - margin.right) / 2 - ((l + r) / 2) * scale;
        const cy = height - margin.bottom + b * scale;
        frame = { cos: Math.cos(yaw), sin: Math.sin(yaw), cosP: Math.cos(pitch), sinP: Math.sin(pitch), scale, cx, cy };
        camera.left = -cx / scale; camera.right = (width - cx) / scale;
        camera.top = cy / scale; camera.bottom = -(height - cy) / scale;
        camera.position.set(frame.sin * frame.cosP, frame.sinP, frame.cos * frame.cosP).multiplyScalar(300);
        camera.lookAt(0, 0, 0);
        uniforms.uEye.value.copy(camera.position).normalize();
        camera.updateProjectionMatrix();
        contactMaterial.opacity = 0.7 * (1 - face);
        floorMaterial.opacity = 0.5 * (1 - face);
    }

    function aimLight() {
        const azimuth = lightAngle.azimuth.value * RAD, up = lightAngle.height.value * RAD;
        uniforms.uLight.value.set(Math.sin(azimuth) * Math.cos(up), Math.sin(up), Math.cos(azimuth) * Math.cos(up));
    }

    /* Labels and the pin over the chosen fin */
    const layer = labelLayer(stage);
    let labels = [];
    const rules = el("div", "ls-rules");
    rules.setAttribute("aria-hidden", "true");
    const pin = el("span", "ls-pin");
    pin.hidden = true;
    const pinArt = svgEl("svg", { width: 14, height: 10, viewBox: "0 0 14 10", "aria-hidden": "true" });
    pinArt.append(svgEl("path", { d: "M1 1h12L7 9z", fill: ink, stroke: wall, "stroke-width": 1.5, "stroke-linejoin": "round" }));
    pin.append(pinArt);
    let picked = null;

    function buildLabels() {
        const last = model.ranks.length - 1;
        const small = stage.clientWidth < NARROW;
        const ranged = model.points.some((point) => isNumber(point.lower) && isNumber(point.upper));
        // Height marks are named at the right-hand end of the front rank that reaches it.
        const endRank = model.byPlace.has(`${last}:${model.cols - 1}`) ? last : Math.max(0, last - 1);
        labels = layer.reset([
            ...model.ranks.map((rank, index) => ({ text: rank.label, type: "rank", rank: index, className: rank.kind === "forecast" ? "ls-wood" : "" })),
            ...model.ranks.slice(-2).map((rank) => ({ text: rank.label, type: "name", wood: rank.kind === "forecast", className: rank.kind === "forecast" ? "ls-name ls-wood" : "ls-name", more: small && rank.kind === "actual" ? ", a year earlier" : "" })),
            ...(small && ranged ? [{ text: "Forecast range", type: "name", className: "ls-name ls-rod" }] : []),
            ...monthStarts(model).map(({ col, label }) => ({ text: label, type: "month", col, className: "ls-soft" })),
            ...model.marks.map((mark) => ({ text: mark.label, type: "mark", high: mark.value / model.top, rank: endRank })),
        ]);
        rules.replaceChildren(...[0, ...model.marks.map((mark) => mark.value / model.top)].map((high) => {
            const rule = el("i", high ? "" : "ls-base");
            rule.dataset.high = high;
            return rule;
        }));
    }

    function placeLabels() {
        const place = (item, x, y) => { item.node.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`; };
        const last = model.ranks.length - 1;
        const every = monthStep(12, frame.cos * frame.scale);
        let month = 0;
        const named = face >= 0.5;
        rules.style.opacity = face.toFixed(3);
        const [ruleFrom] = project(layout.x(0) - 0.6, 0, 0);
        const [ruleTo] = project(layout.x(model.cols - 1) + 0.6, 0, 0);
        for (const rule of rules.children) {
            const [, y] = project(0, rule.dataset.high * layout.tall, 0);
            rule.style.width = `${(ruleTo - ruleFrom).toFixed(1)}px`;
            rule.style.transform = `translate(${ruleFrom.toFixed(1)}px, ${y.toFixed(1)}px)`;
        }
        let nameLeft = 14;
        for (const item of labels) {
            if (item.type === "name") {
                item.node.hidden = !named;
                if (layout.small) { place(item, nameLeft, 0); nameLeft += item.width + 32; } else {
                    const [x, y] = project(layout.x(0) - 0.6, 0, 0);
                    place(item, x - item.width - 6, y - (item.wood ? 20 : 44));
                }
            } else if (item.type === "rank") {
                item.node.hidden = named;
                const [x, y] = project(layout.x(0) - 0.6, 0, layout.z(item.rank));
                place(item, Math.max(0, x - item.width - 8), y - 14);
            } else if (item.type === "month") {
                const [x, y] = project(layout.x(item.col), 0, layout.z(last) + 1);
                item.node.hidden = month % every !== 0 || x - 4 + item.width > layout.width;
                month += 1;
                place(item, x - 4, y + 6);
            } else {
                const [x, y] = project(layout.x(model.cols - 1) + 0.6, item.high * layout.tall, layout.z(item.rank));
                place(item, Math.min(layout.width - item.width, x + (layout.small ? 5 : 12)), y - 10);
            }
        }
        if (picked) {
            const fin = fins.find((one) => one.place === placeKey(picked));
            const high = picked.value / model.top * layout.tall;
            const rod = fin?.wood && isNumber(picked.upper) ? (picked.upper - picked.value) / model.top * layout.tall : 0;
            const [x, y] = project(finX(picked.col, picked.rank), high + rod, layout.z(picked.rank));
            pin.style.transform = `translate(${(x - 7).toFixed(1)}px, ${(y - 15).toFixed(1)}px)`;
        }
        pin.hidden = !picked;
    }

    /* Drawing, only when something changed */
    let request = 0;
    let onScreen = true;
    let stale = { fins: true, camera: true, light: true };
    let opening = false;
    let frames = 0;

    function ask(what = {}) {
        Object.assign(stale, what);
        if (!request && onScreen) request = requestAnimationFrame(tick);
    }

    function tick(stamp) {
        request = 0;
        const now = Math.max(stamp, 0);
        let moving = false;
        let changed = false;
        const run = (glide) => {
            if (!glide.time) return false;
            const more = glide.step(now);
            moving ||= more;
            return true;
        };
        for (const fin of fins) for (const glide of [fin.high, fin.up, fin.down]) if (run(glide)) changed = true;
        for (const fin of fins) if ([run(fin.pick), run(fin.fresh)].some(Boolean)) stale.fins = true;
        if (changed) stale.fins = stale.light = true;
        if (run(view.yaw)) stale.camera = true;
        if ([run(lightAngle.azimuth), run(lightAngle.height)].some(Boolean)) stale.light = true;
        rankLight.forEach((glide, index) => { run(glide); uniforms.uRank.value[index] = glide.value; });
        rankPass.forEach((glide, index) => { run(glide); uniforms.uPass.value[index] = glide.value; });
        draw();
        if (moving) ask(); else opening = false;
    }

    /** Everything that follows from the angle, before the fins and camera are written. */
    function shape() {
        const now = faceAt(view.yaw.value);
        if (now !== face) stale.fins = stale.light = true;
        face = now;
        layout.tall = mix(layout.tallAngled, layout.tallFace, face);
        uniforms.uTall.value = layout.tall;
        uniforms.uFace.value = face;
        uniforms.uSlim.value.set(mix(layout.slim[0], layout.slimFace, face), layout.slim[1]);
    }

    function draw() {
        shape();
        if (stale.fins) writeFins();
        if (stale.camera) aimCamera();
        if (stale.light) aimLight();
        if (stale.camera || stale.fins) { placeLabels(); if (!live) drawPoster(); }
        stale = {};
        if (live) render();
    }
    function render() {
        renderer.render(scene, camera);
        frames += 1;
    }

    /* Until WebGL is warm, the same bars in the same places as plain shapes. */
    const poster = svgEl("svg", { class: "ls-poster", "aria-hidden": "true" });
    function drawPoster() {
        const [slim, deep] = uniforms.uSlim.value.toArray();
        const near = deep / 2, side = slim / 2;
        const parts = [];
        for (let rank = 0; rank < model.ranks.length; rank += 1) {
            const older = Math.max(0, model.ranks.length - 2 - rank);
            const shapes = { side: "", front: "", top: "" };
            for (const fin of fins) {
                if (fin.rank !== rank || fin.high.value <= 0) continue;
                const x = finX(fin.col, rank), z = layout.z(rank), high = fin.high.value * layout.tall;
                const shape = (...corners) => `M${corners.map(([a, b, c]) => project(x + a, b, z + c).map((n) => n.toFixed(1)).join(" ")).join("L")}Z`;
                shapes.front += shape([-side, 0, near], [side, 0, near], [side, high, near], [-side, high, near]);
                if (face === 1) continue;
                shapes.side += shape([-side, 0, -near], [-side, 0, near], [-side, high, near], [-side, high, -near]);
                shapes.top += shape([-side, high, -near], [side, high, -near], [side, high, near], [-side, high, near]);
            }
            const kind = model.ranks[rank].kind === "forecast" ? "ls-p-wood" : "ls-p-past";
            const lit = Math.round(100 * uniforms.uRank.value[rank]);
            const row = svgEl("g", { class: kind, opacity: older ? 1 - face : 1, style: `--ls-lit:${lit}%${kind === "ls-p-past" ? `;--ls-tone:var(--ls-year-${Math.min(3, older)})` : ""}` });
            // The shade towards the floor, as on the real bars. It runs square to
            // the foot of the rank, so every bar is shaded alike.
            const [ax, ay] = project(layout.x(0), 0, layout.z(rank));
            const [bx, by] = project(layout.x(model.cols - 1), 0, layout.z(rank));
            const slope = Math.atan2(by - ay, bx - ax);
            const rise = layout.tall * frame.cosP * frame.scale * Math.cos(slope) * (kind === "ls-p-wood" ? 0.7 : 0.5);
            const run = { x1: ax + rise * Math.sin(slope), y1: ay - rise * Math.cos(slope), x2: ax, y2: ay };
            for (const name of ["front", "side"]) {
                const shade = svgEl("linearGradient", { id: `ls-shade-${rank}-${name}`, class: `ls-p-${name}`, gradientUnits: "userSpaceOnUse", ...run });
                shade.append(svgEl("stop", { offset: 0 }), svgEl("stop", { offset: 1, class: "ls-p-foot" }));
                row.append(shade);
            }
            for (const [name, d] of Object.entries(shapes)) if (d) row.append(svgEl("path", { class: `ls-p-${name}`, d, ...(name === "top" ? {} : { fill: `url(#ls-shade-${rank}-${name})` }) }));
            parts.push(row);
        }
        poster.setAttribute("viewBox", `0 0 ${layout.width} ${layout.height}`);
        poster.replaceChildren(...parts);
    }

    /* Opening: light runs along each rank from the back, then the forecast rises. Once per visit. */
    const still = () => reduced.matches || options.still === true;
    function hasOpened() {
        if (options.replayOpening) return false;
        try { return openedHere || sessionStorage.getItem(OPENED) === "1"; } catch { return openedHere; }
    }
    /** History standing in low light, no forecast yet. */
    function beforeOpening() {
        lightAngle.azimuth.set(-96);
        lightAngle.height.set(8);
        rankLight.forEach((glide, index) => {
            glide.set(index >= model.ranks.length - 1 ? 1 : 0.62);
            uniforms.uRank.value[index] = glide.value;
        });
        rankPass.forEach((glide, index) => { glide.set(0); uniforms.uPass.value[index] = 0; });
        for (const fin of fins) if (fin.wood) for (const glide of [fin.high, fin.up, fin.down]) glide.set(0);
    }
    function markOpened() {
        openedHere = true;
        try { sessionStorage.setItem(OPENED, "1"); } catch { /* Private mode: the variable is enough. */ }
    }
    function skipOpening() {
        markOpened();
        lightAngle.azimuth.set(LIGHT.azimuth);
        lightAngle.height.set(LIGHT.height);
        rankLight.forEach((glide, index) => { glide.set(1); uniforms.uRank.value[index] = 1; });
        rankPass.forEach((glide, index) => { glide.set(1); uniforms.uPass.value[index] = 1; });
        for (const fin of fins) fin.fresh.set(0);
        aim(performance.now(), () => [0, 0]);
        ask({ fins: true, camera: true, light: true });
    }
    function open() {
        markOpened();
        opening = true;
        const now = performance.now();
        beforeOpening();
        lightAngle.azimuth.go(LIGHT.azimuth, now, 1300, 0, turn);
        lightAngle.height.go(LIGHT.height, now, 1300, 0, turn);
        rankLight.forEach((glide, index) => glide.go(1, now, 760, index * 180));
        rankPass.forEach((glide, index) => glide.go(1, now, 760, index * 180, turn));
        aim(now, (order, count, fin) => {
            const delay = 1200 + order * (count > 1 ? Math.min(24, 600 / (count - 1)) : 0);
            fin.fresh.set(1);
            fin.fresh.go(0, now, 600, delay, turn);
            return [480, delay, 240, delay + 360];
        });
        ask({ fins: true, light: true, camera: true });
    }

    /* Start */
    stage.prepend(rules, poster);
    stage.append(pin);
    const undo = [];
    const on = (target, type, handler) => { target.addEventListener(type, handler); undo.push(() => target.removeEventListener(type, handler)); };
    let seen = null;
    let gone = false;
    let waiting = false;
    let ready = null;
    try {
        buildFins();
        buildLabels();
        measure();
        aim(0, () => [0, 0]);
        waiting = !still() && !hasOpened();
        if (waiting) beforeOpening();
        draw();
        ready = warmUp();
    } catch (error) {
        destroy();
        throw error;
    }

    /** Lets the browser paint and answer input. A hidden tab paints nothing, so it only waits briefly. */
    function breathe() {
        return new Promise((done) => {
            const next = () => { clearTimeout(limit); setTimeout(done, 0); };
            const limit = setTimeout(done, 100);
            requestAnimationFrame(next);
        });
    }

    /**
     * Starts WebGL in steps, so that no single one holds up the page for long:
     * context, shaders (compiled in the background where the
     * browser can), then one frame nobody sees, which uploads everything.
     * Only after that is the scene ready, and only then may the opening start.
     */
    async function warmUp() {
        let limit = 0;
        const late = setTimeout(() => { if (waiting) { waiting = false; skipOpening(); } }, OPENING_BY);
        const steps = [
            wakeGraphics,
            makeRenderer,
            () => renderer.compileAsync(scene, camera),
            render,
        ];
        try {
            const tooLong = new Promise((_, fail) => { limit = setTimeout(() => fail(new Error("WebGL took too long to start")), READY_BY); });
            for (const step of steps) {
                await breathe();
                if (gone) return;
                await Promise.race([step(), tooLong]);
                if (gone) return;
            }
        } finally {
            clearTimeout(late);
            clearTimeout(limit);
        }
        const gl = renderer.getContext();
        if (gl.isContextLost()) throw new Error("WebGL context lost");
        if (renderer.info.programs?.some(({ program }) => !gl.getProgramParameter(program, gl.LINK_STATUS))) throw new Error("A shader did not compile");

        await breathe();
        if (gone) return;
        const from = performance.now();
        render();
        gl.finish();
        if (waiting && performance.now() - from > SLOW_FRAME) { waiting = false; skipOpening(); }
        live = true;
        poster.replaceWith(canvas);
        Object.assign(stale, { fins: true, camera: true, light: true });
        draw();
        seen = new IntersectionObserver((entries) => {
            const now = entries.at(-1);
            onScreen = now.isIntersecting;
            if (!onScreen) { cancelAnimationFrame(request); request = 0; return; }
            if (!waiting) ask();
            else if (now.intersectionRatio >= 0.25) { waiting = false; open(); }
        }, { threshold: [0, 0.25] });
        seen.observe(stage);
    }

    on(canvas, "webglcontextlost", (event) => { event.preventDefault(); queueMicrotask(() => onLost("The graphics context was lost.")); });
    on(reduced, "change", () => {
        if (!reduced.matches) return;
        if (waiting) { waiting = false; skipOpening(); } else hurry(0);
    });
    // A web font that arrives late changes the width of the labels.
    if (document.fonts) on(document.fonts, "loadingdone", () => { buildLabels(); measure(); ask({ fins: true, camera: true, light: true }); });
    on(document, "visibilitychange", () => { if (!document.hidden) ask(); });

    function hurry(time = 200) {
        if (!opening) return;
        opening = false;
        const now = performance.now();
        for (const glide of [lightAngle.azimuth, lightAngle.height, ...rankLight, ...rankPass, ...fins.flatMap((fin) => [fin.high, fin.up, fin.down, fin.fresh])]) {
            if (time) glide.hurry(now, time); else glide.set(glide.to);
        }
        ask({ fins: true, light: true });
    }

    function destroy() {
        gone = true;
        cancelAnimationFrame(request);
        request = 0;
        onScreen = false;
        seen?.disconnect();
        undo.forEach((off) => off());
        layer.clear();
        pin.remove();
        rules.remove();
        dropFins();
        made.forEach((thing) => thing.dispose());
        floor.dispose();
        scene.clear();
        poster.remove();
        canvas.remove();
        if (!renderer) return;
        const lost = renderer.getContext().isContextLost();
        renderer.dispose();
        if (!lost) renderer.forceContextLoss();
    }

    const painter = {
        ready,
        update(next, same) {
            model = next;
            const now = performance.now();
            if (!same) {
                // The calendar itself moved on, so every fin has a new place.
                buildFins();
                buildLabels();
                measure();
                aim(now, () => [0, 0]);
            } else {
                uniforms.uMarks.value = [0, 1, 2, 3].map((i) => (model.marks[i] ? model.marks[i].value / model.top : -1));
                aim(now, (order, count) => (still() ? [0, 0] : [230, order * (count > 1 ? Math.min(12, 120 / (count - 1)) : 0)]));
                buildLabels();
            }
            ask({ fins: true, camera: true, light: true });
        },
        select(point, atOnce) {
            picked = point ?? null;
            const now = performance.now();
            for (const fin of fins) {
                const goal = !point || fin.col !== point.col ? 0 : fin.rank === point.rank ? 0.35 : 0.06;
                fin.pick.go(goal, now, atOnce || still() ? 0 : goal ? 100 : 160);
            }
            ask({ fins: true });
        },
        yaw: () => view.yaw.value,
        yawTarget: () => view.yaw.to,
        turnTo(yaw, glide) {
            const goal = Math.min(YAW_MAX, Math.max(YAW_MIN, yaw));
            if (glide && !still()) view.yaw.go(goal, performance.now(), 600, 0, turn); else view.yaw.set(goal);
            ask({ camera: true });
        },
        /** The view never rests half way: a drag let go there finishes to the nearer side. */
        settle() {
            const yaw = view.yaw.value;
            if (yaw <= FACE_FROM || yaw === 0) return;
            const goal = isFace(yaw) ? 0 : FACE_FROM;
            if (still()) view.yaw.set(goal); else view.yaw.go(goal, performance.now(), 300);
            ask({ camera: true });
        },
        hurry: () => hurry(),
        resize() {
            if (stage.clientWidth === layout.width && stage.clientHeight === layout.height) return;
            if ((stage.clientWidth < NARROW) !== layout.small) buildLabels();
            measure();
            // Draw at once: a resized canvas is blank until the next draw.
            Object.assign(stale, { fins: true, camera: true, light: true });
            draw();
        },
        /** Front to back: the first fin under the pointer wins. */
        pick(px, py) {
            if (isFace(view.yaw.to)) {
                const [x0, base] = project(layout.x(0), 0, 0);
                const at = (px - x0) / (frame.cos * frame.scale);
                const col = Math.round(at), last = model.ranks.length - 1;
                if (py > base + 6 || py < layout.faceMargin.top - 16) return undefined;
                const pair = [model.byPlace.get(`${last - 1}:${col}`), model.byPlace.get(`${last}:${col}`)];
                return at < col ? pair[0] ?? pair[1] : pair[1] ?? pair[0];
            }
            let nearest = null;
            for (let rank = model.ranks.length - 1; rank >= 0; rank -= 1) {
                const z = layout.z(rank);
                const [x0] = project(layout.x(0), 0, z);
                const step = frame.cos * frame.scale;
                const col = Math.round((px - x0) / step);
                const point = model.byPlace.get(`${rank}:${col}`);
                if (!point) continue;
                const [, base] = project(layout.x(col), 0, z);
                const [, top] = project(layout.x(col), point.value / model.top * layout.tall, z);
                const rod = isNumber(point.upper) ? (point.upper - point.value) / model.top * layout.tall * frame.cosP * frame.scale : 0;
                if (py <= base + 6 && py >= top - rod - 4) return point;
                if (py < top && py > top - 26) nearest = point;
            }
            return nearest ?? undefined;
        },
        destroy,
    };
    if (options.probe) {
        options.probe.read = () => ({
            frames, yaw: view.yaw.value, face, layout: { ...layout, x: undefined, z: undefined }, frame, top: model.top,
            live, calls: renderer?.info.render.calls, triangles: renderer?.info.render.triangles, memory: { ...renderer?.info.memory },
            busy: request !== 0,
            fins: fins.map((fin) => {
                const point = model.byPlace.get(fin.place);
                const [x, base] = project(finX(fin.col, fin.rank), 0, layout.z(fin.rank));
                const [, top] = project(finX(fin.col, fin.rank), fin.high.value * layout.tall, layout.z(fin.rank));
                return { place: fin.place, week: point?.key, value: point?.value ?? 0, x, base, top, moving: fin.high.time > 0 };
            }),
        });
    }
    return painter;
}

/* ---------- Scene parts ---------- */

/** An upright fin, 1 by 1 in plan, with eased edges. `aFall` keeps the bevel the same size at any height. */
function finGeometry(THREE) {
    const bevel = 0.1;
    const ring = [];
    const corner = 0.13, steps = 3;
    for (const [sx, sz, from] of [[1, 1, 0], [-1, 1, 90], [-1, -1, 180], [1, -1, 270]]) {
        for (let i = 0; i <= steps; i += 1) {
            const angle = (from + 90 * i / steps) * RAD;
            ring.push({ sx: sx * 0.5, sz: sz * 0.5, nx: Math.cos(angle), nz: Math.sin(angle) });
        }
    }
    const position = [], normal = [], fall = [], round = [], index = [];
    const layers = [
        { up: 0, fall: 0, inset: 0, tilt: 0 },
        { up: 1, fall: -bevel, inset: 0, tilt: 0 },
        { up: 1, fall: -bevel * 0.3, inset: 0.3, tilt: 45 },
        { up: 1, fall: 0, inset: 1, tilt: 90 },
    ];
    const count = ring.length;
    layers.forEach((level, row) => {
        ring.forEach((spot) => {
            const tilt = level.tilt * RAD;
            position.push(spot.sx, level.up, spot.sz);
            normal.push(spot.nx * Math.cos(tilt), Math.sin(tilt), spot.nz * Math.cos(tilt));
            fall.push(level.fall);
            // How far the corner is drawn in from the full rectangle, in fin widths.
            round.push(corner * (spot.nx - Math.sign(spot.sx)) - level.inset * bevel * spot.nx, corner * (spot.nz - Math.sign(spot.sz)) - level.inset * bevel * spot.nz);
        });
        if (!row) return;
        for (let i = 0; i < count; i += 1) {
            const a = (row - 1) * count + i, b = (row - 1) * count + (i + 1) % count;
            index.push(a, a + count, b, b, a + count, b + count);
        }
    });
    const lid = position.length / 3;
    position.push(0, 1, 0); normal.push(0, 1, 0); fall.push(0); round.push(0, 0);
    for (let i = 0; i < count; i += 1) index.push(lid, (layers.length - 1) * count + (i + 1) % count, (layers.length - 1) * count + i);

    const shape = new THREE.BufferGeometry();
    shape.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
    shape.setAttribute("normal", new THREE.Float32BufferAttribute(normal, 3));
    shape.setAttribute("aFall", new THREE.Float32BufferAttribute(fall, 1));
    shape.setAttribute("aRound", new THREE.Float32BufferAttribute(round, 2));
    shape.setIndex(index);
    return shape;
}

/* The top of a fin is exactly aHigh * uTall: the bevel is cut into it, never added. */
const FIN_VERTEX = /* glsl */`
attribute float aHigh, aPick, aSeed, aRank, aFall, aFresh;
attribute vec2 aRound;
uniform float uTall;
uniform vec2 uSlim;
uniform float uRank[8], uPass[8];
uniform float uRanks, uCols;
uniform vec3 uYears[4];
uniform bool uWood;
varying vec3 vFin, vTone, vBend;
varying vec4 vInfo;
varying vec2 vPart;
varying float vAir;
varying vec2 vShow;
void main() {
    float finTall = aHigh * uTall;
    float finHere = step(0.0005, aHigh);
    vFin = vec3(
        position.x * uSlim.x + aRound.x,
        position.y * finTall + aFall * min(1.0, finTall * 4.0),
        position.z * uSlim.y + aRound.y) * finHere;
    // The faces are very slightly hollow, as if ground by hand: this bends
    // the reflection along the fin. It changes light only, never shape.
    float tilt = fract(aSeed * 7.31) - 0.5;
    float bend = (position.y - 0.35 + tilt * 0.12) * (uWood ? 0.06 : 0.5);
    vBend = normalize(normal + vec3(tilt * 0.05, bend, 0.0) * (1.0 - abs(normal.y)));
    int rank = int(aRank + 0.5);
    // Opening: a crest of light runs along the rank, and what it has passed stays lit.
    float ahead = instanceMatrix[3].x / uCols + 0.5 - mix(-0.25, 1.25, uPass[rank]);
    float dim = uRank[rank] * mix(1.0, 0.72, smoothstep(-0.12, 0.12, ahead) * step(uPass[rank], 0.9999));
    // Brightness is given as the eye sees it; the shader works in linear light.
    vInfo = vec4(aHigh, aPick, aSeed, pow(dim, 2.2));
    vShow = vec2(uWood ? 0.0 : exp(-ahead * ahead / 0.008) * step(uPass[rank], 0.9999), aFresh);
    vAir = max(0.0, uRanks - 2.0 - aRank);
    vTone = uYears[int(clamp(vAir + 0.5, 0.0, 3.0))];
    // Which part of a fin this is: x is 1 on the sides, y is 1 in the reflection.
    vPart = vec2(abs(normal.x), step(modelMatrix[1][1], 0.0));
    gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(vFin, 1.0);
}`;

const FIN_FRAGMENT = /* glsl */`
uniform float uTall, uFace, uFocus;
uniform vec2 uSlim;
uniform float uMarks[4];
uniform vec3 uInk, uIce, uEye, uLight;
uniform bool uWood;
varying vec3 vFin, vTone, vBend;
varying vec4 vInfo;
varying vec2 vPart;
varying float vAir;
varying vec2 vShow;

float band(float at, float centre, float width) { float d = (at - centre) / width; return exp(-d * d); }

/** A black studio: two wide soft boxes ahead, a strip behind and above, and the key light. */
vec3 studio(vec3 ray) {
    vec3 light = mix(vec3(0.02, 0.023, 0.03), vec3(0.13, 0.14, 0.155), smoothstep(-0.35, 0.75, ray.y));
    light += smoothstep(0.1, 0.75, ray.z) * (1.55 * band(ray.y, 0.19, 0.3) + 0.6 * band(ray.y, -0.36, 0.22));
    light += smoothstep(0.1, 0.75, -ray.z) * 1.7 * band(ray.y, 0.4, 0.3);
    return light + 0.9 * pow(max(dot(ray, uLight), 0.0), 10.0);
}

void main() {
    vec3 face = normalize(vBend);
    vec3 seen = studio(reflect(-uEye, face));
    float finTop = vInfo.x * uTall;
    vec3 color;
    if (uWood) {
        // Crystal: deep at the foot, clear towards its own top, dark through the side.
        float lift = clamp(vFin.y / max(finTop, 0.001), 0.0, 1.0);
        color = uIce * (1.2 * max(dot(face, uLight), 0.0) + 0.09) + 0.03 * seen;
        color *= mix(vec3(0.04, 0.14, 0.26), vec3(1.0), smoothstep(-0.12, 0.95, lift)) * mix(1.0, 0.62, vPart.x);
    } else {
        // Silver never leaves the tone of its year by much, whatever it reflects.
        float lift = clamp(vFin.y / uTall, 0.0, 1.0);
        color = 1.45 * vTone * (1.0 - exp(-seen));
        color *= mix(0.42, 1.0, smoothstep(0.0, 0.5, lift)) * mix(1.0, 0.55, vPart.x);
    }
    // Height marks are cut into the front face.
    float line = 0.0, edge = fwidth(vFin.y);
    for (int i = 0; i < 4; i++) {
        if (uMarks[i] > 0.0 && vInfo.x > uMarks[i] && vFin.z > uSlim.y * 0.5 - 0.06) line = max(line, 1.0 - smoothstep(0.0, edge, abs(vFin.y - uMarks[i] * uTall) - edge * 0.4));
    }
    color *= 1.0 - line * (uWood ? 0.64 : 0.76);
    // The ground edges catch a little more light than the faces.
    float edgeAt = smoothstep(0.7, 0.95, abs(vFin.x) / (uSlim.x * 0.5)) * step(uSlim.y * 0.4, vFin.z);
    float rimAt = 1.0 - smoothstep(0.0, uTall * 0.045, finTop - vFin.y);
    color *= vInfo.w * (1.0 + 0.35 * edgeAt);
    color = mix(color, uInk, rimAt * (uWood ? 0.3 : 0.12) * (1.0 - 0.8 * vPart.x) * (1.0 - vAir * 0.3) * vInfo.w);
    // Opening: silver flashes as the crest passes; the forecast arrives white and cools to blue.
    color += (color * 1.6 + vTone * 0.22) * vShow.x * mix(1.0, 0.4, vPart.x);
    if (uWood) color = mix(color, uInk * mix(1.0, 0.45, vPart.x), vShow.y * 0.85 * smoothstep(0.0, 1.0, vFin.y / max(finTop, 0.001)));
    // The chosen fin is lit and the others step back, the same week in other years less so.
    float chosen = smoothstep(0.06, 0.35, vInfo.y);
    color *= 1.0 - 0.58 * uFocus * (1.0 - smoothstep(0.0, 0.06, vInfo.y) * 0.75);
    color = mix(color, (uWood ? mix(uIce, uInk, 0.55) : uInk) * mix(1.0, 0.5, vPart.x), chosen * 0.88);
    gl_FragColor = vec4(color, 1.0);
    #include <colorspace_fragment>
    // The canvas holds premultiplied colour, so scaling all four channels is a true
    // fade: older years on the way to face on, and the reflection with depth.
    if (vAir > 0.01) gl_FragColor *= 1.0 - smoothstep(0.0, 0.85, uFace);
    float sink = 1.0 - smoothstep(0.0, 0.34, vFin.y / uTall);
    if (vPart.y > 0.5) gl_FragColor *= 0.3 * sink * sink * (1.0 - uFace);
}`;

function contactTexture(THREE) {
    const size = 64;
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = size;
    const paint = canvas.getContext("2d");
    const fade = paint.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
    for (let i = 0; i <= 8; i += 1) {
        const tone = Math.round(255 * (1 - i / 8) ** 2);
        fade.addColorStop(i / 8, `rgb(${tone},${tone},${tone})`);
    }
    paint.fillStyle = fade;
    paint.fillRect(0, 0, size, size);
    return new THREE.CanvasTexture(canvas);
}

/* ---------- Flat rows, without WebGL ---------- */

function flatPainter({ stage }, firstModel) {
    let model = firstModel;
    let picked = null;
    let place = null;
    const art = svgEl("svg", { "aria-hidden": "true" });
    stage.prepend(art);
    const layer = labelLayer(stage);

    function draw() {
        const width = Math.max(1, stage.clientWidth), height = Math.max(1, stage.clientHeight);
        const small = width < 640;
        const left = small ? 62 : 84, right = small ? 4 : 92, bottom = 26, gap = small ? 8 : 12;
        const rows = model.ranks.length;
        const row = (height - bottom - 4) / rows;
        const step = (width - left - right) / model.cols;
        const top = Math.max(model.top, ...model.points.map((point) => point.upper ?? point.value));
        const tall = (value) => value / top * (row - gap);
        const base = (rank) => 4 + row * (rank + 1);
        place = { left, step, row, base };
        const parts = [];
        const add = (tag, attributes) => parts.push(svgEl(tag, attributes));
        for (let rank = 0; rank < rows; rank += 1) {
            for (const mark of model.marks) {
                const y = base(rank) - tall(mark.value);
                add("line", { x1: left, x2: width - right, y1: y, y2: y, style: "stroke:var(--ls-rule)" });
            }
            add("line", { x1: left, x2: width - right, y1: base(rank), y2: base(rank), style: "stroke:var(--ls-outline)", "stroke-width": 1.5 });
        }
        for (const point of model.points) {
            const x = left + step * point.col, y = base(point.rank), high = tall(point.value);
            const wood = point.kind === "forecast";
            const strong = picked && picked.key === point.key;
            const fin = { x: x + step * 0.17, y: y - high, width: step * 0.66, height: high, style: `fill:var(${wood ? "--ls-forecast" : strong ? "--ls-ink" : `--ls-year-${Math.min(3, rows - 2 - point.rank)}`})` };
            fin["data-week"] = point.key;
            if (picked && !strong) fin.opacity = picked.col === point.col ? 0.9 : 0.6;
            add("rect", fin);
            if (wood && isNumber(point.lower) && isNumber(point.upper)) {
                const middle = x + step / 2, high2 = y - tall(point.upper), low = y - tall(point.lower), cap = step * 0.16;
                const d = `M${middle} ${high2}V${low}M${middle - cap} ${high2}H${middle + cap}M${middle - cap} ${low}H${middle + cap}`, line = small ? 1 : 1.5;
                add("path", { d, style: "stroke:var(--ls-wall)", "stroke-width": line + 1.2, fill: "none" });
                add("path", { d, style: "stroke:var(--ls-ink)", "stroke-width": line, fill: "none" });
            }
        }
        art.setAttribute("viewBox", `0 0 ${width} ${height}`);
        art.replaceChildren(...parts);

        const front = rows - 1;
        const labels = layer.reset([
            ...model.ranks.map((rank, index) => ({ text: rank.label, x: 0, y: base(index) - 18, className: rank.kind === "forecast" ? "ls-wood" : "" })),
            ...monthStarts(model).map(({ col, label }) => ({ text: label, month: true, x: left + step * col, y: base(front) + 5, className: "ls-soft" })),
            ...(small ? [] : model.marks.map((mark) => ({ text: mark.label, x: width - right + 8, y: base(front) - tall(mark.value) - 10, className: "ls-soft" }))),
        ]);
        const every = monthStep(12, step);
        let month = 0;
        for (const label of labels) {
            label.node.style.transform = `translate(${label.x}px, ${label.y}px)`;
            if (!label.month) continue;
            label.node.hidden = month % every !== 0 || label.x + label.width > width;
            month += 1;
        }
    }
    draw();
    return {
        update(next) { model = next; draw(); },
        select(point) { picked = point ?? null; draw(); },
        hurry() {},
        resize: draw,
        pick(x, y) {
            const rank = Math.min(model.ranks.length - 1, Math.max(0, Math.floor((y - 4) / place.row)));
            return model.byPlace.get(`${rank}:${Math.floor((x - place.left) / place.step)}`);
        },
        destroy() { layer.clear(); art.remove(); },
    };
}

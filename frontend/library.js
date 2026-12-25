/*
 * Loads the chart code, the 3D screen and Three.js, once per page.
 *
 * components.py puts `const SOURCES = {...}` above this file: the text of
 * each vendored module. Every text becomes a module through a Blob URL, which
 * is revoked as soon as it has loaded, so nothing comes from the network.
 * mount.js waits on the promises below, in whichever order the two arrive.
 */
const KEY = Symbol.for("revenue-dashboard.library");

function promiseSlot() {
    const slot = {};
    slot.charts = new Promise((resolve) => { slot.giveCharts = resolve; });
    slot.screen = new Promise((resolve) => { slot.giveScreen = resolve; });
    return slot;
}

async function importText(text) {
    const url = URL.createObjectURL(new Blob([text], { type: "text/javascript" }));
    try {
        return await import(url);
    } finally {
        URL.revokeObjectURL(url);
    }
}

async function loadScreen() {
    const [{ mountScreen }, THREE] = await Promise.all([
        importText(SOURCES.screen),
        importText(SOURCES.loadThree)
            .then(({ loadThree }) => loadThree(SOURCES.threeCore, SOURCES.threeModule))
            .catch((error) => {
                // The screen draws flat rows when it has no THREE.
                console.warn("Three.js could not be loaded.", error);
                return undefined;
            }),
    ]);
    return (root, data) => mountScreen(root, data, { THREE });
}

export default function () {
    const slot = globalThis[KEY] ??= promiseSlot();
    if (slot.started) return;
    slot.started = true;
    calmSliders();
    slot.giveCharts(importText(SOURCES.charts).then(({ mountChart }) => (
        (root, data, kind, onError) => mountChart(root, kind, data, { onError })
    )));
    slot.giveScreen(loadScreen());
}

/**
 * Streamlit's slider jumps to a finger the moment it lands on the track, so a
 * swipe that only means to scroll would change the value. Hold back that first
 * touch: a tap still arrives as a click-like mouse event, a drag starts on the
 * thumb, and a swipe scrolls (touch-action in streamlit.css).
 */
function calmSliders() {
    const hold = (event) => {
        if (event.type === "pointerdown" && event.pointerType !== "touch") return;
        const track = event.target.closest?.('[data-testid="stSlider"] [role="group"] > div');
        if (!track) return;
        const thumb = event.target.closest('div:has(> div > input[type="range"])');
        if (!thumb || !track.contains(thumb)) event.stopPropagation();
    };
    window.addEventListener("pointerdown", hold, { capture: true });
    window.addEventListener("touchstart", hold, { capture: true, passive: true });
}

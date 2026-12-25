/*
 * Puts one chart, or the 3D screen, into its place in the page.
 *
 * Streamlit calls the default export again after every change of data. The
 * first call mounts; later calls pass the new data to the same view, so the
 * opening never replays and the angle and chosen week are kept.
 *
 * A view that cannot be drawn gives way to a message, so an old picture never
 * stands beside new figures. The next change of data tries again.
 */
const KEY = Symbol.for("revenue-dashboard.library");
const LONGEST_WAIT = 20_000;
const mounts = new WeakMap();

function promiseSlot() {
    const slot = {};
    slot.charts = new Promise((resolve) => { slot.giveCharts = resolve; });
    slot.screen = new Promise((resolve) => { slot.giveScreen = resolve; });
    return slot;
}

/** Labels are measured when drawn, so give the font a moment first. */
function fontReady() {
    return Promise.race([
        document.fonts.load('500 14px "Anek Latin"', "₹1").catch(() => undefined),
        new Promise((resolve) => { setTimeout(resolve, 1500); }),
    ]);
}

function fail(mount, error) {
    if (mount.gone) return;
    console.error(`The ${mount.kind} view could not be drawn.`, error);
    const { root, note, view } = mount;
    mount.view = null;
    mount.state = root.dataset.state = "failed";
    try {
        view?.destroy();
    } catch { /* It is taken off the page below in any case. */ }
    root.replaceChildren(note);
    note.textContent = note.dataset.failed;
    note.hidden = false;
}

async function start(mount) {
    const { root, note, kind } = mount;
    const attempt = mount.attempt = (mount.attempt ?? 0) + 1;
    mount.state = "loading";
    // Says so when loading takes too long; a late library still draws.
    const patience = setTimeout(() => {
        fail(mount, new Error("The drawing code did not arrive in time."));
    }, LONGEST_WAIT);
    try {
        const slot = globalThis[KEY] ??= promiseSlot();
        const [open] = await Promise.all([
            kind === "screen" ? slot.screen : slot.charts,
            fontReady(),
        ]);
        clearTimeout(patience);
        if (mount.gone || mount.attempt !== attempt) return;
        const place = document.createElement("div");
        root.replaceChildren(note, place);
        note.hidden = true;
        const drawn = mount.data;
        let problem = null;
        const view = await open(place, drawn, kind, (error) => {
            problem = error;
            if (mount.view) fail(mount, error);
        });
        if (mount.gone) {
            view.destroy();
            return;
        }
        mount.view = view;
        if (problem) throw problem;
        mount.state = root.dataset.state = "ready";
        if (mount.data !== drawn) view.update(mount.data);
    } catch (error) {
        clearTimeout(patience);
        fail(mount, error);
    }
}

export default function ({ data, parentElement }) {
    const root = parentElement.querySelector(".mount");
    let mount = mounts.get(root);

    if (!mount) {
        const note = root.querySelector(".mount-note");
        mount = { root, note, kind: data.kind, data: data.view, view: null, gone: false };
        mounts.set(root, mount);
        start(mount);
    } else {
        mount.data = data.view;
        if (mount.view) {
            try {
                mount.view.update(data.view);
            } catch (error) {
                fail(mount, error);
            }
        } else if (mount.state === "failed") {
            start(mount);
        }
    }

    // Streamlit may also run this after an ordinary rerun, so only a view that
    // has really left the page is destroyed.
    return () => setTimeout(() => {
        if (root.isConnected || mount.gone) return;
        mount.gone = true;
        mounts.delete(root);
        mount.view?.destroy();
    }, 0);
}

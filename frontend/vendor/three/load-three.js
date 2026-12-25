/**
 * Turns the two vendored Three.js files, given as text, into the THREE
 * namespace. No CDN, no build step.
 *
 * three.module.min.js imports "./three.core.min.js", and a Blob URL has no
 * folder for that path to resolve against. So the core becomes a Blob URL
 * first, and its address is written into the module text before that loads.
 *
 * The result is kept on globalThis: one copy per page, however often
 * Streamlit reruns or remounts the component.
 */
const KEY = Symbol.for("lacquered-screen.three");

export function loadThree(coreText, moduleText) {
    globalThis[KEY] ??= load(coreText, moduleText).catch((error) => {
        delete globalThis[KEY];
        throw error;
    });
    return globalThis[KEY];
}

async function load(coreText, moduleText) {
    const urls = [];
    const toUrl = (text) => {
        const url = URL.createObjectURL(new Blob([text], { type: "text/javascript" }));
        urls.push(url);
        return url;
    };
    try {
        const coreUrl = toUrl(coreText);
        const linked = moduleText.replaceAll('"./three.core.min.js"', JSON.stringify(coreUrl));
        if (linked === moduleText) throw new Error("Three.js core import not found");
        return await import(/* @vite-ignore */ toUrl(linked));
    } finally {
        urls.forEach((url) => URL.revokeObjectURL(url));
    }
}

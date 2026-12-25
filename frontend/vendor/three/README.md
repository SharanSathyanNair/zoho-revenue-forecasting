# Three.js 0.185.0

Used by `frontend/screen.js` for the 3D chart. MIT licence, see `LICENSE`.

Source: npm package `three@0.185.0`, <https://registry.npmjs.org/three/-/three-0.185.0.tgz>.
The archive matched the integrity value published by npm:
`sha512-+yRrcRO2iZa8uzvNNl0d7cL4huhgKgBvVJ0njcTe8xFqZ6DMAFZdCKDP91SEAuj25bNAj7k1QQdf+srZywVK6w==`

0.185.0 is pinned because later releases checked (0.186.0 to 0.188.0) no longer ship minified files.

| File | From the package | SHA-256 |
|---|---|---|
| `three.core.min.js` | `build/three.core.min.js` | `0e9dd2793e01d0d9eb4f2ab00b4ffcdd4488275ebebee5c31fa8d347bc29f0bf` |
| `three.module.min.js` | `build/three.module.min.js` | `86bcee248b64f44bcfc23c331ae74619061957d59cab040171dcb6fb5900beb6` |
| `LICENSE` | `LICENSE` | `8b378ebe60e2fe500158cb0ac71cb5e8b7d92953c2abcc63a0eb90499653b5bc` |

These three files are unchanged copies. `load-three.js` is ours: it takes the
two scripts as text and imports them through Blob URLs, so the page needs no
CDN and the project needs no build step.

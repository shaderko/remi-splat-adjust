# Remi Splat Adjust: frozen IDOL patch pilot

This folder is a compact evidence snapshot from the first frozen-IDOL experiment, not a complete model bundle.

## What it contains

| File | Meaning |
|---|---|
| `mushroom-source.npz` | The Remi source asset with a small surface patch removed |
| `before.png` | Render of the source from the edit camera |
| `target.png` | Render of the unerased asset from the same camera |
| `mask.png` | Allowed edit region |
| `mushroom-bank.npz` | A compact slice of IDOL's frozen decoder output: anchor centers plus raw per-anchor payload |
| `view.json` | Edit camera and local 3D patch |
| `side_*.png` | Source, target, and restored renders from a second, unseen camera |
| `pilot-summary.json` | Aggregate metrics from the nine-case, three-object pilot |
| `pilot-rgb-adapter.pt` | The trained RGB/geometry selector (18 KB), for inspection or reuse |

The target is rendered directly from the unerased 3D asset, not supplied by an image-editing model. This isolates whether the pretrained decoder can propose useful 3D surface.

## Result

In this case and the other eight visible cases, adding selected frozen-IDOL proposals reduced second-view error substantially. The selector achieved 0.94 precision and 0.74 recall across the held-out pilot. Identity guides left the source archive unchanged.

See the top-level [README](../../README.md) for the full method, numbers, and limitations.

## Provenance and license

The mushroom input is `demo/examples/food-mushroom.webp` from the official [IDOL SDK](https://github.com/speridlabs/idol-sdk) example set, used under its Apache-2.0 license. It was generated locally with Remi's installed IDOL runtime. The splats, renders, and decoder payload are derived artifacts included for inspection only.

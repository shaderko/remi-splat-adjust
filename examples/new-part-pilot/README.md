# New-part pilot: cyan knob

This folder tests the case the frozen-IDOL editor cannot solve: adding geometry that is **not present in the source latent**.

## Setup

- Source: the held-out IDOL mushroom from `../idol-patch-pilot/mushroom-source.npz`.
- Target: a synthetic cyan cylinder/knob attached to the upper-left of the cap. `knob-target.npz` is the known 3D target; `guide-synthetic.png` is its render from the edit camera.
- `mask-synthetic.png` marks the allowed edit region.
- `flux-knob-512.png` is a local FLUX.2 Klein edit that turns the synthetic guide into a smaller rounded knob. `flux-knob-80.png` is the same edit downsampled to the calibrated 80×80 camera raster.
- `partgen.pt` is a 482,739-parameter layered part generator trained on 900 synthetic attached parts (cylinders, boxes, spheres, cones, knobs). It predicts three depth layers per edited pixel.

## Results

Synthetic target, MAE in the edited region. Lower is better.

| Method | Edit camera | Second camera |
|---|---:|---:|
| Source | 0.317 | 0.344 |
| 2D card (no 3D prior) | **0.118** | 0.305 |
| Layered part generator | 0.211 | **0.297** |
| Frozen IDOL add-only | 0.317 | 0.344 |

The generator slightly improves the second view but is **worse than the 2D card at matching the guide** and still produces a shallow cyan shell, not a compact knob. The FLUX-edited guide shows the same failure: the edit view looks plausible, but the second view is a thin cyan spike. This is a negative result for single-view layered depth, not a solved new-part edit.

![Synthetic comparison](synthetic-comparison.png)

![FLUX knob comparison](flux-knob-comparison.png)

## Reproduce

The part generator was trained with:

```sh
python -m remi_adjust.parttrain --out runs/partgen.pt --train-size 900 --val-size 120 --steps 900 --batch 16 --width 32
```

The local image edit used FLUX.2 Klein 4B:

```sh
python scripts/flux_edit.py \
  --image runs/knob/guide-synthetic.png \
  --prompt "Refine this product render. Replace the flat cyan marker with one small, rounded cyan plastic knob physically attached to the upper-left side of the red mushroom cap. Keep the mushroom, white background, camera, framing, scale and lighting unchanged. The knob should be about 10 percent of the cap width, with a subtle highlight and a contact shadow. Do not add any cyan outside the knob and do not redraw the rest." \
  --out runs/knob/flux-knob-512.png --steps 10 --seed 11
```

The web app's **Try example** button loads this exact source, render, guide, and checkpoint. Orbit the point-cloud preview, click **Render this view**, then **Apply edit to splat** to reproduce the failure interactively.

Test the part generator on the calibrated FLUX guide with one command:

```sh
python -m remi_adjust.partgen --checkpoint partgen.pt \
  --splat ../idol-patch-pilot/mushroom-source.npz \
  --before before-synthetic.png --guide flux-knob-80.png --mask flux-knob-mask-80.png \
  --view ../idol-patch-pilot/view.json --out runs/partgen-flux \
  --preview runs/partgen-flux/preview.png
```

`preview.png` shows four panels: source, edited guide, result from the edit camera, and result from the second camera. The last panel is the failure this example documents: the added part looks plausible from the edit camera but collapses to a thin sliver from the second camera.

## What this means

A single edited view constrains the visible surface but not the back of a new part. The layered generator learns a front/back depth shell from synthetic parts, but it cannot infer a compact 3D volume from one view. The next experiment should train with **multi-view supervision** or a stronger 3D shape prior (for example, a part VAE or latent adapter), and evaluate from cameras the model never sees. The 2D card is a useful sanity check, not a solution: it wins on the guide view because it copies the edited pixels directly.

The mushroom input comes from the official IDOL SDK example set (Apache-2.0). The FLUX.2 Klein edit uses the Apache-2.0 model. The target, FLUX edit, and generated splats are derived artifacts for inspection only.

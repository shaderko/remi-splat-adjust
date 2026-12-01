# Remi Splat Adjust

**Image-guided local editing for Gaussian splats that already exist.**

Generate once with [Remi](https://github.com/shaderko/remi-blender-addon), render a view, edit that view in an image model, and apply the requested change back to the 3D asset. The goal is to fix the "almost right" generation without rerunning whole-object generation and losing its identity, pose, or the parts that were already good.

> **Status: research prototype.** The frozen-IDOL decoder path is verified for restoring missing surface from the original latent, including from a camera the model never sees. Adding or removing geometry that is not in that latent, and large multi-view edits, are still open problems. This is not production-ready.

![Procedural editor demo](examples/synthetic-editor-demo.png)

## The problem

A Gaussian splat is not a mesh. Moving a handle or removing a stray blob means changing hundreds of anisotropic primitives with coupled position, scale, rotation, opacity, and color. Editing that directly is unintuitive.

A common workaround is to render a bad view, edit it in an image model, then regenerate the object from the edited image. That replaces everything: the silhouette, the unedited side, the camera framing, and the asset's identity. The result is a new object that resembles the edit, not the original with one thing fixed.

This project keeps the original asset and predicts only the local 3D change.

```text
source splats.npz ──► calibrated render ──► image edit + mask
        │                                        │
        └──────────► local 3D editor ◄───────────┘
                            │
                            ▼
              edited splats.npz + row-level report
```

## Approaches

### 1. Splat-only editor

A small PyTorch model works directly from the source splat and the calibrated before/after images. It projects both images into a camera-aligned 3D patch and predicts three operations per Gaussian:

- **update** position, scale, rotation, opacity, and color,
- **delete**, or
- **create** a new Gaussian.

New Gaussian placement is predicted separately from attributes, inspired by [TripoSplat's learned density decoder](https://arxiv.org/abs/2605.16355). The model can be trained on procedural edits or on explicit `[source row, target row]` labels.

This path can remove floaters, warp a region, and make modest shape or appearance changes. It is cheap at inference time, but on real Remi assets it needs much better supervision than the first transfer pilot had.

### 2. Frozen IDOL decoder

IDOL and TripoSplat share the same image encoders and a latent Gaussian decoder. Remi's installed IDOL backend normally throws the generation latent away after decoding. `idol_cache` captures it at the decoder boundary, then samples a second, independently seeded bank of anchor groups through the **pretrained octree and Gaussian decoders**.

A lightweight adapter selects which proposals to add, using the source geometry, the before/after images, and the edit mask. The IDOL denoiser is not retrained and the latent is not modified. Existing Gaussian rows are copied verbatim.

This path is deliberately narrow: it restores surface that is already represented in the latent. It cannot delete floaters or invent a genuinely new part.

### 3. New-part generator (experimental)

A small layered generator predicts depth, scale, color, and opacity for new pixels from the edited guide, the source depth, and the mask. It is trained on synthetic attached parts. This is the first attempt at geometry outside the source latent; the current result is a shallow shell rather than a compact part. The experiment and failure analysis are in [`examples/new-part-pilot`](examples/new-part-pilot).

## What we verified

### Frozen IDOL pilot

Trained on five official IDOL example objects and tested on three separate objects, with nine erased-patch cases. The target was rendered directly from the unerased asset, not supplied by an image editor. Error is MAE in the edited region from a **second camera** the model never sees.

| Method | Second-view error ↓ |
|---|---:|
| Unedited | 0.145 |
| Local plane fill, no IDOL | 0.086 |
| **Frozen IDOL proposals + RGB/geometry selector** | **0.033** |
| Frozen IDOL proposals + decoder features | 0.043 |

Eight cases had a visible target change from the second camera; both IDOL variants improved all eight. All three identity tests left the archive byte-identical. Proposal-selection precision was 0.94 and recall 0.74. This small pilot favors pretrained proposals and a simple selector, not extra decoder-feature conditioning. The plane fill used fewer Gaussian rows, so this is not a matched-count comparison.

| Source | Target | Restored, second camera |
|---|---|---|
| ![Source](examples/idol-patch-pilot/side_before.png) | ![Target](examples/idol-patch-pilot/side_target.png) | ![Restored](examples/idol-patch-pilot/side_idol_geometry_rgb_selector.png) |

Full artifacts and numbers: [`examples/idol-patch-pilot`](examples/idol-patch-pilot).

### New-part pilot

The frozen decoder cannot add geometry that is not in its latent. To test that boundary, we attached a synthetic cyan knob to a held-out mushroom and tried three ways to carry the edit into 3D:

- **Frozen IDOL add-only:** added 0 Gaussians.
- **2D card:** cast the edited pixels onto a local surface plane.
- **Layered part generator:** a 482,739-parameter model trained on 900 synthetic attached parts, predicting three depth layers per edited pixel.

| Method | Edit-camera MAE ↓ | Second-camera MAE ↓ |
|---|---:|---:|
| Source | 0.317 | 0.344 |
| 2D card | **0.118** | 0.305 |
| Layered part generator | 0.211 | **0.297** |

The part generator is a **negative result**: it slightly improves the second view but is worse than the 2D card at matching the guide, and it still produces a shallow shell rather than a compact knob. A local FLUX.2 Klein edit of the same knob shows the same failure from the second camera.

![New-part comparison](examples/new-part-pilot/synthetic-comparison.png)

The next experiment is multi-view supervision or a stronger 3D shape prior, not another single-view depth layer. Full artifacts and commands: [`examples/new-part-pilot`](examples/new-part-pilot).

### Procedural smoke test

The splat-only editor's 114,520-parameter checkpoint reached F1 **1.00 update / 1.00 delete / 0.99 birth-cell** on 80 held-out procedural scenes. These scenes test the mechanics, not production quality.

## Repository layout

| Path | Purpose |
|---|---|
| `remi_adjust/data.py` | Remi v1 archives, calibrated camera/patch coordinates, lossless save |
| `remi_adjust/model.py` | 3D editor: update, delete, and birth heads |
| `remi_adjust/train.py` | Procedural or labeled-pair training |
| `remi_adjust/bootstrap.py` | Teacher-export pairs with known 3D repair labels |
| `remi_adjust/prior.py` | Frozen DINOv3 features from the installed Remi bundle |
| `remi_adjust/idol_cache.py` | Capture the IDOL latent and an independent proposal bank |
| `remi_adjust/idol_repair.py` | Add-only proposal selector and CLI |
| `remi_adjust/idol_bench.py` | Held-out object benchmark with second-view scoring |
| `remi_adjust/partdata.py` | Synthetic attached-part data and layered 3D targets |
| `remi_adjust/partgen.py` | Layered part generator and CLI |
| `remi_adjust/parttrain.py` | Train the part generator on synthetic parts |
| `remi_adjust/server.py` | Local viewport, camera render, FLUX and edit API |
| `remi_adjust/splat_io.py` | Browser point preview and camera coordinate conversion |
| `remi_adjust/static` | Viewport-first web UI |
| `scripts/flux_edit.py` | Local FLUX.2 Klein image editing, optional |
| `scripts/render_native_pair.py` | Blender 5.3 native render of source vs. repaired archive |
| `examples/idol-patch-pilot` | Sample source, target, bank, views, and results |
| `examples/new-part-pilot` | Cyan-knob new-part experiment, checkpoints, and failure analysis |

## Web app

The easiest way to test the workflow is the local viewport app:

```sh
python -m pip install -e ".[web]"
python -m remi_adjust.server
# open http://127.0.0.1:7860
```

1. Click **Try example** to load the held-out mushroom and its existing edit, or upload your own `splats.npz`.
2. To start from an image instead, click **Generate from image**. This runs local IDOL and needs `pip install -e ".[idol]"` plus the installed Remi IDOL bundle.
3. Orbit, zoom, and pan the 3D preview, then click **Render this view**.
4. Edit the rendered image with **Run FLUX** (needs `pip install -e ".[flux]"`), or upload an edited image through the API/CLI.
5. Click **Apply edit to splat**, orbit the updated splat, and download the new `splats.npz`.

The browser viewport is a fast point-cloud preview of the splat, not a full 3DGS rasterizer. The **Render this view** image comes from the actual splat renderer on the server, using the camera you framed in the viewport. That keeps the interaction responsive while the authoritative image stays correct.

The prototype loads Three.js from a CDN for the viewport. Vendor it locally if you need the app to run fully offline.

The app stores sessions in temporary folders. The example edit is included so the whole flow can be tried without running FLUX or IDOL first.

## Quick start

Training and the procedural demo run on CPU or CUDA. Install CUDA PyTorch separately if you want GPU acceleration.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m remi_adjust.train --out runs/synthetic.pt
python -m remi_adjust demo --checkpoint runs/synthetic.pt --out runs/demo
```

For the frozen DINOv3 conditioning path, install `pip install -e ".[dinov3]"`. For local IDOL capture, use `pip install -e ".[idol]"` in the same external Python environment Remi uses for local IDOL.

The demo writes a six-column comparison, a second-view comparison, and Remi-importable `repaired.npz` files.

### Apply a splat-only checkpoint

```sh
python -m remi_adjust edit \
  --checkpoint runs/synthetic.pt \
  --splat source.npz \
  --before render.png \
  --guide edited.png \
  --mask mask.png \
  --view view.json \
  --out runs/edited
```

`render.png` and `edited.png` must stay pixel-aligned. Do not crop, resize, or move the camera in the image editor. The mask is a grayscale PNG, white where changes are allowed. Transparent inputs are composited onto white.

`view.json` uses a rigid OpenCV camera relative to the raw splat (+X right, +Y down, +Z forwards). If the Blender object has a scene transform, account for it when exporting the camera in archive coordinates.

```json
{
  "camera": {
    "world_to_camera": [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 3], [0, 0, 0, 1]],
    "K": [[220, 0, 128], [0, 220, 128], [0, 0, 1]],
    "width": 256,
    "height": 256
  },
  "patch": {"center": [0, 0, 0], "half_size": 0.35}
}
```

The patch is a cube aligned to the edit camera. Choose its center on or near the part to change. `--threshold` controls when an operation is accepted; `--max-new` caps births. The CLI does not export camera metadata from Blender yet.

### Local image editing

[`scripts/flux_edit.py`](scripts/flux_edit.py) runs FLUX.2 Klein 4B locally. It keeps the input square and returns a pixel-aligned edit for the calibrated mask. Install the optional stack with `pip install -e ".[flux]"`; the first run downloads about 16 GB of public weights.

```sh
python scripts/flux_edit.py \
  --image render.png \
  --prompt "Add a small cyan knob to the upper-left of the cap. Keep the mushroom, camera, framing, and lighting unchanged." \
  --out edited.png --steps 10
```

### Generate a new part

The layered part generator is trained from synthetic attached parts:

```sh
python -m remi_adjust.parttrain --out runs/partgen.pt
python -m remi_adjust.partgen \
  --checkpoint runs/partgen.pt \
  --splat source.npz \
  --before render.png \
  --guide edited.png \
  --mask mask.png \
  --view view.json \
  --out runs/partgen-edit \
  --preview runs/partgen-edit/preview.png
```

`--preview` writes the source, guide, edit-camera result, and second-camera result side by side. It appends Gaussians and leaves the source rows untouched. It is an experimental negative result for new geometry: see [`examples/new-part-pilot`](examples/new-part-pilot).

## IDOL latent pilot

This path needs the external Python environment configured for **local IDOL** in Remi, plus the installed Remi add-on and model bundle. It does not download weights or modify the Remi installation.

```sh
python -m remi_adjust.idol_cache \
  --remi-addon "path/to/installed/remi" \
  --remi-models "path/to/remi/model/bundle" \
  --image chair.png --image lamp.png --image toy.png \
  --out runs/idol-latents

python -m remi_adjust.idol_bench \
  --train runs/idol-latents/chair \
  --train runs/idol-latents/lamp \
  --test runs/idol-latents/toy \
  --out runs/idol-pilot
```

`idol_cache` verifies the installed IDOL components, generates each object, captures the `[1, 8192, 16]` latent at the decoder, and saves:

```text
splats.npz       normal Remi source asset
proposals.npz    independently sampled Gaussian proposal bank
latent.npz       original latent, anchor centers, decoder payload
input.png        preprocessed image the generator saw
meta.json        seeds, hashes, proposal recipe, timing
```

The benchmark erases small 3D patches from those reconstructions, trains on separate objects, and compares against a no-IDOL plane fill. It scores from the edit camera and from an unused camera, and tests exact no-ops. Outputs include reports, second-view images, and repaired Remi archives.

To use the trained add-only adapter on a guide, start with the pilot checkpoint in [`examples/idol-patch-pilot/pilot-rgb-adapter.pt`](examples/idol-patch-pilot/pilot-rgb-adapter.pt):

```sh
python -m remi_adjust.idol_repair \
  --adapter examples/idol-patch-pilot/pilot-rgb-adapter.pt \
  --cache runs/idol-latents/toy \
  --source source.npz \
  --before render.png \
  --guide edited.png \
  --mask mask.png \
  --view view.json \
  --out runs/idol-edit
```

The cache must come from the same IDOL generation and coordinate frame as the source splat. The current adapter cannot remove or reshape existing Gaussians.

## Design guarantees

- **The source archive is never overwritten.** Output paths are created exclusively.
- **Protected rows are copied, not regenerated.** Rows outside the allowed patch or mask are byte-identical in the output.
- **No-op edits are exact.** If the guide matches the source inside the mask, the archive is returned unchanged.
- **Rejected predictions do not get clipped into range.** A move outside the patch or mask is dropped, not silently clamped.
- **The mask gates Gaussian centers, not their screen footprints.** Pixels just outside the mask can still change through alpha compositing.
- **The edit is local.** One calibrated view cannot uniquely determine depth or the unseen side; the second-view tests exist to expose that ambiguity.

## Limitations and next steps

1. **New geometry outside the latent.** The frozen decoder can only select proposals that its latent already supports. A first layered part generator produced a shallow shell, not a compact knob; the 2D card still won on the guide view. The next step is multi-view supervision or a stronger 3D shape prior, or a residual adapter on the matched latent and decoder.
2. **Delete and reshape on real assets.** The splat-only editor can predict these operations, but the first real-asset transfer pilot produced many unintended edits inside the patch. It needs real labeled pairs or render-based supervision, not only synthetic bootstrapping.
3. **Multi-view consistency.** A single edited image is underconstrained. The new-part pilot confirms this: the guide view looks plausible while the second view exposes a flat or spiky part. Train and evaluate with held-out cameras, and add differentiable rendering or multi-view targets before claiming a shape edit is correct.
4. **Density control.** The splat-only birth head emits at most one Gaussian per cell. Missing-part training needs variable-density births and better floater handling.
5. **Remi integration.** The intended workflow is: render from the current splat, send the image and mask to an editor, run the local repair, and reload the new `splats.npz` in the scene. Camera export and UI wiring are not implemented yet.

## References

- Remi Blender add-on: <https://github.com/shaderko/remi-blender-addon>
- TripoSplat: *Generative 3D Gaussians with Learned Density Control*, <https://arxiv.org/abs/2605.16355>, <https://github.com/VAST-AI-Research/TripoSplat>
- IDOL: <https://github.com/speridlabs/idol-sdk>, <https://huggingface.co/speridlabs/idol>
- FLUX.2 Klein: <https://huggingface.co/black-forest-labs/FLUX.2-klein-4B>
- 3D Gaussian Splatting: <https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/>

The pilot uses official IDOL SDK example images. Its source and target splats are included for inspection, not as a training set. Upstream code, weights, and example images keep their own licenses: TripoSplat and IDOL are MIT/Apache-2.0 respectively, FLUX.2 Klein is Apache-2.0, DINOv3 has a separate model license, and FLUX.2 VAE has its own terms. No model weights are redistributed here.

## License

Code in this repository is licensed under GPL-3.0. See [LICENSE](LICENSE).

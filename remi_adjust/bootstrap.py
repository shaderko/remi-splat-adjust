"""Turn explicit IDOL/TripoSplat exports into labeled local repair pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from .data import MAX_SPLATS, SH0, WIDTHS, Patch, load_archive, save_archive
from .demo import as_image
from .pairs import labeled
from .prior import sha256
from .synthetic import orbit, render


def views_for(arrays, rng, resolution):
    visible = np.flatnonzero(arrays["opacities"] > .25)
    if len(visible) < 40:
        raise ValueError("Need at least 40 clearly visible Gaussians in the teacher asset")
    xyz = arrays["positions"][visible]
    lo, hi = np.quantile(xyz, [.02, .98], axis=0)
    center = (lo + hi) / 2
    radius = np.linalg.norm(hi - lo) / 2
    if radius <= 1e-6:
        raise ValueError("Degenerate teacher bounds")
    az, elev = rng.uniform(-np.pi, np.pi), rng.uniform(-.13, .45)
    distance, focal = radius * 2.8, resolution * 1.12
    camera = orbit(center, az, elev, distance, resolution, focal)
    side = orbit(center, az + .58, elev + .12, distance, resolution, focal)
    cp = camera.camera_points(xyz)
    pixels = camera.pixels(cp)
    inside = ((pixels > resolution * .21) & (pixels < resolution * .79)).all(axis=1) & (cp[:, 2] > 0)
    idx = np.flatnonzero(inside)
    if not len(idx):
        raise ValueError("No teacher surface visible in the selected view")
    uv = (pixels[idx] / 2).astype(int)
    front_first = np.argsort(cp[idx, 2])
    _, first = np.unique(uv[front_first], axis=0, return_index=True)
    surface_idx = idx[front_first[first]]
    anchor = xyz[rng.choice(surface_idx)]
    return camera, side, Patch(anchor, .27 * radius), anchor


def sample_case(clean, rng, resolution, kind, grid):
    if kind == "floater" and len(clean["positions"]) > MAX_SPLATS - 37:
        # Set aside a few low-opacity rows from BOTH versions to make headroom for the artifact.
        skip = len(clean["positions"]) + 37 - MAX_SPLATS
        keep = np.sort(np.argsort(clean["opacities"])[skip:])
        clean = {key: value[keep] for key, value in clean.items()}
    for _ in range(24):
        camera, side, patch, anchor = views_for(clean, rng, resolution)
        local = (clean["positions"] - anchor) @ camera.R.T / patch.half_size
        nearby = np.linalg.norm(local[:, :2], axis=-1) < rng.uniform(.26, .44)
        layer = (local[:, 2] > -.22) & (local[:, 2] < .28) & (clean["opacities"] > .08)
        candidates = np.flatnonzero(nearby & layer)
        if len(candidates) < 8:
            continue
        source = {key: value.copy() for key, value in clean.items()}
        updated, deleted = [], []
        if kind == "floater":
            count = min(len(candidates), int(rng.integers(10, 38)))
            seeds = rng.choice(candidates, count, replace=False)
            dup = {key: value[seeds].copy() for key, value in clean.items()}
            offset = np.array([rng.uniform(-.24, .24), rng.uniform(-.24, .24), rng.uniform(-.72, -.51)])
            pos = local[seeds] + offset
            dup["positions"][:] = pos * patch.half_size @ camera.R + anchor
            dup["scales"] = np.clip(dup["scales"], patch.half_size * .045, patch.half_size * .12)
            dup["opacities"] = np.clip(dup["opacities"], .48, .88)
            tint = rng.uniform(.1, .9, 3)
            dup["sh_dc"][:] = .46 * dup["sh_dc"] + .54 * (tint - .5) / SH0
            source = {key: np.concatenate((source[key], dup[key])) for key in WIDTHS}
            deleted = list(range(len(clean["positions"]), len(source["positions"])))
            edit_centers = dup["positions"]
        else:
            edit_centers = clean["positions"][candidates]
            if kind == "warp":
                shift = rng.uniform([-.25, -.25, -.22], [.25, .25, -.13])
                strength = np.minimum(1, (1 - np.linalg.norm(local[candidates], axis=-1)) * 1.2)
                source["positions"][candidates] += (strength[:, None] * shift) * patch.half_size @ camera.R
                source["scales"][candidates] *= rng.uniform(.74, 1.32)
                source["sh_dc"][candidates] += rng.uniform(-.75, .75, 3)
                updated = np.stack((candidates, candidates), axis=-1).tolist()
                edit_centers = np.concatenate((edit_centers, source["positions"][candidates]))
        before, guide = render(source, camera), render(clean, camera)
        mask = np.max(np.abs(guide - before), axis=2) > .022
        if kind != "identity" and not mask.any():
            continue
        uv = camera.pixels(camera.camera_points(edit_centers)).astype(int)
        if np.any((uv < 0) | (uv >= resolution)):
            continue
        mask[uv[:, 1], uv[:, 0]] = True
        mask = binary_dilation(mask, iterations=max(2, resolution // 48))
        labeled(source, clean, camera, patch, before, guide, mask, grid, updated, deleted, [])
        return clean, source, before, guide, mask, camera, side, patch, updated, deleted
    raise ValueError(f"Could not sample a visible {kind} patch on this asset")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-archive", type=Path, action="append", required=True)
    p.add_argument("--val-archive", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-asset", type=int, default=3)
    p.add_argument("--resolution", type=int, default=96)
    p.add_argument("--seed", type=int, default=91)
    args = p.parse_args(argv)
    if args.per_asset < 1 or args.resolution < 32:
        p.error("Need at least one pair per asset and resolution >=32")
    sets = {"train": args.train_archive, "val": args.val_archive}
    sources = {path: sha256(path) for paths in sets.values() for path in paths}
    if {sources[p] for p in sets["train"]} & {sources[p] for p in sets["val"]}:
        p.error("Train and validation must use different teacher assets")
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    for split, paths in sets.items():
        manifest = []
        for i, path in enumerate(paths):
            clean = load_archive(path)
            for j in range(args.per_asset):
                kind = ("floater", "warp", "identity")[j % 3]
                reference, source, before, guide, mask, camera, side, patch, updated, deleted = sample_case(
                    clean, rng, args.resolution, kind, 12)
                folder = args.out / f"{split}-{i:03d}-{j:03d}-{kind}"
                folder.mkdir()
                for name, image in (("before", before), ("guide", guide), ("mask", mask),
                                    ("side_before", render(source, side)), ("side_guide", render(reference, side))):
                    as_image(image).save(folder / f"{name}.png")
                view = {"camera": camera.json(), "validation_camera": side.json(),
                        "patch": {"center": patch.center.tolist(), "half_size": patch.half_size}}
                (folder / "view.json").write_text(json.dumps(view, indent=2), encoding="utf-8")
                save_archive(folder / "source.npz", source)
                save_archive(folder / "target.npz", reference)
                manifest.append({key: (folder / filename).relative_to(args.out).as_posix() for key, filename in (
                    ("source", "source.npz"), ("target", "target.npz"), ("before", "before.png"),
                    ("guide", "guide.png"), ("mask", "mask.png"), ("view", "view.json"))} |
                    {"updated": updated, "deleted": deleted, "births": [], "artifact": kind,
                     "teacher_archive_sha256": sources[path]})
                print(folder.name, flush=True)
        (args.out / f"{split}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

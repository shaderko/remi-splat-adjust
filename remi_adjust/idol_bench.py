"""Train and test masked IDOL restoration, with held-out objects and second views."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation
from torch.nn import functional as F

from .bootstrap import views_for
from .data import Patch, load_archive, save_archive
from .demo import as_image, render_error
from .idol_repair import (
    ProposalAdapter,
    compose,
    footprint,
    group_labels,
    plane_baseline,
    predict,
    prepare,
    select_rows,
)
from .prior import sha256
from .synthetic import render


def open_cache(folder):
    path = folder / "splats.npz"
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if meta["source_archive_sha256"] != sha256(path):
        raise ValueError(f"IDOL cache does not match its original Gaussian asset: {folder}")
    with np.load(folder / "latent.npz", allow_pickle=False) as z:
        anchors, payload = z["anchors"], z["payload"]
    return meta, load_archive(path), load_archive(folder / "proposals.npz"), anchors, payload


def preview(arrays, camera):
    keep = arrays["opacities"] > .018
    return render(select_rows(arrays, keep), camera) if keep.any() else render(arrays, camera)


def make_case(clean, bank, camera_res, rng, identity=False):
    for _ in range(32):
        camera, side, patch, center = views_for(clean, rng, camera_res)
        xyz = (clean["positions"] - center) @ camera.R.T / patch.half_size
        radius = rng.uniform(.26, .48)
        offset = rng.uniform(-.10, .10, 3)
        hole = (((xyz - offset) / [radius, radius, rng.uniform(.36, .51)]) ** 2).sum(axis=-1) < 1
        if (hole & (clean["opacities"] > .13)).sum() < 15:
            continue
        source = clean if identity else select_rows(clean, ~hole)
        ref = preview(clean, camera)
        before = ref.copy() if identity else preview(source, camera)
        proxy_uv = camera.pixels(camera.camera_points(clean["positions"][hole])).astype(int)
        x, y = proxy_uv.clip(0, camera_res - 1).T
        mask = np.max(np.abs(ref - before), axis=-1) > .05
        if not identity and mask.sum() < 12:
            continue
        if identity:
            mask[y, x] = True
        mask = binary_dilation(mask, iterations=2)
        shift = rng.uniform(-.20, .20, 3) * patch.half_size @ camera.R
        patch = Patch(patch.center + shift, patch.half_size * rng.uniform(.93, 1.15))
        cand = prepare(source, *bank, camera, patch, before, ref, mask)
        if cand is None:
            continue
        missing = select_rows(clean, hole & (clean["opacities"] > .035)) if not identity else select_rows(clean, slice(0, 0))
        labels = group_labels(cand, missing, source, patch)
        return {"source": source, "target": clean, "before": before, "guide": ref, "mask": mask,
                "camera": camera, "side": side, "patch": patch, "candidates": cand, "labels": labels,
                "identity": identity, "erased": 0 if identity else int(hole.sum())}
    raise RuntimeError("Could not sample a visible local edit after 32 tries")


def cases(folders, n, seed, resolution):
    rng = np.random.default_rng(seed)
    for folder in folders:
        meta, clean, proposals, anchors, raw = open_cache(folder)
        bank = proposals, meta["gaussians_per_anchor"], anchors, raw
        for i in range(n + 1):
            case = make_case(clean, bank, resolution, rng, identity=i == n)
            tag = f"{folder.name}-{i:02}"
            print(f"Prepared {tag}: {len(case['labels'])} proposals, {int(case['labels'].sum())} positive", flush=True)
            yield tag, case


def fit(dataset, use_prior, steps, seed):
    torch.manual_seed(seed)
    c = [x["candidates"] for _, x in dataset]
    features = torch.from_numpy(np.concatenate([x.features for x in c]))
    payload = torch.from_numpy(np.concatenate([x.payload for x in c]))
    labels = torch.from_numpy(np.concatenate([x["labels"] for _, x in dataset]))
    model = ProposalAdapter(features.shape[-1], payload.shape[-1] if use_prior else 0)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    pos = torch.where(labels > 0)[0]
    neg = torch.where(labels == 0)[0]
    if not len(pos) or not len(neg):
        raise ValueError("Training set requires both positive and negative birth proposals")
    rng = torch.Generator().manual_seed(seed + 500)
    for _ in range(steps):
        idx = torch.cat((pos[torch.randint(len(pos), (192,), generator=rng)],
                         neg[torch.randint(len(neg), (320,), generator=rng)]))
        loss = F.binary_cross_entropy_with_logits(model(features[idx], payload[idx]), labels[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def save_adapter(path, model, threshold, max_groups):
    payload_dim = model.payload[1].in_features if model.payload is not None else 0
    feature_dim = model.head[0].in_features - (16 if payload_dim else 0)
    torch.save({"schema": 1, "state_dict": model.state_dict(), "feature_dim": feature_dim,
                "payload_dim": payload_dim, "max_groups": max_groups, "threshold": threshold}, path)


def test_case(case, rgb, prior, threshold, max_groups):
    a, c = case, case["candidates"]
    src, cam, patch, mask = a["source"], a["camera"], a["patch"], a["mask"]
    identical = np.array_equal(a["before"][mask], a["guide"][mask])
    if identical:
        r, g1 = src, []
        p, g2 = src, []
    else:
        r, g1 = compose(src, c, predict(rgb, c), threshold, max_groups)
        p, g2 = compose(src, c, predict(prior, c), threshold, max_groups)
    no_prior = plane_baseline(src, cam, patch, a["before"], a["guide"], mask, 32 * max_groups)
    order = {"no_idol_plane": (no_prior, None), "idol_geometry_rgb_selector": (r, g1), "idol_full": (p, g2)}
    side_base = preview(src, a["side"])
    side_goal = side_base if identical else preview(a["target"], a["side"])
    score = {}
    renders = {"before": a["before"], "target": a["guide"], "side_before": side_base, "side_target": side_goal}
    n = len(src["positions"])
    had = set(c.groups[a["labels"] > 0])
    edit_ids = {}
    for name, (result, chosen) in order.items():
        if not all(np.array_equal(result[key][:n], val) for key, val in src.items()):
            raise AssertionError("Protected source rows changed")
        if not footprint(result["positions"][n:], cam, patch, mask).all():
            raise AssertionError("Gaussian was born outside the allowed patch or mask")
        renders[name] = a["before"] if identical else preview(result, cam)
        renders[f"side_{name}"] = side_base if identical else preview(result, a["side"])
        score[name] = {"added": len(result["positions"]) - n,
                       "guide": render_error(a["before"], renders[name], a["guide"]),
                       "second": render_error(side_base, renders[f"side_{name}"], side_goal)}
        if chosen is not None:
            edit_ids[name] = chosen
            score[name]["groups"] = {"matched": len(set(chosen) & had), "selected": len(chosen), "target": len(had)}
    return score, renders, p, edit_ids


def gallery(cases_with_renders, output, *, zoom=False):
    names = ("side_before", "side_target", "side_no_idol_plane", "side_idol_geometry_rgb_selector", "side_idol_full")
    titles = ("Source", "Target", "No IDOL", "IDOL + RGB selector", "IDOL + learned features")
    tile = 154
    sheet = Image.new("RGB", (6 * tile, 42 + (tile + 6) * len(cases_with_renders)), "#eef2f8")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=13)
    for col, title in enumerate(titles, 1):
        draw.text((col * tile + 3, 12), title, font=font, fill="#183049")
    for y, (tag, renders) in enumerate(cases_with_renders):
        row = 42 + y * (tile + 6)
        draw.text((8, row + 68), tag, font=font, fill="#183049")
        crop = None
        if zoom:
            delta = np.max(np.abs(renders["side_before"] - renders["side_target"]), axis=-1)
            yy, xx = np.where(delta > .04)
            if len(xx):
                cx, cy = (xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2
                half = min(min(delta.shape) // 2, max(10, int(max(np.ptp(xx), np.ptp(yy)) * .8) + 2))
                x0 = int(np.clip(cx - half, 0, delta.shape[1] - 2 * half))
                y0 = int(np.clip(cy - half, 0, delta.shape[0] - 2 * half))
                crop = (x0, y0, x0 + half * 2, y0 + half * 2)
        for col, name in enumerate(names, 1):
            im = as_image(renders[name])
            if crop:
                im = im.crop(crop)
            im = im.resize((tile - 4, tile - 4), Image.Resampling.BICUBIC)
            sheet.paste(im, (tile * col, row))
    sheet.save(output)


def summary(rows):
    edited = [row for row in rows if not row["identity"]]
    totals = {}
    for name in edited[0]["models"]:
        times = [row["models"][name] for row in edited]
        novel = [m["second"] for m in times]
        guides = [m["guide"] for m in times]
        d = {"guide_mae_before": float(np.mean([m["input_mae"] for m in guides])),
             "guide_mae_after": float(np.mean([m["output_mae"] for m in guides])),
             "second_mae_before": float(np.mean([m["input_mae"] for m in novel])),
             "second_mae_after": float(np.mean([m["output_mae"] for m in novel])),
             "second_mae_outside": float(np.mean([m["outside_error_mae"] for m in novel])),
             "second_view_wins": sum(m["output_mae"] < m["input_mae"] for m in novel),
             "avg_added": float(np.mean([m["added"] for m in times]))}
        if "groups" in times[0]:
            m = {key: sum(x["groups"][key] for x in times) for key in ("matched", "selected", "target")}
            d["precision"] = m["matched"] / max(1, m["selected"])
            d["recall"] = m["matched"] / max(1, m["target"])
        totals[name] = d
    return totals


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, action="append", required=True)
    p.add_argument("--test", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs-per-asset", type=int, default=3)
    p.add_argument("--resolution", type=int, default=96)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--max-groups", type=int, default=32)
    p.add_argument("--threshold", type=float, default=.60)
    p.add_argument("--seed", type=int, default=811)
    args = p.parse_args(argv)
    if min(args.pairs_per_asset, args.steps, args.max_groups) < 1 or args.resolution < 48 or not 0 < args.threshold <= 1:
        p.error("Invalid training or edit settings")
    for folder in args.train + args.test:
        if not (folder / "meta.json").is_file():
            p.error(f"IDOL capture is missing or incomplete: {folder}")
    if args.out.exists():
        p.error(f"Use a new output directory: {args.out}")

    def image_keys(paths):
        return {json.loads((x / "meta.json").read_text(encoding="utf-8"))["image_sha256"] for x in paths}

    if image_keys(args.train) & image_keys(args.test):
        p.error("The same input image cannot be in both splits")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    train = list(cases(args.train, args.pairs_per_asset, args.seed, args.resolution))
    rgb = fit(train, False, args.steps, args.seed)
    prior = fit(train, True, args.steps, args.seed)
    save_adapter(args.out / "adapter.pt", prior, args.threshold, args.max_groups)
    save_adapter(args.out / "rgb-adapter.pt", rgb, args.threshold, args.max_groups)
    rows, figures = [], []
    for tag, case in cases(args.test, args.pairs_per_asset, args.seed + 20_000, args.resolution):
        scores, renders, repaired, selected = test_case(case, rgb, prior, args.threshold, args.max_groups)
        row = {"case": tag, "identity": case["identity"], "erased": case["erased"], "models": scores}
        rows.append(row)
        folder = args.out / tag
        folder.mkdir()
        for key, img in renders.items():
            as_image(img).save(folder / f"{key}.png")
        as_image(case["mask"]).save(folder / "mask.png")
        view = {"camera": case["camera"].json(), "validation_camera": case["side"].json(), "patch": {
            "center": case["patch"].center.tolist(), "half_size": case["patch"].half_size}}
        (folder / "view.json").write_text(json.dumps(view, indent=2), encoding="utf-8")
        save_archive(folder / "source.npz", case["source"])
        save_archive(folder / "repaired.npz", repaired)
        (folder / "report.json").write_text(json.dumps(dict(row, selected=selected), indent=2), encoding="utf-8")
        if not case["identity"]:
            figures.append((tag, renders))
        s = scores["idol_full"]["second"]
        print(f"{tag}: second-view MAE {s['input_mae']:.4f} -> {s['output_mae']:.4f}", flush=True)
    gallery(figures, args.out / "second-view.png")
    gallery(figures, args.out / "second-view-detail.png", zoom=True)
    report = {"train_objects": len(args.train), "test_objects": len(args.test), "elapsed_s": perf_counter() - start,
              "summary": summary(rows), "cases": rows}
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()

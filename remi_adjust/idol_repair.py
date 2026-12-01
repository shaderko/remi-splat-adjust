"""Image-conditioned local adapter over IDOL's frozen Gaussian proposals."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
from torch import nn

from .data import (
    MAX_SPLATS,
    SH0,
    WIDTHS,
    eligible,
    load_archive,
    load_mask,
    load_rgb,
    read_view,
    save_archive,
    validate,
)


def footprint(xyz, camera, patch, mask):
    local = (xyz - patch.center) @ camera.R.T / patch.half_size
    return eligible(local, patch, camera, mask)


def select_rows(arrays, ids):
    return {key: value[ids] for key, value in arrays.items()}


@dataclass
class Candidates:
    features: np.ndarray
    payload: np.ndarray
    groups: np.ndarray
    rows: dict


class ProposalAdapter(nn.Module):
    """Predict birth decisions using RGB, source geometry and optional decoder features."""

    def __init__(self, feature_dim, payload_dim=0):
        super().__init__()
        self.payload = nn.Sequential(nn.LayerNorm(payload_dim), nn.Linear(payload_dim, 16), nn.SiLU()) if payload_dim else None
        self.head = nn.Sequential(nn.Linear(feature_dim + (16 if payload_dim else 0), 64), nn.SiLU(),
                                  nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, features, payload):
        if self.payload is not None:
            features = torch.cat((features, self.payload(payload)), dim=-1)
        return self.head(features).squeeze(-1)


def prepare(source, proposals, per_anchor, anchors, raw, camera, patch, before, guide, mask):
    """Feature preparation sees only the source and user inputs, never the clean target."""
    count = len(anchors)
    if len(proposals["positions"]) != count * per_anchor or len(raw) != count:
        raise ValueError("Invalid IDOL proposal cache")
    allowed = footprint(proposals["positions"], camera, patch, mask)
    allowed &= proposals["opacities"] > .035
    a = allowed.reshape(count, per_anchor)
    groups = np.flatnonzero(a.any(axis=-1))
    if not len(groups):
        return None
    opacity = proposals["opacities"].reshape(count, per_anchor)[groups] * a[groups]
    p = proposals["positions"].reshape(count, per_anchor, 3)[groups]
    centers = (p * opacity[..., None]).sum(axis=1) / opacity.sum(axis=1, keepdims=True)
    local = (centers - patch.center) @ camera.R.T / patch.half_size
    point_ids = np.flatnonzero(source["opacities"] > .08)
    if not len(point_ids):
        point_ids = np.arange(len(source["positions"]))
    tree = cKDTree(source["positions"][point_ids])
    d, near = tree.query(centers, k=min(12, len(point_ids)))
    if d.ndim == 1:
        d, near = d[:, None], near[:, None]
    near = point_ids[near]
    dist = d / patch.half_size
    nearest_vec = (source["positions"][near[:, 0]] - centers) @ camera.R.T / patch.half_size

    # Keep mask, RGB pressure, source context and projected depth separately available.
    H, W = mask.shape
    if before.shape != (H, W, 3) or guide.shape != before.shape or (H, W) != (camera.height, camera.width):
        raise ValueError("Guide, source render and mask must use the same camera raster")
    screen = camera.pixels(camera.camera_points(centers))
    x, y = screen.astype(int).clip(0, [W - 1, H - 1]).T
    after = np.where(mask[..., None], guide, before)
    diff = after - before
    change = np.abs(diff).max(axis=-1)
    def pool(im, w):
        return uniform_filter(im, size=(w, w, 1))

    base = np.column_stack((local, before[y, x], after[y, x], diff[y, x], pool(diff, 5)[y, x],
                            pool(np.abs(diff), 9)[y, x], mask[y, x], nearest_vec,
                            dist[:, [0, -1]].clip(0, 3), dist.mean(axis=1).clip(0, 3), change[y, x]))
    rows = select_rows(proposals, allowed)
    row_groups = np.repeat(np.arange(count), per_anchor)[allowed]
    return Candidates(base.astype(np.float32), raw[groups].astype(np.float32), groups, dict(rows, group=row_groups))


@torch.inference_mode()
def predict(model, candidates):
    return model(torch.from_numpy(candidates.features), torch.from_numpy(candidates.payload)).sigmoid().numpy()


@torch.inference_mode()
def repair(model, source, bank, camera, patch, before, guide, mask, threshold, max_groups):
    if before.shape != (camera.height, camera.width, 3) or guide.shape != before.shape or mask.shape != before.shape[:2]:
        raise ValueError("Guide, source render and mask must use the same camera raster")
    if not 0 < threshold <= 1 or max_groups < 0:
        raise ValueError("Invalid repair threshold or group limit")
    if np.array_equal(before[mask], guide[mask]):
        return source, []
    candidates = prepare(source, *bank, camera, patch, before, guide, mask)
    if candidates is None:
        return source, []
    return compose(source, candidates, predict(model, candidates), threshold, max_groups)


def compose(source, candidates, scores, threshold, max_groups):
    """Append local births only. This pilot never deletes or rewrites source rows."""
    if candidates is None:
        return source, []
    available = np.flatnonzero(scores >= threshold)
    selected = available[np.argsort(-scores[available], kind="stable")[:max_groups]]
    anchors = candidates.groups[selected]
    surviving = np.isin(candidates.rows["group"], anchors)
    added = {key: candidates.rows[key][surviving] for key in WIDTHS}
    room = MAX_SPLATS - len(source["positions"])
    if len(added["positions"]) > room:
        raise ValueError("This edit exceeds the Remi Gaussian count; lower the proposal group budget")
    result = {key: np.concatenate((source[key], added[key])) for key in WIDTHS}
    return validate(result), anchors.tolist()


def group_labels(candidates, missing, source, patch):
    """Classify groups that cover an erased surface rather than duplicate retained geometry."""
    if not len(missing["positions"]):
        return np.zeros(len(candidates.groups), dtype=np.float32)
    rows = candidates.rows
    points = rows["positions"]
    rm = cKDTree(missing["positions"]).query(points)[0]
    visible = source["opacities"] > .08
    rs = cKDTree(source["positions"][visible] if visible.any() else source["positions"]).query(points)[0]
    close = (rm < .20 * patch.half_size) & (rm < rs * 1.15)
    ids = np.searchsorted(candidates.groups, rows["group"])
    mass = rows["opacities"]
    n = len(candidates.groups)
    score = np.bincount(ids, weights=mass * close, minlength=n) / np.bincount(ids, weights=mass, minlength=n).clip(min=1e-8)
    return (score >= .55).astype(np.float32)


def plane_baseline(source, camera, patch, before, guide, mask, row_budget):
    """No-IDOL control: fit a local plane, then seed splats using guide RGB."""
    if row_budget < 1:
        return source
    local = (source["positions"] - patch.center) @ camera.R.T / patch.half_size
    surround = (np.abs(local).max(axis=-1) < 1.25) & (np.abs(local[:, 2]) < .65) & (source["opacities"] > .14)
    pts = local[surround]
    if len(pts) < 8:
        return source
    mean = np.median(pts, axis=0)
    _, _, basis = np.linalg.svd(pts - mean, full_matrices=False)
    normal = basis[-1]
    delta = (np.max(np.abs(guide - before), axis=-1) > .035) & mask
    y, x = np.where(delta)
    if not len(x):
        return source
    uv = np.column_stack((x + .5, y + .5, np.ones(len(x))))
    dirs = uv @ np.linalg.inv(camera.K).T
    target_cam = patch.camera_points(mean, camera)
    denom = dirs @ normal
    valid = np.abs(denom) > .08
    depth = np.divide(target_cam @ normal, denom, out=np.zeros_like(denom), where=valid)
    xyz = ((depth[:, None] * dirs) - camera.camera_points(patch.center)) / patch.half_size
    good = valid & eligible(xyz, patch, camera, mask)
    idx = np.flatnonzero(good)
    cap = min(len(idx), row_budget, MAX_SPLATS - len(source["positions"]))
    if cap == 0:
        return source
    ranked = idx[np.linspace(0, len(idx) - 1, num=cap, dtype=int)]
    world = xyz[ranked] * patch.half_size @ camera.R + patch.center
    near = np.flatnonzero(surround)[cKDTree(pts).query(xyz[ranked])[1]]
    rows = select_rows(source, near)
    rows["positions"] = world.astype(np.float32)
    rows["sh_dc"] = ((guide[y[ranked], x[ranked]] - .5) / SH0).astype(np.float32)
    return validate({key: np.concatenate((source[key], rows[key])) for key in WIDTHS})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "source", "before", "guide", "mask", "view", "adapter", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--max-groups", type=int, help="Override the learned adapter's group limit")
    p.add_argument("--threshold", type=float, help="Override the learned adapter's proposal threshold")
    args = p.parse_args(argv)
    if args.out.exists():
        p.error("Use a new output directory")
    checkpoint = torch.load(args.adapter, weights_only=True, map_location="cpu")
    if checkpoint.get("schema") != 1:
        p.error("Unsupported IDOL adapter checkpoint")
    torch.set_num_threads(4)
    model = ProposalAdapter(checkpoint["feature_dim"], checkpoint["payload_dim"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    camera, patch = read_view(args.view)
    source = load_archive(args.source)
    meta = json.loads((args.cache / "meta.json").read_text(encoding="utf-8"))
    with np.load(args.cache / "latent.npz", allow_pickle=False) as dat:
        bank = (load_archive(args.cache / "proposals.npz"), meta["gaussians_per_anchor"], dat["anchors"], dat["payload"])
    output, ids = repair(model, source, bank, camera, patch, load_rgb(args.before), load_rgb(args.guide),
                         load_mask(args.mask), checkpoint["threshold"] if args.threshold is None else args.threshold,
                         checkpoint["max_groups"] if args.max_groups is None else args.max_groups)
    args.out.mkdir(parents=True, exist_ok=False)
    save_archive(args.out / "splats.npz", output)
    born = len(output["positions"]) - len(source["positions"])
    (args.out / "edit.json").write_text(json.dumps({"proposal_ids": ids, "born": born}, indent=2), encoding="utf-8")
    print(f"Added {born} Gaussians; all {len(source['positions'])} source rows are unchanged")


if __name__ == "__main__":
    main()

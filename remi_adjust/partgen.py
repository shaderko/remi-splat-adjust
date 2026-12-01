"""Dense layered part generator: edited image + surface depth -> 3D Gaussians."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.nn import functional as F

from .data import (
    MAX_SPLATS,
    SH0,
    WIDTHS,
    Camera,
    load_archive,
    load_mask,
    load_rgb,
    read_view,
    save_archive,
    validate,
)
from .demo import as_image
from .partdata import CROP, LAYERS, _crop, _square_box
from .synthetic import render, render_depth

INPUT_CHANNELS = 8


class PartGenerator(nn.Module):
    def __init__(self, layers=LAYERS, width=32):
        super().__init__()
        self.layers = layers
        self.encoder = nn.Sequential(
            nn.Conv2d(INPUT_CHANNELS, width, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(width, width * 2, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(width * 2, width * 4, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(width * 4, width * 4, 3, 2, 1), nn.SiLU())
        self.decoder = nn.Sequential(
            nn.Conv2d(width * 4, width * 4, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width * 4, width * 2, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width * 2, width, 3, padding=1), nn.SiLU())
        self.exist = nn.Conv2d(width, 1, 1)
        self.layers_head = nn.Conv2d(width, layers * 6, 1)

    def forward(self, x):
        h = self.encoder(x)
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.decoder[0:2](h)
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.decoder[2:4](h)
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.decoder[4:6](h)
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.decoder[6:](h)
        layers = self.layers_head(h).reshape(len(x), self.layers, 6, *h.shape[-2:])
        z, logscale, rgb, opacity = layers.split((1, 1, 3, 1), dim=2)
        return {"exist": self.exist(h), "layers": torch.cat(
            (2 * torch.tanh(z), logscale, torch.sigmoid(rgb), torch.sigmoid(opacity)), dim=2)}


def loss_fn(out, batch):
    exist = batch["exist"]
    layer = batch["target"]
    mask = exist > .5
    bce = F.binary_cross_entropy_with_logits(out["exist"], exist, reduction="none")
    loss = bce.mean() + 3 * (bce * mask).sum() / mask.sum().clamp_min(1)
    if mask.any():
        pred = out["layers"]
        z = F.smooth_l1_loss(pred[:, :, 0:1], layer[:, :, 0:1], reduction="none", beta=.1)
        scale = F.smooth_l1_loss(pred[:, :, 1:2], layer[:, :, 1:2], reduction="none", beta=.2)
        rgb = F.smooth_l1_loss(pred[:, :, 2:5], layer[:, :, 2:5], reduction="none", beta=.1)
        opacity = F.smooth_l1_loss(pred[:, :, 5:6], layer[:, :, 5:6], reduction="none", beta=.1)
        m = mask[:, :, None]
        loss = loss + ((4 * z + scale + 2 * rgb + opacity) * m).sum() / m.sum().clamp_min(1)
    return loss


def collate(examples):
    image = torch.from_numpy(np.stack([e["image"] for e in examples]).astype(np.float32))
    target = torch.from_numpy(np.stack([e["target"] for e in examples]).astype(np.float32))
    exist = torch.from_numpy(np.stack([e["exist"] for e in examples]).astype(np.float32))
    return {"image": image, "target": target, "exist": exist}


def prepare(source, camera, before, guide, mask, crop=CROP):
    mask = mask.astype(bool)
    if not mask.any():
        return None
    box = _square_box(mask, mask.shape, 1.7)
    if box is None:
        return None
    side = box[2]
    depth, _ = render_depth(source, camera)
    ys, xs = np.where(mask)
    cy, cx = round(ys.mean()), round(xs.mean())
    if depth[cy, cx] <= 0:
        valid = np.argwhere(depth > 0)
        if not len(valid):
            return None
        cy, cx = valid[np.argmin(np.linalg.norm(valid - [cy, cx], axis=1))]
    base_depth = float(depth[cy, cx])
    world_size = side * base_depth / camera.K[0, 0]
    image = np.concatenate((_crop(before, box, crop), _crop(guide, box, crop),
                            _crop(mask[..., None].astype(np.float32), box, crop, nearest=True),
                            _crop(((depth - base_depth) / world_size)[..., None], box, crop, nearest=True)),
                           axis=-1).astype(np.float32).transpose(2, 0, 1)
    return {"image": image[None], "box": box, "base_depth": base_depth, "world_size": world_size,
            "depth": depth, "mask": mask, "camera": camera}


@torch.inference_mode()
def generate(model, prepared, source, threshold=.5, max_points=8192):
    if prepared is None:
        return source, []
    device = next(model.parameters()).device
    x = torch.from_numpy(prepared["image"]).to(device)
    out = model(x)
    exist = out["exist"][0, 0].sigmoid().cpu().numpy()
    layers = out["layers"][0].cpu().numpy()
    box, depth, mask = prepared["box"], prepared["depth"], prepared["mask"]
    guide_rgb = prepared["image"][0, 3:6].transpose(1, 2, 0)
    x0, y0, side = box
    camera, world_size, base_depth = prepared["camera"], prepared["world_size"], prepared["base_depth"]
    K = layers.shape[0]
    H, W = layers.shape[-2:]
    points = []
    used = set()
    inv_k = np.linalg.inv(camera.K)
    origin = -camera.R.T @ camera.world_to_camera[:3, 3]
    for i in range(H):
        for j in range(W):
            if exist[i, j] < threshold:
                continue
            px = x0 + (j + .5) * side / W
            py = y0 + (i + .5) * side / H
            if not (0 <= px < camera.width and 0 <= py < camera.height):
                continue
            # The crop mask is the reliable edit region; prediction outside it is ignored.
            key = (min(int(py), camera.height - 1), min(int(px), camera.width - 1))
            if not mask[key] or key in used:
                continue
            used.add(key)
            d = depth[key]
            if not (.7 * base_depth <= d <= 1.3 * base_depth):
                d = base_depth
            ray = camera.R.T @ (inv_k @ np.array([px + .5, py + .5, 1.0]))
            for k in range(K):
                z = float(np.clip(layers[k, 0, i, j], -1, 1))
                logscale = layers[k, 1, i, j]
                opacity = layers[k, 5, i, j]
                points.append((origin + (d + z * world_size) * ray,
                               float(np.exp(np.clip(logscale, -6, -3.5)) * world_size),
                               guide_rgb[i, j], float(np.clip(opacity, 0, 1))))
    if not points:
        return source, []
    points = points[:max_points]
    pos = np.array([p[0] for p in points], dtype=np.float32)
    scale = np.array([[p[1]] * 3 for p in points], dtype=np.float32)
    rgb = np.clip(np.array([p[2] for p in points], dtype=np.float32), 0, 1)
    opacity = np.array([p[3] for p in points], dtype=np.float32)
    part = {"positions": pos, "scales": scale, "rotations": np.tile([1, 0, 0, 0], (len(pos), 1)).astype(np.float32),
            "opacities": opacity, "sh_dc": ((rgb - .5) / SH0).astype(np.float32)}
    room = MAX_SPLATS - len(source["positions"])
    part = {key: value[:room] for key, value in part.items()}
    result = validate({key: np.concatenate((source[key], part[key])) for key in WIDTHS})
    return result, [len(part["positions"])]


def preview(path, source, result, before, guide, camera, view_path):
    panels = [("Source", before), ("Edited guide", guide), ("Result, edit camera", render(result, camera))]
    view = json.loads(Path(view_path).read_text(encoding="utf-8"))
    if "validation_camera" in view:
        c = view["validation_camera"]
        side = Camera(np.asarray(c["world_to_camera"]), np.asarray(c["K"]), c["width"], c["height"])
        panels.append(("Result, second camera", render(result, side)))
    tile = 180
    sheet = Image.new("RGB", (len(panels) * tile, tile + 38), "#eef2f8")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=13)
    for i, (label, image) in enumerate(panels):
        draw.text((i * tile + 6, 12), label, font=font, fill="#183049")
        sheet.paste(as_image(image).resize((tile - 4, tile - 4), Image.Resampling.BICUBIC), (i * tile, 38))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "splat", "before", "guide", "mask", "view", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=.5)
    p.add_argument("--preview", type=Path, help="Optional comparison PNG for edit and second cameras")
    args = p.parse_args(argv)
    if args.out.exists():
        p.error("Use a new output directory")
    if not 0 < args.threshold <= 1:
        p.error("Expected a threshold in (0,1]")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if payload.get("schema") != 1:
        p.error("Unsupported part generator checkpoint")
    model = PartGenerator(payload["layers"], payload["width"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    camera, _ = read_view(args.view)
    source = load_archive(args.splat)
    before, guide = load_rgb(args.before), load_rgb(args.guide)
    prepared = prepare(source, camera, before, guide, load_mask(args.mask))
    result, report = generate(model, prepared, source, args.threshold)
    args.out.mkdir(parents=True, exist_ok=False)
    save_archive(args.out / "splats.npz", result)
    (args.out / "part.json").write_text(json.dumps({"parts": report}, indent=2), encoding="utf-8")
    if args.preview:
        preview(args.preview, source, result, before, guide, camera, args.view)
        print(f"Preview: {args.preview}")
    print(f"Added {len(result['positions']) - len(source['positions'])} Gaussians")


if __name__ == "__main__":
    main()

"""Synthetic layered-part examples for image-to-3D part generation."""

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from .data import SH0, WIDTHS
from .synthetic import orbit, render, render_depth

CROP = 64
LAYERS = 3


def rows(xyz, sigma, rgb, alpha):
    out = np.zeros((len(xyz), 14), dtype=np.float32)
    out[:, :3] = xyz
    out[:, 3:6] = np.log(np.maximum(sigma, 1e-5))
    out[:, 6] = 1
    out[:, 10] = alpha
    out[:, 11:] = (np.asarray(rgb) - .5) / SH0
    return out


def _base(rng):
    n = 34
    x, y = np.meshgrid(np.linspace(-1.0, 1.0, n), np.linspace(-1.0, 1.0, n))
    z = .05 * np.sin(1.7 * x + rng.uniform(-1, 1)) + .04 * np.cos(1.3 * y)
    xyz = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    tint = rng.uniform(.18, .82, 3)
    rgb = tint + .06 * np.sin(x.ravel()[:, None] * 4 + y.ravel()[:, None] * 3)
    return {k: v.astype(np.float32) for k, v in {
        "positions": xyz, "scales": np.tile([.033, .033, .012], (len(xyz), 1)),
        "rotations": np.tile([1, 0, 0, 0], (len(xyz), 1)),
        "opacities": np.full(len(xyz), .94),
        "sh_dc": (rgb - .5) / SH0}.items()}


def _part(rng, center, shape):
    color = rng.uniform(.08, .95, 3)
    color[rng.integers(3)] = rng.uniform(.05, .25)
    alpha = rng.uniform(.9, .99)
    if shape == "cylinder" or shape == "knob":
        r, h = rng.uniform(.08, .19), rng.uniform(.13, .32)
        pts = []
        for t in np.linspace(.02, .98, 7) * h:
            for a in np.linspace(0, 2 * np.pi, 18, endpoint=False):
                pts.append(center + [r * np.cos(a), r * np.sin(a), t])
        if shape == "knob":
            for rad in np.linspace(0, r * .9, 3):
                count = 1 if rad == 0 else 14
                for a in np.linspace(0, 2 * np.pi, count, endpoint=False):
                    pts.append(center + [rad * np.cos(a), rad * np.sin(a), h])
        else:
            for rad in np.linspace(0, r * .85, 2):
                for a in np.linspace(0, 2 * np.pi, 14, endpoint=False):
                    pts.append(center + [rad * np.cos(a), rad * np.sin(a), h])
        xyz = np.array(pts)
        sigma = [rng.uniform(.012, .024)] * 3
    elif shape == "box":
        sx, sy, sz = rng.uniform(.08, .18), rng.uniform(.08, .18), rng.uniform(.12, .28)
        pts = []
        for axis in range(3):
            for sign in (-1, 1):
                for u in np.linspace(-1, 1, 4):
                    for v in np.linspace(-1, 1, 4):
                        p = np.zeros(3)
                        p[axis] = sign * (sx, sy, sz)[axis]
                        other = [i for i in range(3) if i != axis]
                        p[other[0]] = u * (sx, sy, sz)[other[0]]
                        p[other[1]] = v * (sx, sy, sz)[other[1]]
                        pts.append(center + p)
        xyz = np.array(pts)
        sigma = [rng.uniform(.014, .026)] * 3
    elif shape == "sphere":
        r = rng.uniform(.10, .22)
        k = np.arange(120) + .5
        phi = np.arccos(1 - 2 * k / 120)
        theta = np.pi * (1 + 5 ** .5) * k
        xyz = center + r * np.column_stack((np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)))
        sigma = [rng.uniform(.012, .022)] * 3
    else:  # cone
        r, h = rng.uniform(.10, .20), rng.uniform(.15, .32)
        pts = []
        for t in np.linspace(0, 1, 9):
            rad = r * (1 - t)
            for a in np.linspace(0, 2 * np.pi, 18, endpoint=False):
                pts.append(center + [rad * np.cos(a), rad * np.sin(a), t * h])
        xyz = np.array(pts)
        sigma = [rng.uniform(.012, .022)] * 3
    return {k: v.astype(np.float32) for k, v in {
        "positions": xyz, "scales": np.tile(sigma, (len(xyz), 1)),
        "rotations": np.tile([1, 0, 0, 0], (len(xyz), 1)),
        "opacities": np.full(len(xyz), alpha),
        "sh_dc": np.tile((color - .5) / SH0, (len(xyz), 1))}.items()}


def _square_box(mask, shape, margin):
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    size = int(np.ceil(max(np.ptp(xs), np.ptp(ys)) * margin)) + 2
    size = max(16, size)
    x0 = round(cx - size / 2)
    y0 = round(cy - size / 2)
    return x0, y0, size


def _crop(image, box, size, nearest=False):
    x0, y0, side = box
    H, W = image.shape[:2]
    canvas = np.ones((side, side, *image.shape[2:]), dtype=image.dtype)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(W, x0 + side), min(H, y0 + side)
    canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]
    if canvas.ndim == 3:
        method = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
        return np.stack([np.asarray(Image.fromarray(canvas[..., c]).resize((size, size), method))
                         for c in range(canvas.shape[2])], axis=-1)
    method = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    return np.asarray(Image.fromarray(canvas).resize((size, size), method))


def _layers(part, camera, source_depth, base_depth, mask, world_size):
    H, W = mask.shape
    cam = camera
    uv = cam.pixels(cam.camera_points(part["positions"]))
    z = cam.camera_points(part["positions"])[:, 2]
    tree = cKDTree(uv)
    K = LAYERS
    zt = np.zeros((K, H, W), dtype=np.float32)
    st = np.zeros((K, H, W), dtype=np.float32)
    ct = np.zeros((K, H, W, 3), dtype=np.float32)
    ot = np.zeros((K, H, W), dtype=np.float32)
    exist = np.zeros((H, W), dtype=np.float32)
    ys, xs = np.where(mask)
    for y, x in zip(ys, xs):
        ids = tree.query_ball_point([x, y], 1.6)
        if not ids:
            ids = [tree.query([x, y])[1]]
        zz = np.sort(z[ids])
        zz = np.linspace(zz[0], zz[-1], K)
        base = source_depth[y, x]
        if not (.7 * base_depth <= base <= 1.3 * base_depth):
            continue
        zt[:, y, x] = (zz - base) / world_size
        st[:, y, x] = np.mean(part["scales"][ids], axis=0)[0] / world_size
        ct[:, y, x] = np.mean(np.clip(.5 + SH0 * part["sh_dc"][ids], 0, 1), axis=0)
        ot[:, y, x] = np.max(part["opacities"][ids])
        exist[y, x] = 1
    return exist, zt, st, ct, ot


def make_example(seed, resolution=96, crop=CROP, shape=None):
    rng = np.random.default_rng(seed)
    base = _base(rng)
    shape = shape or ("cylinder", "knob", "box", "sphere", "cone")[seed % 5]
    center = np.array([rng.uniform(-.22, .22), rng.uniform(-.22, .22), rng.uniform(-.02, .02)])
    part = _part(rng, center, shape)
    cam = orbit(center, rng.uniform(-np.pi, np.pi), rng.uniform(.05, .55),
                rng.uniform(1.5, 2.3), resolution, resolution * rng.uniform(1.0, 1.3))
    before, guide = render(base, cam), render({k: np.concatenate((base[k], part[k])) for k in WIDTHS}, cam)
    mask = np.max(np.abs(guide - before), axis=-1) > .035
    if mask.sum() < 8:
        return None
    mask = binary_dilation(mask, iterations=1)
    box = _square_box(mask, mask.shape, 1.7)
    if box is None:
        return None
    x0, y0, side = box
    cx, cy = int(np.clip(x0 + side / 2, 0, resolution - 1)), int(np.clip(y0 + side / 2, 0, resolution - 1))
    source_depth, _ = render_depth(base, cam)
    attach = cam.pixels(cam.camera_points(center[None]))[0]
    ax, ay = np.rint(attach).astype(int).clip(0, resolution - 1)
    if source_depth[ay, ax] <= 0:
        valid = np.argwhere(source_depth > 0)
        if not len(valid):
            return None
        ay, ax = valid[np.argmin(np.linalg.norm(valid - [cy, cx], axis=1))]
    base_depth = float(source_depth[ay, ax])
    world_size = side * base_depth / cam.K[0, 0]
    # Build layered targets at full resolution, then crop.
    exist, zt, st, ct, ot = _layers(part, cam, source_depth, base_depth, mask, world_size)
    before_c = _crop(before, box, crop)
    guide_c = _crop(guide, box, crop)
    mask_c = _crop(mask[..., None].astype(np.float32), box, crop, nearest=True)[..., 0]
    depth_c = _crop(((source_depth - base_depth) / world_size)[..., None], box, crop, nearest=True)[..., 0]
    exist_c = _crop(exist[..., None], box, crop, nearest=True)[..., 0]
    zt_c = np.stack([_crop(zt[k][..., None], box, crop, nearest=True)[..., 0] for k in range(LAYERS)])
    st_c = np.stack([_crop(st[k][..., None], box, crop, nearest=True)[..., 0] for k in range(LAYERS)])
    ct_c = np.stack([_crop(ct[k], box, crop, nearest=True) for k in range(LAYERS)])
    ot_c = np.stack([_crop(ot[k][..., None], box, crop, nearest=True)[..., 0] for k in range(LAYERS)])
    image = np.concatenate((before_c, guide_c, mask_c[..., None], depth_c[..., None]), axis=-1).astype(np.float32)
    target = np.concatenate((zt_c[:, None], np.log(np.maximum(st_c, 1e-5))[:, None],
                             ct_c.transpose(0, 3, 1, 2), ot_c[:, None]), axis=1).astype(np.float32)
    return {"image": image.transpose(2, 0, 1), "target": target,
            "exist": exist_c[None].astype(np.float32), "shape": shape,
            "box": np.array(box), "world_size": np.float32(world_size),
            "depth": np.float32(base_depth), "camera": cam,
            "before": before, "guide": guide, "mask": mask, "source_depth": source_depth}

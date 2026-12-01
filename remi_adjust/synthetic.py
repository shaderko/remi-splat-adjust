"""Procedural pairs with known 3D correspondences, for a local training smoke test."""

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation

from .data import PARAMS, SH0, Camera, Patch, lattice
from .pairs import labeled


def orbit(center, azimuth, elevation, distance, resolution, focal):
    offset = np.array([np.sin(azimuth) * np.cos(elevation),
                       -np.cos(azimuth) * np.cos(elevation), np.sin(elevation)])
    eye = center + distance * offset
    forward = -offset
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    R = np.stack((right, np.cross(forward, right), forward))
    view = np.eye(4)
    view[:3, :3], view[:3, 3] = R, -R @ eye
    K = np.array([[focal, 0, resolution / 2], [0, focal, resolution / 2], [0, 0, 1]])
    return Camera(view, K, resolution, resolution)


def render(arrays, camera):
    """Tiny CPU reference rasterizer for synthetic fixtures, not a Blender replacement."""
    view = camera.camera_points(arrays["positions"])
    uv = camera.pixels(view)
    cols = Rotation.from_quat(arrays["rotations"], scalar_first=True).as_matrix()
    axes = (camera.R @ cols) * arrays["scales"][:, None, :]
    z = np.maximum(1e-4, view[:, 2])
    jac = np.zeros((len(z), 2, 3))
    jac[:, :, :2] = camera.K[:2, :2] / z[:, None, None]
    jac[:, :, 2] = -(view[:, :2] @ camera.K[:2, :2].T) / z[:, None] ** 2
    axes = jac @ axes
    cov = axes @ axes.transpose(0, 2, 1) + .2 * np.eye(2)
    inv = np.linalg.inv(cov)
    rad = 3.5 * np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    rgb = np.clip(.5 + SH0 * arrays["sh_dc"], 0, 1)
    canvas = np.ones((camera.height, camera.width, 3), dtype=np.float32)
    for i in np.argsort(-view[:, 2], kind="stable"):
        if view[i, 2] <= 1e-4:
            continue
        x0, y0 = np.floor(uv[i] - rad[i]).astype(int).clip(0, [camera.width, camera.height])
        x1, y1 = (np.ceil(uv[i] + rad[i]).astype(int) + 1).clip(0, [camera.width, camera.height])
        if x1 <= x0 or y1 <= y0:
            continue
        x = np.arange(x0, x1) + .5 - uv[i, 0]
        y = np.arange(y0, y1)[:, None] + .5 - uv[i, 1]
        a = inv[i, 0, 0] * x*x + 2 * inv[i, 0, 1] * x*y + inv[i, 1, 1] * y*y
        alpha = (arrays["opacities"][i] * np.exp(-.5 * a))[..., None]
        window = canvas[y0:y1, x0:x1]
        window[:] = rgb[i] * alpha + window * (1 - alpha)
    return canvas



def render_depth(arrays, camera):
    """Approximate expected depth and alpha using the same CPU splat loop."""
    view = camera.camera_points(arrays["positions"])
    uv = camera.pixels(view)
    cols = Rotation.from_quat(arrays["rotations"], scalar_first=True).as_matrix()
    axes = (camera.R @ cols) * arrays["scales"][:, None, :]
    z = np.maximum(1e-4, view[:, 2])
    jac = np.zeros((len(z), 2, 3))
    jac[:, :, :2] = camera.K[:2, :2] / z[:, None, None]
    jac[:, :, 2] = -(view[:, :2] @ camera.K[:2, :2].T) / z[:, None] ** 2
    axes = jac @ axes
    cov = axes @ axes.transpose(0, 2, 1) + .2 * np.eye(2)
    inv = np.linalg.inv(cov)
    rad = 3.5 * np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    depth = np.zeros((camera.height, camera.width), dtype=np.float32)
    alpha = np.zeros_like(depth)
    for i in np.argsort(-view[:, 2], kind="stable"):
        if view[i, 2] <= 1e-4:
            continue
        x0, y0 = np.floor(uv[i] - rad[i]).astype(int).clip(0, [camera.width, camera.height])
        x1, y1 = (np.ceil(uv[i] + rad[i]).astype(int) + 1).clip(0, [camera.width, camera.height])
        if x1 <= x0 or y1 <= y0:
            continue
        x = np.arange(x0, x1) + .5 - uv[i, 0]
        y = np.arange(y0, y1)[:, None] + .5 - uv[i, 1]
        a = inv[i, 0, 0] * x*x + 2 * inv[i, 0, 1] * x*y + inv[i, 1, 1] * y*y
        a = arrays["opacities"][i] * np.exp(-.5 * a)
        d = depth[y0:y1, x0:x1]
        prev = alpha[y0:y1, x0:x1]
        d[:] = (view[i, 2] * a + d * prev) / np.maximum(a + prev, 1e-6)
        alpha[y0:y1, x0:x1] = a + prev * (1 - a)
    return depth, alpha


def gaussian_rows(xyz, sigma, rgb, alpha):
    rows = np.zeros((len(xyz), PARAMS), dtype=np.float32)
    rows[:, :3] = xyz
    rows[:, 3:6] = np.log(sigma)
    rows[:, 6] = 1
    rows[:, 10] = alpha
    rows[:, 11:] = rgb
    return rows


def scene(seed, size=12, kind=None, resolution=64):
    rng = np.random.default_rng(seed)
    kinds = ("add", "remove", "reshape", "mixed", "noop")
    kind = kinds[seed % len(kinds)] if kind is None else kind
    if kind not in kinds or size < 8:
        raise ValueError(f"Expected a grid of at least 8 and edit type in {kinds}")
    center = rng.uniform(-.25, .25, 3)
    patch = Patch(center, rng.uniform(.7, 1.1))
    angle, elev = rng.uniform(-np.pi, np.pi), rng.uniform(-.28, .34)
    dist = rng.uniform(2.8, 3.5) * patch.half_size
    focal = resolution * rng.uniform(.98, 1.12)
    camera = orbit(center, angle, elev, dist, resolution, focal)
    side = orbit(center, angle + .76, elev + .22, dist, resolution, focal)

    x, y = np.meshgrid(np.linspace(-1.28, 1.28, 18), np.linspace(-1.2, 1.2, 17))
    xy = np.column_stack((x.ravel(), y.ravel()))
    z = rng.uniform(.47, .58) + .1 * xy[:, 1] ** 2 + rng.uniform(-.04, .04) * xy[:, 0]
    tint = np.array([rng.uniform(.24, .38), rng.uniform(.53, .69), rng.uniform(.73, .85)])
    rgb = tint + .07 * np.cos(xy[:, :1] * 8) * np.sin(xy[:, 1:] * 6)
    base = gaussian_rows(np.column_stack((xy, z)), [.084, .087, .035], rgb, .94)
    # Unchanged landmarks outside the editable volume; the model cannot rewrite them.
    marker = np.abs(xy[:, 0]) > 1.13
    base[marker, 2] -= .16
    base[marker, 11:] *= .58

    grid = lattice(size).reshape(size, size, size, 3)
    depth = size // 2 - 1
    pix = grid[depth].reshape(-1, 3)
    spacing = 2 / size

    def part(x0, y0):
        rx, ry = rng.uniform(.25, .37), rng.uniform(.24, .38)
        keep = ((pix[:, 0] - x0) / rx)**2 + ((pix[:, 1] - y0) / ry)**2 <= 1
        xyz = pix[keep].copy()
        xyz[:, 2] += .035 * (xyz[:, 1] - y0) / ry + rng.uniform(-.014, .014)
        color = np.array([rng.uniform(.78, .96), rng.uniform(.22, .39), rng.uniform(.10, .22)])
        color = color + (xyz[:, 1:2] - y0) * .22
        return gaussian_rows(xyz, [spacing * .56, spacing * .56, .065], color, .97)

    x0 = rng.uniform(-.25, .25) if kind != "mixed" else rng.uniform(-.52, -.4)
    y0 = rng.uniform(-.27, .27)
    main = part(x0, y0)
    new = np.empty((0, PARAMS), dtype=np.float32)
    source, target = base.copy(), base.copy()
    if kind in {"remove", "reshape", "mixed", "noop"}:
        source = np.vstack((source, main))
    if kind in {"add", "mixed"}:
        new = main if kind == "add" else part(rng.uniform(.39, .53), -y0)
        target = np.vstack((target, new))
    if kind == "reshape":
        moved = main.copy()
        moved[:, 0] += .085 * np.sign(.01 + x0)
        moved[:, 2] -= .24
        moved[:, 3:5] += .12
        moved[:, 11:] = [.23, .79, .29]
        target = np.vstack((target, moved))
    if kind == "noop":
        target = source.copy()

    a = {k: v.astype(np.float32) for k, v in patch.unpack(source, camera).items()}
    b = {k: v.astype(np.float32) for k, v in patch.unpack(target, camera).items()}
    before, guide = render(a, camera), render(b, camera)
    support = np.max(np.abs(guide - before), axis=2) > .027
    if kind == "noop":
        u, v = camera.pixels(patch.camera_points(main[:, :3], camera)).T.astype(int)
        support[v, u] = True
    mask = binary_dilation(support, iterations=int(rng.integers(2, 5)))
    return {"source": a, "reference": b, "camera": camera, "side": side, "patch": patch,
            "before": before, "guide": guide, "mask": mask, "base": len(base), "new": new, "kind": kind}


def training_example(seed, size, encoder=None):
    s = scene(seed, size)
    src_ids = np.arange(s["base"], len(s["source"]["positions"]))
    updated = np.stack((src_ids, src_ids), axis=-1) if s["kind"] == "reshape" else []
    deleted = src_ids if s["kind"] in {"remove", "mixed"} else []
    births = np.arange(s["base"], s["base"] + len(s["new"]))
    example = labeled(s["source"], s["reference"], s["camera"], s["patch"], s["before"], s["guide"],
                      s["mask"], size, updated, deleted, births)
    if encoder is not None:
        example["image_prior"] = encoder(s["before"], s["guide"], s["mask"])
    return example

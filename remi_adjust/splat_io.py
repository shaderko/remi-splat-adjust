"""Browser point previews and archive/Web coordinate conversion."""

import json
from pathlib import Path

import numpy as np

from .data import SH0

# Archive is Z-up. Web preview is Y-up: (x, y, z) -> (x, z, -y).
ARCHIVE_TO_WEB = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


def web_points(arrays):
    positions = np.asarray(arrays["positions"], dtype=np.float64)
    web = np.stack((positions[:, 0], positions[:, 2], -positions[:, 1]), axis=1)
    colors = np.clip(.5 + SH0 * arrays["sh_dc"], 0, 1)
    return web.astype(np.float32), colors.astype(np.float32)


def write_web_points(arrays, folder):
    web, colors = web_points(arrays)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = np.concatenate((web, colors), axis=1).astype(np.float32)
    (folder / "points.bin").write_bytes(data.tobytes())
    lo, hi = web.min(axis=0), web.max(axis=0)
    center = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo) / 2)
    meta = {"count": len(web), "size": float(np.median(arrays["scales"]) * 2.5),
            "center": center.tolist(), "radius": radius}
    (folder / "points.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def web_view(camera):
    """Three.js world-to-camera matrix for an archive OpenCV camera."""
    return FLIP @ camera.world_to_camera @ np.linalg.inv(ARCHIVE_TO_WEB)


def archive_camera(view_elements, projection_elements, width, height):
    """Convert Three.js view/projection elements (column-major) to an archive camera."""
    view = np.asarray(view_elements, dtype=np.float64).reshape(4, 4).T
    projection = np.asarray(projection_elements, dtype=np.float64).reshape(4, 4).T
    world_to_camera = (FLIP @ view) @ ARCHIVE_TO_WEB
    fx = .5 * width * projection[0, 0]
    fy = .5 * height * projection[1, 1]
    if not np.isfinite([fx, fy]).all() or fx <= 0 or fy <= 0:
        raise ValueError("Invalid browser projection")
    K = np.array([[fx, 0, width / 2], [0, fy, height / 2], [0, 0, 1]], dtype=np.float64)
    from .data import Camera

    return Camera(world_to_camera, K, int(width), int(height))


def initial_web_state(camera, center_web):
    view = web_view(camera)
    return {"view": view.T.flatten().tolist(), "target": list(center_web)}

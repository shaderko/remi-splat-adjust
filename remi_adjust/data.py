"""Remi v1 archive and calibrated local patch coordinates."""

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

SH0 = 0.28209479177387814
WIDTHS = {"positions": 3, "scales": 3, "rotations": 4, "opacities": 0, "sh_dc": 3}
MAX_SPLATS = 262144
PARAMS = 14  # xyz, log sigmas, WXYZ, opacity, RGB DC


def validate(arrays):
    n = len(arrays["positions"])
    if not 0 < n <= MAX_SPLATS:
        raise ValueError(f"Expected 1–{MAX_SPLATS} Gaussians, got {n}")
    if set(arrays) != set(WIDTHS):
        raise ValueError("Expected the Remi v1 Gaussian fields")
    result = {}
    for key, width in WIDTHS.items():
        data = np.asarray(arrays[key], dtype=np.float32)
        if data.shape != ((n, width) if width else (n,)) or not np.isfinite(data).all():
            raise ValueError(f"Invalid Gaussian array: {key}")
        result[key] = data
    if np.any(result["scales"] <= 0) or np.any((result["opacities"] < 0) | (result["opacities"] > 1)):
        raise ValueError("Invalid scale or opacity")
    if not np.allclose(np.linalg.norm(result["rotations"], axis=1), 1, atol=1e-3):
        raise ValueError("Rotations must be unit WXYZ quaternions")
    return result


def load_archive(path):
    with zipfile.ZipFile(path) as archive:
        if sum(item.file_size for item in archive.infolist()) > 32 * 1024 * 1024:
            raise ValueError("Archive exceeds the Remi size limit")
    with np.load(path, allow_pickle=False) as archive:
        if archive["schema"].item() != 1:
            raise ValueError("Expected Remi splats.npz schema 1")
        return validate({key: archive[key] for key in WIDTHS})


def save_archive(path, arrays):
    arrays = validate(arrays)
    with Path(path).open("xb") as stream:
        np.savez(stream, schema=np.array(1, dtype=np.int32), **arrays)


@dataclass(frozen=True)
class Camera:
    world_to_camera: np.ndarray  # OpenCV axes, rigid transform
    K: np.ndarray  # fx,fy,cx,cy; pixel centers at x+.5,y+.5
    width: int
    height: int

    def __post_init__(self):
        if self.world_to_camera.shape != (4, 4) or self.K.shape != (3, 3):
            raise ValueError("Expected a 4x4 world_to_camera and a 3x3 K")
        R = self.world_to_camera[:3, :3]
        if (not np.isfinite(self.world_to_camera).all() or not np.isfinite(self.K).all()
                or not np.allclose(self.world_to_camera[3], [0, 0, 0, 1])
                or not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or np.linalg.det(R) < 0
                or not np.allclose(self.K[2], [0, 0, 1])
                or min(self.K[0, 0], self.K[1, 1], self.width, self.height) <= 0):
            raise ValueError("Expected a rigid OpenCV camera and positive pinhole intrinsics")

    @property
    def R(self):
        return self.world_to_camera[:3, :3]

    def camera_points(self, xyz):
        return xyz @ self.R.T + self.world_to_camera[:3, 3]

    def pixels(self, cam_xyz):
        p = cam_xyz @ self.K.T
        return p[..., :2] / np.maximum(p[..., 2:], 1e-6)

    def grid_uv(self, cam_xyz):
        uv = 2 * self.pixels(cam_xyz) / [self.width, self.height] - 1
        return np.where(cam_xyz[..., 2:] > 1e-6, uv, 2).clip(-2, 2).astype(np.float32)

    def json(self):
        return {"world_to_camera": self.world_to_camera.tolist(), "K": self.K.tolist(),
                "width": self.width, "height": self.height}


@dataclass(frozen=True)
class Patch:
    center: np.ndarray  # world coordinates of the editable volume center
    half_size: float

    def __post_init__(self):
        if (self.center.shape != (3,) or not np.isfinite(self.center).all()
                or not np.isfinite(self.half_size) or self.half_size <= 0):
            raise ValueError("Expected a finite patch center and positive half_size")

    def pack(self, arrays, camera, ids):
        xyz = ((arrays["positions"][ids] - self.center) @ camera.R.T) / self.half_size
        q = arrays["rotations"][ids]
        if len(q):
            q = (Rotation.from_matrix(camera.R) * Rotation.from_quat(
                q, scalar_first=True)).as_quat(canonical=True, scalar_first=True)
        return np.column_stack((xyz, np.log(arrays["scales"][ids] / self.half_size), q,
                                arrays["opacities"][ids], .5 + SH0 * arrays["sh_dc"][ids])).astype(np.float32)

    def unpack(self, rows, camera):
        q = rows[:, 6:10]
        if len(q):
            q = (Rotation.from_matrix(camera.R).inv() * Rotation.from_quat(
                q, scalar_first=True)).as_quat(canonical=True, scalar_first=True)
        return {"positions": rows[:, :3] * self.half_size @ camera.R + self.center,
                "scales": np.exp(rows[:, 3:6]) * self.half_size, "rotations": q,
                "opacities": rows[:, 10], "sh_dc": (rows[:, 11:14] - .5) / SH0}

    def camera_points(self, xyz, camera):
        return xyz * self.half_size + camera.camera_points(self.center)


def read_view(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    c, p = raw["camera"], raw["patch"]
    return (Camera(np.array(c["world_to_camera"]), np.array(c["K"]), int(c["width"]), int(c["height"])),
            Patch(np.array(p["center"]), float(p["half_size"])))


def load_rgb(path):
    with Image.open(path) as im:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        return np.asarray(Image.alpha_composite(bg, im).convert("RGB"), dtype=np.float32) / 255


def load_mask(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L")) >= 128


def lattice(size):
    u = (np.arange(size, dtype=np.float32) + .5) * (2 / size) - 1
    z, y, x = np.meshgrid(u, u, u, indexing="ij")
    return np.stack((x, y, z), axis=-1).reshape(-1, 3)


def cell_ids(xyz, size):
    x, y, z = np.floor((xyz + 1) * (size / 2)).astype(np.int64).clip(0, size - 1).T
    return (z * size + y) * size + x


def eligible(xyz, patch, camera, mask):
    cam = patch.camera_points(xyz, camera)
    uv = camera.grid_uv(cam)
    x = np.floor((uv[:, 0] + 1) * camera.width / 2).astype(int).clip(0, camera.width - 1)
    y = np.floor((uv[:, 1] + 1) * camera.height / 2).astype(int).clip(0, camera.height - 1)
    return ((np.abs(xyz) < 1).all(axis=1) & (cam[:, 2] > 1e-6)
            & (uv >= -1).all(axis=1) & (uv < 1).all(axis=1) & mask[y, x])


def prepare(arrays, camera, patch, before, edited, mask, size):
    """All points in the box inform the model; only eligible points can change."""
    if before.shape != (camera.height, camera.width, 3) or edited.shape != before.shape:
        raise ValueError("Before/after images must match the calibrated camera dimensions")
    if mask.shape != before.shape[:2]:
        raise ValueError("Mask must have the same height and width as the images")
    mask = mask.astype(bool)
    xyz = (arrays["positions"] - patch.center) @ camera.R.T / patch.half_size
    ids = np.flatnonzero((np.abs(xyz) < 1).all(axis=1))
    points = patch.pack(arrays, camera, ids)
    grid = lattice(size)
    # Ignore edits outside the region, including image-editor global drift.
    target = np.where(mask[..., None], edited, before)
    image = np.concatenate((before, target, mask[..., None]), axis=2).transpose(2, 0, 1).astype(np.float32)
    if image.shape[1:] != (64, 64):
        image = np.stack([np.asarray(Image.fromarray(channel).resize((64, 64), Image.Resampling.BILINEAR))
                          for channel in image])
    return {"ids": ids, "points": points, "p_cells": cell_ids(points[:, :3], size),
            "p_uv": camera.grid_uv(patch.camera_points(points[:, :3], camera)),
            "p_allowed": eligible(points[:, :3], patch, camera, mask),
            "g_uv": camera.grid_uv(patch.camera_points(grid, camera)),
            "g_allowed": eligible(grid, patch, camera, mask),
            "image": image}

"""Local FastAPI app: splat viewport, camera render, FLUX edit, local 3D repair."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Annotated

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from scipy.ndimage import binary_dilation, label

from .data import load_archive, load_rgb, read_view, save_archive
from .partgen import PartGenerator, generate, prepare, preview
from .splat_io import archive_camera, initial_web_state, write_web_points
from .synthetic import orbit, render

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "remi_adjust" / "static"
CHECKPOINT = ROOT / "examples" / "new-part-pilot" / "partgen.pt"
SESSIONS = {}
MAX_UPLOAD = 64 * 1024 * 1024


def _url(session, name):
    return f"/api/session/{session['id']}/{name}"


def _file(session, name):
    path = session["dir"] / name
    if not path.is_file():
        raise HTTPException(404, f"Missing {name}")
    return FileResponse(path)


def _state(session):
    source = session["source"]
    active = session.get("edited") or source
    points_name = "edited-points" if session.get("edited") else "source-points"
    meta_path = session["dir"] / points_name / "points.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    camera = session.get("camera")
    web = initial_web_state(camera, meta["center"]) if camera else None
    default = session.get("default_camera")
    web_default = initial_web_state(default, meta["center"]) if default else None
    return {
        "session": session["id"],
        "count": len(active["positions"]),
        "source_count": len(source["positions"]),
        "added": len(active["positions"]) - len(source["positions"]),
        "points_url": _url(session, f"{points_name}/points.json"),
        "points_bin": _url(session, f"{points_name}/points.bin"),
        "render_url": _url(session, "render.png") if session.get("render") else None,
        "guide_url": _url(session, "guide.png") if session.get("guide") else None,
        "edited_url": _url(session, "edited.npz") if session.get("edited") else None,
        "preview_url": _url(session, "preview.png") if session.get("preview") else None,
        "initial_camera": web,
        "default_camera": web_default,
        "status": session.get("status", "Ready"),
    }


def _session(arrays, folder, name="source.npz"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_archive(folder / name, arrays)
    sid = uuid.uuid4().hex[:12]
    visible = arrays["opacities"] > .1
    points = arrays["positions"][visible] if visible.any() else arrays["positions"]
    lo, hi = np.quantile(points, [.02, .98], axis=0)
    center = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo) / 2)
    camera = orbit(center, .6, .25, max(radius * 2.8, 1e-3), 512, 512 * 1.12)
    session = {"id": sid, "dir": folder, "source": arrays, "edited": None, "camera": camera,
               "default_camera": camera, "render": None, "guide": None, "preview": None, "status": "Ready"}
    write_web_points(arrays, folder / "source-points")
    SESSIONS[sid] = session
    return _state(session)


def _remi_paths():
    addon = os.environ.get("REMI_ADDON")
    models = os.environ.get("REMI_MODELS")
    if addon and models:
        return Path(addon), Path(models)
    appdata = Path(os.environ.get("APPDATA", ""))
    configs = sorted((appdata / "Blender Foundation" / "Blender").glob("*/config/remi-generation.json"),
                     key=lambda p: p.parent.parent.name, reverse=True)
    for config in configs:
        data = json.loads(config.read_text(encoding="utf-8"))
        candidate = config.parent.parent / "extensions/user_default/remi"
        if (candidate / "integrations/idol/runtime.py").is_file() and data.get("models"):
            return candidate, Path(data["models"])
    raise HTTPException(400, "Local IDOL not found. Set REMI_ADDON and REMI_MODELS, or upload a splats.npz.")


def _subprocess_env():
    paths = [str(ROOT)]
    local = ROOT / "runs" / "idol-deps"
    if local.is_dir():
        paths.append(str(local))
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(paths + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    return env


class RenderRequest(BaseModel):
    view: list[float]
    projection: list[float]
    width: int = 512
    height: int = 512


class FluxRequest(BaseModel):
    prompt: str
    steps: int = 10
    seed: int = 7


class ApplyRequest(BaseModel):
    threshold: float = .5
    mask_threshold: float = .15
    dilation: int = 2
    largest_component: bool = True


def create_app():
    app = FastAPI(title="Remi Splat Adjust")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.post("/api/upload/splat")
    def upload_splat(file: Annotated[UploadFile, File()]):
        if not file.filename.lower().endswith(".npz"):
            raise HTTPException(400, "Upload a Remi splats.npz")
        folder = Path(tempfile.mkdtemp(prefix="remi-web-"))
        path = folder / "upload.npz"
        path.write_bytes(file.file.read(MAX_UPLOAD + 1))
        if path.stat().st_size > MAX_UPLOAD:
            raise HTTPException(413, "Splat archive is too large")
        return _session(load_archive(path), folder)

    @app.post("/api/demo")
    def demo():
        folder = Path(tempfile.mkdtemp(prefix="remi-web-"))
        source = load_archive(ROOT / "examples/idol-patch-pilot/mushroom-source.npz")
        data = _session(source, folder)
        session = SESSIONS[data["session"]]
        camera, _ = read_view(ROOT / "examples/idol-patch-pilot/view.json")
        shutil.copyfile(ROOT / "examples/new-part-pilot/before-synthetic.png", folder / "render.png")
        shutil.copyfile(ROOT / "examples/new-part-pilot/flux-knob-80.png", folder / "guide.png")
        session["camera"] = camera
        session["render"] = folder / "render.png"
        session["guide"] = folder / "guide.png"
        session["status"] = "Example edit loaded"
        return _state(session)

    @app.post("/api/upload/image")
    def upload_image(file: Annotated[UploadFile, File()]):
        if not file.filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            raise HTTPException(400, "Upload a PNG, JPEG, or WebP image")
        addon, models = _remi_paths()
        folder = Path(tempfile.mkdtemp(prefix="remi-web-"))
        image = folder / "input" / Path(file.filename).name
        image.parent.mkdir()
        image.write_bytes(file.file.read(MAX_UPLOAD + 1))
        out = folder / "idol"
        cmd = [sys.executable, "-m", "remi_adjust.idol_cache", "--remi-addon", str(addon),
               "--remi-models", str(models), "--image", str(image), "--out", str(out),
               "--steps", "12", "--count", "65536", "--proposals", "256"]
        result = subprocess.run(cmd, check=False, cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True, timeout=900)
        if result.returncode:
            raise HTTPException(500, f"IDOL generation failed: {result.stderr[-2000:]}")
        produced = next(out.glob("*/splats.npz"), None)
        if produced is None:
            raise HTTPException(500, "IDOL did not produce splats.npz")
        return _session(load_archive(produced), folder)

    @app.get("/api/session/{sid}/{points_name}/points.json")
    def points_json(sid: str, points_name: str):
        if points_name not in ("source-points", "edited-points") or sid not in SESSIONS:
            raise HTTPException(404, "Unknown point set")
        return _file(SESSIONS[sid], f"{points_name}/points.json")

    @app.get("/api/session/{sid}/{points_name}/points.bin")
    def points_bin(sid: str, points_name: str):
        if points_name not in ("source-points", "edited-points") or sid not in SESSIONS:
            raise HTTPException(404, "Unknown point set")
        return _file(SESSIONS[sid], f"{points_name}/points.bin")

    @app.get("/api/session/{sid}/render.png")
    def render_png(sid: str):
        return _file(SESSIONS[sid], "render.png")

    @app.get("/api/session/{sid}/guide.png")
    def guide_png(sid: str):
        return _file(SESSIONS[sid], "guide.png")

    @app.get("/api/session/{sid}/preview.png")
    def preview_png(sid: str):
        return _file(SESSIONS[sid], "preview.png")

    @app.get("/api/session/{sid}/edited.npz")
    def edited_npz(sid: str):
        return _file(SESSIONS[sid], "edited.npz")

    @app.get("/api/session/{sid}/state")
    def state(sid: str):
        if sid not in SESSIONS:
            raise HTTPException(404, "Unknown session")
        return _state(SESSIONS[sid])

    @app.post("/api/session/{sid}/render")
    def render_view(sid: str, request: RenderRequest):
        session = SESSIONS.get(sid)
        if session is None:
            raise HTTPException(404, "Unknown session")
        if len(request.view) != 16 or len(request.projection) != 16:
            raise HTTPException(400, "Camera matrices must have 16 elements")
        if not 64 <= request.width <= 2048 or not 64 <= request.height <= 2048:
            raise HTTPException(400, "Render size must be between 64 and 2048")
        camera = archive_camera(request.view, request.projection, request.width, request.height)
        image = render(session.get("edited") or session["source"], camera)
        Image.fromarray((image.clip(0, 1) * 255 + .5).astype(np.uint8)).save(session["dir"] / "render.png")
        session["camera"] = camera
        session["render"] = session["dir"] / "render.png"
        session["status"] = "Rendered"
        return _state(session)

    @app.post("/api/session/{sid}/flux")
    def flux_edit(sid: str, request: FluxRequest):
        session = SESSIONS.get(sid)
        if session is None:
            raise HTTPException(404, "Unknown session")
        if not session.get("render"):
            raise HTTPException(400, "Render a view before running the image editor")
        if not request.prompt.strip():
            raise HTTPException(400, "Enter an edit prompt")
        out = session["dir"] / "guide.png"
        out.unlink(missing_ok=True)
        session["guide"] = None
        cmd = [sys.executable, str(ROOT / "scripts/flux_edit.py"), "--image", str(session["render"]),
               "--prompt", request.prompt, "--out", str(out), "--steps", str(max(1, min(50, request.steps))),
               "--seed", str(request.seed)]
        result = subprocess.run(cmd, check=False, cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True, timeout=1800)
        if result.returncode:
            raise HTTPException(500, f"FLUX failed: {result.stderr[-2000:]}")
        session["guide"] = out
        session["status"] = "Image edited"
        return _state(session)

    @app.post("/api/session/{sid}/apply")
    def apply_edit(sid: str, request: ApplyRequest):
        session = SESSIONS.get(sid)
        if session is None:
            raise HTTPException(404, "Unknown session")
        if not session.get("render") or not session.get("guide"):
            raise HTTPException(400, "Render a view and run the image editor first")
        camera = session["camera"]
        before = load_rgb(session["render"])
        guide = load_rgb(session["guide"])
        if before.shape != guide.shape:
            image = Image.open(session["guide"]).convert("RGB").resize((camera.width, camera.height), Image.Resampling.LANCZOS)
            guide = np.asarray(image, dtype=np.float32) / 255
        mask = np.max(np.abs(guide - before), axis=-1) > request.mask_threshold
        if request.largest_component and mask.any():
            components, count = label(mask)
            if count > 1:
                sizes = np.bincount(components.ravel())
                sizes[0] = 0
                mask = components == sizes.argmax()
        mask = binary_dilation(mask, iterations=max(0, min(12, request.dilation)))
        if not mask.any():
            raise HTTPException(400, "No changed pixels found; lower the mask threshold or edit the image")
        prepared = prepare(session["source"], camera, before, guide, mask)
        if prepared is None:
            raise HTTPException(400, "The edit is outside the usable source surface")
        payload = torch_load(CHECKPOINT)
        model = PartGenerator(payload["layers"], payload["width"])
        model.load_state_dict(payload["state_dict"])
        model.eval()
        result, report = generate(model, prepared, session["source"], request.threshold)
        (session["dir"] / "edited.npz").unlink(missing_ok=True)
        save_archive(session["dir"] / "edited.npz", result)
        session["edited"] = result
        write_web_points(result, session["dir"] / "edited-points")
        view_path = session["dir"] / "view.json"
        view_path.write_text(json.dumps({"camera": camera.json()}), encoding="utf-8")
        # A nearby second camera makes the limitation visible in the preview.
        positions = session["source"]["positions"]
        lo, hi = np.quantile(positions, [.02, .98], axis=0)
        center = (lo + hi) / 2
        c2w = np.linalg.inv(camera.world_to_camera)
        offset = c2w[:3, 3] - center
        dist = float(np.linalg.norm(offset))
        az = np.arctan2(offset[0], -offset[1])
        el = np.arcsin(np.clip(offset[2] / max(dist, 1e-6), -1, 1))
        side = orbit(center, az + .6, el + .1, dist, camera.width, camera.K[0, 0])
        view_path.write_text(json.dumps({"camera": camera.json(), "validation_camera": side.json()}), encoding="utf-8")
        preview(session["dir"] / "preview.png", session["source"], result, before, guide, camera, view_path)
        session["preview"] = session["dir"] / "preview.png"
        session["status"] = f"Added {len(result['positions']) - len(session['source']['positions'])} Gaussians"
        return dict(_state(session), report=report)

    @app.post("/api/session/{sid}/reset")
    def reset(sid: str):
        session = SESSIONS.get(sid)
        if session is None:
            raise HTTPException(404, "Unknown session")
        session["edited"] = None
        session["preview"] = None
        session["status"] = "Reset to source"
        return _state(session)

    return app


def torch_load(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


app = create_app()


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

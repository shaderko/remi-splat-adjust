"""Render two Remi archives from their calibrated held-out camera in Blender 5.3."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("remi-addon", "source", "repaired", "view", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    args = p.parse_args(argv)
    data = json.loads(args.view.read_text(encoding="utf-8"))["validation_camera"]
    w, h = data["width"], data["height"]
    K = data["K"]
    if w != h or K[0][0] != K[1][1] or K[0][2] != w / 2 or K[1][2] != h / 2 or K[0][1] != 0:
        p.error("The native smoke renderer requires a centered, square camera with no skew")
    args.out.mkdir(parents=True, exist_ok=False)
    addon = args.remi_addon.resolve()
    spec = importlib.util.spec_from_file_location("remi", addon / "__init__.py", submodule_search_locations=[str(addon)])
    remi = importlib.util.module_from_spec(spec)
    sys.modules["remi"] = remi
    spec.loader.exec_module(remi)
    from remi.blender.gaussian_splats import import_splats

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene = bpy.context.scene
    lens = bpy.data.cameras.new("Held-out camera")
    lens.sensor_fit = "HORIZONTAL"
    lens.lens = float(K[0][0] * lens.sensor_width / w)
    lens.clip_start = .001
    cam = bpy.data.objects.new("Held-out camera", lens)
    scene.collection.objects.link(cam)
    cam.matrix_world = Matrix(data["world_to_camera"]).inverted() @ Matrix.Diagonal((1, -1, -1, 1))
    scene.camera = cam
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    for name in ("source", "repaired"):
        obj = import_splats(bpy.context, getattr(args, name))
        if obj.type != "POINTCLOUD" or obj.data.type != "GAUSSIAN_SPLAT":
            raise RuntimeError("Native Gaussian support unavailable in this Blender build")
        scene.render.filepath = str((args.out / f"{name}.png").resolve())
        bpy.ops.render.render(write_still=True)
        print(f"{name}: {len(obj.data.points)} native Gaussian points", flush=True)
        bpy.data.objects.remove(obj, do_unlink=True)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])

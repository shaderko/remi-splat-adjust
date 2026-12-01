"""Save before, requested, and repaired renders from two viewpoints."""

import json
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data import save_archive
from .infer import edit
from .synthetic import render, scene


def as_image(rgb):
    if rgb.dtype == bool:
        return Image.fromarray(rgb.astype(np.uint8) * 255)
    return Image.fromarray((rgb.clip(0, 1) * 255 + .5).astype(np.uint8))


def render_error(before, edited, target):
    region = np.max(np.abs(target - before), axis=-1) > .027

    def mae(a, b, where):
        return float(np.abs(a[where] - b[where]).mean()) if where.any() else 0.

    return {"input_mae": mae(target, before, region), "output_mae": mae(target, edited, region),
            "outside_error_mae": mae(target, edited, ~region)}


def run_demo(model, folder, seed, options):
    folder.mkdir(parents=True, exist_ok=False)
    cases = ("add", "remove", "reshape", "mixed", "noop")
    labels = ("Source", "Edited guide", "Model output", "Second view: source", "Second view: output", "Second view: target")
    tile = 155
    sheet = Image.new("RGB", (6 * tile + 98, 42 + (tile + 4) * len(cases)), "#f2f4f8")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=13)
    for i, label in enumerate(labels):
        draw.text((94 + i * tile, 15), label, font=font, fill="#183049")
    for i, kind in enumerate(cases):
        s = scene(seed + i, model.size, kind)
        target = folder / kind
        target.mkdir()
        started = perf_counter()
        output, edit_report = edit(model, s["source"], s["camera"], s["patch"], s["before"], s["guide"], s["mask"], **options)
        latency_ms = (perf_counter() - started) * 1000
        prediction = render(output, s["camera"])
        side_src = render(s["source"], s["side"])
        side_out = render(output, s["side"])
        side_ref = render(s["reference"], s["side"])
        imgs = {"before": s["before"], "guide": s["guide"], "prediction": prediction,
                "side_before": side_src, "side_prediction": side_out, "side_reference": side_ref}
        y = 42 + i * (tile + 4)
        draw.text((12, y + 67), kind.upper(), font=font, fill="#183049")
        for col, (name, image) in enumerate(imgs.items()):
            image = as_image(image)
            image.save(target / f"{name}.png")
            sheet.paste(image.resize((tile - 3, tile - 3), Image.Resampling.BICUBIC), (94 + col * tile, y))
        as_image(s["mask"]).save(target / "mask.png")
        view = {"camera": s["camera"].json(), "patch": {"center": s["patch"].center.tolist(), "half_size": s["patch"].half_size}}
        (target / "view.json").write_text(json.dumps(view, indent=2), encoding="utf-8")
        save_archive(target / "splats.npz", s["source"])
        save_archive(target / "reference.npz", s["reference"])
        save_archive(target / "repaired.npz", output)
        report = dict(edit_report, edit_ms=latency_ms, guide_view=render_error(s["before"], prediction, s["guide"]),
                      second_view=render_error(side_src, side_out, side_ref))
        (target / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"{kind:7s}: update {len(report['updated_ids']):2}, delete {len(report['deleted_ids']):2}, "
              f"birth {len(report['new_cells']):2}, second-view MAE {report['second_view']['input_mae']:.3f} "
              f"-> {report['second_view']['output_mae']:.3f}")
    sheet.save(folder / "comparison.png")
    print(f"Saved renders and Remi splats to {folder}")

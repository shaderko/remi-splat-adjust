"""Evaluate repair on bootstrapped pairs from both the guide and a held-out camera."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import (
    Camera,
    cell_ids,
    load_archive,
    load_mask,
    load_rgb,
    read_view,
    save_archive,
)
from .demo import as_image, render_error
from .infer import edit, load_model
from .prior import add_encoder_args, encoder_from_args
from .synthetic import render


def score_ids(predicted, reference):
    actual, expected = set(predicted), set(reference)
    return {"correct": len(actual & expected), "predicted": len(actual), "expected": len(expected)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add_encoder_args(p)
    args = p.parse_args(argv)
    torch.set_num_threads(4)
    model = load_model(args.checkpoint, args.device)
    encoder = encoder_from_args(args, p, expected=model.prior_tag, required=bool(model.prior_tag))
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.pairs.read_text(encoding="utf-8"))
    metrics = []
    for i, row in enumerate(manifest):
        files = {key: args.pairs.parent / row[key] for key in ("source", "target", "before", "guide", "mask", "view")}
        camera, patch = read_view(files["view"])
        c = json.loads(files["view"].read_text(encoding="utf-8"))["validation_camera"]
        second = Camera(np.asarray(c["world_to_camera"]), np.asarray(c["K"]), c["width"], c["height"])
        source, target = load_archive(files["source"]), load_archive(files["target"])
        before, guide, mask = load_rgb(files["before"]), load_rgb(files["guide"]), load_mask(files["mask"])
        started = perf_counter()
        result, report = edit(model, source, camera, patch, before, guide, mask, encoder=encoder)
        latency_ms = (perf_counter() - started) * 1000
        first_output = render(result, camera)
        s_before, s_guide, s_result = (render(x, second) for x in (source, target, result))
        folder = args.out / f"{i:04d}"
        folder.mkdir()
        for name, image in (("before", before), ("guide", guide), ("prediction", first_output),
                            ("side_before", s_before), ("side_guide", s_guide), ("side_prediction", s_result)):
            as_image(image).save(folder / f"{name}.png")
        save_archive(folder / "repaired.npz", result)
        birth_xyz = patch.pack(target, camera, np.asarray(row["births"], dtype=np.int64))[:, :3]
        operations = {
            "delete": score_ids(report["deleted_ids"], row["deleted"]),
            "update": score_ids(report["updated_ids"], (a for a, _ in row["updated"])),
            "birth_cells": score_ids(report["new_cells"], cell_ids(birth_xyz, model.size)),
        }
        entry = dict(report, case=row.get("artifact", f"pair{i}"), edit_ms=latency_ms,
                     operation_counts=operations, guide_view=render_error(before, first_output, guide),
                     second_view=render_error(s_before, s_result, s_guide))
        (folder / "report.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
        metrics.append(entry)
        error = entry["second_view"]
        print(f"{i:04d} {entry['case']}: second-view MAE {error['input_mae']:.4f} -> {error['output_mae']:.4f}", flush=True)
    (args.out / "report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Use a trained local splat editor; no image-generation service is required."""

import argparse
import json
from pathlib import Path

import torch

from .data import load_archive, load_mask, load_rgb, read_view, save_archive
from .infer import edit, load_model
from .prior import add_encoder_args, encoder_from_args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    apply = sub.add_parser("edit", help="Apply a calibrated image edit to a Remi archive")
    demo = sub.add_parser("demo", help="Run the editor on held-out procedural scenes")
    for p in (apply, demo):
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True, help="New output directory")
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--threshold", type=float, default=.65)
        p.add_argument("--max-new", type=int, default=512)
        add_encoder_args(p)
    for key in ("splat", "before", "guide", "mask", "view"):
        apply.add_argument(f"--{key}", type=Path, required=True)
    demo.add_argument("--seed", type=int, default=38291)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")
    if not 0 < args.threshold <= 1 or args.max_new < 0:
        parser.error("Expected a threshold in (0,1] and a nonnegative birth budget")
    torch.set_num_threads(4)
    model = load_model(args.checkpoint, args.device)
    if not model.prior_tag and (args.remi_addon or args.remi_models):
        parser.error("This checkpoint does not use a frozen DINO encoder")
    encoder = encoder_from_args(args, parser, expected=model.prior_tag, required=bool(model.prior_tag))
    options = {"threshold": args.threshold, "max_new": args.max_new, "encoder": encoder}
    if args.command == "demo":
        from .demo import run_demo
        run_demo(model, args.out, args.seed, options)
        return
    camera, patch = read_view(args.view)
    output, report = edit(model, load_archive(args.splat), camera, patch,
                          load_rgb(args.before), load_rgb(args.guide), load_mask(args.mask), **options)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "splats.npz"
    save_archive(path, output)
    (args.out / "edit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{path}: {len(report['updated_ids'])} updated, {len(report['deleted_ids'])} deleted, "
          f"{len(report['new_cells'])} added")


if __name__ == "__main__":
    main()

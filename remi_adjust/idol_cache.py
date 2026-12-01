"""Capture IDOL's original latent and a separately sampled frozen 3D proposal bank."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from .data import save_archive
from .prior import sha256


def as_arrays(g):
    return {"positions": g.xyz.float().cpu().numpy(), "rotations": g.rotation.float().cpu().numpy(),
            "scales": g.scaling.float().cpu().numpy(), "opacities": g.opacity[:, 0].float().cpu().numpy(),
            "sh_dc": g.features_dc[:, 0].float().cpu().numpy()}


def load_idol(addon, bundle):
    # Use the installed runtime's offline paths and integrity checks, without changing Remi files.
    if not (addon / "integrations/idol/runtime.py").is_file():
        raise FileNotFoundError("Expected the installed Remi add-on with the local IDOL integration")
    sys.path.insert(0, str(addon.resolve()))
    from integrations.idol.runtime import IdolGenerator

    with TemporaryDirectory(prefix="remi-idol-status-") as temporary:
        return IdolGenerator(bundle.resolve(), status_output=Path(temporary)).pipeline


@torch.inference_mode()
def capture(pipeline, image, seed, steps, count, proposals):
    latent_cache = []

    def observe(_module, inputs):
        latent_cache.append(inputs[1].detach())

    handle = pipeline.decoder_gs.register_forward_pre_hook(observe)
    try:
        generated = pipeline(str(image), mode="synthetic", seed=seed, steps=steps, num_gaussians=count)
    finally:
        handle.remove()
    if len(latent_cache) != 1:
        raise RuntimeError("IDOL decoder did not receive exactly one generation latent")
    [latent] = latent_cache
    if latent.shape != (1, 8192, 16) or not torch.isfinite(latent).all().item():
        raise RuntimeError(f"Unsupported IDOL latent: {tuple(latent.shape)}")
    # Distinct seed and sampling call: the proposal bank must not replay teacher Gaussian rows.
    torch.manual_seed(seed + 100_003)
    decoder = pipeline.decoder_gs
    per_anchor = decoder.rep_config["num_gaussians"]
    anchors = pipeline.decoder.sample(pipeline.decoder, latent, num_points=proposals,
                                      level=pipeline.config["max_voxel_level"])
    raw = decoder(anchors, latent)
    decoded = decoder.to_representation(anchors, raw)[0]
    if len(decoded.xyz) != proposals * per_anchor:
        raise RuntimeError("Decoded proposal count does not match the anchor bank")
    return generated, latent, anchors, raw, decoded, per_anchor


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--remi-addon", type=Path, required=True)
    p.add_argument("--remi-models", type=Path, required=True)
    p.add_argument("--image", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--count", type=int, default=32768)
    p.add_argument("--proposals", type=int, default=2048)
    p.add_argument("--seed", type=int, default=71)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        p.error("The local Remi IDOL runtime requires CUDA")
    if args.count not in (32768, 65536, 131072, 262144) or not 1 <= args.proposals <= 8192 or not 1 <= args.steps <= 100:
        p.error("Unsupported Gaussian count, proposal count, or sampling steps")
    if args.out.exists() or any(not x.is_file() for x in args.image):
        p.error("Use a new output directory and existing input images")
    stems = [x.stem for x in args.image]
    if len(stems) != len(set(stems)):
        p.error("Input filenames must have distinct stems")
    torch.set_num_threads(4)
    print("Loading local IDOL (offline)", flush=True)
    pipeline = load_idol(args.remi_addon, args.remi_models)
    args.out.mkdir(parents=True, exist_ok=False)
    for i, image in enumerate(args.image):
        started = perf_counter()
        seed = args.seed + i
        generated, latent, anchors, raw, decoded, per_anchor = capture(
            pipeline, image, seed, args.steps, args.count, args.proposals)
        folder = args.out / image.stem
        folder.mkdir()
        save_archive(folder / "splats.npz", as_arrays(generated.gaussian))
        save_archive(folder / "proposals.npz", as_arrays(decoded))
        np.savez(folder / "latent.npz", latent=latent.float().cpu().numpy(),
                 anchors=anchors[0].float().cpu().numpy(), payload=raw[0].float().cpu().numpy())
        generated.preprocessed_image.save(folder / "input.png")
        (folder / "meta.json").write_text(json.dumps({"image_sha256": sha256(image), "seed": seed,
            "proposal_seed": seed + 100_003, "source_archive_sha256": sha256(folder / "splats.npz"),
            "steps": args.steps, "backend": "remi-idol", "gaussians_per_anchor": per_anchor,
            "proposal_decode": "independent-frozen-idol-v1",
            "elapsed_s": perf_counter() - started}, indent=2), encoding="utf-8")
        print(f"{image.stem}: latent {tuple(latent.shape)}, {len(decoded.xyz):,} independent proposals "
              f"({perf_counter() - started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

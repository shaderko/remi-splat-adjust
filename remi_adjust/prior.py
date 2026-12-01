"""Frozen vision features from the installed TripoSplat/IDOL model bundle."""

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

DINO_CHANNELS = 1280
DINO_RESOLUTION = 192


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class RemiDino:
    """Loads trusted Remi vendor code and local weights, without a hub or download."""

    def __init__(self, addon, bundle, device, expected=None):
        src = Path(addon) / "integrations/triposplat/vendor/model.py"
        weights = Path(bundle) / "ckpts/clip_vision/dino_v3_vit_h.safetensors"
        if not src.is_file() or not weights.is_file():
            raise FileNotFoundError(f"Need installed Remi vendor source and DINO weights: {src}, {weights}")
        self.tag = {"kind": "remi-dinov3-vith16", "size": DINO_RESOLUTION,
                    "source_sha256": sha256(src), "weights_sha256": sha256(weights)}
        if expected is not None and self.tag != expected:
            raise ValueError("Installed DINO source or weights do not match this editor checkpoint")
        self.device = torch.device(device)
        self.dtype = (torch.bfloat16 if self.device.type == "cuda" and
                      torch.cuda.is_bf16_supported() else torch.float32)
        spec = importlib.util.spec_from_file_location("_remi_dino_model", src)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.DinoV3ViT()
        model.load_safetensors(str(weights))
        self.encoder = model.requires_grad_(False).eval().to(self.device, self.dtype)

    @torch.inference_mode()
    def __call__(self, before, guide, mask):
        if before.shape != guide.shape or before.shape[:2] != mask.shape:
            raise ValueError("DINO conditioning images and mask must be pixel-aligned")
        guide = np.where(mask.astype(bool)[..., None], guide, before)
        pixels = torch.from_numpy(np.stack((before, guide))).permute(0, 3, 1, 2).to(self.device)
        # Resize the entire calibrated raster; do not perform the generator's recrop.
        pixels = F.interpolate(pixels, (DINO_RESOLUTION,) * 2, mode="bilinear", align_corners=False, antialias=True)
        mean = pixels.new_tensor([.485, .456, .406])[None, :, None, None]
        std = pixels.new_tensor([.229, .224, .225])[None, :, None, None]
        tokens = self.encoder(pixel_values=((pixels - mean) / std).to(self.dtype))
        patches = tokens[:, 1 + self.encoder.num_register_tokens:]
        patches = F.layer_norm(patches.float(), (DINO_CHANNELS,))
        side = DINO_RESOLUTION // self.encoder.patch_size
        return patches.transpose(1, 2).reshape(2, DINO_CHANNELS, side, side).contiguous().cpu().numpy().astype(np.float16)


def add_encoder_args(parser):
    parser.add_argument("--remi-addon", type=Path, help="Trusted installed Remi add-on (frozen DINO code)")
    parser.add_argument("--remi-models", type=Path, help="Remi generator model bundle (frozen DINO weights)")


def encoder_from_args(args, parser, *, expected=None, required=False):
    if bool(args.remi_addon) != bool(args.remi_models) or (required and not args.remi_addon):
        parser.error("Supply both --remi-addon and --remi-models for frozen DINO conditioning")
    if args.remi_addon:
        return RemiDino(args.remi_addon, args.remi_models, args.device, expected)
    return None

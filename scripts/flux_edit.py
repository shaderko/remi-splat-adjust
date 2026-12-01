"""Edit a render locally with FLUX.2 Klein, keeping the camera and framing.

Install the optional stack in the same Python environment as the editor:
    pip install -e ".[flux]"
The first run downloads the public FLUX.2 Klein 4B weights from Hugging Face.
"""

import argparse
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="black-forest-labs/FLUX.2-klein-4B")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if args.out.exists():
        p.error("Use a new output path")
    if args.size < 256 or args.size % 16 or args.steps < 1:
        p.error("Use a size >= 256 divisible by 16 and at least one step")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA was requested but is not available")
    torch.set_num_threads(4)
    pipe = Flux2KleinPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    if args.device == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(args.device)
    image = Image.open(args.image).convert("RGB").resize((args.size, args.size), Image.Resampling.LANCZOS)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    output = pipe(image=image, prompt=args.prompt, height=args.size, width=args.size,
                  num_inference_steps=args.steps, guidance_scale=4.0, generator=generator).images[0]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output.save(args.out)
    print(f"Saved {args.out} ({args.size}x{args.size})")


if __name__ == "__main__":
    main()

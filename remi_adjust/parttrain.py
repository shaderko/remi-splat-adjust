"""Train the layered part generator on synthetic attached parts."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .partdata import LAYERS, make_example
from .partgen import PartGenerator, collate, loss_fn


def build(count, start, resolution, cache=None):
    if cache is not None and cache.is_file():
        with np.load(cache, allow_pickle=False) as z:
            image, target, exist = z["image"], z["target"], z["exist"]
        return [{"image": image[i], "target": target[i], "exist": exist[i]} for i in range(len(image))]
    examples, seed = [], start
    while len(examples) < count:
        e = make_example(seed, resolution)
        seed += 1
        if e is not None and e["exist"].sum() >= 8:
            examples.append({"image": e["image"].astype(np.float16),
                             "target": e["target"].astype(np.float16),
                             "exist": e["exist"].astype(np.float16)})
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, image=np.stack([e["image"] for e in examples]),
                            target=np.stack([e["target"] for e in examples]),
                            exist=np.stack([e["exist"] for e in examples]))
    return examples


@torch.inference_mode()
def evaluate(model, examples, device, batch_size):
    model.eval()
    loss = 0.
    tp = fp = fn = 0
    z_error = 0.
    count = 0
    for i in range(0, len(examples), batch_size):
        b = collate(examples[i:i + batch_size])
        b = {k: v.to(device) for k, v in b.items()}
        out = model(b["image"])
        loss += loss_fn(out, b).item()
        pred = out["exist"].sigmoid() >= .5
        ref = b["exist"] >= .5
        tp += (pred & ref).sum().item()
        fp += (pred & ~ref).sum().item()
        fn += (~pred & ref).sum().item()
        if ref.any():
            err = (out["layers"][:, :, 0:1] - b["target"][:, :, 0:1]).abs()
            m = ref[:, :, None]
            z_error += (err * m).sum().item() / m.sum().item()
            count += 1
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return loss / max(1, (len(examples) + batch_size - 1) // batch_size), f1, z_error / max(1, count)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/partgen.pt"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--train-size", type=int, default=900)
    p.add_argument("--val-size", type=int, default=120)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--resolution", type=int, default=96)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--layers", type=int, default=LAYERS)
    p.add_argument("--seed", type=int, default=1201)
    p.add_argument("--lr", type=float, default=.002)
    args = p.parse_args(argv)
    if min(args.steps, args.train_size, args.val_size, args.batch) < 1 or args.resolution < 64:
        p.error("Invalid training settings")
    if args.out.exists():
        p.error(f"Checkpoint already exists: {args.out}")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    started = perf_counter()
    cache = args.out.parent / "partgen-data"
    print("Building synthetic part data", flush=True)
    train = build(args.train_size, args.seed * 1000, args.resolution, cache / "train.npz")
    val = build(args.val_size, args.seed * 1000 + 500_000, args.resolution, cache / "val.npz")
    model = PartGenerator(args.layers, args.width).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * .1)
    rng = np.random.default_rng(args.seed)
    print(f"Training on {args.device} ({sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{len(train)} train / {len(val)} val)", flush=True)
    best = (-1., float("-inf"))
    for step in range(1, args.steps + 1):
        model.train()
        idx = rng.choice(len(train), args.batch, replace=False)
        b = collate([train[i] for i in idx])
        b = {k: v.to(args.device) for k, v in b.items()}
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(b["image"]), b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        schedule.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            val_loss, f1, z_error = evaluate(model, val, args.device, args.batch)
            print(f"{step:4d}/{args.steps} val loss {val_loss:.3f} | exist F1 {f1:.3f} | z MAE {z_error:.3f}", flush=True)
            score = (f1, -z_error)
            if score > best:
                best = score
                args.out.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"schema": 1, "state_dict": model.state_dict(), "layers": args.layers,
                            "width": args.width, "training": "synthetic-parts-v1", "step": step,
                            "val_f1": f1, "val_z_mae": z_error}, args.out)
    print(f"Saved {args.out} in {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()

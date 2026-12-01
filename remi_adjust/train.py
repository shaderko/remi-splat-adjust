"""Train the 3D editor on synthetic or explicitly labeled Remi pairs."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .model import DELETE, UPDATE, Editor, collate, loss_fn
from .pairs import read_pairs
from .prior import add_encoder_args, encoder_from_args
from .synthetic import training_example


@torch.inference_mode()
def evaluate(model, examples, device, batch_size):
    model.eval()
    counts = np.zeros((3, 3), dtype=np.int64)  # tp, predicted, target
    error, steps = 0., 0
    for i in range(0, len(examples), batch_size):
        b = collate(examples[i:i + batch_size], device)
        out = model(b)
        error += loss_fn(out, b).item()
        steps += 1
        prob, choice = out["action"].softmax(-1).max(dim=-1)
        allowed = b["p_allowed"] & b["valid"]
        pairs = [(allowed & (choice == c) & (prob >= .65), allowed & (b["action"] == c))
                 for c in (UPDATE, DELETE)]
        pairs.append((b["g_allowed"] & (out["birth"].sigmoid() >= .65), b["birth"]))
        for j, (pred, ref) in enumerate(pairs):
            counts[j] += [(pred & ref).sum().item(), pred.sum().item(), ref.sum().item()]
    f1 = 2 * counts[:, 0] / (counts[:, 1] + counts[:, 2]).clip(min=1)
    return error / steps, f1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/synthetic.pt"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=700)
    p.add_argument("--train-size", type=int, default=600)
    p.add_argument("--val-size", type=int, default=80)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--grid", type=int, default=12)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--train-pairs", type=Path, help="Labeled training JSON manifest")
    p.add_argument("--val-pairs", type=Path, help="Labeled validation JSON manifest")
    p.add_argument("--init", type=Path, help="Warm-start from an existing editor checkpoint")
    p.add_argument("--lr", type=float, default=.002)
    p.add_argument("--replay-synthetic", type=int, default=0, help="Mix procedural edit examples into labeled training")
    add_encoder_args(p)
    args = p.parse_args(argv)
    if min(args.steps, args.train_size, args.val_size, args.batch, args.threads) < 1:
        p.error("Steps, dataset and batch sizes, and threads must be positive")
    if bool(args.train_pairs) != bool(args.val_pairs):
        p.error("Supply both --train-pairs and --val-pairs, or neither")
    if args.replay_synthetic < 0 or (args.replay_synthetic and (not args.train_pairs or args.grid < 8)):
        p.error("Synthetic replay requires labeled training and --grid >= 8")
    if not np.isfinite(args.lr) or args.lr <= 0:
        p.error("Expected a positive learning rate")
    if args.train_pairs and args.train_pairs.resolve() == args.val_pairs.resolve():
        p.error("Use separate training and validation manifests")
    if not args.train_pairs and args.grid < 8:
        p.error("The synthetic dataset requires --grid >= 8")
    if args.out.exists():
        p.error(f"Checkpoint already exists: {args.out}")
    started = perf_counter()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)
    initial = torch.load(args.init, map_location="cpu", weights_only=True) if args.init else None
    if initial and (initial.get("schema") != 1 or args.grid != initial["size"] or args.width != initial["width"]):
        p.error("The initial checkpoint must match --grid and --width")
    expected = initial.get("prior") if initial else None
    encoder = encoder_from_args(args, p, expected=expected, required=bool(expected))
    model = Editor(args.grid, args.width, encoder.tag if encoder else None).to(args.device)
    if initial:
        warm_prior = encoder is not None and not expected
        keys = model.load_state_dict(initial["state_dict"], strict=not warm_prior)
        if warm_prior and (keys.unexpected_keys or set(keys.missing_keys) != {
                "prior_proj.weight", "prior_proj.bias", "prior_mix.weight", "prior_mix.bias"}):
            raise ValueError(f"Initial checkpoint mismatch: {keys}")
    if args.train_pairs:
        train = list(read_pairs(args.train_pairs, args.grid, encoder))
        val = list(read_pairs(args.val_pairs, args.grid, encoder))
        if args.replay_synthetic:
            begin = (args.seed + 11) * 10_000_000
            train.extend(training_example(begin + i, args.grid, encoder) for i in range(args.replay_synthetic))
        training = "labeled-v1"
    else:
        print(f"Building {args.train_size} training + {args.val_size} held-out scenes", flush=True)
        origin = args.seed * 10_000_000
        train = [training_example(origin + i, args.grid, encoder) for i in range(args.train_size)]
        val = [training_example(origin + args.train_size + i, args.grid, encoder) for i in range(args.val_size)]
        training = "synthetic-v1"
    del encoder  # The frozen maps have been cached on CPU; the training graph excludes DINO.
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * .15)
    print(f"Training on {args.device} ({sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{len(train)} training, {len(val)} validation)", flush=True)
    best = (-1., float("-inf"))
    for step in range(1, args.steps + 1):
        model.train()
        batch = collate([train[i] for i in rng.integers(len(train), size=args.batch)], args.device)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(batch), batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        schedule.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            error, f1 = evaluate(model, val, args.device, args.batch)
            print(f"{step:4d}/{args.steps} val loss {error:.3f} | F1 update {f1[0]:.3f}, "
                  f"delete {f1[1]:.3f}, birth {f1[2]:.3f}", flush=True)
            score = (float(f1.mean()), -error)
            if score > best:
                best = score
                args.out.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"schema": 1, "size": args.grid, "width": args.width,
                            "state_dict": model.state_dict(), "training": training, "prior": model.prior_tag,
                            "step": step, "val_f1_update_delete_birth": f1.tolist()}, args.out)
    print(f"Saved best validation checkpoint: {args.out} ({perf_counter() - started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

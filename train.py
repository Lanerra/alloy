"""Train Alloy on one device. With no data, inspect the model and exit."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from alloy._native.hybrid_muon import HybridMuonNS5
from alloy.config import PORTABLE, ROOT, VOCAB, Config, load_weights
from alloy.model import parameter_groups
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def arguments(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--config", type=Path, default=ROOT / "configs/161m.json")
    p.add_argument("--data", type=Path, help="training .bin from prepare.py")
    p.add_argument("--val", type=Path, help="separate validation .bin")
    p.add_argument("--out", type=Path, help="new run directory")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--steps", type=int, help="total optimizer updates, including resumed steps")
    p.add_argument("--stop-after", type=int, help="checkpoint early at this absolute step")
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument(
        "--ce-chunk-rows", type=int, default=argparse.SUPPRESS,
        help="targets per vocabulary projection (1024 for new runs, 0 for dense loss)",
    )
    p.add_argument("--accum", type=int, default=1, help="microbatches per update")
    p.add_argument("--lr", type=float, default=4.2e-4)
    p.add_argument("--warmup", type=int, default=0, help="linear warmup steps")
    p.add_argument(
        "--cooldown", type=int, default=0, help="final steps decaying linearly to 1%% of peak"
    )
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--optimizer", choices=["hybrid_muon", "adamw"], default="hybrid_muon")
    p.add_argument("--seed", type=int, default=2801)
    p.add_argument(
        "--save-every", type=int, default=100, help="validate and replace latest.pt every N steps"
    )
    p.add_argument("--val-batches", type=int, default=8)
    start = p.add_mutually_exclusive_group()
    start.add_argument(
        "--resume", type=Path, help="trusted latest.pt with matching training settings"
    )
    start.add_argument(
        "--weights", type=Path, help="initialize from a compatible model.safetensors"
    )
    a = p.parse_args(argv)
    if not hasattr(a, "ce_chunk_rows"):
        a.ce_chunk_rows = None if a.resume else 1024
    elif a.ce_chunk_rows < 0:
        p.error("ce-chunk-rows must be nonnegative")
    if a.data is None:
        if a.resume or a.weights or a.out or a.steps or a.val:
            p.error("training requires --data, --out and --steps")
        return a
    if not a.out or not a.steps:
        p.error("training requires --out and --steps")
    if a.out.exists():
        p.error("choose a new --out directory, including when resuming")
    if min(a.steps, a.accum, a.batch_size, a.save_every, a.val_batches) < 1 or a.seq_len < 2:
        p.error("counts must be positive and seq-len must be at least 2")
    if not 0 <= a.warmup or not 0 <= a.cooldown or a.warmup + a.cooldown > a.steps:
        p.error("warmup and cooldown must fit in the schedule")
    if a.stop_after is not None and not 1 <= a.stop_after <= a.steps:
        p.error("stop-after must be within the schedule")
    if (
        not all(map(math.isfinite, (a.lr, a.clip, a.weight_decay)))
        or min(a.lr, a.clip) <= 0
        or a.weight_decay < 0
    ):
        p.error("lr and clip must be positive, weight-decay nonnegative")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    if a.precision == "bf16" and (a.device != "cuda" or not torch.cuda.is_bf16_supported()):
        p.error("bf16 needs a capable CUDA device")
    return a


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Stream:
    def __init__(self, path, length):
        self.data = np.memmap(path, dtype="<u2", mode="r")
        if self.data.size <= length:
            raise ValueError(f"{path} needs at least {length + 1} tokens")
        for i in range(0, len(self.data), 1 << 23):
            if self.data[i : i + (1 << 23)].max() >= VOCAB:
                raise ValueError(f"{path} contains out-of-vocabulary tokens")
        self.sha256 = digest(path)
        self.length = length

    def batch(self, n, generator, device):
        starts = torch.randint(len(self.data) - self.length, (n,), generator=generator)
        rows = np.stack([self.data[i : i + self.length + 1] for i in starts.tolist()])
        tokens = torch.from_numpy(rows.astype(np.int64)).to(device)
        return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


def learning_rate(args, step):
    if step <= args.warmup:
        return args.lr * step / args.warmup
    if step > args.steps - args.cooldown:
        return args.lr * (0.01 + 0.99 * (args.steps - step) / args.cooldown)
    return args.lr


def objective(model, data, rng, args):
    x, y = data.batch(args.batch_size, rng, args.device)
    with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
        rows = args.ce_chunk_rows
        if not rows or y.numel() <= rows:
            return F.cross_entropy(model(x).flatten(0, 1), y.flatten())

        hidden = model.forward_hidden(x).flatten(0, 1)

        def chunk_loss(h, targets):
            return F.cross_entropy(model.lm_head(h), targets, reduction="sum")

        # Recompute the deterministic head and CE during backward. Simply splitting
        # logits would keep every chunk's softmax activations alive until then.
        losses = []
        for h, targets in zip(hidden.split(rows), y.flatten().split(rows)):
            if torch.is_grad_enabled():
                loss = checkpoint(chunk_loss, h, targets, use_reentrant=False,
                                  preserve_rng_state=False)
            else:
                loss = chunk_loss(h, targets)
            losses.append(loss)
        return torch.stack(losses).sum() / y.numel()


@torch.no_grad()
def validate(model, data, args):
    model.eval()
    rng = torch.Generator().manual_seed(0)
    losses = [objective(model, data, rng, args) for _ in range(args.val_batches)]
    model.train()
    return torch.stack(losses).mean().item()


def train(a):
    config = Config.read(a.config)
    if a.data and a.seq_len > config.max_len:
        raise ValueError("seq-len exceeds max_len")
    model = config.build(a.seed)
    print(
        f"{sum(p.numel() for p in model.parameters()):,} parameters | "
        f"{config.layout} | context {config.max_len:,}",
        flush=True,
    )
    if a.data is None:
        return

    data = Stream(a.data, a.seq_len)
    val = Stream(a.val, a.seq_len) if a.val else None
    if val and val.sha256 == data.sha256:
        raise ValueError("training and validation data are identical")
    identity = {
        k: getattr(a, k)
        for k in (
            "device",
            "precision",
            "steps",
            "seq_len",
            "batch_size",
            "ce_chunk_rows",
            "accum",
            "lr",
            "warmup",
            "cooldown",
            "weight_decay",
            "clip",
            "optimizer",
            "seed",
        )
    }
    identity.update(
        config=asdict(config),
        train_sha256=data.sha256,
        val_sha256=val.sha256 if val else None,
        tokenizer_sha256=digest(PORTABLE / "tokenizer.json"),
    )

    rng = torch.Generator().manual_seed(a.seed)
    start = 0
    stop = a.stop_after or a.steps
    origin = None
    if a.resume:
        state = torch.load(a.resume, map_location="cpu", weights_only=True, mmap=True)
        # Older 161M checkpoints predate the optional sharing and value-residual flags.
        state["identity"]["config"] = asdict(Config(**state["identity"]["config"]))
        # Runs saved before chunking used the dense reduction.
        saved_rows = state["identity"].setdefault("ce_chunk_rows", 0)
        if a.ce_chunk_rows is None:
            a.ce_chunk_rows = identity["ce_chunk_rows"] = saved_rows
        if state["identity"] != identity:
            raise ValueError("training settings or data differ from checkpoint")
        start = state["step"]
        origin = state["initial_weights"]
        if not 0 <= start < stop:
            raise ValueError("no updates left before stop step")
        model.load_state_dict(state["model"], strict=True)
        rng.set_state(state["sampler"])
    elif a.weights:
        load_weights(model, a.weights)
        origin = digest(a.weights)

    model.to(a.device).train()
    groups, _ = parameter_groups(
        model, weight_decay=a.weight_decay, mup_base_dim=config.mup_base_dim, optimizer=a.optimizer
    )
    rate = torch.tensor(a.lr, device=a.device, dtype=torch.float32)
    if a.optimizer == "hybrid_muon":
        opt = HybridMuonNS5(groups, lr=rate)
    else:
        opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95))
    if a.resume:
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if a.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state

    a.out.mkdir(parents=True, exist_ok=False)
    run = dict(
        identity=identity,
        initial_weights=origin,
        start=start,
        stop=stop,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if a.device == "cuda" else None,
        save_every=a.save_every,
        val_batches=a.val_batches,
    )
    (a.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    per_step = a.batch_size * a.seq_len * a.accum
    print(
        f"{per_step:,} targets/update | {per_step * (stop - start):,} targets this run", flush=True
    )
    with (a.out / "metrics.jsonl").open("x", buffering=1) as log:
        for step in range(start + 1, stop + 1):
            then = time.monotonic()
            lr = learning_rate(a, step)
            rate.fill_(lr)
            if a.optimizer == "adamw":
                for group in opt.param_groups:
                    group["lr"] = lr * group.get("lr_scale", 1.0)
            opt.zero_grad()
            total = torch.zeros((), device=a.device)
            for _ in range(a.accum):
                loss = objective(model, data, rng, a) / a.accum
                loss.backward()
                total += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), a.clip, error_if_nonfinite=True
            )
            if not torch.isfinite(total):
                raise FloatingPointError("nonfinite training loss")
            opt.step()
            if a.device == "cuda":
                torch.cuda.synchronize()
            row = dict(
                step=step,
                targets=step * per_step,
                lr=lr,
                train_loss=total.item(),
                grad_norm=norm.item(),
                seconds=time.monotonic() - then,
            )
            if step % a.save_every == 0 or step == stop:
                if val:
                    row["val_loss"] = validate(model, val, a)
                if not all(math.isfinite(v) for v in row.values()):
                    raise FloatingPointError("nonfinite metric")
                if not all(torch.isfinite(p).all().item() for p in model.parameters()):
                    raise FloatingPointError("nonfinite model parameters")
                partial = a.out / "latest.pt.tmp"
                torch.save(
                    dict(
                        identity=identity,
                        initial_weights=origin,
                        step=step,
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        sampler=rng.get_state(),
                        rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state() if a.device == "cuda" else None,
                    ),
                    partial,
                )
                partial.replace(a.out / "latest.pt")
            print(json.dumps(row, allow_nan=False), file=log)
            print(
                f"step {step}/{a.steps} | loss {row['train_loss']:.4f} | lr {lr:.3g}"
                + (f" | val {row['val_loss']:.4f}" if "val_loss" in row else ""),
                flush=True,
            )


if __name__ == "__main__":
    train(arguments())

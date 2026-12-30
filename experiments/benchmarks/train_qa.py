"""Train independent-window Flan-T5 with paired data order across all methods."""

import argparse
import gc
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
import transformers

from qa import ALL_METHODS, backward, collate, evaluate, load, model


def sync():
    torch.cuda.synchronize()
    return time.monotonic()


def record(path, **data):
    line = json.dumps(data, allow_nan=False)
    print(line, flush=True)
    with (path / "metrics.jsonl").open("a") as f:
        print(line, file=f)


def validation(net, path, task, val, t, method):
    start = sync()
    scores, preds = evaluate(net, task, val)
    duration = sync() - start
    (path / f"{method}-{t}.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in preds)
    )
    record(path, method=method, step=t, evaluation_s=duration, **scores)


def run(args, task, path, method, train, val):
    torch.manual_seed(args.seed)
    m = model(args.model_dir)
    if method == "frozen":
        m.encoder.requires_grad_(False)
    opt = torch.optim.AdamW(
        (p for p in m.parameters() if p.requires_grad),
        lr=args.lr,
        fused=True,
        weight_decay=0.01,
    )
    g = torch.Generator(device="cuda").manual_seed(420 + args.seed)
    torch.cuda.reset_peak_memory_stats()
    losses = []
    count = total = 0
    elapsed = 0.0
    for step in range(1, args.steps + 1):
        if not losses:
            start = sync()
        batch = train[8 * (step - 1) : 8 * step]
        x, y = collate(batch, args.k if method == "retrieve" else 0)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = (
            args.lr * min(1.0, step / 16) * (0.2 + 0.8 * (1 - step / args.steps))
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, n = backward(m, x, y, method, args.k, g)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        losses.append(loss)
        count += n
        total += len(batch)
        if step % 32 == 0 or step in (4, args.steps):
            duration = sync() - start
            elapsed += duration
            record(
                path,
                method=method,
                step=step,
                train_s=elapsed,
                ms=duration * 1000 / len(losses),
                loss=torch.stack(losses).mean().item(),
                distinct=count / total,
                peak_GB=torch.cuda.max_memory_allocated() / 1e9,
            )
            count = total = 0
            losses = []
        if step == args.steps or step % args.eval_every == 0:
            validation(m, path, task, val, step, method)
    torch.save(
        {
            "step": args.steps,
            "model": m.state_dict(),
            "optimizer": opt.state_dict(),
            "rng": g.get_state(),
            "config": vars(args),
            "method": method,
        },
        path / f"{method}.pt",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument(
        "--methods",
        nargs="+",
        default=["full", "frozen", "gradient", "attention", "uniform", "retrieve"],
        choices=list(ALL_METHODS),
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--eval-every", type=int, default=128)
    p.add_argument("--tag", default="")
    p.add_argument("--model-dir", default="raw")
    p.add_argument("--no-baseline", action="store_true")
    a = p.parse_args()
    suffix = f"-{a.tag}" if a.tag else ""
    path = Path("results") / f"{os.environ['SLURM_JOB_ID']}-{a.task}{suffix}"
    path.mkdir(exist_ok=False)
    data = load(a.task, "train")
    val = load(a.task, "val")
    assert len(data) >= a.steps * 8 and 0 < a.k <= min(len(r["chunks"]) for r in data)
    random.Random(a.seed).shuffle(data)
    source = {
        str(x): x.read_text()
        for x in [*Path(".").glob("*.py"), Path("../steps.py"), Path("run.sh")]
    }
    (path / "source.json").write_text(json.dumps(source))
    order = [x["id"] for x in data[: 8 * a.steps]]
    meta = {
        "args": vars(a),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(),
        "order": order,
        "train_sha": hashlib.sha256(
            Path(f"prepared/{a.task}-train.jsonl").read_bytes()
        ).hexdigest(),
        "val_sha": hashlib.sha256(
            Path(f"prepared/{a.task}-val.jsonl").read_bytes()
        ).hexdigest(),
    }
    (path / "config.json").write_text(json.dumps(meta))
    print(vars(a), meta["device"])
    if not a.no_baseline:
        validation(model(a.model_dir), path, a.task, val, 0, "base")
    for method in a.methods:
        gc.collect()
        torch.cuda.empty_cache()
        run(a, a.task, path, method, data, val)

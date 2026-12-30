"""Decisive 7-way Top-K causal ablation on MuSiQue 1x (k=4): separates norm, LR, stochastic coverage, and HT weights."""

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from qa import collate, encode, evaluate, load, memory, model, read
from steps import pps_weights, probabilities

METHODS = (
    "full",
    "top_unit",
    "top_scale_nk",
    "top_lr3x",
    "top_norm_matched",
    "pps_unweighted",
    "gradient_pps",
)


def sync():
    torch.cuda.synchronize()
    return time.monotonic()


def enc_dec_params(m):
    enc = [p for n, p in m.named_parameters() if p.requires_grad and n.startswith("encoder.")]
    dec = [p for n, p in m.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    return enc, dec


def grad_norm(params):
    sq = sum((p.grad.detach().float().pow(2).sum() for p in params if p.grad is not None), torch.tensor(0.0, device="cuda"))
    return float(sq.sqrt().item())


def run_one(seed, method, train, val, out_dir, k=4, steps=256, base_lr=1e-4):
    torch.manual_seed(seed)
    m = model("raw")
    enc_p, dec_p = enc_dec_params(m)
    enc_lr_mult = 3.0 if method == "top_lr3x" else 1.0
    opt = torch.optim.AdamW(
        [
            {"params": enc_p, "lr": base_lr * enc_lr_mult},
            {"params": dec_p, "lr": base_lr},
        ],
        fused=True,
        weight_decay=0.01,
    )
    g = torch.Generator(device="cuda").manual_seed(420 + seed)
    enc_norms_pre, dec_norms_pre, total_norms_pre = [], [], []
    clipped = 0
    evals = {}
    t0 = sync()
    for step in range(1, steps + 1):
        batch = train[8 * (step - 1) : 8 * step]
        x, y = collate(batch)
        valid = x[:, :, 0].ne(0)
        opt.zero_grad(set_to_none=True)
        sched = min(1.0, step / 16) * (0.2 + 0.8 * (1 - step / steps))
        opt.param_groups[0]["lr"] = base_lr * enc_lr_mult * sched
        opt.param_groups[1]["lr"] = base_lr * sched

        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            if method == "full":
                h = memory(m, x, micro=256, ckpt=False)
                loss = read(m, x, h, y).loss
                loss.backward()
            else:
                with torch.no_grad():
                    h = memory(m, x, micro=128, ckpt=False)
                h.requires_grad_()
                out = read(m, x, h, y, attn=False)
                out.loss.backward()
                u = h.grad.detach()
                score = u.float().norm(dim=(-2, -1))
                flat_x = x.flatten(0, 1)
                flat_u = u.flatten(0, 1)

                if method == "top_norm_matched":
                    # First measure exact encoder gradient norm via all-chunk replay.
                    all_ids = valid.flatten().nonzero().flatten()
                    for sub in all_ids.split(128):
                        enc = encode(m, flat_x[sub])
                        enc.backward(flat_u[sub].to(enc))
                    exact_enc_norm = grad_norm(enc_p)
                    for p in enc_p:
                        p.grad = None
                    idx = score.masked_fill(~valid, -1.0).topk(k, dim=1).indices
                    w = torch.zeros_like(score).scatter_(1, idx, 1.0) * valid.float()
                elif method in ("top_unit", "top_lr3x"):
                    idx = score.masked_fill(~valid, -1.0).topk(k, dim=1).indices
                    w = torch.zeros_like(score).scatter_(1, idx, 1.0) * valid.float()
                elif method == "top_scale_nk":
                    idx = score.masked_fill(~valid, -1.0).topk(k, dim=1).indices
                    scale = valid.sum(1, keepdim=True).float() / float(k)
                    w = torch.zeros_like(score).scatter_(1, idx, 1.0) * scale * valid.float()
                elif method in ("gradient_pps", "pps_unweighted"):
                    p_dist = probabilities(score, valid)
                    w = pps_weights(p_dist, k, generator=g)
                    if method == "pps_unweighted":
                        w = (w > 0).float()
                else:
                    raise ValueError(method)

                ids = w.flatten().nonzero().flatten()
                flat_w = w.flatten()
                for sub in ids.split(128):
                    enc = encode(m, flat_x[sub])
                    enc.backward((flat_u[sub].float() * flat_w[sub, None, None]).to(enc))

                if method == "top_norm_matched":
                    top_enc_norm = grad_norm(enc_p)
                    if top_enc_norm > 0:
                        factor = exact_enc_norm / (top_enc_norm + 1e-8)
                        for p in enc_p:
                            if p.grad is not None:
                                p.grad.mul_(factor)

        en = grad_norm(enc_p)
        dn = grad_norm(dec_p)
        tot = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item())
        enc_norms_pre.append(en)
        dec_norms_pre.append(dn)
        total_norms_pre.append(tot)
        if tot > 1.0:
            clipped += 1
        opt.step()

        if step in (128, steps):
            scores, preds = evaluate(m, "musique", val)
            (out_dir / f"{method}-{step}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in preds)
            )
            evals[str(step)] = {"f1": 100 * scores["f1"], "em": 100 * scores["em"]}
            print(f"[s{seed}] {method} step={step} f1={100*scores['f1']:.2f} em={100*scores['em']:.2f}", flush=True)

    dt = sync() - t0
    res = {
        "method": method,
        "seed": seed,
        "evals": evals,
        "elapsed_s": dt,
        "enc_norm_mean": float(np.mean(enc_norms_pre)),
        "enc_norm_median": float(np.median(enc_norms_pre)),
        "dec_norm_mean": float(np.mean(dec_norms_pre)),
        "total_norm_mean": float(np.mean(total_norms_pre)),
        "clip_frac": clipped / steps,
    }
    del m, opt
    gc.collect()
    torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args()
    out_dir = Path("results") / f"{os.environ['SLURM_JOB_ID']}-topk-ablation-s{a.seed}"
    out_dir.mkdir(exist_ok=False)
    train = load("musique", "train")
    val = load("musique", "val")
    random.Random(a.seed).shuffle(train)
    report = {"seed": a.seed, "k": a.k, "device": torch.cuda.get_device_name(), "methods": {}}
    for method in METHODS:
        report["methods"][method] = run_one(a.seed, method, train, val, out_dir, k=a.k)
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("DONE", json.dumps(report, indent=2), flush=True)

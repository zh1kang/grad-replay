"""Exact A100 component-level timing breakdown (F, R, S, B_replay) and N_eff scaling."""

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from steps import batch_pps_weights, pps_weights, probabilities

from qa import backward, collate, encode, load, memory, model, read


def sync():
    torch.cuda.synchronize()
    return time.monotonic()


def profile_components(task, ks=(4, 8, 16)):
    rows = load(task, "train")[:48]
    m = model()
    g = torch.Generator(device="cuda").manual_seed(7)
    out = {"full": {}, "checkpoint": {}, "components": {}, "neff": []}

    # Full and checkpoint total step time
    for meth in ("full", "checkpoint", "frozen"):
        gc.collect()
        torch.cuda.empty_cache()
        try:
            times = []
            torch.cuda.reset_peak_memory_stats()
            for i in range(5):
                x, y = collate(rows[8 * i : 8 * (i + 1)])
                m.zero_grad(set_to_none=True)
                t0 = sync()
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    backward(m, x, y, meth, k=4, generator=g)
                dt = (sync() - t0) * 1000
                if i > 0:
                    times.append(dt)
            out[meth] = {
                "ms": float(np.mean(times)),
                "peak_GB": torch.cuda.max_memory_allocated() / 1e9,
            }
        except torch.cuda.OutOfMemoryError:
            out[meth] = {"oom": True}
            m.zero_grad(set_to_none=True)

    # Exact component breakdown for gradient_pps and gradient_batch_pps
    for meth in ("gradient_pps", "gradient_batch_pps"):
        out["components"][meth] = {}
        for k in ks:
            gc.collect()
            torch.cuda.empty_cache()
            f_ms, r_ms, s_ms, b_ms = [], [], [], []
            neffs = []
            torch.cuda.reset_peak_memory_stats()
            for i in range(5):
                x, y = collate(rows[8 * i : 8 * (i + 1)])
                valid = x[:, :, 0].ne(0)
                m.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    t0 = sync()
                    with torch.no_grad():
                        h = memory(m, x, micro=128, ckpt=False)
                    t1 = sync()
                    h.requires_grad_()
                    res = read(m, x, h, y, attn=False)
                    res.loss.backward()
                    u = h.grad.detach()
                    t2 = sync()
                    score = u.float().norm(dim=(-2, -1))
                    if meth == "gradient_batch_pps":
                        w = batch_pps_weights(score, valid, k, generator=g)
                    else:
                        p = probabilities(score, valid)
                        w = pps_weights(p, k, generator=g)
                    ids = w.flatten().nonzero().flatten()
                    t3 = sync()
                    flat_x = x.flatten(0, 1)
                    flat_u = u.flatten(0, 1)
                    flat_w = w.flatten()
                    for sub in ids.split(128):
                        enc = encode(m, flat_x[sub])
                        enc.backward(
                            (flat_u[sub].float() * flat_w[sub, None, None]).to(enc)
                        )
                    t4 = sync()
                if i > 0:
                    f_ms.append((t1 - t0) * 1000)
                    r_ms.append((t2 - t1) * 1000)
                    s_ms.append((t3 - t2) * 1000)
                    b_ms.append((t4 - t3) * 1000)
                    # Participation ratio N_eff = (sum ||u_i||)^2 / sum ||u_i||^2
                    sc = score.masked_fill(~valid, 0.0)
                    neff = (
                        (sc.sum(1).pow(2) / sc.pow(2).sum(1).clamp_min(1e-30))
                        .cpu()
                        .numpy()
                    )
                    neffs.extend(neff.tolist())
            tot = float(np.mean(f_ms) + np.mean(r_ms) + np.mean(s_ms) + np.mean(b_ms))
            out["components"][meth][str(k)] = {
                "F_ms": float(np.mean(f_ms)),
                "R_ms": float(np.mean(r_ms)),
                "S_ms": float(np.mean(s_ms)),
                "B_replay_ms": float(np.mean(b_ms)),
                "total_ms": tot,
                "peak_GB": torch.cuda.max_memory_allocated() / 1e9,
                "N_eff_mean": float(np.mean(neffs)),
                "N_eff_median": float(np.median(neffs)),
            }
    del m
    return out


if __name__ == "__main__":
    out_dir = Path("results") / f"{os.environ['SLURM_JOB_ID']}-profile"
    out_dir.mkdir(exist_ok=False)
    report = {}
    for task in ("musique", "musique2x", "musique4x"):
        report[task] = profile_components(task, ks=(4, 8, 16))
        print(task, json.dumps(report[task], indent=2), flush=True)
    (out_dir / "profile.json").write_text(json.dumps(report, indent=2) + "\n")

"""Benchmark fastest exact baselines (grad accum, checkpoint, exact replay) vs microbatched PPS replay."""

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from qa import collate, encode, encode_batched, load, memory, model, read
from steps import pps_weights, probabilities


def sync():
    torch.cuda.synchronize()
    return time.monotonic()


def run_step(m, rows, cfg, generator):
    kind = cfg["kind"]
    m.zero_grad(set_to_none=True)
    if kind == "full_accum":
        bs = cfg["bs"]
        acc = len(rows) // bs
        assert bs * acc == len(rows)
        for j in range(acc):
            x, y = collate(rows[j * bs : (j + 1) * bs])
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                h = memory(m, x, micro=cfg.get("micro", 256), ckpt=False)
                loss = read(m, x, h, y).loss / acc
                loss.backward()
        return
    x, y = collate(rows)
    valid = x[:, :, 0].ne(0)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        if kind == "checkpoint":
            h = memory(m, x, micro=cfg["micro"], ckpt=True)
            loss = read(m, x, h, y).loss
            loss.backward()
            return
        with torch.no_grad():
            h = memory(m, x, micro=cfg.get("fwd_micro", 128), ckpt=False)
        h.requires_grad_()
        out = read(m, x, h, y, attn=False)
        out.loss.backward()
        u = h.grad.detach()
        if kind == "exact_replay":
            w = valid.float()
        elif kind == "gradient_pps":
            score = u.float().norm(dim=(-2, -1))
            p = probabilities(score, valid)
            w = pps_weights(p, cfg["k"], generator=generator)
        else:
            raise ValueError(kind)
        ids = w.flatten().nonzero().flatten()
        flat_x = x.flatten(0, 1)
        flat_u_sel = u.flatten(0, 1)[ids].clone() if cfg.get("free_h") else None
        flat_w_sel = w.flatten()[ids].clone() if cfg.get("free_h") else None
        if cfg.get("free_h"):
            del h, out, u
            for start in range(0, len(ids), cfg["replay_micro"]):
                sub_ids = ids[start : start + cfg["replay_micro"]]
                sub_u = flat_u_sel[start : start + cfg["replay_micro"]]
                sub_w = flat_w_sel[start : start + cfg["replay_micro"]]
                enc = encode(m, flat_x[sub_ids])
                enc.backward((sub_u.float() * sub_w[:, None, None]).to(enc))
        else:
            flat_u = u.flatten(0, 1)
            flat_w = w.flatten()
            for sub in ids.split(cfg["replay_micro"]):
                enc = encode(m, flat_x[sub])
                enc.backward((flat_u[sub].float() * flat_w[sub, None, None]).to(enc))


def audit_padding(rows, n_batches=16, k=16):
    enc_valid = enc_total = 0
    rdr_valid = rdr_total = 0
    chunk_lens = []
    for i in range(n_batches):
        x, _ = collate(rows[8 * i : 8 * (i + 1)])
        live = x[:, :, 0].reshape(-1).ne(0)
        live_x = x.flatten(0, 1)[live]
        enc_valid += int(live_x.ne(0).sum().item())
        enc_total += int(live_x.numel())
        rdr_valid += int(x.ne(0).sum().item())
        rdr_total += int(x.numel())
        lens = live_x.ne(0).sum(dim=1).cpu().tolist()
        chunk_lens.extend(lens)
    arr = np.array(chunk_lens)
    return {
        "enc_live_token_util": enc_valid / max(1, enc_total),
        "rdr_token_util": rdr_valid / max(1, rdr_total),
        "chunk_len_mean": float(arr.mean()),
        "chunk_len_p50": float(np.percentile(arr, 50)),
        "chunk_len_p90": float(np.percentile(arr, 90)),
        "chunk_len_max": int(arr.max()),
        "padded_width_example": int(x.shape[2]),
    }


def benchmark_model(tag, model_dir, task="musique4x", warmup=3, measure=10):
    rows = load(task, "train")[: 8 * (warmup + measure + 2)]
    m = model(model_dir)
    g = torch.Generator(device="cuda").manual_seed(42)
    configs = [
        ("full_bs8_acc1", {"kind": "full_accum", "bs": 8, "micro": 256}),
        ("full_bs4_acc2", {"kind": "full_accum", "bs": 4, "micro": 256}),
        ("full_bs2_acc4", {"kind": "full_accum", "bs": 2, "micro": 256}),
        ("full_bs1_acc8", {"kind": "full_accum", "bs": 1, "micro": 256}),
        ("checkpoint_m32", {"kind": "checkpoint", "micro": 32}),
        ("checkpoint_m64", {"kind": "checkpoint", "micro": 64}),
        ("checkpoint_m128", {"kind": "checkpoint", "micro": 128}),
        ("exact_replay_m32", {"kind": "exact_replay", "replay_micro": 32, "fwd_micro": 128}),
        ("exact_replay_m64", {"kind": "exact_replay", "replay_micro": 64, "fwd_micro": 128}),
        ("exact_replay_m128", {"kind": "exact_replay", "replay_micro": 128, "fwd_micro": 128}),
        ("grad_pps_k16_m128", {"kind": "gradient_pps", "k": 16, "replay_micro": 128, "fwd_micro": 128}),
        ("grad_pps_k16_m64", {"kind": "gradient_pps", "k": 16, "replay_micro": 64, "fwd_micro": 128}),
        ("grad_pps_k16_m32", {"kind": "gradient_pps", "k": 16, "replay_micro": 32, "fwd_micro": 128}),
        ("grad_pps_k16_m64_freeh", {"kind": "gradient_pps", "k": 16, "replay_micro": 64, "fwd_micro": 128, "free_h": True}),
        ("grad_pps_k16_m32_freeh", {"kind": "gradient_pps", "k": 16, "replay_micro": 32, "fwd_micro": 128, "free_h": True}),
        ("grad_pps_k8_m64", {"kind": "gradient_pps", "k": 8, "replay_micro": 64, "fwd_micro": 128}),
    ]
    results = {}
    for name, cfg in configs:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        times = []
        try:
            for i in range(warmup + measure):
                batch = rows[8 * i : 8 * (i + 1)]
                t0 = sync()
                run_step(m, batch, cfg, g)
                t1 = sync()
                if i >= warmup:
                    times.append((t1 - t0) * 1000.0)
            res = {
                "status": "ok",
                "ms_mean": float(np.mean(times)),
                "ms_median": float(np.median(times)),
                "peak_GB": torch.cuda.max_memory_allocated() / 1e9,
                "peak_reserved_GB": torch.cuda.max_memory_reserved() / 1e9,
            }
        except torch.cuda.OutOfMemoryError:
            res = {"status": "OOM"}
            m.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
        results[name] = res
        print(f"[{tag}] {name}: {json.dumps(res)}", flush=True)
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return results


if __name__ == "__main__":
    out_dir = Path("results") / f"{os.environ['SLURM_JOB_ID']}-exact-micro-bench"
    out_dir.mkdir(exist_ok=False)
    rows4x = load("musique4x", "train")
    report = {
        "device": torch.cuda.get_device_name(),
        "total_vram_GB": torch.cuda.get_device_properties(0).total_memory / 1e9,
        "padding_musique4x": audit_padding(rows4x),
        "flan_t5_small_77m": benchmark_model("77m", "raw"),
        "flan_t5_base_248m": benchmark_model("248m", "raw_base"),
    }
    print("PADDING:", json.dumps(report["padding_musique4x"], indent=2), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")

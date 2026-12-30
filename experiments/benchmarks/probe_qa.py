"""Exact per-chunk encoder gradient probe: proxy correlation and theoretical/empirical MSE."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from steps import pps_inclusion, pps_weights, probabilities

from qa import collate, cross_attention_score, encode, load, memory, model, read


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.linalg.norm(ra) * np.linalg.norm(rb)
    return float((ra @ rb) / denom) if denom > 0 else 0.0


def topk_overlap(a, b, k):
    sa = set(np.argsort(a)[-k:].tolist())
    sb = set(np.argsort(b)[-k:].tolist())
    return len(sa & sb) / k


def analyze_example(m, row, ks=(4, 8), mc=1000):
    x, y = collate([row])
    b, n, l = x.shape
    valid = x[:, :, 0].ne(0)
    with torch.no_grad():
        h = memory(m, x, micro=128, ckpt=False)
    h.requires_grad_()
    out = read(m, x, h, y, attn=True)
    out.loss.backward()
    u = h.grad.detach()
    u_norm = u[0].float().norm(dim=(-1, -2))
    attn = cross_attention_score(out, y, b, n, l, m.config.num_decoder_layers)[0]

    enc_params = [p for p in m.encoder.parameters() if p.requires_grad]
    # Compute exact per-chunk parameter gradient g_i = J_i^T u_i in float32
    vecs = []
    for i in range(n):
        m.zero_grad(set_to_none=True)
        enc_out = encode(m, x[0, i : i + 1])
        enc_out.backward(u[0, i : i + 1])
        v = torch.cat([p.grad.detach().float().reshape(-1) for p in enc_params])
        vecs.append(v)
    G_mat = torch.stack(vecs, dim=0)  # [n, P]
    # Gram matrix M_{ij} = <g_i, g_j> in float64 on CPU for fast exact MSE
    M = (G_mat @ G_mat.T).double().cpu().numpy()
    g_norms_sq = np.maximum(np.diag(M), 0.0)
    g_norms = np.sqrt(g_norms_sq)
    total_norm_sq = float(M.sum())
    total_norm = float(np.sqrt(max(total_norm_sq, 1e-30)))
    cancel_ratio = float(total_norm / max(g_norms.sum(), 1e-30))

    u_np = u_norm.cpu().numpy()
    a_np = attn.cpu().numpy()

    p_map = {
        "uniform": probabilities(valid.float(), valid)[0].cpu(),
        "attention": probabilities(attn.unsqueeze(0), valid)[0].cpu(),
        "gradient": probabilities(u_norm.unsqueeze(0), valid)[0].cpu(),
        "ideal": probabilities(
            torch.from_numpy(g_norms).float().unsqueeze(0).to(valid.device), valid
        )[0].cpu(),
    }

    res = {
        "id": row["id"],
        "n": int(n),
        "cancel_ratio": cancel_ratio,
        "spearman_u_g": spearman(u_np, g_norms),
        "spearman_a_g": spearman(a_np, g_norms),
        "spearman_u_a": spearman(u_np, a_np),
        "top4_u_g": topk_overlap(u_np, g_norms, 4),
        "top4_a_g": topk_overlap(a_np, g_norms, 4),
        "top8_u_g": topk_overlap(u_np, g_norms, 8),
        "top8_a_g": topk_overlap(a_np, g_norms, 8),
        "rel_mse": {},
    }

    rng = torch.Generator().manual_seed(2026)
    ones = np.ones(n, dtype=np.float64)
    for k in ks:
        k_res = {}
        # Exact analytical WR relative MSE: (sum_i ||g_i||^2 / p_i - ||g||^2) / (k * ||g||^2)
        for name, p_t in p_map.items():
            p = p_t.double().numpy()
            mse_wr = (np.sum(g_norms_sq / p) - total_norm_sq) / k
            k_res[f"{name}_wr"] = float(mse_wr / max(total_norm_sq, 1e-30))

        # Exact analytical Uniform WOR (preselect) relative MSE:
        # Var = (n - k) / (k * (n - 1)) * (n * sum ||g_i||^2 - ||g||^2)
        mse_pre = ((n - k) / (k * (n - 1))) * (n * g_norms_sq.sum() - total_norm_sq)
        k_res["preselect"] = float(mse_pre / max(total_norm_sq, 1e-30))

        # Biased deterministic top-K by ||u_i|| (squared bias = MSE)
        top_idx = np.argsort(u_np)[-k:]
        w_top = np.zeros(n, dtype=np.float64)
        w_top[top_idx] = 1.0
        diff = w_top - ones
        k_res["top_biased"] = float((diff @ M @ diff) / max(total_norm_sq, 1e-30))

        # Systematic PPS empirical MSE via Gram matrix (exact for each MC draw)
        for name in ("attention", "gradient", "ideal"):
            p_row = p_map[name].unsqueeze(0)
            pi = pps_inclusion(p_row, k)[0].numpy()
            cert = int((pi >= 1.0 - 1e-9).sum())
            errs = []
            for _ in range(mc):
                w = pps_weights(p_row, k, generator=rng)[0].double().numpy()
                d = w - ones
                errs.append(float(d @ M @ d))
            k_res[f"{name}_pps"] = float(np.mean(errs) / max(total_norm_sq, 1e-30))
            if name == "gradient":
                k_res["grad_pps_certainty"] = cert
        res["rel_mse"][str(k)] = k_res
    return res


if __name__ == "__main__":
    rows = load("musique", "val")[:24]
    out_dir = Path("results") / f"{os.environ['SLURM_JOB_ID']}-probe"
    out_dir.mkdir(exist_ok=False)
    m = model()
    summary = {}
    for tag in ("base", "full"):
        if tag == "full":
            state = torch.load(
                "results/21047730-musique/full.pt",
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
            m.load_state_dict(state["model"], strict=True)
        records = [analyze_example(m, r) for r in rows]
        (out_dir / f"{tag}.json").write_text(json.dumps(records, indent=2))
        agg = {
            k: float(np.mean([r[k] for r in records]))
            for k in (
                "cancel_ratio",
                "spearman_u_g",
                "spearman_a_g",
                "spearman_u_a",
                "top4_u_g",
                "top4_a_g",
                "top8_u_g",
                "top8_a_g",
            )
        }
        agg["rel_mse"] = {
            k: {
                meth: float(np.mean([r["rel_mse"][k][meth] for r in records]))
                for meth in records[0]["rel_mse"][k]
            }
            for k in ("4", "8")
        }
        agg["median_rel_mse"] = {
            k: {
                meth: float(np.median([r["rel_mse"][k][meth] for r in records]))
                for meth in records[0]["rel_mse"][k]
            }
            for k in ("4", "8")
        }
        summary[tag] = agg
        print(tag, json.dumps(agg, indent=2), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

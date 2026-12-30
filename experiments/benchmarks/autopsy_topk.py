"""Optimization autopsy: dissect gradient alignment, distractor cancellation, and attention collapse."""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from steps import pps_weights, probabilities

from qa import (
    backward,
    collate,
    cross_attention_score,
    encode,
    evaluate,
    load,
    memory,
    model,
    read,
)


def probe_state(m, probe_rows, meta_by_id, method, k):
    """Measure true support vs distractor gradients, estimator cosine/norm, and attention support mass."""
    enc_params = [p for p in m.encoder.parameters() if p.requires_grad]
    sup_cos_list, est_cos_list, est_norm_ratio_list = [], [], []
    sup_grad_frac_list, attn_sup_mass_list, attn_ent_list = [], [], []
    dist_ratio_list = []

    rng = torch.Generator(device="cuda").manual_seed(777)
    for row in probe_rows:
        x, y = collate([row])
        b, n, l = x.shape
        valid = x[:, :, 0].ne(0)
        sup_set = {c for grp in meta_by_id[row["id"]] for c in grp}
        sup_mask = torch.tensor([i in sup_set for i in range(n)], device="cuda")

        with torch.no_grad():
            h = memory(m, x, micro=128, ckpt=False)
        h.requires_grad_()
        out = read(m, x, h, y, attn=True)
        out.loss.backward()
        u = h.grad.detach()
        u_norm = u[0].float().norm(dim=(-1, -2))
        attn = cross_attention_score(out, y, b, n, l, m.config.num_decoder_layers)[0]
        a_prob = attn / attn.sum().clamp_min(1e-30)
        attn_sup_mass_list.append(float(a_prob[sup_mask].sum().item()))
        attn_ent_list.append(
            float((-(a_prob * a_prob.clamp_min(1e-12).log()).sum()).item())
        )

        # True support gradient vs distractor gradient
        def grad_for_weights(w_vec, x=x, u=u):
            m.zero_grad(set_to_none=True)
            ids = w_vec.nonzero().flatten()
            if len(ids) == 0:
                return torch.zeros(sum(p.numel() for p in enc_params), device="cuda")
            enc_out = encode(m, x[0, ids])
            enc_out.backward((u[0, ids].float() * w_vec[ids, None, None]).to(enc_out))
            return torch.cat([p.grad.detach().float().reshape(-1) for p in enc_params])

        g_sup = grad_for_weights(sup_mask.float())
        g_dist = grad_for_weights((~sup_mask).float())
        g_true = g_sup + g_dist
        n_sup = g_sup.norm().item()
        n_dist = g_dist.norm().item()
        n_true = g_true.norm().item()
        if n_sup > 0 and n_dist > 0:
            sup_cos_list.append(float((g_sup @ g_dist).item() / (n_sup * n_dist)))
            sup_grad_frac_list.append(float(n_sup / (n_sup + n_dist)))
            dist_ratio_list.append(float(n_dist / n_sup))

        # Estimator gradient for this method
        if method == "full":
            g_est = g_true
        elif method == "top":
            idx = u_norm.topk(k).indices
            w = torch.zeros(n, device="cuda")
            w[idx] = 1.0
            g_est = grad_for_weights(w)
        elif method == "gradient_pps":
            p = probabilities(u_norm.unsqueeze(0), valid)
            w = pps_weights(p, k, generator=rng)[0]
            g_est = grad_for_weights(w)
        else:
            raise ValueError(method)

        n_est = g_est.norm().item()
        if n_true > 0 and n_est > 0:
            est_cos_list.append(float((g_est @ g_true).item() / (n_est * n_true)))
            est_norm_ratio_list.append(float(n_est / n_true))
    m.zero_grad(set_to_none=True)
    return {
        "cos_sup_dist": float(np.mean(sup_cos_list)),
        "dist_over_sup_norm": float(np.mean(dist_ratio_list)),
        "est_cos_true": float(np.mean(est_cos_list)),
        "est_norm_ratio": float(np.mean(est_norm_ratio_list)),
        "attn_sup_mass": float(np.mean(attn_sup_mass_list)),
        "attn_entropy": float(np.mean(attn_ent_list)),
    }


def trace(method, train, val, probe_rows, meta_by_id, k=4, steps=256, seed=0):
    torch.manual_seed(seed)
    m = model()
    opt = torch.optim.AdamW(
        (p for p in m.parameters() if p.requires_grad),
        lr=1e-4,
        fused=True,
        weight_decay=0.01,
    )
    g = torch.Generator(device="cuda").manual_seed(420 + seed)
    checkpoints = {0, 16, 32, 64, 128, 192, 256}
    history = []

    def log_point(step, loss_val):
        pstats = probe_state(m, probe_rows, meta_by_id, method, k)
        ev_scores, _ = evaluate(m, "musique", val)
        # Also track mean AdamW second-moment v_t on encoder vs decoder
        enc_ids = {id(p) for p in m.encoder.parameters() if p.requires_grad}
        enc_v = [
            st["exp_avg_sq"].float().mean().item()
            for p, st in opt.state.items()
            if id(p) in enc_ids and "exp_avg_sq" in st
        ]
        dec_v = [
            st["exp_avg_sq"].float().mean().item()
            for p, st in opt.state.items()
            if id(p) not in enc_ids and "exp_avg_sq" in st
        ]
        rec = {
            "method": method,
            "step": step,
            "loss": loss_val,
            "f1": 100 * ev_scores["f1"],
            "em": 100 * ev_scores["em"],
            "enc_adam_v": float(np.mean(enc_v)) if enc_v else 0.0,
            "dec_adam_v": float(np.mean(dec_v)) if dec_v else 0.0,
            **pstats,
        }
        print(json.dumps(rec), flush=True)
        history.append(rec)

    log_point(0, 0.0)
    last_loss = 0.0
    for step in range(1, steps + 1):
        batch = train[8 * (step - 1) : 8 * step]
        x, y = collate(batch)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = (
            1e-4 * min(1.0, step / 16) * (0.2 + 0.8 * (1 - step / steps))
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, _ = backward(m, x, y, method, k, g)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
        if step in checkpoints:
            log_point(step, last_loss)
    return history


if __name__ == "__main__":
    out_dir = Path("results") / f"{os.environ['SLURM_JOB_ID']}-autopsy"
    out_dir.mkdir(exist_ok=False)
    train = load("musique", "train")
    random.Random(0).shuffle(train)
    val = load("musique", "val")
    meta = [
        json.loads(s)
        for s in Path("prepared/musique-val-meta.jsonl").read_text().splitlines()
    ]
    meta_by_id = {x["id"]: x["support_groups"] for x in meta}
    probe_rows = val[:16]

    all_hist = {}
    for meth in ("full", "gradient_pps", "top"):
        all_hist[meth] = trace(meth, train, val, probe_rows, meta_by_id, k=4)
    (out_dir / "autopsy.json").write_text(json.dumps(all_hist, indent=2) + "\n")

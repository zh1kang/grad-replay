"""Controlled dense-evidence boundary test: vary required evidence M in {3, 9, 25} at fixed N=64."""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput

from prepare import LIMIT, ids
from qa import backward, collate, memory, model, read

TAGS = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF", "HOTEL"]
ZONES = ["north", "south", "east", "west", "central", "upper", "lower", "outer"]
CODES = [f"C{i:02d}" for i in range(64)]


def make_dataset(m_ev, n_examples, seed, n_chunks=64):
    """Balanced binary majority over M_ev qualifying chunks inside N=64 chunks."""
    rng = np.random.default_rng(seed)
    rows = []
    for ex_idx in range(n_examples):
        target_tag = TAGS[int(rng.integers(0, len(TAGS)))]
        other_tags = [t for t in TAGS if t != target_tag]
        label = (
            ex_idx % 2
        )  # Strictly 50/50 balanced: 1="yes" (majority PASS), 0="no" (majority FAIL)
        # Ensure clean majority: e.g. M=3 -> 2 or 3; M=9 -> 5..7; M=25 -> 14..18
        lo = m_ev // 2 + 1
        hi = min(m_ev, lo + max(1, m_ev // 4))
        n_maj = int(rng.integers(lo, hi + 1))
        if label == 1:
            n_pass = n_maj
            n_fail = m_ev - n_pass
        else:
            n_fail = n_maj
            n_pass = m_ev - n_fail

        ev_states = ["PASS"] * n_pass + ["FAIL"] * n_fail
        rng.shuffle(ev_states)
        ev_pos = set(rng.choice(n_chunks, size=m_ev, replace=False).tolist())

        question = (
            f"Did more than half of {target_tag} reports say PASS? Answer yes or no."
        )
        header = ids("Answer briefly. Question: " + question + " Context:")
        chunks = []
        ev_iter = iter(ev_states)
        # Distractors have balanced PASS/FAIL with OTHER tags so surface bag-of-words PASS count is 50/50
        n_dist = n_chunks - m_ev
        dist_states = ["PASS"] * (n_dist // 2) + ["FAIL"] * (n_dist - n_dist // 2)
        rng.shuffle(dist_states)
        dist_iter = iter(dist_states)
        for j in range(n_chunks):
            zone = ZONES[int(rng.integers(0, len(ZONES)))]
            code = CODES[int(rng.integers(0, len(CODES)))]
            if j in ev_pos:
                tag = target_tag
                st = next(ev_iter)
            else:
                tag = other_tags[int(rng.integers(0, len(other_tags)))]
                st = next(dist_iter)
            body = f"Log {code} sector {zone} channel {tag} audit status {st}."
            seq = header + ids(f"{j + 1}.") + ids(body) + [1]
            assert len(seq) <= LIMIT
            chunks.append(seq)

        ans = "yes" if label == 1 else "no"
        rows.append(
            {
                "id": f"m{m_ev}_{ex_idx}",
                "question": question,
                "answers": [ans],
                "target": ids(ans) + [1],
                "chunks": chunks,
                "body_start": len(header),
                "ev_pos": sorted(ev_pos),
            }
        )
    return rows


@torch.no_grad()
def eval_binary(m, rows):
    correct = 0
    for start in range(0, len(rows), 16):
        batch = rows[start : start + 16]
        x, _ = collate(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = memory(m, x, micro=128, ckpt=False)
            out = m.generate(
                encoder_outputs=BaseModelOutput(last_hidden_state=h.flatten(1, 2)),
                attention_mask=x.flatten(1).ne(0),
                max_new_tokens=4,
                do_sample=False,
            )
        from qa import TOK

        for row, seq in zip(batch, out.cpu().tolist(), strict=True):
            pred = TOK.decode(seq, skip_special_tokens=True).strip().lower()
            gold = row["answers"][0]
            correct += int(pred.startswith(gold))
    return 100.0 * correct / len(rows)


def measure_neff(m, rows):
    neffs, ev_masses = [], []
    for start in range(0, len(rows), 8):
        batch = rows[start : start + 8]
        x, y = collate(batch)
        valid = x[:, :, 0].ne(0)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = memory(m, x, micro=128, ckpt=False)
        h.requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = read(m, x, h, y, attn=False)
        u = torch.autograd.grad(out.loss, h)[0]
        sc = u.float().norm(dim=(-1, -2)).masked_fill(~valid, 0.0)
        p = sc / sc.sum(1, keepdim=True).clamp_min(1e-30)
        neff = (sc.sum(1).pow(2) / sc.pow(2).sum(1).clamp_min(1e-30)).cpu().numpy()
        neffs.extend(neff.tolist())
        p_np = p.cpu().numpy()
        for i, row in enumerate(batch):
            ev_masses.append(float(p_np[i, row["ev_pos"]].sum()))
    return float(np.mean(neffs)), float(np.mean(ev_masses))


def run_condition(m_ev, steps=256, seed=0):
    train = make_dataset(m_ev, steps * 8, seed=1000 + 17 * m_ev + seed)
    val = make_dataset(m_ev, 256, seed=9000 + 17 * m_ev + seed)
    out = {"M": m_ev, "N": 64, "methods": {}}

    configs = [
        ("checkpoint", 4),
        ("frozen", 4),
        ("gradient_pps", 4),
        ("gradient_pps", 8),
        ("gradient_pps", 16),
        ("preselect", 8),
    ]
    for method, k in configs:
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(seed)
        m = model()
        if method == "frozen":
            m.encoder.requires_grad_(False)
        opt = torch.optim.AdamW(
            (p for p in m.parameters() if p.requires_grad),
            lr=1e-4,
            fused=True,
            weight_decay=0.01,
        )
        g = torch.Generator(device="cuda").manual_seed(420 + seed)
        neff0, evm0 = (
            measure_neff(m, val[:64]) if method == "checkpoint" else (None, None)
        )
        torch.cuda.synchronize()
        t0 = time.monotonic()
        for step in range(1, steps + 1):
            batch = train[8 * (step - 1) : 8 * step]
            x, y = collate(batch)
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = (
                1e-4 * min(1.0, step / 16) * (0.2 + 0.8 * (1 - step / steps))
            )
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                backward(m, x, y, method, k, g)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        dt = time.monotonic() - t0
        acc = eval_binary(m, val)
        neff1, evm1 = (
            measure_neff(m, val[:64]) if method == "checkpoint" else (None, None)
        )
        label = method if method in ("checkpoint", "frozen") else f"{method}_k{k}"
        rec = {"acc": acc, "train_s": dt}
        if neff0 is not None:
            rec.update(
                neff_init=neff0,
                ev_mass_init=evm0,
                neff_final=neff1,
                ev_mass_final=evm1,
            )
        out["methods"][label] = rec
        print(f"M={m_ev} {label:18s}", json.dumps(rec), flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=256)
    a = p.parse_args()
    out_dir = Path("results") / f"{os.environ['SLURM_JOB_ID']}-dense-s{a.seed}"
    out_dir.mkdir(exist_ok=False)
    report = {}
    for m_ev in (3, 9, 25):
        report[str(m_ev)] = run_condition(m_ev, steps=a.steps, seed=a.seed)
    (out_dir / "dense.json").write_text(json.dumps(report, indent=2) + "\n")

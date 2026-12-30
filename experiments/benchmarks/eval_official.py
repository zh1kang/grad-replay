"""Evaluate locked checkpoints on the reserved 2,417-question official MuSiQue dev set."""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from qa import evaluate, load, model


def run_eval(task, ckpt_specs, out_dir, model_dir="raw"):
    rows = load(task, "dev")
    m = model(model_dir)
    results = {}
    for label, ckpt_path in ckpt_specs:
        if ckpt_path != "base":
            state = torch.load(
                ckpt_path, map_location="cpu", weights_only=True, mmap=True
            )
            m.load_state_dict(state["model"], strict=True)
            del state
        else:
            m = model(model_dir)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        scores, preds = evaluate(m, task, rows)
        torch.cuda.synchronize()
        dt = time.monotonic() - t0
        (out_dir / f"{label}.jsonl").write_text(
            "".join(json.dumps(p) + "\n" for p in preds)
        )
        results[label] = {
            "f1": 100 * scores["f1"],
            "em": 100 * scores["em"],
            "eval_s": dt,
            "ckpt": ckpt_path,
        }
        print(label, json.dumps(results[label]), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["musique", "musique4x", "qasper"])
    p.add_argument("--model-dir", default="raw")
    p.add_argument("--tag", required=True)
    p.add_argument("--specs", nargs="+", required=True, help="label=path pairs")
    a = p.parse_args()
    specs = [tuple(s.split("=", 1)) for s in a.specs]
    out_dir = Path("results") / f"{os.environ['SLURM_JOB_ID']}-official-{a.tag}"
    out_dir.mkdir(exist_ok=False)
    run_eval(a.task, specs, out_dir, a.model_dir)

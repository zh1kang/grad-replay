"""Validate checkpoints, optimizer steps, question ordering, and endpoint scores."""

import json
import sys
from pathlib import Path

import torch

from analyze import lines
from qa import load, metrics


def verify(folder, method):
    meta = json.loads((folder / "config.json").read_text())
    a = meta["args"]
    step = a["steps"]
    checkpoint = torch.load(
        folder / f"{method}.pt", weights_only=True, map_location="cpu", mmap=True
    )
    assert checkpoint["step"] == step and checkpoint["method"] == method
    state = checkpoint["optimizer"]["state"]
    assert state and all(float(v["step"]) == step for v in state.values())
    assert all(torch.isfinite(w).all() for w in checkpoint["model"].values())
    assert torch.equal(
        checkpoint["model"]["encoder.embed_tokens.weight"],
        checkpoint["model"]["decoder.embed_tokens.weight"],
    )
    val = load(a["task"], "val")
    for n in (128, step):
        scores = lines(folder / f"{method}-{n}.jsonl")
        for row, s in zip(val, scores, strict=True):
            assert row["id"] == s["id"]
            assert metrics(a["task"], s["pred"], row) == {
                k: v for k, v in s.items() if k not in ("id", "pred")
            }
    print(folder.name, method, step, "ok", flush=True)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        p = Path(path)
        verify(p.parent, p.stem)

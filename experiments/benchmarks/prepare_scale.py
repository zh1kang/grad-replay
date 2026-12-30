"""Build leak-free 2x (40-para) and 4x (80-para) MuSiQue datasets holding evidence fixed."""

import hashlib
import json
import re
import string
from pathlib import Path

import numpy as np

from prepare import LIMIT, ids, process

ROOT = Path("prepared")


def norm_text(s):
    return " ".join(
        s.lower().translate(str.maketrans("", "", string.punctuation)).split()
    )


def build():
    raw_by_id = {}
    with open("raw/train.jsonl") as f:
        for line in f:
            row = json.loads(line)
            raw_by_id[row["id"]] = row

    for split in ("train", "val"):
        base_rows = [
            json.loads(s)
            for s in (ROOT / f"musique-{split}.jsonl").read_text().splitlines()
        ]
        # Build split-internal pool of distractor paragraphs ONLY from this split
        pool = []
        for r in base_rows:
            orig = raw_by_id[r["id"]]
            for p in orig["paragraphs"]:
                pool.append(
                    {
                        "source_id": r["id"],
                        "title": p["title"],
                        "title_norm": norm_text(p["title"]),
                        "text": p["title"] + ". " + p["paragraph_text"],
                        "text_norm": norm_text(p["title"] + " " + p["paragraph_text"]),
                    }
                )

        # Save 1x support metadata too
        meta1x = []
        for r in base_rows:
            orig = raw_by_id[r["id"]]
            cap = LIMIT - r["body_start"] - 6
            off = 0
            sup = []
            for p in orig["paragraphs"]:
                ntok = len(ids(p["title"] + ". " + p["paragraph_text"]))
                cnt = (ntok + cap - 1) // cap
                if p["is_supporting"]:
                    sup.append(list(range(off, off + cnt)))
                off += cnt
            assert off == len(r["chunks"])
            meta1x.append({"id": r["id"], "support_groups": sup, "n_chunks": off})
        (ROOT / f"musique-{split}-meta.jsonl").write_text(
            "".join(json.dumps(m, separators=(",", ":")) + "\n" for m in meta1x)
        )

        for mult, target_paras in ((2, 40), (4, 80)):
            rng = np.random.default_rng(1000 * mult + (0 if split == "train" else 1))
            out_rows = []
            out_meta = []
            pool_n = len(pool)
            for r in base_rows:
                orig = raw_by_id[r["id"]]
                answers = [orig["answer"]] + orig["answer_aliases"]
                ans_norms = [norm_text(a) for a in answers if len(norm_text(a)) >= 2]
                existing_titles = {norm_text(p["title"]) for p in orig["paragraphs"]}
                paras = [
                    (p["title"] + ". " + p["paragraph_text"], bool(p["is_supporting"]))
                    for p in orig["paragraphs"]
                ]
                need = target_paras - len(paras)
                assert need > 0
                added = []
                tries = 0
                while len(added) < need:
                    tries += 1
                    assert tries < 50000, f"Could not sample distractors for {r['id']}"
                    cand = pool[int(rng.integers(0, pool_n))]
                    if cand["source_id"] == r["id"]:
                        continue
                    if cand["title_norm"] in existing_titles:
                        continue
                    if any(
                        re.search(r"\b" + re.escape(a) + r"\b", cand["text_norm"])
                        for a in ans_norms
                    ):
                        continue
                    existing_titles.add(cand["title_norm"])
                    added.append((cand["text"], False))
                combined = paras + added
                perm = rng.permutation(len(combined)).tolist()
                shuffled = [combined[i] for i in perm]
                texts = [t for t, _ in shuffled]
                flags = [f for _, f in shuffled]
                proc = process((r["id"], orig["question"], texts, answers), "musique")
                # Compute chunk indices for supporting paragraphs
                cap = LIMIT - proc["body_start"] - 6
                off = 0
                sup = []
                for t, is_sup in zip(texts, flags, strict=True):
                    cnt = (len(ids(t)) + cap - 1) // cap
                    if is_sup:
                        sup.append(list(range(off, off + cnt)))
                    off += cnt
                assert off == len(proc["chunks"])
                assert len(sup) == sum(
                    bool(p["is_supporting"]) for p in orig["paragraphs"]
                )
                out_rows.append(proc)
                out_meta.append({"id": r["id"], "support_groups": sup, "n_chunks": off})

            name = f"musique{mult}x"
            path = ROOT / f"{name}-{split}.jsonl"
            path.write_text(
                "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in out_rows)
            )
            (ROOT / f"{name}-{split}-meta.jsonl").write_text(
                "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in out_meta)
            )
            chunks = [len(x["chunks"]) for x in out_rows]
            toks = [x["context_tokens"] for x in out_rows]
            sup_pos = [
                g[0] / m["n_chunks"] for m in out_meta for g in m["support_groups"]
            ]
            print(
                f"{name}-{split}: n={len(out_rows)} "
                f"chunks min/med/mean/max={min(chunks)}/{np.median(chunks):.0f}/{np.mean(chunks):.2f}/{max(chunks)} "
                f"toks mean={np.mean(toks):.0f} "
                f"sup_pos mean={np.mean(sup_pos):.3f} "
                f"sha={hashlib.sha256(path.read_bytes()).hexdigest()[:12]}"
            )


if __name__ == "__main__":
    build()

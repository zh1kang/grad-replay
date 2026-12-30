"""Prepare QASPER v0.3 full-text scientific papers (disjoint train/val/official-dev)."""

import hashlib
import json
from pathlib import Path

import numpy as np

from prepare import LIMIT, TOKENIZER


def ids(s):
    return [
        t for t in TOKENIZER.encode(s, add_special_tokens=False).ids if t not in (0, 1)
    ]


ROOT = Path("prepared")
MAX_CHUNKS = 64


def extract_answer(ans):
    if ans.get("unanswerable"):
        return "Unanswerable"
    if ans.get("yes_no") is not None:
        return "Yes" if ans["yes_no"] else "No"
    spans = [s.strip() for s in ans.get("extractive_spans", []) if s and s.strip()]
    if spans:
        return ", ".join(spans)
    ff = (ans.get("free_form_answer") or "").strip()
    return ff


def build_paper_rows(data_dict):
    rows = []
    for pid, paper in data_dict.items():
        paras = []
        title = (paper.get("title") or "").strip()
        abstract = (paper.get("abstract") or "").strip()
        if title:
            paras.append(f"Title: {title}")
        if abstract:
            paras.append(f"Abstract: {abstract}")
        for sec in paper.get("full_text", []):
            sname = (sec.get("section_name") or "").strip()
            for idx_p, ptxt in enumerate(sec.get("paragraphs", [])):
                ptxt = (ptxt or "").strip()
                if not ptxt:
                    continue
                if idx_p == 0 and sname:
                    paras.append(f"{sname}. {ptxt}")
                else:
                    paras.append(ptxt)
        if not paras:
            continue
        for qa in paper.get("qas", []):
            q = qa["question"].strip()
            answers = []
            ev_texts = set()
            for ann in qa["answers"]:
                a = extract_answer(ann["answer"])
                if a:
                    answers.append(a)
                for ev in ann["answer"].get("evidence", []):
                    if ev and not ev.startswith("FLOAT SELECTED:"):
                        ev_texts.add(ev.strip())
            if not answers:
                continue
            header = ids("Answer briefly. Question: " + q + " Context:")
            cap = LIMIT - len(header) - 6
            if cap <= 32:
                continue
            # Pack paragraphs sequentially into 256-token chunks while tracking evidence chunks
            chunks = []
            sup_chunks = []
            cur = []
            cur_has_ev = False
            for ptxt in paras:
                is_ev = any(ev in ptxt for ev in ev_texts) if ev_texts else False
                ptoks = ids(ptxt)
                if cur and len(cur) + len(ptoks) > cap:
                    if cur_has_ev:
                        sup_chunks.append(len(chunks))
                    chunks.append(cur)
                    cur = []
                    cur_has_ev = False
                if len(ptoks) > cap:
                    for j in range(0, len(ptoks), cap):
                        if is_ev:
                            sup_chunks.append(len(chunks))
                        chunks.append(ptoks[j : j + cap])
                else:
                    cur.extend(ptoks)
                    cur_has_ev = cur_has_ev or is_ev
            if cur:
                if cur_has_ev:
                    sup_chunks.append(len(chunks))
                chunks.append(cur)
            if len(chunks) < 8:
                continue
            if len(chunks) > MAX_CHUNKS:
                chunks = chunks[:MAX_CHUNKS]
                sup_chunks = [c for c in sup_chunks if c < MAX_CHUNKS]
            fields = [
                header + ids(f"{i + 1}.") + toks + [1] for i, toks in enumerate(chunks)
            ]
            assert all(len(z) <= LIMIT for z in fields)
            tgt = ids(answers[0])[:63] + [1]
            rows.append(
                (
                    pid,
                    {
                        "id": f"{pid}__{qa['question_id']}",
                        "paper_id": pid,
                        "question": q,
                        "answers": answers,
                        "target": tgt,
                        "chunks": fields,
                        "body_start": len(header),
                        "context_tokens": sum(map(len, chunks)),
                    },
                    {
                        "id": f"{pid}__{qa['question_id']}",
                        "support_chunks": sorted(set(sup_chunks)),
                        "n_chunks": len(fields),
                    },
                )
            )
    return rows


def build():
    raw_train = json.loads(Path("raw/qasper/qasper-train-v0.3.json").read_text())
    raw_dev = json.loads(Path("raw/qasper/qasper-dev-v0.3.json").read_text())
    assert not (set(raw_train) & set(raw_dev))

    # Split train papers disjointly into internal val (256 QAs) and train (2048 QAs)
    rng = np.random.default_rng(339)
    tr_papers = sorted(raw_train)
    rng.shuffle(tr_papers)
    all_tr = build_paper_rows(raw_train)
    by_paper = {}
    for pid, row, meta in all_tr:
        by_paper.setdefault(pid, []).append((row, meta))

    val_items, train_items = [], []
    for pid in tr_papers:
        items = by_paper.get(pid, [])
        if len(val_items) < 256:
            val_items.extend(items)
        else:
            train_items.extend(items)
    val_items = val_items[:256]
    rng.shuffle(train_items)
    train_items = train_items[:2048]
    assert len(train_items) == 2048 and len(val_items) == 256
    assert not (
        {r["paper_id"] for r, _ in train_items} & {r["paper_id"] for r, _ in val_items}
    )

    dev_items = [(r, m) for _, r, m in build_paper_rows(raw_dev)]

    for split, items in [
        ("train", train_items),
        ("val", val_items),
        ("dev", dev_items),
    ]:
        p = ROOT / f"qasper-{split}.jsonl"
        p.write_text(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r, _ in items)
        )
        (ROOT / f"qasper-{split}-meta.jsonl").write_text(
            "".join(json.dumps(m, separators=(",", ":")) + "\n" for _, m in items)
        )
        ch = [len(r["chunks"]) for r, _ in items]
        tk = [r["context_tokens"] for r, _ in items]
        print(
            f"qasper-{split}: n={len(items)} papers={len({r['paper_id'] for r, _ in items})} "
            f"chunks min/med/mean/max={min(ch)}/{np.median(ch):.0f}/{np.mean(ch):.2f}/{max(ch)} "
            f"toks mean={np.mean(tk):.0f} sha={hashlib.sha256(p.read_bytes()).hexdigest()[:12]}"
        )


if __name__ == "__main__":
    build()

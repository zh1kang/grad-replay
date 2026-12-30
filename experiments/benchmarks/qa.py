"""Independent T5 windows with full decoder cross-attention and selective replay."""

import collections
import json
import math
import re
import string
from functools import lru_cache

import torch
from steps import batch_pps_weights, pps_weights, probabilities, weights
from tokenizers import Tokenizer
from torch.utils.checkpoint import checkpoint
from transformers import T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

TOK = Tokenizer.from_file("raw/tokenizer.json")
ROOMS = {"bathroom", "bedroom", "garden", "hallway", "kitchen", "office"}
ALL_METHODS = (
    "full",
    "checkpoint",
    "frozen",
    "gradient",
    "gradient_pps",
    "gradient_batch_pps",
    "attention",
    "attention_pps",
    "uniform",
    "preselect",
    "top",
    "retrieve",
)


def load(task, split):
    with open(f"prepared/{task}-{split}.jsonl") as f:
        return [json.loads(s) for s in f]


def model(model_dir="raw"):
    m = T5ForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, attn_implementation="sdpa"
    )
    # Flan-T5 has an untied output matrix. Do not scale the decoder like tied T5.
    assert (
        m.lm_head.weight is not m.shared.weight and not m.config.scale_decoder_outputs
    )
    assert (
        m.shared.weight
        is m.encoder.embed_tokens.weight
        is m.decoder.embed_tokens.weight
    )
    m.shared.weight.requires_grad_(False)
    m.decoder.set_attn_implementation("eager")
    assert (
        m.decoder.block[0].layer[1].EncDecAttention.config._attn_implementation
        == "eager"
    )
    # Disable dropout during both passes. Autograd remains enabled.
    return m.eval().cuda()


@lru_cache(maxsize=2048)
def prefix_length(i):
    return len(TOK.encode(str(i + 1) + ".", add_special_tokens=False).ids)


def retrieve(row, k):
    terms = set(TOK.encode(row["question"], add_special_tokens=False).ids)
    docs = [
        collections.Counter(z[row["body_start"] + prefix_length(i) : -1])
        for i, z in enumerate(row["chunks"])
    ]
    df = collections.Counter(t for d in docs for t in d if t in terms)
    avg = sum(d.total() for d in docs) / len(docs)
    scores = [
        sum(
            math.log((len(docs) + 1) / (df[t] + 0.5))
            * d[t]
            * 2.2
            / (d[t] + 1.2 * (0.25 + 0.75 * d.total() / avg))
            for t in terms
            if t in d
        )
        for d in docs
    ]
    return sorted(sorted(range(len(docs)), key=lambda i: -scores[i])[:k])


def collate(rows, short=0):
    chunks = [
        r["chunks"] if not short else [r["chunks"][j] for j in retrieve(r, short)]
        for r in rows
    ]
    n = max(map(len, chunks))
    seq = max(len(c) for doc in chunks for c in doc)
    width = (seq + 7) // 8 * 8
    x = torch.zeros(len(rows), n, width, dtype=torch.long)
    y = torch.full(
        (len(rows), max(len(r["target"]) for r in rows)), -100, dtype=torch.long
    )
    for i, (row, doc) in enumerate(zip(rows, chunks)):
        y[i, : len(row["target"])] = torch.tensor(row["target"])
        for j, c in enumerate(doc):
            x[i, j, : len(c)] = torch.tensor(c)
    return x.cuda(), y.cuda()


def encode(m, x):
    return m.encoder(
        input_ids=x, attention_mask=x.ne(0), return_dict=True
    ).last_hidden_state


def encode_batched(m, flat_x, micro=128, ckpt=False):
    if len(flat_x) == 0:
        return m.encoder.embed_tokens(flat_x)
    if not ckpt and len(flat_x) <= micro:
        return encode(m, flat_x)
    parts = []
    for sub in flat_x.split(micro):
        if ckpt:
            parts.append(checkpoint(encode, m, sub, use_reentrant=False))
        else:
            parts.append(encode(m, sub))
    return torch.cat(parts, dim=0)


def memory(m, x, micro=128, ckpt=False):
    b, n, l = x.shape
    live = x[:, :, 0].reshape(-1).ne(0)
    h = encode_batched(m, x.flatten(0, 1)[live], micro=micro, ckpt=ckpt)
    out = h.new_zeros(b * n, l, h.shape[-1])
    out[live] = h
    return out.view(b, n, l, -1)


def read(m, x, h, y, attn=False):
    return m(
        encoder_outputs=BaseModelOutput(last_hidden_state=h.flatten(1, 2)),
        attention_mask=x.flatten(1).ne(0),
        labels=y,
        output_attentions=attn,
        use_cache=False,
    )


def cross_attention_score(out, y, b, n, l, num_layers):
    assert len(out.cross_attentions) == num_layers
    return (
        sum(
            (a.detach().float().mean(1) * y.ne(-100).unsqueeze(-1)).sum(1)
            for a in out.cross_attentions
        )
        .reshape(b, n, l)
        .sum(-1)
    )


def backward(m, x, y, method, k=4, generator=None):
    b, n, l = x.shape
    valid = x[:, :, 0].ne(0)
    if method in ("full", "checkpoint", "frozen", "retrieve"):
        is_ckpt = method == "checkpoint"
        with torch.set_grad_enabled(method != "frozen"):
            h = memory(
                m,
                x,
                micro=(32 if m.config.num_layers >= 12 else 64) if is_ckpt else 256,
                ckpt=is_ckpt,
            )
        loss = read(m, x, h, y).loss
        loss.backward()
        return loss.detach(), 0 if method == "frozen" else int(valid.sum())

    if method == "preselect":
        if (valid.sum(1) < k).any():
            raise ValueError("k exceeds valid chunk count")
        idx = torch.multinomial(
            valid.float(), k, replacement=False, generator=generator
        )
        selected = torch.zeros_like(valid).scatter_(1, idx, True).flatten()
        live_mask = valid.flatten()
        sel_ids = selected.nonzero().flatten()
        other_mask = live_mask & ~selected
        other_ids = other_mask.nonzero().flatten()
        flat_x = x.flatten(0, 1)
        live_h = encode_batched(m, flat_x[sel_ids], micro=128, ckpt=False)
        scale = valid.sum(1).repeat_interleave(n)[sel_ids].float() / k
        live_h.register_hook(lambda g: (g.float() * scale[:, None, None]).to(g.dtype))
        with torch.no_grad():
            other_h = encode_batched(m, flat_x[other_ids], micro=128, ckpt=False)
        h = live_h.new_zeros((b * n, l, live_h.shape[-1]))
        if len(other_ids):
            h[other_ids] = other_h
        h = h.index_copy(0, sel_ids, live_h).view(b, n, l, -1)
        loss = read(m, x, h, y).loss
        loss.backward()
        return loss.detach(), len(sel_ids)

    with torch.no_grad():
        h = memory(m, x, micro=64 if m.config.num_layers >= 24 else 128, ckpt=False)
    h.requires_grad_()
    need_attn = method in ("attention", "attention_pps")
    out = read(m, x, h, y, need_attn)
    out.loss.backward()
    u = h.grad.detach()
    if method == "exact":
        w = valid.float()
    elif method == "gradient_batch_pps":
        score = u.float().norm(dim=(-2, -1))
        w = batch_pps_weights(score, valid, k, generator=generator)
    elif method == "top":
        score = u.float().norm(dim=(-2, -1)).masked_fill(~valid, -1.0)
        idx = score.topk(k, dim=1).indices
        w = torch.zeros_like(score).scatter_(1, idx, 1.0) * valid.float()
    else:
        if method in ("gradient", "gradient_pps"):
            score = u.float().norm(dim=(-2, -1))
        elif method in ("attention", "attention_pps"):
            score = cross_attention_score(out, y, b, n, l, m.config.num_decoder_layers)
        elif method == "uniform":
            score = valid.float()
        else:
            raise ValueError(method)
        p = probabilities(score, valid)
        if method.endswith("_pps"):
            w = pps_weights(p, k, generator=generator)
        else:
            idx = torch.multinomial(p, k, True, generator=generator)
            w = weights(p, idx)
    ids = w.flatten().nonzero().flatten()
    flat_x = x.flatten(0, 1)
    flat_u = u.flatten(0, 1)
    flat_w = w.flatten()
    for sub in ids.split(64 if m.config.num_layers >= 24 else 128):
        encoded = encode(m, flat_x[sub])
        encoded.backward((flat_u[sub].float() * flat_w[sub, None, None]).to(encoded))
    return out.loss.detach(), len(ids)


def normalize(s):
    raw = s.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", raw).split()


def metrics(task, pred, row):
    if task.startswith("oolong"):
        p_clean = (
            pred.lower().replace("label:", "").replace("answer:", "").strip().strip(".")
        )
        golds = [g.lower().strip().strip(".") for g in row["answers"]]
        return {
            "accuracy": int(any(p_clean == g or p_clean.startswith(g) for g in golds))
        }
    if task.startswith("babi"):
        first = pred.lower().split(".")[0].split("<context>")[0].split("<example>")[0]
        found = {k for k in ROOMS if k in first and k not in row["question"].lower()}
        return {"accuracy": int(found == {row["answers"][0].strip().lower()})}
    p = normalize(pred)
    gold = [normalize(s) for s in row["answers"]]

    def f1(g):
        if not g or not p:
            return float(g == p)
        common = collections.Counter(p) & collections.Counter(g)
        return 2 * common.total() / (len(p) + len(g))

    return {"f1": max(map(f1, gold)), "em": int(p in gold)}


@torch.no_grad()
def evaluate(m, task, rows):
    preds = []
    for start in range(0, len(rows), 8):
        batch = rows[start : start + 8]
        x, _ = collate(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = memory(m, x, micro=64 if m.config.num_layers >= 24 else 128, ckpt=False)
            out = m.generate(
                encoder_outputs=BaseModelOutput(last_hidden_state=h.flatten(1, 2)),
                attention_mask=x.flatten(1).ne(0),
                max_new_tokens=24,
                do_sample=False,
            )
        for row, seq in zip(batch, out.cpu().tolist(), strict=True):
            text = TOK.decode(seq, skip_special_tokens=True).strip()
            preds.append({"id": row["id"], "pred": text, **metrics(task, text, row)})
    keys = [k for k in preds[0] if k not in ("id", "pred")]
    return {k: sum(p[k] for p in preds) / len(preds) for k in keys}, preds

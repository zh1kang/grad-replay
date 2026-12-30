import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def probabilities(score, valid, eps=0.01):
    score = score.detach().float().masked_fill(~valid, 0.0)
    total = score.sum(1, keepdim=True)
    uniform = valid.float() / valid.sum(1, keepdim=True)
    normalized = torch.where(total > 0, score / total.clamp_min(1e-38), uniform)
    return (1 - eps) * normalized + eps * uniform


def weights(p, ids):
    counts = torch.zeros_like(p).scatter_add_(
        1, ids, torch.ones_like(ids, dtype=p.dtype)
    )
    return counts / (ids.shape[1] * p.masked_fill(p == 0, 1))


def encode(model, x, micro=256):
    if len(x) <= micro:
        return model.encoder(x)
    return torch.cat([model.encoder(v) for v in x.split(micro)])


def forward(model, b, frozen=False, ckpt=False):
    x = b.tokens.flatten(0, 1)
    with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen):
        h = (
            checkpoint(encode, model, x, use_reentrant=False)
            if ckpt
            else encode(model, x)
        )
    return model.read(h.unflatten(0, b.valid.shape), b)[0]


def backward(model, b, method, k=2, rng=None, fixed=None):
    valid = b.valid
    x = b.tokens.flatten(0, 1)
    if method in ("full", "frozen", "checkpoint"):
        logits = forward(model, b, method == "frozen", method == "checkpoint")
        loss = F.cross_entropy(logits.float(), b.answer)
        loss.backward()
        return loss.detach(), 0 if method == "frozen" else len(x)
    if method == "preselect":
        if (valid.sum(1) < k).any():
            raise ValueError("K exceeds the number of valid chunks")
        idx = torch.multinomial(valid.float(), k, replacement=False, generator=rng)
        selected = torch.zeros_like(valid).scatter_(1, idx, True).flatten()
        ids = selected.nonzero().flatten()
        live = encode(model, x[ids])
        with torch.no_grad():
            other = encode(model, x[~selected]) if (~selected).any() else live[:0]
        scale = valid.sum(1).repeat_interleave(valid.size(1))[ids].float() / k
        live.register_hook(lambda g: g * scale[:, None, None].to(g))
        h = live.new_empty((len(x), *live.shape[1:]))
        h[~selected] = other
        h = h.index_copy(0, ids, live)
        loss = F.cross_entropy(
            model.read(h.unflatten(0, valid.shape), b)[0].float(), b.answer
        )
        loss.backward()
        return loss.detach(), len(ids)
    with torch.no_grad():
        h = encode(model, x).unflatten(0, valid.shape)
    h.requires_grad_()
    logits, attn = model.read(h, b, method == "attention")
    loss = F.cross_entropy(logits.float(), b.answer)
    loss.backward()
    u = h.grad.detach()
    if method == "exact":
        w = valid.float()
    elif method in ("gradient", "uniform", "attention", "top"):
        if method == "uniform":
            s = valid.float()
        elif method == "attention":
            s = attn
        else:
            s = torch.linalg.vector_norm(u.float(), dim=(-1, -2))
        if method == "top":
            idx = s.masked_fill(~valid, -1).topk(k, dim=1).indices
            w = torch.zeros_like(s).scatter_(1, idx, 1.0) * valid
        else:
            p = probabilities(s, valid)
            idx = (
                fixed
                if fixed is not None
                else torch.multinomial(p, k, True, generator=rng)
            )
            w = weights(p, idx)
    else:
        raise ValueError(method)
    ids = w.flatten().nonzero().flatten()
    grad = u.flatten(0, 1)
    for subset in ids.split(256):
        replay = model.encoder(x[subset])
        replay.backward(
            (grad[subset].float() * w.flatten()[subset, None, None]).to(replay)
        )
    return loss.detach(), len(ids)


def pps_inclusion(p, k):
    """Exact vectorized inclusion probabilities pi_i = min(1, lam * p_i) summing to k per row."""
    p64 = p.detach().to(torch.float64)
    valid_cnt = (p64 > 0).sum(dim=1)
    if (valid_cnt < k).any():
        raise ValueError(f"k={k} exceeds valid chunks")
    sv, _ = torch.sort(p64, dim=1, descending=True)
    # Suffix sums starting at index c = 0..k-1
    suffix = sv.flip(1).cumsum(dim=1).flip(1)[:, :k]
    rem = (k - torch.arange(k, device=p.device, dtype=torch.float64)).unsqueeze(0)
    cand = rem / suffix.clamp_min(1e-38)
    ok = (cand * sv[:, :k] <= 1.0 + 1e-12) & (sv[:, :k] > 0)
    # Smallest c where ok is True; fallback to k-1
    first_c = ok.to(torch.int64).argmax(dim=1)
    has_ok = ok.any(dim=1)
    lam = cand.gather(1, first_c.unsqueeze(1)).squeeze(1)
    fallback_lam = 1.0 / sv[:, k - 1].clamp_min(1e-38)
    lam = torch.where(has_ok, lam, fallback_lam)
    pi = (lam.unsqueeze(1) * p64).clamp(max=1.0)
    pi = torch.where(p64 > 0, pi, torch.zeros_like(pi))
    full_mask = (valid_cnt == k).unsqueeze(1)
    pi = torch.where(full_mask, (p64 > 0).to(torch.float64), pi)
    return pi


def pps_weights(p, k, generator=None):
    """Vectorized unbiased Horvitz-Thompson weights via randomly permuted systematic PPS."""
    pi = pps_inclusion(p, k)
    b, n = pi.shape
    # Random permutation over valid entries (invalid entries pushed to end via key=2.0)
    keys = torch.rand((b, n), generator=generator, device=p.device, dtype=torch.float32)
    keys = keys.masked_fill(pi <= 0, 2.0)
    perm = torch.argsort(keys, dim=1)
    ordered_pi = pi.gather(1, perm)
    cum = ordered_pi.cumsum(dim=1)
    # Clamp tail to exact k so probes in [0, k) never overshoot
    cum = cum.clamp(max=float(k))
    cum[:, -1] = float(k)
    u = torch.rand((b, 1), generator=generator, device=p.device, dtype=torch.float64)
    probes = u + torch.arange(k, device=p.device, dtype=torch.float64).unsqueeze(0)
    pos = torch.searchsorted(cum, probes, right=True).clamp(max=n - 1)
    chosen = perm.gather(1, pos)
    chosen_pi = pi.gather(1, chosen)
    w = torch.zeros((b, n), dtype=torch.float32, device=p.device)
    w.scatter_(1, chosen, (1.0 / chosen_pi).to(torch.float32))
    return w


def batch_pps_weights(score, valid, k_avg, eps=0.01, generator=None):
    """Joint batch-level Horvitz-Thompson PPS across all B*N valid chunks (budget = B*k_avg)."""
    b, n = score.shape
    flat_valid = valid.flatten()
    total_k = b * k_avg
    # Normalize globally across all valid chunks in the batch, mixing eps uniform mass
    s = score.detach().float().masked_fill(~valid, 0.0).flatten()
    total_s = s.sum()
    n_valid = flat_valid.sum().float().clamp_min(1.0)
    unif = flat_valid.float() / n_valid
    norm = torch.where(total_s > 0, s / total_s.clamp_min(1e-38), unif)
    p = ((1.0 - eps) * norm + eps * unif).unsqueeze(0)
    w = pps_weights(p, total_k, generator=generator)
    return w.view(b, n)

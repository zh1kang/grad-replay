"""Vectorized Horvitz-Thompson systematic PPS sampling and selective encoder replay.

All samplers are guarded against padded rows (valid_cnt <= k), all-zero rows,
k == 0, k > n, and non-finite scores so weights never become inf or NaN.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


def mix_uniform_floor(
    scores: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 0.01,
) -> torch.Tensor:
    """Normalize non-negative scores per row and mix in a uniform floor `eps` over valid items.

    Rows with no valid items (or zero mask) return all zeros.
    Rows with valid items whose scores are all zero fall back to uniform over valid items.
    """
    if not (0.0 <= eps <= 1.0):
        raise ValueError(f"eps must be in [0, 1], got {eps}")
    s = torch.nan_to_num(scores.detach().to(torch.float64), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    if mask is not None:
        valid = mask.to(torch.bool)
        s = torch.where(valid, s, torch.zeros_like(s))
    else:
        valid = torch.ones_like(s, dtype=torch.bool)
    valid_cnt = valid.sum(dim=-1, keepdim=True)
    uniform = torch.where(valid, 1.0 / valid_cnt.clamp_min(1).to(torch.float64), torch.zeros_like(s))
    total = s.sum(dim=-1, keepdim=True)
    norm = torch.where(total > 0, s / total.clamp_min(1e-38), uniform)
    p = (1.0 - eps) * norm + eps * uniform
    return torch.where(valid, p, torch.zeros_like(p))


def pps_inclusion(p: torch.Tensor, k: int) -> torch.Tensor:
    """Exact vectorized inclusion probabilities pi_i = min(1, lam * p_i) summing to min(k, valid_cnt).

    Args:
        p: Tensor of shape ``(B, N)`` with non-negative scores/probabilities.
            Entries ``<= 0`` (or non-finite) are treated as padding / excluded.
        k: Per-row sampling budget (``k >= 0``).

    Returns:
        ``float64`` tensor of shape ``(B, N)`` with ``pi_i in [0, 1]`` and row sums ``min(k, valid_cnt)``.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    if p.ndim != 2:
        raise ValueError(f"Expected 2D tensor (B, N), got shape {tuple(p.shape)}")
    _, n = p.shape
    p64 = torch.nan_to_num(p.detach().to(torch.float64), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    if k == 0 or n == 0:
        return torch.zeros_like(p64)
    valid = p64 > 0
    valid_cnt = valid.sum(dim=1)
    k_eff = min(k, n)
    sv, _ = torch.sort(p64, dim=1, descending=True)
    suffix = sv.flip(1).cumsum(dim=1).flip(1)[:, :k_eff]
    rem = (k_eff - torch.arange(k_eff, device=p.device, dtype=torch.float64)).unsqueeze(0)
    cand = rem / suffix.clamp_min(1e-38)
    ok = (cand * sv[:, :k_eff] <= 1.0 + 1e-12) & (sv[:, :k_eff] > 0)
    first_c = ok.to(torch.int64).argmax(dim=1)
    lam = torch.where(
        ok.any(dim=1),
        cand.gather(1, first_c.unsqueeze(1)).squeeze(1),
        1.0 / sv[:, k_eff - 1].clamp_min(1e-38),
    )
    pi = (lam.unsqueeze(1) * p64).clamp(max=1.0)
    pi = torch.where(valid, pi, torch.zeros_like(pi))
    full_row = (valid_cnt <= k).unsqueeze(1)
    return torch.where(full_row, valid.to(torch.float64), pi)


def pps_weights(
    p: torch.Tensor,
    k: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Vectorized unbiased Horvitz-Thompson weights via randomly permuted systematic PPS.

    Each row with ``valid_cnt > k`` selects exactly ``k`` distinct valid indices with marginal
    inclusion probability ``pi_i`` and assigns weight ``1 / pi_i`` (so ``E[w_i] = 1``).
    Rows with ``valid_cnt <= k`` deterministically select every valid index with weight ``1.0``.
    Padding / invalid entries always receive weight ``0.0``.
    """
    if p.ndim != 2:
        raise ValueError(f"Expected 2D tensor (B, N), got shape {tuple(p.shape)}")
    b, n = p.shape
    w = torch.zeros((b, n), dtype=torch.float32, device=p.device)
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    if k == 0 or n == 0:
        return w
    pi = pps_inclusion(p, k)
    valid = pi > 0
    full_row = valid.sum(dim=1) <= k
    k_eff = min(k, n)
    keys = torch.rand((b, n), generator=generator, device=p.device).masked_fill(~valid, 2.0)
    perm = torch.argsort(keys, dim=1)
    cum = pi.gather(1, perm).cumsum(dim=1).clamp(max=float(k_eff))
    cum[:, -1] = float(k_eff)
    u = torch.rand((b, 1), generator=generator, device=p.device, dtype=torch.float64)
    probes = u + torch.arange(k_eff, device=p.device, dtype=torch.float64).unsqueeze(0)
    pos = torch.searchsorted(cum, probes, right=True).clamp(max=n - 1)
    chosen = perm.gather(1, pos)
    chosen_pi = pi.gather(1, chosen)
    chosen_w = torch.where(chosen_pi > 0, 1.0 / chosen_pi.clamp_min(1e-38), torch.zeros_like(chosen_pi))
    w.scatter_(1, chosen, chosen_w.to(torch.float32))
    return torch.where(full_row.unsqueeze(1), valid.to(torch.float32), w)


def batch_pps_weights(
    p: torch.Tensor,
    total_k: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Joint batch-level Horvitz-Thompson systematic PPS across all ``B * N`` chunks."""
    if p.ndim != 2:
        raise ValueError(f"Expected 2D tensor (B, N), got shape {tuple(p.shape)}")
    return pps_weights(p.reshape(1, -1), total_k, generator=generator).reshape_as(p)


def selective_encoder_replay(
    encode_fn: Callable[[torch.Tensor], torch.Tensor],
    reader_loss_fn: Callable[[torch.Tensor], torch.Tensor],
    chunks: torch.Tensor,
    k: int,
    *,
    chunk_mask: torch.Tensor | None = None,
    eps: float = 0.01,
    batch_level: bool = False,
    micro_batch_size: int | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read all chunks under no_grad, backprop reader, then replay only selected chunks with HT weights.

    Notes:
        - Requires deterministic encoder forward between the no-grad pass and replay (e.g., dropout off
          or explicit RNG state save/restore inside ``encode_fn``).
        - ``encode_fn`` maps ``(M, ...)`` chunk inputs to ``(M, ...)`` chunk hidden states.
        - ``reader_loss_fn`` maps ``(B, N, ...)`` full-document representations to a scalar loss.
        - Passing ``micro_batch_size`` replays the selected chunks in small slices to keep peak VRAM
          at or below activation checkpointing.

    Returns:
        ``(loss_detached, weights)`` where ``weights`` has shape ``(B, N)``.
    """
    b, n = chunks.shape[:2]
    flat_chunks = chunks.reshape(b * n, *chunks.shape[2:])

    with torch.no_grad():
        h_flat = encode_fn(flat_chunks)
    h_detached = h_flat.reshape(b, n, *h_flat.shape[1:]).detach().requires_grad_(True)

    loss = reader_loss_fn(h_detached)
    loss.backward()
    u = h_detached.grad
    assert u is not None, "reader_loss_fn must depend on encoded chunk representations"

    # Frobenius norm of boundary gradient per chunk.
    norms = u.detach().float().reshape(b, n, -1).norm(dim=-1)
    if batch_level:
        flat_mask = None if chunk_mask is None else chunk_mask.reshape(1, b * n)
        p = mix_uniform_floor(norms.reshape(1, b * n), mask=flat_mask, eps=eps)
        w = pps_weights(p, b * k, generator=generator).reshape(b, n)
    else:
        p = mix_uniform_floor(norms, mask=chunk_mask, eps=eps)
        w = pps_weights(p, k, generator=generator)

    sel = torch.nonzero(w.reshape(-1) > 0, as_tuple=False).squeeze(1)
    if sel.numel() > 0:
        u_flat = u.detach().reshape(b * n, *u.shape[2:])
        w_flat = w.reshape(-1)
        step = sel.numel() if micro_batch_size is None else max(1, int(micro_batch_size))
        for start in range(0, sel.numel(), step):
            idx = sel[start : start + step]
            h_rep = encode_fn(flat_chunks[idx])
            scale = w_flat[idx].to(dtype=h_rep.dtype).reshape(-1, *([1] * (h_rep.ndim - 1)))
            h_rep.backward(u_flat[idx].to(dtype=h_rep.dtype) * scale)

    return loss.detach(), w


@dataclass(frozen=True)
class ReplayStats:
    """Per-step diagnostics returned by :meth:`GradientReplay.backward`."""

    selected_chunks: int
    total_valid_chunks: int
    effective_chunks: float
    certainty_fraction: float
    max_inverse_probability: float


class GradientReplay:
    """Ergonomic two-stage wrapper for gradient-guided selective encoder replay.

    Separates the statistical sampling ``budget`` (K chunks per document) from the
    physical ``replay_batch_size`` (micro-chunks replayed at once) to bound peak VRAM.

    Example:
        >>> replay = GradientReplay(encoder, budget=16, replay_batch_size=8)
        >>> memory = replay.encode(chunks, chunk_mask=mask)
        >>> loss = reader_loss(memory)
        >>> loss.backward()
        >>> stats = replay.backward()
    """

    def __init__(
        self,
        encoder: Callable[[torch.Tensor], torch.Tensor],
        budget: int,
        *,
        replay_batch_size: int | None = None,
        uniform_mix: float = 0.01,
        batch_level: bool = False,
        generator: torch.Generator | None = None,
    ) -> None:
        self.encoder = encoder
        self.budget = int(budget)
        self.replay_batch_size = replay_batch_size
        self.uniform_mix = float(uniform_mix)
        self.batch_level = bool(batch_level)
        self.generator = generator
        self._saved_chunks: torch.Tensor | None = None
        self._saved_mask: torch.Tensor | None = None
        self._saved_memory: torch.Tensor | None = None

    def encode(
        self,
        chunks: torch.Tensor,
        chunk_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode all chunks under ``torch.no_grad()`` and return a grad-enabled boundary tensor."""
        b, n = chunks.shape[:2]
        flat = chunks.reshape(b * n, *chunks.shape[2:])
        with torch.no_grad():
            h_flat = self.encoder(flat)
        memory = h_flat.reshape(b, n, *h_flat.shape[1:]).detach().requires_grad_(True)
        self._saved_chunks = chunks
        self._saved_mask = chunk_mask
        self._saved_memory = memory
        return memory

    def backward(self) -> ReplayStats:
        """Sample chunks from ``memory.grad``, replay with Horvitz-Thompson weights, and return stats."""
        if self._saved_memory is None or self._saved_chunks is None:
            raise RuntimeError("Call GradientReplay.encode(...) before GradientReplay.backward().")
        u = self._saved_memory.grad
        if u is None:
            raise RuntimeError("Boundary tensor has no gradient; call loss.backward() first.")

        chunks = self._saved_chunks
        mask = self._saved_mask
        self._saved_chunks = None
        self._saved_mask = None
        self._saved_memory = None

        b, n = chunks.shape[:2]
        norms = u.detach().float().reshape(b, n, -1).norm(dim=-1)
        valid = torch.ones((b, n), dtype=torch.bool, device=norms.device) if mask is None else mask.to(torch.bool)
        valid_norms = torch.where(valid, norms, torch.zeros_like(norms))
        n_eff = float(
            ((valid_norms.sum(dim=-1) ** 2) / valid_norms.pow(2).sum(dim=-1).clamp_min(1e-38)).mean().item()
        )

        if self.batch_level:
            p = mix_uniform_floor(norms.reshape(1, b * n), mask=valid.reshape(1, b * n), eps=self.uniform_mix)
            pi = pps_inclusion(p, b * self.budget).reshape(b, n)
            w = pps_weights(p, b * self.budget, generator=self.generator).reshape(b, n)
        else:
            p = mix_uniform_floor(norms, mask=valid, eps=self.uniform_mix)
            pi = pps_inclusion(p, self.budget)
            w = pps_weights(p, self.budget, generator=self.generator)

        sel = torch.nonzero(w.reshape(-1) > 0, as_tuple=False).squeeze(1)
        if sel.numel() > 0:
            flat_chunks = chunks.reshape(b * n, *chunks.shape[2:])
            u_flat = u.detach().reshape(b * n, *u.shape[2:])
            w_flat = w.reshape(-1)
            step = sel.numel() if self.replay_batch_size is None else max(1, int(self.replay_batch_size))
            for start in range(0, sel.numel(), step):
                idx = sel[start : start + step]
                h_rep = self.encoder(flat_chunks[idx])
                scale = w_flat[idx].to(dtype=h_rep.dtype).reshape(-1, *([1] * (h_rep.ndim - 1)))
                h_rep.backward(u_flat[idx].to(dtype=h_rep.dtype) * scale)

        selected_count = int(sel.numel())
        certainty = int(((pi >= 1.0 - 1e-12) & valid).sum().item())
        max_w = float(w.max().item()) if selected_count > 0 else 0.0
        return ReplayStats(
            selected_chunks=selected_count,
            total_valid_chunks=int(valid.sum().item()),
            effective_chunks=n_eff,
            certainty_fraction=certainty / max(1, selected_count),
            max_inverse_probability=max_w,
        )

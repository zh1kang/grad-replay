"""Fast CPU verification of exact replay and Horvitz-Thompson PPS unbiasedness (no downloads)."""

import torch
import torch.nn as nn

from grad_replay import GradientReplay


def main() -> None:
    torch.manual_seed(0)
    b, n, d = 2, 16, 32
    chunks = torch.randn(b, n, d)
    mask = torch.ones(b, n, dtype=torch.bool)
    mask[0, -3:] = False  # ragged padding check
    # Strongly skewed reader weights so a few chunks carry most gradient mass.
    chunk_importance = torch.linspace(0.05, 1.0, n).pow(4)
    target = torch.randn(b, d)

    enc = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
    reader = nn.Linear(d, d)

    def reader_loss(h: torch.Tensor) -> torch.Tensor:
        w = (chunk_importance * mask.float()).unsqueeze(-1)
        pooled = (h * w).sum(dim=1) / w.sum(dim=1)
        return ((reader(pooled) - target) ** 2).mean()

    # 1. Exact full backprop reference.
    enc.zero_grad()
    reader.zero_grad()
    h_full = enc(chunks.reshape(b * n, d)).reshape(b, n, d)
    reader_loss(h_full).backward()
    ref_enc = torch.cat([p.grad.detach().reshape(-1) for p in enc.parameters()])

    # 2. Full replay with micro-chunking (budget=n, replay_batch_size=4).
    enc.zero_grad()
    reader.zero_grad()
    full_replay = GradientReplay(enc, budget=n, replay_batch_size=4)
    mem = full_replay.encode(chunks, chunk_mask=mask)
    reader_loss(mem).backward()
    full_stats = full_replay.backward()
    rep_enc = torch.cat([p.grad.detach().reshape(-1) for p in enc.parameters()])
    exact_err = (rep_enc - ref_enc).abs().max().item()
    print(f"[PASS] Full micro-batched replay max abs error: {exact_err:.2e} ({full_stats})")
    assert exact_err < 1e-5

    # 3. Unbiasedness of K=4 selective PPS replay over 1,000 independent draws.
    gen = torch.Generator().manual_seed(42)
    pps_replay = GradientReplay(enc, budget=4, replay_batch_size=2, generator=gen)
    acc = torch.zeros_like(ref_enc)
    trials = 1000
    last_stats = None
    for _ in range(trials):
        enc.zero_grad()
        reader.zero_grad()
        mem = pps_replay.encode(chunks, chunk_mask=mask)
        reader_loss(mem).backward()
        last_stats = pps_replay.backward()
        acc += torch.cat([p.grad.detach().reshape(-1) for p in enc.parameters()])

    rel_err = ((acc / trials) - ref_enc).norm() / ref_enc.norm()
    print(f"[PASS] K=4 PPS Monte Carlo relative error ({trials} draws): {rel_err.item():.4f} ({last_stats})")
    assert rel_err.item() < 0.05


if __name__ == "__main__":
    main()

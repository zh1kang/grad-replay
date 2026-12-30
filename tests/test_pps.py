"""Unit and Monte Carlo verification tests for grad_replay."""

import unittest

import torch
import torch.nn as nn

from grad_replay import (
    batch_pps_weights,
    mix_uniform_floor,
    pps_inclusion,
    pps_weights,
    selective_encoder_replay,
)


class TestPPSSampler(unittest.TestCase):
    def test_edge_cases_never_produce_inf_or_crash(self) -> None:
        cases = [
            (torch.tensor([[0.7, 0.2, 0.1, 0.0]]), 2, [2]),
            (torch.tensor([[0.7, 0.3, 0.0]]), 2, [2]),
            (torch.tensor([[0.7, 0.3, 0.0]]), 3, [2]),  # valid_cnt < k (padding guard)
            (torch.tensor([[0.0, 0.0, 0.0]]), 2, [0]),  # all-zero row
            (torch.tensor([[0.7, 0.3]]), 3, [2]),       # k > n
            (torch.tensor([[0.7, 0.3]]), 0, [0]),       # k == 0
            (torch.tensor([[float("nan"), 0.5, float("inf"), -1.0]]), 2, [1]),
        ]
        gen = torch.Generator().manual_seed(0)
        for p, k, expected_counts in cases:
            pi = pps_inclusion(p, k)
            w = pps_weights(p, k, generator=gen)
            self.assertTrue(torch.isfinite(pi).all(), f"non-finite pi for {p}, k={k}")
            self.assertTrue(torch.isfinite(w).all(), f"non-finite w for {p}, k={k}")
            self.assertEqual((w > 0).sum(dim=1).tolist(), expected_counts)
            # Padding / invalid entries always receive 0 weight.
            invalid = ~torch.isfinite(p) | (p <= 0)
            self.assertTrue((w[invalid] == 0).all())

        # Specifically verify [0.7, 0.3, 0], k=3 gives exact [1, 1, 0].
        w_pad = pps_weights(torch.tensor([[0.7, 0.3, 0.0]]), 3, generator=gen)
        self.assertTrue(torch.allclose(w_pad, torch.tensor([[1.0, 1.0, 0.0]])))

        with self.assertRaises(ValueError):
            pps_weights(torch.tensor([[0.5, 0.5]]), -1)

    def test_certainty_units_and_exact_unbiasedness_100k_draws(self) -> None:
        # Row 0: strong certainty unit (0.85) + 4 smaller items, k=2.
        # Row 1: padded row with 4 valid + 1 pad, k=2.
        # Row 2: uniform valid row, k=2.
        p = torch.tensor(
            [
                [0.85, 0.06, 0.04, 0.03, 0.02],
                [0.50, 0.30, 0.15, 0.05, 0.00],
                [0.20, 0.20, 0.20, 0.20, 0.20],
            ],
            dtype=torch.float64,
        )
        k = 2
        pi = pps_inclusion(p, k)
        self.assertAlmostEqual(pi[0, 0].item(), 1.0, places=12)
        self.assertTrue(torch.allclose(pi.sum(dim=1), torch.tensor([2.0, 2.0, 2.0], dtype=torch.float64)))

        draws = 100_000
        gen = torch.Generator().manual_seed(42)
        p_rep = p.repeat(draws, 1)
        w_rep = pps_weights(p_rep, k, generator=gen).reshape(draws, 3, 5)

        # Always exact k distinct valid chunks; certainty unit always weight 1.0.
        self.assertTrue(((w_rep > 0).sum(dim=-1) == k).all())
        self.assertTrue(torch.allclose(w_rep[:, 0, 0], torch.ones(draws)))

        mean_w = w_rep.mean(dim=0)
        expected = (p > 0).to(torch.float32)
        max_err = (mean_w - expected).abs().max().item()
        self.assertLess(max_err, 0.02, f"Monte Carlo unbiasedness error too high: {max_err}")

    def test_batch_pps_unbiasedness_50k_draws(self) -> None:
        p = torch.tensor(
            [
                [0.40, 0.05, 0.05, 0.00],
                [0.35, 0.10, 0.03, 0.02],
            ],
            dtype=torch.float64,
        )
        total_k = 3
        draws = 50_000
        gen = torch.Generator().manual_seed(7)
        acc = torch.zeros_like(p, dtype=torch.float64)
        for _ in range(draws):
            w = batch_pps_weights(p, total_k, generator=gen)
            self.assertEqual(int((w > 0).sum().item()), total_k)
            acc += w.to(torch.float64)
        mean_w = acc / draws
        expected = (p > 0).to(torch.float64)
        self.assertLess((mean_w - expected).abs().max().item(), 0.025)

    def test_selective_encoder_replay_exact_and_unbiased_gradients(self) -> None:
        torch.manual_seed(123)
        b, n, d = 2, 6, 8
        chunks = torch.randn(b, n, d)
        mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
        target = torch.randn(b, d)

        enc = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, d))
        reader = nn.Linear(d, d)

        def reader_loss(h: torch.Tensor) -> torch.Tensor:
            m = mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(dim=1) / m.sum(dim=1)
            return ((reader(pooled) - target) ** 2).mean()

        # 1. Exact full backprop reference.
        enc.zero_grad()
        reader.zero_grad()
        h_full = enc(chunks.reshape(b * n, d)).reshape(b, n, d)
        reader_loss(h_full).backward()
        ref_enc = [p.grad.detach().clone() for p in enc.parameters()]
        ref_rdr = [p.grad.detach().clone() for p in reader.parameters()]

        # 2. Replay with k=n and micro_batch_size=2 must match exact autograd to float precision.
        enc.zero_grad()
        reader.zero_grad()
        selective_encoder_replay(enc, reader_loss, chunks, k=n, chunk_mask=mask, micro_batch_size=2)
        for g_ref, p in zip(ref_enc, enc.parameters()):
            self.assertTrue(torch.allclose(g_ref, p.grad, atol=1e-5, rtol=1e-5))
        for g_ref, p in zip(ref_rdr, reader.parameters()):
            self.assertTrue(torch.allclose(g_ref, p.grad, atol=1e-5, rtol=1e-5))

        # 3. Selective replay with k=2 averaged over 4,000 draws must converge to exact encoder grad.
        gen = torch.Generator().manual_seed(99)
        avg_enc = [torch.zeros_like(g) for g in ref_enc]
        trials = 4000
        for _ in range(trials):
            enc.zero_grad()
            reader.zero_grad()
            selective_encoder_replay(
                enc, reader_loss, chunks, k=2, chunk_mask=mask, micro_batch_size=2, generator=gen
            )
            for acc, p in zip(avg_enc, enc.parameters()):
                acc += p.grad.detach()
        for g_ref, acc in zip(ref_enc, avg_enc):
            rel_err = (acc / trials - g_ref).norm() / g_ref.norm().clamp_min(1e-8)
            self.assertLess(rel_err.item(), 0.05)

    def test_mix_uniform_floor_all_zero_row(self) -> None:
        scores = torch.tensor([[0.0, 0.0, 0.0], [1.0, 3.0, 0.0]])
        mask = torch.tensor([[True, True, False], [True, True, False]])
        p = mix_uniform_floor(scores, mask=mask, eps=0.01)
        self.assertTrue(torch.allclose(p[0], torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64)))
        self.assertAlmostEqual(p[1, 2].item(), 0.0, places=12)
        self.assertAlmostEqual(p[1].sum().item(), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()

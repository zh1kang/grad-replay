import itertools
import json
import unittest
from pathlib import Path

from evidence import coverage
from prepare import signature
from qa import TOK, load, metrics, prefix_length, retrieve


class DatasetTests(unittest.TestCase):
    def test_musique_split(self):
        def signatures(rows):
            questions = {r["question"].strip().lower() for r in rows}
            parts = set().union(*(set(r["id"].split("__")[1].split("_")) for r in rows))
            return questions, parts

        train = signatures(load("musique", "train"))
        val = signatures(load("musique", "val"))
        self.assertFalse(train[0] & val[0])
        self.assertFalse(train[1] & val[1])

    def test_babi_split(self):
        rows = json.loads(Path("raw/qa2.json").read_text())

        def events(part):
            return {signature(rows[int(x["id"])]) for x in load("babi", part)}

        self.assertFalse(events("train") & events("val"))

    def test_encoded_length(self):
        for name in ["musique", "babi"]:
            for split, count in [("train", 2048), ("val", 256)]:
                rows = load(name, split)
                self.assertEqual(len(rows), count)
                self.assertEqual(len({r["id"] for r in rows}), count)
                for row in rows:
                    body = 0
                    for i, z in enumerate(row["chunks"]):
                        start = row["body_start"]
                        end = start + prefix_length(i)
                        self.assertEqual(
                            z[start:end],
                            TOK.encode(str(i + 1) + ".", add_special_tokens=False).ids,
                        )
                        self.assertLessEqual(len(z), 256)
                        self.assertEqual(z[-1], 1)
                        self.assertNotIn(0, z)
                        body += len(z) - end - 1
                    self.assertEqual(body, row["context_tokens"])
                    self.assertEqual(len(set(retrieve(row, 4))), 4)

    def test_metrics(self):
        row = {"question": "Where is the apple?", "answers": ["kitchen"]}
        self.assertEqual(metrics("babi", "The kitchen. Or office.", row)["accuracy"], 1)
        self.assertEqual(metrics("babi", "kitchen or hallway", row)["accuracy"], 0)
        row["answers"] = ["New York City", "NYC"]
        self.assertEqual(metrics("musique", "The NYC!", row), {"f1": 1.0, "em": 1})
        self.assertAlmostEqual(metrics("musique", "New York", row)["f1"], 0.8)

    def test_coverage(self):
        for k in (1, 2, 3, 4):
            exact = (
                sum(
                    1
                    for draws in itertools.product(range(4), repeat=k)
                    if {0, 1} <= set(draws)
                )
                / 4**k
            )
            self.assertAlmostEqual(coverage([0.25, 0.25], k), exact)


class PPSTests(unittest.TestCase):
    def test_pps_inclusion_and_certainty(self):
        import torch
        from steps import pps_inclusion, pps_weights, probabilities

        scores = torch.tensor(
            [
                [100.0, 50.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.25, 0.1],
            ]
        )
        valid = torch.tensor(
            [
                [True, True, True, True, True, True, False, False],
                [True, True, True, True, True, False, False, False],
                [True, True, True, True, True, True, True, True],
            ]
        )
        p = probabilities(scores, valid, eps=0.01)
        for k in (1, 2, 4, 5):
            pi = pps_inclusion(p, k)
            self.assertTrue((pi[:, ~valid[0]][0] == 0).all())
            for r in range(3):
                self.assertAlmostEqual(float(pi[r].sum()), float(k), places=10)
                self.assertTrue((pi[r] >= 0).all() and (pi[r] <= 1.0 + 1e-12).all())
            g = torch.Generator().manual_seed(77 + k)
            w = pps_weights(p, k, generator=g)
            for r in range(3):
                nz = (w[r] > 0).nonzero().flatten()
                self.assertEqual(len(nz), k)
                self.assertTrue(valid[r, nz].all())
                cert = (pi[r] >= 1.0 - 1e-12).nonzero().flatten()
                for c in cert:
                    self.assertAlmostEqual(float(w[r, c]), 1.0, places=5)

    def test_pps_unbiased_monte_carlo(self):
        import torch
        from steps import pps_inclusion, pps_weights, probabilities

        scores = torch.tensor([[30.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.0]])
        valid = torch.tensor([[True, True, True, True, True, True, False]])
        p = probabilities(scores, valid, eps=0.01)
        k = 3
        pi = pps_inclusion(p, k)[0]
        self.assertGreater(float(pi[0]), 0.999999)
        g = torch.Generator().manual_seed(2026)
        trials = 10000
        w_sum = torch.zeros(7, dtype=torch.float64)
        inc_sum = torch.zeros(7, dtype=torch.float64)
        for _ in range(trials):
            w = pps_weights(p, k, generator=g)[0]
            self.assertEqual(int((w > 0).sum()), k)
            self.assertEqual(float(w[6]), 0.0)
            w_sum += w.double()
            inc_sum += (w > 0).double()
        emp_pi = inc_sum / trials
        emp_w = w_sum / trials
        for i in range(6):
            se = (float(pi[i]) * (1 - float(pi[i])) / trials) ** 0.5
            self.assertLess(abs(float(emp_pi[i] - pi[i])), max(4 * se, 0.015))
            self.assertLess(abs(float(emp_w[i]) - 1.0), 0.05)

    def test_batch_pps_unbiased(self):
        import torch
        from steps import batch_pps_weights

        # Example 0 has large gradients (hard/high-loss), Example 1 has small gradients (easy)
        scores = torch.tensor(
            [
                [40.0, 20.0, 10.0, 5.0, 1.0, 0.0],
                [2.0, 1.0, 1.0, 1.0, 0.5, 0.5],
            ]
        )
        valid = torch.tensor(
            [
                [True, True, True, True, True, False],
                [True, True, True, True, True, True],
            ]
        )
        k_avg = 2
        g = torch.Generator().manual_seed(1234)
        trials = 10000
        w_sum = torch.zeros_like(scores, dtype=torch.float64)
        cnt_row0 = 0
        for _ in range(trials):
            w = batch_pps_weights(scores, valid, k_avg, generator=g)
            self.assertEqual(int((w > 0).sum()), 2 * k_avg)
            self.assertEqual(float(w[0, 5]), 0.0)
            cnt_row0 += int((w[0] > 0).sum())
            w_sum += w.double()
        # Hard example gets >2 chunks on average, easy gets <2
        self.assertGreater(cnt_row0 / trials, 2.5)
        emp_w = w_sum / trials
        for r in range(2):
            for c in range(6):
                if valid[r, c]:
                    self.assertLess(abs(float(emp_w[r, c]) - 1.0), 0.06)


if __name__ == "__main__":
    unittest.main()

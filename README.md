# grad-replay

As models process longer contexts, especially in agentic settings, a lot of training compute goes toward context that contributes minimally to parameter updates. I wanted to test whether the backward cost of learning from an example has to scale with its length, or with the complexity of the evidence required to solve it.

`grad-replay` preserves the entire forward pass under `torch.no_grad()`, measures the learning signal of each chunk from the decoder boundary gradient `u_i = dL/dh_i`, and selectively backpropagates through only `K` chunks using Horvitz-Thompson systematic PPS sampling without replacement (`1.2 ms/step` vectorized on GPU). We test how aggressively we can cut backward compute before model quality degrades, and how that trade-off behaves across reasoning tasks.

## Results

All main comparisons run on independent-chunk FLAN-T5 readers (3 paired seeds, 256 updates, effective batch size 8).

| Benchmark | Exact (`checkpoint`) | `grad-replay` (PPS) | UMBC `preselect` | `attention_pps` | Biased `top-K` |
|---|---|---|---|---|---|
| **MuSiQue 4x Official Dev** (2,417 Qs, 77M, ~89 chunks) | `26.68` F1 (`303.6 s`) | **`26.60` F1** (`124.9 s`, **2.43x**) / vec **`26.43` F1** (`110.6 s`, **2.75x**) | `20.74` F1 (`-5.94`) | `25.80` F1 (`-0.88`) | `5.34` F1 (`s0`, `k=4`) |
| **QASPER Dev Subset** (1,003/1,005 Qs, 280 natural papers, 77M) | `24.43` F1 (`126.8 s`) | **`24.10` F1** (`k=8`, `59.8 s`, **2.12x**) | `20.80` F1 (`-3.63`) | `22.81` F1 (`-1.62`) | `16.98` F1 (`-7.45`) |
| **FLAN-T5-base (248M)** MuSiQue 4x val (256 Qs) | `43.24` F1 / `33.33%` EM (`853.2 s`) | **`43.14` F1 / `33.33%` EM** (`k=16`, `344.9 s`, **2.46x**) | OOM | `36.54` F1 (`k=8`) | - |

![MuSiQue length scaling with fixed evidence](figures/fig2_length_scaling.svg)

Across 24 MuSiQue documents, boundary gradient norms align with true per-chunk encoder parameter gradients at a mean Spearman rho of `0.93`, compared to `0.62` for cross-attention. On 4x MuSiQue (~89 chunks, effective batch 8), splitting a `k=16` replay into `2x8` microbatches matches activation checkpointing peak VRAM exactly (`7.58 GB` on 77M, `19.52 GB` on 248M) at `+1.1%` to `+1.8%` step time over `1x16` replay.

Even against the fastest uncheckpointed exact gradient-accumulation baseline (`709.8 ms` / `68.9 GB` on 77M; `2,089.0 ms` / `50.2 GB` on 248M, where `bs=8` and `bs=4` OOM), microbatched `grad-replay` is `1.57x` to `1.64x` faster with `2.6x` to `9.1x` less VRAM.

![Speed and peak VRAM Pareto frontier on A100 80 GB](figures/fig7_pareto_frontier.svg)

In a 7-way ablation on MuSiQue 1x (`K=4`, 3 seeds), deterministic `top-4` had `3x` lower single-step gradient MSE (`0.25` vs `0.72`) yet collapsed to `11.96` F1 against `29.15` for full training. Oracle encoder norm matching (`11.86`), `N/K` scaling (`11.54`), `3x` encoder LR (`13.49`), and unweighted stochastic PPS using the exact same chunk draws with weight `1.0` (`11.64`) all collapsed.

Adding Horvitz-Thompson `1/pi_i` reweighting alone brought F1 to `27.05`.

![Top-K causal ablation and gradient norm ratio](figures/fig8_topk_ablation.svg)

## Usage

```python
from grad_replay import GradientReplay

replay = GradientReplay(encoder=encoder_forward, budget=16, replay_batch_size=8, uniform_mix=0.01)

optimizer.zero_grad()
memory = replay.encode(chunks, chunk_mask=chunk_mask)  # all N chunks under torch.no_grad()
loss = reader_loss(memory)
loss.backward()
stats = replay.backward()                              # replays only K chunks with 1/pi_i weights
optimizer.step()
```

Verify exact microbatched replay and Monte Carlo unbiasedness locally on CPU (no model downloads):

```bash
pip install -e .
python3 examples/verify_gradients.py
python3 -m unittest discover -s tests -v
```

## Scope and Prior Work

All experiments ran on independent-chunk FLAN-T5 readers (77M and 248M) with dropout off (`eval()`), frozen shared embeddings, and 256 updates, across 150 verified checkpoints. Scalar gradient concentration `N_eff` did not reliably predict `K` from initialization on dense synthetic controls. Closest prior work includes SpaCO (uniform chunk sampling in causal LLMs), LazyFlash (gradient-norm Bernoulli sparse attention backward), UMBC, and CachED.

## Layout

- `grad_replay/`: guarded vectorized PPS sampler (`pps_inclusion`, `pps_weights`, `batch_pps_weights`) and `GradientReplay`.
- `examples/`: zero-download CPU gradient verification script.
- `tests/`: edge-case guards, 100k-draw Monte Carlo unbiasedness, and autograd checks.
- `experiments/`: A100 training, evaluation, profiling, and ablation scripts.
- `figures/`: vector SVG/PDF charts and interactive PPS explainer (`figures/index.html`).

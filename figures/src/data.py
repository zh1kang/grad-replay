"""Every measured number in the figures, with its source.

blog-post.md            the published tables (official dev, QASPER, FLAN-T5-base, stage timings, N_eff)
scaling_summary.json    benchmarks/results/ on the training cluster: MuSiQue validation, 256 questions
autopsy.json            benchmarks/results/21053890-autopsy/ on the training cluster: one run per method

F1 is on a 0 to 100 scale. A gap is method minus the exact run, paired by question.
"""

# scaling_summary.json, gap_vs_exact.mean_gap at 1x, 2x and 4x. The exact reference is full backprop at 1x and 2x,
# and activation checkpointing at 4x, where full backprop runs out of memory. (method, k): gaps.
# Three seeds, except Biased Top-4 at 2x and 4x, which has seed 0 only (1x Biased Top-4 uses 3 seeds).
LENGTHS = ['1×', '2×', '4×']
CHUNKS = [22, 43, 87]
VAL_GAP = {
    ('pps', 8): [-0.03, -0.51, -1.10],
    ('pps', 4): [-1.58, -2.53, -1.93],
    ('pps', 16): [None, None, -0.18],
    ('attn', 8): [-2.35, -1.64, -3.54],
    ('umbc', 8): [-2.67, -4.50, -8.50],
    ('umbc', 4): [-4.42, -9.03, -14.84],
    ('top', 4): [-17.21, -17.39, -18.69],
}

# blog-post.md, "Reserved Official MuSiQue Dev Set", 4x rows: name, method, k, gap, 95% CI low, high.
# Three seeds, except Biased Top-4 (seed 0).
OFFICIAL_4X = [
    ('Checkpoint', 'exact', None, 0.00, None, None),
    ('Gradient PPS, k=16', 'pps', 16, -0.08, -0.40, 0.24),
    ('Gradient PPS, k=8', 'pps', 8, -0.76, -1.24, -0.28),
    ('Attention PPS, k=16', 'attn', 16, -0.88, -1.44, -0.33),
    ('Gradient PPS, k=4', 'pps', 4, -1.67, -2.26, -1.10),
    ('UMBC Preselect, k=16', 'umbc', 16, -5.94, -6.98, -4.89),
    ('Frozen', 'frozen', None, -14.48, -15.95, -13.04),
    ('Biased Top-4', 'top', 4, -21.71, -23.42, -20.02),
]

# autopsy.json, rounded to two decimals: validation F1 and ||g_dist|| / ||g_sup|| at each recorded update.
AUTOPSY_STEPS = [0, 16, 32, 64, 128, 192, 256]
AUTOPSY = {
    'exact': dict(f1=[11.67, 15.19, 18.17, 21.03, 25.31, 28.18, 29.36],
                  ratio=[1.44, 1.43, 1.31, 1.16, 1.26, 1.24, 1.17]),
    'pps': dict(f1=[11.67, 15.51, 19.06, 21.41, 25.00, 24.59, 24.90],
                ratio=[1.44, 1.45, 1.26, 1.20, 1.23, 1.21, 1.18]),
    'top': dict(f1=[11.67, 11.00, 9.98, 9.50, 9.69, 12.10, 12.02],
                ratio=[1.44, 1.49, 1.74, 2.04, 2.11, 1.92, 1.92]),
}

# blog-post.md, "Systems Anatomy", milliseconds per step at k=16, for 1x, 2x and 4x.
STEP_CHECKPOINT = [269.9, 506.9, 999.0]
STEP_PPS = {'F': [57.4, 111.5, 224.1], 'R': [36.2, 45.9, 81.7], 'B': [115.7, 115.8, 116.3], 'S': [1.2, 1.2, 1.2]}

# blog-post.md, "Larger Model: FLAN-T5-base": method, k, training seconds, validation F1. Three seeds.
BASE_248M = [
    ('exact', None, 853.2, 43.24),
    ('pps', 16, 344.9, 43.14),
    ('pps', 8, 299.2, 42.04),
    ('attn', 8, 299.6, 36.54),
    ('frozen', None, 229.0, 26.16),
]

# blog-post.md, "QASPER v0.3 Filtered Official-Dev Subset": name, method, F1. Three seeds.
QASPER = [
    ('Checkpoint', 'exact', 24.43),
    ('Gradient PPS, k=8', 'pps', 24.10),
    ('Attention PPS, k=8', 'attn', 22.81),
    ('UMBC Preselect, k=8', 'umbc', 20.80),
    ('Biased Top-8', 'top', 16.98),
    ('Frozen', 'frozen', 15.26),
]

# blog-post.md, "Exploratory Diagnostic": descriptive N_eff / N.
NEFF = [('MuSiQue 4×', 0.21), ('MuSiQue 1×', 0.39), ('QASPER', 0.42), ('Oolong 4K', 0.95)]

# 21124755-exact-micro-bench/summary.json: A100 80 GB step time (ms) and peak allocated VRAM (GB), MuSiQue 4x, eff bs=8.
PARETO_77M = {
    'accum': [(709.8, 68.92), (719.1, 35.11), (769.8, 18.22), (944.7, 10.00)],  # bs=8, 4, 2, 1
    'checkpoint': (1056.7, 7.58),
    'exact_replay': (1005.1, 7.58),
    'pps_1x16': (445.6, 12.92),
    'pps_2x8': (453.4, 7.58),
    'pps_k8': (391.0, 7.58),
}
PARETO_248M = {
    'accum': [(2089.0, 50.23), (2260.5, 27.77)],  # bs=2, 1 (bs=8 and bs=4 OOM)
    'checkpoint': (2877.7, 19.52),
    'exact_replay': (2821.4, 19.52),
    'pps_1x16': (1261.0, 34.45),
    'pps_2x8': (1274.7, 19.52),
}

# 21124759-21124761 topk-ablation: MuSiQue 1x, K=4, 3 paired seeds, step 256 validation F1 (mean and per-seed values).
TOPK_ABLATION = [
    ('Full (exact)', 'exact', 29.15, [29.16, 29.59, 28.70]),
    ('Gradient PPS (1/π)', 'pps', 27.05, [24.90, 26.75, 29.50]),
    ('Top-4, 3× enc LR', 'top', 13.49, [15.09, 13.67, 11.69]),
    ('Top-4, unit weight', 'top', 11.96, [12.02, 12.28, 11.58]),
    ('Top-4, norm-matched', 'top', 11.86, [12.29, 12.03, 11.24]),
    ('PPS, unweighted', 'top', 11.64, [11.04, 12.24, 11.64]),
    ('Top-4, N/K-scaled', 'top', 11.54, [11.34, 11.81, 11.45]),
]

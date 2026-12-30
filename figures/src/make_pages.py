"""The interactive artifact and the gallery. Both are single files with no external requests.

Reads data.py, artifact_template.html and the SVG figures. Run make_figures.py and make_mechanism.py first.
Output: ../artifact_interactive_pps.html and ../index.html.
"""
import base64
import html
import json
from pathlib import Path

from data import AUTOPSY, AUTOPSY_STEPS

HERE = Path(__file__).resolve().parent
OUT = HERE.parent

# file stem, alternative text, caption
FIGURES = [
    ('fig1_mechanism', 'Side-by-side diagram: exact checkpointing replays four of four chunks, gradient PPS replays two of four.',
     'Exact checkpointing and gradient PPS replay. Both methods encode every chunk without gradients, run the reader on '
     'the whole document, and get the boundary gradient u of every chunk. Exact checkpointing then runs the encoder '
     'again on all N chunks. Gradient PPS turns the norms of u into inclusion probabilities that sum to K, puts them '
     'end to end on a ruler, and replays only the chunks under K pins at spacing 1. Each replayed gradient g has the '
     'weight 1 / probability, so the expected sum equals the exact gradient. The example has N = 4 and K = 2, and '
     'its numbers are illustrative. A random permutation of the chunks comes before each draw.'),
    ('fig2_length_scaling', 'Line chart of F1 gap to exact training at one, two and four times the document length.',
     'MuSiQue validation with fixed evidence. The documents grow from 22 to 87 chunks with added distractors, and the '
     'supporting passages stay the same. The y axis is the F1 of each method minus the F1 of exact training on 256 '
     'validation questions: full backprop at 1× and 2×, and checkpointing at 4×, where full backprop runs out of '
     'memory. Points are means of 3 seeds, except Biased Top-4 at 2× and 4×, which has 1 seed (1× uses 3 seeds). At '
     '4×, Gradient PPS has a gap of −1.10 with k=8 and −0.18 with k=16. UMBC Preselect with k=8 falls from −2.67 to −8.50.'),
    ('fig3_official_4x_dev', 'Interval chart of F1 gap to checkpoint for eight methods on MuSiQue 4× dev.',
     'MuSiQue 4× dev, 2,417 reserved questions with augmented 4× distractors. Each point is the paired F1 gap to '
     'checkpointed exact training (26.68 F1), with its 95% question-level bootstrap confidence interval. Results use '
     '3 seeds, except Biased Top-4, which has 1 seed. Gradient PPS with k=16 has a gap of −0.08 [−0.40, +0.24] and '
     'trains 2.43× faster (124.9 s vs. 303.6 s for the evaluated checkpoints; 2.19× including validation). With k=8 '
     'it has a gap of −0.76, while Attention PPS with twice the budget has −0.88.'),
    ('fig4_topk_autopsy', 'Two line charts over training steps: validation F1, and distractor-to-support gradient norm ratio.',
     'Training trajectories on MuSiQue 1×. (a) F1 on 256 validation questions. (b) Norm of the summed distractor '
     'gradient divided by the norm of the summed support gradient, from exact per-chunk gradients. Each method has '
     'one run, recorded at steps 0, 16, 32, 64, 128, 192 and 256. Under full backprop and Gradient PPS the ratio '
     'falls from 1.44 to 1.17 and 1.18. Under Biased Top-4 it rises to 2.11, and F1 ends at 12.02, near its start '
     'of 11.67.'),
    ('fig5_systems_and_scale', 'Stacked bars of step time at three document lengths, and a scatter plot of F1 against training time.',
     'Training cost on an A100. (a) Time per step for FLAN-T5-small. The blue stack is Gradient PPS with k=16. Replay '
     'takes 116 ms at every length, and the sampler takes 1.2 ms, which is a hairline at the top of the stack. At 4× '
     'the totals are 999.0 ms for checkpointing and 423.3 ms for Gradient PPS. (b) Validation F1 and training time '
     'for FLAN-T5-base (248M parameters) on MuSiQue 4×, means of 3 seeds. Gradient PPS with k=16 gets 43.14 F1 in '
     '344.9 s. Checkpointing gets 43.24 F1 in 853.2 s.'),
    ('fig6_qasper_and_neff', 'Bar charts of QASPER F1 for six methods and descriptive gradient concentration for four datasets.',
     'QASPER filtered dev subset and descriptive gradient concentration. (a) F1 on 1,003 of 1,005 official dev '
     'questions across 280 of 281 unseen papers (8–64 chunks, mean 33.9 chunks), means of 3 seeds. Gradient PPS with '
     'k=8 gets 24.10 and checkpointing gets 24.43. (b) Descriptive participation ratio N_eff / N, where '
     'N_eff = (Σ‖u‖)² / Σ‖u‖². Oolong (57 official 4K questions) spreads boundary gradient norms across nearly every '
     'chunk (0.95), though synthetic controls showed N_eff alone is not a reliable pre-training budget rule.'),
    ('fig7_pareto_frontier', 'Two scatter and line panels comparing step time against peak allocated VRAM on an A100 80 GB for 77M and 248M models.',
     'Speed and peak allocated VRAM on an A100 80 GB (MuSiQue 4×, effective batch size 8). Dark grey lines trace '
     'uncheckpointed full backprop with gradient accumulation (bs=8, 4, 2, 1 on 77M; bs=2, 1 on 248M, where bs=8 and '
     'bs=4 OOM). Microbatching k=16 replay as 2×8 matches checkpointing peak VRAM (7.58 GB and 19.52 GB) at +1.1% to '
     '+1.8% step time over 1×16 replay, and runs 1.57× to 1.64× faster than the fastest exact baseline.'),
    ('fig8_topk_ablation', 'Horizontal bar chart of 7-way Top-K ablation F1 across 3 seeds and line chart of distractor-to-support gradient norm ratio.',
     'Top-K causal ablation and gradient norm ratio on MuSiQue 1× (k=4). (a) Step-256 validation F1 across 3 paired '
     'seeds (bars show means; white dots show individual seeds). Norm matching, N/K scaling, 3× encoder LR, and '
     'unweighted stochastic PPS using the exact same draws all collapse; Horvitz-Thompson 1/π reweighting recovers '
     '27.05 F1. (b) Distractor-to-support gradient norm ratio over training steps (one run per method).'),
]

GALLERY = '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Selective replay figures</title>
<style>
:root {{ color-scheme: light }}
body {{ margin: 0; background: #fff; color: #000; font: 16px/1.5 Arial, Helvetica, sans-serif }}
main {{ max-width: 752px; margin: 0 auto; padding: 40px 16px 64px; box-sizing: border-box }}
h1 {{ font-size: 24px; font-weight: 400; margin: 0 0 48px; line-height: 1.3 }}
figure {{ margin: 0 0 64px }}
figure img {{ display: block; width: 100%; max-width: 640px; height: auto; margin: 0 auto }}
iframe {{ display: block; width: 100%; height: 1000px; border: 0 }}
figcaption {{ font-size: 14px; margin-top: 16px }}
a {{ color: #000 }}
a:focus-visible {{ outline: 2px solid #1A73E8; outline-offset: 2px }}
</style>
</head>
<body>
<main>
<h1>Read Everything, Learn Selectively: figures</h1>
{figures}
<figure>
<iframe id="live" title="Interactive PPS replay" srcdoc="{artifact}"></iframe>
<figcaption>Interactive version. The first part steps through one training step. The second part replays the
measured trajectories of Figure 4. <a href="artifact_interactive_pps.html">Open alone</a></figcaption>
</figure>
</main>
<script>
const live = document.getElementById('live');
const fit = () => {{ live.style.height = live.contentDocument.documentElement.querySelector('main').offsetHeight + 'px'; }};
const watch = () => {{ fit(); new ResizeObserver(fit).observe(live.contentDocument.querySelector('main')); }};
live.addEventListener('load', watch);
if (live.contentDocument.readyState === 'complete' && live.contentDocument.querySelector('main')) watch();
</script>
</body>
</html>
'''


def figure(number, stem, alt, caption):
    data = base64.b64encode((OUT / f'{stem}.svg').read_bytes()).decode()
    caption = html.escape(caption).replace('N_eff', 'N<sub>eff</sub>')
    return (f'<figure>\n<img alt="{html.escape(alt)}" src="data:image/svg+xml;base64,{data}">\n'
            f'<figcaption>Figure {number}. {caption} <a href="{stem}.pdf">PDF</a> <a href="{stem}.svg">SVG</a>'
            f'</figcaption>\n</figure>')


if __name__ == '__main__':
    artifact = (HERE / 'artifact_template.html').read_text()
    artifact = artifact.replace('__STEPS__', json.dumps(AUTOPSY_STEPS)).replace('__AUTOPSY__', json.dumps(AUTOPSY))
    (OUT / 'artifact_interactive_pps.html').write_text(artifact)
    figures = '\n'.join(figure(i, *f) for i, f in enumerate(FIGURES, 1))
    (OUT / 'index.html').write_text(GALLERY.format(figures=figures, artifact=html.escape(artifact)))

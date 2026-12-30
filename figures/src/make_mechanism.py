"""Figure 1, the mechanism diagram: one SVG drawing, saved as .svg and inside the .html page that Chrome prints.

Contains no measured results. The right side is a worked example of systematic PPS with N=4 chunks and K=2:
gradient norms in the ratio 1 : 6 : 1 : 2 give inclusion probabilities 0.25, 1, 0.25, 0.5 (the 1% uniform floor is
left out), and the draw u = 0.75 puts the pins at 0.75 and 1.75.
Output: ../fig1_mechanism.svg and ../fig1_mechanism.html. The PDF comes from paper-figures' html_to_pdf.sh.
"""
from pathlib import Path

from style import GREY_200, GREY_700, GREY_800, tone

OUT = Path(__file__).resolve().parent.parent
W, H = 396, 262                      # points: 5.5 in wide, so 8 pt text prints at 8 pt
CELL, GAP, ROW = 33, 7, 17
COL = 4 * CELL + 3 * GAP             # one side's width
LEFT, RIGHT = 0.5, W - COL - 0.5
BLUE = tone('blue', 600)
SHARE = [0.1, 0.6, 0.1, 0.2]         # gradient norms, normalised
PI = [0.25, 1.0, 0.25, 0.5]
U, K = 0.75, 2
NORM_FILL = {0.1: tone('blue', 50), 0.2: tone('blue', 100), 0.6: tone('blue', 200)}
# top edge of each row
Y = dict(title=9, chunk=17, enc=46, reader=75, grad=104, ruler=146, replay=191, out=233)


def text(x, y, body, fill='#000', size=8, anchor='middle'):
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}" text-anchor="{anchor}" fill="{fill}">{body}</text>'


def sub(name, i):
    return f'{name}<tspan font-size="6" dy="1.8">{i}</tspan>'


def box(x, y, w, h, fill, body='', ink='#000'):
    label = text(x + w / 2, y + h / 2 + 2.9, body, ink) if body else ''
    return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{fill}" stroke="#000" stroke-width="0.75"/>{label}'


def arrow(x, y0, y1):
    return (f'<path d="M{x:g} {y0:g}V{y1 - 4:g}" stroke="#000" stroke-width="0.75" fill="none"/>'
            f'<path d="M{x:g} {y1:g}l-1.9 -5l1.9 0.9l1.9 -0.9z" fill="#000"/>')


def side(x0, title, replayed, color, result, sampled):
    xs = [x0 + i * (CELL + GAP) for i in range(4)]
    mid = [x + CELL / 2 for x in xs]
    o = [text(x0 + COL / 2, Y['title'], title, size=9)]
    for i in range(4):
        o += [box(xs[i], Y['chunk'], CELL, ROW, '#fff', f'chunk {i + 1}'),
              arrow(mid[i], Y['chunk'] + ROW, Y['enc']),
              arrow(mid[i], Y['reader'] + ROW, Y['grad']),
              box(xs[i], Y['grad'], CELL, ROW, NORM_FILL[SHARE[i]], sub('u', i + 1))]
    o += [box(x0, Y['enc'], COL, ROW, GREY_200, 'encoder, no grad'), arrow(x0 + COL / 2, Y['enc'] + ROW, Y['reader']),
          box(x0, Y['reader'], COL, ROW, GREY_700, 'reader, forward and backward', '#fff')]
    if sampled:
        unit, left = COL / K, x0
        o.append(arrow(x0 + COL / 2, Y['grad'] + ROW, Y['ruler']))
        for i, p in enumerate(PI):
            o.append(box(left, Y['ruler'], p * unit, ROW, NORM_FILL[SHARE[i]], f'{p:g}' if p == 1 else f'{p:.2f}'))
            left += p * unit
        for t in range(K + 1):
            x = x0 + t * unit
            o += [f'<path d="M{x:g} {Y["ruler"] + ROW:g}v3" stroke="#000" stroke-width="0.75"/>',
                  text(x, Y['ruler'] + ROW + 10.5, t, anchor={0: 'start', K: 'end'}.get(t, 'middle'))]
        for t in range(K):
            o.append(arrow(x0 + (U + t) * unit, Y['ruler'] + ROW, Y['replay']))
    for i in range(4):
        hit = i in replayed
        if not sampled:
            o.append(arrow(mid[i], Y['grad'] + ROW, Y['replay']))
        o.append(box(xs[i], Y['replay'], CELL, ROW, color if hit else '#fff', f'chunk {i + 1}', '#fff' if hit else '#000'))
        if hit:
            o.append(arrow(mid[i], Y['replay'] + ROW, Y['out'] - 1))
    for i, term in result.items():
        o.append(text(mid[i], Y['out'] + 8, term))
    for a, b in zip(list(result), list(result)[1:]):
        o.append(text((mid[a] + mid[b]) / 2, Y['out'] + 8, '+'))
    return o


def drawing():
    mid = W / 2
    g = [sub('g', i) for i in range(1, 5)]
    o = side(LEFT, 'Exact checkpointing', range(4), GREY_800, dict(enumerate(g)), False)
    o += side(RIGHT, 'Gradient PPS replay', (1, 3), BLUE, {1: g[1], 3: f'2 {g[3]}'}, True)
    for row, label in (('chunk', 'document'), ('grad', 'boundary gradients'), ('ruler', 'PPS ruler and pins'),
                       ('replay', 'encoder, with grad'), ('out', 'encoder gradient')):
        o.append(text(mid, Y[row] + (8 if row == 'out' else ROW / 2 + 2.9), label))
    body = '\n'.join(o)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H - 17}pt" viewBox="0 0 {W} {H - 17}" '
            f'font-family="Arial, Helvetica, sans-serif" role="img" aria-labelledby="t">\n'
            f'<title id="t">Exact checkpointing and gradient PPS replay</title>\n{body}\n</svg>\n')


PAGE = '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mechanism diagram</title>
<style>
@page {{ size: {w}pt {h}pt; margin: 0 }}
body {{ margin: 0; background: #fff }}
svg {{ display: block }}
@media screen {{ svg {{ width: min(100%, 880px); height: auto; margin: 0 auto; padding: 16px; box-sizing: border-box }} }}
</style>
</head>
<body>
{svg}</body>
</html>
'''

if __name__ == '__main__':
    svg = drawing()
    (OUT / 'fig1_mechanism.svg').write_text(svg)
    (OUT / 'fig1_mechanism.html').write_text(PAGE.format(svg=svg, w=W + 4, h=H + 4))

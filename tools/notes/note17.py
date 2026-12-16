"""Builds inference/17-residual-stream-transformer-block.html.

Diagrams are generated SVG (colours come from CSS classes in assets/note.css, so they follow
light/dark mode). Widgets are vanilla JS with their data embedded below.
Usage (from the repo root): python3 tools/notes/note17.py

Data sources
- GOLDEN: computed with NumPy from the user's golden file (~/Desktop/inference/golden/golden.safetensors,
  made by HF transformers 4.57.6 GPT2LMHeadModel with output_hidden_states=True).
  norm[k][t] = ||hidden.k[t]||, upd[k][t] = ||hidden.k[t] - hidden.(k-1)[t]||,
  cos[k][t] = cosine(hidden.k[t], hidden.(k-1)[t]).
- DEEP: the NumPy experiment printed in section 01 of the page (d=64, d_ff=256, 48 layers, seed 0).
  For each depth: gain = ||J||_F / sqrt(d) where J = d(output)/d(input), and cos = cosine(output, input).
- The toy block (tiny_block) is computed here in pure Python and was cross-checked against NumPy
  (max difference < 1e-15).
"""
import json
import math
import random
import sys

GOLDEN = [{"ids": [2437, 389, 345, 30], "toks": ["How", " are", " you", "?"], "norm": [[10.3, 5.7, 5.4, 5.3], [124.3, 51.3, 54.4, 55.8], [627.8, 51.8, 55.4, 57.0], [2560.7, 55.6, 57.5, 61.8], [2738.9, 63.1, 62.8, 68.5], [2886.0, 71.1, 70.2, 71.6], [2977.9, 78.3, 77.7, 78.8], [3032.9, 85.3, 86.9, 90.7], [3066.1, 93.1, 97.0, 100.7], [3086.4, 114.7, 116.8, 121.0], [3096.3, 150.6, 152.5, 171.6], [3096.9, 287.9, 255.7, 286.8], [73.7, 205.9, 258.7, 272.3]], "upd": [[None, None, None, None], [122.6, 50.3, 53.7, 55.2], [527.9, 15.9, 14.3, 17.7], [2329.8, 17.1, 11.6, 13.4], [179.4, 20.1, 18.5, 20.0], [147.7, 21.5, 20.6, 18.8], [96.2, 21.2, 19.7, 20.3], [58.2, 21.2, 22.5, 27.0], [36.4, 26.4, 28.6, 25.2], [24.8, 38.2, 37.9, 37.2], [16.4, 53.7, 56.2, 68.0], [21.2, 158.7, 129.7, 140.0], [3095.5, 299.8, 285.2, 305.8]], "cos": [[None, None, None, None], [0.204, 0.238, 0.187, 0.169], [0.838, 0.953, 0.966, 0.951], [0.474, 0.952, 0.98, 0.978], [1.0, 0.95, 0.956, 0.958], [1.0, 0.956, 0.958, 0.965], [1.0, 0.964, 0.97, 0.968], [1.0, 0.97, 0.969, 0.959], [1.0, 0.96, 0.957, 0.971], [1.0, 0.954, 0.954, 0.96], [1.0, 0.954, 0.947, 0.95], [1.0, 0.927, 0.921, 0.936], [0.031, 0.299, 0.385, 0.402]]}, {"ids": [2061, 338, 510], "toks": ["What", "'s", " up"], "norm": [[10.3, 6.1, 5.3], [120.7, 50.3, 51.4], [627.5, 49.5, 50.0], [2557.6, 55.6, 51.9], [2734.9, 61.5, 58.6], [2881.4, 68.6, 68.9], [2972.9, 78.9, 83.3], [3027.7, 88.3, 89.7], [3060.7, 96.7, 97.2], [3080.8, 114.3, 114.0], [3090.7, 151.8, 149.9], [3091.3, 258.5, 279.2], [80.5, 218.4, 163.0]], "upd": [[None, None, None], [119.0, 49.2, 50.7], [530.5, 17.3, 17.4], [2327.5, 16.8, 12.7], [178.5, 18.2, 22.9], [147.2, 18.3, 27.6], [95.8, 21.9, 35.7], [58.0, 22.5, 31.2], [36.1, 24.1, 35.5], [24.6, 33.9, 46.8], [16.3, 56.2, 71.4], [21.3, 133.1, 164.5], [3090.0, 274.5, 284.5]], "cos": [[None, None, None], [0.215, 0.243, 0.179], [0.837, 0.94, 0.941], [0.473, 0.956, 0.97], [1.0, 0.956, 0.921], [1.0, 0.966, 0.919], [1.0, 0.965, 0.907], [1.0, 0.97, 0.938], [1.0, 0.97, 0.931], [1.0, 0.962, 0.914], [1.0, 0.95, 0.888], [1.0, 0.919, 0.877], [0.029, 0.347, 0.26]]}, {"ids": [40, 716, 3772], "toks": ["I", " am", " happy"], "norm": [[10.2, 5.9, 5.6], [136.7, 52.4, 58.3], [617.7, 52.6, 58.4], [2565.5, 58.4, 65.3], [2736.8, 63.9, 71.0], [2881.2, 69.3, 80.4], [2971.6, 80.3, 87.8], [3025.7, 92.9, 94.8], [3058.3, 107.2, 107.4], [3078.2, 128.7, 128.7], [3087.7, 169.4, 164.1], [3087.9, 289.0, 267.2], [85.3, 267.8, 180.0]], "upd": [[None, None, None], [134.7, 51.2, 57.5], [505.8, 16.4, 16.9], [2330.3, 15.3, 18.4], [172.8, 15.5, 18.1], [145.0, 14.0, 20.8], [94.6, 20.0, 18.8], [57.2, 22.3, 19.3], [35.7, 25.8, 27.1], [24.5, 29.7, 38.2], [16.0, 51.9, 52.5], [21.3, 139.6, 122.9], [3086.7, 312.8, 281.6]], "cos": [[None, None, None], [0.229, 0.261, 0.186], [0.855, 0.951, 0.958], [0.484, 0.967, 0.962], [1.0, 0.972, 0.968], [1.0, 0.981, 0.97], [1.0, 0.975, 0.979], [1.0, 0.977, 0.981], [1.0, 0.977, 0.972], [1.0, 0.985, 0.963], [1.0, 0.976, 0.965], [1.0, 0.947, 0.949], [0.028, 0.371, 0.255]]}]

DEEP = {"small": [[0.642, 0.462, 0.32, 0.222, 0.153, 0.102, 0.067, 0.0451, 0.0291, 0.02, 0.0144, 0.00983, 0.00688, 0.00471, 0.0034, 0.00237, 0.00164, 0.0012, 0.000881, 0.000642, 0.0005, 0.000399, 0.000292, 0.000209, 0.000148, 0.000105, 8.03e-05, 5.68e-05, 4.24e-05, 2.59e-05, 1.96e-05, 1.44e-05, 9.5e-06, 5.57e-06, 3.91e-06, 2.79e-06, 1.74e-06, 1.45e-06, 8.94e-07, 6.41e-07, 4.01e-07, 3.09e-07, 2.25e-07, 1.5e-07, 1.12e-07, 7.78e-08, 5.73e-08, 4.2e-08], [-0.076, -0.004, -0.094, -0.034, -0.055, 0.277, 0.031, 0.158, 0.11, -0.027, 0.017, -0.076, 0.159, -0.007, -0.247, -0.2, -0.107, 0.146, -0.042, -0.21, 0.204, 0.114, 0.097, 0.061, -0.11, 0.034, -0.211, -0.207, -0.197, -0.142, 0.109, 0.047, -0.04, -0.117, -0.142, -0.081, -0.241, -0.032, -0.046, -0.084, 0.096, -0.041, 0.076, -0.226, 0.057, 0.204, 0.176, 0.057]], "big": [[1.86, 3.86, 7.73, 15.5, 30.8, 59.3, 113.0, 220.0, 409.0, 811.0, 1690.0, 3340.0, 6740.0, 13400.0, 27800.0, 56200.0, 113000.0, 238000.0, 503000.0, 1060000.0, 2380000.0, 5500000.0, 11600000.0, 24100000.0, 49300000.0, 101000000.0, 223000000.0, 457000000.0, 985000000.0, 1740000000.0, 3800000000.0, 8080000000.0, 15400000000.0, 26100000000.0, 52900000000.0, 109000000000.0, 197000000000.0, 474000000000.0, 844000000000.0, 1750000000000.0, 3160000000000.0, 7030000000000.0, 14800000000000.0, 28500000000000.0, 61500000000000.0, 124000000000000.0, 263000000000000.0, 557000000000000.0], [-0.076, -0.004, -0.094, -0.034, -0.055, 0.277, 0.031, 0.158, 0.11, -0.027, 0.017, -0.076, 0.159, -0.007, -0.247, -0.2, -0.107, 0.146, -0.042, -0.21, 0.204, 0.114, 0.097, 0.061, -0.11, 0.034, -0.211, -0.207, -0.197, -0.142, 0.109, 0.047, -0.04, -0.117, -0.142, -0.081, -0.241, -0.032, -0.046, -0.084, 0.096, -0.041, 0.076, -0.226, 0.057, 0.204, 0.176, 0.057]], "res": [[1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07, 1.08, 1.09, 1.11, 1.12, 1.13, 1.14, 1.15, 1.16, 1.17, 1.18, 1.19, 1.2, 1.21, 1.23, 1.24, 1.25, 1.26, 1.28, 1.29, 1.31, 1.32, 1.32, 1.34, 1.35, 1.36, 1.38, 1.39, 1.4, 1.42, 1.44, 1.45, 1.46, 1.47, 1.49, 1.51, 1.53, 1.55, 1.56, 1.57, 1.59, 1.6], [0.993, 0.981, 0.971, 0.964, 0.953, 0.949, 0.94, 0.936, 0.93, 0.913, 0.907, 0.884, 0.875, 0.867, 0.855, 0.836, 0.827, 0.817, 0.805, 0.775, 0.769, 0.773, 0.768, 0.762, 0.738, 0.717, 0.69, 0.701, 0.692, 0.696, 0.674, 0.675, 0.667, 0.664, 0.663, 0.655, 0.632, 0.628, 0.642, 0.629, 0.64, 0.617, 0.631, 0.638, 0.593, 0.606, 0.615, 0.585]]}

# ---------------------------------------------------------------- toy block (pure Python)
TOKS = ["the", "cat", "sat"]
X0 = [[1.0, -0.5, 2.0, 0.3], [0.2, 1.5, -1.0, 0.8], [-0.7, 0.4, 0.9, -1.2]]


def _rnd(rows, cols, sd, rng):
    return [[round(rng.gauss(0, sd), 2) for _ in range(cols)] for _ in range(rows)]


def weights():
    rng = random.Random(17)
    return dict(Wq=_rnd(4, 4, 0.5, rng), Wk=_rnd(4, 4, 0.5, rng), Wv=_rnd(4, 4, 0.5, rng),
                Wo=_rnd(4, 4, 0.3, rng), W1=_rnd(4, 16, 0.5, rng), W2=_rnd(16, 4, 0.15, rng))


def mm(A, B):
    return [[sum(a * B[k][j] for k, a in enumerate(row)) for j in range(len(B[0]))] for row in A]


def add(A, B):
    return [[a + b for a, b in zip(r, s)] for r, s in zip(A, B)]


def sub(A, B):
    return [[a - b for a, b in zip(r, s)] for r, s in zip(A, B)]


def ln(A, eps=1e-5):
    out = []
    for r in A:
        m = sum(r) / len(r)
        v = sum((a - m) ** 2 for a in r) / len(r)
        out.append([(a - m) / math.sqrt(v + eps) for a in r])
    return out


def gelu(v):  # GPT-2's "gelu_new" (tanh approximation)
    return 0.5 * v * (1 + math.tanh(math.sqrt(2 / math.pi) * (v + 0.044715 * v ** 3)))


def attn(a, W):
    q, k, v = mm(a, W["Wq"]), mm(a, W["Wk"]), mm(a, W["Wv"])
    P = []
    for i in range(len(a)):
        s = [sum(qq * kk for qq, kk in zip(q[i], k[j])) / math.sqrt(4) for j in range(i + 1)]
        m = max(s)
        e = [math.exp(t - m) for t in s]
        z = sum(e)
        P.append([t / z for t in e] + [0.0] * (len(a) - i - 1))
    heads = mm(P, v)  # one head of size 4, so "merge heads" changes nothing here
    return P, heads, mm(heads, W["Wo"])


def mlp(m, W):
    h = [[gelu(t) for t in r] for r in mm(m, W["W1"])]
    return h, mm(h, W["W2"])


def tiny_block(x, W, bug=None):
    """GPT-2's block on a toy (3, 4) stream; bug picks one classic mistake. Returns all intermediates."""
    if bug == "norm_stream":                      # normalises the stream itself (wrong)
        x = ln(x)
        x = add(x, attn(x, W)[2])
        x = ln(x)
        return dict(x2=add(x, mlp(x, W)[1]))
    a = ln(x)
    P, heads, o = attn(a, W)
    if bug == "parallel":                         # second branch reads the OLD stream (GPT-J style)
        return dict(x2=add(add(x, o), mlp(ln(x), W)[1]))
    if bug == "no_residual":
        x1 = o
    elif bug == "add_before_proj":
        x1 = mm(add(x, heads), W["Wo"])
    else:
        x1 = add(x, o)
    m = ln(x1)
    h, o2 = mlp(m, W)
    return dict(x=x, a=a, P=P, o=o, x1=x1, m=m, h=h, o2=o2, x2=add(x1, o2))


W = weights()
TB = tiny_block(X0, W)
BUGS = {b: tiny_block(X0, W, b)["x2"] for b in ("no_residual", "norm_stream", "add_before_proj", "parallel")}


def maxdiff(A, B):
    return max(abs(a - b) for r, s in zip(A, B) for a, b in zip(r, s))


# ---------------------------------------------------------------- svg helpers
def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'


def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'


def MARKER(mid):
    return (f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="currentColor" class="svg-faint"/></marker></defs>')


def ARROW(d, mid, extra=""):
    return f'<path d="{d}" class="a-line" stroke-width="1.8" marker-end="url(#{mid})" {extra}/>'


def PLUS(x, y, r=11, cls="c-mint"):
    return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls}"/>'
            f'<path d="M{x - r * 0.5:.1f} {y:.1f} H{x + r * 0.5:.1f} M{x:.1f} {y - r * 0.5:.1f} V{y + r * 0.5:.1f}" class="a-line" stroke-width="2"/>')


def neg(s):
    return s.replace("-", "−")


# ---------------------------------------------------------------- figure: deep stacks with and without residual
def fig_deep():
    W_, H_ = 1100, 400
    o = [f'<svg viewBox="0 0 {W_} {H_}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Two charts over depth 1 to 48. Left: how much a nudge to the input moves the output. Plain stacks shrink to 4e-8 or blow up to 6e14; the residual stack stays between 1 and 1.6. Right: how similar the output still is to the input. Plain stacks lose it after one layer; the residual stack keeps 0.59 after 48 layers.">']
    y0, y1 = 60, 320
    # left panel: log10 gain from -8 to 16
    lx0, lx1 = 90, 500
    lo, hi = -8, 16
    ly = lambda v: y1 - (math.log10(v) - lo) / (hi - lo) * (y1 - y0)
    xs = lambda i, a, b: a + (i - 1) / 47 * (b - a)
    o.append(T((lx0 + lx1) / 2, 30, "Nudge the input: how much does the output move?", "svg-text", 15, weight=600))
    for e in range(lo, hi + 1, 4):
        y = y1 - (e - lo) / (hi - lo) * (y1 - y0)
        o.append(f'<line x1="{lx0}" y1="{y:.1f}" x2="{lx1}" y2="{y:.1f}" class="a-grid"/>')
        lab = "1" if e == 0 else f"10<tspan dy='-6' font-size='10'>{neg(str(e))}</tspan>"
        o.append(T(lx0 - 10, y + 4, lab, "svg-faint", 12, "end"))
    y1line = ly(1)
    o.append(f'<line x1="{lx0}" y1="{y1line:.1f}" x2="{lx1}" y2="{y1line:.1f}" class="a-line" stroke-dasharray="4 4"/>')
    for name, cls in (("small", "l-sky"), ("big", "l-peach"), ("res", "l-mint")):
        g = DEEP[name][0]
        pts = " ".join(f"{xs(i + 1, lx0, lx1):.1f},{ly(v):.1f}" for i, v in enumerate(g))
        o.append(f'<polyline points="{pts}" class="{cls}" fill="none" stroke-width="2.6"/>')
    o.append(T(lx1 - 6, ly(DEEP["big"][0][-1]) + 2, "plain, weights a bit big", "t-peach svg-text", 12.5, "end", 600))
    o.append(T(lx1 - 6, ly(DEEP["small"][0][-1]) - 10, "plain, weights a bit small", "t-sky svg-text", 12.5, "end", 600))
    o.append(T(lx1 - 6, ly(DEEP["res"][0][-1]) - 10, "with residual", "t-mint svg-text", 12.5, "end", 600))
    for d in (1, 12, 24, 36, 48):
        o.append(T(xs(d, lx0, lx1), y1 + 20, str(d), "svg-faint", 12))
    o.append(T((lx0 + lx1) / 2, y1 + 44, "number of layers stacked", "svg-soft", 13))
    # right panel: cosine with the input
    rx0, rx1 = 640, 1060
    cy = lambda v: y1 - (v + 0.2) / 1.2 * (y1 - y0)
    o.append(T((rx0 + rx1) / 2, 30, "Is the input still in there?", "svg-text", 15, weight=600))
    for v in (0, 0.5, 1.0):
        y = cy(v)
        o.append(f'<line x1="{rx0}" y1="{y:.1f}" x2="{rx1}" y2="{y:.1f}" class="a-grid"/>')
        o.append(T(rx0 - 10, y + 4, f"{v:g}", "svg-faint", 12, "end"))
    for name, cls in (("small", "l-sky"), ("res", "l-mint")):
        c = DEEP[name][1]
        pts = " ".join(f"{xs(i + 1, rx0, rx1):.1f},{cy(v):.1f}" for i, v in enumerate(c))
        o.append(f'<polyline points="{pts}" class="{cls}" fill="none" stroke-width="2.6"/>')
    o.append(T(rx1 - 6, cy(DEEP["res"][1][-1]) - 26, f"with residual: {DEEP['res'][1][-1] + 1e-9:.2f}", "t-mint svg-text", 12.5, "end", 600))
    o.append(T(rx1 - 6, cy(0.36), "plain (both scales): near 0", "t-sky svg-text", 12.5, "end", 600))
    for d in (1, 12, 24, 36, 48):
        o.append(T(xs(d, rx0, rx1), y1 + 20, str(d), "svg-faint", 12))
    o.append(T((rx0 + rx1) / 2, y1 + 44, "number of layers stacked", "svg-soft", 13))
    o.append(T(rx0 - 44, (y0 + y1) / 2, "cosine(output, input)", "svg-soft", 12.5, extra=f'transform="rotate(-90 {rx0 - 44} {(y0 + y1) / 2})"'))
    o.append("</svg>")
    return "".join(o)


# ---------------------------------------------------------------- figure: GPT-2's block with shapes and tensor names
def fig_block():
    W_, H_ = 1100, 480
    m = "arrb"
    o = [f'<svg viewBox="0 0 {W_} {H_}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="GPT-2 block. The stream (T, 768) runs down the left. Attention branch: ln_1, c_attn to (T, 2304), split into 12 heads of 64, causal attention, merge, c_proj back to (T, 768), added to the stream. MLP branch: ln_2, c_fc to (T, 3072), gelu_new, c_proj back to (T, 768), added to the stream.">', MARKER(m)]
    sx = 130
    o.append(T(sx, 26, "x in", "svg-text", 14, weight=600))
    o.append(T(sx, 44, "(T, 768)", "svg-mono", 12.5))
    p1y, p2y = 196, 400
    o.append(f'<path d="M{sx} 54 V{p1y - 12} M{sx} {p1y + 12} V{p2y - 12} M{sx} {p2y + 12} V{H_ - 44}" class="l-mint" stroke-width="5" fill="none"/>')
    o.append(f'<path d="M{sx - 8} {H_ - 46} L{sx + 8} {H_ - 46} L{sx} {H_ - 34} z" class="c-mint"/>')
    o.append(PLUS(sx, p1y, 12))
    o.append(PLUS(sx, p2y, 12))
    o.append(T(sx, H_ - 12, "x out (T, 768)", "svg-text", 13, weight=600))
    o.append(T(sx - 20, p1y + 5, "x + attn", "t-mint svg-text", 12.5, "end", 600))
    o.append(T(sx - 20, p2y + 5, "x + mlp", "t-mint svg-text", 12.5, "end", 600))
    o.append(T(sx - 16, 300, "the stream", "svg-soft", 12.5, "end"))
    o.append(T(sx - 16, 318, "(untouched", "svg-faint", 12, "end"))
    o.append(T(sx - 16, 334, "by the norms)", "svg-faint", 12, "end"))

    def row(y, read_y, plus_y, boxes, shapes):
        bw, gap, x = 108, 76, 210
        o.append(ARROW(f"M{sx} {read_y} H{x - 4}", m))
        o.append(f'<circle cx="{sx}" cy="{read_y}" r="4" class="c-mint"/>')
        xs_ = []
        for i, (lab, sub_, name, cls) in enumerate(boxes):
            bx = x + i * (bw + gap)
            xs_.append(bx)
            o.append(R(bx, y, bw, 58, cls, 8))
            o.append(T(bx + bw / 2, y + 25, lab, "svg-text", 13.5, weight=600))
            o.append(T(bx + bw / 2, y + 44, sub_, "svg-soft", 11.5))
            for j, nm in enumerate(name):
                o.append(T(bx + bw / 2, y + 76 + j * 15, nm, "svg-faint svg-mono", 10.5))
            if i < len(boxes) - 1:
                o.append(ARROW(f"M{bx + bw + 2} {y + 29} H{bx + bw + gap - 4}", m))
                parts = shapes[i].split("|")
                o.append(T(bx + bw + gap / 2, y + 20, parts[0], "svg-mono", 10.5))
                if len(parts) > 1:
                    o.append(T(bx + bw + gap / 2, y + 46, parts[1], "svg-mono", 10.5))
        last = xs_[-1] + bw
        o.append(ARROW(f"M{last} {y + 29} H{last + 22} V{plus_y} H{sx + 16}", m))
        o.append(T(last + 16, plus_y - 8, shapes[-1], "svg-mono", 11, "end"))

    row(62, 90, p1y,
        [("ln_1", "LayerNorm", ["ln_1.weight (768)", "ln_1.bias (768)"], "c-butter"),
         ("c_attn", "x·W + b", ["c_attn.weight", "(768, 2304)", "c_attn.bias (2304)"], "c-sky"),
         ("split", "q, k, v; 12 heads", ["no weights"], "c-cell"),
         ("attention", "softmax(qkᵀ/8)·v", ["causal, per head", "no weights"], "c-sky"),
         ("c_proj", "merge, x·W + b", ["c_proj.weight", "(768, 768)", "c_proj.bias (768)"], "c-sky")],
        ["(T, 768)", "(T, 2304)", "3 ×|(12,T,64)", "(12,T,64)", "(T, 768)"])
    row(266, 294, p2y,
        [("ln_2", "LayerNorm", ["ln_2.weight (768)", "ln_2.bias (768)"], "c-butter"),
         ("c_fc", "x·W + b", ["mlp.c_fc.weight", "(768, 3072)", "c_fc.bias (3072)"], "c-peach"),
         ("gelu_new", "per number", ["no weights"], "c-cell"),
         ("c_proj", "x·W + b", ["mlp.c_proj.weight", "(3072, 768)", "c_proj.bias (768)"], "c-peach")],
        ["(T, 768)", "(T, 3072)", "(T, 3072)", "(T, 768)"])
    o.append(T(1080, 466, "tensor names are under h.N. in model.safetensors; weights are stored (in, out)", "svg-faint", 12, "end"))
    o.append("</svg>")
    return "".join(o)


# ---------------------------------------------------------------- figure: where each golden hidden state sits
def fig_hidden():
    W_, H_ = 1100, 250
    m = "arrh"
    o = [f'<svg viewBox="0 0 {W_} {H_}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="hidden.0 is the embeddings, before block h.0. hidden.k for k from 1 to 11 is the stream after block h.(k-1). The raw output of the last block h.11 is not saved; hidden.12 is taken after ln_f.">', MARKER(m)]
    y, h = 96, 46
    o.append(R(20, y, 92, h, "c-butter", 8))
    o.append(T(66, y + 20, "wte[ids]", "svg-mono", 12))
    o.append(T(66, y + 36, "+ wpe[0..T−1]", "svg-mono", 11.5))
    bw, gap, x0 = 46, 14, 150
    xs_ = [x0 + i * (bw + gap) for i in range(12)]
    for i, bx in enumerate(xs_):
        o.append(R(bx, y, bw, h, "c-sky", 8))
        o.append(T(bx + bw / 2, y + 28, f"h.{i}", "svg-mono", 12.5, weight=600))
    fx = xs_[-1] + bw + 34
    o.append(R(fx, y, 64, h, "c-butter", 8))
    o.append(T(fx + 32, y + 28, "ln_f", "svg-mono", 13, weight=600))
    hx = fx + 64 + 34
    o.append(R(hx, y, 96, h, "c-peach", 8))
    o.append(T(hx + 48, y + 20, "LM head", "svg-text", 12.5, weight=600))
    o.append(T(hx + 48, y + 36, "·wteᵀ→logits", "svg-mono", 11))
    # arrows between
    o.append(ARROW(f"M114 {y + h / 2} H{x0 - 3}", m))
    for i in range(11):
        o.append(ARROW(f"M{xs_[i] + bw + 1} {y + h / 2} H{xs_[i + 1] - 3}", m))
    o.append(ARROW(f"M{xs_[-1] + bw + 1} {y + h / 2} H{fx - 3}", m))
    o.append(ARROW(f"M{fx + 65} {y + h / 2} H{hx - 3}", m))
    # markers
    def mark(x, lab, cls="t-mint", saved=True):
        o.append(f'<line x1="{x:.1f}" y1="{y - 6}" x2="{x:.1f}" y2="{y - 30}" class="l-mint" stroke-width="2"/>')
        o.append(T(x, y - 38, lab, f"{cls} svg-mono" if saved else "svg-faint svg-mono", 11.5, weight=600 if saved else 400,
                   extra=f'transform="rotate(-35 {x:.1f} {y - 38})"' if saved else ""))
    mark((114 + x0) / 2, "hidden.0")
    for i in range(11):
        mark(xs_[i] + bw + gap / 2, f"hidden.{i + 1}")
    mx = (xs_[-1] + bw + fx) / 2
    o.append(T(mx, y - 14, "✕", "t-peach svg-text", 15, weight=700))
    mark((fx + 64 + hx) / 2, "hidden.12")
    o.append(T(mx, y + h + 34, "raw output of h.11:", "t-peach svg-text", 12.5, weight=600))
    o.append(T(mx, y + h + 51, "not in the file", "t-peach svg-text", 12.5, weight=600))
    o.append(T(20, y + h + 34, "hidden.k (k = 1 … 11) = the stream after k blocks.", "svg-soft", 13, "start"))
    o.append(T(20, y + h + 54, "hidden.12 = ln_f(stream after 12 blocks): the norm is already applied.", "svg-soft", 13, "start"))
    o.append(T(20, y + h + 74, "Each one is (T, 768) for one prompt; your file has them for 3 prompts.", "svg-faint", 12.5, "start"))
    o.append("</svg>")
    return "".join(o)


# ---------------------------------------------------------------- widget A: the stream, step by step
def stream_svg():
    W_, H_ = 1100, 340
    m = "arrs"
    o = [f'<svg id="rs-svg" viewBox="0 0 {W_} {H_}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="The residual stream: three token lanes running left to right. Each block reads a normalised copy from the stream and adds its result back.">', MARKER(m)]
    lanes = [196, 222, 248]
    x0, x1 = 130, 1040
    for i, (y, lab) in enumerate(zip(lanes, ["How", "are", "you"])):
        o.append(R(x0, y, x1 - x0, 20, "c-mint rs-lane", 10))
        o.append(T(x0 - 10, y + 15, lab, "svg-mono", 13, "end"))
    o.append(T(x0 - 10, 290, "(T, 768)", "svg-faint svg-mono", 11.5, "end"))
    top = lanes[0] - 4

    def g(gid, inner):
        o.append(f'<g id="rs-{gid}" class="rs-g">{inner}</g>')

    # embeddings
    g("emb", R(150, 70, 110, 56, "c-butter", 8) + T(205, 94, "wte + wpe", "svg-mono", 13, weight=600)
      + T(205, 113, "embeddings", "svg-soft", 12) + ARROW(f"M205 128 V{top - 2}", m))

    def branch(gid_r, gid_c, gid_w, xn, xb, xp, norm, label, sub_, mix):
        g(gid_r, ARROW(f"M{xn + 25} {top} V136", m) + R(xn, 92, 50, 42, "c-butter", 6) + T(xn + 25, 118, norm, "svg-mono", 12, weight=600))
        inner = ARROW(f"M{xn + 52} 113 H{xb - 3}", m) + R(xb, 70, 110, 86, "c-sky" if mix else "c-peach", 8)
        inner += T(xb + 55, 90, label, "svg-text", 13.5, weight=600) + T(xb + 55, 148, sub_, "svg-soft", 11)
        dy = [104, 117, 130]
        for d in dy:
            inner += f'<circle cx="{xb + 30}" cy="{d}" r="3.5" class="c-mint"/><circle cx="{xb + 80}" cy="{d}" r="3.5" class="c-mint"/>'
        if mix:
            for i in range(3):
                for j in range(i + 1):
                    inner += f'<line x1="{xb + 33}" y1="{dy[j]}" x2="{xb + 77}" y2="{dy[i]}" class="a-line" stroke-width="1"/>'
        else:
            for d in dy:
                inner += f'<line x1="{xb + 33}" y1="{d}" x2="{xb + 77}" y2="{d}" class="a-line" stroke-width="1"/>'
        g(gid_c, inner)
        g(gid_w, ARROW(f"M{xb + 112} 113 H{xp} V{top - 16}", m) + PLUS(xp, top - 4, 10))

    o.append(f'<rect x="246" y="50" width="452" height="128" rx="12" class="a-grid" fill="none" stroke-dasharray="5 5"/>')
    o.append(T(472, 44, "block 0", "svg-faint", 12.5))
    branch("ar", "ac", "aw", 258, 330, 468, "ln_1", "attention", "tokens talk", True)
    branch("mr", "mc", "mw", 488, 560, 684, "ln_2", "MLP", "each token alone", False)
    g("b1", f'<rect x="718" y="50" width="176" height="128" rx="12" class="a-grid" fill="none" stroke-dasharray="5 5"/>'
      + T(806, 44, "block 1", "svg-faint", 12.5)
      + ARROW(f"M744 {top} V136", m) + R(730, 82, 152, 54, "c-sky", 8)
      + T(806, 104, "ln_1 → attention", "svg-text", 12) + T(806, 122, "ln_2 → MLP", "svg-text", 12)
      + ARROW(f"M868 136 V{top - 16}", m) + PLUS(868, top - 4, 10))
    g("more", T(940, 110, "…", "svg-text", 24, weight=700) + T(940, 132, "h.2 – h.11", "svg-soft", 12))
    g("fin", ARROW(f"M1012 {top} V140", m) + R(978, 72, 112, 66, "c-butter", 8)
      + T(1034, 96, "ln_f", "svg-mono", 12.5, weight=600) + T(1034, 114, "LM head", "svg-text", 12.5, weight=600)
      + T(1034, 130, "→ logits", "svg-soft", 11.5))
    o.append(T(130, 302, "The stream now holds:", "svg-soft", 13, "start"))
    o.append(f'<text id="rs-holds" x="282" y="302" class="t-mint svg-mono" font-size="14" font-weight="600">e</text>')
    o.append(T(130, 326, "e = embeddings,  aₖ = what attention in block k wrote,  mₖ = what the MLP in block k wrote", "svg-faint", 12, "start"))
    o.append("</svg>")
    return "".join(o)


STREAM_STEPS = [
    (["emb"], "e", "<b>The stream starts as the embeddings.</b> Each token gets its token vector plus its position vector (<code>wte + wpe</code>). That is one row of 768 numbers per token, so the stream has shape (T, 768)."),
    (["ar"], "e", "<b>Block 0, attention part, reads.</b> <code>ln_1</code> makes a normalised <em>copy</em> of every row and sends it up. The stream itself is not changed by this."),
    (["ac"], "e", "<b>Attention works on the copy.</b> This is the only place where tokens exchange information: each token gathers from itself and the tokens before it (the lines between the dots)."),
    (["aw"], "e + a₀", "<b>Attention writes.</b> Its result, also (T, 768), is <em>added</em> into the stream, row by row. Nothing in the stream is overwritten."),
    (["mr", "mc"], "e + a₀", "<b>The MLP part reads a fresh copy</b> through <code>ln_2</code> and works on each token on its own. No token looks at another token here."),
    (["mw"], "e + a₀ + m₀", "<b>The MLP writes</b> with another addition. Block 0 is done: it read twice and wrote twice."),
    (["b1"], "e + a₀ + m₀ + a₁ + m₁", "<b>Block 1 does exactly the same</b> with its own weights. It reads the stream as it is <em>now</em>, so it sees everything block 0 wrote."),
    (["more"], "e + a₀ + m₀ + … + a₁₁ + m₁₁", "<b>Ten more blocks follow.</b> In GPT-2 small, the final stream is the embeddings plus 24 added pieces: 12 from attention and 12 from MLPs."),
    (["fin"], "e + a₀ + m₀ + … + a₁₁ + m₁₁", "<b>At the end, <code>ln_f</code> normalises each row and the LM head turns it into 50,257 logits.</b> To choose the next token, only the last row is needed."),
]

STREAM_JS = r"""
(function () {
  const S = __STEPS__;
  const svg = document.getElementById('rs-svg'), cap = document.getElementById('rs-cap');
  const holds = document.getElementById('rs-holds'), cnt = document.getElementById('rs-count');
  const prev = document.getElementById('rs-prev'), next = document.getElementById('rs-next'), play = document.getElementById('rs-play');
  const groups = Array.from(svg.querySelectorAll('.rs-g'));
  let i = 0, timer = null;
  function show() {
    const on = S[i][0];
    groups.forEach(g => {
      const id = g.id.slice(3);
      g.classList.toggle('rs-on', on.includes(id));
      // earlier steps stay visible (but quiet); later steps are faint
      const first = S.findIndex(s => s[0].includes(id));
      g.classList.toggle('rs-later', first > i);
    });
    holds.textContent = S[i][1];
    cap.innerHTML = S[i][2];
    cnt.textContent = 'Step ' + (i + 1) + ' of ' + S.length;
    prev.disabled = i === 0; next.disabled = i === S.length - 1;
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; play.textContent = 'Play'; } }
  prev.addEventListener('click', () => { stop(); if (i > 0) { i--; show(); } });
  next.addEventListener('click', () => { stop(); if (i < S.length - 1) { i++; show(); } });
  play.addEventListener('click', () => {
    if (timer) { stop(); return; }
    if (i === S.length - 1) i = 0;
    show(); play.textContent = 'Pause';
    timer = setInterval(() => { if (i < S.length - 1) { i++; show(); } else stop(); }, 2600);
  });
  show();
})();
"""


# ---------------------------------------------------------------- widget B: one block by hand
def r2(M):
    return [[round(v, 4) for v in r] for r in M]


def block_steps():
    tb = TB
    total = sub(tb["x2"], tb["x"])
    P = lambda t, s, M, kind="w", rows=None: dict(t=t, s=s, M=r2(M), k=kind, rows=rows or TOKS)
    return [
        dict(p=[P("stream x", "(3, 4)", tb["x"], "s")], ops=[],
             c="<b>This is the stream entering the block:</b> 3 tokens, 4 numbers each (GPT-2 has 768). These starting numbers are made up; every number after this is computed from them with fixed small random weights."),
        dict(p=[P("stream x", "(3, 4), unchanged", tb["x"], "s"), P("ln_1(x)", "(3, 4)", tb["a"])], ops=["→ ln_1 →"],
             c="<b>ln_1 makes a normalised copy.</b> Each row is shifted so its average is 0 and scaled so its spread is 1 (topic 15; here with weight 1 and bias 0). For “the”: the row 1.00, −0.50, 2.00, 0.30 becomes 0.33, −1.31, 1.41, −0.44. The stream on the left is <em>not</em> modified."),
        dict(p=[P("ln_1(x)", "(3, 4)", tb["a"]), P("attention weights", "(3, 3), causal", tb["P"], "p"), P("attn(x)", "(3, 4)", tb["o"])], ops=["→", "→ mix values, then c_proj →"],
             c="<b>Attention.</b> Row i of the weights says how much token i takes from each token (topics 10 and 12). “the” can only see itself, so it takes 1.00 from itself. “sat” takes 0.08 from “the”, 0.01 from “cat” and 0.91 from itself. The right-hand matrix is what attention wants to <em>write</em>."),
        dict(p=[P("stream x", "(3, 4)", tb["x"], "s"), P("attn(x)", "(3, 4)", tb["o"]), P("new stream", "(3, 4)", tb["x1"], "s")], ops=["+", "="],
             c="<b>Residual add number 1: x = x + attn(x).</b> Each number is a plain sum. Top-left: 1.00 + 0.69 = 1.69. This one addition is the whole “residual connection”."),
        dict(p=[P("stream x", "(3, 4), unchanged", tb["x1"], "s"), P("ln_2(x)", "(3, 4)", tb["m"])], ops=["→ ln_2 →"],
             c="<b>ln_2 makes a fresh normalised copy</b> of the stream as it is now, including attention's write."),
        dict(p=[P("ln_2(x)", "(3, 4)", tb["m"]), P("gelu(c_fc)", "(3, 16)", tb["h"]), P("mlp(x)", "(3, 4)", tb["o2"])], ops=["→ 4 to 16 →", "→ 16 to 4 →"],
             c="<b>The MLP</b> widens each row from 4 to 16 numbers, applies GELU, and narrows back to 4 (topic 16; GPT-2 goes 768 → 3,072 → 768). Each row is processed on its own: no token looks at another."),
        dict(p=[P("stream x", "(3, 4)", tb["x1"], "s"), P("mlp(x)", "(3, 4)", tb["o2"]), P("block output", "(3, 4)", tb["x2"], "s")], ops=["+", "="],
             c="<b>Residual add number 2: x = x + mlp(x).</b> Top-left: 1.69 + (−0.32) = 1.38 (shown rounded). This is what the next block receives."),
        dict(p=[P("block input", "(3, 4)", tb["x"], "s"), P("total change", "attn + mlp", total), P("block output", "(3, 4)", tb["x2"], "s")], ops=["+", "="],
             c="<b>The whole block in one line:</b> output = input + attn's write + MLP's write. The middle matrix is exactly the sum of the two writes. A block never replaces the stream; it only adds to it."),
    ]


BLOCK_JS = r"""
(function () {
  const S = __STEPS__;
  const box = document.getElementById('bk-panels'), cap = document.getElementById('bk-cap'), cnt = document.getElementById('bk-count');
  const prev = document.getElementById('bk-prev'), next = document.getElementById('bk-next');
  const fmt = v => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2).replace('-', '−');
  function cell(v, kind) {
    let bg;
    if (kind === 'p') bg = 'color-mix(in srgb, var(--mint-strong) ' + Math.round(v * 70) + '%, transparent)';
    else {
      const a = Math.min(Math.abs(v) / 2, 1) * 60;
      bg = 'color-mix(in srgb, var(' + (v >= 0 ? '--sky-strong' : '--peach-strong') + ') ' + Math.round(a) + '%, transparent)';
    }
    return '<td style="background:' + bg + '">' + fmt(v) + '</td>';
  }
  function mat(p) {
    let h = '<div class="mx' + (p.k === 's' ? ' mx-s' : '') + '"><div class="mx-t">' + p.t + '</div><div class="mx-s2">' + p.s + '</div><table>';
    if (p.k === 'p') h += '<tr><th></th>' + p.rows.map(r => '<th>' + r + '</th>').join('') + '</tr>';
    p.M.forEach((row, i) => { h += '<tr><th>' + p.rows[i] + '</th>' + row.map(v => cell(v, p.k)).join('') + '</tr>'; });
    return h + '</table></div>';
  }
  let i = 0;
  function show() {
    const st = S[i];
    let h = '';
    st.p.forEach((p, j) => { h += mat(p); if (j < st.ops.length) h += '<div class="mx-op">' + st.ops[j] + '</div>'; });
    box.innerHTML = h;
    cap.innerHTML = st.c;
    cnt.textContent = 'Step ' + (i + 1) + ' of ' + S.length;
    prev.disabled = i === 0; next.disabled = i === S.length - 1;
  }
  prev.addEventListener('click', () => { if (i > 0) { i--; show(); } });
  next.addEventListener('click', () => { if (i < S.length - 1) { i++; show(); } });
  show();
})();
"""


# ---------------------------------------------------------------- widget C: the golden file, layer by layer
EXPLORER_JS = r"""
(function () {
  const G = __GOLDEN__;
  const svg = document.getElementById('gx-svg'), out = document.getElementById('gx-readout');
  const pBox = document.getElementById('gx-prompts'), tBox = document.getElementById('gx-tokens');
  const sl = document.getElementById('gx-layer'), lv = document.getElementById('gx-lval');
  const NS = 'http://www.w3.org/2000/svg';
  let p = 0, t = 1;
  const X0 = 70, X1 = 1080, Y0 = 40, Y1 = 250, n = 13, slot = (X1 - X0) / n;
  const f1 = v => v.toLocaleString('en-US', {minimumFractionDigits: 1, maximumFractionDigits: 1});
  function el(tag, attrs, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function buttons() {
    pBox.innerHTML = ''; tBox.innerHTML = '';
    G.forEach((g, j) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'wbtn' + (j === p ? ' on' : '');
      b.textContent = '“' + g.toks.join('') + '”';
      b.addEventListener('click', () => { p = j; t = Math.min(t, G[p].toks.length - 1); buttons(); draw(); });
      pBox.appendChild(b);
    });
    G[p].toks.forEach((tk, j) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'wbtn mono' + (j === t ? ' on' : '');
      b.textContent = j + ': ' + JSON.stringify(tk);
      b.addEventListener('click', () => { t = j; buttons(); draw(); });
      tBox.appendChild(b);
    });
  }
  function draw() {
    const g = G[p], k = +sl.value;
    lv.textContent = 'hidden.' + k;
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    const norms = g.norm.map(r => r[t]), upds = g.upd.map(r => r[t]);
    const top = Math.max(...norms, ...upds.filter(v => v !== null));
    const y = v => Y1 - v / top * (Y1 - Y0);
    [0, 0.5, 1].forEach(fr => {
      const yy = Y1 - fr * (Y1 - Y0);
      svg.appendChild(el('line', {x1: X0, x2: X1, y1: yy, y2: yy, class: 'a-grid'}));
      svg.appendChild(el('text', {x: X0 - 8, y: yy + 4, class: 'svg-faint', 'font-size': 11.5, 'text-anchor': 'end'}, f1(fr * top).replace('.0', '')));
    });
    for (let j = 0; j < n; j++) {
      const cx = X0 + slot * j + slot / 2, w = slot * 0.3;
      const grp = el('g', {class: 'gx-col', 'data-k': j});
      grp.appendChild(el('rect', {x: cx - slot / 2 + 2, y: Y0 - 14, width: slot - 4, height: Y1 - Y0 + 50, class: j === k ? 'r-mint' : 'gx-hit', rx: 6}));
      grp.appendChild(el('rect', {x: cx - w - 1, y: y(norms[j]), width: w, height: Y1 - y(norms[j]), class: j === 12 ? 'c-butter' : 'c-sky', rx: 2}));
      if (upds[j] !== null) grp.appendChild(el('rect', {x: cx + 1, y: y(upds[j]), width: w, height: Y1 - y(upds[j]), class: 'c-peach', rx: 2}));
      grp.appendChild(el('text', {x: cx, y: Y1 + 18, class: j === k ? 't-mint svg-text' : 'svg-faint', 'font-size': 12, 'text-anchor': 'middle', 'font-weight': j === k ? 600 : 400}, String(j)));
      grp.addEventListener('click', () => { sl.value = j; draw(); });
      svg.appendChild(grp);
    }
    svg.appendChild(el('text', {x: (X0 + X1) / 2, y: Y1 + 40, class: 'svg-soft', 'font-size': 12.5, 'text-anchor': 'middle'}, 'hidden state index k (click a column or drag the slider)'));
    svg.appendChild(el('rect', {x: X0, y: 8, width: 12, height: 12, class: 'c-sky', rx: 2}));
    svg.appendChild(el('text', {x: X0 + 18, y: 18, class: 'svg-soft', 'font-size': 12.5}, 'size of the stream ‖hidden.k‖'));
    svg.appendChild(el('rect', {x: X0 + 230, y: 8, width: 12, height: 12, class: 'c-peach', rx: 2}));
    svg.appendChild(el('text', {x: X0 + 248, y: 18, class: 'svg-soft', 'font-size': 12.5}, 'size of the change ‖hidden.k − hidden.(k−1)‖'));
    svg.appendChild(el('rect', {x: X0 + 560, y: 8, width: 12, height: 12, class: 'c-butter', rx: 2}));
    svg.appendChild(el('text', {x: X0 + 578, y: 18, class: 'svg-soft', 'font-size': 12.5}, 'after ln_f'));
    const nm = norms[k], up = upds[k], cs = g.cos[k][t];
    const tok = JSON.stringify(g.toks[t]);
    let s;
    if (k === 0) s = 'hidden.0 for token ' + tok + ' = wte[' + g.ids[t] + '] + wpe[' + t + ']. Nothing has run yet. Size <b>' + f1(nm) + '</b>.';
    else if (k < 12) s = 'hidden.' + k + ' = the stream after ' + k + (k === 1 ? ' block (h.0)' : ' blocks (h.0 … h.' + (k - 1) + ')') + '. Size <b>' + f1(nm) + '</b>. Block h.' + (k - 1) + ' added a change of size <b>' + f1(up) + '</b>; the direction kept a cosine of <b>' + cs.toFixed(3) + '</b> with hidden.' + (k - 1) + '.';
    else s = 'hidden.12 = ln_f(the stream after all 12 blocks). Size <b>' + f1(nm) + '</b>. ln_f rescales each row, so this jump mixes block h.11’s write with the norm: do not read it as one block’s change.';
    out.innerHTML = s;
  }
  sl.addEventListener('input', draw);
  buttons(); draw();
})();
"""


def explorer_html():
    return ('<div class="wctl" id="gx-prompts" aria-label="Prompt"></div>'
            '<div class="wctl" id="gx-tokens" aria-label="Token"></div>'
            '<svg id="gx-svg" viewBox="0 0 1100 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Bar chart of the stream size and the change size at each hidden state index for the chosen token."></svg>'
            '<div class="wctl"><span>layer</span><input type="range" id="gx-layer" min="0" max="12" step="1" value="2" aria-label="Hidden state index"><span class="tv" id="gx-lval">hidden.2</span></div>'
            '<div class="readout" id="gx-readout"></div>')


# ---------------------------------------------------------------- parameter table
def param_rows():
    d, ff = 768, 3072
    rows = [("ln_1", "h.N.ln_1.weight, .bias", "(768), (768)", 2 * d),
            ("attention in", "h.N.attn.c_attn.weight, .bias", "(768, 2304), (2304)", d * 3 * d + 3 * d),
            ("attention out", "h.N.attn.c_proj.weight, .bias", "(768, 768), (768)", d * d + d),
            ("ln_2", "h.N.ln_2.weight, .bias", "(768), (768)", 2 * d),
            ("MLP in", "h.N.mlp.c_fc.weight, .bias", "(768, 3072), (3072)", d * ff + ff),
            ("MLP out", "h.N.mlp.c_proj.weight, .bias", "(3072, 768), (768)", ff * d + d)]
    tot = sum(r[3] for r in rows)
    assert tot == 7_087_872
    h = ['<table class="tbl"><tr><th>Part</th><th>Tensors in model.safetensors</th><th>Shapes</th><th class="num">Parameters</th></tr>']
    for a, b, c, n in rows:
        h.append(f'<tr><td>{a}</td><td class="mono">{b}</td><td class="mono">{c}</td><td class="num">{n:,}</td></tr>')
    h.append(f'<tr class="total"><td>One block</td><td></td><td></td><td class="num">{tot:,}</td></tr>')
    h.append(f'<tr class="hl"><td>12 blocks</td><td colspan="2">68.4% of GPT-2 small\'s 124,439,808 parameters</td><td class="num">{12 * tot:,}</td></tr></table>')
    assert abs(12 * tot / 124_439_808 - 0.6835) < 0.0005
    return "".join(h)


def bug_rows():
    ref = TB["x2"]
    d = {k: maxdiff(v, ref) for k, v in BUGS.items()}
    return d


# ---------------------------------------------------------------- build
if __name__ == "__main__":
    PAGE = open("tools/notes/note17_body.html").read()
    bd = bug_rows()
    rep = {
        "{{FIG_DEEP}}": fig_deep(),
        "{{FIG_BLOCK}}": fig_block(),
        "{{FIG_HIDDEN}}": fig_hidden(),
        "{{STREAM_SVG}}": stream_svg(),
        "{{STREAM_JS}}": STREAM_JS.replace("__STEPS__", json.dumps(STREAM_STEPS, ensure_ascii=False)),
        "{{BLOCK_JS}}": BLOCK_JS.replace("__STEPS__", json.dumps(block_steps(), ensure_ascii=False)),
        "{{EXPLORER}}": explorer_html(),
        "{{EXPLORER_JS}}": EXPLORER_JS.replace("__GOLDEN__", json.dumps(GOLDEN, ensure_ascii=False)),
        "{{PARAM_TABLE}}": param_rows(),
        "{{BUG_NO_RES}}": f"{bd['no_residual']:.2f}",
        "{{BUG_NORM}}": f"{bd['norm_stream']:.2f}",
        "{{BUG_PROJ}}": f"{bd['add_before_proj']:.2f}",
        "{{BUG_PAR}}": f"{bd['parallel']:.2f}",
    }
    for k, v in rep.items():
        assert k in PAGE, k
        PAGE = PAGE.replace(k, v)
    assert "{{" not in PAGE, "unfilled placeholder"
    sys.path.insert(0, "tools/notes")
    from highlight import highlight
    PAGE = highlight(PAGE)
    open("inference/17-residual-stream-transformer-block.html", "w").write(PAGE)
    print("toy block output:", [[round(v, 2) for v in r] for r in TB["x2"]])
    print("bug max diffs:", {k: round(v, 3) for k, v in bd.items()})
    print("built inference/17-residual-stream-transformer-block.html")

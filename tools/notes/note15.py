"""Builds inference/15-layernorm-rmsnorm.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
Every number shown is computed here with plain Python and checked against NumPy.
Usage (from the repo root): python3 tools/notes/note15.py"""
import json
import math

def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'

def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'

def MARKER(mid):
    return (f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="currentColor" class="svg-faint"/></marker></defs>')

def ARROW(d, mid, extra=""):
    return f'<path d="{d}" class="a-line" stroke-width="1.8" marker-end="url(#{mid})" {extra}/>'

def neg(s):
    return s.replace("-", "−")

# ---------------------------------------------------------------- the worked example (section 02)
EPS = 1e-5
X = [1.0, 2.0, 3.0, 6.0]
G = [1.0, 0.5, 2.0, 1.0]
B = [0.0, 0.1, 0.0, -0.5]
MU = sum(X) / 4
C = [v - MU for v in X]
VAR = sum(c * c for c in C) / 4
SD = math.sqrt(VAR + EPS)
N = [c / SD for c in C]
GN = [g * n for g, n in zip(G, N)]
Y = [g + b for g, b in zip(GN, B)]
MS = sum(v * v for v in X) / 4
RMS = math.sqrt(MS + EPS)
RN = [v / RMS for v in X]
# values from the NumPy run printed in the note
assert [round(v, 4) for v in Y] == [-1.069, -0.1673, 0.0, 1.1036]
assert [round(v, 4) for v in RN] == [0.2828, 0.5657, 0.8485, 1.6971]
assert abs(SD - 1.870831365997481) < 1e-12

def f4(v):
    s = f"{v:.4f}"
    if s in ("-0.0000", "0.0000"):
        return "0"
    return neg(s)

def vec(vs, fmt=f4):
    return "[" + ", ".join(fmt(v) for v in vs) + "]"

def g0(v):
    return neg(f"{v:g}")

# ---------------------------------------------------------------- figure 1: drift in real GPT-2
# RMS of each token's hidden state in the golden file (GPT-2 small, "How are you?"),
# computed with NumPy from p0.hidden.0 .. p0.hidden.12. hidden.12 is recorded after ln_f.
DRIFT = {
    "How":  [0.37, 4.48, 22.65, 92.4, 98.83, 104.14, 107.46, 109.44, 110.64, 111.37, 111.73, 111.75, 2.66],
    " are": [0.21, 1.85, 1.87, 2.01, 2.28, 2.57, 2.83, 3.08, 3.36, 4.14, 5.43, 10.39, 7.43],
    " you": [0.19, 1.96, 2.0, 2.08, 2.27, 2.53, 2.81, 3.13, 3.5, 4.22, 5.5, 9.23, 9.33],
    "?":    [0.19, 2.01, 2.06, 2.23, 2.47, 2.59, 2.84, 3.27, 3.63, 4.36, 6.19, 10.35, 9.83],
}
COLS = {"How": "peach", " are": "sky", " you": "mint", "?": "butter"}

def fig_drift():
    W, H = 1100, 430
    x0, x1, y0, y1 = 110, 790, 40, 340
    lo, hi = math.log10(0.1), math.log10(300)
    X_ = lambda i: x0 + i * (x1 - x0) / 12
    Y_ = lambda v: y1 - (math.log10(v) - lo) / (hi - lo) * (y1 - y0)
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Line chart on a log scale: RMS of each token hidden state in GPT-2 small. The tokens are, you and question mark grow from about 0.2 to about 10 over 11 blocks; the first token How grows to 112. All fall at the final point, after ln_f.">']
    # shaded ln_f column
    o.append(R(X_(11.5), y0 - 10, X_(12) - X_(11.5) + 30, y1 - y0 + 10, "r-mint", 0))
    for v, lab in [(0.1, "0.1"), (1, "1"), (10, "10"), (100, "100")]:
        y = Y_(v)
        o.append(f'<line x1="{x0 - 6}" y1="{y:.1f}" x2="{x1 + 14}" y2="{y:.1f}" class="a-grid"/>')
        o.append(T(x0 - 14, y + 4.5, lab, "svg-soft", 13, "end"))
    o.append(T(30, (y0 + y1) / 2, "RMS of the vector (log scale)", "svg-soft", 13, extra=f'transform="rotate(-90 30 {(y0 + y1) / 2})"'))
    for i in range(13):
        lab = "emb" if i == 0 else ("12 + ln_f" if i == 12 else str(i))
        o.append(T(X_(i), y1 + 24, lab, "svg-mono" if i in (0, 12) else "svg-soft", 12.5))
    o.append(T((x0 + x1) / 2, y1 + 52, "after the embedding, then after each block", "svg-faint", 13))
    for tok, vals in DRIFT.items():
        c = COLS[tok]
        pts = " ".join(f"{X_(i):.1f},{Y_(v):.1f}" for i, v in enumerate(vals[:12]))
        o.append(f'<polyline points="{pts}" class="l-{c}" fill="none" stroke-width="2.6"/>')
        o.append(f'<line x1="{X_(11):.1f}" y1="{Y_(vals[11]):.1f}" x2="{X_(12):.1f}" y2="{Y_(vals[12]):.1f}" class="l-{c}" stroke-width="2.2" stroke-dasharray="5 4"/>')
        for i, v in enumerate(vals):
            o.append(f'<circle cx="{X_(i):.1f}" cy="{Y_(v):.1f}" r="3.6" class="d-{c}"><title>{tok.strip()}: RMS {v} at {"embedding" if i == 0 else ("block 12 + ln_f" if i == 12 else "block " + str(i))}</title></circle>')
    # legend on the right
    lx, ly = 850, 70
    o.append(T(lx, ly - 26, "token", "svg-faint", 12.5, "start"))
    o.append(T(lx + 96, ly - 26, "emb → blk 11", "svg-faint", 12.5, "start"))
    for k, (tok, vals) in enumerate(DRIFT.items()):
        y = ly + k * 30
        c = COLS[tok]
        o.append(f'<line x1="{lx}" y1="{y - 4}" x2="{lx + 22}" y2="{y - 4}" class="l-{c}" stroke-width="3"/>')
        o.append(T(lx + 30, y, f'“{tok.replace(" ", "␣")}”', "svg-mono", 13, "start"))
        o.append(T(lx + 96, y, f"{vals[0]} → {vals[11]}", "svg-mono", 13, "start"))
    o.append(T(lx, ly + 140, "“How”: one of its 768", "svg-soft", 12.5, "start"))
    o.append(T(lx, ly + 158, "numbers reaches 2,999", "svg-soft", 12.5, "start"))
    o.append(T(lx, ly + 196, "Others: about 50×", "svg-soft", 12.5, "start"))
    o.append(T(lx, ly + 214, "bigger after 11 blocks", "svg-soft", 12.5, "start"))
    o.append(T(X_(12) + 2, y0 - 16, "ln_f", "t-mint svg-text", 13, weight=600))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 2: step-through (static frame, animated by JS)
SX0, SW, SG = 330, 110, 34        # bars: left x, width, gap
SY_TOP, SY_BOT = 40, 330          # plot top/bottom
SLO, SHI = -2.5, 6.5              # value range

def sy(v):
    return SY_BOT - (v - SLO) / (SHI - SLO) * (SY_BOT - SY_TOP)

def fig_step():
    W, H = 1100, 400
    o = [f'<svg id="ls-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Bar chart of a 4-feature vector being normalised by LayerNorm, one step at a time">']
    for v in range(-2, 7, 2):
        y = sy(v)
        o.append(f'<line x1="{SX0 - 20}" y1="{y:.1f}" x2="{SX0 + 4 * SW + 3 * SG + 20}" y2="{y:.1f}" class="a-grid"/>')
        o.append(T(SX0 - 30, y + 4.5, neg(str(v)), "svg-soft", 13, "end"))
    o.append(f'<line x1="{SX0 - 20}" y1="{sy(0):.1f}" x2="{SX0 + 4 * SW + 3 * SG + 20}" y2="{sy(0):.1f}" class="a-line"/>')
    o.append(f'<line id="ls-mean" x1="{SX0 - 20}" y1="{sy(MU):.1f}" x2="{SX0 + 4 * SW + 3 * SG + 20}" y2="{sy(MU):.1f}" class="l-peach" stroke-width="2.4" stroke-dasharray="7 5" opacity="0"/>')
    o.append(T(SX0 + 4 * SW + 3 * SG + 26, sy(MU) + 5, "mean = 3", "t-peach svg-text", 13.5, "start", 600, 'id="ls-meanlab" opacity="0"'))
    for i in range(4):
        x = SX0 + i * (SW + SG)
        o.append(R(x, sy(X[i]), SW, sy(0) - sy(X[i]), "c-sky", 4, f'id="ls-b{i}"'))
        o.append(T(x + SW / 2, sy(X[i]) - 9, g0(X[i]), "svg-mono", 14, extra=f'id="ls-v{i}"'))
        o.append(T(x + SW / 2, SY_BOT + 30, f"feature {i + 1}", "svg-soft", 13))
        o.append(T(x + SW / 2, SY_BOT + 52, "", "svg-mono", 12.5, extra=f'id="ls-p{i}"'))
    # side panel: running scalars
    px = 40
    o.append(T(px, 60, "One number per token", "svg-text", 15, "start", 600))
    rows = [("mean μ", "ls-s0"), ("variance σ²", "ls-s1"), ("√(σ² + ε)", "ls-s2")]
    for k, (lab, sid) in enumerate(rows):
        y = 100 + k * 56
        o.append(R(px, y - 22, 220, 42, "c-cell", 8, f'id="{sid}-box"'))
        o.append(T(px + 14, y + 5, lab, "svg-soft", 14, "start"))
        o.append(T(px + 206, y + 5, "?", "svg-mono", 15, "end", 600, f'id="{sid}"'))
    o.append(T(px, 290, "", "svg-soft", 13, "start", extra='id="ls-side1"'))
    o.append(T(px, 310, "", "svg-soft", 13, "start", extra='id="ls-side2"'))
    o.append(T(SX0 + 2 * SW + 1.5 * SG, 24, "x", "svg-text", 15, weight=600, extra='id="ls-title"'))
    o.append("</svg>")
    return "".join(o)

STEPS = [
    dict(bars=X, title="x: one token's vector", cap=f"Start with one token's vector, <b>x = [1, 2, 3, 6]</b>. Its numbers are not centred on 0, and they are spread out. LayerNorm will fix both.", s=[None, None, None]),
    dict(bars=X, title="x, with its mean", mean=True, cap="<b>Step 1: the mean.</b> Add the four numbers and divide by 4: (1 + 2 + 3 + 6) / 4 = <b>3</b>. The dashed line is the vector's centre.", s=["3", None, None]),
    dict(bars=C, title="x − μ", cap="<b>Step 2: subtract the mean.</b> Every number moves down by 3, giving <b>[−2, −1, 0, 3]</b>. The vector is now centred on 0, but its spread is unchanged.", s=["3", None, None]),
    dict(bars=C, title="x − μ, squared below each bar", sq=True, cap="<b>Step 3: the variance.</b> Square each centred number: [4, 1, 0, 9]. Their average, 14 / 4 = <b>3.5</b>, is the variance: how spread out the numbers are. We divide by N = 4, not by 3.", s=["3", "3.5", None]),
    dict(bars=C, title="x − μ, about to be divided", cap=f"<b>Step 4: the standard deviation.</b> Add ε = 0.00001 and take the square root: √3.50001 = <b>{SD:.4f}</b>. The ε only matters when the variance is close to 0; it stops a divide by zero.", s=["3", "3.5", f"{SD:.4f}"]),
    dict(bars=N, title="(x − μ) / √(σ² + ε)", cap=f"<b>Step 5: divide.</b> Every number is divided by {SD:.4f}: <b>{vec(N)}</b>. Now the mean is 0 and the variance is 1. This is the standard vector. Its size no longer depends on the input's size.", s=["3", "3.5", f"{SD:.4f}"], side=("mean of the bars now: 0", "variance of the bars now: 1.0000")),
    dict(bars=GN, title="× γ (the learned weight)", mul=G, cap=f"<b>Step 6: scale by γ.</b> The model multiplies each feature by its own learned number, γ = [1, 0.5, 2, 1]. The second feature is halved: <b>{vec(GN)}</b>. (Feature 3 is 0, so doubling it changes nothing.)", s=["3", "3.5", f"{SD:.4f}"]),
    dict(bars=Y, title="+ β (the learned bias): the output", add=B, cap=f"<b>Step 7: shift by β.</b> Finally, add each feature's learned offset, β = [0, 0.1, 0, −0.5]: <b>{vec(Y)}</b>. This is what attention (or the MLP) reads. In GPT-2, γ and β are <code>ln_1.weight</code> and <code>ln_1.bias</code>, 768 numbers each.", s=["3", "3.5", f"{SD:.4f}"]),
]

def step_data():
    out = []
    for st in STEPS:
        d = dict(cap=st["cap"], title=st["title"], s=st["s"],
                 bars=[round(v, 6) for v in st["bars"]],
                 labs=[f4(v) if not float(v).is_integer() else g0(v) for v in st["bars"]],
                 mean=bool(st.get("mean")))
        if st.get("sq"):
            d["below"] = [f"({g0(c)})² = {g0(c * c)}" for c in C]
        elif st.get("mul"):
            d["below"] = [f"× {g0(g)}" for g in st["mul"]]
        elif st.get("add"):
            d["below"] = [neg(f"+ {g:g}") if g >= 0 else f"− {abs(g):g}" for g in st["add"]]
        else:
            d["below"] = ["", "", "", ""]
        d["side"] = list(st.get("side", ("", "")))
        out.append(d)
    return out

# ---------------------------------------------------------------- figure 3: which axis
def fig_axis():
    W, H = 1100, 400
    toks = ["How", " are", " you"]
    vals = [[0.4, -1.2, 2.0, 0.1, -0.3, 0.9, -0.6, 1.5],
            [-0.2, 0.7, 0.3, -1.1, 0.8, 0.0, 1.9, -0.5],
            [1.1, 0.2, -0.9, 0.6, -1.4, 0.3, 0.5, 0.2]]   # illustrative numbers
    cw, ch, gx, gy = 70, 46, 6, 8
    x0, y0 = 150, 70
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="A grid of 3 tokens by 8 features. LayerNorm averages along one row (one token, all its features). BatchNorm would average along one column (one feature, many examples).">']
    m = "axm"
    o.append(MARKER(m))
    o.append(T(x0 + 4 * (cw + gx), 30, "features (d = 768 in GPT-2; 8 shown)  →", "svg-soft", 13.5))
    for i, t in enumerate(toks):
        o.append(T(x0 - 16, y0 + i * (ch + gy) + ch / 2 + 5, f'“{t.replace(" ", "␣")}”', "svg-mono", 13.5, "end"))
    o.append(T(40, y0 + 1.5 * (ch + gy), "tokens ↓", "svg-soft", 13.5, extra=f'transform="rotate(-90 40 {y0 + 1.5 * (ch + gy)})"'))
    # highlight row 1 and column 6
    o.append(R(x0 - 6, y0 + (ch + gy) - 5, 8 * (cw + gx) + 6, ch + 10, "c-mint", 10))
    colx = x0 + 6 * (cw + gx)
    o.append(f'<rect x="{colx - 5}" y="{y0 - 6}" width="{cw + 10}" height="{3 * (ch + gy) + 4}" rx="10" class="c-peach" fill-opacity="0.35" stroke-dasharray="6 4"/>')
    for i in range(3):
        for j in range(8):
            x, y = x0 + j * (cw + gx), y0 + i * (ch + gy)
            o.append(R(x, y, cw, ch, "c-cell", 6))
            o.append(T(x + cw / 2, y + ch / 2 + 5, neg(f"{vals[i][j]:.1f}"), "svg-mono", 13.5))
    rx = x0 + 8 * (cw + gx) + 24
    ry = y0 + (ch + gy) + ch / 2
    o.append(ARROW(f"M{rx - 18} {ry} H{rx + 18}", m))
    o.append(T(rx + 26, ry - 8, "LayerNorm / RMSNorm:", "t-mint svg-text", 14, "start", 600))
    o.append(T(rx + 26, ry + 12, "one token, all its features", "svg-soft", 13, "start"))
    o.append(T(rx + 26, ry + 30, "→ its own μ and σ²", "svg-soft", 13, "start"))
    by = y0 + 3 * (ch + gy) + 30
    o.append(T(colx + cw / 2, by, "BatchNorm (not in LLMs):", "t-peach svg-text", 13.5, weight=600))
    o.append(T(colx + cw / 2, by + 19, "one feature, many examples", "svg-soft", 13))
    o.append(T(x0, by + 62, "x: (T, 768)   μ, σ²: (T, 1)   γ, β: (768,)   output: (T, 768)", "svg-mono", 14, "start"))
    o.append(T(x0, by + 84, "The numbers in the grid are illustrative.", "svg-faint", 12.5, "start"))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 4: explorer (static frame, driven by JS)
EX_INIT = [0.8, -0.4, 1.6, 0.2, -1.2, 2.0]
EXP = dict(inx=60, outx=[430, 790], pw=270, top=70, bot=330, inlo=-4.0, inhi=4.0, outlo=-2.6, outhi=2.6)

def fig_explore():
    W, H = 1100, 380
    o = [f'<svg id="ex-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Six input bars you can drag, and the LayerNorm and RMSNorm outputs of that vector">']
    m = "exm"
    o.append(MARKER(m))
    panels = [("Input x (drag the bars)", EXP["inx"], EXP["inlo"], EXP["inhi"], "in"),
              ("LayerNorm(x)", EXP["outx"][0], EXP["outlo"], EXP["outhi"], "ln"),
              ("RMSNorm(x)", EXP["outx"][1], EXP["outlo"], EXP["outhi"], "rms")]
    for title, px, lo, hi, key in panels:
        ys = lambda v: EXP["bot"] - (v - lo) / (hi - lo) * (EXP["bot"] - EXP["top"])
        o.append(T(px + EXP["pw"] / 2, 30, title, "svg-text", 15.5, weight=600))
        ticks = [-4, -2, 0, 2, 4] if key == "in" else [-2, -1, 0, 1, 2]
        for v in ticks:
            o.append(f'<line x1="{px}" y1="{ys(v):.1f}" x2="{px + EXP["pw"]}" y2="{ys(v):.1f}" class="a-grid"/>')
            o.append(T(px - 8, ys(v) + 4.5, neg(str(v)), "svg-soft", 12, "end"))
        o.append(f'<line x1="{px}" y1="{ys(0):.1f}" x2="{px + EXP["pw"]}" y2="{ys(0):.1f}" class="a-line"/>')
        if key == "in":
            o.append(f'<line id="ex-meanline" x1="{px}" y1="0" x2="{px + EXP["pw"]}" y2="0" class="l-peach" stroke-width="2" stroke-dasharray="6 4"/>')
        bw = EXP["pw"] / 6 - 10
        for i in range(6):
            x = px + 5 + i * (EXP["pw"] / 6)
            extra = f'id="ex-{key}{i}"'
            if key == "in":
                extra += f' class="c-sky ex-bar" tabindex="0" role="slider" aria-label="feature {i + 1}" data-i="{i}"'
                o.append(f'<rect x="{x:.1f}" y="0" width="{bw:.1f}" height="0" rx="3" {extra}/>')
                o.append(f'<rect x="{x - 4:.1f}" y="{EXP["top"]}" width="{bw + 8:.1f}" height="{EXP["bot"] - EXP["top"]}" class="ex-hit" data-i="{i}"/>')
            else:
                o.append(f'<rect x="{x:.1f}" y="0" width="{bw:.1f}" height="0" rx="3" class="c-sky" {extra}/>')
            o.append(T(x + bw / 2, 0, "", "svg-mono", 12, extra=f'id="ex-{key}t{i}"'))
    for a, b in [(EXP["inx"] + EXP["pw"] + 14, EXP["outx"][0] - 34), (EXP["outx"][0] + EXP["pw"] + 14, EXP["outx"][1] - 34)]:
        pass
    o.append(T(EXP["outx"][0] + EXP["pw"] / 2, 360, "subtract mean, divide by std", "svg-faint", 12.5))
    o.append(T(EXP["outx"][1] + EXP["pw"] / 2, 360, "divide by RMS only", "svg-faint", 12.5))
    o.append(T(EXP["inx"] + EXP["pw"] / 2, 360, "dashed line: the mean", "svg-faint", 12.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 5: pre-norm vs post-norm
def fig_place():
    W, H = 1100, 520
    m = "plm"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Post-norm: x goes through the sub-layer, is added to x, then normalised. Pre-norm: a copy of x is normalised and goes through the sub-layer, and the result is added to the untouched x. Right: GPT-2 small stack with ln_1, ln_2 in each of 12 blocks and ln_f at the end.">', MARKER(m)]

    def box(cx, cy, w, h, label, cls, sub=None):
        o.append(R(cx - w / 2, cy - h / 2, w, h, cls, 8))
        o.append(T(cx, cy + (0 if sub else 5), label, "svg-text", 14, weight=600))
        if sub:
            o.append(T(cx, cy + 17, sub, "svg-soft", 12))

    def plus(cx, cy):
        o.append(f'<circle cx="{cx}" cy="{cy}" r="15" class="c-cell"/>')
        o.append(T(cx, cy + 6, "+", "svg-text", 19, weight=600))

    # ---- A: post-norm
    cx = 180
    o.append(T(cx, 30, "Post-norm", "svg-text", 17, weight=600))
    o.append(T(cx, 52, "original Transformer (2017)", "svg-soft", 13))
    o.append(T(cx, 470, "x ← Norm(x + Sublayer(x))", "svg-mono", 14))
    o.append(T(cx, 494, "the main path goes through a norm", "svg-faint", 12.5))
    yin, ysub, yplus, ynorm, yout = 430, 300, 210, 140, 80
    o.append(T(cx, yin + 6, "x", "svg-mono", 15, weight=600))
    o.append(ARROW(f"M{cx} {yin - 12} V{ysub + 24}", m))
    box(cx, ysub, 150, 44, "Sublayer", "c-sky", "attention or MLP")
    o.append(ARROW(f"M{cx} {ysub - 24} V{yplus + 17}", m))
    o.append(f'<path d="M{cx} {yin - 30} H{cx - 110} V{yplus} H{cx - 17}" class="a-line" stroke-width="1.8" marker-end="url(#{m})"/>')
    plus(cx, yplus)
    o.append(ARROW(f"M{cx} {yplus - 15} V{ynorm + 20}", m))
    box(cx, ynorm, 150, 38, "Norm", "c-peach")
    o.append(ARROW(f"M{cx} {ynorm - 19} V{yout + 6}", m))
    o.append(T(cx, yout, "to next sub-layer", "svg-soft", 13))

    o.append('<line x1="370" y1="20" x2="370" y2="500" class="a-grid" stroke-width="1.5"/>')

    # ---- B: pre-norm
    cx = 520
    o.append(T(cx + 20, 30, "Pre-norm", "svg-text", 17, weight=600))
    o.append(T(cx + 20, 52, "GPT-2, Llama, most modern LLMs", "svg-soft", 13))
    o.append(T(cx + 20, 470, "x ← x + Sublayer(Norm(x))", "svg-mono", 14))
    o.append(T(cx + 20, 494, "the main path is only additions", "svg-faint", 12.5))
    mx = cx - 70          # main path x
    bx = cx + 70          # branch x
    o.append(f'<path d="M{mx} {yin - 12} V{yout + 10}" class="hw"/>')
    o.append(T(mx, yin + 6, "x", "svg-mono", 15, weight=600))
    o.append(f'<path d="M{mx} {yin - 30} H{bx} V{349 + 4}" class="a-line" stroke-width="1.8" marker-end="url(#{m})"/>')
    box(bx, 330, 150, 38, "Norm", "c-peach")
    o.append(ARROW(f"M{bx} 311 V{262 + 4}", m))
    box(bx, 240, 150, 44, "Sublayer", "c-sky", "attention or MLP")
    o.append(f'<path d="M{bx} 218 V150 H{mx + 19}" class="a-line" stroke-width="1.8" marker-end="url(#{m})"/>')
    plus(mx, 150)
    o.append(ARROW(f"M{mx} 135 V{yout + 6}", m))
    o.append(T(mx, yout, "to next sub-layer", "svg-soft", 13))
    o.append(T(mx - 14, 330, "main path", "t-mint svg-text", 13, "end", 600))
    o.append(T(mx - 14, 348, "(the residual", "svg-soft", 12.5, "end"))
    o.append(T(mx - 14, 364, "stream)", "svg-soft", 12.5, "end"))

    o.append('<line x1="735" y1="20" x2="735" y2="500" class="a-grid" stroke-width="1.5"/>')

    # ---- C: GPT-2 stack
    cx = 918
    o.append(T(cx, 30, "GPT-2 small, whole model", "svg-text", 17, weight=600))
    o.append(T(cx, 52, "pre-norm, 25 LayerNorms", "svg-soft", 13))
    rows = [(440, "token + position embedding", "c-cell", None),
            (360, "ln_1 → attention → +", "c-sky", "block"),
            (318, "ln_2 → MLP → +", "c-sky", "block"),
            (200, "ln_f", "c-mint", None),
            (130, "LM head → logits", "c-cell", None)]
    o.append(R(cx - 140, 266, 280, 130, "c-butter", 10))
    o.append(T(cx + 128, 286, "× 12 blocks", "t-butter svg-text", 13.5, "end", 600))
    for y, lab, cls, kind in rows:
        w = 236 if kind else 220
        o.append(R(cx - w / 2, y - 17, w, 34, cls, 7))
        o.append(T(cx, y + 5, lab, "svg-mono" if kind or lab == "ln_f" else "svg-text", 13.5, weight=600 if lab == "ln_f" else 400))
    o.append(ARROW(f"M{cx} {440 - 18} V{360 + 20}", m))
    o.append(ARROW(f"M{cx} {360 - 18} V{318 + 20}", m))
    o.append(ARROW(f"M{cx} {266} V{200 + 20}", m))
    o.append(ARROW(f"M{cx} {200 - 18} V{130 + 20}", m))
    o.append(T(cx + 10, 240, "stream after block 12", "svg-faint", 12.5, "start"))
    o.append(T(cx, 470, "golden hidden.12 = after ln_f", "svg-mono", 13))
    o.append(T(cx, 494, "hidden.1 … hidden.11 = raw stream", "svg-faint", 12.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- JS
JS = r"""
(function () {
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  // ---------- step-through
  var S = __STEPS__, G = __GEOM__;
  var k = 0, cur = S[0].bars.slice(), playing = null, anim = null;
  function sy(v) { return G.bot - (v - G.lo) / (G.hi - G.lo) * (G.bot - G.top); }
  function $(id) { return document.getElementById(id); }
  function drawBars(vals, labs) {
    for (var i = 0; i < 4; i++) {
      var v = vals[i], r = $('ls-b' + i), t = $('ls-v' + i);
      var y0 = sy(0), y = sy(v);
      r.setAttribute('y', Math.min(y, y0).toFixed(1));
      r.setAttribute('height', Math.max(Math.abs(y0 - y), 1).toFixed(1));
      r.setAttribute('class', v < 0 ? 'c-peach' : 'c-sky');
      t.setAttribute('y', (v >= 0 ? y - 9 : y + 20).toFixed(1));
      if (labs) t.textContent = labs[i];
    }
  }
  function show(n) {
    var st = S[n], from = cur.slice(), to = st.bars;
    k = n;
    $('ls-cap').innerHTML = st.cap;
    $('ls-no').textContent = 'step ' + n + ' of ' + (S.length - 1);
    $('ls-title').textContent = st.title;
    $('ls-mean').setAttribute('opacity', st.mean ? 1 : 0);
    $('ls-meanlab').setAttribute('opacity', st.mean ? 1 : 0);
    for (var j = 0; j < 3; j++) {
      $('ls-s' + j).textContent = st.s[j] === null ? '?' : st.s[j];
      $('ls-s' + j + '-box').setAttribute('class', st.s[j] === null ? 'c-cell' : 'c-butter');
    }
    for (var i = 0; i < 4; i++) $('ls-p' + i).textContent = st.below[i];
    $('ls-side1').textContent = st.side[0]; $('ls-side2').textContent = st.side[1];
    $('ls-prev').disabled = n === 0; $('ls-next').disabled = n === S.length - 1;
    if (anim) cancelAnimationFrame(anim);
    if (reduce) { cur = to.slice(); drawBars(cur, st.labs); return; }
    var t0 = null;
    for (var q = 0; q < 4; q++) $('ls-v' + q).textContent = st.labs[q];
    function frame(ts) {
      if (t0 === null) t0 = ts;
      var p = Math.min((ts - t0) / 450, 1), e = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
      cur = from.map(function (a, i) { return a + (to[i] - a) * e; });
      drawBars(cur, null);
      if (p < 1) anim = requestAnimationFrame(frame); else { cur = to.slice(); drawBars(cur, st.labs); }
    }
    anim = requestAnimationFrame(frame);
    var mine = n;
    setTimeout(function () { if (k === mine) { cur = to.slice(); drawBars(cur, st.labs); } }, 700);   // in case frames are paused (background tab)
  }
  function stop() { if (playing) { clearInterval(playing); playing = null; $('ls-play').textContent = 'Play'; } }
  $('ls-next').onclick = function () { stop(); if (k < S.length - 1) show(k + 1); };
  $('ls-prev').onclick = function () { stop(); if (k > 0) show(k - 1); };
  $('ls-reset').onclick = function () { stop(); show(0); };
  $('ls-play').onclick = function () {
    if (playing) { stop(); return; }
    if (k === S.length - 1) show(0);
    $('ls-play').textContent = 'Pause';
    playing = setInterval(function () { if (k < S.length - 1) show(k + 1); if (k === S.length - 1) stop(); }, 2600);
  };
  drawBars(cur, S[0].labs); show(0);

  // ---------- explorer
  var E = __EXP__, x = E.init.slice(), EPS = 1e-5;
  var svg = $('ex-svg');
  function ys(v, lo, hi) { return E.bot - (v - lo) / (hi - lo) * (E.bot - E.top); }
  function fmt(v) {
    var a = Math.abs(v), s;
    if (a === 0) s = '0.00'; else if (a < 0.01) s = v.toPrecision(2); else if (a >= 100) s = v.toFixed(0); else s = v.toFixed(2);
    return s.replace('-', '−');
  }
  function setBar(key, i, v, lo, hi) {
    var r = $('ex-' + key + i), t = $('ex-' + key + 't' + i);
    var vc = Math.max(lo, Math.min(hi, v));
    var y0 = ys(0, lo, hi), y = ys(vc, lo, hi);
    r.setAttribute('y', Math.min(y, y0).toFixed(1));
    r.setAttribute('height', Math.max(Math.abs(y0 - y), 1).toFixed(1));
    var base = v < 0 ? 'c-peach' : 'c-sky';
    r.setAttribute('class', key === 'in' ? base + ' ex-bar' : base);
    if (key === 'in') r.setAttribute('aria-valuenow', v.toFixed(2));
    t.setAttribute('y', (v >= 0 ? y - 7 : y + 17).toFixed(1));
    t.textContent = fmt(v);
  }
  function render() {
    var n = x.length, mu = 0, i;
    for (i = 0; i < n; i++) mu += x[i];
    mu /= n;
    var vr = 0, ms = 0;
    for (i = 0; i < n; i++) { vr += (x[i] - mu) * (x[i] - mu); ms += x[i] * x[i]; }
    vr /= n; ms /= n;
    var sd = Math.sqrt(vr + EPS), rms = Math.sqrt(ms + EPS);
    for (i = 0; i < n; i++) {
      setBar('in', i, x[i], E.inlo, E.inhi);
      setBar('ln', i, (x[i] - mu) / sd, E.outlo, E.outhi);
      setBar('rms', i, x[i] / rms, E.outlo, E.outhi);
    }
    var ml = $('ex-meanline'), yy = ys(Math.max(E.inlo, Math.min(E.inhi, mu)), E.inlo, E.inhi).toFixed(1);
    ml.setAttribute('y1', yy); ml.setAttribute('y2', yy);
    $('ex-read').innerHTML = 'input: mean <b>' + fmt(mu) + '</b> · std <b>' + fmt(Math.sqrt(vr)) + '</b> · RMS <b>' + fmt(Math.sqrt(ms)) +
      '</b> &nbsp;→&nbsp; LayerNorm divides (x − ' + fmt(mu) + ') by ' + fmt(sd) + '; RMSNorm divides x by ' + fmt(rms);
  }
  function clamp(v) { return Math.round(Math.max(E.inlo, Math.min(E.inhi, v)) * 100) / 100; }
  var drag = null;
  function valAt(evt) {
    var pt = svg.createSVGPoint(); pt.x = evt.clientX; pt.y = evt.clientY;
    var p = pt.matrixTransform(svg.getScreenCTM().inverse());
    return E.inlo + (E.bot - p.y) / (E.bot - E.top) * (E.inhi - E.inlo);
  }
  svg.addEventListener('pointerdown', function (e) {
    var i = e.target.getAttribute('data-i'); if (i === null) return;
    drag = +i; x[drag] = clamp(valAt(e)); render(); e.preventDefault();
    try { svg.setPointerCapture(e.pointerId); } catch (err) {}
  });
  svg.addEventListener('pointermove', function (e) { if (drag === null) return; x[drag] = clamp(valAt(e)); render(); });
  function end() { drag = null; }
  svg.addEventListener('pointerup', end); svg.addEventListener('pointercancel', end);
  svg.addEventListener('keydown', function (e) {
    var i = e.target.getAttribute('data-i'); if (i === null) return;
    if (e.key === 'ArrowUp') x[+i] = clamp(x[+i] + 0.1); else if (e.key === 'ArrowDown') x[+i] = clamp(x[+i] - 0.1); else return;
    e.preventDefault(); render();
  });
  var ops = {
    mul2: function (v) { return v * 2; }, div2: function (v) { return v / 2; },
    add1: function (v) { return v + 1; }, sub1: function (v) { return v - 1; },
    flat: function () { return 1.5; }
  };
  document.querySelectorAll('[data-ex]').forEach(function (b) {
    b.addEventListener('click', function () {
      var op = b.getAttribute('data-ex');
      var big = Math.max.apply(null, x.map(Math.abs));
      if (op === 'mul2' && big > 5000) return;          // stop before the numbers run away
      if (op === 'div2' && big < 0.0002) return;
      if (op === 'reset') x = E.init.slice(); else x = x.map(function (v) { return ops[op](v); });   // not clamped: only the drawing is
      render();
    });
  });
  render();
})();
"""

def build():
    geom = dict(top=SY_TOP, bot=SY_BOT, lo=SLO, hi=SHI)
    exp = dict(EXP, init=EX_INIT)
    exp.pop("outx"); exp.pop("pw"); exp.pop("inx")
    js = (JS.replace("__STEPS__", json.dumps(step_data(), ensure_ascii=False))
            .replace("__GEOM__", json.dumps(geom)).replace("__EXP__", json.dumps(exp)))
    page = open("tools/notes/note15_body.html").read()
    page = (page.replace("{{FIG_DRIFT}}", fig_drift()).replace("{{FIG_STEP}}", fig_step())
                .replace("{{FIG_AXIS}}", fig_axis()).replace("{{FIG_EXPLORE}}", fig_explore())
                .replace("{{FIG_PLACE}}", fig_place()).replace("{{JS}}", js))
    assert "{{" not in page, "unfilled placeholder"
    import sys; sys.path.insert(0, "tools/notes")
    from highlight import highlight
    page = highlight(page)
    open("inference/15-layernorm-rmsnorm.html", "w").write(page)
    print("worked example:", vec(N), vec(GN), vec(Y), "sd", round(SD, 4), "rms", vec(RN))
    print("built inference/15-layernorm-rmsnorm.html")

if __name__ == "__main__":
    build()

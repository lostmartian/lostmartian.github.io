"""Builds inference/14-rope.html. Diagrams are generated SVG (colours come from CSS classes in
assets/note.css and the page's own <style>, so they follow light/dark mode). The three widgets are
vanilla JS; every number they show uses the same formulas as the NumPy checks below.
Usage (from the repo root): python3 tools/notes/note14.py"""
import math
import json

def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'

def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'

def MARKERS(p):
    """Arrow heads in four colours; p is a per-figure prefix so ids stay unique on the page."""
    out = ["<defs>"]
    for c in ("faint", "sky", "peach", "mint"):
        out.append(f'<marker id="{p}-{c}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
                   f'<path d="M0,0 L10,5 L0,10 z" class="mk-{c}"/></marker>')
    out.append("</defs>")
    return "".join(out)

def ARROW(d, p, c="faint", cls="a-line", extra=""):
    return f'<path d="{d}" class="{cls}" marker-end="url(#{p}-{c})" {extra}/>'

def rot(v, a):
    c, s = math.cos(a), math.sin(a)
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)

def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]

def mi(s):
    """Typographic minus for printed numbers."""
    return s.replace("-", "−")

def arc(cx, cy, r, a0, a1):
    """SVG arc from maths angle a0 to a1 (radians, counter-clockwise positive) around (cx, cy), y flipped."""
    x0, y0 = cx + r * math.cos(a0), cy - r * math.sin(a0)
    x1, y1 = cx + r * math.cos(a1), cy - r * math.sin(a1)
    sweep = 0 if a1 > a0 else 1
    large = 1 if abs(a1 - a0) > math.pi else 0
    return f"M{x0:.1f} {y0:.1f} A{r} {r} 0 {large} {sweep} {x1:.1f} {y1:.1f}"

# ---------------------------------------------------------------- numbers used in the text
Q2, K2, TH2 = (1.0, 0.5), (0.8, -0.3), 0.5     # 2-D example (section 03 and widget 1)
assert abs(dot(Q2, K2) - 0.65) < 1e-12

def score2(m, n):
    return dot(rot(Q2, m * TH2), rot(K2, n * TH2))

for (m, n), want in {(5, 3): -0.2378, (10, 8): -0.2378, (105, 103): -0.2378, (3, 5): 0.9402, (7, 3): -0.907}.items():
    assert round(score2(m, n), 4) == want, (m, n, score2(m, n))

def table_2d():
    rows = ['<table class="tbl"><tr><th>Query position m</th><th>Key position n</th><th class="num">Distance m − n</th>'
            '<th class="num">Query turned by</th><th class="num">Key turned by</th><th class="num">Score q · k</th></tr>']
    for m, n in [(5, 3), (10, 8), (105, 103), (3, 5), (7, 3)]:
        hl = ' class="hl"' if m - n == 2 else ""
        rows.append(f'<tr{hl}><td>{m}</td><td>{n}</td><td class="num">{mi(str(m - n))}</td><td class="num">{m * TH2:g} rad</td>'
                    f'<td class="num">{n * TH2:g} rad</td><td class="num mono">{mi(f"{score2(m, n):.4f}")}</td></tr>')
    rows.append("</table>")
    return "".join(rows)

def wavelengths(hd, base):
    return [2 * math.pi / base ** (-2 * i / hd) for i in range(hd // 2)]

def table_wl():
    rows = ['<table class="tbl"><tr><th>Head</th><th class="num">Pairs</th><th class="num">Base</th><th class="num">Fastest pair: full turn every</th>'
            '<th class="num">Slowest pair: full turn every</th><th class="num">Trained on</th><th class="num">Pairs that never finish one turn in training</th></tr>']
    for name, hd, base, L in [("A 64-number head (widget above)", 64, 10000, None),
                              ("Llama 2 7B", 128, 10000, 4096),
                              ("Llama 3 8B", 128, 500000, 8192)]:
        wl = wavelengths(hd, base)
        never = "–" if L is None else f"{sum(w > L for w in wl)} of {hd // 2}"
        rows.append(f'<tr><td>{name}</td><td class="num">{hd // 2}</td><td class="num">{base:,}</td><td class="num">{wl[0]:.1f} positions</td>'
                    f'<td class="num">{wl[-1]:,.0f} positions</td><td class="num">{"–" if L is None else f"{L:,} tokens"}</td><td class="num">{never}</td></tr>')
    rows.append("</table>")
    return "".join(rows)

wl64, wl2, wl3 = wavelengths(64, 10000), wavelengths(128, 10000), wavelengths(128, 500000)
assert round(wl64[-1]) == 47117 and round(wl2[-1]) == 54410 and round(wl3[-1]) == 2559196
assert sum(w > 4096 for w in wl2) == 18 and sum(w > 8192 for w in wl3) == 29

# 4-number worked example (section 05), base 100 so the two speeds are 1 and 0.1
def rope4(x, pos, base=100.0):
    hd = len(x)
    out = [0.0] * hd
    for i in range(hd // 2):
        a = pos * base ** (-2 * i / hd)
        c, s = math.cos(a), math.sin(a)
        out[2 * i] = x[2 * i] * c - x[2 * i + 1] * s
        out[2 * i + 1] = x[2 * i] * s + x[2 * i + 1] * c
    return out

Q4, K4 = [1.0, 0.5, -0.5, 1.0], [0.8, -0.3, 0.6, 0.2]
assert [round(v, 4) for v in rope4(Q4, 2)] == [-0.8708, 0.7012, -0.6887, 0.8807]
assert round(sum(a * b for a, b in zip(rope4(Q4, 12), rope4(K4, 10))), 4) == -1.1441

# Llama 3.1 "llama3" frequency buckets (transformers _compute_llama3_parameters)
def llama31_freqs(hd=128, base=500000.0, factor=8.0, lo=1.0, hi=4.0, old=8192):
    out = []
    for i in range(hd // 2):
        f = base ** (-2 * i / hd)
        wl = 2 * math.pi / f
        if wl < old / hi:
            out.append(f)
        elif wl > old / lo:
            out.append(f / factor)
        else:
            sm = (old / wl - lo) / (hi - lo)
            out.append((1 - sm) * f / factor + sm * f)
    return out

L31 = llama31_freqs()
F3 = [500000 ** (-2 * i / 128) for i in range(64)]
n_same = sum(abs(a - b) < 1e-15 for a, b in zip(L31, F3))
n_div = sum(abs(a - b / 8) < 1e-15 for a, b in zip(L31, F3))
assert (n_same, n_div, 64 - n_same - n_div) == (29, 29, 6), (n_same, n_div)
NTK_BASE = 500000 * 8 ** (128 / 126)
assert round(NTK_BASE) == 4134231

# ---------------------------------------------------------------- figure 1: angles and rotation
def fig_rotation():
    W, H = 1100, 400
    p = "rf"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Three panels. One: an angle of 50 degrees picks a point on a circle of radius 1, whose x is cos and y is sin. Two: rotating the arrow (3, 1) by 30 degrees gives (2.10, 2.37), with the same length. Three: rotating two arrows by the same 90 degrees keeps the angle between them, so their dot product stays 0.65.">', MARKERS(p)]

    # panel A: unit circle
    cx, cy, r = 180, 230, 125
    th = math.radians(50)
    px, py = cx + r * math.cos(th), cy - r * math.sin(th)
    o.append(T(cx, 32, "1 · An angle picks a point on the circle", "svg-text", 15, weight=600))
    o.append(f'<line x1="{cx - r - 20}" y1="{cy}" x2="{cx + r + 22}" y2="{cy}" class="a-grid" stroke-width="1.5"/>')
    o.append(f'<line x1="{cx}" y1="{cy + r + 18}" x2="{cx}" y2="{cy - r - 22}" class="a-grid" stroke-width="1.5"/>')
    o.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" class="ln-faint" fill="none" stroke-dasharray="4 4"/>')
    o.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px:.1f}" y2="{cy}" class="ln-butter" stroke-dasharray="5 4"/>')
    o.append(f'<line x1="{cx}" y1="{py:.1f}" x2="{px:.1f}" y2="{py:.1f}" class="ln-butter" stroke-dasharray="5 4"/>')
    o.append(f'<path d="{arc(cx, cy, 34, 0, th)}" class="ln-faint" fill="none"/>')
    o.append(T(cx + 42, cy - 9, "50°", "svg-soft", 12.5, "start"))
    o.append(ARROW(f"M{cx} {cy} L{px - 6 * math.cos(th):.1f} {py + 6 * math.sin(th):.1f}", p, "sky", "ln-sky"))
    o.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" class="dot-sky"/>')
    o.append(T(px + 10, py - 8, "(cos θ, sin θ) = (0.64, 0.77)", "svg-mono", 12.5, "start"))
    o.append(T((cx + px) / 2, cy + 20, "cos θ = 0.64", "t-butter svg-text", 12.5))
    o.append(T(cx - 8, (cy + py) / 2 + 4, "sin θ = 0.77", "t-butter svg-text", 12.5, "end"))
    o.append(T(cx + r + 4, cy + 18, "1", "svg-faint", 12))
    o.append(T(cx, cy + r + 40, "radius 1, angle measured from the right, anticlockwise", "svg-faint", 12))

    o.append('<line x1="367" y1="20" x2="367" y2="386" class="a-grid" stroke-width="1.5"/>')

    # panel B: rotate (3, 1) by 30 degrees
    cx, cy, sc = 440, 320, 62
    v = (3.0, 1.0)
    a = math.radians(30)
    w = rot(v, a)
    assert [round(t, 2) for t in w] == [2.10, 2.37]
    o.append(T(550, 32, "2 · Rotating keeps the length", "svg-text", 15, weight=600))
    o.append(f'<line x1="{cx - 20}" y1="{cy}" x2="{cx + 250}" y2="{cy}" class="a-grid" stroke-width="1.5"/>')
    o.append(f'<line x1="{cx}" y1="{cy + 20}" x2="{cx}" y2="{cy - 250}" class="a-grid" stroke-width="1.5"/>')
    vx, vy = cx + v[0] * sc, cy - v[1] * sc
    wx, wy = cx + w[0] * sc, cy - w[1] * sc
    o.append(ARROW(f"M{cx} {cy} L{vx:.1f} {vy:.1f}", p, "faint", "ln-faint2"))
    o.append(ARROW(f"M{cx} {cy} L{wx:.1f} {wy:.1f}", p, "mint", "ln-mint"))
    o.append(f'<path d="{arc(cx, cy, 120, math.atan2(1, 3), math.atan2(1, 3) + a)}" class="ln-faint" fill="none" stroke-dasharray="3 3"/>')
    o.append(T(cx + 128, cy - 84, "+30°", "svg-soft", 12.5, "start"))
    o.append(T(vx + 6, vy + 16, "(3, 1)", "svg-mono", 13, "start"))
    o.append(T(wx + 8, wy - 6, "(2.10, 2.37)", "t-mint svg-mono", 13, "start"))
    o.append(T(550, 360, "x′ = x·cos θ − y·sin θ", "svg-mono", 13))
    o.append(T(550, 380, "y′ = x·sin θ + y·cos θ", "svg-mono", 13))
    o.append(T(cx + 180, cy - 200, "length before: 3.162", "svg-soft", 12.5))
    o.append(T(cx + 180, cy - 182, "length after: 3.162", "svg-soft", 12.5))

    o.append('<line x1="733" y1="20" x2="733" y2="386" class="a-grid" stroke-width="1.5"/>')

    # panel C: rotate both q and k by 60 degrees
    cx, cy, sc = 905, 220, 120
    b = math.radians(90)
    q2, k2 = rot(Q2, b), rot(K2, b)
    assert abs(dot(q2, k2) - 0.65) < 1e-12
    o.append(T(cx, 32, "3 · Turn both: the angle between stays", "svg-text", 15, weight=600))
    o.append(f'<line x1="{cx - 160}" y1="{cy}" x2="{cx + 170}" y2="{cy}" class="a-grid" stroke-width="1.5"/>')
    o.append(f'<line x1="{cx}" y1="{cy + 120}" x2="{cx}" y2="{cy - 160}" class="a-grid" stroke-width="1.5"/>')
    for vec, c, lab, dash in [(Q2, "sky", "q", True), (K2, "peach", "k", True), (q2, "sky", "q turned", False), (k2, "peach", "k turned", False)]:
        ex, ey = cx + vec[0] * sc, cy - vec[1] * sc
        o.append(ARROW(f"M{cx} {cy} L{ex:.1f} {ey:.1f}", p, c, f"ln-{c}", 'stroke-dasharray="6 4" opacity="0.55"' if dash else ""))
        o.append(T(ex + (8 if vec[0] >= 0 else -8), ey + (-6 if vec[1] >= 0 else 16), lab, f"t-{c} svg-text", 13, "start" if vec[0] >= 0 else "end", 600))
    o.append(T(cx, 368, "q · k = 0.65 before, and 0.65 after", "svg-mono", 13))
    o.append(T(cx, 388, "dashed: original, solid: both turned by 90°", "svg-faint", 12))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure: where RoPE sits (Llama 3 8B)
def fig_flow():
    W, H = 1100, 380
    p = "ff"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="One attention layer of Llama 3 8B. The input (T, 4096) goes through three projections. Queries (T, 32, 128) and keys (T, 8, 128) are rotated using a shared cos and sin table indexed by each token\'s position. Values (T, 8, 128) are not rotated. Then scores, softmax and the weighted sum of values, and the output projection back to (T, 4096).">', MARKERS(p)]
    o.append(R(20, 160, 150, 60, "c-cell", 8)); o.append(T(95, 186, "input x", "svg-text", 14, weight=600)); o.append(T(95, 206, "(T, 4096)", "svg-mono", 12.5))
    rows = [("q_proj", "Q", "(T, 32, 128)", 80, True), ("k_proj", "K", "(T, 8, 128)", 190, True), ("v_proj", "V", "(T, 8, 128)", 300, False)]
    for proj, name, shp, y, rope in rows:
        o.append(ARROW(f"M170 190 C 200 190, 200 {y}, 226 {y}", p))
        o.append(R(230, y - 22, 110, 44, "c-cell", 8)); o.append(T(285, y + 5, proj, "svg-mono", 13))
        o.append(ARROW(f"M340 {y} H372", p))
        o.append(R(376, y - 26, 140, 52, "c-cell", 8)); o.append(T(446, y - 4, name, "svg-text", 14, weight=600)); o.append(T(446, y + 15, shp, "svg-mono", 12))
        o.append(ARROW(f"M516 {y} H548", p))
        if rope:
            o.append(R(552, y - 26, 170, 52, "c-sky", 8)); o.append(T(637, y - 3, "RoPE: rotate pairs", "svg-text", 13.5, weight=600)); o.append(T(637, y + 16, "same shape out", "svg-soft", 12))
        else:
            o.append(R(552, y - 26, 170, 52, "c-cell", 8, 'stroke-dasharray="5 4"')); o.append(T(637, y - 3, "no rotation", "svg-text", 13.5, weight=600)); o.append(T(637, y + 16, "values carry content", "svg-soft", 12))
        o.append(ARROW(f"M722 {y} C 760 {y}, 760 190, 788 190", p))
    # cos/sin table
    o.append(R(552, 6, 170, 34, "c-butter", 8)); o.append(T(637, 28, "cos / sin table", "svg-text", 13, weight=600))
    o.append(T(740, 22, "one row per position,", "svg-soft", 12, "start")); o.append(T(740, 37, "64 cos + 64 sin, shared by all layers", "svg-soft", 12, "start"))
    o.append(ARROW("M605 40 V52", p)); o.append(ARROW("M552 23 H532 V180 H548", p, extra='stroke-dasharray="4 3"'))
    o.append(R(792, 150, 150, 80, "c-mint", 8)); o.append(T(867, 176, "attention", "svg-text", 14, weight=600)); o.append(T(867, 196, "softmax(QKᵀ/√128)·V", "svg-mono", 11.5)); o.append(T(867, 215, "(T, 32, 128)", "svg-mono", 12))
    o.append(ARROW("M942 190 H968", p))
    o.append(R(972, 160, 112, 60, "c-cell", 8)); o.append(T(1028, 186, "o_proj", "svg-mono", 13)); o.append(T(1028, 206, "(T, 4096)", "svg-mono", 12))
    o.append(T(637, 368, "K and V each have 8 heads, shared by groups of 4 query heads (GQA, covered later)", "svg-faint", 12.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure: two pairing conventions
def fig_pairs():
    W, H = 1100, 330
    cols = ["c-sky", "c-mint", "c-peach", "c-butter"]
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="An 8-number head shown twice. Interleaved pairing joins numbers 0 and 1, 2 and 3, 4 and 5, 6 and 7. Split-halves pairing joins 0 and 4, 1 and 5, 2 and 6, 3 and 7. Same colour means same pair and same speed.">']
    bw, bh, gap, x0 = 70, 44, 10, 380
    def row(y, pair_of, title, sub):
        o.append(T(20, y + 18, title, "svg-text", 15, "start", 600))
        o.append(T(20, y + 40, sub, "svg-soft", 12.5, "start"))
        xs = []
        for d in range(8):
            bx = x0 + d * (bw + gap)
            o.append(R(bx, y, bw, bh, cols[pair_of[d]], 6))
            o.append(T(bx + bw / 2, y + 28, str(d), "svg-mono", 15))
            xs.append(bx + bw / 2)
        return xs
    inter = [d // 2 for d in range(8)]
    halves = [d % 4 for d in range(8)]
    xs = row(40, inter, "Interleaved pairs", "Meta's original Llama code, “GPT-J style”")
    for i in range(4):
        a, b = xs[2 * i], xs[2 * i + 1]
        o.append(f'<path d="M{a:.1f} 88 Q {(a + b) / 2:.1f} 112 {b:.1f} 88" class="a-line"/>')
        o.append(T((a + b) / 2, 124, f"pair {i}", "svg-soft", 12))
    xs = row(190, halves, "Split halves", "Hugging Face rotate_half, “NeoX style”")
    for i in range(4):
        a, b = xs[i], xs[i + 4]
        y = 180 - i * 12
        o.append(f'<path d="M{a:.1f} 188 V{y} H{b:.1f} V188" class="{["ln-sky", "ln-mint", "ln-peach", "ln-butter"][i]}" fill="none" style="stroke-width: 2"/>')
    for i in range(4):
        o.append(T(xs[i], 256, f"pair {i}", "svg-soft", 12))
        o.append(T(xs[i + 4], 256, f"pair {i}", "svg-soft", 12))
    o.append(T(x0, 296, "Same colour = same pair = same speed. Both are correct RoPE, but the weights", "svg-faint", 12.5, "start"))
    o.append(T(x0, 314, "must have been trained (or permuted) for the layout you use.", "svg-faint", 12.5, "start"))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure: context extension (wavelength per pair)
def fig_extend():
    W, H = 1100, 440
    x0, x1, y0, y1 = 90, 820, 30, 390        # plot box
    lo, hi = 0, 8                              # log10 range of wavelength
    def X(i): return x0 + (x1 - x0) * i / 63
    def Y(wl): return y1 - (y1 - y0) * (math.log10(wl) - lo) / (hi - lo)
    series = [
        ("Llama 3 (base 500,000)", "ln-sky", [2 * math.pi / f for f in F3], ""),
        ("Position interpolation ×8: every pair 8× slower", "ln-peach", [16 * math.pi / f for f in F3], 'stroke-dasharray="7 5"'),
        ("NTK-aware: base raised to ≈ 4.13 M", "ln-butter", [2 * math.pi / NTK_BASE ** (-2 * i / 128) for i in range(64)], 'stroke-dasharray="2 4"'),
        ("Llama 3.1 “llama3”: fast pairs kept, slow pairs 8× slower", "ln-mint", [2 * math.pi / f for f in L31], ""),
    ]
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Wavelength, in positions per full turn, of each of the 64 pairs of a Llama 3 head, on a log scale. The original line rises from 6.3 to 2.56 million. Position interpolation shifts the whole line up 8 times. NTK-aware scaling leaves the first pairs almost unchanged and lifts the last pairs about 8 times. Llama 3.1 keeps pairs 0 to 28 unchanged, blends 6 pairs, and makes pairs 35 to 63 exactly 8 times slower.">']
    for e in range(lo, hi + 1):
        y = Y(10 ** e)
        o.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" class="a-grid"/>')
        o.append(T(x0 - 10, y + 4, f"{10 ** e:,}" if e < 7 else f"10<tspan baseline-shift='super' font-size='9'>{e}</tspan>", "svg-faint", 11.5, "end"))
    for i in (0, 16, 32, 48, 63):
        o.append(T(X(i), y1 + 20, str(i), "svg-faint", 12))
    o.append(T((x0 + x1) / 2, y1 + 42, "pair index (0 = fastest)", "svg-soft", 12.5))
    o.append(T(24, (y0 + y1) / 2, "positions per full turn", "svg-soft", 12.5, extra=f'transform="rotate(-90 24 {(y0 + y1) / 2})"'))
    for L, lab in [(8192, "trained length 8,192"), (131072, "target length 131,072")]:
        y = Y(L)
        o.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" class="ln-faint" stroke-dasharray="3 3"/>')
        o.append(T(x0 + 6, y - 6, lab, "svg-soft", 12, "start"))
    for name, cls, wl, dash in series:
        pts = " ".join(f"{X(i):.1f},{Y(w):.1f}" for i, w in enumerate(wl))
        o.append(f'<polyline points="{pts}" class="{cls}" fill="none" {dash}/>')
    ly = 60
    for name, cls, wl, dash in series:
        o.append(f'<line x1="838" y1="{ly}" x2="870" y2="{ly}" class="{cls}" {dash}/>')
        words, line = name.split(" "), ""
        lines = []
        for w_ in words:
            if len(line) + len(w_) > 26:
                lines.append(line); line = w_
            else:
                line = (line + " " + w_).strip()
        lines.append(line)
        for j, t in enumerate(lines):
            o.append(T(878, ly + 4 + j * 16, t, "svg-text" if j == 0 else "svg-soft", 12.5, "start"))
        ly += 26 + 16 * len(lines)
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- widget 1: shift both positions
SHIFT_SVG = """<svg id="rs-svg" viewBox="0 0 1100 380" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="The query and key arrows after rotation, with the angle between them.">
<defs>
<marker id="rs-sky" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" class="mk-sky"/></marker>
<marker id="rs-peach" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" class="mk-peach"/></marker>
</defs>
<line x1="70" y1="190" x2="430" y2="190" class="a-grid" stroke-width="1.5"/>
<line x1="250" y1="20" x2="250" y2="360" class="a-grid" stroke-width="1.5"/>
<circle cx="250" cy="190" r="140" fill="none" class="ln-faint" stroke-dasharray="4 4"/>
<path id="rs-arc" d="" class="ln-butter" fill="none" stroke-width="3"/>
<line id="rs-k" x1="250" y1="190" x2="250" y2="190" class="ln-peach" marker-end="url(#rs-peach)"/>
<line id="rs-q" x1="250" y1="190" x2="250" y2="190" class="ln-sky" marker-end="url(#rs-sky)"/>
<text id="rs-ql" class="t-sky svg-text" font-size="14" font-weight="600" text-anchor="middle">query</text>
<text id="rs-kl" class="t-peach svg-text" font-size="14" font-weight="600" text-anchor="middle">key</text>
<text x="560" y="40" class="svg-text" font-size="15" font-weight="600">Every score you have looked at so far</text>
<text x="560" y="60" class="svg-faint" font-size="12">rows with the same distance m − n are highlighted</text>
<g id="rs-hist"></g>
</svg>"""

SHIFT_JS = """
(function () {
  const Q = %s, K = %s, TH = %s, C = 250, CY = 190, S = 140;
  const $ = id => document.getElementById(id);
  const sm = $('rs-m'), sn = $('rs-n'), out = $('rs-readout'), hist = $('rs-hist');
  const f = (v, d) => v.toFixed(d).replace('-', '\\u2212');
  const rot = (v, a) => [v[0] * Math.cos(a) - v[1] * Math.sin(a), v[0] * Math.sin(a) + v[1] * Math.cos(a)];
  const seen = [];
  function arrow(el, lab, v) {
    const x = C + v[0] * S, y = CY - v[1] * S, len = Math.hypot(v[0], v[1]);
    const ux = v[0] / len, uy = v[1] / len;
    el.setAttribute('x2', (x - ux * 6).toFixed(1)); el.setAttribute('y2', (y + uy * 6).toFixed(1));
    lab.setAttribute('x', (C + v[0] * S + ux * 26).toFixed(1)); lab.setAttribute('y', (CY - v[1] * S - uy * 22 + 5).toFixed(1));
  }
  function draw() {
    const m = +sm.value, n = +sn.value;
    const q = rot(Q, m * TH), k = rot(K, n * TH), s = q[0] * k[0] + q[1] * k[1];
    arrow($('rs-q'), $('rs-ql'), q); arrow($('rs-k'), $('rs-kl'), k);
    const aq = Math.atan2(q[1], q[0]); let d = aq - Math.atan2(k[1], k[0]);
    while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI;
    const ak = aq - d, r = 46;
    const p0 = [C + r * Math.cos(ak), CY - r * Math.sin(ak)], p1 = [C + r * Math.cos(aq), CY - r * Math.sin(aq)];
    $('rs-arc').setAttribute('d', 'M' + p0[0].toFixed(1) + ' ' + p0[1].toFixed(1) + ' A' + r + ' ' + r + ' 0 0 ' + (d > 0 ? 0 : 1) + ' ' + p1[0].toFixed(1) + ' ' + p1[1].toFixed(1));
    $('rs-mv').textContent = m; $('rs-nv').textContent = n;
    out.innerHTML = 'query at position ' + m + ' turned by ' + m + ' \\u00d7 0.5 = ' + f(m * TH, 1) + ' rad \\u2192 (' + f(q[0], 3) + ', ' + f(q[1], 3) + ')<br>' +
      'key at position ' + n + ' turned by ' + n + ' \\u00d7 0.5 = ' + f(n * TH, 1) + ' rad \\u2192 (' + f(k[0], 3) + ', ' + f(k[1], 3) + ')<br>' +
      'distance m \\u2212 n = <b>' + f(m - n, 0) + '</b>, &nbsp;score q \\u00b7 k = <b>' + f(s, 4) + '</b> &nbsp;(without RoPE it would be 0.6500 at every position)';
    const key = m + ',' + n;
    if (!seen.length || seen[seen.length - 1].key !== key) { seen.push({ key, m, n, s }); if (seen.length > 8) seen.shift(); }
    let h = '<text x="560" y="92" class="svg-soft" font-size="13">m</text><text x="620" y="92" class="svg-soft" font-size="13">n</text><text x="700" y="92" class="svg-soft" font-size="13">m \\u2212 n</text><text x="800" y="92" class="svg-soft" font-size="13">score</text>';
    seen.forEach((e, i) => {
      const y = 118 + i * 30, same = (e.m - e.n) === (m - n);
      if (same) h += '<rect x="548" y="' + (y - 20) + '" width="330" height="28" rx="6" class="c-mint"/>';
      h += '<text x="560" y="' + y + '" class="svg-mono" font-size="14">' + e.m + '</text><text x="620" y="' + y + '" class="svg-mono" font-size="14">' + e.n + '</text>' +
           '<text x="700" y="' + y + '" class="svg-mono" font-size="14">' + f(e.m - e.n, 0) + '</text><text x="800" y="' + y + '" class="svg-mono" font-size="14">' + f(e.s, 4) + '</text>';
    });
    hist.innerHTML = h;
  }
  function shift(by) {
    const m = +sm.value + by, n = +sn.value + by;
    if (m < +sm.min || n < +sn.min || m > +sm.max || n > +sn.max) return;
    sm.value = m; sn.value = n; draw();
  }
  sm.addEventListener('input', draw); sn.addEventListener('input', draw);
  $('rs-up').addEventListener('click', () => shift(1));
  $('rs-dn').addEventListener('click', () => shift(-1));
  $('rs-up5').addEventListener('click', () => shift(5));
  draw();
})();
""" % (json.dumps(list(Q2)), json.dumps(list(K2)), TH2)

# ---------------------------------------------------------------- widget 2: the clock (several frequencies)
CK_PAIRS = [0, 8, 16, 24, 31]
CK_THETA = [10000 ** (-2 * i / 64) for i in CK_PAIRS]
assert [round(t, 6) for t in CK_THETA[:4]] == [1.0, 0.1, 0.01, 0.001]

def clock_svg():
    o = ['<svg id="ck-svg" viewBox="0 0 1100 330" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Five dials, one per pair of a 64-number head, each with a hand turned by position times that pair\'s speed.">']
    for j, (i, th) in enumerate(zip(CK_PAIRS, CK_THETA)):
        cx, cy, r = 110 + 220 * j, 150, 72
        wl = 2 * math.pi / th
        o.append(T(cx, 30, f"pair {i}", "svg-text", 15, weight=600))
        o.append(T(cx, 50, f"speed {th:.4g} rad / position", "svg-soft", 12))
        o.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" class="c-cell"/>')
        o.append(f'<line x1="{cx + r - 8}" y1="{cy}" x2="{cx + r}" y2="{cy}" class="ln-faint"/>')
        o.append(f'<line id="ck-h{j}" x1="{cx}" y1="{cy}" x2="{cx + r - 10}" y2="{cy}" class="ln-sky ck-hand"/>')
        o.append(f'<circle cx="{cx}" cy="{cy}" r="4" class="dot-sky"/>')
        o.append(T(cx, 250, f"full turn every {wl:,.1f} positions" if wl < 100 else f"full turn every {wl:,.0f} positions", "svg-faint", 12))
        o.append(T(cx, 276, "", "svg-mono", 13, extra=f'id="ck-t{j}"'))
        o.append(T(cx, 298, "", "svg-mono", 12.5, extra=f'id="ck-c{j}"'))
    o.append("</svg>")
    return "".join(o)

CLOCK_JS = """
(function () {
  const TH = %s, CX = [110, 330, 550, 770, 990], CY = 150, R = 62;
  const $ = id => document.getElementById(id);
  const sl = $('ck-pos'), lab = $('ck-pv'), play = $('ck-play');
  const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const f = (v, d) => v.toFixed(d).replace('-', '\\u2212');
  let timer = null;
  function draw() {
    const p = +sl.value; lab.textContent = p;
    TH.forEach((th, j) => {
      const a = p * th, x = CX[j] + R * Math.cos(a), y = CY - R * Math.sin(a);
      const h = $('ck-h' + j); h.setAttribute('x2', x.toFixed(1)); h.setAttribute('y2', y.toFixed(1));
      const turns = a / (2 * Math.PI);
      $('ck-t' + j).textContent = 'turned ' + (turns < 10 ? turns.toFixed(2) : turns.toFixed(1)) + ' times';
      $('ck-c' + j).textContent = '(cos, sin) = (' + f(Math.cos(a), 2) + ', ' + f(Math.sin(a), 2) + ')';
    });
  }
  function stop() { clearInterval(timer); timer = null; play.textContent = 'Play'; }
  play.addEventListener('click', () => {
    if (timer) return stop();
    if (+sl.value >= +sl.max) { sl.value = 0; draw(); }
    play.textContent = 'Pause';
    timer = setInterval(() => { if (+sl.value >= +sl.max) return stop(); sl.value = +sl.value + 1; draw(); }, reduce ? 700 : 160);
  });
  $('ck-m').addEventListener('click', () => { stop(); sl.value = Math.max(0, +sl.value - 1); draw(); });
  $('ck-p').addEventListener('click', () => { stop(); sl.value = Math.min(+sl.max, +sl.value + 1); draw(); });
  sl.addEventListener('input', () => { stop(); draw(); });
  draw();
})();
""" % json.dumps(CK_THETA)

# ---------------------------------------------------------------- widget 3: heatmap of cos(position x speed)
HM_JS = """
(function () {
  const HD = 64, BASE = 10000, NP = 64, NPAIR = 32, X0 = 70, Y0 = 30, CW = 14, CH = 10;
  const svg = document.getElementById('hm-svg'), out = document.getElementById('hm-readout');
  const ns = 'http://www.w3.org/2000/svg';
  const f = (v, d) => v.toFixed(d).replace('-', '\\u2212');
  const th = i => Math.pow(BASE, -2 * i / HD);
  let h = '';
  for (let i = 0; i < NPAIR; i++) for (let p = 0; p < NP; p++) {
    const v = Math.cos(p * th(i));
    h += '<rect x="' + (X0 + p * CW) + '" y="' + (Y0 + i * CH) + '" width="' + CW + '" height="' + CH + '" class="' + (v >= 0 ? 'hm-p' : 'hm-n') + '" fill-opacity="' + Math.abs(v).toFixed(3) + '" data-p="' + p + '" data-i="' + i + '"/>';
  }
  h += '<rect id="hm-sel" x="0" y="0" width="' + CW + '" height="' + CH + '" class="hm-sel" visibility="hidden"/>';
  [0, 8, 16, 24, 31].forEach(i => { h += '<text x="' + (X0 - 8) + '" y="' + (Y0 + i * CH + 8.5) + '" class="svg-faint" font-size="11" text-anchor="end">' + i + '</text>'; });
  [0, 16, 32, 48, 63].forEach(p => { h += '<text x="' + (X0 + p * CW + CW / 2) + '" y="' + (Y0 + NPAIR * CH + 16) + '" class="svg-faint" font-size="11" text-anchor="middle">' + p + '</text>'; });
  h += '<text x="' + (X0 + NP * CW / 2) + '" y="' + (Y0 + NPAIR * CH + 36) + '" class="svg-soft" font-size="12.5" text-anchor="middle">position of the token</text>';
  h += '<text x="18" y="' + (Y0 + NPAIR * CH / 2) + '" class="svg-soft" font-size="12.5" text-anchor="middle" transform="rotate(-90 18 ' + (Y0 + NPAIR * CH / 2) + ')">pair (0 = fastest)</text>';
  const lx = X0 + NP * CW + 24;
  h += '<rect x="' + lx + '" y="40" width="18" height="18" class="hm-p"/><text x="' + (lx + 26) + '" y="54" class="svg-soft" font-size="12.5">cos near +1</text>';
  h += '<rect x="' + lx + '" y="70" width="18" height="18" class="hm-p" fill-opacity="0.1"/><text x="' + (lx + 26) + '" y="84" class="svg-soft" font-size="12.5">cos near 0</text>';
  h += '<rect x="' + lx + '" y="100" width="18" height="18" class="hm-n"/><text x="' + (lx + 26) + '" y="114" class="svg-soft" font-size="12.5">cos near \\u22121</text>';
  svg.innerHTML = h;
  const sel = document.getElementById('hm-sel');
  function show(p, i) {
    const t = th(i), a = p * t;
    sel.setAttribute('x', X0 + p * CW); sel.setAttribute('y', Y0 + i * CH); sel.setAttribute('visibility', 'visible');
    out.innerHTML = 'position ' + p + ', pair ' + i + ': speed = 10000<sup>' + (i ? '\\u2212' + (2 * i) + '/64' : '0') + '</sup> = ' + (t < 0.01 ? t.toExponential(3) : t.toFixed(4)) +
      ' rad, angle = ' + p + ' \\u00d7 speed = ' + f(a, 3) + ' rad, <b>cos = ' + f(Math.cos(a), 3) + '</b>, sin = ' + f(Math.sin(a), 3);
  }
  svg.addEventListener('mousemove', e => { const r = e.target; if (r.dataset && r.dataset.p !== undefined) show(+r.dataset.p, +r.dataset.i); });
  svg.addEventListener('click', e => { const r = e.target; if (r.dataset && r.dataset.p !== undefined) show(+r.dataset.p, +r.dataset.i); });
  show(5, 0);
})();
"""

PAGE = open("tools/notes/note14_body.html").read()
for k, v in {"{{FIG_ROTATION}}": fig_rotation(), "{{TABLE_2D}}": table_2d(), "{{SHIFT_SVG}}": SHIFT_SVG,
             "{{CLOCK_SVG}}": clock_svg(), "{{TABLE_WL}}": table_wl(), "{{FIG_FLOW}}": fig_flow(),
             "{{FIG_PAIRS}}": fig_pairs(), "{{FIG_EXTEND}}": fig_extend(),
             "{{SHIFT_JS}}": SHIFT_JS, "{{CLOCK_JS}}": CLOCK_JS, "{{HM_JS}}": HM_JS}.items():
    assert k in PAGE, k
    PAGE = PAGE.replace(k, v)
assert "{{" not in PAGE, "unfilled placeholder"
import sys; sys.path.insert(0, "tools/notes")
from highlight import highlight
PAGE = highlight(PAGE)
open("inference/14-rope.html", "w").write(PAGE)
print("llama3.1 buckets (same, /8, blended):", n_same, n_div, 64 - n_same - n_div, " NTK base:", round(NTK_BASE))
print("built inference/14-rope.html")

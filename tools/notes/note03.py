"""Builds inference/03-neural-network-forward-pass.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
Usage (from the repo root): python3 tools/notes/note03.py"""
import math


def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'


def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'


def C(x, y, r, cls="c-cell", extra=""):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls}" {extra}/>'


def L(x1, y1, x2, y2, cls="a-line", extra=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}" {extra}/>'


def arrow_defs(mid):
    return (f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" class="svg-faint"/></marker></defs>')


def A(x1, y1, x2, y2, mid, cls="a-line", width=1.6):
    return f'<path d="M{x1:.1f} {y1:.1f} L{x2:.1f} {y2:.1f}" class="{cls}" stroke-width="{width}" marker-end="url(#{mid})"/>'


# ---------------------------------------------------------------- figure 1: neurons, layers, network
def fig_network():
    W, H = 1100, 510
    sizes = [4, 5, 5, 3]
    xs = [170, 420, 670, 920]
    cy, gap, r = 250, 62, 21
    ys = [[cy + (i - (n - 1) / 2) * gap for i in range(n)] for n in sizes]
    hl = (1, 0)  # highlighted neuron: layer 1, top
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="A small network: 4 inputs, two hidden layers of 5 neurons, 3 outputs; every neuron in one layer connects to every neuron in the next">']
    o.append(arrow_defs("n-arr"))
    # connections
    for l in range(3):
        for i, y1 in enumerate(ys[l]):
            for j, y2 in enumerate(ys[l + 1]):
                is_hl = (l + 1, j) == hl
                cls = "a-line l-mint" if is_hl else "a-line"
                op = "" if is_hl else 'opacity="0.35"'
                wd = 'stroke-width="2.2"' if is_hl else 'stroke-width="1"'
                o.append(L(xs[l] + r, y1, xs[l + 1] - r, y2, cls, f"{op} {wd}"))
    # neurons
    fill = ["c-sky", "c-cell", "c-cell", "c-butter"]
    for l, n in enumerate(sizes):
        for i in range(n):
            cls = "c-mint" if (l, i) == hl else fill[l]
            o.append(C(xs[l], ys[l][i], r, cls))
    for i in range(4):
        o.append(T(xs[0], ys[0][i] + 5, f"x{'₁₂₃₄'[i]}", "svg-mono", 14))
    for i in range(3):
        o.append(T(xs[3], ys[3][i] + 5, f"y{'₁₂₃'[i]}", "svg-mono", 14))
    # callout for the highlighted neuron
    hx, hy = xs[1], ys[1][0]
    o.append(L(hx + 16, hy - 16, hx + 52, hy - 52, "a-line l-mint", 'stroke-width="1.5"'))
    o.append(T(hx + 58, 44, "One neuron = one column of W₁:", "t-mint svg-text", 14, "start", 600))
    o.append(T(hx + 58, 64, "h = f(x · w + b), a dot product, a bias, an activation", "svg-soft", 13, "start"))
    # column labels
    labs = [("Input", "x", "shape (T, 4)", "t-sky"),
            ("Layer 1", "h₁ = f(x W₁ + b₁)", "W₁ (4, 5) → h₁ (T, 5)", "svg-text"),
            ("Layer 2", "h₂ = f(h₁ W₂ + b₂)", "W₂ (5, 5) → h₂ (T, 5)", "svg-text"),
            ("Output", "y = h₂ W₃ + b₃", "W₃ (5, 3) → y (T, 3)", "t-butter")]
    for (a, b, c, cl), x in zip(labs, xs):
        o.append(T(x, 414, a, cl + (" svg-text" if cl.startswith("t-") else ""), 15, weight=600))
        o.append(T(x, 436, b, "svg-mono", 13))
        o.append(T(x, 456, c, "svg-mono", 12))
    # flow arrow
    o.append(A(xs[0] - 30, 492, xs[3] + 30, 492, "n-arr", "a-line", 1.8))
    o.append(T(W / 2, 484, "data flows left to right; layer 2 can't start until layer 1 has finished", "svg-faint", 13,
               extra='paint-order="stroke"'))
    o.append("</svg>")
    return "".join(o)


# ---------------------------------------------------------------- figure 2: one layer as kernels
def fig_layer():
    W, H = 1100, 560
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="One layer: matmul, then bias add, then activation. The matmul is compute-heavy; the bias add and activation are memory-bound. Fusing them avoids two round trips to memory.">']
    o.append(arrow_defs("l-arr"))
    # --- top: the pipeline
    bw, bh, by = 190, 92, 70
    boxes = [(60, "c-sky", "x", "input", ""),
             (300, "c-mint", "x @ W", "matmul", "W: (768, 3072)"),
             (560, "c-peach", "+ b", "bias add", "b: (3072,)"),
             (820, "c-peach", "f( · )", "activation", "gelu_new")]
    widths = [130, bw, bw, bw]
    for (x, cls, big, small, sub), w in zip(boxes, widths):
        o.append(R(x, by, w, bh, cls, 10))
        o.append(T(x + w / 2, by + 38, big, "svg-mono", 19, weight=600))
        o.append(T(x + w / 2, by + 62, small, "svg-soft", 13))
        if sub:
            o.append(T(x + w / 2, by + 80, sub, "svg-faint", 12))
    # arrows + shapes between boxes
    ends = [60 + 130, 300 + bw, 560 + bw, 820 + bw]
    starts = [300, 560, 820, 1060]
    shp = ["(T, 768)", "(T, 3072)", "(T, 3072)", "(T, 3072)"]
    for e, s, sh in zip(ends, starts, shp):
        s2 = min(s, 1090)
        o.append(A(e + 6, by + bh / 2, s2 - 6, by + bh / 2, "l-arr"))
        o.append(T((e + s2) / 2, by - 12, sh, "svg-mono", 12))
    o.append(T(1075, by + bh / 2 - 12, "h", "svg-mono", 16, weight=600))
    o.append(T(W / 2, 34, "One layer of GPT-2's MLP (the up projection), per token", "svg-text", 16, weight=600))
    # cost labels under boxes
    cost = [(300, "t-mint", "Compute-bound once T is large", "4.7 M FLOPs per token", "intensity grows with T"),
            (560, "t-peach", "Memory-bound", "3,072 FLOPs per token", "reads + writes 12 KiB per token"),
            (820, "t-peach", "Memory-bound", "a few FLOPs per number", "reads + writes 12 KiB per token")]
    for x, cl, a, b, c in cost:
        o.append(T(x + bw / 2, by + bh + 28, a, cl + " svg-text", 14, weight=600))
        o.append(T(x + bw / 2, by + bh + 48, b, "svg-soft", 13))
        o.append(T(x + bw / 2, by + bh + 66, c, "svg-soft", 13))
    o.append(L(40, 270, 1060, 270, "a-grid", 'stroke-width="1.5"'))

    # --- bottom: unfused vs fused memory traffic
    def hbm(y):
        o.append(R(60, y, 980, 30, "c-cell", 6))
        o.append(T(80, y + 20, "HBM (GPU main memory)", "svg-soft", 13, "start"))

    # unfused
    o.append(T(60, 302, "Unfused: 3 kernels", "svg-text", 15, "start", 600))
    o.append(T(60, 322, "the (T, 3072) result goes out to memory and back twice", "svg-soft", 13, "start"))
    ky, kh = 340, 44
    ks = [(330, "c-mint", "kernel 1: matmul"), (560, "c-peach", "kernel 2: + b"), (790, "c-peach", "kernel 3: f")]
    hy = 430
    for x, cls, lab in ks:
        o.append(R(x, ky, 190, kh, cls, 8))
        o.append(T(x + 95, ky + 27, lab, "svg-text", 13, weight=600))
        o.append(A(x + 60, hy - 2, x + 60, ky + kh + 4, "l-arr"))
        o.append(A(x + 130, ky + kh + 4, x + 130, hy - 2, "l-arr"))
    o.append(T(330 + 60 - 8, ky + kh + 26, "read", "svg-faint", 12, "end"))
    o.append(T(330 + 130 + 8, ky + kh + 26, "write", "svg-faint", 12, "start"))
    hbm(hy)
    # fused
    fy = 488
    o.append(T(60, fy + 14, "Fused: 1 kernel", "svg-text", 15, "start", 600))
    o.append(T(60, fy + 34, "bias and f run on the result while", "svg-soft", 13, "start"))
    o.append(T(60, fy + 52, "it's still on-chip (the GEMM epilogue)", "svg-soft", 13, "start"))
    o.append(R(330, fy, 650, 44, "c-mint", 8))
    o.append(T(655, fy + 27, "matmul  →  + b  →  f      (one read of x and W, one write of h)", "svg-text", 13, weight=600))
    o.append(T(1040, fy + 27, "", "svg-faint", 12, "end"))
    o.append("</svg>")
    return "".join(o)


# ---------------------------------------------------------------- figure 3: activation curves
def gelu(x):
    return 0.5 * x * (1 + math.erf(x / math.sqrt(2)))


def silu(x):
    return x / (1 + math.exp(-x))


def relu(x):
    return max(x, 0.0)


def fig_acts():
    W, H = 1100, 470
    Lm, Rm, Tm, Bm = 80, 40, 30, 60
    pw, ph = W - Lm - Rm, H - Tm - Bm
    xmin, xmax, ymin, ymax = -4.0, 3.0, -1.0, 3.0
    X_ = lambda x: Lm + (x - xmin) / (xmax - xmin) * pw
    Y_ = lambda y: Tm + ph - (y - ymin) / (ymax - ymin) * ph
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="ReLU, GELU and SiLU plotted from x = -4 to 3. GELU and SiLU dip slightly below zero for negative inputs; ReLU is exactly zero there.">']
    for xv in range(-4, 4):
        o.append(L(X_(xv), Tm, X_(xv), Tm + ph, "a-grid"))
        o.append(T(X_(xv), Tm + ph + 22, str(xv).replace("-", "−"), "svg-soft", 13))
    for yv in [-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3]:
        o.append(L(Lm, Y_(yv), Lm + pw, Y_(yv), "a-grid"))
        o.append(T(Lm - 10, Y_(yv) + 4, f"{yv:g}".replace("-", "−"), "svg-soft", 13, "end"))
    o.append(L(Lm, Y_(0), Lm + pw, Y_(0), "a-line", 'stroke-width="1"'))
    o.append(L(X_(0), Tm, X_(0), Tm + ph, "a-line", 'stroke-width="1"'))
    o.append(f'<rect x="{Lm}" y="{Tm}" width="{pw}" height="{ph}" fill="none" class="a-line" stroke-width="1"/>')
    N = 700
    for fn, cls, dash in [(relu, "l-peach", ""), (gelu, "l-sky", ""), (silu, "l-mint", "")]:
        pts = []
        for i in range(N + 1):
            x = xmin + (xmax - xmin) * i / N
            pts.append(f"{X_(x):.1f},{Y_(fn(x)):.1f}")
        o.append(f'<polyline points="{" ".join(pts)}" fill="none" class="{cls}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round" {dash}/>')
    # minima (computed: GELU min -0.170 at x = -0.752; SiLU min -0.278 at x = -1.278)
    gx = min((xmin + 7 * i / 70000 for i in range(70001)), key=gelu)
    sx = min((xmin + 7 * i / 70000 for i in range(70001)), key=silu)
    o.append(C(X_(gx), Y_(gelu(gx)), 5, "c-sky", 'stroke-width="2"'))
    o.append(C(X_(sx), Y_(silu(sx)), 5, "c-mint", 'stroke-width="2"'))
    o.append(T(X_(0) + 10, Y_(gelu(gx)) + 30, f"GELU min ≈ {gelu(gx):.2f} at x ≈ {gx:.2f}".replace("-", "−"), "t-sky svg-text", 13, "start", 600))
    o.append(T(X_(sx) - 10, Y_(silu(sx)) + 26, f"SiLU min ≈ {silu(sx):.2f} at x ≈ {sx:.2f}".replace("-", "−"), "t-mint svg-text", 13, "end", 600))
    # legend
    lx, ly = Lm + 24, Tm + 30
    for k, (name, desc, cls) in enumerate([("ReLU", "max(x, 0)", "l-peach"),
                                           ("GELU", "x · Φ(x)", "l-sky"),
                                           ("SiLU / Swish", "x · sigmoid(x)", "l-mint")]):
        yy = ly + k * 26
        o.append(L(lx, yy - 4, lx + 30, yy - 4, cls, 'stroke-width="3" stroke-linecap="round"'))
        o.append(T(lx + 40, yy, name, "svg-text", 14, "start", 600))
        o.append(T(lx + 150, yy, desc, "svg-mono", 13, "start"))
    o.append(T(X_(2.2), Y_(2.55), "all three approach y = x for large x", "svg-soft", 13, "end"))
    o.append(T(Lm + pw / 2, H - 14, "input x", "svg-soft", 14))
    o.append(T(24, Tm + ph / 2, "f(x)", "svg-soft", 14, extra=f'transform="rotate(-90 24 {Tm + ph / 2})"'))
    o.append("</svg>")
    return "".join(o)


# ---------------------------------------------------------------- figure 4: SwiGLU block
def fig_swiglu():
    W, H = 1100, 470
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Llama SwiGLU feed-forward block: x goes through gate and up projections to 14,336 numbers each; SiLU on the gate; element-wise multiply; down projection back to 4,096">']
    o.append(arrow_defs("s-arr"))
    cy, gy, uy = 250, 150, 350   # centre lines: input/output, gate branch, up branch
    bh = 64
    # input
    o.append(R(40, cy - 32, 110, 64, "c-sky", 10))
    o.append(T(95, cy - 4, "x", "svg-mono", 18, weight=600))
    o.append(T(95, cy + 18, "(T, 4096)", "svg-mono", 12))
    # gate and up projections
    for y, name, wname in [(gy, "gate_proj", "W_gate"), (uy, "up_proj", "W_up")]:
        o.append(R(230, y - bh / 2, 190, bh, "c-mint", 10))
        o.append(T(325, y - 6, name, "svg-mono", 15, weight=600))
        o.append(T(325, y + 16, f"{wname} (4096, 14336)", "svg-mono", 12))
        o.append(f'<path d="M150 {cy} C 190 {cy}, 190 {y}, 226 {y}" class="a-line" stroke-width="1.6" marker-end="url(#s-arr)"/>')
    # SiLU on gate
    sx0 = 530
    o.append(R(sx0, gy - 26, 110, 52, "c-peach", 10))
    o.append(T(sx0 + 55, gy + 6, "SiLU", "svg-text", 15, weight=600))
    o.append(A(420, gy, sx0 - 4, gy, "s-arr"))
    o.append(T(475, gy - 12, "(T, 14336)", "svg-mono", 12))
    # multiply node
    mx, my = 720, cy
    o.append(C(mx, my, 28, "c-peach"))
    o.append(T(mx, my + 8, "⊗", "svg-text", 22, weight=600))
    o.append(f'<path d="M{sx0 + 110} {gy} C {mx - 20} {gy}, {mx} {gy + 20}, {mx} {my - 32}" class="a-line" stroke-width="1.6" marker-end="url(#s-arr)"/>')
    o.append(f'<path d="M420 {uy} C 620 {uy}, {mx} {uy - 20}, {mx} {my + 32}" class="a-line" stroke-width="1.6" marker-end="url(#s-arr)"/>')
    o.append(T(530, uy + 24, "(T, 14336)", "svg-mono", 12))
    o.append(T(mx + 36, my + 46, "element-wise", "svg-soft", 12, "start"))
    o.append(T(mx + 36, my + 62, "multiply", "svg-soft", 12, "start"))
    # down projection
    dx0 = 795
    o.append(R(dx0, cy - bh / 2, 165, bh, "c-mint", 10))
    o.append(T(dx0 + 82, cy - 6, "down_proj", "svg-mono", 15, weight=600))
    o.append(T(dx0 + 82, cy + 16, "(14336, 4096)", "svg-mono", 12))
    o.append(A(mx + 30, my, dx0 - 4, cy, "s-arr"))
    # output
    o.append(R(990, cy - 32, 90, 64, "c-sky", 10))
    o.append(T(1035, cy - 4, "out", "svg-mono", 16, weight=600))
    o.append(T(1035, cy + 18, "(T, 4096)", "svg-mono", 12))
    o.append(A(dx0 + 165, cy, 986, cy, "s-arr"))
    # annotations
    o.append(T(325, 52, "3 matmuls (mint): 58.7 M weights", "t-mint svg-text", 13, weight=600))
    o.append(T(325, 70, "and 117 M FLOPs per token each", "t-mint svg-text", 13, weight=600))
    o.append(T(760, 52, "SiLU and ⊗ (peach): memory-bound,", "t-peach svg-text", 13, weight=600))
    o.append(T(760, 70, "fused into one kernel in engines", "t-peach svg-text", 13, weight=600))
    o.append(T(W / 2, H - 38, "out = ( SiLU(x W_gate) ⊗ (x W_up) ) W_down", "svg-mono", 15, weight=600))
    o.append(T(W / 2, H - 14, "Llama 3 8B: 3 matmuls, no biases, 176 M weights per layer (81% of the layer)", "svg-soft", 13))
    o.append("</svg>")
    return "".join(o)


PAGE = open("tools/notes/note03_body.html").read()
PAGE = (PAGE.replace("{{FIG_NETWORK}}", fig_network()).replace("{{FIG_LAYER}}", fig_layer())
        .replace("{{FIG_ACTS}}", fig_acts()).replace("{{FIG_SWIGLU}}", fig_swiglu()))
import sys; sys.path.insert(0, "tools/notes")
from highlight import highlight
PAGE = highlight(PAGE)
open("inference/03-neural-network-forward-pass.html", "w").write(PAGE)
print("built inference/03-neural-network-forward-pass.html")

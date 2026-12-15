"""Builds inference/05-training-vs-inference.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
Usage (from the repo root): python3 tools/notes/note05.py"""

def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'

def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'

def MARKER(mid):
    return (f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="currentColor" class="svg-faint"/></marker></defs>')

def ARROW(d, mid, extra=""):
    return f'<path d="{d}" class="a-line" stroke-width="1.8" marker-end="url(#{mid})" {extra}/>'

# ---------------------------------------------------------------- figure 1: the two loops
def fig_loops():
    W, H = 1100, 430
    bw, bh = 200, 72
    m = "arr1"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Training loop: forward, loss, backward, optimizer update. Inference loop: forward with frozen weights, sample, append token.">', MARKER(m)]

    def box(x, y, cls, title, sub):
        o.append(R(x, y, bw, bh, cls, 10))
        o.append(T(x + bw / 2, y + 30, title, "svg-text", 15, weight=600))
        o.append(T(x + bw / 2, y + 52, sub, "svg-soft", 12.5))

    # training panel
    o.append(T(280, 30, "Training: learn the weights", "svg-text", 17, weight=600))
    o.append(T(150, 70, "batch of sequences + the true next tokens", "svg-soft", 12.5))
    o.append(ARROW("M150 78 V106", m))
    box(50, 110, "c-sky", "1 · Forward pass", "predictions · 2P per token")
    box(310, 110, "c-butter", "2 · Loss", "compare with true next token")
    box(310, 270, "c-peach", "3 · Backward pass", "chain rule → gradients · 4P")
    box(50, 270, "c-mint", "4 · Optimizer update", "Adam: W ← W − lr · step")
    o.append(ARROW("M250 146 H306", m))
    o.append(ARROW("M410 182 V266", m))
    o.append(ARROW("M310 306 H254", m))
    o.append(ARROW("M150 270 V186", m))
    o.append(T(280, 220, "repeat over 15T+ tokens", "svg-text", 13.5, weight=600))
    o.append(T(280, 241, "weights change every step", "svg-soft", 12.5))
    o.append(T(280, 378, "In memory: weights, gradients, optimizer state, saved activations", "svg-soft", 13))
    o.append(T(280, 400, "Goal: lower loss. Runs for weeks, then stops.", "svg-faint", 13))

    o.append(f'<line x1="550" y1="16" x2="550" y2="414" class="a-grid" stroke-width="1.5"/>')

    # inference panel
    o.append(T(820, 30, "Inference: use the weights", "svg-text", 17, weight=600))
    o.append(T(690, 70, "prompt (prefill: all tokens at once)", "svg-soft", 12.5))
    o.append(ARROW("M690 78 V106", m))
    o.append(T(950, 70, "stream the token to the user", "svg-soft", 12.5))
    o.append(ARROW("M950 110 V82", m))
    box(590, 110, "c-sky", "1 · Forward pass", "frozen weights · 2P per token")
    box(850, 110, "c-butter", "2 · Softmax + sample", "pick the next token")
    box(850, 270, "c-mint", "3 · Append the token", "KV cache grows by one")
    o.append(ARROW("M790 146 H846", m))
    o.append(ARROW("M950 182 V266", m))
    o.append(ARROW("M850 306 H690 V186", m))
    o.append(T(820, 220, "loop until an end token", "svg-text", 13.5, weight=600))
    o.append(T(820, 241, "one new token per step", "svg-soft", 12.5))
    o.append(T(820, 378, "In memory: weights + KV cache. No loss, no gradients, no optimizer.", "svg-soft", 13))
    o.append(T(820, 400, "Goal: fast, cheap tokens. Runs 24/7 while users ask.", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 2: compute per token
def fig_compute():
    W, H = 1100, 300
    u, gap, x0 = 150, 4, 250
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Training costs 6P FLOPs per token: 2P forward plus 4P backward. Inference costs 2P per token plus attention.">']
    # row 1: training
    y1, h = 24, 64
    o.append(T(225, y1 + 28, "Training", "svg-text", 16, "end", 600))
    o.append(T(225, y1 + 48, "per token", "svg-soft", 13, "end"))
    segs = [("c-sky", "Forward", "2P"), ("c-peach", "Backward", "input grads · 2P"), ("c-peach", "Backward", "weight grads · 2P")]
    for i, (c, a, b) in enumerate(segs):
        x = x0 + i * (u + gap)
        o.append(R(x, y1, u, h, c, 8))
        o.append(T(x + u / 2, y1 + 27, a, "svg-text", 14, weight=600))
        o.append(T(x + u / 2, y1 + 47, b, "svg-soft", 13))
    bx0, bx1 = x0 + u + gap, x0 + 3 * u + 2 * gap
    o.append(f'<path d="M{bx0} {y1 + h + 10} v8 H{bx1} v-8" class="a-line l-peach" stroke-width="1.6"/>')
    o.append(T((bx0 + bx1) / 2, y1 + h + 38, "backward ≈ 2 × forward: each matmul runs twice more", "t-peach svg-text", 13, weight=600))
    o.append(T(730, y1 + 28, "= 6P FLOPs", "t-peach svg-text", 22, "start", 700))
    o.append(T(730, y1 + 50, "≈ 48 GFLOPs for Llama 3 8B", "svg-soft", 13, "start"))
    # row 2: inference
    y2 = 148
    o.append(T(225, y2 + 28, "Inference", "svg-text", 16, "end", 600))
    o.append(T(225, y2 + 48, "per generated token", "svg-soft", 13, "end"))
    o.append(R(x0, y2, u, h, "c-sky", 8))
    o.append(T(x0 + u / 2, y2 + 27, "Forward", "svg-text", 14, weight=600))
    o.append(T(x0 + u / 2, y2 + 47, "2P", "svg-soft", 13))
    o.append(R(x0 + u + gap, y2, 90, h, "c-cell", 8, 'stroke-dasharray="5 4"'))
    o.append(T(x0 + u + gap + 45, y2 + 27, "+ attention", "svg-soft", 12.5))
    o.append(T(x0 + u + gap + 45, y2 + 46, "grows with L", "svg-faint", 12))
    o.append(T(730, y2 + 28, "= 2P + attention", "t-sky svg-text", 22, "start", 700))
    o.append(T(730, y2 + 50, "≈ 16 GFLOPs + 0.5 (1k context) to 4.3 (8k)", "svg-soft", 13, "start"))
    # bottom line
    o.append(f'<line x1="40" y1="240" x2="1060" y2="240" class="a-grid"/>')
    o.append(T(W / 2, 266, "One full training run ≈ 6 × 8.03 B × 15 T ≈ 7.2 × 10²³ FLOPs = the forward passes for 3 × 15 T = 45 T tokens", "svg-text", 14, weight=600))
    o.append(T(W / 2, 288, "P = parameters. Attention is left out of the training estimate, as Kaplan et al. do.", "svg-faint", 12.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 3: memory per parameter
def fig_memory():
    W, H = 1100, 420
    x0, k, bh = 240, 40, 50   # 40 px per byte
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Bytes per parameter: training with mixed-precision Adam needs 16, BF16 inference 2, INT8 1, INT4 0.5">']
    o.append(T(x0, 30, "Bytes per parameter (and the total for Llama 3 8B, 8.03 B parameters)", "svg-text", 15, "start", 600))
    rows = [
        (60, "Training", "mixed-precision Adam", "128.5 GB",
         [("c-sky", "weights", "BF16 · 2"), ("c-peach", "grads", "BF16 · 2"), ("c-butter", "master", "FP32 · 4"), ("c-mint", "Adam m", "FP32 · 4"), ("c-mint", "Adam v", "FP32 · 4")]),
        (140, "Inference", "BF16 weights", "16.1 GB", [("c-sky", "weights", "2")]),
        (220, "Inference", "INT8 weights", "8.0 GB", [("c-sky", "", "")]),
        (300, "Inference", "INT4 weights", "4.0 GB", [("c-sky", "", "")]),
    ]
    sizes = [[2, 2, 4, 4, 4], [2], [1], [0.5]]
    for (y, a, b, gb, segs), sz in zip(rows, sizes):
        o.append(T(x0 - 18, y + 16, a, "svg-text", 15, "end", 600))
        o.append(T(x0 - 18, y + 33, b, "svg-soft", 12.5, "end"))
        o.append(T(x0 - 18, y + 50, gb, "svg-mono", 13, "end", 600))
        x = x0
        for (c, l1, l2), s in zip(segs, sz):
            w = s * k
            o.append(R(x, y, w - 2, bh, c, 5))
            if l1:
                o.append(T(x + w / 2 - 1, y + 21, l1, "svg-text", 13, weight=600))
                o.append(T(x + w / 2 - 1, y + 38, l2, "svg-mono", 12))
            x += w
        end = x
        if a == "Training":
            o.append(R(end + 12, y, 150, bh, "c-cell", 5, 'stroke-dasharray="5 4"'))
            o.append(T(end + 87, y + 21, "+ saved activations", "svg-soft", 12.5))
            o.append(T(end + 87, y + 38, "grow with batch × length", "svg-faint", 12))
        elif b == "BF16 weights":
            o.append(R(end + 12, y, 196, bh, "c-cell", 5, 'stroke-dasharray="5 4"'))
            o.append(T(end + 110, y + 21, "+ KV cache", "svg-soft", 12.5))
            o.append(T(end + 110, y + 38, "128 KiB per token in BF16", "svg-faint", 12))
            o.append(T(end + 230, y + 30, "8× smaller than training", "t-mint svg-text", 13.5, "start", 600))
        else:
            o.append(T(end + 14, y + 23, f"{sz[0]:g} B", "svg-mono", 13, "start", 600))
            o.append(T(end + 14, y + 40, "+ a little for scales, + KV cache", "svg-faint", 12, "start"))
    # axis
    ya = 372
    o.append(f'<line x1="{x0}" y1="{ya}" x2="{x0 + 16 * k}" y2="{ya}" class="a-line"/>')
    for b in range(0, 17, 2):
        xx = x0 + b * k
        o.append(f'<line x1="{xx}" y1="{ya}" x2="{xx}" y2="{ya + 6}" class="a-line"/>')
        o.append(T(xx, ya + 24, str(b), "svg-soft", 13))
    o.append(T(x0 + 16 * k + 16, ya + 24, "bytes per parameter", "svg-faint", 13, "start"))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 4: the shape of the work
def fig_shape():
    W, H = 1100, 432
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Training processes full sequences in parallel; decode computes one new token per request per step">']
    # left: training batch
    s, g = 28, 5
    x0, y0, B, Tn = 120, 100, 4, 12
    o.append(T(290, 32, "Training step: full sequences in parallel", "svg-text", 16, weight=600))
    o.append(T(290, 56, "every position predicts its next token at once (teacher forcing)", "svg-soft", 13))
    for i in range(B):
        o.append(T(x0 - 12, y0 + i * (s + g) + s / 2 + 5, f"seq {i + 1}", "svg-soft", 13, "end"))
        for j in range(Tn):
            o.append(R(x0 + j * (s + g), y0 + i * (s + g), s, s, "c-sky", 4))
    gw = Tn * (s + g) - g
    gh = B * (s + g) - g
    o.append(f'<path d="M{x0} {y0 + gh + 12} h{gw}" class="a-line"/>')
    o.append(T(x0 + gw / 2, y0 + gh + 32, "position in the sequence →", "svg-faint", 12))
    o.append(T(290, 292, "4 × 12 = 48 tokens in one forward + backward", "svg-text", 14, weight=600))
    o.append(T(290, 316, "Same shapes every step, known in advance", "svg-soft", 13))
    o.append(T(290, 338, "Many tokens per weight read", "svg-soft", 13))
    o.append(R(190, 358, 200, 34, "c-mint", 17))
    o.append(T(290, 380, "compute-bound", "t-mint svg-text", 14, weight=600))

    o.append(f'<line x1="550" y1="16" x2="550" y2="416" class="a-grid" stroke-width="1.5"/>')

    # right: decode
    s2, g2 = 24, 4
    x1, y1 = 650, 100
    o.append(T(825, 32, "Decode step: one new token per request", "svg-text", 16, weight=600))
    o.append(T(825, 56, "history is read from the KV cache, not recomputed", "svg-soft", 13))
    reqs = [(5, 6), (9, 1), (2, 10), (6, 3)]   # (prompt tokens, generated so far)
    for i, (p, gen) in enumerate(reqs):
        y = y1 + i * (s + g)
        o.append(T(x1 - 12, y + s2 / 2 + 5, f"req {i + 1}", "svg-soft", 13, "end"))
        for j in range(p + gen + 1):
            c = "c-butter" if j < p else ("c-cell" if j < p + gen else "c-mint")
            o.append(R(x1 + j * (s2 + g2), y, s2, s2, c, 4))
    # legend
    ly = 244
    for lx, c, lab in [(600, "c-butter", "prompt (cached)"), (752, "c-cell", "generated (cached)"), (924, "c-mint", "computed now")]:
        o.append(R(lx, ly - 13, 16, 16, c, 3))
        o.append(T(lx + 24, ly, lab, "svg-soft", 12.5, "start"))
    o.append(T(825, 292, "4 requests → only 4 new tokens this step", "svg-text", 14, weight=600))
    o.append(T(825, 316, "Ragged lengths; requests arrive and finish at random", "svg-soft", 13))
    o.append(T(825, 338, "All weights + every KV cache read for 4 tokens", "svg-soft", 13))
    o.append(R(725, 358, 200, 34, "c-peach", 17))
    o.append(T(825, 380, "memory-bound", "t-peach svg-text", 14, weight=600))
    o.append("</svg>")
    return "".join(o)

PAGE = open("tools/notes/note05_body.html").read()
PAGE = (PAGE.replace("{{FIG_LOOPS}}", fig_loops()).replace("{{FIG_COMPUTE}}", fig_compute())
        .replace("{{FIG_MEMORY}}", fig_memory()).replace("{{FIG_SHAPE}}", fig_shape()))
import sys; sys.path.insert(0, "tools/notes")
from highlight import highlight
PAGE = highlight(PAGE)
open("inference/05-training-vs-inference.html", "w").write(PAGE)
print("built inference/05-training-vs-inference.html")

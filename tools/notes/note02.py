"""Builds inference/02-tensors-shapes-broadcasting.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
Usage (from the repo root): python3 tools/notes/note02.py"""

def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'

def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'

def grid(x, y, rows, cols, s, cls_fn, gap=3, extra_fn=None):
    out = []
    for i in range(rows):
        for j in range(cols):
            ex = extra_fn(i, j) if extra_fn else ""
            out.append(R(x + j * (s + gap), y + i * (s + gap), s, s, cls_fn(i, j), rx=3, extra=ex))
    return "".join(out)

def nums(x, y, rows, cols, s, gap, val_fn, size=13, cls="svg-mono"):
    out = []
    for i in range(rows):
        for j in range(cols):
            out.append(T(x + j * (s + gap) + s / 2, y + i * (s + gap) + s / 2 + 4.5, val_fn(i, j), cls, size))
    return "".join(out)

ARROW_DEFS = ('<defs><marker id="{id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
              '<path d="M0,0 L10,5 L0,10 z" class="svg-faint"/></marker></defs>')

def arrow(x1, y1, x2, y2, mid, cls="a-line", width=1.6):
    return f'<path d="M{x1:.1f} {y1:.1f} L{x2:.1f} {y2:.1f}" class="{cls}" stroke-width="{width}" marker-end="url(#{mid})"/>'

GHOST = 'opacity="0.38" stroke-dasharray="4 3"'

# ---------------------------------------------------------------- figure 1: axes of an LLM tensor
def fig_axes():
    W, H = 1100, 400
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="An activation tensor of shape (B, T, d) drawn as a stack of matrices, and the same data split into heads with shape (B, H, T, hd)">']
    o.append(ARROW_DEFS.format(id="ax-arr"))
    # left: (B, T, d) as 3 stacked slabs, back to front
    s, g = 20, 3
    rows, cols = 5, 12
    gw, gh = cols * (s + g) - g, rows * (s + g) - g
    x0, y0 = 120, 120
    off = 26
    for b in range(2, -1, -1):
        bx, by = x0 + b * off, y0 - b * off
        front = b == 0
        o.append(grid(bx, by, rows, cols, s, (lambda i, j, f=front: ("c-sky" if i == 2 else "c-cell") if f else "c-cell"), g))
        o.append(T(x0 + gw + 2 * off + 28, by + 14, f"request {b}" + (" (front)" if b == 0 else ""), "svg-faint", 12, "start"))
    # axis annotations on the front slab
    o.append(f'<path d="M{x0} {y0 + gh + 14} h{gw}" class="a-line l-mint" stroke-width="2"/>')
    o.append(T(x0 + gw / 2, y0 + gh + 36, "axis 2 = axis −1: features (d = 4,096)", "t-mint svg-text", 13, weight=600))
    o.append(f'<path d="M{x0 - 14} {y0} v{gh}" class="a-line l-sky" stroke-width="2"/>')
    o.append(T(x0 - 22, y0 + gh / 2 - 6, "axis 1 = −2", "t-sky svg-text", 13, "end", 600))
    o.append(T(x0 - 22, y0 + gh / 2 + 12, "tokens (T)", "t-sky svg-text", 13, "end", 600))
    o.append(f'<path d="M{x0 + gw + 18} {y0 + gh} l{2 * off} {-2 * off}" class="a-line l-peach" stroke-width="2"/>')
    o.append(T(x0 + gw + 2 * off + 28, y0 + gh - 2 * off + 14, "axis 0 = −3", "t-peach svg-text", 13, "start", 600))
    o.append(T(x0 + gw + 2 * off + 28, y0 + gh - 2 * off + 32, "batch (B)", "t-peach svg-text", 13, "start", 600))
    o.append(T(x0 + gw / 2 + off, 38, "Activations between layers: (B, T, d)", "svg-text", 16, weight=600))
    o.append(T(x0 + gw / 2 + off, 296, "Highlighted row: one token = X[0, 2, :], shape (4096,)", "svg-soft", 13))
    # divider
    o.append('<line x1="590" y1="24" x2="590" y2="340" class="a-grid" stroke-width="1.5"/>')
    # right: one request split into heads (B, H, T, hd)
    hs, hg = 20, 3
    hcols = 3
    hw = hcols * (hs + hg) - hg
    rx0, ry0 = 640, 120
    heads = ["c-sky", "c-mint", "c-butter", "c-peach"]
    names = ["head 0", "head 1", "head 2", "head 31"]
    for k in range(4):
        hx = rx0 + k * (hw + 40) + (28 if k == 3 else 0)
        o.append(grid(hx, ry0, rows, hcols, hs, lambda i, j, c=heads[k]: c, hg))
        o.append(T(hx + hw / 2, ry0 - 12, names[k], "svg-soft", 12))
    o.append(T(rx0 + 3 * (hw + 40) + 6, ry0 + gh / 2 + 5, "…", "svg-soft", 20, weight=600))
    o.append(f'<path d="M{rx0} {ry0 + gh + 14} h{hw}" class="a-line l-mint" stroke-width="2"/>')
    o.append(T(rx0 + hw / 2, ry0 + gh + 36, "hd = 128", "t-mint svg-text", 13, weight=600))
    rmid = rx0 + (4 * (hw + 40) + 28 - 40) / 2
    o.append(T(rmid, 38, "Inside attention: (B, H, T, hd)", "svg-text", 16, weight=600))
    o.append(T(rmid, 62, "per request: H heads, each a (T, hd) matrix", "svg-soft", 13))
    o.append(T(rmid, 296, "Llama 3 8B: H = 32, hd = 4,096 ÷ 32 = 128", "svg-soft", 13))
    o.append(T(W / 2, 372, "Read shapes right to left: the last axis is the features, the one before is the tokens. Axis 0 is always the batch.", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 2: broadcasting stretch
def fig_broadcast():
    W, H = 1100, 620
    s, g = 40, 6
    gw = 4 * (s + g) - g
    gh = 3 * (s + g) - g
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Three broadcasting patterns: a row stretched down, a column stretched across, and a column plus a row stretched into a grid">']
    A = [[r * 4 + c for c in range(4)] for r in range(3)]
    b = [10, 20, 30, 40]
    col = [100, 200, 300]
    col2 = [1, 2, 3]
    xA, xB, xC, xR = 200, 440, 680, 925
    rows_y = [0, 190, 380]
    titles = [("Row", "(3, 4) + (4,)"), ("Column", "(3, 4) + (3, 1)"), ("Both", "(3, 1) + (4,)")]
    align = [(["3", "4"], ["", "4"], ["3", "4"]), (["3", "4"], ["3", "1"], ["3", "4"]), (["3", "1"], ["", "4"], ["3", "4"])]
    for p, y in enumerate(rows_y):
        cy = y + 30
        # pattern title
        o.append(T(30, cy + gh / 2 - 8, titles[p][0], "svg-text", 17, "start", 600))
        o.append(T(30, cy + gh / 2 + 14, titles[p][1], "svg-mono", 13, "start"))
        if p == 0:
            o.append(grid(xA, cy, 3, 4, s, lambda i, j: "c-cell", g))
            o.append(nums(xA, cy, 3, 4, s, g, lambda i, j: str(A[i][j])))
            o.append(grid(xB, cy, 1, 4, s, lambda i, j: "c-sky", g))
            o.append(grid(xB, cy + s + g, 2, 4, s, lambda i, j: "c-sky", g, lambda i, j: GHOST))
            o.append(nums(xB, cy, 1, 4, s, g, lambda i, j: str(b[j])))
            o.append(nums(xB, cy + s + g, 2, 4, s, g, lambda i, j: str(b[j]), cls="svg-faint"))
            o.append(grid(xC, cy, 3, 4, s, lambda i, j: "c-mint", g))
            o.append(nums(xC, cy, 3, 4, s, g, lambda i, j: str(A[i][j] + b[j])))
            o.append(T(xB + gw / 2, cy + gh + 24, "1 real row, copied down (ghosts)", "svg-soft", 13))
            o.append(T(xA + gw / 2, cy + gh + 24, "A", "svg-soft", 13))
        elif p == 1:
            o.append(grid(xA, cy, 3, 4, s, lambda i, j: "c-cell", g))
            o.append(nums(xA, cy, 3, 4, s, g, lambda i, j: str(A[i][j])))
            o.append(grid(xB, cy, 3, 1, s, lambda i, j: "c-butter", g))
            o.append(grid(xB + s + g, cy, 3, 3, s, lambda i, j: "c-butter", g, lambda i, j: GHOST))
            o.append(nums(xB, cy, 3, 1, s, g, lambda i, j: str(col[i])))
            o.append(nums(xB + s + g, cy, 3, 3, s, g, lambda i, j: str(col[i]), cls="svg-faint"))
            o.append(grid(xC, cy, 3, 4, s, lambda i, j: "c-mint", g))
            o.append(nums(xC, cy, 3, 4, s, g, lambda i, j: str(A[i][j] + col[i])))
            o.append(T(xB + gw / 2, cy + gh + 24, "1 real column, copied across", "svg-soft", 13))
            o.append(T(xA + gw / 2, cy + gh + 24, "A", "svg-soft", 13))
        else:
            o.append(grid(xA, cy, 3, 1, s, lambda i, j: "c-butter", g))
            o.append(grid(xA + s + g, cy, 3, 3, s, lambda i, j: "c-butter", g, lambda i, j: GHOST))
            o.append(nums(xA, cy, 3, 1, s, g, lambda i, j: str(col2[i])))
            o.append(nums(xA + s + g, cy, 3, 3, s, g, lambda i, j: str(col2[i]), cls="svg-faint"))
            o.append(grid(xB, cy, 1, 4, s, lambda i, j: "c-sky", g))
            o.append(grid(xB, cy + s + g, 2, 4, s, lambda i, j: "c-sky", g, lambda i, j: GHOST))
            o.append(nums(xB, cy, 1, 4, s, g, lambda i, j: str(b[j])))
            o.append(nums(xB, cy + s + g, 2, 4, s, g, lambda i, j: str(b[j]), cls="svg-faint"))
            o.append(grid(xC, cy, 3, 4, s, lambda i, j: "c-mint", g))
            o.append(nums(xC, cy, 3, 4, s, g, lambda i, j: str(col2[i] + b[j])))
            o.append(T(xA + gw / 2, cy + gh + 24, "column copied across", "svg-soft", 13))
            o.append(T(xB + gw / 2, cy + gh + 24, "row copied down", "svg-soft", 13))
        o.append(T(xC + gw / 2, cy + gh + 24, "result (3, 4)", "svg-soft", 13))
        o.append(T((xA + gw + xB) / 2, cy + gh / 2 + 8, "+", "svg-soft", 24, weight=600))
        o.append(T((xB + gw + xC) / 2, cy + gh / 2 + 8, "=", "svg-soft", 24, weight=600))
        # alignment table, right-justified
        a1, a2, a3 = align[p]
        cw = 38
        o.append(T(xR, cy + 14, "line up from the right", "svg-faint", 12, "start"))
        for r, (lab, vals) in enumerate([("", a1), ("", a2), ("→", a3)]):
            yy = cy + 42 + r * 26
            for k, v in enumerate(vals):
                xx = xR + 30 + k * cw
                if v == "":
                    o.append(T(xx, yy, "·", "svg-faint", 14))
                else:
                    stretched = (r < 2 and v == "1") or (r < 2 and v == "" )
                    cls = "t-peach svg-mono" if v == "1" and r < 2 else "svg-mono"
                    o.append(T(xx, yy, v, cls, 15, weight=600 if r == 2 else 400))
            if lab:
                o.append(T(xR + 6, yy, lab, "svg-soft", 14))
        o.append(f'<path d="M{xR + 14} {cy + 75} h{2 * cw + 30}" class="a-line" stroke-width="1"/>')
        o.append(T(xR, cy + 124, "missing or 1 → stretched", "t-peach svg-text", 12, "start"))
    o.append(T(W / 2, H - 14, "Ghosted cells are never stored. NumPy and PyTorch read the same numbers again (stride 0).", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 3: reductions
def fig_reduce():
    W, H = 1100, 420
    s, g = 46, 6
    A = [[1, 2, 3], [4, 5, 6]]
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Summing over axis 0 collapses the rows; summing over axis -1 collapses the columns; argmax over the vocabulary axis picks one token per request">']
    o.append(ARROW_DEFS.format(id="rd-arr"))
    gw, gh = 3 * (s + g) - g, 2 * (s + g) - g
    # panel 1: axis 0
    x1, y1 = 70, 80
    o.append(T(x1 + gw / 2, 36, "A.sum(axis=0)", "svg-mono", 15, weight=600))
    o.append(grid(x1, y1, 2, 3, s, lambda i, j: "c-cell", g))
    o.append(nums(x1, y1, 2, 3, s, g, lambda i, j: str(A[i][j]), 15))
    for j in range(3):
        cx = x1 + j * (s + g) + s / 2
        o.append(arrow(cx, y1 + gh + 8, cx, y1 + gh + 54, "rd-arr", "a-line l-sky", 2))
    ry = y1 + gh + 64
    o.append(grid(x1, ry, 1, 3, s, lambda i, j: "c-sky", g))
    o.append(nums(x1, ry, 1, 3, s, g, lambda i, j: str(A[0][j] + A[1][j]), 15))
    o.append(T(x1 + gw / 2, ry + s + 30, "(2, 3) → (3,)", "t-sky svg-mono", 15, weight=600))
    o.append(T(x1 + gw / 2, ry + s + 52, "the 2 rows are gone", "svg-soft", 13))
    # panel 2: axis -1
    x2, y2 = 390, 80
    o.append(T(x2 + gw / 2 + 60, 36, "A.sum(axis=-1)", "svg-mono", 15, weight=600))
    o.append(grid(x2, y2, 2, 3, s, lambda i, j: "c-cell", g))
    o.append(nums(x2, y2, 2, 3, s, g, lambda i, j: str(A[i][j]), 15))
    for i in range(2):
        cy = y2 + i * (s + g) + s / 2
        o.append(arrow(x2 + gw + 8, cy, x2 + gw + 56, cy, "rd-arr", "a-line l-mint", 2))
    rx = x2 + gw + 66
    o.append(grid(rx, y2, 2, 1, s, lambda i, j: "c-mint", g))
    o.append(nums(rx, y2, 2, 1, s, g, lambda i, j: str(sum(A[i])), 15))
    o.append(T(x2 + gw / 2 + 60, y2 + gh + 50, "(2, 3) → (2,)", "t-mint svg-mono", 15, weight=600))
    o.append(T(x2 + gw / 2 + 60, y2 + gh + 74, "keepdims=True → (2, 1)", "t-mint svg-mono", 14))
    o.append(T(x2 + gw / 2 + 60, y2 + gh + 98, "the 3 columns are gone", "svg-soft", 13))
    o.append(T(x2 + gw / 2 + 60, y2 + gh + 120, "(keepdims leaves a 1 in their place)", "svg-soft", 13))
    o.append('<line x1="690" y1="24" x2="690" y2="350" class="a-grid" stroke-width="1.5"/>')
    # panel 3: argmax over vocab
    x3, y3 = 745, 80
    bs, bg = 14, 3
    V = 16
    peaks = [5, 13, 9, 2]
    o.append(T(x3 + 155, 36, "logits.argmax(axis=-1)", "svg-mono", 15, weight=600))
    for r in range(4):
        yy = y3 + r * 34
        o.append(T(x3 - 10, yy + 11, f"req {r}", "svg-faint", 12, "end"))
        for v in range(V):
            cls = "c-peach" if v == peaks[r] else "c-cell"
            o.append(R(x3 + v * (bs + bg), yy, bs, bs + 2, cls, 2))
        o.append(arrow(x3 + V * (bs + bg) + 6, yy + 8, x3 + V * (bs + bg) + 40, yy + 8, "rd-arr", "a-line", 1.6))
        o.append(R(x3 + V * (bs + bg) + 48, yy - 4, 26, 24, "c-peach", 4))
        o.append(T(x3 + V * (bs + bg) + 61, yy + 13, "id", "svg-mono", 12))
    o.append(f'<path d="M{x3} {y3 + 4 * 34 + 2} h{V * (bs + bg) - bg}" class="a-line" stroke-width="1"/>')
    o.append(T(x3 + (V * (bs + bg)) / 2, y3 + 4 * 34 + 22, "vocabulary axis: 128,256 scores per request", "svg-soft", 13))
    o.append(T(x3 + 155, y3 + 4 * 34 + 58, "(B, V) → (B,)", "t-peach svg-mono", 15, weight=600))
    o.append(T(x3 + 155, y3 + 4 * 34 + 82, "one next token per request:", "svg-soft", 13))
    o.append(T(x3 + 155, y3 + 4 * 34 + 102, "greedy decoding", "svg-soft", 13))
    o.append(T(W / 2, H - 22, "The axis you name is the axis that disappears. In a served batch, never name axis 0: that would mix different users' numbers.", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 4: the head split
def fig_heads():
    W, H = 1100, 600
    s, g = 30, 4
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Splitting into heads: reshape (B,T,d) to (B,T,H,hd), then transpose to (B,H,T,hd). Reshaping straight to (B,H,T,hd) mixes tokens.">']
    o.append(ARROW_DEFS.format(id="hd-arr"))
    Tn, d, Hn, hd = 3, 8, 2, 4
    val = lambda t, f: t * d + f
    hc = lambda f: "c-sky" if f < hd else "c-mint"
    # stage 1: (B, T, d)
    x1, y1 = 40, 110
    o.append(T(x1 + (d * (s + g) - g) / 2, 44, "X: (B, T, d) = (1, 3, 8)", "svg-mono", 14, weight=600))
    o.append(T(x1 + (d * (s + g) - g) / 2, 66, "one row per token", "svg-soft", 13))
    o.append(grid(x1, y1, Tn, d, s, lambda i, j: hc(j), g))
    o.append(nums(x1, y1, Tn, d, s, g, lambda i, j: str(val(i, j)), 12))
    for t in range(Tn):
        o.append(T(x1 - 8, y1 + t * (s + g) + s / 2 + 4, f"t{t}", "svg-faint", 12, "end"))
    w1 = d * (s + g) - g
    o.append(T(x1 + (hd * (s + g) - g) / 2, y1 + Tn * (s + g) + 18, "head 0 part", "t-sky svg-text", 12))
    o.append(T(x1 + hd * (s + g) + (hd * (s + g) - g) / 2, y1 + Tn * (s + g) + 18, "head 1 part", "t-mint svg-text", 12))
    # arrow 1
    a1x = x1 + w1 + 14
    o.append(arrow(a1x, y1 + 50, a1x + 70, y1 + 50, "hd-arr", "a-line", 1.8))
    o.append(T(a1x + 35, y1 + 36, "reshape", "svg-text", 13, weight=600))
    o.append(T(a1x + 35, y1 + 74, "no copy", "svg-faint", 12))
    # stage 2: (B, T, H, hd): rows of tokens with the two head groups separated
    x2 = a1x + 86
    gap_h = 16
    w2 = 2 * (hd * (s + g) - g) + gap_h
    o.append(T(x2 + w2 / 2, 44, "(B, T, H, hd) = (1, 3, 2, 4)", "svg-mono", 14, weight=600))
    o.append(T(x2 + w2 / 2, 66, "same numbers, same order", "svg-soft", 13))
    for hh in range(Hn):
        gx = x2 + hh * (hd * (s + g) - g + gap_h)
        o.append(grid(gx, y1, Tn, hd, s, lambda i, j, hh=hh: hc(hh * hd + j), g))
        o.append(nums(gx, y1, Tn, hd, s, g, lambda i, j, hh=hh: str(val(i, hh * hd + j)), 12))
    o.append(T(x2 + w2 / 2, y1 + Tn * (s + g) + 40, "Both steps are views: no bytes move.", "svg-soft", 13))
    o.append(T(x2 + w2 / 2, y1 + Tn * (s + g) + 60, "After the transpose, Q is no longer", "svg-soft", 13))
    o.append(T(x2 + w2 / 2, y1 + Tn * (s + g) + 80, "contiguous in memory (section 07).", "svg-soft", 13))
    # arrow 2
    a2x = x2 + w2 + 14
    o.append(arrow(a2x + 4, y1 + 50, a2x + 84, y1 + 50, "hd-arr", "a-line", 1.8))
    o.append(T(a2x + 44, y1 + 36, "transpose", "svg-text", 13, weight=600))
    o.append(T(a2x + 44, y1 + 74, "(0, 2, 1, 3)", "svg-mono", 12))
    o.append(T(a2x + 44, y1 + 92, "swaps T and H", "svg-faint", 12))
    # stage 3: (B, H, T, hd): two stacked (T, hd) matrices
    x3 = a2x + 108
    w3 = hd * (s + g) - g
    o.append(T(x3 + w3 / 2 + 30, 44, "Q: (B, H, T, hd) = (1, 2, 3, 4)", "svg-mono", 14, weight=600))
    o.append(T(x3 + w3 / 2 + 30, 66, "one (T, hd) matrix per head", "svg-soft", 13))
    for hh in range(Hn):
        gy = y1 + hh * (Tn * (s + g) + 34)
        o.append(grid(x3, gy, Tn, hd, s, lambda i, j, hh=hh: hc(hh * hd + j), g))
        o.append(nums(x3, gy, Tn, hd, s, g, lambda i, j, hh=hh: str(val(i, hh * hd + j)), 12))
        o.append(T(x3 + w3 + 12, gy + Tn * (s + g) / 2, f"head {hh}", "t-sky svg-text" if hh == 0 else "t-mint svg-text", 13, "start", 600))
        o.append(T(x3 + w3 + 12, gy + Tn * (s + g) / 2 + 18, "t0, t1, t2", "svg-faint", 12, "start"))
    # wrong path
    wy = 410
    o.append('<line x1="30" y1="385" x2="1070" y2="385" class="a-grid" stroke-width="1.5"/>')
    o.append(T(40, wy + 6, "Wrong: X.reshape(B, H, T, hd) in one step", "t-peach svg-text", 15, "start", 600))
    o.append(T(40, wy + 30, "Shape is right, numbers are wrong. \"Head 0\" becomes", "svg-soft", 13, "start"))
    o.append(T(40, wy + 50, "token 0 whole, then half of token 1. No error is raised.", "svg-soft", 13, "start"))
    o.append(T(40, wy + 82, "Fix: reshape to (B, T, H, hd) first, then transpose.", "svg-text", 13, "start", 600))
    o.append(T(40, wy + 102, "Merge back: transpose, then reshape to (B, T, d).", "svg-text", 13, "start", 600))
    wx = 520
    o.append(grid(wx, wy - 14, Tn, hd, s, lambda i, j: "c-peach", g))
    o.append(nums(wx, wy - 14, Tn, hd, s, g, lambda i, j: str(i * hd + j), 12))
    o.append(T(wx + w3 + 14, wy - 14 + s / 2 + 4, "t0, head 0 part", "svg-soft", 12, "start"))
    o.append(T(wx + w3 + 14, wy - 14 + (s + g) + s / 2 + 4, "t0, head 1 part", "t-peach svg-text", 12, "start", 600))
    o.append(T(wx + w3 + 14, wy - 14 + 2 * (s + g) + s / 2 + 4, "t1, head 0 part", "t-peach svg-text", 12, "start", 600))
    o.append(T(wx + w3 / 2, wy - 14 + Tn * (s + g) + 18, "\"head 0\" after the wrong reshape", "svg-soft", 12))
    o.append(T(W / 2, H - 14, "Numbers are the element positions in memory, so you can follow each one through both steps.", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 5: KV cache growth
def fig_kvcache():
    W, H = 1100, 470
    s, g = 30, 4
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Growing a KV cache by concatenation copies every old token each step; a preallocated buffer writes only the new token">']
    o.append(ARROW_DEFS.format(id="kv-arr"))
    # left: concatenate
    x0, y0 = 80, 92
    o.append(T(270, 36, "np.concatenate / torch.cat each step", "svg-text", 16, weight=600))
    o.append(T(270, 58, "new buffer every step, all old tokens copied", "svg-soft", 13))
    for k, n in enumerate([3, 4, 5, 6]):
        yy = y0 + k * 52
        o.append(T(x0 - 8, yy + s / 2 + 4, f"length {n}", "svg-faint", 12, "end"))
        o.append(grid(x0 + 18, yy, 1, n - 1, s, lambda i, j: "c-peach", g))
        o.append(R(x0 + 18 + (n - 1) * (s + g), yy, s, s, "c-mint", 3))
        o.append(T(x0 + 18 + n * (s + g) + 10, yy + s / 2 + 5, f"copy {n - 1}, write 1", "svg-soft", 13, "start"))
    o.append(T(270, y0 + 4 * 52 + 22, "length n copies n − 1 old tokens: O(n) per step, O(n²) total", "t-peach svg-text", 13, weight=600))
    o.append('<line x1="550" y1="24" x2="550" y2="340" class="a-grid" stroke-width="1.5"/>')
    # right: preallocated
    x1 = 620
    o.append(T(790, 36, "Preallocated buffer (max length)", "svg-text", 16, weight=600))
    o.append(T(790, 58, "allocate once, write one slot per step", "svg-soft", 13))
    M = 10
    for k, n in enumerate([3, 4, 5, 6]):
        yy = y0 + k * 52
        o.append(grid(x1, yy, 1, M, s, lambda i, j, n=n: ("c-mint" if j == n - 1 else ("c-sky" if j < n - 1 else "c-cell")), g))
    o.append(T(790, y0 + 4 * 52 + 22, "length n writes 1 token: O(1) per step", "t-mint svg-text", 13, weight=600))
    # legend
    ly = 362
    o.append(R(120, ly, 18, 18, "c-peach", 3)); o.append(T(146, ly + 14, "copied again", "svg-soft", 13, "start"))
    o.append(R(290, ly, 18, 18, "c-mint", 3)); o.append(T(316, ly + 14, "new token written", "svg-soft", 13, "start"))
    o.append(R(480, ly, 18, 18, "c-sky", 3)); o.append(T(506, ly + 14, "already in place, untouched", "svg-soft", 13, "start"))
    o.append(R(720, ly, 18, 18, "c-cell", 3)); o.append(T(746, ly + 14, "reserved, still empty", "svg-soft", 13, "start"))
    o.append(T(W / 2, 414, "Llama 3 8B, 4,096 generated tokens: concatenation copies ≈ 1.1 TB in total; the preallocated buffer writes 512 MiB.", "svg-text", 13, weight=600))
    o.append(T(W / 2, 438, "The catch with preallocating: you reserve the maximum length up front for every request. PagedAttention fixes that (later topic).", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o)

BC_JS = r"""
(function () {
  const a = document.getElementById('bc-a'), b = document.getElementById('bc-b'), out = document.getElementById('bc-out');
  const parse = (s) => s.replace(/[()\s]/g, '').split(',').filter(x => x !== '').map(Number);
  function run() {
    const A = parse(a.value), B = parse(b.value);
    if (A.some(isNaN) || B.some(isNaN) || A.some(x => x < 0 || !Number.isInteger(x)) || B.some(x => x < 0 || !Number.isInteger(x))) { out.innerHTML = 'Type shapes like <b>2, 5, 4096</b>'; return; }
    const n = Math.max(A.length, B.length);
    const pa = Array(n - A.length).fill(1).concat(A), pb = Array(n - B.length).fill(1).concat(B);
    const res = [], notes = [];
    for (let i = 0; i < n; i++) {
      const x = pa[i], y = pb[i];
      if (x === y) res.push(x);
      else if (x === 1) { res.push(y); notes.push(`axis ${i - n}: left stretched 1 → ${y}`); }
      else if (y === 1) { res.push(x); notes.push(`axis ${i - n}: right stretched 1 → ${x}`); }
      else { out.innerHTML = `<span class="bad">Error</span> at axis ${i - n}: ${x} vs ${y}. Neither is 1, so they cannot broadcast.`; return; }
    }
    const fmt = (s) => '(' + s.join(', ') + (s.length === 1 ? ',' : '') + ')';
    out.innerHTML = `padded: ${fmt(pa)} + ${fmt(pb)} → <b>${fmt(res)}</b>` + (notes.length ? `<br><span class="soft">${notes.join(' · ')}</span>` : '<br><span class="soft">same shape: nothing stretched</span>');
  }
  a.addEventListener('input', run); b.addEventListener('input', run);
  document.querySelectorAll('.bc-ex').forEach(el => el.addEventListener('click', () => { a.value = el.dataset.a; b.value = el.dataset.b; run(); }));
  run();
})();
"""

PAGE = open("tools/notes/note02_body.html").read()
PAGE = (PAGE.replace("{{FIG_AXES}}", fig_axes()).replace("{{FIG_BROADCAST}}", fig_broadcast())
        .replace("{{FIG_REDUCE}}", fig_reduce()).replace("{{FIG_HEADS}}", fig_heads())
        .replace("{{FIG_KVCACHE}}", fig_kvcache()).replace("{{BC_JS}}", BC_JS))
import sys; sys.path.insert(0, "tools/notes")
from highlight import highlight
PAGE = highlight(PAGE)
open("inference/02-tensors-shapes-broadcasting.html", "w").write(PAGE)
print("built inference/02-tensors-shapes-broadcasting.html")

"""Builds inference/01-vectors-matrices-matmul.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
Usage (from the repo root): python3 tools/notes/note01.py"""
import math

def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'

def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'

def grid(x, y, rows, cols, s, cls_fn, gap=3):
    out = []
    for i in range(rows):
        for j in range(cols):
            out.append(R(x + j * (s + gap), y + i * (s + gap), s, s, cls_fn(i, j), rx=3))
    return "".join(out)

# ---------------------------------------------------------------- figure 1: the objects
def fig_objects():
    W, H = 1100, 318
    s, g = 25, 4
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="A scalar, a vector, a matrix of tokens and a weight matrix, with their shapes">']
    # scalar
    cx = 90
    o.append(R(cx - 20, 100, 40, 40, "c-butter", rx=6))
    o.append(T(cx, 125, "0.7", "svg-mono", 14))
    o += [T(cx, 216, "Scalar", "svg-text", 17, weight=600), T(cx, 238, "one number", "svg-soft", 13), T(cx, 264, "shape ()", "t-butter svg-mono", 14, weight=600)]
    # vector
    vx, n = 190, 10
    o.append(grid(vx, 108, 1, n, s, lambda i, j: "c-sky", g))
    vmid = vx + (n * (s + g) - g) / 2
    o += [T(vmid, 216, "Vector", "svg-text", 16, weight=600), T(vmid, 238, "one token: d numbers", "svg-soft", 13), T(vmid, 264, "shape (d,)", "t-sky svg-mono", 14, weight=600)]
    o.append(T(vmid, 92, "d = 4,096 in Llama 3 8B", "svg-faint", 12))
    # token matrix
    mx, rows, cols = 520, 5, 10
    o.append(grid(mx, 50, rows, cols, s, lambda i, j: "c-sky" if i == 1 else "c-cell", g))
    mmid = mx + (cols * (s + g) - g) / 2
    hgt = rows * (s + g) - g
    o.append(f'<path d="M{mx - 12} 50 v{hgt}" class="a-line"/>')
    o.append(T(mx - 20, 50 + hgt / 2 + 4, "T", "svg-soft", 13, "end"))
    o.append(f'<path d="M{mx} {50 + hgt + 10} h{cols * (s + g) - g}" class="a-line"/>')
    o.append(T(mx + cols * (s + g) + 4, 50 + hgt + 14, "d", "svg-soft", 13, "start"))
    o += [T(mmid, 216, "Matrix of activations", "svg-text", 16, weight=600), T(mmid, 238, "T tokens, one row each", "svg-soft", 13), T(mmid, 264, "shape (T, d)", "t-sky svg-mono", 14, weight=600)]
    # weight matrix
    wx, wr, wc = 890, 6, 7
    o.append(grid(wx, 40, wr, wc, s - 2, lambda i, j: "c-peach" if j == 2 else "c-cell", g))
    wmid = wx + (wc * (s - 2 + g) - g) / 2
    o += [T(wmid, 216, "Weight matrix", "svg-text", 16, weight=600), T(wmid, 238, "one column per output", "svg-soft", 13), T(wmid, 264, "shape (d_in, d_out)", "t-peach svg-mono", 14, weight=600)]
    o.append(T(W / 2, 306, "Rows always come first: (rows, columns).", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 2: matmul anatomy (interactive)
X = [[1, 2, 3], [3, 1, 0]]
Wm = [[0.5, -1], [0.2, 0.3], [-0.1, 0.4]]
Y = [[sum(X[i][k] * Wm[k][j] for k in range(3)) for j in range(2)] for i in range(2)]

def fmt(v):
    v = round(v, 2)
    s = (f"{v:.2f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v)))
    return s.replace("-", "−")

def fig_matmul():
    W, H = 1100, 470
    s, g = 58, 8
    o = [f'<svg id="mm-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Matrix multiplication: a row of X times a column of W gives one cell of Y">']
    # positions: B (W) above C (Y); A (X) left of C
    cx0, cy0 = 600, 290           # Y top-left
    ax0 = cx0 - 3 * (s + g) - 70  # X left
    by0 = cy0 - 3 * (s + g) - 50  # W top
    # X (2x3)
    for i in range(2):
        for k in range(3):
            o.append(f'<g class="mm-x" data-i="{i}" data-k="{k}">{R(ax0 + k * (s + g), cy0 + i * (s + g), s, s, "c-cell", 7)}{T(ax0 + k * (s + g) + s / 2, cy0 + i * (s + g) + s / 2 + 5, fmt(X[i][k]), "svg-mono", 16)}</g>')
    # W (3x2)
    for k in range(3):
        for j in range(2):
            o.append(f'<g class="mm-w" data-k="{k}" data-j="{j}">{R(cx0 + j * (s + g), by0 + k * (s + g), s, s, "c-cell", 7)}{T(cx0 + j * (s + g) + s / 2, by0 + k * (s + g) + s / 2 + 5, fmt(Wm[k][j]), "svg-mono", 16)}</g>')
    # Y (2x2)
    for i in range(2):
        for j in range(2):
            o.append(f'<g class="mm-c" data-i="{i}" data-j="{j}">{R(cx0 + j * (s + g), cy0 + i * (s + g), s, s, "c-cell", 7)}{T(cx0 + j * (s + g) + s / 2, cy0 + i * (s + g) + s / 2 + 5, fmt(Y[i][j]), "svg-mono", 16, weight=600)}</g>')
    xw, xh = 3 * (s + g) - g, 2 * (s + g) - g
    ww, wh = 2 * (s + g) - g, 3 * (s + g) - g
    # labels
    o.append(T(ax0 + xw / 2, cy0 + xh + 34, "X  (m × k) = (2 × 3)", "svg-text", 15, weight=600))
    o.append(T(ax0 + xw / 2, cy0 + xh + 56, "2 tokens, 3 features each", "svg-soft", 13))
    o.append(T(cx0 + ww + 24, by0 + wh / 2 - 6, "W  (k × n) = (3 × 2)", "svg-text", 15, "start", 600))
    o.append(T(cx0 + ww + 24, by0 + wh / 2 + 16, "3 inputs → 2 outputs", "svg-soft", 13, "start"))
    o.append(T(cx0 + ww + 24, cy0 + xh / 2 - 6, "Y = X @ W  (m × n) = (2 × 2)", "svg-text", 15, "start", 600))
    o.append(T(cx0 + ww + 24, cy0 + xh / 2 + 16, "each cell = one row · one column", "svg-soft", 13, "start"))
    # the "k must match" callout
    kx = ax0 + xw / 2
    o.append(f'<path d="M{ax0} {cy0 - 16} h{xw}" class="a-line l-peach" stroke-width="2"/>')
    o.append(f'<path d="M{cx0 - 16} {by0} v{wh}" class="a-line l-peach" stroke-width="2"/>')
    o.append(T(kx, cy0 - 28, "k = 3", "t-peach svg-text", 14, weight=600))
    o.append(T(cx0 - 26, by0 + wh / 2 + 5, "k = 3", "t-peach svg-text", 14, "end", 600))
    o.append(T(ax0 + xw / 2, by0 + 24, "Inner sizes must match.", "t-peach svg-text", 15, weight=600))
    o.append(T(ax0 + xw / 2, by0 + 46, "Then they disappear:", "svg-soft", 13))
    o.append(T(ax0 + xw / 2, by0 + 66, "(m × k) @ (k × n) → (m × n)", "svg-mono", 14))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 3: arithmetic intensity
def fig_intensity():
    W, H = 1100, 440
    L, Rr, Tp, B = 90, 40, 30, 70
    pw, ph = W - L - Rr, H - Tp - B
    xmin, xmax = 0, 12           # log2 m: 1 .. 4096
    ymin, ymax = -1, math.log10(3000)
    def X_(m): return L + (math.log2(m) - xmin) / (xmax - xmin) * pw
    def Y_(v): return Tp + ph - (math.log10(v) - ymin) / (ymax - ymin) * ph
    d = 4096
    inten = lambda m: 2 * m * d * d / (2 * (m * d + d * d + m * d))
    ridge = 989 / 3.35
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Arithmetic intensity grows with the number of tokens in the multiplication; below about 295 the H100 is memory-bound">']
    # regions
    mr = ridge * 3 * d / (2 * d - 2 * ridge) if False else None
    # crossing point: inten(m) = ridge  -> m = ridge*d / (d - 2*ridge)
    mx = ridge * d / (d - 2 * ridge)
    o.append(f'<rect x="{L}" y="{Tp}" width="{X_(mx) - L:.1f}" height="{ph}" class="r-peach"/>')
    o.append(f'<rect x="{X_(mx):.1f}" y="{Tp}" width="{L + pw - X_(mx):.1f}" height="{ph}" class="r-mint"/>')
    # grid
    for e in range(0, 13, 1):
        x = X_(2 ** e)
        o.append(f'<line x1="{x:.1f}" y1="{Tp}" x2="{x:.1f}" y2="{Tp + ph}" class="a-grid"/>')
        if e % 2 == 0:
            o.append(T(x, Tp + ph + 22, f"{2 ** e:,}", "svg-soft", 13))
    for v in [0.1, 1, 10, 100, 1000]:
        y = Y_(v)
        o.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L + pw}" y2="{y:.1f}" class="a-grid"/>')
        o.append(T(L - 10, y + 4, f"{v:g}", "svg-soft", 13, "end"))
    o.append(f'<rect x="{L}" y="{Tp}" width="{pw}" height="{ph}" fill="none" class="a-line" stroke-width="1"/>')
    # ridge line
    yr = Y_(ridge)
    o.append(f'<line x1="{L}" y1="{yr:.1f}" x2="{L + pw}" y2="{yr:.1f}" stroke-dasharray="6 5" class="a-line l-peach" stroke-width="2"/>')
    o.append(T(L + 16, yr - 10, "H100 balance point ≈ 295 FLOPs per byte (989 TFLOPS ÷ 3.35 TB/s)", "t-peach svg-text", 13, "start", 600))
    # curve
    pts = []
    for i in range(0, 241):
        m = 2 ** (i / 20)
        pts.append(f"{X_(m):.1f},{Y_(inten(m)):.1f}")
    o.append(f'<polyline points="{" ".join(pts)}" fill="none" class="l-sky" stroke-width="3" stroke-linecap="round"/>')
    # markers
    for m, lab, sub, dy, anchor in [(1, "Decode, 1 user", "≈ 1 FLOP per byte", 30, "start"), (64, "Decode, 64 users", "≈ 62 FLOPs per byte", -30, "end"), (2048, "Prefill, 2k-token prompt", "≈ 1,024 FLOPs per byte", -40, "end")]:
        x, y = X_(m), Y_(inten(m))
        o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" class="c-sky" stroke-width="2"/>')
        ax = x + (12 if anchor == "start" else -12)
        o.append(T(ax, y + dy, lab, "svg-text", 14, anchor, 600))
        o.append(T(ax, y + dy + 18, sub, "svg-soft", 13, anchor))
    o.append(T(L + 16, Tp + 26, "Memory-bound: the GPU waits for weights to arrive", "t-peach svg-text", 14, "start", 600))
    o.append(T(L + pw - 16, Tp + ph - 16, "Compute-bound: the math units are the limit", "t-mint svg-text", 14, "end", 600))
    o.append(T(L + pw / 2, H - 16, "m = tokens in the multiplication (log scale)", "svg-soft", 14))
    o.append(T(22, Tp + ph / 2, "FLOPs per byte moved", "svg-soft", 14, extra=f'transform="rotate(-90 22 {Tp + ph / 2})"'))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 4: batching
def fig_batch():
    W, H = 1100, 330
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Batching: one user is one row; 64 users are 64 rows multiplied by the same weight matrix">']
    def panel(x0, rows, title, sub1, sub2, more):
        rh, rw, gap = 16, 112, 5
        wx, ws = x0 + rw + 46, 150
        yx = wx + ws + 46
        top = 155 - (rows * (rh + gap) - gap) / 2
        for r in range(rows):
            o.append(R(x0, top + r * (rh + gap), rw, rh, "c-sky", 4))
            o.append(R(yx, top + r * (rh + gap), rw, rh, "c-mint", 4))
        if more:
            o.append(T(x0 + rw / 2, top + rows * (rh + gap) + 14, "⋮", "svg-soft", 18))
            o.append(T(yx + rw / 2, top + rows * (rh + gap) + 14, "⋮", "svg-soft", 18))
        o.append(T(x0 + rw + 23, 162, "@", "svg-soft", 22, weight=600))
        o.append(R(wx, 80, ws, ws, "c-peach", 10))
        o.append(T(wx + ws / 2, 150, "W", "t-peach svg-text", 22, weight=700))
        o.append(T(wx + ws / 2, 174, "4,096 × 4,096", "t-peach svg-mono", 13))
        o.append(T(wx + ws + 23, 162, "=", "svg-soft", 22, weight=600))
        mid = (x0 + yx + rw) / 2
        o.append(T(x0 + rw / 2, 64, "X", "t-sky svg-text", 13, weight=600))
        o.append(T(yx + rw / 2, 64, "Y", "t-mint svg-text", 13, weight=600))
        o.append(T(mid, 34, title, "svg-text", 16, weight=600))
        o.append(T(mid, 274, sub1, "svg-text", 14))
        o.append(T(mid, 296, sub2, "svg-soft", 13))
    panel(40, 1, "1 user (1 × 4,096)", "Reads 34 MB of weights → 34 MFLOPs of math", "≈ 1 FLOP per byte: the GPU mostly waits", False)
    panel(600, 7, "64 users (64 × 4,096)", "Reads the same 34 MB → 2.1 GFLOPs of math", "≈ 62 FLOPs per byte: 64× the work, almost no extra reading", True)
    o.append('<line x1="550" y1="20" x2="550" y2="310" class="a-grid" stroke-width="1.5"/>')
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 5: memory layout
def fig_layout():
    W, H = 1100, 300
    s, g = 46, 6
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Row-major layout: a matrix is stored as one long line, row after row">']
    vals = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    cls = ["c-sky", "c-mint", "c-butter"]
    x0, y0 = 60, 70
    for i in range(3):
        for j in range(4):
            o.append(R(x0 + j * (s + g), y0 + i * (s + g), s, s, cls[i], 6))
            o.append(T(x0 + j * (s + g) + s / 2, y0 + i * (s + g) + s / 2 + 5, f"a{i}{j}", "svg-mono", 13))
    o.append(T(x0 + 2 * (s + g) - g / 2, 44, "What you picture: (3, 4)", "svg-text", 15, weight=600))
    o.append(f'<path d="M{x0 + 4 * (s + g) + 20} 148 h70" class="a-line" stroke-width="2" marker-end="url(#arr)"/>')
    o.append('<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" class="svg-faint"/></marker></defs>')
    fx = 380
    for idx in range(12):
        i, j = divmod(idx, 4)
        o.append(R(fx + idx * (s + 4), 124, s, s, cls[i], 6))
        o.append(T(fx + idx * (s + 4) + s / 2, 124 + s / 2 + 5, f"a{i}{j}", "svg-mono", 13))
        o.append(T(fx + idx * (s + 4) + s / 2, 194, str(idx), "svg-faint", 12))
    o.append(T(fx + 6 * (s + 4), 100, "What memory holds: one line, row after row (row-major)", "svg-text", 15, weight=600))
    o.append(T(fx + 6 * (s + 4), 222, "Next number in a row: 1 step. Next number in a column: 4 steps (the row length).", "svg-soft", 13))
    o.append(T(fx + 6 * (s + 4), 244, "That step size is the stride. Transpose just swaps the strides: no numbers move.", "svg-soft", 13))
    o.append("</svg>")
    return "".join(o)

MM_JS = """
(function () {
  const X = %s, W = %s, Y = %s;
  const f = (v) => { v = Math.round(v * 100) / 100; return String(v).replace('-', '−'); };
  const svg = document.getElementById('mm-svg'), out = document.getElementById('mm-readout');
  function pick(i, j) {
    svg.querySelectorAll('rect').forEach(r => r.setAttribute('class', 'c-cell'));
    svg.querySelectorAll(`.mm-x[data-i="${i}"] rect`).forEach(r => r.setAttribute('class', 'c-sky'));
    svg.querySelectorAll(`.mm-w[data-j="${j}"] rect`).forEach(r => r.setAttribute('class', 'c-peach'));
    svg.querySelector(`.mm-c[data-i="${i}"][data-j="${j}"] rect`).setAttribute('class', 'c-mint');
    const terms = X[i].map((x, k) => `${f(x)}×(${f(W[k][j])})`).join(' + ');
    out.innerHTML = `row ${i + 1} of X · column ${j + 1} of W = ${terms} = <b>${f(Y[i][j])}</b>`;
  }
  svg.querySelectorAll('.mm-c').forEach(g => g.addEventListener('click', () => pick(+g.dataset.i, +g.dataset.j)));
  pick(0, 0);
})();
""" % (X, Wm, Y)

PAGE = open("tools/notes/note01_body.html").read()
PAGE = (PAGE.replace("{{FIG_OBJECTS}}", fig_objects()).replace("{{FIG_MATMUL}}", fig_matmul())
        .replace("{{FIG_INTENSITY}}", fig_intensity()).replace("{{FIG_BATCH}}", fig_batch())
        .replace("{{FIG_LAYOUT}}", fig_layout()).replace("{{MM_JS}}", MM_JS))
import sys; sys.path.insert(0, "tools/notes")
from highlight import highlight
PAGE = highlight(PAGE)
open("inference/01-vectors-matrices-matmul.html", "w").write(PAGE)
print("built inference/01-vectors-matrices-matmul.html")

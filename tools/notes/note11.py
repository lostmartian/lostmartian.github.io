"""Builds inference/11-multi-head-attention.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
Every number shown is computed here in plain Python (and was cross-checked with NumPy).
Usage (from the repo root): python3 tools/notes/note11.py"""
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

# ---------------------------------------------------------------- the toy model from topic 10, now with two heads
TOK = ["dog", "ran", "because", "it"]
FEAT = ["noun", "animal", "action", "pronoun"]
X = [[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0.5, 0], [0, 0, 0, 1]]
WQ1 = [[0, 1], [0, 0], [1, 0], [2, 0]]
WK1 = [[1, 0], [1, 0], [0, 2], [0, 0]]
WV1 = [[0, 0], [1, 0], [0, 1], [0, 0]]
WQ2 = [[1, 0], [0, 0], [0, 0], [2, 0]]
WK2 = [[0, 0], [0, 0], [2, 0], [0, 0]]
WV2 = [[0, 0], [0, 0], [1, 0], [0, 0]]

def mm(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]

def tr(a):
    return [list(r) for r in zip(*a)]

def softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]

def attend(Wq, Wk, Wv):
    q, k, v = mm(X, Wq), mm(X, Wk), mm(X, Wv)
    hd = len(q[0])
    A = [softmax([s / math.sqrt(hd) for s in r]) for r in mm(q, tr(k))]
    return A, mm(A, v)

def hcat(a, b):
    return [ra + rb for ra, rb in zip(a, b)]

A1, O1 = attend(WQ1, WK1, WV1)
A2, O2 = attend(WQ2, WK2, WV2)
AS, OS = attend(hcat(WQ1, WQ2), hcat(WK1, WK2), hcat(WV1, WV2))   # one head of size 4, same parameters
OC = hcat(O1, O2)

def f3(v):
    return f"{v:.3f}"

def vec(r):
    return "[" + ", ".join(f3(v) for v in r) + "]"

# ---------------------------------------------------------------- figure 1: three attention patterns
def fig_patterns():
    W, H = 1100, 330
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Three 4 by 4 tables of attention weights. Head 1: it gives 0.849 to dog. Head 2: it gives 0.735 to ran. One single head with the same parameters: it gives {f3(AS[3][0])} to dog and {f3(AS[3][1])} to ran.">']
    cw, ch, g = 56, 34, 4
    panels = [(A1, "Head 1: “which noun?”", f"“it” → dog {f3(A1[3][0])}", "t-mint"),
              (A2, "Head 2: “which action?”", f"“it” → ran {f3(A2[3][1])}", "t-mint"),
              (AS, "One head doing both", f"“it” → dog {f3(AS[3][0])}, ran {f3(AS[3][1])}", "t-peach")]
    for p, (A, title, note, ncls) in enumerate(panels):
        x0 = 112 + p * 352
        o.append(T(x0 + 2 * (cw + g) - g / 2, 28, title, "svg-text", 15, weight=600))
        for j, t in enumerate(TOK):
            o.append(T(x0 + j * (cw + g) + cw / 2, 62, t[:4] + ("." if len(t) > 4 else ""), "svg-faint", 12))
        for i, t in enumerate(TOK):
            y = 72 + i * (ch + g)
            o.append(T(x0 - 8, y + ch / 2 + 4.5, t, "svg-mono", 12.5, "end"))
            for j in range(4):
                w = A[i][j]
                cls = "c-mint" if i == 3 else "c-sky"
                o.append(R(x0 + j * (cw + g), y, cw, ch, cls, 5, f'style="fill-opacity:{0.12 + 0.88 * w:.2f}"'))
                o.append(T(x0 + j * (cw + g) + cw / 2, y + ch / 2 + 4.5, f3(w), "svg-mono", 12.5))
        o.append(T(x0 + 2 * (cw + g) - g / 2, 252, note, ncls + " svg-text", 14, weight=600))
        if p < 2:
            o.append(f'<line x1="{x0 + 290}" y1="14" x2="{x0 + 290}" y2="300" class="a-grid" stroke-width="1.5"/>')
    o.append(T(W / 2, 300, "Read each table by row: the row is the token doing the looking; the columns are the tokens it takes from. Each row adds up to 1.", "svg-soft", 13))
    o.append(T(W / 2, 320, "The “it” row is in mint. Darker cells mean more weight.", "svg-faint", 12.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 2 (widget): split and merge, step by step
SPLIT_W, SPLIT_H = 1100, 250

def fig_split():
    o = [f'<svg id="sm-svg" viewBox="0 0 {SPLIT_W} {SPLIT_H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="A 3 by 8 matrix of token vectors is cut into 2 heads of 4 columns, rearranged so each head is its own 3 by 4 matrix, then put back together.">']
    o.append(T(SPLIT_W / 2, 28, "", "svg-text", 15, weight=600, extra='id="sm-title"'))
    for k in range(12):
        o.append(T(0, 0, "", "svg-soft", 12.5, extra=f'id="sm-lab{k}"'))
    for t in range(3):
        for c in range(8):
            o.append(f'<g id="sm-c{t}-{c}" class="sm-cell" transform="translate(0,0)">'
                     + R(0, 0, 48, 34, ["c-sky", "c-mint", "c-peach"][t], 5)
                     + T(24, 21.5, "", "svg-mono", 12.5) + "</g>")
    o.append("</svg>")
    return "".join(o)

SPLIT_CAPS = [
    "<b>Start: x, shape (T, d).</b> Three tokens, one row each, 8 numbers per row. The colour says which token a number belongs to, and the label says which column it is in. In GPT-2 this is (T, 768).",
    "<b>Reshape to (T, H, hd) = (3, 2, 4).</b> No number moves. We only agree to read each row as 2 pieces of 4: columns 0 to 3 belong to head 0, columns 4 to 7 to head 1. In GPT-2: (T, 12, 64).",
    "<b>Transpose to (H, T, hd) = (2, 3, 4).</b> Swap the first two axes so that each head becomes its own small (T, hd) matrix: 3 rows, one per token, with that head's 4 columns. In GPT-2: (12, T, 64).",
    "<b>Attention, separately in each head.</b> Each head runs topic 10 on its own (3, 4) matrices: scores (3, 3), softmax per row, mix the values. All heads at once, the scores have shape (H, T, T) = (2, 3, 3); in GPT-2, (12, T, T). The labels now show output columns.",
    "<b>Transpose back to (T, H, hd) = (3, 2, 4).</b> Each token gets its rows back from every head, in head order. In GPT-2: (T, 12, 64).",
    "<b>Reshape to (T, d) = (3, 8).</b> Each token's row is now its head 0 output followed by its head 1 output: the heads are concatenated. In GPT-2: (T, 768), twelve 64-number pieces side by side.",
    "<b>Output projection, c_proj.</b> Multiply by a (d, d) matrix, (768, 768) in GPT-2, plus a bias. Every output number is a mix of all heads' numbers, so this is the first place where what the heads found gets combined. The shape stays (T, d).",
]
SPLIT_BUG = [
    None, None,
    "<b>The bug: reshape straight to (H, T, hd), no transpose.</b> The shape (2, 3, 4) is right, but look at the colours. Head 0's second “token” is really the second half of token 0, and its third row is the first half of token 1. Each head now mixes pieces of different tokens.",
    "<b>Attention on scrambled rows.</b> Each head compares rows that are not tokens at all, so the scores and weights are meaningless. No error is raised, because every shape is still valid.",
    "<b>Merging with the same shortcut.</b> A plain reshape back to (3, 8) undoes the first one, so every number returns to a familiar-looking place. That is what makes the bug so hard to spot: shapes and layout look fine, but the attention inside was computed on the wrong rows.",
    "<b>Concatenated, but wrong.</b> The layout looks exactly like the correct version. Only the numbers differ, and in GPT-2 they differ by a lot.",
    "<b>Output projection on wrong inputs.</b> c_proj happily mixes the wrong numbers. The first sign of trouble is usually a golden-file comparison that is far off, or generated text that is nonsense.",
]

SPLIT_JS = """
(function () {
  const CAP = %s, BUG = %s;
  const svg = document.getElementById('sm-svg'), cap = document.getElementById('sm-cap');
  const prev = document.getElementById('sm-prev'), next = document.getElementById('sm-next'), bugBtn = document.getElementById('sm-bug');
  const cnt = document.getElementById('sm-count');
  const CW = 48, CH = 34, G = 4, X0 = 342, Y0 = 92, HG = 28, BG = 70;
  const TITLES = ['x: (T, d) = (3, 8)', '(T, H, hd) = (3, 2, 4)', '(H, T, hd) = (2, 3, 4): one matrix per head', 'attention inside each head: (H, T, hd)',
                  '(T, H, hd) = (3, 2, 4)', '(T, d) = (3, 8): heads concatenated', 'after c_proj: (T, d) = (3, 8)'];
  let step = 0, bug = false;
  const blockW = 4 * (CW + G) - G, B0 = (1100 - (2 * blockW + BG)) / 2;
  function place(t, c) {
    // returns [x, y, label]
    const flat = t * 8 + c;
    let h, r, j;
    if (bug) { h = Math.floor(flat / 12); r = Math.floor((flat %% 12) / 4); j = flat %% 4; }
    else { h = Math.floor(c / 4); r = t; j = c %% 4; }
    const lab = step <= 2 ? 'c' + c : step <= 5 ? 'h' + Math.floor(c / 4) + '\\u00b7' + (c %% 4) : 'y' + c;
    if (step === 0 || step === 6 || (step === 5) || (bug && step === 4))
      return [X0 + c * (CW + G), Y0 + t * (CH + G), bug && step >= 3 && step <= 5 ? 'h' + Math.floor(c / 4) + '\\u00b7' + (c %% 4) : lab];
    if (step === 1 || step === 4) return [X0 - HG / 2 + c * (CW + G) + (c >= 4 ? HG : 0), Y0 + t * (CH + G), lab];
    // steps 2 and 3: per-head blocks
    return [B0 + h * (blockW + BG) + j * (CW + G), Y0 + r * (CH + G), step === 3 ? 'h' + h + '\\u00b7' + j : lab];
  }
  function labels() {
    const L = [];
    if (step === 0 || step >= 5 || (bug && step === 4)) {
      for (let t = 0; t < 3; t++) L.push([X0 - 12, Y0 + t * (CH + G) + 22, 't' + t, 'end']);
      if (step === 5 || (bug && step === 4)) { L.push([X0 + 2 * (CW + G) - G / 2, Y0 - 12, 'head 0 output', 'middle']); L.push([X0 + 6 * (CW + G) - G / 2, Y0 - 12, 'head 1 output', 'middle']); }
      if (step === 6) L.push([550, Y0 + 3 * (CH + G) + 26, 'every number now mixes both heads', 'middle']);
    } else if (step === 1 || step === 4) {
      for (let t = 0; t < 3; t++) L.push([X0 - HG / 2 - 12, Y0 + t * (CH + G) + 22, 't' + t, 'end']);
      L.push([X0 - HG / 2 + 2 * (CW + G) - G / 2, Y0 - 12, 'head 0', 'middle']); L.push([X0 + HG / 2 + 6 * (CW + G) - G / 2, Y0 - 12, 'head 1', 'middle']);
    } else {
      for (let h = 0; h < 2; h++) {
        L.push([B0 + h * (blockW + BG) + blockW / 2, Y0 - 12, 'head ' + h, 'middle']);
        for (let r = 0; r < 3; r++) L.push([B0 + h * (blockW + BG) - 10, Y0 + r * (CH + G) + 22, 'row ' + r, 'end']);
      }
    }
    return L;
  }
  function draw() {
    for (let t = 0; t < 3; t++) for (let c = 0; c < 8; c++) {
      const g = document.getElementById(`sm-c${t}-${c}`), [x, y, lab] = place(t, c);
      g.setAttribute('transform', `translate(${x.toFixed(1)},${y.toFixed(1)})`);
      g.querySelector('text').textContent = lab;
      g.querySelector('rect').style.fillOpacity = step === 6 ? '0.55' : '';
    }
    const L = labels();
    for (let k = 0; k < 12; k++) {
      const el = document.getElementById('sm-lab' + k); if (!el) continue;
      if (k < L.length) { el.setAttribute('x', L[k][0]); el.setAttribute('y', L[k][1]); el.setAttribute('text-anchor', L[k][3]); el.textContent = L[k][2]; }
      else el.textContent = '';
    }
    document.getElementById('sm-title').textContent = bug && step >= 2 && step <= 3 ? '(H, T, hd) = (2, 3, 4) by plain reshape: rows are not tokens' : bug && step === 4 ? '(T, d) = (3, 8) by plain reshape back' : TITLES[step];
    cap.innerHTML = bug && BUG[step] ? BUG[step] : CAP[step];
    cnt.textContent = `Step ${step + 1} of ${CAP.length}`;
    prev.disabled = step === 0; next.disabled = step === CAP.length - 1;
    bugBtn.classList.toggle('on', bug);
    bugBtn.textContent = bug ? 'Showing the bug: reshape without transpose' : 'Show the bug: reshape without transpose';
  }
  prev.addEventListener('click', () => { if (step > 0) { step--; draw(); } });
  next.addEventListener('click', () => { if (step < CAP.length - 1) { step++; draw(); } });
  bugBtn.addEventListener('click', () => { bug = !bug; if (bug && step < 2) step = 2; draw(); });
  draw();
})();
"""

# ---------------------------------------------------------------- figure 3: c_attn columns
def fig_cattn():
    W, H = 1100, 330
    m = "arc"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="The 2304 output columns of c_attn: columns 0 to 767 are the queries, 768 to 1535 the keys, 1536 to 2303 the values. Each part is cut into 12 heads of 64 columns.">', MARKER(m)]
    o.append(T(W / 2, 30, "x (T, 768) · c_attn.weight (768, 2304) + c_attn.bias (2304)  →  qkv (T, 2304)", "svg-mono", 14.5))
    x0, x1 = 60, 1040
    u = (x1 - x0) / 2304
    y, h = 110, 56
    parts = [("q: queries", 0, "c-peach", "t-peach"), ("k: keys", 768, "c-mint", "t-mint"), ("v: values", 1536, "c-butter", "t-butter")]
    for name, start, cls, tcls in parts:
        o.append(R(x0 + start * u, y, 768 * u, h, cls, 3))
        o.append(T(x0 + (start + 384) * u, y - 14, name + f" (columns {start:,} to {start + 767:,})", tcls + " svg-text", 13.5, weight=600))
        for hh in range(1, 12):
            xx = x0 + (start + 64 * hh) * u
            o.append(f'<line x1="{xx:.1f}" y1="{y + 6}" x2="{xx:.1f}" y2="{y + h - 6}" class="a-line" stroke-width="1"/>')
        for hh in (0, 11):
            o.append(T(x0 + (start + 64 * hh + 32) * u, y + h / 2 + 4.5, str(hh), "svg-mono", 12))
    for tick in (0, 768, 1536, 2304):
        o.append(f'<line x1="{x0 + tick * u:.1f}" y1="{y + h}" x2="{x0 + tick * u:.1f}" y2="{y + h + 10}" class="a-line"/>')
        o.append(T(x0 + tick * u, y + h + 26, f"{tick:,}", "svg-mono svg-soft", 12.5))
    o.append(T(W / 2, y + h + 52, "Split along the last axis into 3 equal parts of 768, in the order q, k, v. Each part holds 12 heads of 64 columns (the numbers inside are head indices).", "svg-soft", 13))
    # examples
    ex = [("query of head 0", 0, "t-peach"), ("query of head 11", 704, "t-peach"), ("key of head 0", 768, "t-mint"), ("value of head 11", 2240, "t-butter")]
    for i, (lab, c, tcls) in enumerate(ex):
        cx = 150 + i * 266
        o.append(R(cx - 115, 252, 230, 52, "c-cell", 8))
        o.append(T(cx, 274, lab, tcls + " svg-text", 13.5, weight=600))
        o.append(T(cx, 294, f"columns {c:,} to {c + 63:,}", "svg-mono", 12.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 4 (widget): how many heads?
HEADS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]

def fig_heads():
    W, H = 1100, 150
    o = [f'<svg id="hc-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="The 768 numbers of a token cut into heads of equal size.">']
    o.append(T(W / 2, 26, "", "svg-text", 15, weight=600, extra='id="hc-title"'))
    o.append('<g id="hc-bar"></g>')
    o.append(T(60, 116, "column 0", "svg-faint", 12, "start"))
    o.append(T(1040, 116, "column 767", "svg-faint", 12, "end"))
    o.append(T(W / 2, 140, "", "svg-soft", 13, extra='id="hc-sub"'))
    o.append("</svg>")
    return "".join(o)

HEADS_JS = """
(function () {
  const HS = %s, D = 768, T = 1024;
  const sl = document.getElementById('hc-slider'), bar = document.getElementById('hc-bar'), out = document.getElementById('hc-readout');
  const NS = 'http://www.w3.org/2000/svg';
  const n = (v) => v.toLocaleString('en-US');
  function draw() {
    const H = HS[+sl.value], hd = D / H, x0 = 60, x1 = 1040, w = (x1 - x0) / H;
    bar.textContent = '';
    for (let h = 0; h < H; h++) {
      const r = document.createElementNS(NS, 'rect');
      r.setAttribute('x', (x0 + h * w + 1).toFixed(2)); r.setAttribute('y', '48'); r.setAttribute('width', Math.max(w - 2, 0.6).toFixed(2)); r.setAttribute('height', '46'); r.setAttribute('rx', '3');
      r.setAttribute('class', h %% 2 ? 'c-mint' : 'c-sky'); bar.appendChild(r);
      if (w > 40) { const t = document.createElementNS(NS, 'text'); t.setAttribute('x', (x0 + h * w + w / 2).toFixed(1)); t.setAttribute('y', '76'); t.setAttribute('text-anchor', 'middle'); t.setAttribute('font-size', '12'); t.setAttribute('class', 'svg-mono'); t.textContent = hd; bar.appendChild(t); }
    }
    document.getElementById('hc-title').textContent = `${H} head${H > 1 ? 's' : ''} of ${hd} numbers each`;
    document.getElementById('hc-sub').textContent = H === 12 ? 'This is GPT-2 small: 12 heads of 64.' : 'GPT-2 small uses 12 heads of 64.';
    document.getElementById('hc-val').textContent = H;
    const scoresMiB = H * T * T * 4 / 1048576;
    out.innerHTML = `head size hd = ${hd} \\u00b7 scale = 1/\\u221a${hd} = ${(1 / Math.sqrt(hd)).toFixed(4)}<br>` +
      `parameters in c_attn + c_proj = <b>2,362,368</b> (the same for every choice)<br>` +
      `matmul work at T = 1,024: projections 4.83 GFLOP + attention 3.22 GFLOP = <b>8.05 GFLOP</b> (the same for every choice)<br>` +
      `score tables at T = 1,024: ${H} \\u00d7 1,024 \\u00d7 1,024 = ${n(H * T * T)} numbers = <b>${n(scoresMiB)} MiB</b> in FP32 (grows with the number of heads)`;
  }
  sl.addEventListener('input', draw);
  draw();
})();
"""

# ---------------------------------------------------------------- figure 5: the whole multi-head attention, shapes at every arrow
def fig_flow():
    W, H = 1100, 330
    m = "arf"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Multi-head attention in GPT-2 with the shape after every step, from x of shape T by 768 to an output of shape T by 768.">', MARKER(m)]
    bw, bh, gap = 168, 74, 50
    row1 = [("x", "(T, 768)", "c-cell", "input rows"), ("qkv", "(T, 2304)", "c-sky", "after c_attn"), ("q, k, v", "(T, 768) each", "c-sky", "split last axis"),
            ("q, k, v", "(T, 12, 64)", "c-sky", "reshape"), ("q, k, v", "(12, T, 64)", "c-butter", "transpose")]
    row2 = [("scores", "(12, T, T)", "c-butter", "q · kᵀ ÷ 8, softmax"), ("out", "(12, T, 64)", "c-butter", "weights · v"), ("out", "(T, 12, 64)", "c-sky", "transpose back"),
            ("out", "(T, 768)", "c-sky", "reshape = concat"), ("y", "(T, 768)", "c-mint", "after c_proj")]
    x0 = (W - (5 * bw + 4 * gap)) / 2
    for r, (row, y) in enumerate(((row1, 40), (row2, 200))):
        for i, (name, shape, cls, note) in enumerate(row):
            x = x0 + i * (bw + gap)
            o.append(R(x, y, bw, bh, cls, 8))
            o.append(T(x + bw / 2, y + 30, name, "svg-text", 15, weight=600))
            o.append(T(x + bw / 2, y + 54, shape, "svg-mono", 13.5))
            o.append(T(x + bw / 2, y + bh + 20, note, "svg-soft", 12.5))
            if i < 4:
                o.append(ARROW(f"M{x + bw + 3:.1f} {y + bh / 2} H{x + bw + gap - 4:.1f}", m))
    xe = x0 + 4 * (bw + gap) + bw / 2
    o.append(ARROW(f"M{xe:.1f} {40 + bh + 28} V{150} H{x0 + bw / 2:.1f} V{196}", m))
    o.append(T(W / 2, 178, "the 12 heads run in parallel, each on its own (T, 64) slices", "svg-faint", 12.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- tables
def table_outputs():
    rows = [("Head 1 alone (hd = 2)", O1[3], "[animal, action]"),
            ("Head 2 alone (hd = 2)", O2[3], "[action, unused]"),
            ("Both heads, concatenated", OC[3], "head 1's two numbers, then head 2's"),
            ("One head doing both (hd = 4)", OS[3], "same four slots, from one softmax")]
    body = "".join(f'<tr{" class=\"hl\"" if i == 2 else ""}><td>{a}</td><td class="mono">{vec(v)}</td><td>{c}</td></tr>' for i, (a, v, c) in enumerate(rows))
    return '<table class="tbl"><tr><th>What produced the vector for “it”</th><th>Output</th><th>What the numbers mean</th></tr>' + body + "</table>"

# ---------------------------------------------------------------- assemble
PAGE = open("tools/notes/note11_body.html").read()
rep = {
    "{{FIG_PATTERNS}}": fig_patterns(), "{{FIG_SPLIT}}": fig_split(), "{{FIG_CATTN}}": fig_cattn(),
    "{{FIG_HEADS}}": fig_heads(), "{{FIG_FLOW}}": fig_flow(), "{{TABLE_OUTPUTS}}": table_outputs(),
    "{{SPLIT_JS}}": SPLIT_JS % (json.dumps(SPLIT_CAPS), json.dumps(SPLIT_BUG)),
    "{{HEADS_JS}}": HEADS_JS % json.dumps(HEADS),
    "{{H1_DOG}}": f3(A1[3][0]), "{{H2_RAN}}": f3(A2[3][1]), "{{S_DOG}}": f3(AS[3][0]),
    "{{OC}}": vec(OC[3]), "{{OS}}": vec(OS[3]),
}
for k, v in rep.items():
    assert k in PAGE, k
    PAGE = PAGE.replace(k, v)
import sys; sys.path.insert(0, "tools/notes")
from highlight import highlight
PAGE = highlight(PAGE)
open("inference/11-multi-head-attention.html", "w").write(PAGE)
print("built inference/11-multi-head-attention.html")
print("A1 it", [round(v, 4) for v in A1[3]], "A2 it", [round(v, 4) for v in A2[3]], "AS it", [round(v, 4) for v in AS[3]], "OC", OC[3], "OS", OS[3])

"""Builds inference/10-self-attention.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
Every number shown is computed here in plain Python (and was cross-checked with NumPy).
Usage (from the repo root): python3 tools/notes/note10.py"""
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

# ---------------------------------------------------------------- the worked example (plain Python)
TOK = ["dog", "ran", "because", "it"]
FEAT = ["noun", "animal", "action", "pronoun"]
X = [[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0.5, 0], [0, 0, 0, 1]]
WQ = [[0, 1], [0, 0], [1, 0], [2, 0]]
WK = [[1, 0], [1, 0], [0, 2], [0, 0]]
WV = [[0, 0], [1, 0], [0, 1], [0, 0]]
HD = 2

def mm(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]

def tr(a):
    return [list(r) for r in zip(*a)]

def softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]

Q, K, V = mm(X, WQ), mm(X, WK), mm(X, WV)
S = mm(Q, tr(K))
SS = [[v / math.sqrt(HD) for v in r] for r in S]
A = [softmax(r) for r in SS]
O = mm(A, V)
A_RAW = [softmax(r) for r in S]          # what you'd get without the scaling

def num(v, d=3):
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    if abs(v * 2 - round(v * 2)) < 1e-9:
        return f"{v:g}"
    return f"{v:.{d}f}"

def neg(s):
    return s.replace("-", "−")

# scaling demo: six real scores of one 64-number query against six keys (NumPy, seed 1, rounded)
RAW = [0.98, -9.35, 7.5, -4.77, 2.52, -5.8]

# ---------------------------------------------------------------- figure 1: the problem
def fig_problem():
    W, H = 1100, 352
    m = "arp"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Two sentences. In both, the token it starts with the same embedding vector, row 340 of the table. After attention, the it in the first sentence has borrowed from dog and the it in the second has borrowed from ball, so the two vectors differ.">', MARKER(m)]
    o.append(T(30, 30, "Before attention", "svg-faint", 12.5, "start"))
    o.append(T(640, 30, "After attention", "svg-faint", 12.5, "start"))
    o.append('<line x1="600" y1="20" x2="600" y2="316" class="a-grid" stroke-width="1.5"/>')

    def sentence(y, words, ref, refcls):
        x = 30
        cs = {}
        for w in words:
            wd = 14 + 9.2 * len(w)
            cls = "c-peach" if w == "it" else (refcls if w == ref else "c-cell")
            o.append(R(x, y, wd, 32, cls, 6))
            o.append(T(x + wd / 2, y + 21, w, "svg-mono", 13.5))
            cs[w] = (x, wd)
            x += wd + 8
        return cs

    def strip(x, y, classes, n=8, s=20):
        for i in range(n):
            o.append(R(x + i * (s + 3), y, s, s, classes[i % len(classes)], 3))

    rows = [(70, ["The", "dog", "ran", "because", "it", "was", "scared"], "dog", "c-mint", "the dog"),
            (226, ["The", "ball", "rolled", "because", "it", "was", "round"], "ball", "c-butter", "the ball")]
    for y, words, ref, refcls, meaning in rows:
        cs = sentence(y, words, ref, refcls)
        ix, iw = cs["it"]
        rx, rw = cs[ref]
        # arrow from "it" back to its referent, curving above the row
        sx, ex = ix + iw / 2, rx + rw / 2
        o.append(ARROW(f"M{sx:.1f} {y - 4} C{sx:.1f} {y - 34} {ex:.1f} {y - 34} {ex:.1f} {y - 6}", m))
        o.append(T((sx + ex) / 2, y - 30, "which word am I?", "svg-soft", 12.5))
        # same embedding under "it"
        o.append(T(ix + iw / 2, y + 56, "embedding of “it”", "svg-faint", 12))
        strip(ix + iw / 2 - 90, y + 66, ["c-peach"])
        o.append(T(ix + iw / 2 + 102, y + 81, "row 340", "svg-mono svg-soft", 12, "start"))
        # after attention
        o.append(ARROW(f"M{ix + iw / 2 + 168:.1f} {y + 76} C560 {y + 76} 600 {y + 16} 632 {y + 16}", m, 'stroke-dasharray="5 4"'))
        strip(640, y + 2, ["c-peach", refcls], s=28)
        o.append(T(640, y + 56, f"“it” now also carries {meaning}", "svg-text", 15, "start", 600))
        o.append(T(640, y + 78, f"part of its vector came from “{ref}”", "svg-soft", 13, "start"))
    o.append(T(30, 342, "The two “it” vectors start identical (an embedding is a table lookup, topic 7). Attention is the step that makes them different.", "svg-soft", 13, "start"))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 2: dot product as alignment
def fig_dot():
    W, H = 1100, 352
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Three panels. The same vector a = [2, 0] with a second vector b pointing the same way (dot product 2.8), at a right angle (0) and the opposite way (minus 2.8).">']
    defs = ('<defs>'
            '<marker id="dta" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--sky-strong)"/></marker>'
            '<marker id="dtb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--peach-strong)"/></marker>'
            '</defs>')
    o.append(defs)
    panels = [((1.4, 0.6), "point the same way", "2 × 1.4 + 0 × 0.6 = 2.8", "big and positive: a good match", "t-mint"),
              ((0, 1.5), "at a right angle", "2 × 0 + 0 × 1.5 = 0", "zero: unrelated", "svg-soft"),
              ((-1.4, 0.6), "point opposite ways", "2 × (−1.4) + 0 × 0.6 = −2.8", "negative: a bad match", "t-peach")]
    u = 70
    for i, ((bx, by), title, sum_, verdict, vcls) in enumerate(panels):
        cx = 185 + i * 365
        oy = 200
        ox = cx - 40
        o.append(T(cx, 34, title, "svg-text", 15, weight=600))
        o.append(f'<line x1="{ox - 150}" y1="{oy}" x2="{ox + 175}" y2="{oy}" class="a-grid" stroke-width="1.5"/>')
        o.append(f'<line x1="{ox}" y1="{oy + 30}" x2="{ox}" y2="{oy - 140}" class="a-grid" stroke-width="1.5"/>')
        o.append(f'<path d="M{ox} {oy} L{ox + 2 * u - 4} {oy}" style="stroke:var(--sky-strong)" stroke-width="3" marker-end="url(#dta)"/>')
        o.append(T(ox + 2 * u + 6, oy + 18, "a = [2, 0]", "t-sky svg-text", 13, "start", 600))
        ex, ey = ox + bx * u, oy - by * u
        o.append(f'<path d="M{ox} {oy} L{ex:.1f} {ey:.1f}" style="stroke:var(--peach-strong)" stroke-width="3" marker-end="url(#dtb)"/>')
        lab = neg(f"b = [{bx:g}, {by:g}]")
        o.append(T(ex + (8 if bx >= 0 else -8), ey - 8, lab, "t-peach svg-text", 13, "start" if bx >= 0 else "end", 600))
        o.append(T(cx, 262, "a · b = " + sum_, "svg-mono", 13.5))
        o.append(T(cx, 288, verdict, vcls + " svg-text", 13.5, weight=600))
        if i < 2:
            o.append(f'<line x1="{cx + 182}" y1="20" x2="{cx + 182}" y2="300" class="a-grid" stroke-width="1.5"/>')
    o.append(T(W / 2, 322, "Multiply matching numbers and add them up. The result is large when the two arrows point the same way, and it also grows with their lengths.", "svg-soft", 13))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 3 (widget): step-through of the worked example
STEP_W, STEP_H = 1100, 470
CW, CH, CG = 58, 32, 4

def step_layout():
    """Panel name -> (x, y, rows, cols)."""
    return {"X": (108, 92, 4, 4), "Q": (430, 92, 4, 2), "K": (600, 92, 4, 2), "V": (770, 92, 4, 2),
            "S": (108, 314, 4, 4), "SS": (392, 314, 4, 4), "A": (676, 314, 4, 4), "O": (960, 314, 4, 2)}

def fig_steps():
    L = step_layout()
    o = [f'<svg id="sa-svg" viewBox="0 0 {STEP_W} {STEP_H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Step-by-step attention on four tokens: the input X, then queries Q, keys K and values V, then the score table, the scaled scores, the weights after softmax, and the outputs.">']
    titles = {"X": "X: the 4 token vectors", "Q": "Q = X · Wq", "K": "K = X · Wk", "V": "V = X · Wv",
              "S": "scores = Q · Kᵀ", "SS": "÷ √2", "A": "weights = softmax per row", "O": "out = weights · V"}
    sub = {"X": "noun · animal · action · pronoun", "Q": "query: what I look for", "K": "key: what I offer",
           "V": "value: what I hand over", "S": "row looks at column", "SS": "scaled scores",
           "A": "each row adds to 1", "O": "[animal, action]"}
    for name, (x, y, r, c) in L.items():
        w = c * (CW + CG) - CG
        o.append(f'<g id="sa-p-{name}" class="sa-panel">')
        o.append(T(x + w / 2, y - 46, titles[name], "svg-text", 14, weight=600))
        o.append(T(x + w / 2, y - 28, sub[name], "svg-faint", 12))
        if name in ("S", "SS", "A"):
            for j in range(4):
                o.append(T(x + j * (CW + CG) + CW / 2, y - 8, TOK[j][:4] + ("." if len(TOK[j]) > 4 else ""), "svg-faint", 11.5))
        for i in range(r):
            for j in range(c):
                cx, cy = x + j * (CW + CG), y + i * (CH + CG)
                o.append(R(cx, cy, CW, CH, "c-cell", 5, f'id="sa-r-{name}-{i}-{j}"'))
                o.append(T(cx + CW / 2, cy + CH / 2 + 4.5, "", "svg-mono", 13, extra=f'id="sa-t-{name}-{i}-{j}"'))
        o.append("</g>")
    for i, t in enumerate(TOK):
        for y0 in (92, 314):
            o.append(T(98, y0 + i * (CH + CG) + CH / 2 + 4.5, t, "svg-mono", 13, "end"))
    # operator glyphs between panels
    o.append(T(385, 92 + 70, "→", "svg-faint", 22))
    o.append(T(361, 314 + 70, "→", "svg-faint", 22))
    o.append(T(645, 314 + 70, "→", "svg-faint", 22))
    o.append(T(929, 314 + 70, "→", "svg-faint", 22))
    o.append('<line x1="20" y1="250" x2="1080" y2="250" class="a-grid" stroke-width="1.5"/>')
    o.append("</svg>")
    return "".join(o)

def step_data():
    def fmt(M, d=3):
        return [[neg(num(v, d)) for v in r] for r in M]
    return {"X": fmt(X), "Q": fmt(Q), "K": fmt(K), "V": fmt(V), "S": fmt(S),
            "SS": fmt(SS), "A": fmt(A), "O": fmt(O), "Aval": [[round(v, 4) for v in r] for r in A]}

def step_captions():
    a = A[3]
    return [
        "<b>Start.</b> Four tokens, each a vector of 4 numbers: these are the rows of X. We gave the columns made-up meanings (noun, animal, action, pronoun) so you can follow along. Real embeddings have 768 learned numbers with no labels.",
        f"<b>Queries.</b> Each token multiplies its row by Wq. “it” is [0, 0, 0, 1], so its query is just the pronoun row of Wq: <b>[{num(Q[3][0])}, {num(Q[3][1])}]</b>. Read it as “I am looking for a noun”.",
        f"<b>Keys.</b> The same rows times Wk. “dog” offers [{num(K[0][0])}, {num(K[0][1])}] (“I am a noun”), “ran” offers [{num(K[1][0])}, {num(K[1][1])}] (“I am an action”), and “it” offers [0, 0], nothing.",
        f"<b>Values.</b> The same rows times Wv. A value is what a token hands over if someone picks it; here its two numbers mean [animal, action]. “dog” hands over [{num(V[0][0])}, {num(V[0][1])}].",
        f"<b>Scores for “it”.</b> Its query [2, 0] is dotted with every key. dog: 2 × 2 + 0 × 0 = <b>{num(S[3][0])}</b>. ran: 2 × 0 + 0 × 2 = {num(S[3][1])}. because: {num(S[3][2])}. it: {num(S[3][3])}. The biggest score marks the best match.",
        "<b>All scores at once.</b> Every token does the same with its own query. That is one matrix multiply, Q · Kᵀ, which gives a 4 × 4 table: the row is the token doing the looking, the column is the token being looked at.",
        f"<b>Scale.</b> Divide every score by √hd, where hd = 2 is the number of values in each query and key. √2 ≈ 1.414, so 4 becomes <b>{SS[3][0]:.3f}</b>. Section 07 explains why.",
        f"<b>Softmax, row by row.</b> Each row becomes positive weights that add up to 1 (topic 4). “it” gives <b>{a[0]:.3f}</b> to dog and {a[1]:.3f} to each of the other three. Even a score of 0 keeps a little weight.",
        f"<b>Output of “it”.</b> Blend the values with its weights: {a[0]:.3f} × [1, 0] + {a[1]:.3f} × [0, 1] + {a[2]:.3f} × [0, 0.5] + {a[3]:.3f} × [0, 0] = <b>[{O[3][0]:.3f}, {O[3][1]:.3f}]</b>. “it” now carries dog's animal signal.",
        "<b>Every output.</b> All rows at once: out = weights · V, one more matrix multiply. Each token's new vector is a mix of everyone's values, using its own row of weights. That is the whole of self-attention.",
    ]

STEP_JS = """
(function () {
  const D = %s, CAP = %s, TOK = %s;
  const svg = document.getElementById('sa-svg'), cap = document.getElementById('sa-cap');
  const prev = document.getElementById('sa-prev'), next = document.getElementById('sa-next'), play = document.getElementById('sa-play');
  const cnt = document.getElementById('sa-count');
  const DIMS = {X: [4, 4], Q: [4, 2], K: [4, 2], V: [4, 2], S: [4, 4], SS: [4, 4], A: [4, 4], O: [4, 2]};
  let step = 0, timer = null;
  const all = (name, f) => { const [r, c] = DIMS[name]; for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) f(i, j); };
  function shown(name, i, s) {
    // which cells hold a number at step s
    if (name === 'X') return true;
    if (name === 'Q') return s >= 1; if (name === 'K') return s >= 2; if (name === 'V') return s >= 3;
    if (name === 'S') return s >= 5 || (s === 4 && i === 3);
    if (name === 'SS') return s >= 6; if (name === 'A') return s >= 7;
    if (name === 'O') return s >= 9 || (s === 8 && i === 3);
  }
  function hot(name, i, s) {
    // cells being used (mint) or produced (peach) at step s
    const P = 'c-peach', M = 'c-mint';
    if (s === 1) return name === 'Q' ? P : name === 'X' ? M : null;
    if (s === 2) return name === 'K' ? P : name === 'X' ? M : null;
    if (s === 3) return name === 'V' ? P : name === 'X' ? M : null;
    if (s === 4) return (name === 'S' && i === 3) ? P : (name === 'Q' && i === 3) || name === 'K' ? M : null;
    if (s === 5) return name === 'S' ? P : (name === 'Q' || name === 'K') ? M : null;
    if (s === 6) return name === 'SS' ? P : name === 'S' ? M : null;
    if (s === 7) return name === 'A' ? (i === 3 ? P : null) : (name === 'SS' && i === 3) ? M : null;
    if (s === 8) return (name === 'O' && i === 3) ? P : (name === 'A' && i === 3) || name === 'V' ? M : null;
    if (s === 9) return name === 'O' ? P : (name === 'A' || name === 'V') ? M : null;
    return null;
  }
  function draw() {
    Object.keys(DIMS).forEach(name => {
      all(name, (i, j) => {
        const r = document.getElementById(`sa-r-${name}-${i}-${j}`), t = document.getElementById(`sa-t-${name}-${i}-${j}`);
        const on = shown(name, i, step), h = hot(name, i, step);
        t.textContent = on ? D[name][i][j] : '';
        r.setAttribute('class', h || 'c-cell');
        r.style.fillOpacity = '';
        if (name === 'A' && on && !h) { r.setAttribute('class', 'c-sky'); r.style.fillOpacity = (0.12 + 0.88 * D.Aval[i][j]).toFixed(2); }
      });
    });
    cap.innerHTML = CAP[step];
    cnt.textContent = `Step ${step + 1} of ${CAP.length}`;
    prev.disabled = step === 0; next.disabled = step === CAP.length - 1;
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; play.textContent = 'Play'; } }
  prev.addEventListener('click', () => { stop(); if (step > 0) { step--; draw(); } });
  next.addEventListener('click', () => { stop(); if (step < CAP.length - 1) { step++; draw(); } });
  play.addEventListener('click', () => {
    if (timer) { stop(); return; }
    if (step === CAP.length - 1) step = 0;
    draw(); play.textContent = 'Pause';
    timer = setInterval(() => { if (step < CAP.length - 1) { step++; draw(); } else stop(); }, 3200);
  });
  draw();
})();
"""

# ---------------------------------------------------------------- figure 4 (widget): drag the query
PL = {"ox": 190, "oy": 268, "u": 76, "xmin": -2, "xmax": 3, "ymin": -2, "ymax": 3}

def fig_explorer():
    W, H = 1100, 440
    u, ox, oy = PL["u"], PL["ox"], PL["oy"]
    o = [f'<svg id="qx-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="A plane with the four keys drawn as arrows and the selected query drawn as an arrow you can drag. On the right, the score, scaled score and attention weight of each key, and the token\'s new vector.">']
    o.append('<defs>'
             '<marker id="qxk" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--mint-strong)"/></marker>'
             '<marker id="qxq" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--peach-strong)"/></marker>'
             '</defs>')
    x0, x1 = ox + PL["xmin"] * u, ox + PL["xmax"] * u
    y0, y1 = oy - PL["ymax"] * u, oy - PL["ymin"] * u
    o.append(R(x0, y0, x1 - x0, y1 - y0, "c-cell", 8, 'id="qx-plane" style="cursor:crosshair"'))
    for k in range(PL["xmin"], PL["xmax"] + 1):
        o.append(f'<line x1="{ox + k * u}" y1="{y0}" x2="{ox + k * u}" y2="{y1}" class="a-grid" pointer-events="none"/>')
        if k:
            o.append(T(ox + k * u, oy + 16, neg(str(k)), "svg-faint", 11, extra='pointer-events="none"'))
    for k in range(PL["ymin"], PL["ymax"] + 1):
        o.append(f'<line x1="{x0}" y1="{oy - k * u}" x2="{x1}" y2="{oy - k * u}" class="a-grid" pointer-events="none"/>')
        if k:
            o.append(T(ox - 8, oy - k * u + 4, neg(str(k)), "svg-faint", 11, "end", extra='pointer-events="none"'))
    o.append(f'<line x1="{x0}" y1="{oy}" x2="{x1}" y2="{oy}" class="a-line" pointer-events="none"/>')
    o.append(f'<line x1="{ox}" y1="{y0}" x2="{ox}" y2="{y1}" class="a-line" pointer-events="none"/>')
    o.append(T(x1 - 4, oy - 8, "dim 1", "svg-faint", 11.5, "end", extra='pointer-events="none"'))
    o.append(T(ox + 8, y0 + 16, "dim 2", "svg-faint", 11.5, "start", extra='pointer-events="none"'))
    # keys
    offs = {0: (8, 18, "start"), 1: (10, 4, "start"), 2: (-10, 4, "end"), 3: (-10, 22, "end")}
    for j, t in enumerate(TOK):
        kx, ky = K[j]
        ex, ey = ox + kx * u, oy - ky * u
        if kx == 0 and ky == 0:
            o.append(f'<circle cx="{ox}" cy="{oy}" r="5" style="fill:var(--mint-strong)" pointer-events="none"/>')
        else:
            o.append(f'<path d="M{ox} {oy} L{ex - (4 if kx else 0):.1f} {ey + (4 if ky else 0):.1f}" style="stroke:var(--mint-strong)" stroke-width="3" marker-end="url(#qxk)" pointer-events="none"/>')
        dx, dy, an = offs[j]
        o.append(T(ex + dx, ey + dy, f"key of {t}", "t-mint svg-text", 12, an, 600, 'pointer-events="none"'))
    # query
    o.append(f'<path id="qx-qline" d="" style="stroke:var(--peach-strong)" stroke-width="3.5" marker-end="url(#qxq)" pointer-events="none"/>')
    o.append(f'<circle id="qx-handle" cx="{ox}" cy="{oy}" r="11" class="c-peach" style="cursor:grab"/>')
    o.append(T(0, 0, "", "t-peach svg-text", 13, "start", 600, 'id="qx-qlab" pointer-events="none"'))
    # right side: per-key rows
    bx = 600
    o.append(T(470, 40, "key", "svg-faint", 12, "start"))
    o.append(T(540, 40, "score q · k", "svg-faint", 12, "start"))
    o.append(T(bx + 60, 40, "attention weight (after ÷ √2 and softmax)", "svg-faint", 12, "start"))
    for j, t in enumerate(TOK):
        y = 64 + j * 62
        o.append(T(470, y + 20, t, "svg-mono", 14, "start", 600))
        o.append(T(470, y + 38, f"[{num(K[j][0])}, {num(K[j][1])}]", "svg-faint", 11.5, "start"))
        o.append(T(598, y + 26, "", "svg-mono", 14, "end", extra=f'id="qx-s{j}"'))
        o.append(R(bx + 60, y + 8, 0, 24, "c-sky", 4, f'id="qx-b{j}"'))
        o.append(T(bx + 68, y + 25, "", "svg-mono", 13, "start", extra=f'id="qx-w{j}"'))
    o.append(f'<line x1="470" y1="322" x2="1080" y2="322" class="a-grid" stroke-width="1.5"/>')
    o.append(T(470, 350, "", "svg-text", 14, "start", 600, 'id="qx-out1"'))
    o.append(T(470, 374, "", "svg-soft", 13, "start", extra='id="qx-out2"'))
    o.append(T(470, 398, "", "svg-soft", 13, "start", extra='id="qx-out3"'))
    o.append("</svg>")
    return "".join(o)

EXPLORER_JS = """
(function () {
  const TOK = %s, Q = %s, K = %s, V = %s, P = %s;
  const svg = document.getElementById('qx-svg'), handle = document.getElementById('qx-handle');
  const line = document.getElementById('qx-qline'), qlab = document.getElementById('qx-qlab');
  const f = (v, d) => (Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v).toFixed(d).replace('-', '\\u2212');
  let q = Q[3].slice(), who = 3, dragging = false;
  const toPx = (x, y) => [P.ox + x * P.u, P.oy - y * P.u];
  function draw() {
    const [hx, hy] = toPx(q[0], q[1]);
    handle.setAttribute('cx', hx.toFixed(1)); handle.setAttribute('cy', hy.toFixed(1));
    const len = Math.hypot(hx - P.ox, hy - P.oy), sh = len > 14 ? 12 / len : 0;
    line.setAttribute('d', len > 14 ? `M${P.ox} ${P.oy} L${(hx - (hx - P.ox) * sh).toFixed(1)} ${(hy - (hy - P.oy) * sh).toFixed(1)}` : '');
    const right = q[0] > 1.4; qlab.setAttribute('text-anchor', right ? 'end' : 'start'); qlab.setAttribute('x', (hx + (right ? -14 : 16)).toFixed(1)); qlab.setAttribute('y', (hy - 16).toFixed(1));
    qlab.textContent = `query [${f(q[0], 1)}, ${f(q[1], 1)}]`;
    const s = K.map(k => q[0] * k[0] + q[1] * k[1]);
    const z = s.map(v => v / Math.SQRT2), m = Math.max(...z);
    const e = z.map(v => Math.exp(v - m)), sum = e.reduce((a, b) => a + b, 0), w = e.map(v => v / sum);
    const wmax = Math.max(...w), tops = w.map((v, j) => j).filter(j => w[j] > wmax - 1e-9);
    w.forEach((v, j) => {
      document.getElementById('qx-s' + j).textContent = f(s[j], 2);
      const b = document.getElementById('qx-b' + j), wd = Math.max(v * 380, 2);
      b.setAttribute('width', wd.toFixed(1)); b.setAttribute('class', tops.includes(j) && tops.length < 4 ? 'c-mint' : 'c-sky');
      const t = document.getElementById('qx-w' + j); t.setAttribute('x', (P.bx + wd + 8).toFixed(1)); t.textContent = f(v, 3);
    });
    const out = [0, 1].map(d => w.reduce((a, v, j) => a + v * V[j][d], 0));
    const label = who === null ? 'your query' : `\\u201c${TOK[who]}\\u201d`;
    document.getElementById('qx-out1').textContent = `New vector for ${label} = [animal ${f(out[0], 3)}, action ${f(out[1], 3)}]`;
    document.getElementById('qx-out2').textContent = 'It is the weights times the values: ' + w.map((v, j) => `${f(v, 2)}\\u00d7[${V[j].join(', ')}]`).join(' + ');
    const q3 = tops.map(j => `\\u201c${TOK[j]}\\u201d`);
    document.getElementById('qx-out3').textContent = tops.length === 4 ? 'All four keys get the same score, so the weights are an even 0.25 each.'
      : tops.length === 1 ? `Most weight goes to ${q3[0]}, the key with the biggest dot product with this query.`
      : `The most weight is shared equally by ${q3.slice(0, -1).join(', ')} and ${q3[q3.length - 1]}, whose dot products with this query are tied.`;
    document.querySelectorAll('.qx-tok').forEach(btn => btn.classList.toggle('on', +btn.dataset.i === who));
  }
  function setFromEvent(ev) {
    const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    const x = Math.round(((p.x - P.ox) / P.u) * 10) / 10, y = Math.round(((P.oy - p.y) / P.u) * 10) / 10;
    q = [Math.min(P.xmax, Math.max(P.xmin, x)), Math.min(P.ymax, Math.max(P.ymin, y))];
    who = null;
    TOK.forEach((t, i) => { if (Q[i][0] === q[0] && Q[i][1] === q[1]) who = i; });
    draw();
  }
  const start = ev => { dragging = true; handle.style.cursor = 'grabbing'; svg.setPointerCapture && svg.setPointerCapture(ev.pointerId); setFromEvent(ev); ev.preventDefault(); };
  handle.addEventListener('pointerdown', start);
  document.getElementById('qx-plane').addEventListener('pointerdown', start);
  svg.addEventListener('pointermove', ev => { if (dragging) setFromEvent(ev); });
  const end = () => { dragging = false; handle.style.cursor = 'grab'; };
  svg.addEventListener('pointerup', end); svg.addEventListener('pointercancel', end);
  document.querySelectorAll('.qx-tok').forEach(btn => btn.addEventListener('click', () => { who = +btn.dataset.i; q = Q[who].slice(); draw(); }));
  draw();
})();
"""

# ---------------------------------------------------------------- figure 5: shapes for one GPT-2 head
def fig_shapes():
    W, H = 1100, 400
    m = "ars"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Shapes through one GPT-2 attention head: x of shape T by 768 is multiplied by three 768 by 64 matrices to give Q, K and V of shape T by 64. Q times K transposed gives a T by T score table, which is divided by 8 and softmaxed row by row, then multiplied by V to give an output of T by 64.">', MARKER(m)]
    o.append(T(W / 2, 26, "One of GPT-2's 12 attention heads, for a prompt of T tokens", "svg-text", 15, weight=600))
    o.append(R(40, 60, 120, 300, "c-cell", 8))
    o.append(T(100, 200, "x", "svg-text", 20, weight=600))
    o.append(T(100, 224, "(T, 768)", "svg-mono", 13))
    o.append(T(100, 246, "one row", "svg-soft", 12))
    o.append(T(100, 262, "per token", "svg-soft", 12))
    lanes = [("Q", "query", 100, "c-peach"), ("K", "key", 210, "c-mint"), ("V", "value", 320, "c-butter")]
    for name, word, y, cls in lanes:
        o.append(ARROW(f"M162 {y} H284", m))
        o.append(T(223, y - 9, f"· W{name.lower()}", "svg-mono svg-soft", 12.5))
        o.append(R(288, y - 32, 92, 64, cls, 6))
        o.append(T(334, y - 6, name, "svg-text", 17, weight=600))
        o.append(T(334, y + 14, "(T, 64)", "svg-mono", 12))
        o.append(T(334, y + 48, word, "svg-faint", 12))
    o.append(T(223, 384, "each W is (768, 64)", "svg-faint", 12))
    # scores
    o.append(ARROW("M382 100 C420 100 430 140 466 140", m))
    o.append(ARROW("M382 210 C420 210 430 170 466 168", m))
    o.append(R(470, 105, 130, 100, "c-sky", 8))
    o.append(T(535, 136, "Q · Kᵀ", "svg-mono", 13))
    o.append(T(535, 160, "scores", "svg-text", 15, weight=600))
    o.append(T(535, 182, "(T, T)", "svg-mono", 13))
    o.append(T(535, 226, "(T, 64) · (64, T)", "svg-faint", 12))
    o.append(ARROW("M602 155 H656", m))
    o.append(T(629, 145, "÷ 8", "svg-mono svg-soft", 13))
    o.append(R(660, 105, 130, 100, "c-sky", 8))
    o.append(T(725, 140, "weights", "svg-text", 15, weight=600))
    o.append(T(725, 162, "(T, T)", "svg-mono", 13))
    o.append(T(725, 184, "softmax per row", "svg-soft", 12))
    o.append(T(725, 226, "row i: how much token i", "svg-faint", 12))
    o.append(T(725, 242, "takes from each token", "svg-faint", 12))
    o.append(ARROW("M792 155 H876", m))
    o.append(T(834, 145, "· V", "svg-mono svg-soft", 13))
    o.append(ARROW("M382 320 H926 V190", m))
    o.append(R(880, 123, 92, 64, "c-peach", 6))
    o.append(T(926, 150, "out", "svg-text", 15, weight=600))
    o.append(T(926, 170, "(T, 64)", "svg-mono", 12))
    o.append(T(660, 312, "(T, T) · (T, 64)", "svg-faint", 12))
    o.append(T(986, 150, "a new 64-number", "svg-soft", 12.5, "start"))
    o.append(T(986, 168, "vector per token", "svg-soft", 12.5, "start"))
    o.append(T(946, 262, "12 heads × 64 = 768.", "svg-soft", 12.5, "start"))
    o.append(T(946, 280, "Putting them back", "svg-soft", 12.5, "start"))
    o.append(T(946, 298, "together is topic 11.", "svg-soft", 12.5, "start"))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 6 (widget): the scaling slider
def fig_scale():
    W, H = 1100, 300
    o = [f'<svg id="sc-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Six attention weights as bars. Without scaling one bar takes almost everything; dividing the scores by 8 spreads the weight.">']
    o.append(T(W / 2, 26, "", "svg-text", 15, weight=600, extra='id="sc-title"'))
    base, top = 230, 60
    o.append(f'<line x1="120" y1="{base}" x2="1040" y2="{base}" class="a-line"/>')
    for k in range(6):
        x = 150 + k * 150
        o.append(R(x, base, 90, 0, "c-sky", 4, f'id="sc-b{k}"'))
        o.append(T(x + 45, base - 8, "", "svg-mono", 14, extra=f'id="sc-v{k}"'))
        o.append(T(x + 45, base + 22, f"key {k + 1}", "svg-soft", 12.5))
        o.append(T(x + 45, base + 42, "score " + neg(f"{RAW[k]:.2f}"), "svg-mono svg-faint", 12))
        o.append(T(x + 45, base + 60, "", "svg-mono svg-faint", 12, extra=f'id="sc-z{k}"'))
    o.append("</svg>")
    return "".join(o)

SCALE_JS = """
(function () {
  const RAW = %s, BH = 170, BASE = 230;
  const sl = document.getElementById('sc-slider'), lab = document.getElementById('sc-val'), out = document.getElementById('sc-readout');
  const f = (v, d) => v.toFixed(d).replace('-', '\\u2212');
  function draw() {
    const s = +sl.value;
    const z = RAW.map(v => v / s), m = Math.max(...z);
    const e = z.map(v => Math.exp(v - m)), sum = e.reduce((a, b) => a + b, 0), p = e.map(v => v / sum);
    const top = p.indexOf(Math.max(...p));
    p.forEach((v, k) => {
      const b = document.getElementById('sc-b' + k), h = Math.max(v * BH, 1);
      b.setAttribute('y', (BASE - h).toFixed(1)); b.setAttribute('height', h.toFixed(1));
      b.setAttribute('class', k === top ? 'c-mint' : 'c-sky');
      const t = document.getElementById('sc-v' + k); t.setAttribute('y', (BASE - h - 8).toFixed(1)); t.textContent = f(v, 3);
      document.getElementById('sc-z' + k).textContent = '\\u00f7 ' + f(s, 1) + ' = ' + f(z[k], 2);
    });
    lab.textContent = f(s, 1);
    const note = s === 1 ? 'no scaling' : s === 8 ? 'GPT-2: \\u221a64 = 8' : '';
    document.getElementById('sc-title').textContent = 'Attention weights when the scores are divided by ' + f(s, 1) + (note ? ' (' + note + ')' : '');
    out.innerHTML = `largest weight = <b>${f(p[top], 3)}</b> on key ${top + 1} \\u00b7 the other five keys share ${f(1 - p[top], 3)}`;
  }
  sl.addEventListener('input', draw);
  draw();
})();
"""

# ---------------------------------------------------------------- tables computed here
def table_example():
    head = "<tr><th>Token</th>" + "".join(f'<th class="num">{f}</th>' for f in FEAT) + "<th>What we mean by it</th></tr>"
    why = ["an animal and a thing", "an action word", "a joining word, a little action-like", "a pronoun: a word that points at another word"]
    rows = "".join(f'<tr><td class="mono">{t}</td>' + "".join(f'<td class="num mono">{num(v)}</td>' for v in X[i]) + f"<td>{why[i]}</td></tr>" for i, t in enumerate(TOK))
    return '<table class="tbl">' + head + rows + "</table>"

def wmat(name, M, cols):
    head = f'<tr><th>{name}</th>' + "".join(f'<th class="num">{c}</th>' for c in cols) + "</tr>"
    rows = "".join(f'<tr><td class="mono">{FEAT[i]}</td>' + "".join(f'<td class="num mono">{num(v)}</td>' for v in r) + "</tr>" for i, r in enumerate(M))
    return f'<table class="tbl wm">{head}{rows}</table>'

def table_weights():
    return ('<div class="wgrid">'
            + wmat("Wq (4 × 2)", WQ, ["wants noun", "wants action"])
            + wmat("Wk (4 × 2)", WK, ["is noun", "is action"])
            + wmat("Wv (4 × 2)", WV, ["animal", "action"])
            + "</div>")

# ---------------------------------------------------------------- assemble
PAGE = open("tools/notes/note10_body.html").read()
rep = {
    "{{FIG_PROBLEM}}": fig_problem(), "{{FIG_DOT}}": fig_dot(), "{{FIG_STEPS}}": fig_steps(),
    "{{FIG_EXPLORER}}": fig_explorer(), "{{FIG_SHAPES}}": fig_shapes(), "{{FIG_SCALE}}": fig_scale(),
    "{{TABLE_EXAMPLE}}": table_example(), "{{TABLE_WEIGHTS}}": table_weights(),
    "{{STEP_JS}}": STEP_JS % (json.dumps(step_data()), json.dumps(step_captions()), json.dumps(TOK)),
    "{{EXPLORER_JS}}": EXPLORER_JS % (json.dumps(TOK), json.dumps(Q), json.dumps(K), json.dumps(V), json.dumps({**PL, "bx": 600 + 60})),
    "{{SCALE_JS}}": SCALE_JS % json.dumps(RAW),
    "{{IT_W}}": f"{A[3][0]:.3f}", "{{IT_W_OTHER}}": f"{A[3][1]:.3f}", "{{IT_OUT}}": f"[{O[3][0]:.3f}, {O[3][1]:.3f}]",
    "{{IT_W_RAW}}": f"{A_RAW[3][0]:.3f}", "{{RAN_W}}": f"{A[1][0]:.3f}",
}
for k, v in rep.items():
    assert k in PAGE, k
    PAGE = PAGE.replace(k, v)
import sys; sys.path.insert(0, "tools/notes")
from highlight import highlight
PAGE = highlight(PAGE)
open("inference/10-self-attention.html", "w").write(PAGE)
print("built inference/10-self-attention.html")
print("A row it", [round(v, 4) for v in A[3]], "O it", [round(v, 4) for v in O[3]], "raw it", [round(v, 4) for v in A_RAW[3]])

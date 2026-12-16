"""Builds inference/13-positional-encodings.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
GPT-2 numbers come from tools/notes/note13_gpt2.json, which was extracted from
openai-community/gpt2 model.safetensors (wte rows for 10 token IDs, the first 8 columns of wpe,
row norms, a sampled cosine-similarity matrix and three wpe columns) and checked bit-for-bit
against the golden file's hidden.0 (wte[id] + wpe[pos]).
Usage (from the repo root): python3 tools/notes/note13.py"""
import json, math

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

D = json.load(open("tools/notes/note13_gpt2.json"))

# ---------------------------------------------------------------- the toy attention layer used by the shuffle demo
X = [[1.0, 0.2, 0.0, 0.5],   # dog
     [0.0, 1.0, 0.6, 0.1],   # bites
     [0.2, 0.1, 1.0, 0.8]]   # man
A = [[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]]
B = [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 1, 0], [1, 0, 0, 1]]
WQ = [[1.6 * v for v in r] for r in A]
WK = [[1.6 * v for v in r] for r in B]
WV = [[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 0, 0], [0, 0, 1, 1]]

def mm(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]

def pe(pos, d):
    out = []
    for i in range(0, d, 2):
        a = pos / 10000 ** (i / d)
        out += [math.sin(a), math.cos(a)]
    return out

def attend(x):
    q, k, v = mm(x, WQ), mm(x, WK), mm(x, WV)
    s = [[sum(a * b for a, b in zip(qi, kj)) / 2 for kj in k] for qi in q]
    p = []
    for r in s:
        m = max(r); e = [math.exp(t - m) for t in r]; z = sum(e); p.append([t / z for t in e])
    return mm(p, v)

OUT = attend(X)
OUT_P = attend([X[2], X[1], X[0]])
# cross-check against the NumPy run
assert [round(v, 3) for v in OUT[0]] == [0.873, 1.285, 0.987, 0.575]
assert [round(v, 3) for v in OUT_P[2]] == [0.873, 1.285, 0.987, 0.575]
XP = [[a + b for a, b in zip(X[i], pe(i, 4))] for i in range(3)]
assert [round(v, 3) for v in attend(XP)[0]] == [1.481, 1.835, 2.496, 2.142]
assert [round(v, 3) for v in pe(1, 8)] == [0.841, 0.54, 0.1, 0.995, 0.01, 1.0, 0.001, 1.0]

# ---------------------------------------------------------------- widget 1: shuffle the sentence
SH_W, SH_SLOT0, SH_SLOTW = 1100, 210, 300

def fig_shuffle():
    W, H = SH_W, 330
    o = [f'<svg id="sh-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Three tokens, dog, bites and man, each with the output vector a toy attention layer gives it. Shuffling the order moves the tokens, and each output moves with its token unchanged.">']
    for p in range(3):
        cx = SH_SLOT0 + p * SH_SLOTW
        o.append(T(cx, 26, f"position {p}", "svg-faint", 13))
    o.append(T(30, 66, "token", "svg-faint", 12.5, "start"))
    o.append(T(30, 170, "its output", "svg-faint", 12.5, "start"))
    o.append(T(30, 188, "from attention", "svg-faint", 12.5, "start"))
    o.append(T(30, 206, "(4 numbers)", "svg-faint", 12.5, "start"))
    o.append(f'<line x1="70" y1="272" x2="1060" y2="272" class="a-grid"/>')
    names = ["dog", "bites", "man"]
    for k, nm in enumerate(names):
        o.append(f'<g id="sh-g{k}" class="sh-g" transform="translate({SH_SLOT0 + k * SH_SLOTW},0)">')
        o.append(R(-70, 44, 140, 40, "c-sky", 8))
        o.append(T(0, 70, nm, "svg-mono", 16, weight=600))
        for b in range(4):
            bx = -78 + b * 40
            o.append(R(bx, 252, 34, 20, "c-mint", 3, f'id="sh-b{k}{b}"'))
            o.append(T(bx + 17, 292, "", "svg-mono", 12.5, extra=f'id="sh-n{k}{b}"'))
        o.append("</g>")
    o.append(T(W / 2, 322, "", "svg-soft", 14, extra='id="sh-sent"'))
    o.append("</svg>")
    return "".join(o)

SHUF_JS = """
(function () {
  const X = %s, WQ = %s, WK = %s, WV = %s, S0 = %d, SW = %d;
  const names = ['dog', 'bites', 'man'];
  const orders = [[0,1,2],[2,1,0],[1,0,2],[1,2,0],[2,0,1],[0,2,1]];
  const svg = document.getElementById('sh-svg'), btn = document.getElementById('sh-btn'), chk = document.getElementById('sh-pos');
  const out = document.getElementById('sh-out');
  const mm = (a, b) => a.map(r => b[0].map((_, j) => r.reduce((s, v, k) => s + v * b[k][j], 0)));
  const pe = (p, d) => { const o = []; for (let i = 0; i < d; i += 2) { const a = p / Math.pow(10000, i / d); o.push(Math.sin(a), Math.cos(a)); } return o; };
  function attend(x) {
    const q = mm(x, WQ), k = mm(x, WK), v = mm(x, WV);
    const p = q.map(qi => { const s = k.map(kj => qi.reduce((t, a, i) => t + a * kj[i], 0) / 2); const m = Math.max(...s); const e = s.map(t => Math.exp(t - m)); const z = e.reduce((a, b) => a + b, 0); return e.map(t => t / z); });
    return mm(p, v);
  }
  function outputs(order, usePos) {
    const x = order.map((tok, p) => usePos ? X[tok].map((v, i) => v + pe(p, 4)[i]) : X[tok].slice());
    const y = attend(x), res = [];
    order.forEach((tok, p) => { res[tok] = y[p]; });
    return res;
  }
  const f = v => v.toFixed(2);
  let idx = 0;
  function draw() {
    const order = orders[idx], usePos = chk.checked;
    const y = outputs(order, usePos), base = outputs(orders[0], usePos);
    order.forEach((tok, p) => { svg.querySelector('#sh-g' + tok).setAttribute('transform', 'translate(' + (S0 + p * SW) + ',0)'); });
    for (let k = 0; k < 3; k++) for (let b = 0; b < 4; b++) {
      const v = y[k][b], h = Math.max(2, v / 3 * 150);
      const r = svg.querySelector('#sh-b' + k + b);
      r.setAttribute('y', (272 - h).toFixed(1)); r.setAttribute('height', h.toFixed(1));
      svg.querySelector('#sh-n' + k + b).textContent = f(v);
    }
    svg.querySelector('#sh-sent').textContent = 'Sentence: \\u201c' + order.map(t => names[t]).join(' ') + '\\u201d' + (usePos ? ' (with position vectors added)' : ' (no position information)');
    const same = y[0].every((v, i) => Math.abs(v - base[0][i]) < 1e-9);
    const vec = a => '[' + a.map(f).join(', ') + ']';
    if (idx === 0) out.innerHTML = 'Original order. Output of \\u201cdog\\u201d: <b>' + vec(y[0]) + '</b>. Press Shuffle to reorder.';
    else if (same) out.innerHTML = '\\u201cdog\\u201d is now at position ' + order.indexOf(0) + '. Its output is <b>' + vec(y[0]) + '</b>: <b>exactly the same</b> as in the original order. The layer cannot tell.';
    else out.innerHTML = '\\u201cdog\\u201d is now at position ' + order.indexOf(0) + '. Its output changed from ' + vec(base[0]) + ' to <b>' + vec(y[0]) + '</b>. With positions added, order matters.';
  }
  btn.addEventListener('click', () => { idx = (idx + 1) %% orders.length; draw(); });
  chk.addEventListener('change', draw);
  draw();
})();
""" % (json.dumps(X), json.dumps(WQ), json.dumps(WK), json.dumps(WV), SH_SLOT0, SH_SLOTW)

# ---------------------------------------------------------------- figure: token + position = input vector (shapes)
def fig_flow():
    W, H = 1100, 330
    m = "arf"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="GPT-2 input: token IDs look up rows of wte, positions 0 to T minus 1 look up rows of wpe, the two (T, 768) matrices are added, giving hidden state 0, which goes into block 1.">', MARKER(m)]
    # top lane: tokens
    o.append(R(30, 50, 200, 56, "c-cell", 8)); o.append(T(130, 74, "token IDs", "svg-text", 14, weight=600)); o.append(T(130, 94, "[2437, 389, 345, 30]", "svg-mono", 12.5))
    o.append(ARROW("M232 78 H300", m)); o.append(T(266, 68, "(T,)", "svg-mono", 12))
    o.append(R(304, 50, 220, 56, "c-sky", 8)); o.append(T(414, 74, "look up rows of wte", "svg-text", 14, weight=600)); o.append(T(414, 94, "wte: (50257, 768)", "svg-mono", 12.5))
    o.append(ARROW("M526 78 H600 L668 140", m)); o.append(T(560, 68, "(T, 768)", "svg-mono", 12))
    # bottom lane: positions
    o.append(R(30, 196, 200, 56, "c-cell", 8)); o.append(T(130, 220, "positions", "svg-text", 14, weight=600)); o.append(T(130, 240, "[0, 1, 2, 3]", "svg-mono", 12.5))
    o.append(ARROW("M232 224 H300", m)); o.append(T(266, 214, "(T,)", "svg-mono", 12))
    o.append(R(304, 196, 220, 56, "c-butter", 8)); o.append(T(414, 220, "look up rows of wpe", "svg-text", 14, weight=600)); o.append(T(414, 240, "wpe: (1024, 768)", "svg-mono", 12.5))
    o.append(ARROW("M526 224 H600 L668 170", m)); o.append(T(560, 244, "(T, 768)", "svg-mono", 12))
    # plus
    o.append(f'<circle cx="694" cy="155" r="24" class="c-mint"/>'); o.append(T(694, 164, "+", "svg-text", 26, weight=600))
    o.append(T(694, 206, "add, number by number", "svg-soft", 12.5))
    o.append(ARROW("M720 155 H800", m)); o.append(T(760, 145, "(T, 768)", "svg-mono", 12))
    o.append(R(804, 120, 120, 70, "c-mint", 10)); o.append(T(864, 150, "hidden 0", "svg-text", 14, weight=600)); o.append(T(864, 172, "golden hidden.0", "svg-soft", 12))
    o.append(ARROW("M926 155 H980", m))
    o.append(R(984, 120, 90, 70, "c-sky", 10)); o.append(T(1029, 150, "block 1", "svg-text", 14, weight=600)); o.append(T(1029, 172, "… 12", "svg-soft", 12))
    o.append(T(W / 2, 300, "“How are you?” is 4 tokens, so T = 4. The token says what; the position says where. Both are plain table lookups.", "svg-soft", 13.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- widget 2: pick a token and a position (real GPT-2 numbers)
PK_X0, PK_BW, PK_G = 330, 78, 10

def fig_pick():
    W, H = 1100, 440
    o = [f'<svg id="pk-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Three rows of 8 bars: the first 8 numbers of the token\'s wte row, of the position\'s wpe row, and of their sum.">']
    rows = [("token row", "pk-l0", "c-sky", 80), ("position row", "pk-l1", "c-butter", 200), ("sum = hidden 0", "pk-l2", "c-mint", 325)]
    for r, (lab, lid, cls, yc) in enumerate(rows):
        o.append(T(30, yc - 6, lab, "svg-text", 14.5, "start", 600))
        o.append(T(30, yc + 16, "", "svg-mono", 12.5, "start", extra=f'id="{lid}"'))
        o.append(f'<line x1="{PK_X0 - 6}" y1="{yc}" x2="{PK_X0 + 8 * (PK_BW + PK_G)}" y2="{yc}" class="a-line" stroke-width="1"/>')
        for b in range(8):
            bx = PK_X0 + b * (PK_BW + PK_G)
            o.append(R(bx, yc, PK_BW, 1, cls, 2, f'id="pk-b{r}{b}"'))
            o.append(T(bx + PK_BW / 2, yc, "", "svg-mono", 12.5, extra=f'id="pk-n{r}{b}"'))
    o.append(T(PK_X0 + 4 * (PK_BW + PK_G), 428, "the first 8 of 768 numbers in each row; bar height ∝ value (up is positive)", "svg-faint", 12.5))
    o.append(T(PK_X0 + 4 * (PK_BW + PK_G), 190, "", "t-peach svg-text", 17, weight=600, extra='id="pk-none"'))
    o.append("</svg>")
    return "".join(o)

PICK_JS = """
(function () {
  const TOK = %s, NORM = %s, B64 = '%s', G = %s, X0 = %d, BW = %d, GP = %d;
  const bin = atob(B64), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const WPE = new Float32Array(bytes.buffer);
  const svg = document.getElementById('pk-svg'), sl = document.getElementById('pk-pos'), pv = document.getElementById('pk-posv');
  const out = document.getElementById('pk-out'), bar = document.getElementById('pk-toks');
  const Y = [80, 200, 325], SC = 160;
  let ti = 0;
  TOK.forEach((t, i) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'wbtn'; b.textContent = JSON.stringify(t.text).slice(1, -1).replace(/ /g, '\\u2423');
    b.title = 'token ID ' + t.id;
    b.addEventListener('click', () => { ti = i; draw(); });
    bar.appendChild(b);
  });
  const f = v => (v < 0 ? '\\u2212' : '') + Math.abs(v).toFixed(3);
  function setRow(r, vals) {
    for (let b = 0; b < 8; b++) {
      const rect = svg.querySelector('#pk-b' + r + b), lab = svg.querySelector('#pk-n' + r + b);
      if (vals === null) { rect.setAttribute('height', 0); lab.textContent = ''; continue; }
      const v = vals[b], h = Math.max(1, Math.abs(v) * SC);
      rect.setAttribute('y', (v >= 0 ? Y[r] - h : Y[r]).toFixed(1)); rect.setAttribute('height', h.toFixed(1));
      lab.setAttribute('y', (v >= 0 ? Y[r] - h - 6 : Y[r] + h + 15).toFixed(1));
      lab.textContent = f(v);
    }
  }
  function draw() {
    const p = +sl.value, t = TOK[ti];
    pv.textContent = p;
    [...bar.children].forEach((b, i) => { b.style.background = i === ti ? 'var(--sky-fill)' : ''; b.setAttribute('aria-pressed', i === ti); });
    svg.querySelector('#pk-l0').textContent = 'wte[' + t.id + ']';
    setRow(0, t.v);
    if (p > 1023) {
      svg.querySelector('#pk-l1').textContent = 'wpe[1024]: no such row';
      svg.querySelector('#pk-l2').textContent = '';
      setRow(1, null); setRow(2, null);
      svg.querySelector('#pk-none').textContent = 'There is no row 1024: the table stops at 1023.';
      out.innerHTML = 'GPT-2\\u2019s position table has 1,024 rows (0 to 1023). A 1,025th token has no position vector, so the lookup fails (Hugging Face raises <b>IndexError</b>). The model simply cannot read token number 1,025.';
      return;
    }
    svg.querySelector('#pk-none').textContent = '';
    const pos = Array.from(WPE.subarray(p * 8, p * 8 + 8));
    const sum = t.v.map((v, i) => Math.fround(Math.fround(v) + pos[i]));
    svg.querySelector('#pk-l1').textContent = 'wpe[' + p + ']';
    svg.querySelector('#pk-l2').textContent = 'wte[' + t.id + '] + wpe[' + p + ']';
    setRow(1, pos); setRow(2, sum);
    let msg = 'Whole-row sizes (length of all 768 numbers): token row <b>' + t.norm.toFixed(2) + '</b>, position row <b>' + NORM[p].toFixed(2) + '</b>.';
    for (const k in G) { if (G[k][p] === t.id) msg += ' This is exactly row ' + p + ' of <b>' + k + '.hidden.0</b> in your golden file.'; }
    if (p === 1023) msg += ' Row 1023 is oddly small: almost all of its numbers are close to 0.';
    if (p === 0) msg += ' Row 0 is the largest position row in the table.';
    out.innerHTML = msg;
  }
  sl.addEventListener('input', draw);
  draw();
})();
""" % (json.dumps([{"id": t["id"], "text": t["text"], "v": t["v"], "norm": t["norm"]} for t in D["tokens"]], ensure_ascii=False),
       json.dumps(D["wpe_norm"]), D["wpe8_b64"], json.dumps(D["golden"]), PK_X0, PK_BW, PK_G)

# ---------------------------------------------------------------- widget 3: four clock hands (sinusoidal, d = 8)
def fig_dials():
    W, H = 1100, 330
    o = [f'<svg id="dl-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Four clock dials. Each pair of numbers in a sinusoidal position vector is a hand turning at its own speed; the hands turn 10 times slower from one dial to the next.">']
    speeds = ["1", "1/10", "1/100", "1/1000"]
    per = ["6.28", "62.8", "628", "6,283"]
    for i in range(4):
        cx, cy, r = 160 + i * 260, 130, 82
        o.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" class="c-cell"/>')
        for t in range(12):
            a = t / 12 * 2 * math.pi
            o.append(f'<line x1="{cx + (r - 8) * math.sin(a):.1f}" y1="{cy - (r - 8) * math.cos(a):.1f}" x2="{cx + r * math.sin(a):.1f}" y2="{cy - r * math.cos(a):.1f}" class="a-grid" stroke-width="2"/>')
        o.append(f'<line id="dl-h{i}" x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy - r + 14}" class="{["l-peach", "l-mint", "l-sky", "l-peach"][i]}" stroke-width="5" stroke-linecap="round"/>')
        o.append(f'<circle cx="{cx}" cy="{cy}" r="5" class="c-butter"/>')
        o.append(T(cx, 30, f"dims {2 * i} and {2 * i + 1}", "svg-text", 14, weight=600))
        o.append(T(cx, 238, f"turns {speeds[i]} radian per position", "svg-soft", 12.5))
        o.append(T(cx, 256, f"full turn every {per[i]} positions", "svg-faint", 12.5))
        o.append(T(cx, 286, "", "svg-mono", 13.5, extra=f'id="dl-v{i}"'))
    o.append(T(W / 2, 318, "The hand's sideways position is the sin number; its height is the cos number.", "svg-faint", 12.5))
    o.append("</svg>")
    return "".join(o)

DIAL_JS = """
(function () {
  const svg = document.getElementById('dl-svg'), sl = document.getElementById('dl-pos'), pv = document.getElementById('dl-posv');
  const play = document.getElementById('dl-play'), out = document.getElementById('dl-out');
  const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const f = v => (v < 0 ? '\\u2212' : '') + Math.abs(v).toFixed(3);
  let timer = null;
  function draw() {
    const p = +sl.value; pv.textContent = p;
    const vec = [];
    for (let i = 0; i < 4; i++) {
      const a = p / Math.pow(10000, (2 * i) / 8), cx = 160 + i * 260, cy = 130, r = 68;
      const h = svg.querySelector('#dl-h' + i);
      h.setAttribute('x2', (cx + r * Math.sin(a)).toFixed(1)); h.setAttribute('y2', (cy - r * Math.cos(a)).toFixed(1));
      svg.querySelector('#dl-v' + i).textContent = 'sin ' + f(Math.sin(a)) + '   cos ' + f(Math.cos(a));
      vec.push(Math.sin(a), Math.cos(a));
    }
    out.innerHTML = 'PE(' + p + ') = [' + vec.map(f).join(', ') + ']';
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; } play.textContent = 'Play'; }
  play.addEventListener('click', () => {
    if (timer) { stop(); return; }
    if (+sl.value >= +sl.max) sl.value = 0;
    play.textContent = 'Pause';
    timer = setInterval(() => { sl.value = +sl.value + 1; draw(); if (+sl.value >= +sl.max) stop(); }, reduce ? 400 : 90);
  });
  sl.addEventListener('input', () => { stop(); draw(); });
  draw();
})();
"""

# ---------------------------------------------------------------- figure: sinusoidal heatmap + waves
def binned_cells(cells, levels=8):
    """cells: list of (x, y, w, h, value in [-1, 1]). Returns SVG paths, one per sign and opacity level."""
    groups = {}
    for x, y, w, h, v in cells:
        if abs(v) < 0.02:
            continue
        lvl = min(levels, max(1, round(abs(v) * levels)))
        key = ("p" if v > 0 else "n", lvl)
        groups.setdefault(key, []).append(f"M{x:.1f} {y:.1f}h{w:.1f}v{h:.1f}h{-w:.1f}z")
    out = []
    for (sgn, lvl), ds in sorted(groups.items()):
        cls = "hm-pos" if sgn == "p" else "hm-neg"
        out.append(f'<path d="{"".join(ds)}" class="{cls}" opacity="{lvl / levels:.3f}"/>')
    return "".join(out)

def fig_sin():
    W, H = 1100, 470
    d, npos = 32, 64
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Left: a heatmap of sinusoidal position vectors for positions 0 to 63 and 32 dimensions. Low dimensions flip quickly, high dimensions change slowly. Right: four of the columns drawn as waves.">']
    x0, y0, cw, ch = 70, 60, 13, 5.4
    o.append(T(x0 + d * cw / 2, 26, "Sinusoidal position vectors, d = 32", "svg-text", 15.5, weight=600))
    o.append(T(x0 + d * cw / 2, 46, "one row per position, one column per dimension", "svg-soft", 12.5))
    cells = []
    for p in range(npos):
        v = pe(p, d)
        for j in range(d):
            cells.append((x0 + j * cw, y0 + p * ch, cw - 0.6, ch - 0.4, v[j]))
    o.append(f'<rect x="{x0}" y="{y0}" width="{d * cw}" height="{npos * ch}" class="c-cell" rx="2"/>')
    o.append(binned_cells(cells))
    for p in (0, 16, 32, 48, 63):
        o.append(T(x0 - 8, y0 + p * ch + ch / 2 + 4, str(p), "svg-faint", 12, "end"))
    for j in (0, 8, 16, 24, 31):
        o.append(T(x0 + j * cw + cw / 2, y0 + npos * ch + 16, str(j), "svg-faint", 12))
    o.append(T(x0 + d * cw / 2, y0 + npos * ch + 34, "dimension →", "svg-faint", 12))
    o.append(T(24, y0 + npos * ch / 2, "position ↓", "svg-faint", 12, extra=f'transform="rotate(-90 24 {y0 + npos * ch / 2})"'))
    # legend
    lx = x0 + d * cw + 18
    o.append(R(lx, y0, 14, 14, "hm-pos", 2)); o.append(T(lx + 20, y0 + 12, "+1", "svg-soft", 12, "start"))
    o.append(R(lx, y0 + 24, 14, 14, "hm-neg", 2)); o.append(T(lx + 20, y0 + 36, "−1", "svg-soft", 12, "start"))
    # waves
    wx0, wx1 = 600, 1070
    o.append(T((wx0 + wx1) / 2, 26, "Four columns of the heatmap, drawn as waves", "svg-text", 15.5, weight=600))
    o.append(T((wx0 + wx1) / 2, 46, "position 0 to 63 along each line", "svg-soft", 12.5))
    cols = [(0, "dim 0: sin(pos)", "l-peach"), (4, "dim 4: sin(pos / 10000^(4/32))", "l-mint"),
            (12, "dim 12: sin(pos / 10000^(12/32))", "l-sky"), (24, "dim 24: sin(pos / 10000^(24/32))", "l-peach")]
    for r, (j, lab, cls) in enumerate(cols):
        cy = 100 + r * 92
        o.append(f'<line x1="{wx0}" y1="{cy}" x2="{wx1}" y2="{cy}" class="a-grid"/>')
        pts = []
        for k in range(0, 64 * 4 + 1):
            p = k / 4
            pts.append(f"{wx0 + p / 63 * (wx1 - wx0):.1f},{cy - 30 * pe(p, d)[j]:.1f}")
        o.append(f'<polyline points="{" ".join(pts)}" fill="none" class="{cls}" stroke-width="2"/>')
        o.append(T(wx0, cy - 36, lab, "svg-soft", 12.5, "start"))
    o.append(T(W / 2, 458, "Low dimensions flip back and forth from one position to the next; high dimensions barely move over 64 positions.", "svg-soft", 13.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure: what GPT-2 learned (real wpe)
def fig_gpt2():
    W, H = 1100, 470
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Left: three columns of GPT-2\'s learned position table plotted against position 0 to 1023; they are smooth waves. Right: cosine similarity between position rows, sampled every 32 positions; nearby positions are similar, with a wavy band pattern.">']
    wx0, wx1 = 70, 560
    o.append(T((wx0 + wx1) / 2, 26, "Three columns of GPT-2’s wpe, positions 0 to 1023", "svg-text", 15.5, weight=600))
    o.append(T((wx0 + wx1) / 2, 46, "nobody told it to make waves: it learned them", "svg-soft", 12.5))
    clsl = ["l-peach", "l-mint", "l-sky"]
    for r, (dim, ys) in enumerate(zip(D["wave_dims"], D["waves"])):
        cy = 110 + r * 110
        o.append(f'<line x1="{wx0}" y1="{cy}" x2="{wx1}" y2="{cy}" class="a-grid"/>')
        pts = []
        for k, v in enumerate(ys):
            p = k * 4
            vv = max(-1.4, min(1.4, v))
            pts.append(f"{wx0 + p / 1023 * (wx1 - wx0):.1f},{cy - 34 * vv:.1f}")
        o.append(f'<polyline points="{" ".join(pts)}" fill="none" class="{clsl[r]}" stroke-width="1.8"/>')
        o.append(T(wx0, cy - 52, f"column {dim}", "svg-soft", 12.5, "start"))
    for p in (0, 256, 512, 768, 1023):
        o.append(T(wx0 + p / 1023 * (wx1 - wx0), 420, str(p), "svg-faint", 12))
    o.append(T((wx0 + wx1) / 2, 438, "position →", "svg-faint", 12))
    o.append('<line x1="610" y1="20" x2="610" y2="440" class="a-grid" stroke-width="1.5"/>')
    # cosine heatmap, every 32nd position
    samp = D["cos_sample"]
    step = 2  # cos_sample is every 16th position; take every other -> every 32nd
    idx = list(range(0, len(samp), step))
    n = len(idx)
    hx0, hy0, c = 712, 74, 9
    o.append(T(hx0 + n * c / 2, 26, "How similar are two position rows?", "svg-text", 15.5, weight=600))
    o.append(T(hx0 + n * c / 2, 46, "cosine similarity, every 32nd position", "svg-soft", 12.5))
    o.append(f'<rect x="{hx0}" y="{hy0}" width="{n * c}" height="{n * c}" class="c-cell" rx="2"/>')
    cells = []
    for a, ia in enumerate(idx):
        for b, ib in enumerate(idx):
            cells.append((hx0 + b * c, hy0 + a * c, c - 0.5, c - 0.5, D["cos"][ia][ib]))
    o.append(binned_cells(cells))
    for k in (0, 8, 16, 24, 31):
        o.append(T(hx0 - 6, hy0 + k * c + c / 2 + 4, str(samp[idx[k]]), "svg-faint", 12, "end"))
        o.append(T(hx0 + k * c + c / 2, hy0 + n * c + 14, str(samp[idx[k]]), "svg-faint", 12))
    o.append(T(hx0 + n * c / 2, hy0 + n * c + 32, "position →", "svg-faint", 12))
    lx = hx0 + n * c - 150
    o.append(R(lx, hy0 + n * c + 42, 14, 14, "hm-neg", 2)); o.append(T(lx + 20, hy0 + n * c + 54, "−1", "svg-soft", 12, "start"))
    o.append(R(lx + 60, hy0 + n * c + 42, 14, 14, "hm-pos", 2)); o.append(T(lx + 80, hy0 + n * c + 54, "+1", "svg-soft", 12, "start"))
    o.append(T(W / 2, 462, "Bright diagonal: each position is most similar to its neighbours. The stripes repeat like waves, much like the sinusoidal pattern.", "svg-soft", 13.5))
    o.append("</svg>")
    return "".join(o)

def pe_table():
    head = "<tr><th>position</th>" + "".join(f'<th class="num">{h}</th>' for h in ["dim 0: sin(pos)", "dim 1: cos(pos)", "dim 2: sin(pos/100)", "dim 3: cos(pos/100)"]) + "</tr>"
    rows = []
    for p in range(4):
        v = pe(p, 4)
        rows.append(f'<tr><td class="mono">{p}</td>' + "".join(f'<td class="num mono">{neg(f"{x:.3f}")}</td>' for x in v) + "</tr>")
    return '<table class="tbl">' + head + "".join(rows) + "</table>"

PAGE = open("tools/notes/note13_body.html").read()
PAGE = (PAGE.replace("{{FIG_SHUFFLE}}", fig_shuffle()).replace("{{FIG_FLOW}}", fig_flow())
        .replace("{{FIG_PICK}}", fig_pick()).replace("{{FIG_DIALS}}", fig_dials())
        .replace("{{FIG_SIN}}", fig_sin()).replace("{{FIG_GPT2}}", fig_gpt2())
        .replace("{{PE_TABLE}}", pe_table())
        .replace("{{SHUF_JS}}", SHUF_JS).replace("{{PICK_JS}}", PICK_JS).replace("{{DIAL_JS}}", DIAL_JS))
assert "{{" not in PAGE, "unfilled placeholder"
import sys; sys.path.insert(0, "tools/notes")
from highlight import highlight
PAGE = highlight(PAGE)
open("inference/13-positional-encodings.html", "w").write(PAGE)
print("dog output:", [round(v, 3) for v in OUT[0]])
print("built inference/13-positional-encodings.html")

"""Builds inference/12-causal-masking.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
All numbers are computed here in plain Python and were cross-checked against a NumPy run.
Usage (from the repo root): python3 tools/notes/note12.py"""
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

# ---------------------------------------------------------------- the worked example (4 tokens, head size 4)
TOK4 = ["The", "cat", "sat", "on"]
Q = [[1, 0, 1, 0], [0, 2, 0, 1], [1, 1, 0, 1], [0, 1, 2, 0]]
K = [[1, 1, 0, 0], [0, 1, 1, 1], [2, 0, 0, 1], [1, 0, 1, 1]]
NEG = float("-inf")

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def softmax_rows(S):
    out = []
    for row in S:
        m = max(row)
        e = [math.exp(v - m) for v in row]
        s = sum(e)
        out.append([v / s for v in e])
    return out

S = [[dot(q, k) / math.sqrt(4) for k in K] for q in Q]
MASK = [[0.0 if j <= i else NEG for j in range(4)] for i in range(4)]
SM = [[S[i][j] + MASK[i][j] for j in range(4)] for i in range(4)]
EX = [[math.exp(v - max(r)) for v in r] for r in SM]
P = softmax_rows(SM)
PF = softmax_rows(S)                                   # no mask at all
PA = [[PF[i][j] if j <= i else 0.0 for j in range(4)] for i in range(4)]   # zeroed AFTER softmax

# a fifth token appended
Q5 = Q + [[1, 0, 0, 2]]
K5 = K + [[0, 2, 1, 0]]
S5 = [[dot(q, k) / 2 for k in K5] for q in Q5]
P5 = softmax_rows([[S5[i][j] if j <= i else NEG for j in range(5)] for i in range(5)])

# cross-check against the NumPy run (see the scratch run in the build notes)
assert [[round(v, 3) for v in r] for r in P] == [[1.0, 0.0, 0.0, 0.0], [0.378, 0.622, 0.0, 0.0], [0.274, 0.274, 0.452, 0.0], [0.167, 0.455, 0.102, 0.276]]
assert [round(sum(r), 3) for r in PA] == [0.189, 0.686, 0.785, 1.0]
assert max(abs(P5[i][j] - P[i][j]) for i in range(4) for j in range(4)) == 0.0

def f2(v):
    return "−∞" if v == NEG else neg(f"{v:.2f}")

def f3(v):
    return neg(f"{v:.3f}")

# ---------------------------------------------------------------- figure 1: the cheating problem
def fig_cheat():
    W, H = 1100, 330
    m = "arc1"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Training on the sentence The cat sat on the mat. Each position must predict the next word. Without a mask, position 1 (cat) could read its answer, sat, which is sitting right next to it in the input.">', MARKER(m)]
    ins = ["The", "cat", "sat", "on", "the", "mat"]
    tgt = ["cat", "sat", "on", "the", "mat", "."]
    x0, w, g = 250, 112, 16
    cx = [x0 + i * (w + g) + w / 2 for i in range(6)]
    o.append(T(40, 74, "input tokens", "svg-text", 14, "start", 600))
    o.append(T(40, 94, "(what the model reads)", "svg-soft", 12.5, "start"))
    o.append(T(40, 254, "targets", "svg-text", 14, "start", 600))
    o.append(T(40, 274, "(what each position must predict)", "svg-soft", 12.5, "start"))
    for i in range(6):
        o.append(T(cx[i], 40, f"position {i}", "svg-faint", 12))
        o.append(R(cx[i] - w / 2, 58, w, 40, "c-sky" if i != 2 else "c-peach", 8))
        o.append(T(cx[i], 84, ins[i], "svg-mono", 15))
        o.append(ARROW(f"M{cx[i]} 104 V228", m))
        o.append(R(cx[i] - w / 2, 236, w, 40, "c-mint" if i != 1 else "c-peach", 8))
        o.append(T(cx[i], 262, tgt[i], "svg-mono", 15))
    # the cheat: position 1's answer "sat" is visible in the input at position 2
    o.append(f'<path d="M{cx[2]} 104 C {cx[2]} 170, {cx[1] + 30} 150, {cx[1] + 12} 226" class="l-peach" fill="none" stroke-width="2.2" stroke-dasharray="6 5" marker-end="url(#{m})"/>')
    o.append(T(cx[2] + 18, 150, "without a mask, position 1 can just copy “sat”", "t-peach svg-text", 13.5, "start", 600))
    o.append(T(cx[2] + 18, 170, "from the input: the answer is sitting right there", "svg-soft", 13, "start"))
    o.append(T(W / 2, 314, "All six predictions are trained at once, in one forward pass. The mask is what keeps them honest.", "svg-soft", 13.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- widget 1: who can see whom (click a row / play)
SENT = ["The", "cat", "sat", "on", "the", "mat"]
NEXT = ["cat", "sat", "on", "the", "mat", "(the next word)"]

def fig_see():
    W, H = 1100, 380
    s, g = 46, 6
    st = s + g
    gx, gy = 150, 70
    o = [f'<svg id="cm-see" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="A 6 by 6 grid. Row i is the token doing the looking; it may use columns 0 to i. Click a row to see what that token can see.">']
    o.append(T(gx + 3 * st - g / 2, 26, "keys: the tokens being looked at →", "svg-faint", 12.5))
    for j, t in enumerate(SENT):
        o.append(T(gx + j * st + s / 2, gy - 12, t, "svg-mono", 13))
    o.append(T(30, gy + 3 * st, "queries:", "svg-faint", 12.5, "start"))
    o.append(T(30, gy + 3 * st + 17, "the token", "svg-faint", 12.5, "start"))
    o.append(T(30, gy + 3 * st + 34, "doing the", "svg-faint", 12.5, "start"))
    o.append(T(30, gy + 3 * st + 51, "looking ↓", "svg-faint", 12.5, "start"))
    for i, t in enumerate(SENT):
        o.append(f'<g class="cm-row" data-row="{i}" tabindex="0" role="button" aria-label="Row {i}: {t}">')
        o.append(R(gx - 64, gy + i * st, 58, s, "cm-rowlab", 6, 'fill="transparent"'))
        o.append(T(gx - 12, gy + i * st + s / 2 + 5, t, "svg-mono", 13, "end"))
        for j in range(6):
            o.append(R(gx + j * st, gy + i * st, s, s, "c-cell", 6, f'id="cm-c{i}{j}"'))
            o.append(T(gx + j * st + s / 2, gy + i * st + s / 2 + 5, "✓" if j <= i else "✕", "svg-soft", 14, extra=f'id="cm-t{i}{j}"'))
        o.append("</g>")
    # right panel: what the selected token sees
    px = 560
    o.append(T(px, 92, "", "svg-text", 16, "start", 600, 'id="cm-title"'))
    chip_w, chip_g = 70, 8
    for j, t in enumerate(SENT):
        o.append(R(px + j * (chip_w + chip_g), 120, chip_w, 40, "c-cell", 8, f'id="cm-chip{j}"'))
        o.append(T(px + j * (chip_w + chip_g) + chip_w / 2, 145, t, "svg-mono", 14, extra=f'id="cm-chipt{j}"'))
    o.append(T(px, 196, "", "svg-soft", 14, "start", extra='id="cm-l1"'))
    o.append(T(px, 220, "", "svg-soft", 14, "start", extra='id="cm-l2"'))
    o.append(T(px, 256, "", "t-mint svg-text", 14, "start", 600, 'id="cm-l3"'))
    o.append(T(px, 300, "", "svg-faint", 13, "start", extra='id="cm-l4"'))
    o.append(T(px, 322, "", "svg-faint", 13, "start", extra='id="cm-l5"'))
    o.append("</svg>")
    return "".join(o)

SEE_JS = """
(function () {
  const S = %s, N = %s, n = S.length;
  const svg = document.getElementById('cm-see');
  const $ = id => svg.querySelector('#' + id);
  const play = document.getElementById('cm-play');
  let cur = 2, timer = null;
  function show(r) {
    cur = r;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const c = $('cm-c' + i + j), ok = j <= i;
      c.setAttribute('class', i === r ? (ok ? 'c-mint' : 'c-peach') : (ok ? 'c-sky' : 'c-cell'));
      c.style.opacity = i === r ? 1 : 0.55;
    }
    for (let j = 0; j < n; j++) {
      const vis = j <= r;
      $('cm-chip' + j).setAttribute('class', j === r ? 'c-mint' : (vis ? 'c-sky' : 'c-cell'));
      $('cm-chip' + j).style.strokeDasharray = vis ? '' : '4 4';
      $('cm-chipt' + j).textContent = vis ? S[j] : '?';
    }
    $('cm-title').textContent = 'Row ' + r + ': \\u201c' + S[r] + '\\u201d (position ' + r + ')';
    const seen = S.slice(0, r + 1).map(t => '\\u201c' + t + '\\u201d').join(', ');
    $('cm-l1').textContent = 'may look at ' + (r + 1) + ' of ' + n + ' tokens: ' + seen;
    $('cm-l2').textContent = r < n - 1 ? 'hidden from it: ' + (n - 1 - r) + ' later token' + (n - 1 - r > 1 ? 's' : '') + ' (shown as ?)' : 'nothing is hidden: it is the last token';
    $('cm-l3').textContent = 'its job: predict ' + (r < n - 1 ? '\\u201c' + N[r] + '\\u201d' : N[r]);
    $('cm-l4').textContent = r < n - 1 ? 'If it could see position ' + (r + 1) + ', the answer would be written there.' : 'This is the only row that sees the whole sentence.';
    $('cm-l5').textContent = 'Allowed pairs so far: ' + ((r + 1) * (r + 2) / 2) + ' of ' + ((r + 1) * n) + ' in rows 0 to ' + r + '.';
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; } play.textContent = 'Play'; }
  svg.querySelectorAll('.cm-row').forEach(g => {
    g.style.cursor = 'pointer';
    const go = () => { stop(); show(+g.dataset.row); };
    g.addEventListener('click', go);
    g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
  });
  play.addEventListener('click', () => {
    if (timer) { stop(); return; }
    let r = 0; show(r); play.textContent = 'Pause';
    timer = setInterval(() => { r += 1; if (r >= n) { stop(); return; } show(r); }, 1400);
  });
  show(cur);
})();
""" % (json.dumps(SENT), json.dumps(NEXT))

# ---------------------------------------------------------------- widget 2: step through the masking
def fig_steps():
    W, H = 1100, 330
    s, sh, g = 96, 46, 6
    gx, gy = 140, 60
    o = [f'<svg id="cm-steps" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="A 4 by 4 matrix for the tokens The, cat, sat, on, shown one step at a time: raw scores, the mask, scores plus mask, exponentials, and final attention weights.">']
    o.append(T(gx + 2 * (s + g) - g / 2, 22, "keys (columns) →", "svg-faint", 12.5))
    for j, t in enumerate(TOK4):
        o.append(T(gx + j * (s + g) + s / 2, gy - 12, t, "svg-mono", 13.5))
    for i, t in enumerate(TOK4):
        o.append(T(gx - 14, gy + i * (sh + g) + sh / 2 + 5, t, "svg-mono", 13.5, "end"))
        for j in range(4):
            o.append(R(gx + j * (s + g), gy + i * (sh + g), s, sh, "c-cell", 6, f'id="cs-c{i}{j}"'))
            o.append(T(gx + j * (s + g) + s / 2, gy + i * (sh + g) + sh / 2 + 6, "", "svg-mono", 16, extra=f'id="cs-t{i}{j}"'))
        o.append(T(gx + 4 * (s + g) + 60, gy + i * (sh + g) + sh / 2 + 6, "", "svg-mono", 15, extra=f'id="cs-r{i}"'))
    o.append(T(gx + 4 * (s + g) + 60, gy - 12, "", "svg-faint", 12.5, extra='id="cs-rh"'))
    o.append(T(40, gy + 2 * (sh + g), "queries", "svg-faint", 12.5, "start", extra='transform="rotate(-90 40 160)"'))
    # right: step title and explanation
    px = 720
    o.append(T(px, 76, "", "svg-faint", 13, "start", extra='id="cs-step"'))
    o.append(T(px, 104, "", "svg-text", 18, "start", 600, 'id="cs-title"'))
    for k in range(5):
        o.append(T(px, 140 + k * 24, "", "svg-soft", 14, "start", extra=f'id="cs-l{k}"'))
    o.append("</svg>")
    return "".join(o)

def mat(M, fmt):
    return [[fmt(v) for v in r] for r in M]

STEPS = [
    {"title": "Raw scores", "kind": "score", "m": mat(S, f2), "v": S, "rows": None, "rh": "",
     "lines": ["Each cell is: query of the row token · key of the", "column token, divided by √4 = 2 (topic 10).",
               "Look at row “The”: its two biggest scores (1.00)", "are for “sat” and “on”, words in its future.", "Nothing stops it from using them yet."]},
    {"title": "The mask", "kind": "mask", "m": mat(MASK, f2), "v": MASK, "rows": None, "rh": "",
     "lines": ["A fixed matrix with the same shape:", "0 on and below the diagonal (allowed),", "−∞ above it (the future, not allowed).",
               "It does not depend on the words at all,", "only on the positions."]},
    {"title": "Scores + mask", "kind": "score", "m": mat(SM, f2), "v": SM, "rows": None, "rh": "",
     "lines": ["Add the two matrices cell by cell.", "Allowed cells keep their score (x + 0 = x).", "Future cells become −∞ (x + −∞ = −∞).",
               "This happens BEFORE softmax.", ""]},
    {"title": "Exponentiate (minus the row max)", "kind": "exp", "m": mat(EX, f3), "v": EX,
     "rows": [neg(f"{sum(r):.3f}") for r in EX], "rh": "row sum",
     "lines": ["Softmax step 1: e^(score − row max).", "e^(−∞) is exactly 0, so the future cells vanish.",
               "Row “cat”: e^(1.0−1.5) = 0.607 and e^(0) = 1,", "so its row sum is 1.607.", ""]},
    {"title": "Divide by the row sum: attention weights", "kind": "w", "m": mat(P, f3), "v": P,
     "rows": [neg(f"{sum(r):.3f}") for r in P], "rh": "row sum",
     "lines": ["Softmax step 2: divide each row by its sum.", "Row “cat”: 0.607 / 1.607 = 0.378, 1 / 1.607 = 0.622.",
               "Every row sums to exactly 1, and every future", "weight is exactly 0. “The” can only use itself (1.000).",
               "The last row is the same as with no mask at all."]},
]

STEPS_JS = """
(function () {
  const ST = %s;
  const svg = document.getElementById('cm-steps');
  const $ = id => svg.querySelector('#' + id);
  const prev = document.getElementById('cs-prev'), next = document.getElementById('cs-next'), play = document.getElementById('cs-play');
  let k = 0, timer = null;
  function cls(kind, v, i, j) {
    if (v === null) return 'c-peach';
    if (kind === 'mask') return 'c-cell';
    if (kind === 'score') return 'c-sky';
    return 'c-mint';
  }
  function show(n) {
    k = n; const s = ST[k];
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        const raw = s.v[i][j], isInf = raw === null;
        const c = $('cs-c' + i + j);
        c.setAttribute('class', cls(s.kind, raw, i, j));
        let op = 1;
        if (!isInf && s.kind === 'score') op = 0.25 + 0.75 * (raw / 1.5);
        if (!isInf && (s.kind === 'w' || s.kind === 'exp')) op = raw === 0 ? 1 : 0.2 + 0.8 * raw;
        if (!isInf && (s.kind === 'w' || s.kind === 'exp') && raw === 0) c.setAttribute('class', 'c-cell');
        c.style.opacity = op.toFixed(2);
        $('cs-t' + i + j).textContent = s.m[i][j];
      }
      $('cs-r' + i).textContent = s.rows ? s.rows[i] : '';
    }
    $('cs-rh').textContent = s.rh;
    $('cs-step').textContent = 'Step ' + (k + 1) + ' of ' + ST.length;
    $('cs-title').textContent = s.title;
    s.lines.forEach((t, i) => { $('cs-l' + i).textContent = t; });
    prev.disabled = k === 0; next.disabled = k === ST.length - 1;
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; } play.textContent = 'Play'; }
  prev.addEventListener('click', () => { stop(); if (k > 0) show(k - 1); });
  next.addEventListener('click', () => { stop(); if (k < ST.length - 1) show(k + 1); });
  play.addEventListener('click', () => {
    if (timer) { stop(); return; }
    show(0); play.textContent = 'Pause';
    timer = setInterval(() => { if (k >= ST.length - 1) { stop(); return; } show(k + 1); }, 3200);
  });
  show(0);
})();
""" % json.dumps([{**st, "v": [[None if v == NEG else round(v, 6) for v in r] for r in st["v"]]} for st in STEPS], ensure_ascii=False)

# ---------------------------------------------------------------- figure: masking after softmax vs before
def heat(o, x0, y0, M, title, sub, sums, cls_on, s=78, sh=40, g=5, sumcls="svg-mono"):
    o.append(T(x0 + 2 * (s + g), y0 - 54, title, "svg-text", 15.5, weight=600))
    o.append(T(x0 + 2 * (s + g), y0 - 32, sub, "svg-soft", 13))
    for j, t in enumerate(TOK4):
        o.append(T(x0 + j * (s + g) + s / 2, y0 - 8, t, "svg-mono", 12.5))
    for i, t in enumerate(TOK4):
        o.append(T(x0 - 10, y0 + i * (sh + g) + sh / 2 + 5, t, "svg-mono", 12.5, "end"))
        for j in range(4):
            v = M[i][j]
            if v == 0:
                o.append(R(x0 + j * (s + g), y0 + i * (sh + g), s, sh, "c-cell", 5))
            else:
                o.append(R(x0 + j * (s + g), y0 + i * (sh + g), s, sh, cls_on, 5, f'opacity="{0.2 + 0.8 * v:.2f}"'))
            o.append(T(x0 + j * (s + g) + s / 2, y0 + i * (sh + g) + sh / 2 + 5, f3(v), "svg-mono", 13.5))
        o.append(T(x0 + 4 * (s + g) + 34, y0 + i * (sh + g) + sh / 2 + 5, sums[i], sumcls, 14, weight=600))
    o.append(T(x0 + 4 * (s + g) + 34, y0 - 8, "sum", "svg-faint", 12.5))

def fig_wrong():
    W, H = 1100, 330
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Left: softmax first, then zero the future. Rows sum to 0.189, 0.686, 0.785 and 1. Right: mask first, then softmax. Every row sums to 1.">']
    heat(o, 90, 90, PA, "Wrong: softmax first, then zero the future", "the future still took its share of each row", [f3(sum(r)) for r in PA], "c-peach", sumcls="t-peach svg-mono")
    o.append('<line x1="555" y1="20" x2="555" y2="300" class="a-grid" stroke-width="1.5"/>')
    heat(o, 630, 90, P, "Right: add −∞ first, then softmax", "the allowed tokens share the whole row", [f3(sum(r)) for r in P], "c-mint", sumcls="t-mint svg-mono")
    o.append(T(W / 2, 316, "Same scores, same tokens. Only the order of “mask” and “softmax” differs. The last row is identical because it has no future to hide.", "svg-soft", 13.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure: appending a token leaves old rows alone
def fig_append():
    W, H = 1100, 360
    m = "arc3"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Attention weights for 4 tokens, then for the same 4 tokens plus a fifth. The first four rows are identical; only a new fifth row appears.">', MARKER(m)]
    s, sh, g = 66, 36, 4
    toks5 = TOK4 + ["the"]

    def grid(x0, y0, M, n, hl_old):
        for j in range(n):
            o.append(T(x0 + j * (s + g) + s / 2, y0 - 8, toks5[j], "svg-mono", 12))
        for i in range(n):
            o.append(T(x0 - 8, y0 + i * (sh + g) + sh / 2 + 5, toks5[i], "svg-mono", 12, "end"))
            for j in range(n):
                v = M[i][j]
                newrow = i == 4
                if j > i:
                    o.append(R(x0 + j * (s + g), y0 + i * (sh + g), s, sh, "c-cell", 4))
                    o.append(T(x0 + j * (s + g) + s / 2, y0 + i * (sh + g) + sh / 2 + 5, "0", "svg-faint", 12.5))
                else:
                    o.append(R(x0 + j * (s + g), y0 + i * (sh + g), s, sh, "c-peach" if newrow else "c-mint", 4, f'opacity="{0.25 + 0.75 * v:.2f}"'))
                    o.append(T(x0 + j * (s + g) + s / 2, y0 + i * (sh + g) + sh / 2 + 5, f3(v), "svg-mono", 12.5))
    o.append(T(250, 34, "4 tokens", "svg-text", 15.5, weight=600))
    grid(110, 80, P, 4, False)
    o.append(ARROW("M420 160 H500", m))
    o.append(T(460, 148, "append", "svg-soft", 13))
    o.append(T(460, 182, "“the”", "svg-mono", 13))
    o.append(T(720, 34, "the same 4 tokens + 1 new one", "svg-text", 15.5, weight=600))
    grid(560, 80, P5, 5, True)
    bx = 560 - 4 + 4 * (s + g) - g + 8
    o.append(f'<rect x="556" y="76" width="{4 * (s + g) - g + 8}" height="{4 * (sh + g) - g + 8}" rx="7" fill="none" class="l-mint" stroke-width="2" stroke-dasharray="6 4"/>')
    o.append(T(bx + 82, 100, "rows 0 to 3:", "t-mint svg-text", 13.5, "start", 600))
    o.append(T(bx + 82, 120, "identical to the left,", "svg-soft", 13, "start"))
    o.append(T(bx + 82, 140, "digit for digit", "svg-soft", 13, "start"))
    o.append(T(bx + 82, 250, "row 4: the only", "t-peach svg-text", 13.5, "start", 600))
    o.append(T(bx + 82, 270, "new work", "svg-soft", 13, "start"))
    o.append(T(W / 2, 346, "Each row only looks left, so a token added on the right can never change an earlier row.", "svg-soft", 13.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure: three shapes of the same rule
def fig_shapes():
    W, H = 1100, 430
    s, g = 30, 4
    st = s + g
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Three mask shapes. Training or prompt: a square lower triangle. One generation step: a single row where every key is allowed. A chunk of 3 new tokens after 4 old ones: a 3 by 7 rectangle with a staircase on the right.">']

    def grid(x0, y0, nq, nk, off):
        for i in range(nq):
            for j in range(nk):
                ok = j <= i + off
                o.append(R(x0 + j * st, y0 + i * st, s, s, ("c-mint" if j >= off and nq < nk else "c-sky") if ok else "c-cell", 4))
        return x0 + nk * st - g

    y0 = 110
    e = grid(70, y0, 7, 7, 0)
    o.append(T((70 + e) / 2, 34, "Training, or reading the prompt", "svg-text", 15.5, weight=600))
    o.append(T((70 + e) / 2, 56, "7 queries × 7 keys", "svg-soft", 13))
    o.append(T((70 + e) / 2, 84, "a square triangle", "svg-faint", 12.5))
    o.append(T((70 + e) / 2, y0 + 7 * st + 24, "offset = 7 − 7 = 0", "svg-mono", 13))
    o.append('<line x1="355" y1="20" x2="355" y2="350" class="a-grid" stroke-width="1.5"/>')
    x1 = 400
    e = grid(x1, y0 + 3 * st, 1, 8, 7)
    o.append(T((x1 + e) / 2, 34, "One generation step", "svg-text", 15.5, weight=600))
    o.append(T((x1 + e) / 2, 56, "1 new query × 8 keys", "svg-soft", 13))
    o.append(T((x1 + e) / 2, 84, "the newest token is the last one,", "svg-faint", 12.5))
    o.append(T((x1 + e) / 2, 102 - 2, "so it may see everything: no mask needed", "svg-faint", 12.5))
    o.append(T((x1 + e) / 2, y0 + 7 * st + 24, "offset = 8 − 1 = 7", "svg-mono", 13))
    o.append('<line x1="705" y1="20" x2="705" y2="350" class="a-grid" stroke-width="1.5"/>')
    x2 = 760
    e = grid(x2, y0 + 2 * st, 3, 7, 4)
    o.append(T((x2 + e) / 2, 34, "A chunk of new tokens", "svg-text", 15.5, weight=600))
    o.append(T((x2 + e) / 2, 56, "3 new queries × 7 keys (4 old + 3 new)", "svg-soft", 13))
    o.append(T((x2 + e) / 2, 84, "all old keys allowed, a staircase on the new", "svg-faint", 12.5))
    o.append(T((x2 + e) / 2, y0 + 7 * st + 24, "offset = 7 − 3 = 4", "svg-mono", 13))
    o.append(T(W / 2, 414, "One rule covers all three: query row i may see key column j when j ≤ i + offset, with offset = (number of keys) − (number of queries).", "svg-soft", 13.5))
    o.append("</svg>")
    return "".join(o)

PAGE = open("tools/notes/note12_body.html").read()
PAGE = (PAGE.replace("{{FIG_CHEAT}}", fig_cheat()).replace("{{FIG_SEE}}", fig_see())
        .replace("{{FIG_STEPS}}", fig_steps()).replace("{{FIG_WRONG}}", fig_wrong())
        .replace("{{FIG_APPEND}}", fig_append()).replace("{{FIG_SHAPES}}", fig_shapes())
        .replace("{{SEE_JS}}", SEE_JS).replace("{{STEPS_JS}}", STEPS_JS))
assert "{{" not in PAGE, "unfilled placeholder"
import sys; sys.path.insert(0, "tools/notes")
from highlight import highlight
PAGE = highlight(PAGE)
open("inference/12-causal-masking.html", "w").write(PAGE)
print("P rows:", [[round(v, 3) for v in r] for r in P])
print("after-softmax row sums:", [round(sum(r), 3) for r in PA])
print("built inference/12-causal-masking.html")

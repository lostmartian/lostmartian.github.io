"""Builds inference/20-sliding-window-hybrid-attention.html. Diagrams are generated SVG and the
widgets are vanilla JS (colours come from CSS classes in assets/note.css, so they follow light/dark mode).
Layer patterns come from the published configs (Mistral-7B-v0.1, gemma-2-9b, gemma-3-27b,
Jamba-v0.1, Nemotron-H-8B-Base-8K); the NumPy outputs below were produced by real runs (NumPy 1.26).
Usage (from the repo root): python3 tools/notes/note20.py"""
import json

def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'

def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'

def MARKER(mid):
    return (f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="currentColor" class="svg-faint"/></marker></defs>')

def ARROW(d, mid, extra=""):
    return f'<path d="{d}" class="a-line" stroke-width="1.8" marker-end="url(#{mid})" {extra}/>'

KIB, MIB, GIB = 1024, 1024 ** 2, 1024 ** 3

# ---------------------------------------------------------------- numbers used in the text (checked here)
KV_MISTRAL = 2 * 8 * 128 * 2                         # bytes per token per layer, BF16
assert KV_MISTRAL == 4 * KIB
assert 32 * KV_MISTRAL * 32768 == 4 * GIB and 32 * KV_MISTRAL * 131072 == 16 * GIB
assert 32 * KV_MISTRAL * 4096 == 512 * MIB and KV_MISTRAL * 4096 == 16 * MIB
assert 32 * 4095 + 1 == 131041
G3_TYPES = ["full" if (i + 1) % 6 == 0 else "sliding" for i in range(62)]     # HF Gemma3Config rule
assert G3_TYPES.count("full") == 10
KV_G3 = 2 * 16 * 128 * 2
g3_all = 62 * KV_G3 * 131072
g3_mix = 10 * KV_G3 * 131072 + 52 * KV_G3 * 1024
assert g3_all == 62 * GIB and abs(g3_mix / GIB - 10.40625) < 1e-9
MAMBA_STATE = 8192 * 16 + 8192 * 4                  # (d_inner, d_state) + (d_inner, d_conv), Jamba v0.1
assert MAMBA_STATE == 163840 and MAMBA_STATE * 2 / MIB == 0.3125 and MAMBA_STATE * 2 / KV_MISTRAL == 80
assert 4 * KV_MISTRAL * 262144 == 4 * GIB

# layer patterns from the configs
NEMO = "M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M-"
assert len(NEMO) == 52 and NEMO.count("M") == 24 and NEMO.count("*") == 4 and NEMO.count("-") == 24
PATTERNS = [
    ("Mistral 7B v0.1", "sliding_window 4096", ["S"] * 32, None),
    ("Gemma 2 9B", "1 local : 1 global", ["S" if i % 2 == 0 else "F" for i in range(42)], None),
    ("Gemma 3 27B", "5 local : 1 global", ["F" if t == "full" else "S" for t in G3_TYPES], None),
    ("Jamba v0.1", "1 attention : 7 Mamba", ["F" if i % 8 == 4 else "M" for i in range(32)], [i % 2 == 1 for i in range(32)]),
    ("Nemotron-H 8B", "hybrid_override_pattern", [{"M": "M", "*": "F", "-": "P"}[c] for c in NEMO], None),
]

# ---------------------------------------------------------------- figure: rolling buffer
def fig_roll():
    W, H = 1100, 300
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Rolling buffer with 4 slots. After token 3 the slots hold 0, 1, 2, 3. After token 5 they hold 4, 5, 2, 3. After token 9 they hold 8, 9, 6, 7.">']
    snaps = [(3, [0, 1, 2, 3]), (5, [4, 5, 2, 3]), (9, [8, 9, 6, 7])]
    for p, (last, slots) in enumerate(snaps):
        cx = 190 + p * 360
        o.append(T(cx, 32, f"after token {last}", "svg-text", 16, weight=600))
        lo = max(0, last - 3)
        o.append(T(cx, 54, f"window = tokens {lo} to {last}", "svg-soft", 13))
        sw, sg = 62, 10
        x0 = cx - (4 * sw + 3 * sg) / 2
        for s, tok in enumerate(slots):
            x = x0 + s * (sw + sg)
            new = tok == last
            o.append(T(x + sw / 2, 92, f"slot {s}", "svg-faint", 12.5))
            o.append(R(x, 102, sw, 62, "c-mint" if new else "c-sky", 8))
            o.append(T(x + sw / 2, 132, f"{tok}", "svg-mono", 20, weight=600))
            o.append(T(x + sw / 2, 152, "k, v", "svg-soft", 12))
            if new:
                o.append(T(x + sw / 2, 188, "just written", "t-mint svg-text", 12.5, weight=600))
        if p:
            o.append(f'<line x1="{cx - 180}" y1="20" x2="{cx - 180}" y2="200" class="a-grid" stroke-width="1.5"/>')
    o.append(T(W / 2, 236, "token i is written to slot i mod 4, overwriting the token that just left the window", "svg-text", 14, weight=600))
    o.append(T(W / 2, 262, "the cache never grows past W slots, however long the text gets", "svg-soft", 13))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure: notebook vs whiteboard
X_IN = [1.0, 0.0, 0.0, 2.0]
H_ST = []
h = 0.0
for xv in X_IN:
    h = 0.5 * h + 1.0 * xv
    H_ST.append(h)
assert H_ST == [1.0, 0.5, 0.25, 2.125]

def fig_ssm():
    W, H = 1100, 430
    m = "ars"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Top: an attention cache that gains one row per token, 1, 2, 3, 4 rows. Bottom: a state-space layer whose single state goes 1.0, 0.5, 0.25, 2.125 as tokens 1, 0, 0, 2 arrive.">', MARKER(m)]
    cols = [330 + t * 200 for t in range(4)]
    for t, cx in enumerate(cols):
        o.append(T(cx, 26, f"after token {t}", "svg-text", 14, weight=600))
    # top: notebook
    o.append(T(30, 70, "Attention", "svg-text", 15, "start", 600))
    o.append(T(30, 92, "KV cache: one row", "svg-soft", 13, "start"))
    o.append(T(30, 110, "per token (notebook)", "svg-soft", 13, "start"))
    for t, cx in enumerate(cols):
        for j in range(t + 1):
            y = 150 - j * 26
            o.append(R(cx - 60, y, 120, 22, "c-peach", 4))
            o.append(T(cx, y + 16, f"k, v of token {j}", "svg-mono", 12))
        o.append(T(cx, 194, f"{t + 1} row{'s' if t else ''}", "t-peach svg-text", 13, weight=600))
    o.append('<line x1="20" y1="216" x2="1080" y2="216" class="a-grid" stroke-width="1.5"/>')
    # bottom: state
    o.append(T(30, 300, "State-space", "svg-text", 15, "start", 600))
    o.append(T(30, 322, "one state h, updated", "svg-soft", 13, "start"))
    o.append(T(30, 340, "per token (whiteboard)", "svg-soft", 13, "start"))
    for t, cx in enumerate(cols):
        o.append(T(cx, 252, f"input x = {X_IN[t]:g}", "svg-mono", 13))
        o.append(ARROW(f"M{cx} 260 V284", m))
        o.append(R(cx - 55, 288, 110, 48, "c-mint", 8))
        o.append(T(cx, 318, f"h = {H_ST[t]:g}", "svg-mono", 15, weight=600))
        if t:
            o.append(ARROW(f"M{cols[t - 1] + 58} 312 H{cx - 59}", m))
            o.append(T((cols[t - 1] + cx) / 2, 304, "× 0.5", "svg-soft", 12.5))
        o.append(T(cx, 362, "1 number", "t-mint svg-text", 13, weight=600))
    o.append(T(W / 2 + 120, 404, "rule: new h = 0.5 × old h + new input", "svg-soft", 13))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure: layer patterns
def fig_patterns():
    W = 1100
    H = 92 + len(PATTERNS) * 66 + 20
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Layer patterns. Mistral 7B v0.1: 32 sliding layers. Gemma 2 9B: 42 layers alternating sliding and full. Gemma 3 27B: 62 layers, every sixth full. Jamba: 32 layers, attention at 4, 12, 20, 28, the rest Mamba. Nemotron-H 8B: 52 layers, 24 Mamba-2, 4 attention, 24 FFN.">']
    leg = [("c-peach", "full (global) attention"), ("c-sky", "sliding-window attention"), ("c-mint", "Mamba (state-space)"), ("c-cell", "FFN only")]
    lx = 250
    for cls, lab in leg:
        o.append(R(lx, 16, 16, 16, cls, 3)); o.append(T(lx + 24, 29, lab, "svg-text", 13, "start"))
        lx += 24 + len(lab) * 7.2 + 30
    o.append(f'<circle cx="{lx + 8}" cy="24" r="4" class="c-butter"/>'); o.append(T(lx + 20, 29, "MoE", "svg-text", 13, "start"))
    X0, cw, cg = 250, 11, 2.5
    for r, (name, sub, cells, moe) in enumerate(PATTERNS):
        y = 66 + r * 66
        o.append(T(X0 - 16, y + 11, name, "svg-text", 14.5, "end", 600))
        o.append(T(X0 - 16, y + 29, sub, "svg-soft", 12.5, "end"))
        cls = {"S": "c-sky", "F": "c-peach", "M": "c-mint", "P": "c-cell"}
        for i, c in enumerate(cells):
            o.append(R(X0 + i * (cw + cg), y, cw, 26, cls[c], 2))
            if moe and moe[i]:
                o.append(f'<circle cx="{X0 + i * (cw + cg) + cw / 2:.1f}" cy="{y + 34}" r="3" class="c-butter"/>')
        n_att = sum(c == "F" for c in cells)
        txt = f"{len(cells)} layers"
        if any(c == "M" for c in cells):
            txt += f", {n_att} attention"
        elif n_att == 0:
            txt += ", all sliding"
        else:
            txt += f", {n_att} global"
        o.append(T(X0 - 16, y + 47, txt, "svg-mono", 12, "end"))
    o.append(T(X0, H - 12, "layer 0 →", "svg-faint", 12, "start"))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure: memory per layer
def fig_mem():
    W, H = 1100, 440
    X0, X1, Y0, Y1 = 140, 860, 40, 360           # plot box: Y0 top, Y1 bottom
    TMAX, MMAX = 131072, 512
    sx = lambda t: X0 + t / TMAX * (X1 - X0)
    sy = lambda mib: Y1 - mib / MMAX * (Y1 - Y0)
    full = lambda t: KV_MISTRAL * t / MIB
    slid = lambda t: KV_MISTRAL * min(t, 4096) / MIB
    mamba = MAMBA_STATE * 2 / MIB
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Line chart of memory per layer versus context length. Full attention rises in a straight line to 512 MiB at 131,072 tokens. Sliding window rises to 16 MiB at 4,096 tokens and stays flat. Mamba stays at 0.31 MiB.">']
    for v in range(0, MMAX + 1, 128):
        o.append(f'<line x1="{X0}" y1="{sy(v):.1f}" x2="{X1}" y2="{sy(v):.1f}" class="a-grid"/>')
        o.append(T(X0 - 10, sy(v) + 4, f"{v}", "svg-faint", 12, "end"))
    for t in range(0, TMAX + 1, 32768):
        o.append(f'<line x1="{sx(t):.1f}" y1="{Y0}" x2="{sx(t):.1f}" y2="{Y1}" class="a-grid"/>')
        o.append(T(sx(t), Y1 + 22, f"{t // 1024}K" if t else "0", "svg-faint", 12))
    o.append(f'<path d="M{X0} {Y1} H{X1}" class="a-line"/><path d="M{X0} {Y0} V{Y1}" class="a-line"/>')
    o.append(T((X0 + X1) / 2, Y1 + 48, "context length (tokens)", "svg-soft", 13))
    o.append(T(X0 - 10, Y0 - 16, "MiB per layer, one sequence", "svg-soft", 13, "start"))
    o.append(f'<path d="M{sx(0):.1f} {sy(0):.1f} L{sx(TMAX):.1f} {sy(full(TMAX)):.1f}" class="l-peach" stroke-width="3" fill="none"/>')
    o.append(f'<path d="M{sx(0):.1f} {sy(0):.1f} L{sx(4096):.1f} {sy(slid(4096)):.1f} L{sx(TMAX):.1f} {sy(slid(TMAX)):.1f}" class="l-sky" stroke-width="3" fill="none"/>')
    o.append(f'<path d="M{sx(0):.1f} {sy(mamba):.1f} L{sx(TMAX):.1f} {sy(mamba):.1f}" class="l-mint" stroke-width="3" fill="none" stroke-dasharray="7 5"/>')
    # dots and labels
    for t in (32768, 131072):
        o.append(f'<circle cx="{sx(t):.1f}" cy="{sy(full(t)):.1f}" r="4.5" class="c-peach"/>')
    o.append(T(sx(32768) - 12, sy(full(32768)) - 12, f"{full(32768):.0f} MiB at 32K", "svg-mono", 12.5, "end"))
    o.append(T(X1 + 34, sy(full(TMAX)) + 4, "full attention", "t-peach svg-text", 13.5, "start", 600))
    o.append(T(X1 + 34, sy(full(TMAX)) + 22, f"{full(TMAX):.0f} MiB", "svg-mono", 12.5, "start"))
    o.append(T(X1 + 34, sy(slid(TMAX)) - 18, "sliding, W = 4,096", "t-sky svg-text", 13.5, "start", 600))
    o.append(T(X1 + 34, sy(slid(TMAX)) - 1, f"{slid(TMAX):.0f} MiB, flat", "svg-mono", 12.5, "start"))
    o.append(T(X1 + 34, sy(mamba) + 16, "Mamba state", "t-mint svg-text", 13.5, "start", 600))
    o.append(T(X1 + 34, sy(mamba) + 34, f"{mamba:.2f} MiB, flat", "svg-mono", 12.5, "start"))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- widget 1: mask grid
SENT = ["The", "robot", "picked", "up", "the", "red", "ball", "and", "then", "dropped", "it", "."]

def cells(T_, W_):
    return sum(min(i + 1, W_) for i in range(T_))
assert cells(12, 4) == 42 and cells(12, 12) == 78 and cells(6, 3) == 15

MASK_JS = r"""
(function () {
  const TOK = %s, N = TOK.length;
  const sw = document.getElementById('mk-w'), wv = document.getElementById('mk-wv');
  const box = document.getElementById('mk-box'), out = document.getElementById('mk-out');
  let sel = 10;
  const cs = 30, cg = 4, st = cs + cg, x0 = 420, y0 = 96;
  function draw() {
    const W = +sw.value; wv.textContent = W;
    let s = '<svg viewBox="0 0 1100 ' + (y0 + N * st + 20) + '" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Attention mask grid: rows are the looking token, columns the token looked at.">';
    s += '<text x="' + (x0 - 120) + '" y="' + (y0 - 62) + '" class="svg-faint" font-size="12.5" text-anchor="end">looking token ↓</text>';
    s += '<text x="' + (x0 + N * st / 2) + '" y="20" class="svg-faint" font-size="12.5" text-anchor="middle">token being looked at →</text>';
    TOK.forEach((w, j) => {
      const cx = x0 + j * st + cs / 2, cy = y0 - 10;
      s += '<text x="' + cx + '" y="' + cy + '" class="svg-mono" font-size="12.5" text-anchor="start" transform="rotate(-50 ' + cx + ' ' + cy + ')">' + w + '</text>';
    });
    let tot = 0;
    for (let i = 0; i < N; i++) {
      const y = y0 + i * st, on = i === sel;
      s += '<g class="row" data-i="' + i + '">';
      s += '<rect class="lab ' + (on ? 'c-mint' : 'c-cell') + '" x="' + (x0 - 112) + '" y="' + y + '" width="100" height="' + cs + '" rx="5"/>';
      s += '<text x="' + (x0 - 62) + '" y="' + (y + 20) + '" class="svg-mono" font-size="13" text-anchor="middle" font-weight="' + (on ? 600 : 400) + '">' + TOK[i] + '</text>';
      for (let j = 0; j < N; j++) {
        const ok = j <= i && j > i - W, past = j <= i && !ok;
        if (ok) tot++;
        const cls = ok ? 'c-mint' : (past ? 'c-sky' : 'c-cell');
        s += '<rect class="' + cls + ' fade" x="' + (x0 + j * st) + '" y="' + y + '" width="' + cs + '" height="' + cs + '" rx="4"' + (past ? ' opacity="0.5"' : '') + '/>';
      }
      s += '</g>';
    }
    const yy = y0 + sel * st - 3;
    s += '<rect x="' + (x0 - 3) + '" y="' + yy + '" width="' + (N * st + 2) + '" height="' + (cs + 6) + '" rx="6" class="a-line" stroke-width="2"/>';
    s += '<text x="' + (x0 + N * st + 24) + '" y="' + (y0 + 20) + '" class="svg-text" font-size="14" font-weight="600">pairs allowed</text>';
    s += '<text x="' + (x0 + N * st + 24) + '" y="' + (y0 + 44) + '" class="svg-mono" font-size="14">' + tot + ' of 78</text>';
    s += '<text x="' + (x0 + N * st + 24) + '" y="' + (y0 + 66) + '" class="svg-soft" font-size="13">(full causal: 78)</text>';
    s += '</svg>';
    box.innerHTML = s;
    box.querySelectorAll('.row').forEach(g => g.addEventListener('click', () => { sel = +g.dataset.i; draw(); }));
    const seen = [], missed = [];
    for (let j = 0; j <= sel; j++) (j > sel - W ? seen : missed).push(TOK[j]);
    out.innerHTML = '“' + TOK[sel] + '” (position ' + sel + ') attends to <b>' + seen.length + '</b> token' + (seen.length === 1 ? '' : 's') + ': ' + seen.join(' ') +
      (missed.length ? '<br><span class="soft">out of this layer’s reach: ' + missed.join(' ') + '</span>' : '<br><span class="soft">nothing is out of reach: the window covers the whole past</span>');
  }
  sw.addEventListener('input', draw);
  draw();
})();
""" % json.dumps(SENT)

# ---------------------------------------------------------------- widget 2: receptive field through layers
RF_T, RF_W, RF_L = 16, 3, 5
for k in range(1, RF_L + 1):        # same reach as the NumPy run: 3, 5, 7, 9, 11
    assert k * (RF_W - 1) + 1 == [3, 5, 7, 9, 11][k - 1]

RF_JS = r"""
(function () {
  const TT = %d, W = %d, LMAX = %d;
  const box = document.getElementById('rf-box'), cap = document.getElementById('rf-cap');
  const bp = document.getElementById('rf-prev'), bn = document.getElementById('rf-next');
  const bplay = document.getElementById('rf-play'), brs = document.getElementById('rf-reset');
  let k = 1, timer = null;
  const cw = 46, cg = 12, x0 = 150, rh = 34, rg = 26;
  const rowY = l => 40 + (LMAX - l) * (rh + rg);
  const first = (l, kk) => TT - 1 - (kk - l) * (W - 1);
  function render() {
    let s = '<svg viewBox="0 0 1100 ' + (rowY(0) + rh + 40) + '" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Rows of tokens for the input and each layer; highlighted cells form a cone under the last token.">';
    for (let l = 0; l <= LMAX; l++) {
      const y = rowY(l), active = l <= k;
      s += '<text x="' + (x0 - 18) + '" y="' + (y + 22) + '" class="' + (active ? 'svg-text' : 'svg-faint') + '" font-size="13.5" text-anchor="end" font-weight="' + (active ? 600 : 400) + '">' + (l === 0 ? 'input tokens' : 'layer ' + l) + '</text>';
      if (active && l < k) {
        const f = first(l + 1, k);
        for (let p = Math.max(f, 0); p < TT; p++) {
          for (let q = Math.max(p - W + 1, 0); q <= p; q++) {
            s += '<path d="M' + (x0 + p * (cw + cg) + cw / 2) + ' ' + (rowY(l + 1) + rh) + ' L' + (x0 + q * (cw + cg) + cw / 2) + ' ' + y + '" class="a-line" stroke-width="1" opacity="0.55"/>';
          }
        }
      }
      for (let p = 0; p < TT; p++) {
        const x = x0 + p * (cw + cg);
        const lit = active && p >= first(l, k);
        const cls = !active ? 'c-cell' : (lit ? (l === k ? 'c-peach' : 'c-mint') : 'c-cell');
        s += '<rect x="' + x + '" y="' + y + '" width="' + cw + '" height="' + rh + '" rx="5" class="' + cls + ' fade"' + (active ? '' : ' opacity="0.35"') + '/>';
        if (l === 0) s += '<text x="' + (x + cw / 2) + '" y="' + (y + 22) + '" class="svg-mono" font-size="13" text-anchor="middle">' + p + '</text>';
      }
    }
    const n = k * (W - 1) + 1;
    s += '<text x="' + (x0) + '" y="' + (rowY(0) + rh + 30) + '" class="svg-soft" font-size="13">input positions 0 to ' + (TT - 1) + '; the last token (position ' + (TT - 1) + ') is the peach cell at the top</text>';
    s += '</svg>';
    box.innerHTML = s;
    const a = TT - n;
    cap.innerHTML = '<span class="n">' + k + ' / ' + LMAX + ' layers</span>' + (k === 1
      ? 'One layer: the last token attends to positions 13, 14 and 15, its window of W = 3. Everything else is out of reach.'
      : 'With ' + k + ' layers, the last token draws on <b>' + n + ' input tokens</b> (positions ' + a + ' to ' + (TT - 1) + '): ' + k + ' × (W − 1) + 1 = ' + n +
        '. Each layer below passes on what its own window saw, so the cone widens by W − 1 = ' + (W - 1) + ' per layer.');
    bp.disabled = k === 1; bn.disabled = k === LMAX;
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; } bplay.textContent = 'Play'; bplay.classList.remove('on'); }
  bp.addEventListener('click', () => { stop(); if (k > 1) { k--; render(); } });
  bn.addEventListener('click', () => { stop(); if (k < LMAX) { k++; render(); } });
  brs.addEventListener('click', () => { stop(); k = 1; render(); });
  bplay.addEventListener('click', () => {
    if (timer) { stop(); return; }
    if (k === LMAX) k = 0;
    bplay.textContent = 'Pause'; bplay.classList.add('on');
    k++; render();
    timer = setInterval(() => { if (k >= LMAX) { stop(); return; } k++; render(); }, 1800);
  });
  render();
})();
""" % (RF_T, RF_W, RF_L)

# ---------------------------------------------------------------- code blocks (outputs from real runs, NumPy 1.26)
CODE_MASK = """<pre class="code">import numpy as np

T, W = 6, 3
i = np.arange(T)[:, None]          # row = the token doing the looking
j = np.arange(T)[None, :]          # column = the token being looked at
causal  = j <= i                   # no peeking at the future
sliding = causal & (j > i - W)     # ...and nothing older than W tokens
print(sliding.astype(int))
print("full causal:", causal.sum(), "pairs   sliding:", sliding.sum(), "pairs")

<span class="out">[[1 0 0 0 0 0]</span>
<span class="out"> [1 1 0 0 0 0]</span>
<span class="out"> [1 1 1 0 0 0]</span>
<span class="out"> [0 1 1 1 0 0]</span>
<span class="out"> [0 0 1 1 1 0]</span>
<span class="out"> [0 0 0 1 1 1]]</span>
<span class="out">full causal: 21 pairs   sliding: 15 pairs</span></pre>"""

CODE_REACH = """<pre class="code">T, W = 16, 3
i = np.arange(T)[:, None]; j = np.arange(T)[None, :]
M = ((j <= i) & (j > i - W)).astype(int)     # one layer's sliding mask

reach = np.eye(T, dtype=int)                 # before any layer: each token is just itself
for layer in range(1, 6):
    reach = (M @ reach > 0).astype(int)      # what my neighbours could see, I can now see
    print(f"after {layer} layers, the last token draws on {reach[-1].sum()} tokens")

<span class="out">after 1 layers, the last token draws on 3 tokens</span>
<span class="out">after 2 layers, the last token draws on 5 tokens</span>
<span class="out">after 3 layers, the last token draws on 7 tokens</span>
<span class="out">after 4 layers, the last token draws on 9 tokens</span>
<span class="out">after 5 layers, the last token draws on 11 tokens</span></pre>"""

CODE_SSM = """<pre class="code">x = np.array([1.0, 0.0, 0.0, 2.0])   # one number per token
a, b = 0.5, 1.0                      # keep half of the old summary, add the new token
h = 0.0                              # the state: one number, whatever the length
for t, xt in enumerate(x):
    h = a * h + b * xt
    print(f"token {t}: x = {xt}  ->  state h = {h}")

<span class="out">token 0: x = 1.0  -&gt;  state h = 1.0</span>
<span class="out">token 1: x = 0.0  -&gt;  state h = 0.5</span>
<span class="out">token 2: x = 0.0  -&gt;  state h = 0.25</span>
<span class="out">token 3: x = 2.0  -&gt;  state h = 2.125</span></pre>"""

def esc_code(s):
    head, sep, tail = s.partition("\n\n<span")
    head = head.replace("<=", "&lt;=").replace(" < ", " &lt; ").replace("->", "-&gt;").replace("> 0", "&gt; 0").replace("(j > ", "(j &gt; ")
    return head + sep + tail

if __name__ == "__main__":
    PAGE = open("tools/notes/note20_body.html").read()
    PAGE = (PAGE.replace("{{FIG_ROLL}}", fig_roll()).replace("{{FIG_SSM}}", fig_ssm())
            .replace("{{FIG_PATTERNS}}", fig_patterns()).replace("{{FIG_MEM}}", fig_mem())
            .replace("{{CODE_MASK}}", esc_code(CODE_MASK)).replace("{{CODE_REACH}}", esc_code(CODE_REACH))
            .replace("{{CODE_SSM}}", esc_code(CODE_SSM))
            .replace("{{JS}}", MASK_JS + RF_JS))
    assert "{{" not in PAGE, "unfilled placeholder"
    import sys; sys.path.insert(0, "tools/notes")
    from highlight import highlight
    PAGE = highlight(PAGE)
    open("inference/20-sliding-window-hybrid-attention.html", "w").write(PAGE)
    print("Gemma 3 27B at 128K: all-global", g3_all / GIB, "GiB, 5:1", round(g3_mix / GIB, 2), "GiB")
    print("built inference/20-sliding-window-hybrid-attention.html")

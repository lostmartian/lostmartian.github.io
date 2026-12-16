"""Builds inference/19-mixture-of-experts.html. Diagrams are generated SVG and the widgets are
vanilla JS (colours come from CSS classes in assets/note.css, so they follow light/dark mode).
All model numbers are computed here from the published configs and cross-checked with NumPy
(Mixtral's total matches its checkpoint index: 93,405,585,408 bytes = 46,702,792,704 BF16 params).
Usage (from the repo root): python3 tools/notes/note19.py"""
import json
import math
import random

def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'

def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'

def MARKER(mid):
    return (f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="currentColor" class="svg-faint"/></marker></defs>')

def ARROW(d, mid, extra=""):
    return f'<path d="{d}" class="a-line" stroke-width="1.8" marker-end="url(#{mid})" {extra}/>'

# ---------------------------------------------------------------- model arithmetic (from configs)
D, L, FF, V, KVH, HD = 4096, 32, 14336, 32000, 8, 128          # Mixtral / Mistral 7B shape
ATTN = D * D * 2 + D * KVH * HD * 2                              # q, o + k, v
EXPERT = 3 * D * FF                                              # SwiGLU: w1, w3, w2
NORMS = 2 * D
EMB = 2 * V * D + D                                              # embed + lm_head + final norm

def mix(n, k):
    router = D * n if n > 1 else 0
    tot = L * (ATTN + n * EXPERT + router + NORMS) + EMB
    act = L * (ATTN + k * EXPERT + router + NORMS) + EMB
    return tot, act

MIX_TOT, MIX_ACT = mix(8, 2)
assert MIX_TOT * 2 == 93405585408, MIX_TOT          # Mixtral index.json total_size
MIS_TOT, _ = mix(1, 1)
L70 = 80 * (8192 * 8192 * 2 + 8192 * 1024 * 2 + 3 * 8192 * 28672 + 2 * 8192) + 2 * 128256 * 8192 + 8192
assert abs(MIS_TOT / 1e9 - 7.24) < 0.01 and abs(L70 / 1e9 - 70.55) < 0.01
assert abs(ATTN / 1e6 - 41.94) < 0.01 and abs(EXPERT / 1e6 - 176.16) < 0.01
SHARED = MIX_TOT - 8 * L * EXPERT                                # non-expert params of Mixtral
SLOT_BYTES = L * EXPERT * 2                                      # one expert index across 32 layers, BF16

# ---------------------------------------------------------------- figure 1: dense FFN vs MoE layer
def fig_layer():
    W, H = 1100, 470
    m = "arl"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Left: a dense layer where every token goes through one FFN of 176 million parameters. Right: an MoE layer where a router scores 8 experts and each token goes through its top 2; their outputs are mixed with the gate weights.">', MARKER(m)]
    # left panel
    cx = 190
    o.append(T(cx, 28, "Dense layer", "svg-text", 17, weight=600))
    o.append(T(cx, 50, "Mistral 7B, GPT-2: one FFN per layer", "svg-soft", 13))
    o.append(R(cx - 90, 80, 180, 34, "c-cell", 6)); o.append(T(cx, 102, "out (T, 4096)", "svg-mono", 13))
    o.append(ARROW(f"M{cx} 176 V118", m))
    o.append(R(cx - 120, 180, 240, 120, "c-sky", 10))
    o.append(T(cx, 222, "FFN (SwiGLU)", "svg-text", 15, weight=600))
    o.append(T(cx, 246, "176 M parameters", "svg-soft", 13))
    o.append(T(cx, 268, "every token uses all of it", "svg-soft", 13))
    o.append(ARROW(f"M{cx} 392 V304", m))
    o.append(R(cx - 90, 396, 180, 34, "c-cell", 6)); o.append(T(cx, 418, "x (T, 4096)", "svg-mono", 13))
    o.append(T(cx, 456, "from attention + norm", "svg-faint", 12.5))
    o.append('<line x1="390" y1="20" x2="390" y2="450" class="a-grid" stroke-width="1.5"/>')
    # right panel
    cx = 760
    o.append(T(cx, 28, "MoE layer", "svg-text", 17, weight=600))
    o.append(T(cx, 50, "Mixtral 8x7B: 8 experts, each token uses 2", "svg-soft", 13))
    o.append(R(cx - 90, 80, 180, 34, "c-cell", 6)); o.append(T(cx, 102, "out (T, 4096)", "svg-mono", 13))
    o.append(f'<circle cx="{cx}" cy="156" r="20" class="c-mint"/>')
    o.append(T(cx, 162, "Σ", "svg-text", 17, weight=600))
    o.append(ARROW(f"M{cx} 134 V118", m))
    o.append(T(cx + 30, 152, "weighted sum:", "svg-soft", 12.5, "start"))
    o.append(T(cx + 30, 169, "g₁·E₂(x) + g₂·E₅(x)", "svg-mono", 12.5, "start"))
    ew, eg = 62, 12
    x0 = cx - (8 * ew + 7 * eg) / 2
    chosen = (2, 5)
    for e in range(8):
        ex = x0 + e * (ew + eg)
        cls = "c-mint" if e in chosen else "c-cell"
        o.append(R(ex, 210, ew, 60, cls, 8))
        o.append(T(ex + ew / 2, 236, f"E{e}", "svg-text", 14, weight=600))
        o.append(T(ex + ew / 2, 256, "176 M", "svg-soft", 11.5))
    for e in chosen:
        ex = x0 + e * (ew + eg) + ew / 2
        o.append(ARROW(f"M{ex} 207 L{cx + (ex - cx) * 0.12} 179", m))
        o.append(f'<path d="M{cx} 320 L{ex} 274" class="a-line" stroke-width="1.8"/>')
    for e in range(8):
        if e not in chosen:
            ex = x0 + e * (ew + eg) + ew / 2
            o.append(f'<path d="M{cx} 320 L{ex} 274" class="a-grid" stroke-width="1.2" stroke-dasharray="3 4"/>')
    o.append(R(cx - 80, 320, 160, 38, "c-butter", 8))
    o.append(T(cx, 344, "router 4096 → 8", "svg-text", 13.5, weight=600))
    o.append(T(cx - 92, 336, "logits (T, 8)", "svg-mono", 12, "end"))
    o.append(T(cx - 92, 353, "keep top-2 per token", "svg-soft", 12, "end"))
    o.append(T(cx + 92, 336, "stored: 8 × 176 M = 1.41 B / layer", "svg-soft", 12, "start"))
    o.append(T(cx + 92, 353, "used: 2 × 176 M = 352 M / token", "t-mint svg-text", 12, "start", 600))
    o.append(ARROW(f"M{cx} 392 V362", m))
    o.append(R(cx - 90, 396, 180, 34, "c-cell", 6)); o.append(T(cx, 418, "x (T, 4096)", "svg-mono", 13))
    o.append(T(cx, 456, "solid lines: the 2 experts this token picked; dashed: skipped", "svg-faint", 12.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 2: stored vs used
def fig_memcomp():
    rows = [("Mistral 7B", "dense", MIS_TOT / 1e9, MIS_TOT / 1e9),
            ("Mixtral 8x7B", "MoE, 2 of 8", MIX_TOT / 1e9, MIX_ACT / 1e9),
            ("Llama 3.1 70B", "dense", L70 / 1e9, L70 / 1e9),
            ("DeepSeek-V3", "MoE, 8 of 256 + 1", 671.0, 37.0)]
    W, H = 1100, 120 + len(rows) * 84
    X0, X1, top = 230, 1000, 70
    sc = (X1 - X0) / 700
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Horizontal bars of parameters stored versus parameters used per token. Mistral 7B: 7.2 and 7.2. Mixtral: 46.7 and 12.9. Llama 3.1 70B: 70.6 and 70.6. DeepSeek-V3: 671 and 37 billion.">']
    o.append(R(X0, 18, 16, 16, "c-sky", 3)); o.append(T(X0 + 24, 31, "stored: must sit in GPU memory (total)", "svg-text", 13, "start"))
    o.append(R(X0 + 330, 18, 16, 16, "c-mint", 3)); o.append(T(X0 + 354, 31, "used per token: sets the compute (active)", "svg-text", 13, "start"))
    gy1 = top + len(rows) * 84
    for v in range(0, 701, 100):
        x = X0 + v * sc
        o.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{gy1}" class="a-grid"/>')
        o.append(T(x, gy1 + 20, f"{v}", "svg-faint", 12))
    o.append(T((X0 + X1) / 2, gy1 + 42, "billions of parameters", "svg-soft", 12.5))
    for i, (name, kind, tot, act) in enumerate(rows):
        y = top + i * 84
        o.append(T(X0 - 16, y + 22, name, "svg-text", 14.5, "end", 600))
        o.append(T(X0 - 16, y + 42, kind, "svg-soft", 12.5, "end"))
        o.append(R(X0, y + 6, max(tot * sc, 2), 24, "c-sky", 3))
        o.append(T(X0 + tot * sc + 8, y + 23, f"{tot:.1f} B" if tot < 100 else f"{tot:.0f} B", "svg-mono", 12.5, "start"))
        o.append(R(X0, y + 36, max(act * sc, 2), 24, "c-mint", 3))
        lab = (f"{act:.1f} B" if act < 100 else f"{act:.0f} B")
        if act < tot:
            lab += f"  ({act / tot * 100:.0f}% of stored)"
        o.append(T(X0 + act * sc + 8, y + 53, lab, "svg-mono", 12.5, "start"))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 3: load balance
def aux(f, p):
    return len(f) * sum(a * b for a, b in zip(f, p))

F_COL, P_COL = [1, 0, 0, 0], [0.7, 0.1, 0.1, 0.1]
F_BAL, P_BAL = [0.25] * 4, [0.25] * 4
assert abs(aux(F_COL, P_COL) - 2.8) < 1e-9 and abs(aux(F_BAL, P_BAL) - 1.0) < 1e-9

def fig_balance():
    W, H = 1100, 300
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Two bar charts of the share of tokens per expert. Collapsed: expert 0 gets 100 percent, the rest 0; balance loss 2.8. Balanced: each expert gets 25 percent; balance loss 1.0.">']
    for p, (title, f, val, cls) in enumerate([("Collapsed router", F_COL, aux(F_COL, P_COL), "c-peach"),
                                              ("Balanced router", F_BAL, aux(F_BAL, P_BAL), "c-mint")]):
        cx = 275 + p * 550
        o.append(T(cx, 30, title, "svg-text", 16, weight=600))
        base, ph, bw, bg = 230, 160, 70, 30
        x0 = cx - (4 * bw + 3 * bg) / 2
        o.append(f'<line x1="{x0 - 10}" y1="{base}" x2="{x0 + 4 * bw + 3 * bg + 10}" y2="{base}" class="a-line"/>')
        for e, v in enumerate(f):
            bx = x0 + e * (bw + bg)
            if v > 0:
                o.append(R(bx, base - v * ph, bw, v * ph, cls, 4))
            o.append(T(bx + bw / 2, base - v * ph - 8, f"{v * 100:.0f}%", "svg-mono", 12.5))
            o.append(T(bx + bw / 2, base + 20, f"expert {e}", "svg-soft", 12.5))
        o.append(T(cx, base + 52, f"N · Σ fᵢ · Pᵢ = {val:.1f}", "svg-mono", 14, weight=600))
    o.append('<line x1="550" y1="20" x2="550" y2="290" class="a-grid" stroke-width="1.5"/>')
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- widget 1: toy router step-through
TOKS = ["The", "cat", "sat", "on", "the", "mat", "because", "it"]

def router_data():
    r = random.Random(14)
    d = 6
    X = [[r.gauss(0, 1) for _ in range(d)] for _ in TOKS]
    Wr = [[r.gauss(0, 1) for _ in range(8)] for _ in range(d)]
    out = []
    for x in X:
        lg = [sum(x[a] * Wr[a][e] for a in range(d)) for e in range(8)]
        mx = max(lg)
        ex = [math.exp(v - mx) for v in lg]
        s = sum(ex)
        p = [v / s for v in ex]
        top = sorted(range(8), key=lambda e: -p[e])[:2]
        g = [p[e] / (p[top[0]] + p[top[1]]) for e in top]
        out.append({"p": [round(v, 3) for v in p], "top": top, "g": [round(v, 2) for v in g]})
    return out

RD = router_data()
LOAD = [0] * 8
for t in RD:
    for e in t["top"]:
        LOAD[e] += 1
assert LOAD == [3, 1, 2, 5, 0, 3, 0, 2], LOAD

def router_caps():
    caps = ["Eight tokens are waiting. Each will be scored against all 8 experts, and only its top 2 will run. Press Next."]
    for tok, t in zip(TOKS, RD):
        a, b = t["top"]
        caps.append(f"“{tok}”: the router's softmax gives expert {a} the most ({t['p'][a]:.2f}) and expert {b} the second most ({t['p'][b]:.2f}). "
                    f"Keep those two and renormalise: gate weights {t['g'][0]:.2f} and {t['g'][1]:.2f}. The other 6 experts do no work for this token.")
    busiest = LOAD.index(max(LOAD))
    idle = [str(e) for e, v in enumerate(LOAD) if v == 0]
    caps.append(f"Done: 8 tokens × 2 = 16 expert jobs. A perfectly even split would give each expert 2, but expert {busiest} got {max(LOAD)} "
                f"and experts {' and '.join(idle)} got none. Trained routers are pushed towards even loads (section 08).")
    return caps

ROUTER_JS = r"""
(function () {
  const TOK = %s, D = %s, CAP = %s;
  const box = document.getElementById('rt-box'), cap = document.getElementById('rt-cap');
  const bp = document.getElementById('rt-prev'), bn = document.getElementById('rt-next');
  const bplay = document.getElementById('rt-play'), brs = document.getElementById('rt-reset');
  const N = TOK.length, LAST = N + 1;
  let step = 0, timer = null;
  const tw = 110, tg = 12, tx0 = (1100 - (N * tw + (N - 1) * tg)) / 2;
  const ew = 96, eg = 24, ex0 = (1100 - (8 * ew + 7 * eg)) / 2;
  const base = 290, ph = 170;
  function t(x, y, s, cls, size, anchor, w) {
    return '<text x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" class="' + (cls || 'svg-text') + '" font-size="' + (size || 14) +
      '" text-anchor="' + (anchor || 'middle') + '" font-weight="' + (w || 400) + '">' + s + '</text>';
  }
  function r(x, y, w, h, cls, rx) {
    return '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + w.toFixed(1) + '" height="' + h.toFixed(1) + '" rx="' + (rx || 4) + '" class="' + cls + '"/>';
  }
  function render() {
    const cur = (step >= 1 && step <= N) ? step - 1 : -1;
    const load = [0, 0, 0, 0, 0, 0, 0, 0];
    for (let i = 0; i < Math.min(step, N); i++) D[i].top.forEach(e => load[e]++);
    let s = '<svg viewBox="0 0 1100 400" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Router step-through: tokens on top, the current token\'s router probabilities as bars, experts with token counts below.">';
    TOK.forEach((w, i) => {
      const x = tx0 + i * (tw + tg);
      const cls = i === cur ? 'c-mint' : (i < Math.min(step, N) ? 'c-sky' : 'c-cell');
      s += r(x, 22, tw, 36, cls, 6) + t(x + tw / 2, 45, w, 'svg-mono', 14, 'middle', i === cur ? 600 : 400);
    });
    s += t(16, 102, cur >= 0 ? 'router probabilities for “' + TOK[cur] + '”' : (step === LAST ? 'final load per expert' : 'router probabilities appear here'), 'svg-faint', 12.5, 'start');
    s += '<line x1="' + (ex0 - 10) + '" y1="' + base + '" x2="' + (ex0 + 8 * ew + 7 * eg + 10) + '" y2="' + base + '" class="a-line"/>';
    for (let e = 0; e < 8; e++) {
      const x = ex0 + e * (ew + eg), cxe = x + ew / 2;
      const chosen = cur >= 0 && D[cur].top.indexOf(e) >= 0;
      if (cur >= 0) {
        const p = D[cur].p[e], h = Math.max(p * ph, 1.5);
        s += r(x + 18, base - h, ew - 36, h, chosen ? 'c-mint fade' : 'c-sky fade', 3);
        s += t(cxe, base - h - 8, p.toFixed(2), 'svg-mono', 12.5, 'middle', chosen ? 600 : 400);
        if (chosen) {
          const tx = tx0 + cur * (tw + tg) + tw / 2;
          s += '<path d="M' + tx.toFixed(1) + ' 60 L' + cxe.toFixed(1) + ' ' + (base - h - 24).toFixed(1) + '" class="a-line" stroke-dasharray="4 4"/>';
        }
      }
      if (step === LAST) {
        const h = load[e] / 5 * 120;
        if (load[e]) s += r(x + 18, base - h, ew - 36, h, load[e] > 2 ? 'c-peach fade' : 'c-mint fade', 3);
        s += t(cxe, base - h - 8, load[e] + (load[e] === 1 ? ' token' : ' tokens'), 'svg-mono', 12.5, 'middle', 600);
      }
      s += r(x, 306, ew, 50, chosen ? 'c-mint' : 'c-cell', 8);
      s += t(cxe, chosen ? 327 : 336, 'expert ' + e, 'svg-text', 13.5, 'middle', 600);
      if (chosen) s += t(cxe, 346, 'gate ' + D[cur].g[D[cur].top.indexOf(e)].toFixed(2), 't-mint svg-text', 12.5, 'middle', 600);
      s += t(cxe, 378, load[e] + (load[e] === 1 ? ' token so far' : ' tokens so far'), load[e] ? 'svg-soft' : 'svg-faint', 12, 'middle');
    }
    s += '</svg>';
    box.innerHTML = s;
    cap.innerHTML = '<span class="n">step ' + step + ' / ' + LAST + '</span>' + CAP[step];
    bp.disabled = step === 0; bn.disabled = step === LAST;
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; } bplay.textContent = 'Play'; bplay.classList.remove('on'); }
  bp.addEventListener('click', () => { stop(); if (step > 0) { step--; render(); } });
  bn.addEventListener('click', () => { stop(); if (step < LAST) { step++; render(); } });
  brs.addEventListener('click', () => { stop(); step = 0; render(); });
  bplay.addEventListener('click', () => {
    if (timer) { stop(); return; }
    if (step === LAST) step = 0;
    bplay.textContent = 'Pause'; bplay.classList.add('on');
    step++; render();
    timer = setInterval(() => { if (step >= LAST) { stop(); return; } step++; render(); }, 2200);
  });
  render();
})();
""" % (json.dumps(TOKS), json.dumps(RD), json.dumps(router_caps(), ensure_ascii=False))

# ---------------------------------------------------------------- widget 2: N and k explorer
EXPLORER_JS = r"""
(function () {
  const D = %d, L = %d, ATTN = %d, EXPERT = %d, NORMS = %d, EMB = %d;
  const sn = document.getElementById('ex-n'), sk = document.getElementById('ex-k');
  const nv = document.getElementById('ex-nv'), kv = document.getElementById('ex-kv');
  const box = document.getElementById('ex-box'), out = document.getElementById('ex-out');
  function sizes(n, k) {
    const router = n > 1 ? D * n : 0;
    return [L * (ATTN + n * EXPERT + router + NORMS) + EMB, L * (ATTN + k * EXPERT + router + NORMS) + EMB];
  }
  const MAXT = sizes(32, 1)[0];
  const B = v => (v / 1e9).toFixed(2) + ' B';
  function draw() {
    const n = +sn.value;
    sk.max = Math.min(n, 16);
    if (+sk.value > n) sk.value = n;
    const k = +sk.value;
    nv.textContent = n; kv.textContent = k;
    const [tot, act] = sizes(n, k);
    let s = '<svg viewBox="0 0 1100 214" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Expert squares, with the ones a token uses highlighted, and bars for stored versus used parameters.">';
    s += '<text x="16" y="30" class="svg-soft" font-size="12.5">experts in each layer</text>';
    s += '<text x="16" y="47" class="svg-faint" font-size="12">(green: used by one token)</text>';
    for (let e = 0; e < n; e++) {
      const x = 230 + (e %% 32) * 24, y = 14 + Math.floor(e / 32) * 24;
      s += '<rect x="' + x + '" y="' + y + '" width="18" height="18" rx="3" class="' + (e < k ? 'c-mint' : 'c-cell') + '"/>';
    }
    const X0 = 230, WID = 760, sc = WID / MAXT;
    const bars = [['stored (total)', tot, 'c-sky', 92], ['used per token (active)', act, 'c-mint', 146]];
    bars.forEach(([lab, v, cls, y]) => {
      s += '<text x="' + (X0 - 14) + '" y="' + (y + 19) + '" class="svg-text" font-size="14" text-anchor="end" font-weight="600">' + lab + '</text>';
      s += '<rect x="' + X0 + '" y="' + y + '" width="' + Math.max(v * sc, 2).toFixed(1) + '" height="28" rx="3" class="' + cls + ' fade"/>';
      s += '<text x="' + (X0 + v * sc + 8).toFixed(1) + '" y="' + (y + 19) + '" class="svg-mono" font-size="13">' + B(v) + '</text>';
    });
    s += '<text x="' + X0 + '" y="200" class="svg-faint" font-size="12">bar scale: up to 32 experts (' + (MAXT / 1e9).toFixed(0) + ' B)</text>';
    s += '</svg>';
    box.innerHTML = s;
    let note = '';
    if (n === 1) note = 'N = 1: one FFN per layer. This is dense <b>Mistral 7B</b>.';
    else if (n === 8 && k === 2) note = 'N = 8, k = 2: this is exactly <b>Mixtral 8x7B</b>.';
    else if (k === n) note = '<span class="warn">k = N: every expert runs for every token, so this costs as much as a dense model of the same size.</span>';
    else note = 'Each token uses ' + k + ' of ' + n + ' experts per layer.';
    out.innerHTML = 'total <b>' + B(tot) + '</b> → ' + (tot * 2 / 1e9).toFixed(1) + ' GB in BF16 &nbsp;·&nbsp; active <b>' + B(act) +
      '</b> → about ' + (2 * act / 1e9).toFixed(1) + ' GFLOPs per token &nbsp;·&nbsp; active / total = ' + (act / tot * 100).toFixed(0) + '%%<br><span class="soft">' + note + '</span>';
  }
  sn.addEventListener('input', draw); sk.addEventListener('input', draw);
  draw();
})();
""" % (D, L, ATTN, EXPERT, NORMS, EMB)

# ---------------------------------------------------------------- widget 3: decode batch scatter
Q_SKIP = math.comb(7, 2) / math.comb(8, 2)
assert Q_SKIP == 0.75
for b, want in [(1, 2.0), (4, 5.46875), (16, 7.9198)]:
    assert abs(8 * (1 - Q_SKIP ** b) - want) < 1e-3
assert abs((SHARED * 2 + 2 * SLOT_BYTES) - MIX_ACT * 2) < 1     # B = 1 reads exactly the active params

BATCH_JS = r"""
(function () {
  const SHARED_B = %d, SLOT_B = %d, ACT = %d, Q = %s;
  const sb = document.getElementById('bt-b'), bv = document.getElementById('bt-bv');
  const box = document.getElementById('bt-box'), out = document.getElementById('bt-out');
  let seed = 1;
  function rng(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function draw() {
    const B = +sb.value; bv.textContent = B;
    const rnd = rng(seed * 7919 + 13);
    const per = [[], [], [], [], [], [], [], []];
    for (let i = 0; i < B; i++) {
      const a = Math.floor(rnd() * 8); let b = Math.floor(rnd() * 7); if (b >= a) b++;
      per[a].push(i); per[b].push(i);
    }
    const used = per.filter(x => x.length).length;
    const expUsed = 8 * (1 - Math.pow(Q, B));
    const ew = 120, eg = 12, x0 = (1100 - (8 * ew + 7 * eg)) / 2;
    let s = '<svg viewBox="0 0 1100 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Eight expert boxes with dots for the tokens routed to each.">';
    for (let e = 0; e < 8; e++) {
      const x = x0 + e * (ew + eg), n = per[e].length;
      s += '<rect x="' + x + '" y="20" width="' + ew + '" height="180" rx="10" class="' + (n ? 'c-mint' : 'c-cell') + '"/>';
      s += '<text x="' + (x + ew / 2) + '" y="42" class="svg-text" font-size="14" text-anchor="middle" font-weight="600">expert ' + e + '</text>';
      if (!n) s += '<text x="' + (x + ew / 2) + '" y="120" class="svg-faint" font-size="13" text-anchor="middle">idle</text>';
      per[e].forEach((tok, j) => {
        const cx = x + 18 + (j %% 7) * 14, cy = 62 + Math.floor(j / 7) * 14;
        s += '<circle cx="' + cx + '" cy="' + cy + '" r="5" class="c-sky"/>';
      });
      s += '<text x="' + (x + ew / 2) + '" y="226" class="svg-mono" font-size="13" text-anchor="middle">' + n + (n === 1 ? ' token' : ' tokens') + '</text>';
    }
    s += '</svg>';
    box.innerHTML = s;
    const gb = v => (v / 1e9).toFixed(1) + ' GB';
    const readDraw = SHARED_B + used * SLOT_B, readAvg = SHARED_B + expUsed * SLOT_B, all = SHARED_B + 8 * SLOT_B;
    out.innerHTML = 'this batch: <b>' + used + ' of 8</b> experts used, ' + (used ? (2 * B / used).toFixed(1) : '0') + ' tokens per used expert &nbsp;·&nbsp; on average: ' +
      expUsed.toFixed(2) + ' experts, ' + (2 * B / expUsed).toFixed(1) + ' tokens each<br>' +
      'weights read this step: <b>' + gb(readDraw) + '</b> (average ' + gb(readAvg) + ', all weights ' + gb(all) + ') &nbsp;·&nbsp; compute: ' + B + ' × ' +
      (2 * ACT / 1e9).toFixed(1) + ' = ' + (B * 2 * ACT / 1e9).toFixed(0) + ' GFLOPs' +
      '<br><span class="soft">for comparison, a dense 46.7 B model reads all ' + gb(all) + ' every step, but uses every weight for every token in the batch</span>';
  }
  sb.addEventListener('input', draw);
  document.getElementById('bt-new').addEventListener('click', () => { seed++; draw(); });
  draw();
})();
""" % (SHARED * 2, SLOT_BYTES, MIX_ACT, repr(Q_SKIP))

# ---------------------------------------------------------------- the worked example (run with NumPy 1.26)
CODE_WORKED = """<pre class="code">import numpy as np
np.set_printoptions(precision=3, suppress=True, floatmode="fixed")

x = np.array([1.0, -0.5, 0.3, 0.8])            # one token, d = 4
W_router = np.array([[0.5, -0.3,  0.9,  0.1],   # shape (d, experts) = (4, 4)
                     [0.2,  0.6, -0.4,  0.3],
                     [0.0,  0.1,  0.5, -0.8],
                     [0.4, -0.2,  0.6,  0.2]])

rng = np.random.default_rng(0)                  # 4 tiny experts: 4 -> 8 -> 4
W1 = rng.standard_normal((4, 4, 8)) * 0.5
W2 = rng.standard_normal((4, 8, 4)) * 0.5
def expert(i, v):
    return np.maximum(v @ W1[i], 0) @ W2[i]

logits = x @ W_router                           # 1. one score per expert
probs = np.exp(logits - logits.max())
probs /= probs.sum()                            # 2. softmax
top2 = np.argsort(-probs)[:2]                   # 3. the two best experts
gates = probs[top2] / probs[top2].sum()         # 4. renormalise to sum to 1
y = sum(g * expert(e, x) for g, e in zip(gates, top2))   # 5-6. weighted sum

print("router logits:", logits)
print("softmax:      ", probs)
print("top-2 experts:", top2, " gate weights:", gates)
for e in top2:
    print(f"expert {e} out: ", expert(e, x))
print("MoE output:   ", y)
kept = logits[top2]                             # Mixtral paper's order: top-k, then softmax
print("check:        ", np.exp(kept) / np.exp(kept).sum())

<span class="out">router logits: [ 0.720 -0.730  1.730 -0.130]</span>
<span class="out">softmax:       [0.227 0.053 0.623 0.097]</span>
<span class="out">top-2 experts: [2 0]  gate weights: [0.733 0.267]</span>
<span class="out">expert 2 out:  [ 0.098 -1.002 -0.381 -0.108]</span>
<span class="out">expert 0 out:  [-0.232  0.145 -1.112 -0.733]</span>
<span class="out">MoE output:    [ 0.010 -0.696 -0.576 -0.275]</span>
<span class="out">check:         [0.733 0.267]</span></pre>"""
CODE_WORKED = CODE_WORKED.replace("->", "-&gt;")

if __name__ == "__main__":
    PAGE = open("tools/notes/note19_body.html").read()
    PAGE = (PAGE.replace("{{FIG_LAYER}}", fig_layer()).replace("{{FIG_MEMCOMP}}", fig_memcomp())
            .replace("{{FIG_BALANCE}}", fig_balance()).replace("{{CODE_WORKED}}", CODE_WORKED)
            .replace("{{JS}}", ROUTER_JS + EXPLORER_JS + BATCH_JS))
    assert "{{" not in PAGE, "unfilled placeholder"
    import sys; sys.path.insert(0, "tools/notes")
    from highlight import highlight
    PAGE = highlight(PAGE)
    open("inference/19-mixture-of-experts.html", "w").write(PAGE)
    print("Mixtral total/active:", MIX_TOT, MIX_ACT, " Mistral 7B:", MIS_TOT, " Llama 3.1 70B:", L70)
    print("router loads:", LOAD)
    print("built inference/19-mixture-of-experts.html")

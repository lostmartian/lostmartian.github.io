"""Builds inference/04-softmax-probabilities.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
Every number drawn is computed here (plain math), and was cross-checked in NumPy.
Usage (from the repo root): python3 tools/notes/note04.py"""
import math

def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'

def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'

ARROW_DEFS = ('<defs><marker id="{id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
              '<path d="M0,0 L10,5 L0,10 z" class="svg-faint"/></marker></defs>')

def arrow(x1, y1, x2, y2, mid):
    return f'<path d="M{x1:.1f} {y1:.1f} L{x2:.1f} {y2:.1f}" class="a-line" stroke-width="1.6" marker-end="url(#{mid})"/>'

def softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]

def neg(s):
    return s.replace("-", "−")

# ---------------------------------------------------------------- figure 1: temperature (interactive)
TOKS = ["Paris", "Lyon", "Nice", "the", "a"]
Z = [5.0, 3.0, 2.5, 1.0, -1.0]

F1 = dict(lx=80, py0=92, py1=320, zmin=-2.0, zmax=6.0, bw=54, bg=26, rx=640)

def fig_temp():
    W, H = 1100, 440
    lx, py0, py1, zmin, zmax, bw, bg, rx = (F1[k] for k in ("lx", "py0", "py1", "zmin", "zmax", "bw", "bg", "rx"))
    ph = py1 - py0
    zy = lambda v: py0 + (zmax - v) / (zmax - zmin) * ph
    py = lambda p: py1 - p * ph
    o = [f'<svg id="tp-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Logits for five tokens on the left; softmax probabilities at the chosen temperature on the right">']
    o.append(ARROW_DEFS.format(id="tpa"))
    pw = 5 * bw + 4 * bg
    # left panel: logits
    for v in [-2, 0, 2, 4, 6]:
        y = zy(v)
        o.append(f'<line x1="{lx - 8}" y1="{y:.1f}" x2="{lx + pw + 8}" y2="{y:.1f}" class="a-grid"/>')
        o.append(T(lx - 16, y + 4, neg(str(v)), "svg-soft", 13, "end"))
    o.append(f'<line x1="{lx - 8}" y1="{zy(0):.1f}" x2="{lx + pw + 8}" y2="{zy(0):.1f}" class="a-line"/>')
    for i, (t, v) in enumerate(zip(TOKS, Z)):
        x = lx + i * (bw + bg)
        top, bot = (zy(v), zy(0)) if v >= 0 else (zy(0), zy(v))
        o.append(R(x, top, bw, bot - top, "c-sky" if v >= 0 else "c-peach", 3))
        ly = top - 9 if v >= 0 else bot + 19
        o.append(T(x + bw / 2, ly, neg(f"{v:.1f}"), "svg-mono", 13))
        o.append(T(x + bw / 2, py1 + 28, f'“{t}”', "svg-text", 14))
    o.append(T(lx + pw / 2, 40, "Logits: raw scores from the model", "svg-text", 16, weight=600))
    o.append(T(lx + pw / 2, 60, "any real number, fixed", "svg-soft", 13))
    # arrow between panels
    ax0, ax1 = lx + pw + 40, rx - 50
    o.append(arrow(ax0, 200, ax1, 200, "tpa"))
    o.append(T((ax0 + ax1) / 2, 186, "÷ T, softmax", "svg-text", 14, weight=600))
    o.append(T((ax0 + ax1) / 2, 222, "exp, then normalise", "svg-soft", 13))
    # right panel: probabilities
    p = softmax([v / 1.0 for v in Z])
    top_i = max(range(5), key=lambda i: p[i])
    for v in [0, 0.25, 0.5, 0.75, 1.0]:
        y = py(v)
        o.append(f'<line x1="{rx - 8}" y1="{y:.1f}" x2="{rx + pw + 8}" y2="{y:.1f}" class="a-grid"/>')
        o.append(T(rx - 16, y + 4, f"{v:g}", "svg-soft", 13, "end"))
    o.append(f'<line x1="{rx - 8}" y1="{py1}" x2="{rx + pw + 8}" y2="{py1}" class="a-line"/>')
    for i, t in enumerate(TOKS):
        x = rx + i * (bw + bg)
        o.append(R(x, py(p[i]), bw, p[i] * ph, "c-mint" if i == top_i else "c-sky", 3, f'id="tp-bar{i}"'))
        o.append(T(x + bw / 2, py(p[i]) - 9, f"{p[i]:.3f}", "svg-mono", 13, extra=f'id="tp-val{i}"'))
        o.append(T(x + bw / 2, py1 + 28, f'“{t}”', "svg-text", 14))
    o.append(T(rx + pw / 2, 40, "Probabilities at T = 1.00", "svg-text", 16, weight=600, extra='id="tp-title"'))
    o.append(T(rx + pw / 2, 60, "all positive, sum to 1", "svg-soft", 13))
    o.append(T(W / 2, 402, "The tallest bar is “Paris” at every T > 0: temperature reshapes the distribution but never reorders it.", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o)

TEMP_JS = """
(function () {
  const Z = %s, ph = %d, py1 = %d;
  const svg = document.getElementById('tp-svg'), sl = document.getElementById('tp-slider');
  const out = document.getElementById('tp-readout'), lab = document.getElementById('tp-tval');
  const f = (v, d) => v.toFixed(d).replace('-', '\\u2212');
  function draw() {
    const t = +sl.value;
    const s = Z.map(z => z / t), m = Math.max(...s);
    const e = s.map(v => Math.exp(v - m)), sum = e.reduce((a, b) => a + b, 0);
    const p = e.map(v => v / sum);
    const top = p.indexOf(Math.max(...p));
    p.forEach((v, i) => {
      const b = svg.querySelector('#tp-bar' + i), y = py1 - v * ph;
      b.setAttribute('y', y.toFixed(1)); b.setAttribute('height', (v * ph).toFixed(1));
      b.setAttribute('class', i === top ? 'c-mint' : 'c-sky');
      const l = svg.querySelector('#tp-val' + i);
      l.setAttribute('y', (y - 9).toFixed(1)); l.textContent = f(v, 3);
    });
    svg.querySelector('#tp-title').textContent = 'Probabilities at T = ' + t.toFixed(2);
    lab.textContent = t.toFixed(2);
    out.innerHTML = 'logits / T = [' + s.map(v => f(v, 2)).join(', ') + ']  \\u2192  p(\\u201cParis\\u201d) = <b>' + f(p[0], 3) + '</b>';
  }
  sl.addEventListener('input', draw);
  draw();
})();
""" % (Z, F1["py1"] - F1["py0"], F1["py1"])

def temp_table():
    rows = []
    for t in [0.1, 0.5, 0.7, 1.0, 1.5, 2.0, 5.0]:
        p = softmax([v / t for v in Z])
        cls = ' class="hl"' if t == 1.0 else ""
        cells = "".join(f'<td class="num">{v:.3f}</td>' for v in p)
        rows.append(f'<tr{cls}><td class="mono">T = {t:g}</td>{cells}</tr>')
    head = "<tr><th>Temperature</th>" + "".join(f'<th class="num">“{t}”</th>' for t in TOKS) + "</tr>"
    sub = '<tr><td class="mono">logit</td>' + "".join(f'<td class="num mono">{neg(f"{v:.1f}")}</td>' for v in Z) + "</tr>"
    return '<table class="tbl">' + head + sub + "".join(rows) + "</table>"

# ---------------------------------------------------------------- figure 2: stable softmax pipeline
def f16(v):
    """Round a float to the nearest IEEE half-precision value (what an FP16 kernel would hold)."""
    import struct
    return struct.unpack("<e", struct.pack("<e", v))[0]

def fig_stable():
    W, H = 1100, 470
    x = [12.0, 11.0, 9.0]
    m = max(x)
    sh = [v - m for v in x]
    ex = [f16(math.exp(v)) for v in sh]
    s = f16(sum(ex))
    p = [f16(v / s) for v in ex]
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Stable softmax: subtract the max, exponentiate, sum, divide. Without the subtraction, FP16 overflows to infinity and gives NaN.">']
    o.append(ARROW_DEFS.format(id="sta"))
    cw, chh, cg = 120, 44, 12
    cols = [(110, "Logits x", "FP16", [f"{v:g}" for v in x], "c-sky"),
            (370, "x − max(x)", "all ≤ 0", [neg(f"{v:g}") for v in sh], "c-butter"),
            (630, "exp(·)", "all in (0, 1]", [f"{v:.4f}" for v in ex], "c-butter"),
            (890, "÷ sum", "probabilities", [f"{v:.3f}" for v in p], "c-mint")]
    y0 = 92
    for cx, title, sub, vals, cls in cols:
        o.append(T(cx + cw / 2, 40, title, "svg-text", 16, weight=600))
        o.append(T(cx + cw / 2, 62, sub, "svg-soft", 13))
        for i, v in enumerate(vals):
            o.append(R(cx, y0 + i * (chh + cg), cw, chh, cls, 7))
            o.append(T(cx + cw / 2, y0 + i * (chh + cg) + chh / 2 + 5, v, "svg-mono", 15))
    my = y0 + (3 * (chh + cg) - cg) / 2
    labels = [f"subtract max = {m:g}", "exponentiate", f"divide by {s:.3f}"]
    for k in range(3):
        a0 = cols[k][0] + cw + 16
        a1 = cols[k + 1][0] - 16
        o.append(arrow(a0, my, a1, my, "sta"))
        o.append(T((a0 + a1) / 2, my - 12, labels[k], "svg-soft", 13))
    # sum box under exp column
    sx = cols[2][0]
    sy = y0 + 3 * (chh + cg) + 6
    o.append(f'<path d="M{sx + cw / 2} {sy - 4} v12" class="a-line"/>')
    o.append(R(sx, sy + 10, cw, 34, "c-cell", 7))
    o.append(T(sx + cw / 2, sy + 32, f"sum = {s:.3f}", "svg-mono", 14))
    o.append(T(cols[3][0] + cw / 2, sy + 32, f"sum = {sum(p):.3f}", "t-mint svg-mono", 14, weight=600))
    # naive row
    ny = 340
    o.append(f'<line x1="60" y1="{ny - 22}" x2="{W - 60}" y2="{ny - 22}" class="a-grid" stroke-width="1.5"/>')
    o.append(T(60, ny + 8, "Without the subtraction, in FP16:", "t-peach svg-text", 15, "start", 600))
    naive_e = []
    for v in x:
        try:
            r = f16(math.exp(v))
        except OverflowError:
            r = math.inf
        naive_e.append(r)
    ne = ["inf" if math.isinf(v) else f"{v:,.0f}" for v in naive_e]
    o.append(T(60, ny + 40, f"exp(12), exp(11), exp(9)  =  {ne[0]}, {ne[1]}, {ne[2]}", "svg-mono", 14, "start"))
    o.append(T(60, ny + 68, "sum = inf,   p = inf / inf = NaN, then 0, 0", "svg-mono", 14, "start"))
    o.append(T(W - 60, ny + 40, "FP16 max is 65,504, so exp(x) overflows for x > 11.09.", "svg-soft", 13, "end"))
    o.append(T(W - 60, ny + 68, "One NaN in the logits poisons the whole sampling step.", "svg-soft", 13, "end"))
    o.append(T(W / 2, H - 14, "Subtracting the max is exact: softmax(x − c) = softmax(x) for any constant c, and the largest exp becomes exactly 1.", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o), (x, sh, ex, s, p, naive_e)

# ---------------------------------------------------------------- figure 3: online softmax
OX = [2.0, 4.0, 1.0, 3.0, 6.0, 0.5, 5.0, 2.5]
OB = [(0, 3), (3, 6), (6, 8)]

def online_states():
    m, l, st = -math.inf, 0.0, []
    for a, b in OB:
        blk = OX[a:b]
        mn = max(m, max(blk))
        scale = math.exp(m - mn) if m != -math.inf else 0.0
        part = sum(math.exp(v - mn) for v in blk)
        lnew = l * scale + part
        st.append(dict(blk=blk, m_old=m, m=mn, l_old=l, scale=scale, part=part, l=lnew))
        m, l = mn, lnew
    return st, m, l

def fig_online():
    W, H = 1100, 560
    st, m, l = online_states()
    p_on = [math.exp(v - m) / l for v in OX]
    p_ref = softmax(OX)
    diff = max(abs(a - b) for a, b in zip(p_on, p_ref))
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Online softmax: three blocks processed left to right, keeping a running max m and running sum l, rescaling l whenever the max grows">']
    o.append(ARROW_DEFS.format(id="ona"))
    s, g = 64, 8
    cw, cy, chh = 300, 196, 168
    cxs = [60, 400, 740]
    o.append(T(60, 36, "Scores arrive in blocks; each block is seen once", "svg-text", 16, "start", 600))
    for k, (a, b) in enumerate(OB):
        n = b - a
        wdt = n * (s + g) - g
        x = cxs[k] + cw / 2 - wdt / 2
        for j in range(n):
            v = OX[a + j]
            big = v == max(OX[a:b])
            o.append(R(x + j * (s + g), 64, s, s, "c-sky", 7))
            o.append(T(x + j * (s + g) + s / 2, 64 + s / 2 + 5, f"{v:g}", "svg-mono", 16, weight=600 if big else 400))
        o.append(f'<path d="M{x:.1f} {64 + s + 12} v8 h{wdt} v-8" class="a-line"/>')
        o.append(T(x + wdt / 2, 64 + s + 40, f"Block {k + 1}", "svg-soft", 13))
        o.append(arrow(x + wdt / 2, 64 + s + 50, x + wdt / 2, cy - 6, "ona"))
    # state cards
    def fm(v):
        return "−∞" if v == -math.inf else f"{v:g}"
    for k, d in enumerate(st):
        cx = cxs[k]
        grew = d["m"] != d["m_old"]
        o.append(R(cx, cy, cw, chh, "c-butter" if grew and k > 0 else "c-cell", 10))
        o.append(T(cx + 18, cy + 30, f"After block {k + 1}", "svg-text", 15, "start", 600))
        o.append(T(cx + 18, cy + 58, f"m: {fm(d['m_old'])} → {fm(d['m'])}" + ("   (max grew)" if grew and k > 0 else ("   (unchanged)" if not grew else "")), "svg-mono", 14, "start"))
        if k == 0:
            o.append(T(cx + 18, cy + 86, "l starts at 0, nothing to rescale", "svg-soft", 13, "start"))
        else:
            o.append(T(cx + 18, cy + 86, f"rescale factor e^({fm(d['m_old'])} − {fm(d['m'])}) = {d['scale']:.4f}", "svg-mono", 13, "start"))
        o.append(T(cx + 18, cy + 112, f"add block: Σ e^(x − {fm(d['m'])}) = {d['part']:.4f}", "svg-mono", 13, "start"))
        o.append(T(cx + 18, cy + 144, f"l = {d['l']:.4f}", "t-mint svg-mono", 16, "start", 600))
        if k < 2:
            o.append(arrow(cx + cw + 6, cy + chh / 2, cxs[k + 1] - 6, cy + chh / 2, "ona"))
    # final row
    fy = 412
    o.append(T(60, fy, f"Final pass: p = e^(x − {m:g}) / {l:.4f}", "svg-text", 15, "start", 600))
    pw, pg = 108, 12
    for j, v in enumerate(p_on):
        o.append(R(60 + j * (pw + pg), fy + 18, pw, 42, "c-mint", 7))
        o.append(T(60 + j * (pw + pg) + pw / 2, fy + 18 + 26, f"{v:.4f}", "svg-mono", 14))
    o.append(T(60, fy + 92, "Same result as the regular three-pass softmax, up to float rounding. The scores never had to be in memory all at once.", "svg-soft", 13, "start"))
    o.append("</svg>")
    return "".join(o), (st, m, l, p_on, diff)

# ---------------------------------------------------------------- figure 4: attention softmax with causal mask
S = [[0.1, -0.1, 0.6, 0.1, -0.5],
     [0.4, 1.3, 0.9, -0.7, -1.3],
     [-0.6, 0.0, -2.3, -0.2, -1.2],
     [-0.7, -0.5, -0.3, 0.4, 1.0],
     [-0.1, 1.4, -0.7, 0.4, 0.9]]   # NumPy default_rng(0).normal(0, 1, (5, 5)), rounded to 1 decimal
WORDS = ["The", "cat", "sat", "on", "the"]

def fig_attn():
    W, H = 1100, 540
    n = 5
    P = []
    for i in range(n):
        row = [S[i][j] if j <= i else -math.inf for j in range(n)]
        m = max(row)
        e = [math.exp(v - m) if v != -math.inf else 0.0 for v in row]
        sm = sum(e)
        P.append([v / sm for v in e])
    s, g = 56, 6
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Attention scores with the causal mask set to minus infinity above the diagonal, then softmax along each row; each row sums to 1">']
    o.append(ARROW_DEFS.format(id="ata"))
    lx, rx, y0 = 150, 650, 132
    mw = n * (s + g) - g
    for (x0, title, sub) in [(lx, "Scores Q·Kᵀ/√d, causal mask applied", "query row i may look at keys 1..i only"),
                             (rx, "Attention weights = softmax(row)", "each row is a probability distribution")]:
        o.append(T(x0 + mw / 2, 38, title, "svg-text", 16, weight=600))
        o.append(T(x0 + mw / 2, 60, sub, "svg-soft", 13))
        for j in range(n):
            o.append(T(x0 + j * (s + g) + s / 2, y0 - 12, WORDS[j], "svg-soft", 13))
    o.append(T(lx + mw / 2, y0 - 36, "keys →", "svg-faint", 12))
    o.append(T(rx + mw / 2, y0 - 36, "keys →", "svg-faint", 12))
    for i in range(n):
        y = y0 + i * (s + g)
        o.append(T(lx - 14, y + s / 2 + 5, WORDS[i], "svg-soft", 13, "end"))
        for j in range(n):
            x = lx + j * (s + g)
            if j <= i:
                o.append(R(x, y, s, s, "c-sky", 6))
                o.append(T(x + s / 2, y + s / 2 + 5, neg(f"{S[i][j]:.1f}"), "svg-mono", 14))
            else:
                o.append(R(x, y, s, s, "c-peach", 6))
                o.append(T(x + s / 2, y + s / 2 + 5, "−∞", "t-peach svg-mono", 14, weight=600))
        for j in range(n):
            x = rx + j * (s + g)
            if j <= i:
                o.append(R(x, y, s, s, "c-mint", 6))
                o.append(T(x + s / 2, y + s / 2 + 5, f"{P[i][j]:.2f}", "svg-mono", 14))
            else:
                o.append(R(x, y, s, s, "c-cell", 6))
                o.append(T(x + s / 2, y + s / 2 + 5, "0", "svg-faint", 14))
        rs = sum(round(v, 2) for v in P[i])
        o.append(T(rx + mw + 18, y + s / 2 + 5, f"Σ = {rs:.2f}", "t-mint svg-mono", 13, "start", 600))
    o.append(T(lx - 60, y0 + mw / 2, "← queries", "svg-faint", 12, extra=f'transform="rotate(-90 {lx - 60} {y0 + mw / 2})"'))
    my = y0 + mw / 2
    o.append(arrow(lx + mw + 24, my, rx - 24, my, "ata"))
    o.append(T((lx + mw + rx) / 2, my - 32, "softmax over", "svg-text", 14, weight=600))
    o.append(T((lx + mw + rx) / 2, my - 14, "the last axis", "svg-text", 14, weight=600))
    o.append(T((lx + mw + rx) / 2, my + 26, "exp(−∞) = 0", "t-peach svg-mono", 13))
    by = y0 + mw + 48
    o.append(T(W / 2, by, "This is one (T × T) slice. The real tensor is (B, H, T, T): one slice per sequence and per head, softmax along the last axis.", "svg-soft", 13))
    o.append(T(W / 2, by + 24, "Token “sat” attends to The, cat, sat with weights " + ", ".join(f"{v:.2f}" for v in P[2][:3]) + ". It cannot see “on” or “the” yet.", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o), P

# ---------------------------------------------------------------- build
if __name__ == "__main__":
    s_svg, s_nums = fig_stable()
    o_svg, o_nums = fig_online()
    a_svg, a_P = fig_attn()
    PAGE = open("tools/notes/note04_body.html").read()
    PAGE = (PAGE.replace("{{FIG_TEMP}}", fig_temp()).replace("{{TEMP_TABLE}}", temp_table())
            .replace("{{FIG_STABLE}}", s_svg).replace("{{FIG_ONLINE}}", o_svg).replace("{{FIG_ATTN}}", a_svg)
            .replace("{{TEMP_JS}}", TEMP_JS))
    assert "{{" not in PAGE, "unfilled placeholder"
    import sys; sys.path.insert(0, "tools/notes")
    from highlight import highlight
    PAGE = highlight(PAGE)
    open("inference/04-softmax-probabilities.html", "w").write(PAGE)
    print("stable:", s_nums)
    print("online:", o_nums)
    print("attn row sums:", [round(sum(r), 6) for r in a_P])
    print("built inference/04-softmax-probabilities.html")

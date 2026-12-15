"""Builds inference/06-tokenization.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
All token IDs, merge ranks and counts below come from real runs of tiktoken's
"gpt2", "cl100k_base" and "o200k_base" encodings.
Usage (from the repo root): python3 tools/notes/note06.py"""
import json

def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'

def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'

ARROW_DEFS = ('<defs><marker id="{id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
              '<path d="M0,0 L10,5 L0,10 z" class="svg-faint"/></marker></defs>')

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

# ---------------------------------------------------------------- figure 1: the pipeline
def fig_pipeline():
    W, H = 1100, 372
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Text is split into chunks, turned into UTF-8 bytes, merged into tokens and mapped to IDs on the CPU; the GPU only ever sees and returns integer IDs">']
    o.append(ARROW_DEFS.format(id="ar1"))
    bw, bh, gap, x0, y0 = 182, 116, 37, 30, 78
    xs = [x0 + i * (bw + gap) for i in range(5)]
    # CPU region outline
    cpu_w = xs[3] + bw - x0 + 24
    o.append(f'<rect x="{x0 - 12}" y="{y0 - 44}" width="{cpu_w}" height="{bh + 60}" rx="14" fill="none" class="a-line" stroke-dasharray="5 5"/>')
    o.append(T(x0, y0 - 20, "CPU: the tokenizer, inside the server process", "svg-soft", 13, "start", 600))
    o.append(T(xs[4] + bw / 2, y0 - 20, "GPU: the model", "svg-soft", 13, weight=600))
    boxes = [
        ("c-cell", "1 · Text", ["Hello world"], "svg-mono"),
        ("c-butter", "2 · Pre-tokenize", ["'Hello' | ' world'", "regex split; space", "stays on the word"], None),
        ("c-cell", "3 · UTF-8 bytes", ["48 65 6c 6c 6f", "20 77 6f 72 6c 64"], "svg-mono"),
        ("c-mint", "4 · Merges → IDs", ["[15496, 995]", "lowest-rank pair", "first, repeat"], None),
        ("c-sky", "Model forward", ["IDs → embedding rows", "→ layers → logits", "→ next ID"], None),
    ]
    for (cls, title, lines, mono), x in zip(boxes, xs):
        o.append(R(x, y0, bw, bh, cls, 10))
        o.append(T(x + bw / 2, y0 + 28, title, "svg-text", 15, weight=600))
        for k, ln in enumerate(lines):
            c = "svg-mono" if (mono or ln.startswith("[") or ln.startswith("'")) else "svg-soft"
            o.append(T(x + bw / 2, y0 + 56 + k * 20, esc(ln), c, 13))
    for i in range(4):
        x1, x2 = xs[i] + bw + 4, xs[i + 1] - 6
        o.append(f'<path d="M{x1} {y0 + bh / 2} H{x2}" class="a-line" stroke-width="1.6" marker-end="url(#ar1)"/>')
    # return path
    ry = 290
    gx = xs[4] + bw / 2
    o.append(f'<path d="M{gx} {y0 + bh + 4} V{ry} H{xs[3] + bw + 10}" class="a-line" stroke-width="1.6" marker-end="url(#ar1)"/>')
    o.append(T(gx - 12, y0 + bh + 40, "next ID, e.g. 0", "svg-mono", 13, "end"))
    dx, dw, dh = xs[2] + 20, xs[3] + bw - xs[2] - 20, 52
    o.append(R(dx, ry - dh / 2, dw, dh, "c-peach", 10))
    o.append(T(dx + dw / 2, ry - 4, "CPU again · Detokenize: ID → text", "svg-text", 14, weight=600))
    o.append(T(dx + dw / 2, ry + 16, "0 → '!'  then stream it to the user", "svg-mono", 13))
    o.append(T(xs[0], ry - 4, "The model never sees text.", "svg-text", 14, "start", 600))
    o.append(T(xs[0], ry + 16, "Integers in, integers out.", "svg-soft", 13, "start"))
    o.append(T(W / 2, H - 14, "Real GPT-2 output: \"Hello world\" → [15496, 995]; \"Hello world!\" → [15496, 995, 0].", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 2: training BPE on a toy corpus
def fig_train():
    W, H = 1100, 452
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Training BPE on four words: each step counts adjacent pairs, weighted by word frequency, and merges the most frequent pair">']
    words = [("low", 5), ("lower", 2), ("newest", 6), ("widest", 3)]
    steps = [
        ("Start", "single characters", "", None),
        ("Merge 1", "e + s → es", "count 9 = 6 + 3", "es"),
        ("Merge 2", "es + t → est", "count 9 = 6 + 3", "est"),
        ("Merge 3", "l + o → lo", "count 7 = 5 + 2", "lo"),
        ("Merge 4", "lo + w → low", "count 7 = 5 + 2", "low"),
    ]
    seqs = [
        [list("low"), list("lower"), list("newest"), list("widest")],
        [list("low"), list("lower"), ["n", "e", "w", "es", "t"], ["w", "i", "d", "es", "t"]],
        [list("low"), list("lower"), ["n", "e", "w", "est"], ["w", "i", "d", "est"]],
        [["lo", "w"], ["lo", "w", "e", "r"], ["n", "e", "w", "est"], ["w", "i", "d", "est"]],
        [["low"], ["low", "e", "r"], ["n", "e", "w", "est"], ["w", "i", "d", "est"]],
    ]
    cols = [370, 525, 695, 875]
    o.append(T(30, 34, "Step", "svg-faint", 13, "start", 600))
    o.append(T(130, 34, "Most frequent adjacent pair", "svg-faint", 13, "start", 600))
    for (w, c), cx in zip(words, cols):
        o.append(T(cx, 34, f"{w}  × {c}", "svg-faint", 13, "start", 600))
    o.append(f'<line x1="30" y1="48" x2="{W - 30}" y2="48" class="a-grid"/>')
    rh, top = 64, 62
    for r, ((lab, merge, cnt, new), seq) in enumerate(zip(steps, seqs)):
        y = top + r * rh
        o.append(T(30, y + 25, lab, "svg-text", 14, "start", 600))
        o.append(T(130, y + 20, merge, "svg-mono" if new else "svg-soft", 14, "start", 600 if new else 400))
        if cnt:
            o.append(T(130, y + 40, cnt, "svg-soft", 13, "start"))
        for pieces, cx in zip(seq, cols):
            x = cx
            for p in pieces:
                pw = 14 + 10 * len(p)
                o.append(R(x, y + 4, pw, 32, "c-mint" if p == new else "c-cell", 5))
                o.append(T(x + pw / 2, y + 25, p, "svg-mono", 14))
                x += pw + 5
    yb = top + 5 * rh + 18
    o.append(f'<line x1="30" y1="{yb - 14}" x2="{W - 30}" y2="{yb - 14}" class="a-grid"/>')
    o.append(T(30, yb + 10, "Vocabulary = 10 base symbols (l o w e r n s t i d) + 4 merges = 14 tokens. The merge list, in order, is the tokenizer.", "svg-text", 14, "start", 500))
    o.append(T(30, yb + 34, "GPT-2 did the same on bytes: 256 base tokens + 50,000 merges + 1 special token = 50,257.", "svg-soft", 13, "start"))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 3: step through GPT-2's real merges (interactive)
# (rank, pieces after the merge), produced by applying tiktoken's gpt2 mergeable_ranks:
# repeatedly merge the adjacent pair whose concatenation has the lowest rank.
BPE_WORDS = {
    " tokenization": [
        (None, [" ", "t", "o", "k", "e", "n", "i", "z", "a", "t", "i", "o", "n"]),
        (256, [" t", "o", "k", "e", "n", "i", "z", "a", "t", "i", "o", "n"]),
        (261, [" t", "o", "k", "e", "n", "i", "z", "a", "t", "i", "on"]),
        (265, [" t", "o", "k", "e", "n", "i", "z", "at", "i", "on"]),
        (268, [" t", "o", "k", "en", "i", "z", "at", "i", "on"]),
        (284, [" to", "k", "en", "i", "z", "at", "i", "on"]),
        (295, [" to", "k", "en", "i", "z", "at", "ion"]),
        (341, [" to", "k", "en", "i", "z", "ation"]),
        (528, [" to", "k", "en", "iz", "ation"]),
        (1634, [" to", "k", "en", "ization"]),
        (3464, [" to", "ken", "ization"]),
        (11241, [" token", "ization"]),
    ],
    " unbelievable": [
        (None, [" ", "u", "n", "b", "e", "l", "i", "e", "v", "a", "b", "l", "e"]),
        (293, [" ", "u", "n", "b", "e", "l", "i", "e", "v", "a", "b", "le"]),
        (334, [" u", "n", "b", "e", "l", "i", "e", "v", "a", "b", "le"]),
        (397, [" u", "n", "b", "e", "l", "i", "e", "v", "ab", "le"]),
        (417, [" u", "n", "b", "el", "i", "e", "v", "ab", "le"]),
        (494, [" u", "n", "b", "el", "ie", "v", "ab", "le"]),
        (540, [" u", "n", "b", "el", "ie", "v", "able"]),
        (555, [" un", "b", "el", "ie", "v", "able"]),
        (6667, [" un", "bel", "ie", "v", "able"]),
        (11203, [" un", "bel", "iev", "able"]),
        (17491, [" unbel", "iev", "able"]),
        (20554, [" unbeliev", "able"]),
        (24479, [" unbelievable"]),
    ],
    " inference": [
        (None, [" ", "i", "n", "f", "e", "r", "e", "n", "c", "e"]),
        (259, [" ", "in", "f", "e", "r", "e", "n", "c", "e"]),
        (260, [" ", "in", "f", "e", "re", "n", "c", "e"]),
        (287, [" in", "f", "e", "re", "n", "c", "e"]),
        (344, [" in", "f", "e", "re", "n", "ce"]),
        (567, [" in", "f", "ere", "n", "ce"]),
        (1167, [" inf", "ere", "n", "ce"]),
        (1198, [" inf", "ere", "nce"]),
        (1945, [" inf", "erence"]),
        (32278, [" inference"]),
    ],
}
# final IDs from enc.encode(word): a piece's rank is its token ID in GPT-2
BPE_FINAL = {" tokenization": [11241, 1634], " unbelievable": [24479], " inference": [32278]}

def fig_bpe():
    W, H = 1100, 170
    return (f'<svg id="bpe-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" '
            f'aria-label="The pieces of a word after each GPT-2 merge"></svg>')

BPE_JS = """
(function () {
  const DATA = %s, FINAL = %s;
  const svg = document.getElementById('bpe-svg'), out = document.getElementById('bpe-readout');
  const NS = 'http://www.w3.org/2000/svg';
  let word = ' tokenization', step = 0;
  const show = (p) => p.replace(/ /g, '\\u2423');
  function el(tag, attrs, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    svg.appendChild(e); return e;
  }
  function draw() {
    const steps = DATA[word], last = steps.length - 1;
    const [rank, pieces] = steps[step];
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    // which piece is new: the one created by this merge
    let newIdx = -1;
    if (step > 0) {
      const prev = steps[step - 1][1];
      for (let i = 0; i < pieces.length; i++) if (pieces[i] !== prev[i]) { newIdx = i; break; }
    }
    const widths = pieces.map(p => 22 + 11.5 * p.length), gap = 8;
    const total = widths.reduce((a, b) => a + b, 0) + gap * (pieces.length - 1);
    let x = (1100 - total) / 2;
    el('text', {x: 550, y: 30, class: 'svg-soft', 'font-size': 14, 'text-anchor': 'middle'},
       step === 0 ? 'Start: one piece per byte (\\u2423 marks the space)' : `After merge ${step} of ${last}`);
    pieces.forEach((p, i) => {
      el('rect', {x: x, y: 58, width: widths[i], height: 46, rx: 7, class: i === newIdx ? 'c-mint' : (step === last ? 'c-sky' : 'c-cell')});
      el('text', {x: x + widths[i] / 2, y: 87, class: 'svg-mono', 'font-size': 16, 'text-anchor': 'middle'}, show(p));
      x += widths[i] + gap;
    });
    el('text', {x: 550, y: 146, class: 'svg-faint', 'font-size': 13, 'text-anchor': 'middle'},
       `${pieces.length} piece${pieces.length > 1 ? 's' : ''}`);
    let msg;
    if (step === 0) msg = `"${show(word)}" as ${pieces.length} bytes. Press Next: the adjacent pair with the lowest merge rank goes first.`;
    else {
      const prev = steps[step - 1][1];
      msg = `merge rank <b>${rank}</b>: "${show(prev[newIdx])}" + "${show(prev[newIdx + 1])}" \\u2192 "${show(pieces[newIdx])}"`;
    }
    if (step === last) msg += ` &nbsp;\\u00b7&nbsp; no mergeable pair left \\u2192 token IDs <b>[${FINAL[word].join(', ')}]</b>`;
    out.innerHTML = msg;
    document.getElementById('bpe-prev').disabled = step === 0;
    document.getElementById('bpe-next').disabled = step === last;
    document.querySelectorAll('.bpe-word').forEach(b => b.classList.toggle('on', b.dataset.w === word));
  }
  document.getElementById('bpe-prev').addEventListener('click', () => { if (step > 0) { step--; draw(); } });
  document.getElementById('bpe-next').addEventListener('click', () => { if (step < DATA[word].length - 1) { step++; draw(); } });
  document.getElementById('bpe-end').addEventListener('click', () => { step = DATA[word].length - 1; draw(); });
  document.getElementById('bpe-reset').addEventListener('click', () => { step = 0; draw(); });
  document.querySelectorAll('.bpe-word').forEach(b => b.addEventListener('click', () => { word = b.dataset.w; step = 0; draw(); }));
  draw();
})();
""" % (json.dumps({k: [[r, p] for r, p in v] for k, v in BPE_WORDS.items()}), json.dumps(BPE_FINAL))

# ---------------------------------------------------------------- figure 4: byte-level BPE and UTF-8
def fig_utf8():
    W, H = 1100, 404
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="UTF-8 bytes and GPT-2 tokens for café and 日本: a Japanese character is split across two tokens, and each token alone decodes to a replacement character">']
    rows = [("Characters", 58), ("UTF-8 bytes (hex)", 128), ("GPT-2 tokens (ID)", 198), ("Each token decoded alone", 280)]
    for lab, y in rows:
        o.append(T(30, y + 25, lab, "svg-soft", 13, "start", 600))
    cw, g = 46, 6
    def panel(x0, title, chars, bytes_, toks, decs, cls_tok):
        o.append(T(x0, 36, title, "svg-text", 16, "start", 600))
        # bytes row
        bx = []
        for i, b in enumerate(bytes_):
            x = x0 + i * (cw + g)
            bx.append(x)
            o.append(R(x, 128, cw, 40, "c-cell", 5))
            o.append(T(x + cw / 2, 153, b, "svg-mono", 14))
        # chars row: (char, first byte, nbytes)
        for ch, s, n, cls in chars:
            x, w = bx[s], n * (cw + g) - g
            o.append(R(x, 58, w, 40, cls, 6))
            o.append(T(x + w / 2, 84, ch, "svg-text", 17, weight=600))
        # token row: (first byte, nbytes, id)
        for (s, n, tid), cls, dec in zip(toks, cls_tok, decs):
            x, w = bx[s], n * (cw + g) - g
            o.append(R(x, 198, w, 48, cls, 6))
            o.append(T(x + w / 2, 228, str(tid), "svg-mono", 14, weight=600))
            o.append(T(x + w / 2, 306, dec, "svg-mono", 16))
    panel(240, "café: 4 characters, 5 bytes, 3 tokens",
          [("c", 0, 1, "c-cell"), ("a", 1, 1, "c-cell"), ("f", 2, 1, "c-cell"), ("é", 3, 2, "c-butter")],
          ["63", "61", "66", "c3", "a9"], [(0, 1, 66), (1, 2, 1878), (3, 2, 2634)], ["c", "af", "é"],
          ["c-mint", "c-mint", "c-mint"])
    panel(690, "日本: 2 characters, 6 bytes, 4 tokens",
          [("日", 0, 3, "c-butter"), ("本", 3, 3, "c-butter")],
          ["e6", "97", "a5", "e6", "9c", "ac"], [(0, 2, 33768), (2, 1, 98), (3, 2, 17312), (5, 1, 105)],
          ["�", "�", "�", "�"], ["c-peach", "c-peach", "c-peach", "c-peach"])
    o.append(f'<line x1="30" y1="346" x2="{W - 30}" y2="346" class="a-grid"/>')
    o.append(T(30, 372, "Every byte is a token, so nothing is ever \"unknown\". But a token can end in the middle of a character:", "svg-text", 14, "start", 500))
    o.append(T(30, 394, "decode([33768, 98]) = \"日\", while decode([33768, 98, 17312]) = \"日�\". A server must hold back incomplete bytes before streaming text.", "svg-soft", 13, "start"))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 5: tokens per text, three tokenizers
LANG = [  # (label, chars, gpt2, cl100k_base, o200k_base): one sentence each, from real encode() runs
    ("English", 55, 14, 14, 14),
    ("Spanish", 46, 20, 13, 11),
    ("Hindi", 44, 66, 46, 12),
    ("Chinese", 16, 30, 18, 11),
    ("Python code", 36, 20, 12, 12),
]

def fig_lang():
    W, H = 1100, 440
    L, Rr, Tp, B = 70, 30, 70, 76
    pw, ph = W - L - Rr, H - Tp - B
    ymax = 70
    Y_ = lambda v: Tp + ph - v / ymax * ph
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Token counts for the same sentence in five forms under GPT-2, cl100k_base and o200k_base">']
    for v in range(0, 71, 10):
        y = Y_(v)
        o.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L + pw}" y2="{y:.1f}" class="a-grid"/>')
        o.append(T(L - 10, y + 4, str(v), "svg-soft", 13, "end"))
    o.append(T(20, Tp + ph / 2, "tokens", "svg-soft", 14, extra=f'transform="rotate(-90 20 {Tp + ph / 2})"'))
    series = [("gpt2 · 50k vocab (GPT-2)", "c-peach"), ("cl100k_base · 100k (GPT-4)", "c-butter"), ("o200k_base · 200k (GPT-4o)", "c-sky")]
    lx = L + 10
    for name, cls in series:
        o.append(R(lx, 24, 16, 16, cls, 3))
        o.append(T(lx + 24, 37, name, "svg-text", 13, "start"))
        lx += 24 + len(name) * 7.4 + 34
    gw = pw / len(LANG)
    bw = 46
    for gi, (lab, nch, *vals) in enumerate(LANG):
        cx = L + gi * gw + gw / 2
        for si, v in enumerate(vals):
            x = cx + (si - 1) * (bw + 8) - bw / 2
            o.append(R(x, Y_(v), bw, Y_(0) - Y_(v), series[si][1], 4))
            o.append(T(x + bw / 2, Y_(v) - 8, str(v), "svg-text", 13, weight=600))
        o.append(T(cx, Tp + ph + 24, lab, "svg-text", 14, weight=600))
        o.append(T(cx, Tp + ph + 44, f"{nch} characters", "svg-soft", 13))
    o.append(f'<line x1="{L}" y1="{Y_(0):.1f}" x2="{L + pw}" y2="{Y_(0):.1f}" class="a-line"/>')
    o.append("</svg>")
    return "".join(o)

PAGE = open("tools/notes/note06_body.html").read()
PAGE = (PAGE.replace("{{FIG_PIPELINE}}", fig_pipeline()).replace("{{FIG_TRAIN}}", fig_train())
        .replace("{{FIG_BPE}}", fig_bpe()).replace("{{FIG_UTF8}}", fig_utf8())
        .replace("{{FIG_LANG}}", fig_lang()).replace("{{BPE_JS}}", BPE_JS))
import sys; sys.path.insert(0, "tools/notes")
from highlight import highlight
PAGE = highlight(PAGE)
open("inference/06-tokenization.html", "w").write(PAGE)
print("built inference/06-tokenization.html")

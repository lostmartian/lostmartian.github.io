"""Builds inference/08-next-token-prediction.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
Usage (from the repo root): python3 tools/notes/note08.py"""
import json
import math


def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'


def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'


ARROW_DEFS = ('<defs><marker id="{id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
              '<path d="M0,0 L10,5 L0,10 z" fill="currentColor" class="svg-faint"/></marker></defs>')


def arrow(x1, y1, x2, y2, mid, cls="a-line", w=2):
    return f'<path d="M{x1:.1f} {y1:.1f} L{x2:.1f} {y2:.1f}" class="{cls}" stroke-width="{w}" fill="none" marker-end="url(#{mid})"/>'


# ---------------------------------------------------------------- figure 1: the pipeline at a glance
def fig_pipeline():
    W, H = 1100, 330
    bw, gap, bh = 128, 26, 70
    x0 = (W - (7 * bw + 6 * gap)) / 2
    by = 120
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="The pipeline: token ids, embedding lookup, 32 blocks, final norm, LM head, softmax, pick a token, with Llama 3 8B shapes">']
    o.append(ARROW_DEFS.format(id="pa"))
    stages = [
        ("Token ids", "", "c-butter", "(T,)", "t-butter", ["from the", "tokenizer"]),
        ("Embedding", "lookup", "c-sky", "(T, 4096)", "t-sky", ["one row of a", "128,256-row table"]),
        ("32 blocks", "black box", "c-cell", "(T, 4096)", "svg-soft", ["same shape in", "and out"]),
        ("Final norm", "RMSNorm", "c-sky", "(T, 4096)", "t-sky", ["scales each", "token's vector"]),
        ("LM head", "4096 → 128,256", "c-peach", "(T, 128256)", "t-peach", ["one matmul:", "the logits"]),
        ("Softmax", "in FP32", "c-mint", "(128256,)", "t-mint", ["last row only:", "probabilities"]),
        ("Pick a token", "greedy / sample", "c-mint", "1 token id", "t-mint", ["covered", "later"]),
    ]
    cx = []
    for i, (name, sub, cls, shape, tcls, note) in enumerate(stages):
        x = x0 + i * (bw + gap)
        cx.append(x + bw / 2)
        extra = 'stroke-dasharray="5 4"' if i == 2 else ""
        o.append(R(x, by, bw, bh, cls, 10, extra))
        o.append(T(x + bw / 2, by + 31, name, "svg-text", 15, weight=600))
        o.append(T(x + bw / 2, by + 52, sub, "svg-soft", 12))
        o.append(T(x + bw / 2, by + bh + 30, shape, f"{tcls} svg-mono", 14, weight=600))
        o.append(T(x + bw / 2, by + bh + 56, note[0], "svg-soft", 12))
        o.append(T(x + bw / 2, by + bh + 73, note[1], "svg-soft", 12))
        if i < 6:
            o.append(arrow(x + bw + 3, by + bh / 2, x + bw + gap - 3, by + bh / 2, "pa"))
    # brackets on top
    def bracket(xa, xb, label, cls, lcls):
        y = 84
        o.append(f'<path d="M{xa:.1f} {y + 12} V{y} H{xb:.1f} V{y + 12}" class="a-line {cls}" stroke-width="2" fill="none"/>')
        o.append(T((xa + xb) / 2, y - 12, label, lcls, 14, weight=600))
    bracket(x0, x0 + 5 * bw + 4 * gap, "The language model:  token ids in, a logits row for every position out", "l-sky", "t-sky svg-text")
    bracket(x0 + 5 * (bw + gap), x0 + 7 * bw + 6 * gap, "The sampler", "l-mint", "t-mint svg-text")
    o.append(T(W / 2, 30, "Llama 3 8B, one sequence of T tokens", "svg-text", 16, weight=600))
    o.append(T(W / 2, H - 22, "With a batch, put B in front of every shape. Only the LM head changes the last size: 4,096 → 128,256.", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o)


# ---------------------------------------------------------------- figure 2: the toy bigram model (interactive)
CORPUS = """the cat sat on the mat .
the dog sat on the rug .
the cat ate the fish .
the dog ate the bone .
a cat sat on a mat .
the cat sat on the rug .
a dog sat on the mat .
the cat ate a fish ."""
VOCAB = ["the", "a", "cat", "dog", "sat", "ate", "on", "mat", "rug", "fish", "bone", "."]
ALPHA = 0.1
SENTENCES = ["the cat sat on the mat .", "the fish sat on a bone ."]


def toy_model():
    toks = CORPUS.split()
    ix = {w: i for i, w in enumerate(VOCAB)}
    C = [[0] * len(VOCAB) for _ in VOCAB]
    for p, n in zip(toks, toks[1:] + toks[:1]):     # the stream wraps: the last "." is followed by the first "the"
        C[ix[p]][ix[n]] += 1
    probs = {}
    for w in VOCAB:
        logits = [math.log(c + ALPHA) for c in C[ix[w]]]   # a logit per vocabulary word
        m = max(logits)
        e = [math.exp(z - m) for z in logits]
        s = sum(e)
        probs[w] = [v / s for v in e]
    sents = []
    for s in SENTENCES:
        words = s.split()
        ctx = ["."] + words[:-1]
        ps = [probs[c][ix[n]] for c, n in zip(ctx, words)]
        lp = [math.log(p) for p in ps]
        sents.append({"words": words, "ctx": ctx, "p": ps, "sumlog": sum(lp),
                      "prod": math.exp(sum(lp)), "nll": -sum(lp) / len(lp), "ppl": math.exp(-sum(lp) / len(lp))})
    return probs, sents


PROBS, SENTS = toy_model()


def fig_toy():
    W, H = 1100, 500
    o = [f'<svg id="toy-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="A toy bigram model: each word of a sentence with its probability given the previous word, and the full next-word distribution for the selected step">']
    cw, cg = 120, 14
    sx = (W - (7 * cw + 6 * cg)) / 2
    o.append(T(W / 2, 26, "Chain rule: p(sentence) = product of these seven numbers", "svg-text", 15, weight=600))
    for i in range(7):
        x = sx + i * (cw + cg)
        wid = 'id="toy-w%d"' % i
        o.append(f'<g class="toy-step" data-i="{i}" style="cursor:pointer">{R(x, 46, cw, 46, "c-cell", 8)}'
                 f'{T(x + cw / 2, 75, "", "svg-mono", 16, extra=wid)}</g>')
        o.append(T(x + cw / 2, 116, "", "svg-mono svg-soft", 13, extra=f'id="toy-p{i}"'))
    o.append(f'<line x1="40" y1="140" x2="{W - 40}" y2="140" class="a-grid"/>')
    o.append(T(W / 2, 172, "", "svg-text", 15, weight=600, extra='id="toy-title"'))
    lx, bx, bmax = 230, 245, 640
    for k, w in enumerate(VOCAB):
        y = 192 + k * 24
        o.append(T(lx, y + 15, w if w != "." else "“.”", "svg-mono", 14, "end"))
        o.append(R(bx, y + 2, 0, 18, "c-sky", 3, f'id="toy-b{k}"'))
        o.append(T(bx + 8, y + 15, "", "svg-mono svg-soft", 13, "start", extra=f'id="toy-v{k}"'))
    o.append(f'<line x1="{bx}" y1="188" x2="{bx}" y2="{192 + 12 * 24}" class="a-line"/>')
    o.append(T(bx + bmax + 120, 300, "mint bar:", "t-mint svg-text", 13, "middle", 600))
    o.append(T(bx + bmax + 120, 318, "the word that", "svg-soft", 13))
    o.append(T(bx + bmax + 120, 336, "actually came next", "svg-soft", 13))
    o.append("</svg>")
    return "".join(o)


TOY_JS = """
(function () {
  const VOCAB = %s, PROBS = %s, SENTS = %s, BX = 245, BMAX = 640;
  const svg = document.getElementById('toy-svg'), out = document.getElementById('toy-readout');
  const q = (w) => w === '.' ? '“.”' : w;
  let s = 0, step = 5;
  function draw() {
    const S = SENTS[s];
    for (let i = 0; i < 7; i++) {
      document.getElementById('toy-w' + i).textContent = q(S.words[i]);
      document.getElementById('toy-p' + i).textContent = S.p[i].toFixed(3);
      svg.querySelector(`.toy-step[data-i="${i}"] rect`).setAttribute('class', i === step ? 'c-mint' : 'c-cell');
    }
    const ctx = S.ctx[step], nxt = S.words[step], P = PROBS[ctx];
    document.getElementById('toy-title').textContent = `Next-word distribution after “${ctx}” (the bigram model sees only the previous word)`;
    VOCAB.forEach((w, k) => {
      const b = document.getElementById('toy-b' + k), v = document.getElementById('toy-v' + k);
      const wd = Math.max(P[k] * BMAX, 2);
      b.setAttribute('width', wd.toFixed(1));
      b.setAttribute('class', w === nxt ? 'c-mint' : 'c-sky');
      v.setAttribute('x', (BX + wd + 8).toFixed(1));
      v.textContent = P[k].toFixed(3);
    });
    const p = S.p[step];
    out.innerHTML = `p(${q(nxt)} | ${q(ctx)}) = ${p.toFixed(3)} · −log p = ${(-Math.log(p)).toFixed(3)}<br>` +
      `whole sentence: product = ${S.prod < 1e-3 ? S.prod.toExponential(2) : S.prod.toPrecision(3)} · Σ log p = ${S.sumlog.toFixed(2)} · mean NLL = ${S.nll.toFixed(3)} · <b>perplexity = ${S.ppl.toFixed(2)}</b>`;
    document.querySelectorAll('.toy-sent').forEach(btn => btn.classList.toggle('on', +btn.dataset.s === s));
  }
  svg.querySelectorAll('.toy-step').forEach(g => g.addEventListener('click', () => { step = +g.dataset.i; draw(); }));
  document.querySelectorAll('.toy-sent').forEach(btn => btn.addEventListener('click', () => { s = +btn.dataset.s; draw(); }));
  draw();
})();
""" % (json.dumps(VOCAB), json.dumps({k: [round(v, 6) for v in p] for k, p in PROBS.items()}),
       json.dumps([{**d, "p": [round(v, 6) for v in d["p"]]} for d in SENTS]))


# ---------------------------------------------------------------- figure 3: row t predicts token t+1
TOK = [("The", 464), (" capital", 3139), (" of", 286), (" France", 4881), (" is", 318), (" Paris", 6342)]   # GPT-2 tokenizer (tiktoken), real run


def fig_shift():
    W, H = 1100, 470
    cols = [270 + i * 140 for i in range(5)]
    bw = 120
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Each row of logits is scored against the next token: row t predicts token t plus 1. Training uses every row, generation only the last.">']
    o.append(ARROW_DEFS.format(id="sa"))
    lab = lambda y, a, b: (o.append(T(40, y, a, "svg-text", 14, "start", 600)), o.append(T(40, y + 18, b, "svg-soft", 12, "start")))
    lab(56, "Input ids", "GPT-2 tokenizer")
    lab(186, "Logits", "row t: 50,257 scores")
    lab(316, "Training target", "= input id t + 1")
    o.append(T(40, 420, "position t", "svg-faint", 13, "start"))
    heights = [[10, 22, 8, 30, 14, 26, 9, 18], [14, 9, 27, 12, 31, 10, 20, 8], [20, 8, 12, 30, 9, 15, 24, 11],
               [9, 25, 13, 8, 18, 30, 12, 16], [12, 18, 9, 22, 8, 14, 31, 10]]
    for i, cxp in enumerate(cols):
        x = cxp - bw / 2
        tok, tid = TOK[i]
        o.append(R(x, 40, bw, 48, "c-sky", 8))
        o.append(T(cxp, 62, f"“{tok.replace(' ', '␣')}”", "svg-mono", 14))
        o.append(T(cxp, 80, str(tid), "t-sky svg-mono", 12))
        # logits row: a mini bar chart
        o.append(R(x, 160, bw, 56, "c-peach" if i == 4 else "c-cell", 8))
        for k, hgt in enumerate(heights[i]):
            bxp = x + 12 + k * 13
            cls = "c-mint" if hgt >= 30 else "c-sky"
            o.append(R(bxp, 208 - hgt, 9, hgt, cls, 2))
        tok2, tid2 = TOK[i + 1]
        o.append(R(x, 300, bw, 48, "c-mint", 8))
        o.append(T(cxp, 322, f"“{tok2.replace(' ', '␣')}”", "svg-mono", 14))
        o.append(T(cxp, 340, str(tid2), "t-mint svg-mono", 12))
        o.append(arrow(cxp, 222, cxp, 294, "sa"))
        o.append(T(cxp, 420, str(i), "svg-faint svg-mono", 13))
    # the model band
    o.append(R(cols[0] - bw / 2, 104, cols[-1] - cols[0] + bw, 40, "c-cell", 8, 'stroke-dasharray="5 4"'))
    o.append(T((cols[0] + cols[-1]) / 2, 129, "one forward pass: every position at once; position t sees only tokens 0…t", "svg-soft", 13))
    o.append(T((cols[0] + cols[-1]) / 2, 378, "training: compare every row with its target (cross-entropy)", "t-mint svg-text", 13, weight=600))
    # generation note
    ax = cols[-1] + bw / 2
    o.append(arrow(ax + 70, 188, ax + 8, 188, "sa"))
    o.append(T(ax + 78, 170, "Generation", "t-peach svg-text", 14, "start", 600))
    o.append(T(ax + 78, 190, "keeps only", "svg-soft", 13, "start"))
    o.append(T(ax + 78, 208, "this row", "svg-soft", 13, "start"))
    o.append(T(ax + 78, 226, "→ next token", "svg-soft", 13, "start"))
    o.append(T(W / 2, 452, "Tokens and ids from a real GPT-2 tokenizer run (␣ marks a leading space). The bars are illustrative scores; mint = the target's score.", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o)


# ---------------------------------------------------------------- figure 4: packed batch, gather the last row of each request
def fig_gather():
    W, H = 1100, 420
    cw, cg = 52, 10
    x0, y0 = 60, 110
    req = ["A"] * 5 + ["B"] * 3 + ["C"]
    cls = {"A": "c-sky", "B": "c-mint", "C": "c-butter"}
    tcls = {"A": "t-sky", "B": "t-mint", "C": "t-butter"}
    last = {4, 7, 8}
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Three requests packed into one flat batch of 9 tokens; the last token of each is gathered at indices 4, 7 and 8 before the LM head">']
    o.append(ARROW_DEFS.format(id="ga"))
    xs = [x0 + i * (cw + cg) for i in range(9)]
    for i, r in enumerate(req):
        o.append(R(xs[i], y0, cw, cw, cls[r], 7))
        if i in last:
            o.append(f'<rect x="{xs[i] - 3:.1f}" y="{y0 - 3:.1f}" width="{cw + 6}" height="{cw + 6}" rx="9" fill="none" stroke-width="2" class="a-line l-peach"/>')
        o.append(T(xs[i] + cw / 2, y0 + cw / 2 + 5, str(i), "svg-mono", 14, weight=600 if i in last else 400))
    # group labels
    for r, a, b, l1, l2 in [("A", 0, 4, "Request A", "prompt, 5 tokens"), ("B", 5, 7, "Request B", "prompt chunk, 3"), ("C", 8, 8, "C", "decode, 1")]:
        xa, xb = xs[a], xs[b] + cw
        o.append(f'<path d="M{xa:.1f} {y0 - 22} V{y0 - 30} H{xb:.1f} V{y0 - 22}" class="a-line" stroke-width="1.5" fill="none"/>')
        o.append(T((xa + xb) / 2, y0 - 58, l1, f"{tcls[r]} svg-text", 14, weight=600))
        o.append(T((xa + xb) / 2, y0 - 40, l2, "svg-soft", 12))
    o.append(T(xs[0], y0 + cw + 30, "hidden states after the final norm: (9, 4096), all requests flattened into one token axis", "svg-soft", 13, "start"))
    o.append(T(xs[0], y0 + cw + 52, "query_start_loc = [0, 5, 8, 9]", "svg-mono", 14, "start"))
    o.append(T(xs[0], y0 + cw + 74, "logits_indices = query_start_loc[1:] − 1 = [4, 7, 8]", "t-peach svg-mono", 14, "start", 600))
    # gathered rows
    gy = 310
    gx = [x0 + 130 + j * (cw + 16) for j in range(3)]
    for j, (i, r) in enumerate([(4, "A"), (7, "B"), (8, "C")]):
        o.append(R(gx[j], gy, cw, cw, cls[r], 7))
        o.append(T(gx[j] + cw / 2, gy + cw / 2 + 5, str(i), "svg-mono", 14, weight=600))
    o.append(T(x0, gy + 22, "gather", "t-peach svg-text", 14, "start", 600))
    o.append(T(x0, gy + 40, "(3, 4096)", "svg-mono svg-soft", 13, "start"))
    # LM head and output
    hx = 520
    o.append(arrow(gx[2] + cw + 14, gy + cw / 2, hx - 8, gy + cw / 2, "ga"))
    o.append(R(hx, gy - 14, 240, 80, "c-peach", 10))
    o.append(T(hx + 120, gy + 18, "LM head", "svg-text", 15, weight=600))
    o.append(T(hx + 120, gy + 40, "(3, 4096) @ (4096, 128256)", "t-peach svg-mono", 13))
    o.append(arrow(hx + 248, gy + cw / 2, hx + 296, gy + cw / 2, "ga"))
    o.append(R(hx + 304, gy - 14, 236, 80, "c-mint", 10))
    o.append(T(hx + 422, gy + 18, "logits (3, 128256)", "svg-text", 15, weight=600))
    o.append(T(hx + 422, gy + 40, "one row per request → sampler", "svg-soft", 12))
    # right-side note
    nx = 640
    o.append(T(nx, 72, "Projecting all 9 rows would make 6 rows", "svg-soft", 13, "start"))
    o.append(T(nx, 92, "of logits that nobody reads. With real prompts", "svg-soft", 13, "start"))
    o.append(T(nx, 112, "that's thousands of rows per request.", "svg-soft", 13, "start"))
    o.append(T(nx, 148, "Same rule for every engine: gather first,", "svg-text", 14, "start", 600))
    o.append(T(nx, 168, "then the LM head.", "svg-text", 14, "start", 600))
    o.append("</svg>")
    return "".join(o)


PAGE = open("tools/notes/note08_body.html").read()
S0, S1 = SENTS
SUBS = {
    "{{FIG_PIPELINE}}": fig_pipeline(), "{{FIG_TOY}}": fig_toy(), "{{FIG_SHIFT}}": fig_shift(),
    "{{FIG_GATHER}}": fig_gather(), "{{TOY_JS}}": TOY_JS,
    "{{S0_PROD}}": f"{S0['prod']:.5f}", "{{S0_SUM}}": f"{S0['sumlog']:.2f}".replace("-", "−"),
    "{{S0_NLL}}": f"{S0['nll']:.3f}", "{{S0_PPL}}": f"{S0['ppl']:.2f}",
    "{{S1_PROD}}": f"{S1['prod']:.2e}".replace("e-06", " × 10⁻⁶"), "{{S1_SUM}}": f"{S1['sumlog']:.2f}".replace("-", "−"),
    "{{S1_NLL}}": f"{S1['nll']:.3f}", "{{S1_PPL}}": f"{S1['ppl']:.2f}",
}
for k, v in SUBS.items():
    assert k in PAGE, k
    PAGE = PAGE.replace(k, v)
assert "{{" not in PAGE
import sys; sys.path.insert(0, "tools/notes")
from highlight import highlight
PAGE = highlight(PAGE)
open("inference/08-next-token-prediction.html", "w").write(PAGE)
print("built inference/08-next-token-prediction.html")
for d in SENTS:
    print(" ".join(d["words"]), [round(p, 4) for p in d["p"]], round(d["prod"], 7), round(d["sumlog"], 3), round(d["nll"], 4), round(d["ppl"], 3))

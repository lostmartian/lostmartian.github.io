"""Builds inference/09-encoder-decoder.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
Usage (from the repo root): python3 tools/notes/note09.py"""

def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'

def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'

def MARKER(mid):
    return (f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="currentColor" class="svg-faint"/></marker></defs>')

def ARROW(d, mid, extra=""):
    return f'<path d="{d}" class="a-line" stroke-width="1.8" marker-end="url(#{mid})" {extra}/>'

def tokens(x, y, labels, w, h, cls, gap=6, size=12.5, tcls="svg-mono"):
    """A row of token boxes starting at x. Returns (svg, centres)."""
    out, cs = [], []
    for i, lab in enumerate(labels):
        bx = x + i * (w + gap)
        c = cls[i] if isinstance(cls, list) else cls
        out.append(R(bx, y, w, h, c, 5))
        if lab:
            out.append(T(bx + w / 2, y + h / 2 + 4.5, lab, tcls, size))
        cs.append(bx + w / 2)
    return "".join(out), cs

# ---------------------------------------------------------------- figure 1: the three families
def fig_families():
    W, H = 1100, 452
    m = "arrf"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Encoder-only: tokens in, one vector per token out, one pass. Decoder-only: tokens in, next token out, fed back in a loop. Encoder-decoder: encoder reads the input once; decoder generates in a loop and reads the encoder output through cross-attention.">', MARKER(m)]
    tw, th, tg = 50, 28, 6

    # ---- panel A: encoder-only (x 20..350)
    cx = 185
    o.append(T(cx, 30, "Encoder-only", "svg-text", 17, weight=600))
    o.append(T(cx, 52, "BERT, RoBERTa, bge, MiniLM", "svg-soft", 13))
    labs = ["[CLS]", "the", "cat", "sat", "[SEP]"]
    x0 = cx - (5 * tw + 4 * tg) / 2
    s, cs = tokens(x0, 96, [""] * 5, tw, th, ["c-mint"] + ["c-cell"] * 4); o.append(s)
    o.append(T(cx, 84, "one vector per token", "svg-soft", 12.5))
    o.append(ARROW(f"M{cx} 162 V130", m))
    o.append(R(cx - 140, 166, 280, 84, "c-sky", 10))
    o.append(T(cx, 200, "Encoder stack", "svg-text", 15, weight=600))
    o.append(T(cx, 222, "every token sees every token", "svg-soft", 12.5))
    o.append(ARROW(f"M{cx} 286 V254", m))
    s, _ = tokens(x0, 290, labs, tw, th, "c-cell", size=12); o.append(s)
    o.append(T(cx, 340, "whole input, all at once", "svg-soft", 12.5))
    o.append(R(cx - 140, 372, 280, 30, "c-mint", 15))
    o.append(T(cx, 392, "1 forward pass, no loop", "t-mint svg-text", 13.5, weight=600))
    o.append(T(cx, 428, "out: embedding, label or score", "svg-faint", 12.5))

    o.append('<line x1="367" y1="20" x2="367" y2="436" class="a-grid" stroke-width="1.5"/>')

    # ---- panel B: decoder-only (x 384..716)
    cx = 540
    o.append(T(cx, 30, "Decoder-only", "svg-text", 17, weight=600))
    o.append(T(cx, 52, "GPT, Llama, Qwen, Gemma", "svg-soft", 13))
    labs = ["The", "cat", "sat", "on"]
    x0 = cx - 20 - (4 * tw + 3 * tg) / 2
    s, cs = tokens(x0, 290, labs, tw, th, ["c-cell"] * 3 + ["c-peach"], size=12); o.append(s)
    o.append(R(cs[3] - tw / 2, 96, tw, th, "c-peach", 5))
    o.append(T(cs[3], 96 + th / 2 + 4.5, "the", "svg-mono", 12))
    o.append(T(cs[3] - tw / 2 - 10, 115, "next token", "svg-soft", 12.5, "end"))
    o.append(ARROW(f"M{cs[3]} 162 V130", m))
    o.append(R(cx - 160, 166, 280, 84, "c-sky", 10))
    o.append(T(cx - 20, 200, "Decoder stack", "svg-text", 15, weight=600))
    o.append(T(cx - 20, 222, "each token sees only earlier ones", "svg-soft", 12.5))
    o.append(ARROW(f"M{cx - 20} 286 V254", m))
    # loop: from the output token, out to the right, down, back into the input row
    lx = cx + 150
    o.append(ARROW(f"M{cs[3] + tw / 2 + 4} 110 H{lx} V304 H{cs[3] + tw / 2 + 8}", m, 'stroke-dasharray="5 4"'))
    o.append(T(lx + 8, 200, "append,", "svg-soft", 12.5, "start"))
    o.append(T(lx + 8, 218, "repeat", "svg-soft", 12.5, "start"))
    o.append(T(cx - 20, 340, "prompt + everything generated so far", "svg-soft", 12.5))
    o.append(R(cx - 160, 372, 320, 30, "c-peach", 15))
    o.append(T(cx, 392, "1 forward step per new token", "t-peach svg-text", 13.5, weight=600))
    o.append(T(cx, 428, "out: text, token by token", "svg-faint", 12.5))

    o.append('<line x1="733" y1="20" x2="733" y2="436" class="a-grid" stroke-width="1.5"/>')

    # ---- panel C: encoder-decoder (x 750..1090)
    cx = 918
    o.append(T(cx, 30, "Encoder-decoder", "svg-text", 17, weight=600))
    o.append(T(cx, 52, "T5, BART, Whisper", "svg-soft", 13))
    ex, dx, bw = 762, 932, 136
    o.append(R(ex, 166, bw, 84, "c-butter", 10))
    o.append(T(ex + bw / 2, 200, "Encoder", "svg-text", 15, weight=600))
    o.append(T(ex + bw / 2, 222, "runs once", "svg-soft", 12.5))
    o.append(R(dx, 166, bw, 84, "c-sky", 10))
    o.append(T(dx + bw / 2, 200, "Decoder", "svg-text", 15, weight=600))
    o.append(T(dx + bw / 2, 222, "loops", "svg-soft", 12.5))
    o.append(ARROW(f"M{ex + bw + 2} 208 H{dx - 4}", m))
    o.append(T((ex + bw + dx) / 2, 154, "cross-attention", "t-butter svg-text", 12.5, weight=600))
    # encoder input
    o.append(R(ex + 8, 290, bw - 16, th, "c-butter", 5))
    o.append(T(ex + bw / 2, 290 + th / 2 + 4.5, "audio / source", "svg-soft", 12))
    o.append(ARROW(f"M{ex + bw / 2} 286 V254", m))
    o.append(T(ex + bw / 2, 340, "input, all at once", "svg-soft", 12.5))
    # decoder input/output
    dtw = 40
    dx0 = dx + (bw - (3 * dtw + 2 * tg)) / 2
    s, dcs = tokens(dx0, 290, ["&lt;s&gt;", "Hi", "all"], dtw, th, ["c-cell", "c-cell", "c-peach"], size=12); o.append(s)
    o.append(ARROW(f"M{dx + bw / 2} 286 V254", m))
    o.append(R(dcs[2] - dtw / 2, 96, dtw, th, "c-peach", 5))
    o.append(T(dcs[2], 96 + th / 2 + 4.5, ".", "svg-mono", 12))
    o.append(ARROW(f"M{dcs[2]} 162 V130", m))
    o.append(T(dcs[2] - dtw / 2 - 8, 115, "next token", "svg-soft", 12.5, "end"))
    lx2 = dx + bw + 20
    o.append(ARROW(f"M{dcs[2] + dtw / 2 + 4} 110 H{lx2} V304 H{dcs[2] + dtw / 2 + 8}", m, 'stroke-dasharray="5 4"'))
    o.append(T(dx + bw / 2, 340, "output so far", "svg-soft", 12.5))
    o.append(R(cx - 156, 372, 312, 30, "c-butter", 15))
    o.append(T(cx, 392, "encoder once, decoder per token", "t-butter svg-text", 13.5, weight=600))
    o.append(T(cx, 428, "out: transcript, translation, summary", "svg-faint", 12.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 2: who sees whom
def fig_masks():
    W, H = 1100, 420
    s, g = 36, 4
    st = s + g
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Attention patterns as grids. Encoder: every token sees all tokens. Decoder: each token sees itself and earlier tokens. Encoder-decoder: decoder tokens see earlier decoder tokens and all encoder tokens.">']
    gy = 120

    def grid(x0, rows, cols, allowed, cls, rowlabs=None, collabs=None):
        if rowlabs:
            for i, lab in enumerate(rowlabs):
                o.append(T(x0 - 10, gy + i * st + s / 2 + 5, lab, "svg-mono", 13, "end"))
        if collabs:
            for j, lab in enumerate(collabs):
                o.append(T(x0 + j * st + s / 2, gy - 10, lab, "svg-mono", 13))
        for i in range(rows):
            for j in range(cols):
                ok = allowed(i, j)
                o.append(R(x0 + j * st, gy + i * st, s, s, cls if ok else "c-cell", 5))
                if ok:
                    o.append(T(x0 + j * st + s / 2, gy + i * st + s / 2 + 5, "✓", "svg-soft", 14))
        return x0 + cols * st - g

    toks = ["the", "cat", "sat", "on"]
    # A
    ax = 90
    end = grid(ax, 4, 4, lambda i, j: True, "c-sky", toks, toks)
    mid = (ax + end) / 2
    o.append(T(mid - 25, 32, "Encoder-only (bidirectional)", "svg-text", 16, weight=600))
    o.append(T(mid - 25, 56, "every token sees all 4", "svg-soft", 13))
    o.append(T(mid, gy + 4 * st + 26, "16 of 16 pairs allowed", "t-sky svg-text", 13.5, weight=600))
    # B
    bx = 420
    end = grid(bx, 4, 4, lambda i, j: j <= i, "c-mint", toks, toks)
    mid = (bx + end) / 2
    o.append(T(mid - 25, 32, "Decoder-only (causal)", "svg-text", 16, weight=600))
    o.append(T(mid - 25, 56, "a token sees itself and earlier ones", "svg-soft", 13))
    o.append(T(mid, gy + 4 * st + 26, "10 of 16: lower triangle", "t-mint svg-text", 13.5, weight=600))
    # C
    dtoks = ["&lt;s&gt;", "die", "Katze", "saß"]
    cx1 = 740
    end1 = grid(cx1, 4, 4, lambda i, j: j <= i, "c-mint", dtoks, dtoks)
    cx2 = end1 + 26
    end2 = grid(cx2, 4, 4, lambda i, j: True, "c-butter", None, ["the", "cat", "sat", "."])
    o.append(T((cx1 - 50 + end2) / 2, 32, "Encoder-decoder (decoder side)", "svg-text", 16, weight=600))
    o.append(T((cx1 - 50 + end2) / 2, 56, "translating “the cat sat.” into German", "svg-soft", 13))
    o.append(T((cx1 + end1) / 2, gy - 34, "decoder tokens", "svg-faint", 12.5))
    o.append(T((cx2 + end2) / 2, gy - 34, "encoder tokens", "svg-faint", 12.5))
    o.append(T((cx1 + end1) / 2, gy + 4 * st + 26, "self: causal", "t-mint svg-text", 13.5, weight=600))
    o.append(T((cx2 + end2) / 2, gy + 4 * st + 26, "cross: sees all", "t-butter svg-text", 13.5, weight=600))
    o.append(T((cx1 + end2) / 2, gy + 4 * st + 48, "(the encoder itself is bidirectional, like the left grid)", "svg-soft", 12.5))

    o.append('<line x1="335" y1="20" x2="335" y2="340" class="a-grid" stroke-width="1.5"/>')
    o.append('<line x1="660" y1="20" x2="660" y2="340" class="a-grid" stroke-width="1.5"/>')
    o.append(T(W / 2, 384, "Read each grid by row: the row is the token doing the looking, the columns are the tokens it may use. ✓ = allowed.", "svg-soft", 13.5))
    o.append(T(W / 2, 406, "How the blocking is done (the mask inside attention) is covered later, in self-attention and causal masking.", "svg-faint", 12.5))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 3: work over time per request
def fig_timeline():
    W, H = 1100, 500
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Work over time for one request. Encoder-only: a single forward pass. Decoder-only: one pass over the prompt, then one small step per generated token while a cache grows. Encoder-decoder: one encoder pass, then decoder steps; the cross-attention cache is fixed, the decoder cache grows.">']
    L0, X0, X1 = 30, 250, 1070
    o.append(T(X0, 30, "time for one request →", "svg-faint", 12.5, "start"))
    o.append(f'<path d="M{X0} 40 H{X1}" class="a-line"/>')

    def label(y, title, sub):
        o.append(T(L0, y, title, "svg-text", 15, "start", 600))
        o.append(T(L0, y + 21, sub, "svg-soft", 12.5, "start"))

    # row A: encoder-only
    y = 64
    label(y + 20, "Encoder-only", "embed, classify, rerank")
    o.append(R(X0, y, 170, 44, "c-sky", 8))
    o.append(T(X0 + 85, y + 27, "1 pass, all tokens", "svg-text", 13, weight=600))
    o.append(T(X0 + 190, y + 20, "done: vectors or scores out", "svg-soft", 13, "start"))
    o.append(T(X0 + 190, y + 39, "nothing kept after the request", "svg-faint", 12.5, "start"))
    o.append('<line x1="20" y1="132" x2="1080" y2="132" class="a-grid"/>')

    # row B: decoder-only
    y = 152
    label(y + 20, "Decoder-only", "chat, completion")
    o.append(R(X0, y, 170, 44, "c-sky", 8))
    o.append(T(X0 + 85, y + 20, "prompt: 1 pass", "svg-text", 13, weight=600))
    o.append(T(X0 + 85, y + 37, "(prefill)", "svg-soft", 12))
    sx, sw, sg, n = X0 + 182, 26, 8, 19
    for i in range(n):
        o.append(R(sx + i * (sw + sg), y, sw, 44, "c-peach", 5))
    o.append(T(sx + n * (sw + sg) / 2, y + 66, "one step per generated token (decode)", "t-peach svg-text", 13, weight=600))
    # growing cache
    cy = y + 82
    o.append(R(X0, cy + 32 - 6, 178, 6, "c-mint", 2))          # the prompt's K/V, written by prefill
    for i in range(1, n + 1):
        hh = 6 + i * 1.1
        o.append(R(sx + (i - 1) * (sw + sg), cy + 32 - hh, sw, hh, "c-mint", 2))
    o.append(T(X0 - 14, cy + 30, "cache of past K/V", "t-mint svg-text", 12.5, "end", 600))
    o.append(T(X1, cy + 50, "grows by one token per step", "svg-soft", 12.5, "end"))
    o.append('<line x1="20" y1="306" x2="1080" y2="306" class="a-grid"/>')

    # row C: encoder-decoder
    y = 326
    label(y + 20, "Encoder-decoder", "speech-to-text, translation")
    o.append(R(X0, y, 170, 44, "c-butter", 8))
    o.append(T(X0 + 85, y + 20, "encoder: 1 pass", "svg-text", 13, weight=600))
    o.append(T(X0 + 85, y + 37, "over the input", "svg-soft", 12))
    n2 = 14
    for i in range(n2):
        o.append(R(sx + i * (sw + sg), y, sw, 44, "c-peach", 5))
    o.append(T(sx + n2 * (sw + sg) + 12, y + 20, "decoder steps,", "t-peach svg-text", 13, "start", 600))
    o.append(T(sx + n2 * (sw + sg) + 12, y + 38, "one per output token", "t-peach svg-text", 13, "start", 600))
    cy = y + 64
    # fixed cross cache
    bwid = sx + n2 * (sw + sg) - X0 - 170 - sg
    o.append(R(X0 + 170, cy, bwid, 20, "c-butter", 3))
    o.append(T(X0 + 170 + bwid / 2, cy + 14.5, "computed once from the encoder output, then fixed", "svg-text", 12.5))
    o.append(T(X0 - 14, cy + 15, "cross-attn K/V", "t-butter svg-text", 12.5, "end", 600))
    cy2 = cy + 30
    for i in range(1, n2 + 1):
        hh = 6 + i * 1.1
        o.append(R(sx + (i - 1) * (sw + sg), cy2 + 26 - hh, sw, hh, "c-mint", 2))
    o.append(T(X0 - 14, cy2 + 24, "decoder self-attn K/V", "t-mint svg-text", 12.5, "end", 600))
    o.append(T(sx + n2 * (sw + sg) + 14, cy2 + 22, "grows by one token per step", "svg-soft", 12.5, "start"))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 4: bi-encoder vs cross-encoder
def fig_rerank():
    W, H = 1100, 400
    m = "arrr"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Bi-encoder: documents are embedded offline; a query costs one forward pass plus a vector search. Cross-encoder reranker: the query is paired with each candidate document; k candidates cost k forward passes.">', MARKER(m)]

    # left: bi-encoder
    o.append(T(270, 30, "Embedding model (bi-encoder)", "svg-text", 16, weight=600))
    o.append(T(270, 52, "query and documents are encoded separately", "svg-soft", 13))
    o.append(T(40, 90, "offline, once per document", "svg-faint", 12.5, "start"))
    o.append(R(40, 102, 110, 40, "c-cell", 6)); o.append(T(95, 127, "documents", "svg-text", 13))
    o.append(ARROW("M152 122 H186", m))
    o.append(R(190, 102, 110, 40, "c-sky", 6)); o.append(T(245, 127, "encoder", "svg-text", 13, weight=600))
    o.append(ARROW("M302 122 H336", m))
    o.append(R(340, 102, 170, 40, "c-mint", 6)); o.append(T(425, 127, "vector index", "svg-text", 13, weight=600))
    o.append(T(40, 186, "online, per query", "svg-faint", 12.5, "start"))
    o.append(R(40, 198, 110, 40, "c-cell", 6)); o.append(T(95, 223, "query", "svg-text", 13))
    o.append(ARROW("M152 218 H186", m))
    o.append(R(190, 198, 110, 40, "c-sky", 6)); o.append(T(245, 223, "encoder", "svg-text", 13, weight=600))
    o.append(ARROW("M302 218 H336", m))
    o.append(R(340, 198, 170, 40, "c-cell", 6)); o.append(T(425, 223, "nearest vectors", "svg-text", 13))
    o.append(ARROW("M425 196 V146", m))
    o.append(T(435, 176, "cosine / dot", "svg-soft", 12, "start"))
    o.append(T(270, 290, "Per query: 1 short forward pass + a vector search", "svg-text", 14, weight=600))
    o.append(T(270, 312, "Fast, scales to millions of documents", "svg-soft", 13))
    o.append(T(270, 334, "but query and document never see each other", "svg-soft", 13))

    o.append('<line x1="550" y1="20" x2="550" y2="380" class="a-grid" stroke-width="1.5"/>')

    # right: cross-encoder
    o.append(T(825, 30, "Reranker (cross-encoder)", "svg-text", 16, weight=600))
    o.append(T(825, 52, "query and one document go in together", "svg-soft", 13))
    rows = [("query + doc 1", "0.91"), ("query + doc 2", "0.12"), ("query + doc 3", "0.67")]
    for i, (lab, sc) in enumerate(rows):
        y = 84 + i * 54
        o.append(R(600, y, 170, 40, "c-cell", 6)); o.append(T(685, y + 25, lab, "svg-text", 13))
        o.append(ARROW(f"M772 {y + 20} H806", m))
        o.append(R(810, y, 110, 40, "c-sky", 6)); o.append(T(865, y + 25, "encoder", "svg-text", 13, weight=600))
        o.append(ARROW(f"M922 {y + 20} H956", m))
        o.append(R(960, y, 90, 40, "c-mint", 6)); o.append(T(1005, y + 25, sc, "svg-mono", 14, weight=600))
    o.append(T(685, 258, "… k pairs in total", "svg-soft", 13))
    o.append(T(1005, 258, "example scores", "svg-soft", 12.5))
    o.append(T(825, 290, "Per query: k forward passes (one per candidate)", "svg-text", 14, weight=600))
    o.append(T(825, 312, "More accurate: every query token sees every document token", "svg-soft", 13))
    o.append(T(825, 334, "so it only reranks a short list, e.g. the top 100 from the left", "svg-soft", 13))
    o.append("</svg>")
    return "".join(o)

PAGE = open("tools/notes/note09_body.html").read()
PAGE = (PAGE.replace("{{FIG_FAMILIES}}", fig_families()).replace("{{FIG_MASKS}}", fig_masks())
        .replace("{{FIG_TIMELINE}}", fig_timeline()).replace("{{FIG_RERANK}}", fig_rerank()))
import sys; sys.path.insert(0, "tools/notes")
from highlight import highlight
PAGE = highlight(PAGE)
open("inference/09-encoder-decoder.html", "w").write(PAGE)
print("built inference/09-encoder-decoder.html")

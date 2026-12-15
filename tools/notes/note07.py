"""Builds inference/07-embeddings.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
Usage (from the repo root): python3 tools/notes/note07.py"""

def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'

def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'

def MARKER(mid):
    return (f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="currentColor" class="svg-faint"/></marker></defs>')

def ARROW(d, mid, extra=""):
    return f'<path d="{d}" class="a-line" stroke-width="1.8" marker-end="url(#{mid})" {extra}/>'

# GPT-2 tokenizer output for "The cat sat on the mat" (tiktoken, encoding "gpt2")
TOKENS = [("The", 464), (" cat", 3797), (" sat", 3332), (" on", 319), (" the", 262), (" mat", 2603)]

def q(s):
    return "‘" + s.replace(" ", "␣") + "’"

# ---------------------------------------------------------------- figure 1: the lookup
def fig_lookup():
    W, H = 1100, 470
    m = "arr-l"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Six GPT-2 token ids each select one row of the 50,257 by 768 embedding table; the selected rows, in prompt order, form a 6 by 768 output">', MARKER(m)]
    top = 86
    # left: token chips
    cx, cw, ch, cg = 40, 200, 34, 20
    o.append(T(cx + cw / 2, 36, "Token ids: (T,) = (6,)", "svg-text", 15, weight=600))
    o.append(T(cx + cw / 2, 58, "GPT-2 tokenizer, “The cat sat on the mat”", "svg-soft", 12.5))
    chip_y = []
    for i, (tok, tid) in enumerate(TOKENS):
        y = top + i * (ch + cg)
        chip_y.append(y + ch / 2)
        o.append(R(cx, y, cw, ch, "c-butter", 8))
        o.append(T(cx + 14, y + 22, q(tok), "svg-text", 14, "start"))
        o.append(T(cx + cw - 14, y + 22, str(tid), "t-butter svg-mono", 14, "end", 600))
    # middle: the table, rows sorted by id, with gaps
    tx, tw, rh, eg = 420, 270, 24, 16
    rows = [(0, "!", False), (262, " the", True), (319, " on", True), (464, "The", True), (2603, " mat", True),
            (3332, " sat", True), (3797, " cat", True), (50256, "&lt;|endoftext|&gt;", False)]
    o.append(T(tx + tw / 2, 36, "Embedding table E: (V, d) = (50,257, 768)", "svg-text", 15, weight=600))
    o.append(T(tx + tw / 2, 58, "one learned row per id, stored in id order", "svg-soft", 12.5))
    row_y = {}
    y = top
    for k, (rid, tok, hit) in enumerate(rows):
        o.append(R(tx, y, tw, rh, "c-sky" if hit else "c-cell", 5))
        o.append(T(tx + 12, y + 17, f"row {rid:,}", "svg-mono", 13, "start", 600 if hit else 400))
        o.append(T(tx + tw - 12, y + 17, q(tok) if hit or rid == 0 else tok, "svg-soft", 12.5, "end"))
        row_y[rid] = y + rh / 2
        y += rh
        if k < len(rows) - 1:
            o.append(T(tx + tw / 2, y + 12, "⋮", "svg-faint", 14))
            y += eg
    tb = y
    o.append(T(tx + tw / 2, tb + 22, "768 numbers per row", "svg-faint", 12.5))
    # curves chip -> row
    for (tok, tid), cy in zip(TOKENS, chip_y):
        ry = row_y[tid]
        x1, x2 = cx + cw + 6, tx - 8
        o.append(f'<path d="M{x1} {cy:.1f} C{x1 + 90} {cy:.1f}, {x2 - 90} {ry:.1f}, {x2} {ry:.1f}" class="a-line l-sky" stroke-width="1.6" marker-end="url(#{m})"/>')
    # right: output rows in prompt order
    ox, ow = 800, 260
    o.append(T(ox + ow / 2, 36, "Output E[ids]: (T, d) = (6, 768)", "svg-text", 15, weight=600))
    o.append(T(ox + ow / 2, 58, "copies of those rows, in prompt order", "svg-soft", 12.5))
    for i, (tok, tid) in enumerate(TOKENS):
        y = top + i * (ch + cg)
        o.append(R(ox, y, ow, ch, "c-mint", 8))
        o.append(T(ox + 14, y + 22, f"pos {i}", "svg-soft", 13, "start"))
        o.append(T(ox + ow - 14, y + 22, f"= row {tid:,}", "svg-mono", 13.5, "end", 600))
    mid = top + (6 * (ch + cg) - cg) / 2
    o.append(ARROW(f"M{tx + tw + 14} {mid:.1f} H{ox - 12}", m))
    o.append(T((tx + tw + ox) / 2, mid - 12, "gather", "svg-soft", 13))
    o.append(T(W / 2, H - 18, "No arithmetic: every output row is a copy of one table row. ‘The’ (464) and ‘␣the’ (262) are different tokens, so different rows.", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 2: one-hot matmul vs gather
def fig_onehot():
    W, H = 1100, 400
    m = "arr-o"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Left: a one-hot vector times the table does 2 times V times d FLOPs and reads the whole table. Right: indexing the table reads one row and does no FLOPs.">', MARKER(m)]
    V, D, s, g = 10, 5, 18, 3
    hit = 3
    # left panel
    o.append(T(270, 34, "On paper: one-hot @ E", "svg-text", 17, weight=600))
    y0 = 92
    # one-hot vector (1 x V)
    hx = 30
    for j in range(V):
        o.append(R(hx + j * (s + g), y0 + 90, s, s, "c-peach" if j == hit else "c-cell", 3))
        o.append(T(hx + j * (s + g) + s / 2, y0 + 90 + 13.5, "1" if j == hit else "0", "svg-mono", 11.5 if j != hit else 12, weight=600 if j == hit else 400))
    vw = V * (s + g) - g
    o.append(T(hx + vw / 2, y0 + 80, "one-hot (1, V)", "svg-soft", 12.5))
    o.append(T(hx + vw + 18, y0 + 104, "@", "svg-soft", 20, weight=600))
    # table (V x D)
    ex = hx + vw + 38
    for i in range(V):
        for j in range(D):
            o.append(R(ex + j * (s + g), y0 + i * (s + g), s, s, "c-sky" if i == hit else "c-cell", 3))
    ew, eh = D * (s + g) - g, V * (s + g) - g
    o.append(T(ex + ew / 2, y0 - 12, "E (V, d)", "svg-soft", 12.5))
    o.append(T(ex + ew + 18, y0 + 104, "=", "svg-soft", 20, weight=600))
    rx_ = ex + ew + 38
    for j in range(D):
        o.append(R(rx_ + j * (s + g), y0 + 90, s, s, "c-mint", 3))
    o.append(T(rx_ + ew / 2, y0 + 80, "(1, d)", "svg-soft", 12.5))
    o.append(T(270, 334, "2 · V · d FLOPs per token: 1.05 GFLOPs for Llama 3 8B", "svg-text", 14, weight=600))
    o.append(T(270, 356, "a dense matmul reads the whole table (1.05 GB in BF16)", "svg-soft", 13))
    o.append(T(270, 378, "and all but one row is multiplied by 0", "svg-soft", 13))
    o.append('<line x1="550" y1="16" x2="550" y2="384" class="a-grid" stroke-width="1.5"/>')
    # right panel
    o.append(T(830, 34, "In every engine: E[id]", "svg-text", 17, weight=600))
    ix = 640
    o.append(R(ix, y0 + 84, 70, 30, "c-peach", 8))
    o.append(T(ix + 35, y0 + 104, "id = 3", "svg-mono", 13, weight=600))
    ex2 = 780
    for i in range(V):
        for j in range(D):
            o.append(R(ex2 + j * (s + g), y0 + i * (s + g), s, s, "c-sky" if i == hit else "c-cell", 3))
        o.append(T(ex2 - 8, y0 + i * (s + g) + 13, str(i), "svg-faint", 12, "end"))
    o.append(T(ex2 + ew / 2, y0 - 12, "E (V, d)", "svg-soft", 12.5))
    ry = y0 + hit * (s + g) + s / 2
    o.append(ARROW(f"M{ix + 74} {y0 + 99} C{ix + 104} {y0 + 99}, {ex2 - 50} {ry}, {ex2 - 24} {ry}", m))
    o.append(T(ix + 35, y0 + 136, "address =", "svg-faint", 12))
    o.append(T(ix + 35, y0 + 152, "id × d × 2 B", "svg-faint", 12))
    ox2 = ex2 + ew + 60
    for j in range(D):
        o.append(R(ox2 + j * (s + g), ry - s / 2, s, s, "c-mint", 3))
    o.append(ARROW(f"M{ex2 + ew + 8} {ry} H{ox2 - 8}", m))
    o.append(T(ox2 + ew / 2, ry - 20, "copy", "svg-soft", 12.5))
    o.append(T(830, 334, "0 FLOPs: a memory read (a gather)", "svg-text", 14, weight=600))
    o.append(T(830, 356, "reads one row: 4,096 × 2 bytes = 8 KiB per token", "svg-soft", 13))
    o.append(T(830, 378, "same answer, bit for bit", "svg-soft", 13))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 3: parameter shares
def fig_shares():
    W, H = 1100, 330
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Share of parameters: GPT-2 small 31 percent embedding, Llama 3.2 1B 21 percent embedding, Llama 3 8B 6.5 percent embedding plus 6.5 percent separate LM head">']
    L, BW, bh = 210, 620, 40
    models = [
        ("GPT-2 small", "124.4 M params · tied", [("c-sky", 31.02, "embedding 31.0%"), ("c-butter", 0.63, ""), ("c-cell", 68.35, "transformer layers 68.4%")], "31%"),
        ("Llama 3.2 1B", "1.24 B params · tied", [("c-sky", 21.25, "embedding 21.3%"), ("c-cell", 78.75, "transformer layers 78.7%")], "21%"),
        ("Llama 3 8B", "8.03 B params · untied", [("c-sky", 6.54, "6.5%"), ("c-cell", 86.92, "transformer layers 86.9%"), ("c-peach", 6.54, "6.5%")], "7%"),
    ]
    o.append(T(L + BW / 2, 32, "Share of all parameters", "svg-text", 15, weight=600))
    o.append(T(L + BW + 125, 32, "LM head share of", "svg-text", 15, weight=600))
    o.append(T(L + BW + 125, 50, "FLOPs per token", "svg-text", 15, weight=600))
    for k, (name, sub, segs, fl) in enumerate(models):
        y = 74 + k * 70
        o.append(T(L - 16, y + 18, name, "svg-text", 15, "end", 600))
        o.append(T(L - 16, y + 36, sub, "svg-soft", 12.5, "end"))
        x = L
        for cls, pct, lab in segs:
            w = BW * pct / 100
            o.append(R(x, y, w, bh, cls, 3))
            if lab:
                o.append(T(x + w / 2, y + 25, lab, "svg-text", 13, weight=600 if cls != "c-cell" else 400))
            x += w
        o.append(T(L + BW + 125, y + 27, fl, "svg-mono", 17, weight=600))
    # legend
    ly = 300
    items = [("c-sky", "embedding table (in tied models, also the LM head)"), ("c-peach", "separate LM head"), ("c-butter", "GPT-2 position table, 0.6%"), ("c-cell", "everything else")]
    x = 60
    for cls, lab in items:
        o.append(R(x, ly - 12, 16, 16, cls, 3))
        o.append(T(x + 24, ly + 1, lab, "svg-soft", 13, "start"))
        x += 24 + len(lab) * 6.9 + 34
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 4: both ends, tied vs untied
def fig_ends():
    W, H = 1100, 520
    m = "arr-e"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Both ends of the model. GPT-2 small stores one matrix used as both the embedding and the LM head. Llama 3 8B stores two separate 525 million parameter matrices.">', MARKER(m)]

    def panel(x0, title, sub, layers, emb_lab, head_lab, tied, notes_e, notes_h):
        bx, bw = x0 + 50, 260
        o.append(T(x0 + 250, 32, title, "svg-text", 17, weight=600))
        o.append(T(x0 + 250, 54, sub, "svg-soft", 13))
        ys = {"ids": 80, "emb": 150, "lay": 234, "head": 352, "log": 436}
        o.append(R(bx, ys["ids"], bw, 38, "c-butter", 8))
        o.append(T(bx + bw / 2, ys["ids"] + 24, "token ids (N,)", "svg-mono", 13.5))
        o.append(R(bx, ys["emb"], bw, 50, "c-sky", 8))
        o.append(T(bx + bw / 2, ys["emb"] + 22, "Embedding: gather", "svg-text", 14, weight=600))
        o.append(T(bx + bw / 2, ys["emb"] + 40, emb_lab, "svg-mono", 12.5))
        o.append(R(bx, ys["lay"], bw, 84, "c-cell", 8))
        o.append(T(bx + bw / 2, ys["lay"] + 38, layers, "svg-text", 14, weight=600))
        o.append(T(bx + bw / 2, ys["lay"] + 58, "(N, d) in, (N, d) out", "svg-mono", 12.5))
        o.append(R(bx, ys["head"], bw, 50, "c-sky" if tied else "c-peach", 8))
        o.append(T(bx + bw / 2, ys["head"] + 22, "LM head: matmul", "svg-text", 14, weight=600))
        o.append(T(bx + bw / 2, ys["head"] + 40, head_lab, "svg-mono", 12.5))
        o.append(R(bx, ys["log"], bw, 38, "c-mint", 8))
        o.append(T(bx + bw / 2, ys["log"] + 24, "logits (N, V)", "svg-mono", 13.5))
        cxm = bx + bw / 2
        for a, b, ha in [("ids", "emb", 38), ("emb", "lay", 50), ("lay", "head", 84), ("head", "log", 50)]:
            o.append(ARROW(f"M{cxm} {ys[a] + ha + 2} V{ys[b] - 4}", m))
        if tied:
            lx = bx - 26
            o.append(f'<path d="M{bx - 2} {ys["emb"] + 25} H{lx} V{ys["head"] + 25} H{bx - 6}" class="a-line l-sky" stroke-width="2" stroke-dasharray="6 4" marker-end="url(#{m})"/>')
            o.append(T(lx - 10, (ys["emb"] + ys["head"]) / 2 + 25, "same tensor", "t-sky svg-text", 13, weight=600, extra=f'transform="rotate(-90 {lx - 10} {(ys["emb"] + ys["head"]) / 2 + 25})"'))
        nx = bx + bw + 20
        for i, line in enumerate(notes_e):
            o.append(T(nx, ys["emb"] + 18 + i * 18, line, "svg-soft" if i else "svg-text", 13, "start", 600 if i == 0 else 400))
        for i, line in enumerate(notes_h):
            o.append(T(nx, ys["head"] + 18 + i * 18, line, "svg-soft" if i else "svg-text", 13, "start", 600 if i == 0 else 400))

    panel(10, "GPT-2 small: tied", "the file stores wte once; no lm_head tensor", "12 transformer layers",
          "wte (50,257, 768)", "h @ wteᵀ (768, 50,257)", True,
          ["reads N rows", "1.5 KiB per token (BF16)"], ["reads all 50,257 rows", "77 MFLOPs per token"])
    o.append('<line x1="550" y1="16" x2="550" y2="504" class="a-grid" stroke-width="1.5"/>')
    panel(560, "Llama 3 8B: untied", "two tensors, in different shards", "32 transformer layers",
          "embed_tokens (128,256, 4,096)", "lm_head (4,096, 128,256)", False,
          ["reads N rows", "8 KiB per token", "file: model-00001"], ["reads all 128,256 rows", "1.05 GB per step", "1.05 GFLOPs per token", "file: model-00004"])
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 5: vocab padding
def fig_padding():
    W, H = 1100, 430
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Vocabulary padding: rows past the real vocabulary have no token and their logits must be masked">']
    s, g = 38, 4

    def strip(y, title, sub, real_lab, last_real, pad_first, pad_last, pad_lab):
        o.append(T(40, y, title, "svg-text", 15, "start", 600))
        o.append(T(40, y + 20, sub, "svg-soft", 13, "start"))
        by = y + 40
        o.append(R(40, by, 300, s, "c-mint", 5))
        o.append(T(190, by + 24, real_lab, "svg-text", 13, weight=600))
        o.append(T(40, by + s + 18, "0", "svg-faint", 12, "start"))
        o.append(T(362, by + 24, "…", "svg-soft", 16))
        x = 384
        for k in range(3):
            o.append(R(x, by, s, s, "c-mint", 4)); x += s + g
        o.append(T(x - g - s / 2, by + s + 18, f"{last_real:,}", "svg-faint", 12))
        x += 22
        o.append(f'<line x1="{x - 13}" y1="{by - 8}" x2="{x - 13}" y2="{by + s + 8}" class="a-line l-peach" stroke-width="2" stroke-dasharray="4 3"/>')
        px0 = x
        for k in range(6):
            o.append(R(x, by, s, s, "c-peach", 4))
            o.append(T(x + s / 2, by + 24, "−∞", "t-peach svg-text", 16, weight=600)); x += s + g
        o.append(T(x + 10, by + 24, "…", "svg-soft", 16)); x += 24
        o.append(R(x, by, s, s, "c-peach", 4))
        o.append(T(x + s / 2, by + 24, "−∞", "t-peach svg-text", 16, weight=600))
        o.append(T(px0 + s / 2, by + s + 18, f"{pad_first:,}", "svg-faint", 12))
        o.append(T(x + s / 2, by + s + 18, f"{pad_last:,}", "svg-faint", 12))
        o.append(T(x + s + 20, by + 16, pad_lab[0], "t-peach svg-text", 13, "start", 600))
        o.append(T(x + s + 20, by + 34, pad_lab[1], "svg-soft", 13, "start"))

    strip(36, "GPT-2 in nanoGPT", "vocab_size = 50,304 = 64 × 786 (real vocabulary: 50,257)", "50,257 real tokens", 50256, 50257, 50303,
          ("47 padding rows", "no token has these ids"))
    strip(184, "Qwen2.5-7B-Instruct", "config vocab_size = 152,064 = 64 × 2,376; the tokenizer's ids stop at 151,664", "151,665 real tokens", 151664, 151665, 152063,
          ("399 rows with no token", "the config is not the tokenizer"))
    o.append(T(40, 336, "Llama 3 8B", "svg-text", 15, "start", 600))
    o.append(T(40, 356, "vocab_size = 128,256 = 64 × 2,004 (128,000 + 256 special-token slots): already a multiple of 64, no padding rows", "svg-soft", 13, "start"))
    o.append(T(W / 2, 408, "Before softmax or sampling, set every padding logit to −∞ (or slice the logits back to the real vocabulary). Then its probability is exactly 0.", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o)

PAGE = open("tools/notes/note07_body.html").read()
PAGE = (PAGE.replace("{{FIG_LOOKUP}}", fig_lookup()).replace("{{FIG_ONEHOT}}", fig_onehot())
        .replace("{{FIG_SHARES}}", fig_shares()).replace("{{FIG_ENDS}}", fig_ends())
        .replace("{{FIG_PADDING}}", fig_padding()))
import sys; sys.path.insert(0, "tools/notes")
from highlight import highlight
PAGE = highlight(PAGE)
open("inference/07-embeddings.html", "w").write(PAGE)
print("built inference/07-embeddings.html")

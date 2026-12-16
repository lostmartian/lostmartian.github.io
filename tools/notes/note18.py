"""Builds inference/18-decoder-only-llm.html.

Diagrams are generated SVG (colours come from CSS classes in assets/note.css, so they follow
light/dark mode). The two widgets (model map, parameter calculator) are vanilla JS with data embedded.
Usage (from the repo root): python3 tools/notes/note18.py

Sources for every tensor name and shape below
- GPT-2 small: the safetensors header of openai-community/gpt2 model.safetensors (local copy, header only):
  160 tensors, all F32, 137,022,720 numbers including 12 x h.N.attn.bias (1, 1, 1024, 1024) mask buffers.
- Llama 3 8B: config.json, model.safetensors.index.json and the headers of the four shards (HTTP range
  requests, header only) of NousResearch/Meta-Llama-3-8B, an ungated copy whose config matches
  meta-llama/Meta-Llama-3-8B: 291 tensors, all BF16, 8,030,261,248 parameters, total_size 16,060,522,496.
- GPT-2 medium (openai-community/gpt2-medium) and Llama 3.2 1B (unsloth/Llama-3.2-1B) headers, for the
  calculator presets: 354,823,168 and 1,235,814,400 parameters.
- Behaviour: Hugging Face transformers v4.57.6 modeling_gpt2.py, modeling_llama.py, pytorch_utils.Conv1D.
"""
import json
import sys

# ---------------------------------------------------------------- parameter maths (checked by asserts)
def count(V, d, N, ff, H, KV, P, learned_pos, norm_bias, lin_bias, gated, tied):
    hd = d // H
    kvd = KV * hd
    emb = V * d
    pos = P * d if learned_pos else 0
    head = 0 if tied else V * d
    attn = d * d + 2 * d * kvd + d * d + ((d + 2 * kvd + d) if lin_bias else 0)
    mlp = (3 if gated else 2) * d * ff + (((2 * ff if gated else ff) + d) if lin_bias else 0)
    norm1 = 2 * d if norm_bias else d
    return dict(emb=emb, pos=pos, head=head, attn=N * attn, mlp=N * mlp, norms=N * 2 * norm1 + norm1,
                total=emb + pos + head + N * (attn + mlp + 2 * norm1) + norm1, attn1=attn, mlp1=mlp)


PRESETS = {
    "GPT-2 small": dict(V=50257, d=768, N=12, ff=3072, H=12, KV=12, P=1024, learned_pos=True, norm_bias=True, lin_bias=True, gated=False, tied=True),
    "GPT-2 medium": dict(V=50257, d=1024, N=24, ff=4096, H=16, KV=16, P=1024, learned_pos=True, norm_bias=True, lin_bias=True, gated=False, tied=True),
    "Llama 3.2 1B": dict(V=128256, d=2048, N=16, ff=8192, H=32, KV=8, P=131072, learned_pos=False, norm_bias=False, lin_bias=False, gated=True, tied=True),
    "Llama 3 8B": dict(V=128256, d=4096, N=32, ff=14336, H=32, KV=8, P=8192, learned_pos=False, norm_bias=False, lin_bias=False, gated=True, tied=False),
}
G2 = count(**PRESETS["GPT-2 small"])
L3 = count(**PRESETS["Llama 3 8B"])
assert G2["total"] == 124_439_808
assert count(**PRESETS["GPT-2 medium"])["total"] == 354_823_168
assert count(**PRESETS["Llama 3.2 1B"])["total"] == 1_235_814_400
assert L3["total"] == 8_030_261_248
assert G2["attn1"] == 2_362_368 and G2["mlp1"] == 4_722_432
assert L3["attn1"] == 41_943_040 and L3["mlp1"] == 176_160_768

# ---------------------------------------------------------------- the model map data
def t(name, shape, dtype):
    n = 1
    for s in shape:
        n *= s
    return [name, "(" + ", ".join(f"{s}" for s in shape) + ")", dtype, n]


MAP = {
    "gpt2": {
        "title": "GPT-2 small", "total": "124,439,808 parameters, 160 tensors, F32 (≈ 498 MB)",
        "arrows": {"a0": "(T,)", "a1": "(T, 768)", "a2": "(T, 768)", "a3": "(T, 768)", "a4": "(T, 768)", "a5": "(T, 768)",
                   "a6": "(T, 768)", "a7": "(T, 768)", "a8": "(T, 768)", "a10": "(T, 50257)"},
        "rep": "× 12 blocks  (h.0 … h.11)",
        "labels": {"ids": ["Token ids", "0 … 50,256"], "emb": ["Token embedding", "wte"], "pos": ["Position embedding", "wpe, added once"],
                   "n1": ["ln_1", "LayerNorm"], "attn": ["Attention", "12 heads × 64"], "n2": ["ln_2", "LayerNorm"],
                   "mlp": ["MLP", "768 → 3,072 → 768, GELU"], "fnorm": ["ln_f", "LayerNorm"], "head": ["LM head", "tied: reuses wte"]},
        "parts": {
            "ids": dict(d="The tokenizer (topic 6) turns text into integers between 0 and 50,256. There are no weights here; the ids only choose rows.", io="text → (T,) integers", t=[]),
            "emb": dict(d="Row number <i>id</i> of <code>wte</code> is the starting vector for that token (topic 7). Looking up T rows gives a (T, 768) array.", io="(T,) → (T, 768)", t=[t("wte.weight", [50257, 768], "F32")]),
            "pos": dict(d="Row <i>t</i> of <code>wpe</code> is added to the token at position t, once, before the first block (topic 13). There are only 1,024 rows, so GPT-2 cannot see more than 1,024 tokens.", io="(T, 768) + (T, 768) → (T, 768)", t=[t("wpe.weight", [1024, 768], "F32")]),
            "n1": dict(d="LayerNorm with a weight and a bias (topic 15). It normalises a copy of the stream for attention; the stream itself is untouched (topic 17).", io="(T, 768) → (T, 768)", t=[t("h.N.ln_1.weight", [768], "F32"), t("h.N.ln_1.bias", [768], "F32")], x=12),
            "attn": dict(d="One matmul makes queries, keys and values side by side (2,304 = 3 × 768), they are split into 12 heads of 64, causal attention runs per head (topics 10 to 12), heads are merged, and <code>c_proj</code> projects back. Every head has its own keys and values. Weights are stored (in, out). <code>h.N.attn.bias</code> in the file is the causal mask, not a weight.", io="(T, 768) → (T, 2304) → 12 × (T, 64) → (T, 768)", t=[t("h.N.attn.c_attn.weight", [768, 2304], "F32"), t("h.N.attn.c_attn.bias", [2304], "F32"), t("h.N.attn.c_proj.weight", [768, 768], "F32"), t("h.N.attn.c_proj.bias", [768], "F32")], x=12),
            "add1": dict(d="The residual add: the stream plus attention's output (topic 17). No weights.", io="(T, 768) + (T, 768) → (T, 768)", t=[]),
            "n2": dict(d="A second LayerNorm, reading the stream after attention's write.", io="(T, 768) → (T, 768)", t=[t("h.N.ln_2.weight", [768], "F32"), t("h.N.ln_2.bias", [768], "F32")], x=12),
            "mlp": dict(d="Widen each token to 3,072 numbers, apply <code>gelu_new</code> (the tanh form of GELU), narrow back to 768 (topic 16). Weights are stored (in, out).", io="(T, 768) → (T, 3072) → (T, 768)", t=[t("h.N.mlp.c_fc.weight", [768, 3072], "F32"), t("h.N.mlp.c_fc.bias", [3072], "F32"), t("h.N.mlp.c_proj.weight", [3072, 768], "F32"), t("h.N.mlp.c_proj.bias", [768], "F32")], x=12),
            "add2": dict(d="The second residual add: the stream plus the MLP's output. This is the block's output.", io="(T, 768) + (T, 768) → (T, 768)", t=[]),
            "fnorm": dict(d="One last LayerNorm on the stream after block 11. Your golden <code>hidden.12</code> is taken after it.", io="(T, 768) → (T, 768)", t=[t("ln_f.weight", [768], "F32"), t("ln_f.bias", [768], "F32")]),
            "head": dict(d="The LM head has no tensor of its own: GPT-2 <strong>ties</strong> it to the token embedding, so logits = x · wteᵀ. The file has no <code>lm_head.weight</code>.", io="(T, 768) · (768, 50257) → (T, 50257)", t=[]),
        },
    },
    "llama": {
        "title": "Llama 3 8B", "total": "8,030,261,248 parameters, 291 tensors in 4 files, BF16 (≈ 16.1 GB)",
        "arrows": {"a0": "(T,)", "a1": "(T, 4096)", "a2": "(T, 4096)", "a3": "(T, 4096)", "a4": "(T, 4096)", "a5": "(T, 4096)",
                   "a6": "(T, 4096)", "a7": "(T, 4096)", "a8": "(T, 4096)", "a10": "(T, 128256)"},
        "rep": "× 32 layers  (model.layers.0 … 31)",
        "labels": {"ids": ["Token ids", "0 … 128,255"], "emb": ["Token embedding", "embed_tokens"], "pos": ["RoPE", "no weights, inside attention"],
                   "n1": ["input_layernorm", "RMSNorm"], "attn": ["Attention", "32 q heads, 8 kv heads × 128"], "n2": ["post_attention_layernorm", "RMSNorm"],
                   "mlp": ["MLP", "SwiGLU, 4,096 → 14,336 → 4,096"], "fnorm": ["norm", "RMSNorm"], "head": ["LM head", "its own lm_head"]},
        "parts": {
            "ids": dict(d="The Llama 3 tokenizer has 128,256 entries, so ids run from 0 to 128,255. The beginning-of-text id is 128000.", io="text → (T,) integers", t=[]),
            "emb": dict(d="Row number <i>id</i> of <code>embed_tokens</code> is the starting vector. Nothing is added for positions.", io="(T,) → (T, 4096)", t=[t("model.embed_tokens.weight", [128256, 4096], "BF16")]),
            "pos": dict(d="Llama has no position table. Positions enter by <strong>rotating</strong> the queries and keys inside every attention layer (RoPE, topic 14), with <code>rope_theta</code> = 500,000. Nothing is stored in the file; the angles are computed from the config.", io="applied to q and k: (32, T, 128) and (8, T, 128)", t=[]),
            "n1": dict(d="RMSNorm: divide by the root mean square and multiply by a weight; no mean subtraction and no bias (topic 15).", io="(T, 4096) → (T, 4096)", t=[t("model.layers.N.input_layernorm.weight", [4096], "BF16")], x=32),
            "attn": dict(d="Separate projections for queries, keys and values. There are 32 query heads but only 8 key/value heads (4,096 / 32 = 128 per head; 8 × 128 = 1,024), and each group of 4 query heads shares one key/value head. This is grouped-query attention, covered later. No biases. Weights are stored (out, in).", io="(T, 4096) → q (32, T, 128), k and v (8, T, 128) → (T, 4096)", t=[t("model.layers.N.self_attn.q_proj.weight", [4096, 4096], "BF16"), t("model.layers.N.self_attn.k_proj.weight", [1024, 4096], "BF16"), t("model.layers.N.self_attn.v_proj.weight", [1024, 4096], "BF16"), t("model.layers.N.self_attn.o_proj.weight", [4096, 4096], "BF16")], x=32),
            "add1": dict(d="The residual add, the same as in GPT-2.", io="(T, 4096) + (T, 4096) → (T, 4096)", t=[]),
            "n2": dict(d="A second RMSNorm before the MLP.", io="(T, 4096) → (T, 4096)", t=[t("model.layers.N.post_attention_layernorm.weight", [4096], "BF16")], x=32),
            "mlp": dict(d="SwiGLU (topic 16): down( silu(gate(x)) × up(x) ). Three matrices instead of two, no biases. Weights are stored (out, in).", io="(T, 4096) → 2 × (T, 14336) → (T, 4096)", t=[t("model.layers.N.mlp.gate_proj.weight", [14336, 4096], "BF16"), t("model.layers.N.mlp.up_proj.weight", [14336, 4096], "BF16"), t("model.layers.N.mlp.down_proj.weight", [4096, 14336], "BF16")], x=32),
            "add2": dict(d="The second residual add; the layer's output.", io="(T, 4096) + (T, 4096) → (T, 4096)", t=[]),
            "fnorm": dict(d="A final RMSNorm after the last layer.", io="(T, 4096) → (T, 4096)", t=[t("model.norm.weight", [4096], "BF16")]),
            "head": dict(d="Llama 3 8B has <code>tie_word_embeddings: false</code>, so the LM head is a separate matrix of the same shape as the embedding, stored (out, in).", io="(T, 4096) → (T, 128256)", t=[t("lm_head.weight", [128256, 4096], "BF16")]),
        },
    },
}
for k in ("gpt2", "llama"):
    tot = 0
    for p in MAP[k]["parts"].values():
        tot += sum(x[3] for x in p["t"]) * p.get("x", 1)
    assert tot == (124_439_808 if k == "gpt2" else 8_030_261_248), (k, tot)


# ---------------------------------------------------------------- svg helpers
def T(x, y, s, cls="svg-text", size=14, anchor="middle", weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'


def R(x, y, w, h, cls="c-cell", rx=4, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}/>'


def MARKER(mid):
    return (f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="currentColor" class="svg-faint"/></marker></defs>')


def ARROW(d, mid, extra=""):
    return f'<path d="{d}" class="a-line" stroke-width="1.8" marker-end="url(#{mid})" {extra}/>'


def PLUS(x, y, r=11, cls="c-mint", extra=""):
    return (f'<g {extra}><circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls}"/>'
            f'<path d="M{x - r * 0.5:.1f} {y:.1f} H{x + r * 0.5:.1f} M{x:.1f} {y - r * 0.5:.1f} V{y + r * 0.5:.1f}" class="a-line" stroke-width="2"/></g>')


# ---------------------------------------------------------------- widget 1: the model map
def map_svg():
    W_, H_ = 640, 760
    m = "arrm"
    o = [f'<svg id="mm-map" viewBox="0 0 {W_} {H_}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="The decoder-only model from token ids to logits. Click a part to see its tensors.">', MARKER(m)]
    cx, bw, bh = 300, 230, 46

    def node(nid, y, cls, w=bw, x=None):
        x = cx - w / 2 if x is None else x
        o.append(f'<g class="mm-n" id="mm-{nid}" data-id="{nid}" tabindex="0" role="button">'
                 + R(x, y, w, bh, cls + " mm-box", 8)
                 + f'<text x="{x + w / 2:.1f}" y="{y + 20:.1f}" class="svg-text mm-l1" font-size="14" text-anchor="middle" font-weight="600"></text>'
                 + f'<text x="{x + w / 2:.1f}" y="{y + 37:.1f}" class="svg-soft mm-l2" font-size="12" text-anchor="middle"></text></g>')

    def shape(aid, x, y):
        o.append(f'<text id="mm-{aid}" x="{x}" y="{y}" class="svg-mono" font-size="12" text-anchor="start"></text>')

    node("ids", 14, "c-cell")
    o.append(ARROW(f"M{cx} 62 V92", m)); shape("a0", cx + 10, 82)
    node("emb", 94, "c-butter")
    node("pos", 94, "c-butter", w=190, x=438)
    o.append(f'<path id="mm-posarrow" d="M533 142 V178 H{cx + 16}" class="a-line" stroke-width="1.8" marker-end="url(#{m})"/>')
    o.append(f'<path id="mm-roparrow" d="M533 142 V341 H{cx + bw / 2 + 4}" class="a-line" stroke-width="1.8" stroke-dasharray="5 4" marker-end="url(#{m})"/>')
    o.append(f'<path d="M{cx} 142 V{178 - 12}" class="a-line" stroke-width="1.8"/>')
    o.append(PLUS(cx, 178, 11, extra='id="mm-plus0"'))
    o.append(ARROW(f"M{cx} 190 V226", m)); shape("a1", cx + 10, 212)
    # block frame
    o.append(R(40, 222, 560, 382, "c-cell", 14, 'fill-opacity="0" stroke-dasharray="6 5"'))
    o.append(f'<text id="mm-rep" x="56" y="244" class="svg-faint" font-size="12.5" text-anchor="start"></text>')
    sx = 120
    o.append(f'<path d="M{cx} 226 V250 M{cx} 250 H{sx} V{398 - 11}" class="l-mint" stroke-width="3" fill="none"/>')
    node("n1", 256, "c-butter")
    o.append(ARROW(f"M{cx} 302 V316", m)); shape("a2", cx + 124, 312)
    node("attn", 318, "c-sky")
    o.append(ARROW(f"M{cx} 364 V385", m)); shape("a3", cx + 124, 378)
    o.append(f'<path d="M{sx} 398 H{cx - 13}" class="l-mint" stroke-width="3" fill="none"/>')
    o.append(f'<g class="mm-n" id="mm-add1" data-id="add1" tabindex="0" role="button">{PLUS(cx, 398, 12)}</g>')
    o.append(f'<path d="M{cx} 410 V430 M{cx} 430 H{sx} V{558 - 11}" class="l-mint" stroke-width="3" fill="none"/>')
    o.append(ARROW(f"M{cx} 410 V430", m))
    node("n2", 434, "c-butter"); shape("a4", cx + 10, 426)
    o.append(ARROW(f"M{cx} 480 V496", m)); shape("a5", cx + 124, 492)
    node("mlp", 498, "c-peach")
    o.append(ARROW(f"M{cx} 544 V545", m)); shape("a6", cx + 124, 540)
    o.append(f'<path d="M{sx} 558 H{cx - 13}" class="l-mint" stroke-width="3" fill="none"/>')
    o.append(f'<g class="mm-n" id="mm-add2" data-id="add2" tabindex="0" role="button">{PLUS(cx, 558, 12)}</g>')
    o.append(T(sx - 8, 410, "stream", "t-mint svg-text", 12, "end", 600))
    o.append(ARROW(f"M{cx} 570 V622", m)); shape("a7", cx + 10, 600)
    node("fnorm", 624, "c-butter")
    o.append(ARROW(f"M{cx} 670 V688", m)); shape("a8", cx + 124, 684)
    node("head", 690, "c-peach")
    o.append(ARROW(f"M{cx + bw / 2 + 2} 713 H{cx + bw / 2 + 30}", m))
    o.append(T(cx + bw / 2 + 34, 710, "logits", "svg-text", 13, "start", 600))
    o.append(f'<text id="mm-a10" x="{cx + bw / 2 + 34}" y="727" class="svg-mono" font-size="12" text-anchor="start"></text>')
    o.append("</svg>")
    return "".join(o)


MAP_JS = r"""
(function () {
  const M = __MAP__;
  let model = 'gpt2', sel = 'attn';
  const svg = document.getElementById('mm-map'), info = document.getElementById('mm-info'), sum = document.getElementById('mm-sum');
  const btns = document.querySelectorAll('#mm-toggle .wbtn');
  const fmt = n => n.toLocaleString('en-US');
  function render() {
    const D = M[model];
    btns.forEach(b => b.classList.toggle('on', b.dataset.m === model));
    for (const id in D.labels) {
      const g = document.getElementById('mm-' + id);
      g.querySelector('.mm-l1').textContent = D.labels[id][0];
      g.querySelector('.mm-l2').textContent = D.labels[id][1];
    }
    for (const a in D.arrows) document.getElementById('mm-' + a).textContent = D.arrows[a];
    document.getElementById('mm-rep').textContent = D.rep;
    const llama = model === 'llama';
    document.getElementById('mm-plus0').style.display = llama ? 'none' : '';
    document.getElementById('mm-posarrow').style.display = llama ? 'none' : '';
    document.getElementById('mm-roparrow').style.display = llama ? '' : 'none';
    svg.querySelectorAll('.mm-n').forEach(g => g.classList.toggle('mm-sel', g.dataset.id === sel));
    sum.textContent = D.title + ': ' + D.total;
    const P = D.parts[sel];
    const lab = D.labels[sel] ? D.labels[sel][0] : (sel === 'add1' ? 'Residual add after attention' : 'Residual add after the MLP');
    let h = '<div class="mm-h">' + lab + '</div><p>' + P.d + '</p><p class="mm-io"><span>shapes</span> ' + P.io + '</p>';
    if (P.t.length) {
      let tot = 0;
      h += '<ul class="mm-t">';
      P.t.forEach(r => { tot += r[3]; h += '<li><code>' + r[0] + '</code><span>' + r[1] + ' \u00b7 ' + r[2] + ' \u00b7 ' + fmt(r[3]) + ' parameters</span></li>'; });
      h += '</ul><p class="mm-io"><span>total</span> ' + fmt(tot) + (P.x ? ' per layer × ' + P.x + ' = <b>' + fmt(tot * P.x) + '</b>' : '') + '</p>';
    } else h += '<p class="mm-io"><span>tensors</span> none</p>';
    info.innerHTML = h;
  }
  btns.forEach(b => b.addEventListener('click', () => { model = b.dataset.m; render(); }));
  svg.querySelectorAll('.mm-n').forEach(g => {
    g.addEventListener('click', () => { sel = g.dataset.id; render(); });
    g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); sel = g.dataset.id; render(); } });
  });
  render();
})();
"""


# ---------------------------------------------------------------- widget 2: parameter calculator
CALC_JS = r"""
(function () {
  const PRE = __PRESETS__;
  const nums = ['V', 'd', 'N', 'ff', 'H', 'KV', 'P'], flags = ['learned_pos', 'norm_bias', 'lin_bias', 'gated', 'tied'];
  const out = document.getElementById('pc-out'), pre = document.getElementById('pc-presets');
  const fmt = n => n.toLocaleString('en-US');
  function get() {
    const c = {};
    nums.forEach(k => c[k] = Math.max(0, Math.floor(+document.getElementById('pc-' + k).value || 0)));
    flags.forEach(k => c[k] = document.getElementById('pc-' + k).checked);
    return c;
  }
  function count(c) {
    const hd = c.H ? c.d / c.H : 0, kvd = c.KV * hd;
    const emb = c.V * c.d, pos = c.learned_pos ? c.P * c.d : 0, head = c.tied ? 0 : c.V * c.d;
    const attn = 2 * c.d * c.d + 2 * c.d * kvd + (c.lin_bias ? 2 * c.d + 2 * kvd : 0);
    const mlp = (c.gated ? 3 : 2) * c.d * c.ff + (c.lin_bias ? (c.gated ? 2 * c.ff : c.ff) + c.d : 0);
    const n1 = c.norm_bias ? 2 * c.d : c.d;
    return {hd, kvd, emb, pos, head, attn, mlp, norms: c.N * 2 * n1 + n1, total: emb + pos + head + c.N * (attn + mlp + 2 * n1) + n1};
  }
  function draw() {
    const c = get(), r = count(c);
    const bad = c.H && c.d % c.H !== 0 ? '<p class="pc-warn">d is not divisible by the number of heads, so the head size is not a whole number.</p>' : '';
    const row = (k, v, note) => '<tr><td>' + k + '</td><td class="mono">' + note + '</td><td class="num">' + fmt(v) + '</td><td class="num">' + (v > 0 && v / r.total < 0.001 ? '&lt;0.1' : (100 * v / r.total).toFixed(1)) + '%</td></tr>';
    out.innerHTML = bad + '<table class="tbl"><tr><th>Part</th><th>Formula</th><th class="num">Parameters</th><th class="num">Share</th></tr>'
      + row('Token embedding', r.emb, 'V × d')
      + row('Position table', r.pos, c.learned_pos ? 'P × d' : 'none (RoPE)')
      + row('Attention, all layers', c.N * r.attn, 'N × (2d² + 2·d·KV·hd' + (c.lin_bias ? ' + biases' : '') + ')')
      + row('MLP, all layers', c.N * r.mlp, 'N × (' + (c.gated ? 3 : 2) + '·d·d_ff' + (c.lin_bias ? ' + biases' : '') + ')')
      + row('Norms', r.norms, '(2N + 1) × ' + (c.norm_bias ? '2d' : 'd'))
      + row('LM head', r.head, c.tied ? 'tied: 0' : 'V × d')
      + '<tr class="total"><td>Total</td><td></td><td class="num">' + fmt(r.total) + '</td><td class="num"></td></tr></table>'
      + '<p class="pc-mem">Head size ' + r.hd + ', key/value width ' + r.kvd + '. Weights take <b>' + (r.total * 4 / 1e9).toFixed(2) + ' GB</b> in FP32 and <b>' + (r.total * 2 / 1e9).toFixed(2) + ' GB</b> in BF16.</p>';
  }
  function load(name) {
    const p = PRE[name];
    nums.forEach(k => document.getElementById('pc-' + k).value = p[k]);
    flags.forEach(k => document.getElementById('pc-' + k).checked = p[k]);
    pre.querySelectorAll('.wbtn').forEach(b => b.classList.toggle('on', b.dataset.p === name));
    draw();
  }
  Object.keys(PRE).forEach(name => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'wbtn'; b.dataset.p = name; b.textContent = name;
    b.addEventListener('click', () => load(name));
    pre.appendChild(b);
  });
  document.querySelectorAll('#pc-form input').forEach(i => i.addEventListener('input', () => { pre.querySelectorAll('.wbtn').forEach(b => b.classList.remove('on')); draw(); }));
  load('GPT-2 small');
})();
"""


def calc_html():
    f = [("V", "vocab_size  V"), ("d", "hidden size  d"), ("N", "layers  N"), ("ff", "MLP width  d_ff"),
         ("H", "query heads  H"), ("KV", "key/value heads"), ("P", "max positions  P")]
    c = [("learned_pos", "learned position table"), ("norm_bias", "norms have a bias (LayerNorm)"),
         ("lin_bias", "matmuls have biases"), ("gated", "gated MLP (3 matrices)"), ("tied", "LM head tied to embedding")]
    h = ['<div class="wctl" id="pc-presets"><span>Presets:</span></div><div id="pc-form" class="pc-form">']
    for k, lab in f:
        h.append(f'<label>{lab}<input type="number" id="pc-{k}" min="0" step="1"></label>')
    for k, lab in c:
        h.append(f'<label class="pc-chk"><input type="checkbox" id="pc-{k}">{lab}</label>')
    h.append('</div><div id="pc-out"></div>')
    return "".join(h)


# ---------------------------------------------------------------- figure: where the parameters live
def fig_budget():
    W_, H_ = 1100, 220
    o = [f'<svg viewBox="0 0 {W_} {H_}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Share of parameters. GPT-2 small: token embedding 31.0%, positions 0.6%, attention 22.8%, MLP 45.5%. Llama 3 8B: embedding 6.5%, attention 16.7%, MLP 70.2%, LM head 6.5%.">']
    x0, x1 = 170, 1070
    rows = [("GPT-2 small", "124.4 M", G2, 14), ("Llama 3 8B", "8.03 B", L3, 124)]
    parts = [("emb", "token embedding", "c-butter"), ("pos", "positions", "c-butter"), ("attn", "attention", "c-sky"),
             ("mlp", "MLP", "c-peach"), ("norms", "norms", "c-cell"), ("head", "LM head", "c-mint")]
    for name, tot, P, y in rows:
        o.append(T(20, y + 24, name, "svg-text", 15, "start", 600))
        o.append(T(20, y + 44, tot + " parameters", "svg-soft", 12.5, "start"))
        x = x0
        for key, lab, cls in parts:
            v = P[key]
            if v == 0:
                continue
            w = v / P["total"] * (x1 - x0)
            o.append(R(x, y, max(w, 0.8), 52, cls, 3))
            pct = 100 * v / P["total"]
            if w > 70:
                o.append(T(x + w / 2, y + 22, lab, "svg-text", 13, weight=600))
                o.append(T(x + w / 2, y + 40, f"{pct:.1f}%", "svg-soft", 12.5))
            elif w > 40:
                o.append(T(x + w / 2, y + 31, f"{pct:.1f}%", "svg-soft", 12.5))
            x += w
        if name == "GPT-2 small":
            o.append(T(x0 + P["emb"] / P["total"] * (x1 - x0) + 4, y + 72, f"positions {100 * P['pos'] / P['total']:.1f}%, norms {100 * P['norms'] / P['total']:.2f}%, LM head 0 (tied)", "svg-faint", 12, "start"))
        else:
            o.append(T(x0, y + 72, "left: token embedding, right: LM head (6.5% each)", "svg-faint", 12, "start"))
            o.append(T(x1, y + 72, f"norms {100 * P['norms'] / P['total']:.4f}%, no position weights", "svg-faint", 12, "end"))
    o.append("</svg>")
    return "".join(o)


# ---------------------------------------------------------------- figure: (in, out) vs (out, in)
def fig_layout():
    W_, H_ = 1100, 400
    m = "arrl"
    o = [f'<svg viewBox="0 0 {W_} {H_}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Left: GPT-2 stores c_attn as (768, 2304), in by out, so y = x times W. Its 2304 columns are q, k and v, 768 each. Right: Llama stores q_proj as (4096, 4096) and k_proj as (1024, 4096), out by in, so y = x times W transposed.">', MARKER(m)]
    # left: GPT-2
    o.append(T(270, 30, "GPT-2 (Conv1D): stored (in, out)", "svg-text", 16, weight=600))
    o.append(T(270, 52, "y = x · W + b", "svg-mono", 14))
    yw = 96
    o.append(R(14, yw, 62, 40, "c-cell", 4))
    o.append(T(45, yw + 25, "x", "svg-mono", 13))
    o.append(T(45, yw + 58, "(T, 768)", "svg-mono", 12))
    o.append(T(88, yw + 26, "·", "svg-text", 22))
    wx = 112
    cw = 108
    for i, (lab, cls, rng) in enumerate((("q", "c-sky", "cols 0–767"), ("k", "c-mint", "cols 768–1535"), ("v", "c-butter", "cols 1536–2303"))):
        o.append(R(wx + i * cw, yw, cw, 81, cls, 2))
        o.append(T(wx + i * cw + cw / 2, yw + 38, lab, "svg-mono", 15, weight=600))
        o.append(T(wx + i * cw + cw / 2, yw + 56, rng, "svg-soft", 12))
    o.append(T(wx + 1.5 * cw, yw + 104, "c_attn.weight  (768, 2304)", "svg-mono", 12.5))
    o.append(T(wx - 8, yw + 44, "768", "svg-faint", 12, "end"))
    o.append(T(wx + 1.5 * cw, yw - 8, "2304 = 3 × 768", "svg-faint", 12))
    o.append(ARROW(f"M{wx + 3 * cw + 6} {yw + 20} H{wx + 3 * cw + 30}", m))
    o.append(R(wx + 3 * cw + 34, yw, 50, 40, "c-cell", 4))
    o.append(T(wx + 3 * cw + 59, yw + 58, "(T, 2304)", "svg-mono", 12))
    o.append(T(270, 270, "Row i of W holds what input number i sends", "svg-soft", 13))
    o.append(T(270, 290, "to every output, so the matrix is used as stored.", "svg-soft", 13))
    o.append(T(270, 320, "Splitting q, k, v means cutting columns.", "svg-text", 13.5, weight=600))
    o.append(T(270, 342, "Also stored (in, out): attn.c_proj (768, 768),", "svg-soft", 12.5))
    o.append(T(270, 360, "mlp.c_fc (768, 3072), mlp.c_proj (3072, 768).", "svg-soft", 12.5))
    o.append('<line x1="550" y1="20" x2="550" y2="380" class="a-grid" stroke-width="1.5"/>')
    # right: Llama
    o.append(T(825, 30, "Llama (nn.Linear): stored (out, in)", "svg-text", 16, weight=600))
    o.append(T(825, 52, "y = x · Wᵀ", "svg-mono", 14))
    bx = 600
    o.append(R(bx, yw, 90, 40, "c-cell", 4))
    o.append(T(bx + 45, yw + 25, "x", "svg-mono", 13))
    o.append(T(bx + 45, yw + 58, "(T, 4096)", "svg-mono", 12))
    qx = 730
    o.append(R(qx, yw, 110, 110, "c-sky", 2))
    o.append(T(qx + 55, yw + 52, "q_proj", "svg-mono", 13, weight=600))
    o.append(T(qx + 55, yw + 70, "(4096, 4096)", "svg-mono", 12))
    o.append(R(qx + 130, yw, 160, 28, "c-mint", 2))
    o.append(T(qx + 210, yw + 19, "k_proj (1024, 4096)", "svg-mono", 12))
    o.append(R(qx + 130, yw + 40, 160, 28, "c-butter", 2))
    o.append(T(qx + 210, yw + 59, "v_proj (1024, 4096)", "svg-mono", 12))
    o.append(T(qx + 55, yw + 130, "rows = outputs", "svg-faint", 12))
    o.append(T(qx + 210, yw + 90, "8 kv heads × 128", "svg-faint", 12))
    o.append(T(825, 270, "Row j of W holds the weights of output j,", "svg-soft", 13))
    o.append(T(825, 290, "so the multiply uses the transpose.", "svg-soft", 13))
    o.append(T(825, 320, "Three separate tensors; nothing to split.", "svg-text", 13.5, weight=600))
    o.append(T(825, 342, "Same layout: o_proj (4096, 4096), gate_proj and up_proj", "svg-soft", 12.5))
    o.append(T(825, 360, "(14336, 4096), down_proj (4096, 14336), lm_head (128256, 4096).", "svg-soft", 12.5))
    o.append("</svg>")
    return "".join(o)


# ---------------------------------------------------------------- figure: Llama 3 8B's four shards
def fig_shards():
    W_, H_ = 1100, 330
    o = [f'<svg viewBox="0 0 {W_} {H_}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Llama 3 8B in four files: file 1 has the embedding and layers 0 to 8 (4.98 GB); file 2 layers 9 to 20, part of 20 (5.00 GB); file 3 the rest of layer 20 to part of 31 (4.92 GB); file 4 the rest of layer 31, the final norm and the LM head (1.17 GB).">']
    x0, x1 = 300, 1070
    mx = 5.0e9
    rows = [("model-00001-of-00004", 4976689152, 82, [("embed_tokens", 1050673152, "c-butter"), ("layers 0 – 8", None, "c-sky")]),
            ("model-00002-of-00004", 4999790592, 104, [("layers 9 – 19, and part of 20", None, "c-sky")]),
            ("model-00003-of-00004", 4915904512, 100, [("rest of 20, layers 21 – 30, and part of 31", None, "c-sky")]),
            ("model-00004-of-00004", 1168138240, 5, [("rest of 31", None, "c-sky"), ("lm_head + norm", 2 * 525336576 + 8192, "c-mint")])]
    for i, (fn, b, n, segs) in enumerate(rows):
        y = 30 + i * 62
        o.append(T(20, y + 20, fn + ".safetensors", "svg-mono", 12.5, "start"))
        o.append(T(20, y + 38, f"{b / 1e9:.2f} GB · {n} tensors", "svg-soft", 12.5, "start"))
        x = x0
        full = b / mx * (x1 - x0)
        known = sum(nb for _, nb, _ in segs if nb is not None)
        for lab, nb, cls in segs:
            w = full * ((nb if nb is not None else b - known) / b)
            o.append(R(x, y, w, 44, cls, 4))
            if w > 60:
                o.append(T(x + w / 2, y + 27, lab, "svg-text", 12.5))
            x += w
    o.append(T(x0, 286, "Bars to scale; files are cut at about 5 GB (save_pretrained's default max_shard_size).", "svg-soft", 13, "start"))
    o.append(T(x0, 308, "Layers 20 and 31 are each split across two files, so a loader must follow the weight_map, not guess.", "svg-soft", 13, "start"))
    o.append("</svg>")
    return "".join(o)


# ---------------------------------------------------------------- tables
def gpt2_count_table():
    rows = [("Token embedding <code>wte</code>", "50,257 × 768", G2["emb"]),
            ("Position embedding <code>wpe</code>", "1,024 × 768", G2["pos"]),
            ("Attention, 12 blocks", "12 × (768 × 2,304 + 2,304 + 768 × 768 + 768)", G2["attn"]),
            ("MLP, 12 blocks", "12 × (768 × 3,072 + 3,072 + 3,072 × 768 + 768)", G2["mlp"]),
            ("Norms: <code>ln_1</code>, <code>ln_2</code> × 12, plus <code>ln_f</code>", "25 × (768 + 768)", G2["norms"]),
            ("LM head", "tied to <code>wte</code>", 0)]
    h = ['<table class="tbl"><tr><th>Piece</th><th>Arithmetic</th><th class="num">Parameters</th><th class="num">Share</th></tr>']
    for a, b, n in rows:
        h.append(f'<tr><td>{a}</td><td class="mono">{b}</td><td class="num">{n:,}</td><td class="num">{"&lt;0.1" if 0 < n < G2["total"] / 1000 else "%.1f" % (100 * n / G2["total"])}%</td></tr>')
    h.append(f'<tr class="total"><td>Total</td><td></td><td class="num">{G2["total"]:,}</td><td></td></tr></table>')
    return "".join(h)


# ---------------------------------------------------------------- build
if __name__ == "__main__":
    PAGE = open("tools/notes/note18_body.html").read()
    rep = {
        "{{MAP_SVG}}": map_svg(),
        "{{MAP_JS}}": MAP_JS.replace("__MAP__", json.dumps(MAP, ensure_ascii=False)),
        "{{CALC}}": calc_html(),
        "{{CALC_JS}}": CALC_JS.replace("__PRESETS__", json.dumps(PRESETS)),
        "{{FIG_BUDGET}}": fig_budget(),
        "{{FIG_LAYOUT}}": fig_layout(),
        "{{FIG_SHARDS}}": fig_shards(),
        "{{GPT2_COUNT}}": gpt2_count_table(),
    }
    for k, v in rep.items():
        assert k in PAGE, k
        PAGE = PAGE.replace(k, v)
    assert "{{" not in PAGE, "unfilled placeholder"
    sys.path.insert(0, "tools/notes")
    from highlight import highlight
    PAGE = highlight(PAGE)
    open("inference/18-decoder-only-llm.html", "w").write(PAGE)
    print("GPT-2:", {k: v for k, v in G2.items()})
    print("Llama:", {k: v for k, v in L3.items()})
    print("built inference/18-decoder-only-llm.html")

"""Builds inference/16-feed-forward-gelu-swiglu.html. Diagrams are generated SVG
(colours come from CSS classes in assets/note.css, so they follow light/dark mode).
The toy weights below were made by NumPy (default_rng(0), see section 08 of the note);
every number shown is recomputed here in plain Python and checked against that NumPy run.
Usage (from the repo root): python3 tools/notes/note16.py"""
import json
import math

TOY = json.loads(r'''{"x": [-1.069, -0.167, 0.0, 1.104], "W_fc": [[0.062865, -0.066052, 0.320211, 0.05245, -0.267835, 0.180798, 0.652, 0.47354, -0.351868, -0.632711, -0.311637, 0.020663, -1.162515, -0.109396, -0.622955, -0.366134], [-0.272129, -0.15815, 0.205815, 0.521257, -0.064267, 0.683232, -0.332597, 0.175755, 0.451735, 0.047006, -0.37175, -0.460863, -0.228863, 0.110098, -0.504809, -0.104588], [-0.079613, 0.270423, 0.10733, 0.177686, -0.326914, -0.064807, 0.391988, 0.746716, -0.629533, 0.756962, 0.672938, 0.390656, 0.132228, -0.156961, 0.72901, 0.980129], [0.900817, 0.657552, 0.17869, -0.604159, -0.002227, 0.328237, -0.644181, 0.197561, 0.214932, 0.348021, -0.592059, -0.330851, -0.218218, -0.584901, 0.869684, -0.247955]], "b_fc": [0.032897, -0.025857, 0.158347, 0.132036, 0.063335, -0.220351, 0.005203, 0.068369, 0.100396, -0.061791, 0.182201, -0.132043, -0.066153, 0.093505, 0.004905, 0.200239], "W_proj": [[0.04713, -0.158299, -0.094391, -0.272787], [-0.31942, 0.157603, 0.145291, 0.32364], [-0.188651, 0.422277, -0.071847, 0.393602], [-0.108196, -0.183871, 0.062446, 0.257863], [0.040252, -0.146382, -0.335305, -0.35038], [0.125671, 0.247428, -0.041074, -0.268591], [0.218261, -0.320098, -0.178267, 0.155254], [-0.562535, 0.096592, -0.14541, 0.02732], [-0.018925, 0.050529, 0.173543, -0.189592], [0.355246, 0.181523, 0.210933, 0.291216], [0.196897, 0.21102, 0.018898, -0.356693], [-0.033761, -0.192379, -0.355685, 0.064613], [-0.142137, -0.257451, -0.26075, 0.067104], [0.089668, 0.330614, -0.003479, 0.26046], [0.350566, 0.287541, -0.591326, 0.307171], [0.084905, 0.105943, 0.092807, 0.095689]], "b_proj": [0.031941, -0.035891, -0.190164, -0.010891], "W_gate": [[-0.401866, 0.540082, -0.144383, 0.041738, -0.424803, -0.255311, -0.005767, -0.742688, 0.150343, -0.053036, -0.59286, -1.199116, 0.256526, -0.148792], [-0.265004, -0.118077, 0.908238, -0.0249, 0.04331, -0.743536, 0.82367, 0.458744, 0.533467, 0.023836, 0.458327, 0.185473, 0.306595, -0.076096], [-0.736944, 0.514427, -0.96748, -0.119968, -0.102261, -0.52143, 0.306562, -0.100165, -0.218434, 0.259921, -0.23829, 0.69449, 0.175728, -0.237166], [-0.972132, -0.653877, 0.543415, -0.025302, -0.141563, 0.821626, -0.641325, -0.292829, -0.236294, 0.293169, -0.331768, -0.306709, -0.802575, 0.364675]], "W_up": [[0.40307, -0.238188, 0.08167, -0.646323, -0.235907, 0.688975, 0.067865, 1.155182, -0.393596, 0.290142, -0.097753, 0.282909, -0.003606, -0.280599], [-0.433808, 1.533018, -0.038673, -1.00833, -0.3243, 0.33902, -0.250004, 0.680223, 0.501199, -0.076169, -0.236108, -0.502401, -0.349983, -0.736572], [0.602198, 0.79535, -0.628069, -0.590841, -0.884256, -0.481927, -1.553168, -0.571139, 0.648458, -0.172836, 0.427292, -0.244485, 0.880334, 0.099609], [-0.191001, 1.276212, -0.162236, -0.610612, 0.100955, -0.019418, 0.533162, -0.460817, 0.402358, 0.426374, -0.333844, 0.081622, -0.415376, 1.172904]], "W_down": [[-0.188189, -0.121089, -0.284857, -0.092505], [-0.00157, 0.2052, -0.163159, -0.04965], [-0.378573, -0.221133, 0.736521, 0.278284], [-0.208844, -0.357434, -0.260735, -0.005797], [0.009281, -0.198939, -0.343851, 0.380147], [0.120718, -0.100108, -0.058974, -0.141523], [-0.784691, 0.030912, -0.286115, -0.267979], [-0.171117, 0.195716, -0.312838, -0.383328], [0.171008, 0.201614, -0.256286, 0.150307], [-0.077942, 0.080524, -0.337006, 0.2226], [0.321584, 0.170265, 0.149223, -1.008183], [0.069656, -0.006801, -0.0393, -0.168529], [0.014797, 0.110143, -0.0705, -0.123829], [0.328666, -0.295422, 0.275321, 0.047255]]}''')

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

def f2(v):
    s = f"{v:.2f}"
    return "0.00" if s == "-0.00" else neg(s)

def f3(v):
    s = f"{v:.3f}"
    return "0.000" if s == "-0.000" else neg(s)

# ---------------------------------------------------------------- the maths, in plain Python
SQ2PI = math.sqrt(2 / math.pi)
def gelu_tanh(z): return 0.5 * z * (1 + math.tanh(SQ2PI * (z + 0.044715 * z ** 3)))
def gelu_exact(z): return 0.5 * z * (1 + math.erf(z / math.sqrt(2)))
def silu(z): return z / (1 + math.exp(-z))
def relu(z): return max(z, 0.0)

def vecmat(v, M):
    return [sum(v[i] * M[i][j] for i in range(len(v))) for j in range(len(M[0]))]

X = TOY["x"]
H_ = [a + b for a, b in zip(vecmat(X, TOY["W_fc"]), TOY["b_fc"])]
A_ = [gelu_tanh(v) for v in H_]
Y_ = [a + b for a, b in zip(vecmat(A_, TOY["W_proj"]), TOY["b_proj"])]
GT = vecmat(X, TOY["W_gate"])
UP = vecmat(X, TOY["W_up"])
SG = [silu(v) for v in GT]
PR = [s * u for s, u in zip(SG, UP)]
Y2 = vecmat(PR, TOY["W_down"])
# printed by the NumPy run (scratch script toy16.py / the code in section 08)
NP = dict(h=[1.006, 0.797, -0.021, -0.678, 0.358, -0.165, -1.347, -0.249, 0.638, 0.991, -0.076, -0.442, 0.974, -0.454, 1.715, 0.335],
          a=[0.847, 0.627, -0.01, -0.169, 0.229, -0.072, -0.12, -0.1, 0.471, 0.831, -0.036, -0.146, 0.813, -0.147, 1.641, 0.212],
          y=[0.671, 0.364, -1.081, 0.528],
          g=[-0.599, -1.28, 0.603, -0.068, 0.291, 1.304, -0.839, 0.394, -0.511, 0.376, 0.191, 0.912, -1.211, 0.574],
          u=[-0.569, 1.408, -0.26, 0.185, 0.418, -0.815, 0.558, -1.857, 0.781, 0.173, -0.225, -0.128, -0.396, 1.718],
          y2=[0.27, -0.295, 0.35, 0.37])
for key, ours in [("h", H_), ("a", A_), ("y", Y_), ("g", GT), ("u", UP), ("y2", Y2)]:
    assert all(abs(p - q) < 6e-4 for p, q in zip(ours, NP[key])), key

# ---------------------------------------------------------------- figure 1: hidden units as detectors
def fig_detect():
    W, H = 1100, 420
    m = "dtm"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Three hidden units of a toy MLP: each takes a dot product of the input with its column of W_fc, GELU decides how much passes, and that amount scales its message, a row of W_proj.">', MARKER(m)]
    cw, ch = 56, 30
    ax, hx, axx, mx = 150, 470, 640, 800
    o.append(T(30, 34, "input x =", "svg-soft", 14, "start"))
    for j, v in enumerate(X):
        o.append(R(110 + j * 62, 14, cw, ch, "c-sky" if v > 0 else ("c-peach" if v < 0 else "c-cell"), 5))
        o.append(T(110 + j * 62 + cw / 2, 34, f3(v), "svg-mono", 13))
    hy = 78
    o.append(T(ax + 2 * 62 - 3, hy, "column k of W_fc", "svg-soft", 13))
    o.append(T(hx + cw / 2 + 8, hy, "x · col + b", "svg-soft", 13))
    o.append(T(axx + cw / 2 + 8, hy, "gelu_new", "svg-soft", 13))
    o.append(T(mx + 2 * 62 - 3, hy, "message = gelu × row k of W_proj", "svg-soft", 13))
    for r, k in enumerate([0, 6, 14]):
        y = 96 + r * 66
        o.append(T(30, y + 20, f"unit {k + 1}", "svg-text", 14, "start", 600))
        col = [TOY["W_fc"][i][k] for i in range(4)]
        for j, v in enumerate(col):
            o.append(R(ax + j * 62, y, cw, ch, "c-cell", 5))
            o.append(T(ax + j * 62 + cw / 2, y + 20, f2(v), "svg-mono", 13))
        o.append(ARROW(f"M{ax + 4 * 62 + 2} {y + 15} H{hx + 4}", m))
        o.append(R(hx + 8, y, cw + 8, ch, "c-butter", 5))
        o.append(T(hx + 8 + (cw + 8) / 2, y + 20, f3(H_[k]), "svg-mono", 13, weight=600))
        o.append(ARROW(f"M{hx + cw + 18} {y + 15} H{axx + 4}", m))
        cls = "c-mint" if A_[k] > 0.5 else "c-cell"
        o.append(R(axx + 8, y, cw + 8, ch, cls, 5))
        o.append(T(axx + 8 + (cw + 8) / 2, y + 20, f3(A_[k]), "svg-mono", 13, weight=600))
        o.append(ARROW(f"M{axx + cw + 18} {y + 15} H{mx - 4}", m))
        msg = [A_[k] * TOY["W_proj"][k][j] for j in range(4)]
        for j, v in enumerate(msg):
            c = "c-cell" if abs(v) < 0.05 else ("c-sky" if v > 0 else "c-peach")
            o.append(R(mx + j * 62, y, cw, ch, c, 5))
            o.append(T(mx + j * 62 + cw / 2, y + 20, f2(v), "svg-mono", 13))
    o.append(T(550, 316, "… and 13 more units, each adding its own message", "svg-faint", 13.5))
    o.append(f'<line x1="30" y1="336" x2="1070" y2="336" class="a-grid" stroke-width="1.5"/>')
    o.append(T(30, 372, "output y = sum of all 16 messages + b_proj =", "svg-text", 14.5, "start", 600))
    for j, v in enumerate(Y_):
        o.append(R(mx + j * 62, 352, cw, ch, "c-sky" if v > 0 else "c-peach", 5))
        o.append(T(mx + j * 62 + cw / 2, 372, f3(v), "svg-mono", 13, weight=600))
    o.append(T(30, 404, "Unit 15 fires (1.715 → 1.641) and its message dominates; unit 7 is negative, so GELU nearly silences it (−1.347 → −0.120).", "svg-soft", 13, "start"))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 2: follow one token (JS-driven)
def follow_data():
    def row(name, vals, sub):
        return dict(name=name, sub=sub, v=[round(v, 4) for v in vals])
    gpt = dict(rows=[row("x", X, "input: 4 numbers (GPT-2: 768)"),
                     row("h = x · W_fc + b_fc", H_, "widen to 16 (GPT-2: 3,072)"),
                     row("a = gelu_new(h)", A_, "bend each number"),
                     row("y = a · W_proj + b_proj", Y_, "narrow back to 4 (GPT-2: 768)")],
               widen=[0], narrow=[2],
               caps=["<b>The input.</b> One token's vector after <code>ln_2</code>; here it is the LayerNorm output from topic 15, [−1.069, −0.167, 0, 1.104]. In GPT-2 it has 768 numbers.",
                     f"<b>Widen.</b> <code>h = x · W_fc + b_fc</code>. Each of the 16 numbers is one hidden unit's score: the dot product of x with that unit's column, plus its bias. In GPT-2 this is <code>c_fc</code>, (T, 768) → (T, 3,072).",
                     f"<b>Bend.</b> <code>a = gelu_new(h)</code>, one number at a time. Positive numbers pass almost unchanged (unit 15: {f3(H_[14])} → {f3(A_[14])}), and negative ones are squashed toward 0 (unit 7: {f3(H_[6])} → {f3(A_[6])}).",
                     f"<b>Narrow.</b> <code>y = a · W_proj + b_proj</code> = [{', '.join(f3(v) for v in Y_)}]. Back to 4 numbers, so it can be added to the token's running vector. In GPT-2 this is <code>c_proj</code>, (T, 3,072) → (T, 768)."])
    lla = dict(rows=[row("x", X, "input: 4 numbers (Llama 3 8B: 4,096)"),
                     row("gate = x · W_gate", GT, "widen to 14 (Llama 3 8B: 14,336)"),
                     row("up = x · W_up", UP, "a second, parallel widening"),
                     row("SiLU(gate)", SG, "the gate becomes volume knobs"),
                     row("SiLU(gate) ⊙ up", PR, "multiply number by number"),
                     row("y = (…) · W_down", Y2, "narrow back to 4 (Llama 3 8B: 4,096)")],
               widen=[0], narrow=[4],
               caps=["<b>The input.</b> One token's vector after the RMSNorm. Llama has no biases anywhere in this block.",
                     "<b>Gate branch.</b> <code>gate = x · W_gateᵀ</code> widens to 14 numbers (Llama 3 8B: <code>gate_proj</code>, 4,096 → 14,336).",
                     "<b>Up branch.</b> <code>up = x · W_upᵀ</code> is computed from the same x, in parallel. Engines do gate and up as one merged matmul. This branch carries the content.",
                     f"<b>SiLU on the gate only.</b> Each gate number becomes a knob: large positive gates stay large (unit 6: {f3(GT[5])} → {f3(SG[5])}), and negative gates shrink to small values (unit 2: {f3(GT[1])} → {f3(SG[1])}).",
                     f"<b>Multiply.</b> Each up number is scaled by its knob. Unit 2 had a big up value ({f3(UP[1])}) but a small, negative knob ({f3(SG[1])}), so it becomes {f3(PR[1])}; unit 6 has a knob near 1, so it keeps its value, {f3(UP[5])} → {f3(PR[5])}.",
                     f"<b>Narrow.</b> <code>y = (SiLU(gate) ⊙ up) · W_downᵀ</code> = [{', '.join(f3(v) for v in Y2)}], back to 4 numbers (Llama 3 8B: <code>down_proj</code>, 14,336 → 4,096)."])
    return dict(gpt=gpt, llama=lla)

def fig_follow():
    return ('<svg id="ft-svg" viewBox="0 0 1100 470" xmlns="http://www.w3.org/2000/svg" role="img" '
            'aria-label="A token vector of 4 numbers widening to 16 (or 14), passing through the activation, and narrowing back to 4, one step at a time"></svg>')

# ---------------------------------------------------------------- figure 3: the two FFNs with shapes
def fig_two():
    W, H = 1100, 400
    m = "twm"
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="GPT-2 MLP: c_fc with weight (768, 3072), gelu_new, c_proj with weight (3072, 768). Llama SwiGLU: gate_proj and up_proj with weights (14336, 4096), SiLU on gate, multiply, down_proj with weight (4096, 14336).">', MARKER(m)]

    def box(x, y, w, h, l1, l2, cls):
        o.append(R(x, y, w, h, cls, 8))
        o.append(T(x + w / 2, y + (h / 2 - 3 if l2 else h / 2 + 5), l1, "svg-text", 14, weight=600))
        if l2:
            o.append(T(x + w / 2, y + h / 2 + 15, l2, "svg-mono", 12))

    # GPT-2 row
    o.append(T(30, 34, "GPT-2 small MLP", "svg-text", 16, "start", 600))
    o.append(T(220, 34, "weights stored (in, out): compute x @ W + b", "svg-soft", 13, "start"))
    y = 60; h = 56; cy = y + h / 2
    o.append(T(60, cy + 5, "x", "svg-mono", 15, weight=600))
    o.append(ARROW(f"M78 {cy} H150", m)); o.append(T(114, cy - 10, "(T, 768)", "svg-mono", 12))
    box(154, y, 200, h, "c_fc", "W (768, 3072) + b", "c-sky")
    o.append(ARROW(f"M356 {cy} H460", m)); o.append(T(408, cy - 10, "(T, 3072)", "svg-mono", 12))
    box(464, y, 150, h, "gelu_new", "tanh form", "c-butter")
    o.append(ARROW(f"M616 {cy} H720", m)); o.append(T(668, cy - 10, "(T, 3072)", "svg-mono", 12))
    box(724, y, 200, h, "c_proj", "W (3072, 768) + b", "c-sky")
    o.append(ARROW(f"M926 {cy} H1010", m)); o.append(T(968, cy - 10, "(T, 768)", "svg-mono", 12))
    o.append(T(1030, cy + 5, "out", "svg-mono", 14, weight=600))
    o.append(T(550, 148, "2 matmuls, 2 biases: 4,722,432 parameters per layer", "svg-faint", 13))
    o.append(f'<line x1="30" y1="170" x2="1070" y2="170" class="a-grid" stroke-width="1.5"/>')

    # Llama row
    o.append(T(30, 204, "Llama 3 8B SwiGLU", "svg-text", 16, "start", 600))
    o.append(T(220, 204, "weights stored (out, in): compute x @ Wᵀ, no biases", "svg-soft", 13, "start"))
    yg, yu = 228, 310
    cg, cu = yg + h / 2, yu + h / 2
    mid = (cg + cu) / 2
    o.append(T(60, mid + 5, "x", "svg-mono", 15, weight=600))
    o.append(f'<path d="M78 {mid} H110 V{cg} H150" class="a-line" stroke-width="1.8" marker-end="url(#{m})"/>')
    o.append(f'<path d="M110 {mid} V{cu} H150" class="a-line" stroke-width="1.8" marker-end="url(#{m})"/>')
    o.append(T(96, mid - 8, "(T, 4096)", "svg-mono", 12, "middle", extra=f'transform="translate(0 -40)"'))
    box(154, yg, 220, h, "gate_proj", "W (14336, 4096)", "c-sky")
    box(154, yu, 220, h, "up_proj", "W (14336, 4096)", "c-sky")
    o.append(ARROW(f"M376 {cg} H470", m)); o.append(T(423, cg - 10, "(T, 14336)", "svg-mono", 12))
    box(474, yg, 120, h, "SiLU", "gate only", "c-butter")
    o.append(f'<path d="M596 {cg} H650 V{mid - 20}" class="a-line" stroke-width="1.8" marker-end="url(#{m})"/>')
    o.append(f'<path d="M376 {cu} H650 V{mid + 20}" class="a-line" stroke-width="1.8" marker-end="url(#{m})"/>')
    o.append(T(470, cu - 10, "(T, 14336)", "svg-mono", 12))
    o.append(f'<circle cx="650" cy="{mid}" r="17" class="c-mint"/>')
    o.append(T(650, mid + 6, "⊙", "svg-text", 18, weight=600))
    o.append(ARROW(f"M668 {mid} H736", m)); o.append(T(702, mid - 10, "(T, 14336)", "svg-mono", 12))
    box(740, mid - h / 2, 200, h, "down_proj", "W (4096, 14336)", "c-sky")
    o.append(ARROW(f"M942 {mid} H1010", m)); o.append(T(976, mid - 10, "(T, 4096)", "svg-mono", 12))
    o.append(T(1030, mid + 5, "out", "svg-mono", 14, weight=600))
    o.append(T(550, 390, "3 matmuls, no biases: 176,160,768 parameters per layer", "svg-faint", 13))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- figure 4: activation explorer
AX = dict(x0=80, x1=700, y0=40, y1=380, lo=-4.0, hi=4.0, ylo=-1.0, yhi=4.0,
          ix0=790, ix1=1070, ilo=-0.6, ihi=0.6)
def px(v): return AX["x0"] + (v - AX["lo"]) / (AX["hi"] - AX["lo"]) * (AX["x1"] - AX["x0"])
def py(v): return AX["y1"] - (v - AX["ylo"]) / (AX["yhi"] - AX["ylo"]) * (AX["y1"] - AX["y0"])
def ipx(v): return AX["ix0"] + (v - AX["lo"]) / (AX["hi"] - AX["lo"]) * (AX["ix1"] - AX["ix0"])
def ipy(v): return AX["y1"] - (v - AX["ilo"]) / (AX["ihi"] - AX["ilo"]) * (AX["y1"] - AX["y0"])
FUNCS = [("relu", "ReLU", relu, "sky", ""), ("gelu", "GELU exact", gelu_exact, "mint", ""),
         ("tanh", "GELU tanh", gelu_tanh, "butter", 'stroke-dasharray="7 5"'), ("silu", "SiLU", silu, "peach", "")]

def fig_act():
    W, H = 1100, 430
    o = [f'<svg id="ac-svg" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Curves of ReLU, exact GELU, tanh GELU and SiLU from x = -4 to 4, with a movable cursor, and a zoomed panel of the difference between the two GELU forms">']
    for v in range(-1, 5):
        o.append(f'<line x1="{AX["x0"]}" y1="{py(v):.1f}" x2="{AX["x1"]}" y2="{py(v):.1f}" class="a-grid"/>')
        o.append(T(AX["x0"] - 10, py(v) + 4.5, neg(str(v)), "svg-soft", 12.5, "end"))
    for v in range(-4, 5):
        o.append(f'<line x1="{px(v):.1f}" y1="{AX["y0"]}" x2="{px(v):.1f}" y2="{AX["y1"]}" class="a-grid"/>')
        o.append(T(px(v), AX["y1"] + 22, neg(str(v)), "svg-soft", 12.5))
    o.append(f'<line x1="{AX["x0"]}" y1="{py(0):.1f}" x2="{AX["x1"]}" y2="{py(0):.1f}" class="a-line"/>')
    o.append(f'<line x1="{px(0):.1f}" y1="{AX["y0"]}" x2="{px(0):.1f}" y2="{AX["y1"]}" class="a-line"/>')
    xs = [AX["lo"] + i * (AX["hi"] - AX["lo"]) / 400 for i in range(401)]
    for key, name, f, c, dash in FUNCS:
        pts = " ".join(f"{px(x):.1f},{py(f(x)):.1f}" for x in xs)
        o.append(f'<polyline id="ac-c-{key}" points="{pts}" class="l-{c}" fill="none" stroke-width="{2.4 if key != "tanh" else 2.2}" {dash}/>')
    o.append(f'<line id="ac-cur" x1="0" y1="{AX["y0"]}" x2="0" y2="{AX["y1"]}" class="a-line" stroke-dasharray="3 3"/>')
    for key, name, f, c, dash in FUNCS:
        o.append(f'<circle id="ac-d-{key}" cx="0" cy="0" r="5" class="d-{c}"/>')
    o.append(T((AX["x0"] + AX["x1"]) / 2, 22, "f(x) for x from −4 to 4", "svg-text", 14.5, weight=600))
    o.append(T((AX["x0"] + AX["x1"]) / 2, AX["y1"] + 44, "x", "svg-soft", 13))
    # legend inside plot, top-left
    for k, (key, name, f, c, dash) in enumerate(FUNCS):
        ly = 62 + k * 22
        o.append(f'<line x1="{AX["x0"] + 14}" y1="{ly - 4}" x2="{AX["x0"] + 40}" y2="{ly - 4}" class="l-{c}" stroke-width="3" {dash}/>')
        o.append(T(AX["x0"] + 48, ly, name, "svg-soft", 13, "start"))
    # inset: (tanh - exact) * 1000
    for v in [-0.5, -0.25, 0, 0.25, 0.5]:
        o.append(f'<line x1="{AX["ix0"]}" y1="{ipy(v):.1f}" x2="{AX["ix1"]}" y2="{ipy(v):.1f}" class="a-grid"/>')
        o.append(T(AX["ix0"] - 8, ipy(v) + 4.5, neg(f"{v:g}"), "svg-soft", 12.5, "end"))
    for v in [-4, -2, 0, 2, 4]:
        o.append(T(ipx(v), AX["y1"] + 22, neg(str(v)), "svg-soft", 12.5))
    o.append(f'<line x1="{AX["ix0"]}" y1="{ipy(0):.1f}" x2="{AX["ix1"]}" y2="{ipy(0):.1f}" class="a-line"/>')
    pts = " ".join(f"{ipx(x):.1f},{ipy(1000 * (gelu_tanh(x) - gelu_exact(x))):.1f}" for x in xs)
    o.append(f'<polyline points="{pts}" class="l-butter" fill="none" stroke-width="2.4"/>')
    o.append(f'<line id="ac-icur" x1="0" y1="{AX["y0"]}" x2="0" y2="{AX["y1"]}" class="a-line" stroke-dasharray="3 3"/>')
    o.append(f'<circle id="ac-id" cx="0" cy="0" r="5" class="d-butter"/>')
    o.append(T((AX["ix0"] + AX["ix1"]) / 2, 22, "GELU tanh − GELU exact", "svg-text", 14.5, weight=600))
    o.append(T((AX["ix0"] + AX["ix1"]) / 2, AX["y1"] + 44, "in thousandths (× 1,000)", "svg-soft", 13))
    o.append(f'<rect id="ac-hit" x="{AX["x0"]}" y="{AX["y0"]}" width="{AX["x1"] - AX["x0"]}" height="{AX["y1"] - AX["y0"]}" fill="transparent"/>')
    o.append(f'<rect id="ac-hit2" x="{AX["ix0"]}" y="{AX["y0"]}" width="{AX["ix1"] - AX["ix0"]}" height="{AX["y1"] - AX["y0"]}" fill="transparent"/>')
    o.append("</svg>")
    return "".join(o)

def act_table():
    out = []
    for i in range(161):
        x = round(-4 + i * 0.05, 2)
        out.append([x, relu(x), gelu_exact(x), gelu_tanh(x), silu(x)])
    return out

# ---------------------------------------------------------------- figure 5: parameter share
def fig_share():
    W, H = 1100, 330
    bx0, bx1 = 250, 1070
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Share of parameters. GPT-2 small: one layer 66.6% FFN, 33.3% attention; whole model 45.5% FFN, 22.8% attention, 31.6% embeddings. Llama 3 8B: one layer 80.8% FFN, 19.2% attention; whole model 70.2% FFN, 16.7% attention, 13.1% embedding and LM head.">']
    gl = 12 * 4722432; ga = 12 * 2362368; ge = 50257 * 768 + 1024 * 768; gn = 12 * 3072 + 1536
    assert gl + ga + ge + gn == 124439808
    lf = 32 * 176160768; la = 32 * 41943040; le = 2 * 128256 * 4096; ln_ = 32 * 8192 + 4096
    assert lf + la + le + ln_ == 8030261248
    bars = [("GPT-2 small", "one layer", [(4722432, "FFN", "c-mint"), (2362368, "attention", "c-sky"), (3072, "", "c-cell")]),
            ("", "whole model", [(gl, "FFN", "c-mint"), (ga, "attention", "c-sky"), (ge, "embeddings", "c-butter"), (gn, "", "c-cell")]),
            ("Llama 3 8B", "one layer", [(176160768, "FFN", "c-mint"), (41943040, "attention", "c-sky"), (8192, "", "c-cell")]),
            ("", "whole model", [(lf, "FFN", "c-mint"), (la, "attention", "c-sky"), (le, "emb + LM head", "c-butter"), (ln_, "", "c-cell")])]
    for r, (model, which, segs) in enumerate(bars):
        y = 30 + r * 66 + (14 if r >= 2 else 0)
        tot = sum(s[0] for s in segs)
        if model:
            o.append(T(30, y + 24, model, "svg-text", 15, "start", 600))
        o.append(T(bx0 - 14, y + 24, which, "svg-soft", 13.5, "end"))
        x = bx0
        for n, lab, cls in segs:
            w = (bx1 - bx0) * n / tot
            if w < 1:
                x += w
                continue
            o.append(R(x, y, w, 38, cls, 4))
            if lab and w > 150:
                o.append(T(x + w / 2, y + 24, f"{lab} {100 * n / tot:.1f}%", "svg-text", 13.5, weight=600 if lab == "FFN" else 400))
            elif lab:
                o.append(T(x + w / 2, y + 16, lab, "svg-text", 12.5))
                o.append(T(x + w / 2, y + 32, f"{100 * n / tot:.1f}%", "svg-text", 12.5))
            x += w
    o.append(f'<line x1="30" y1="160" x2="1070" y2="160" class="a-grid" stroke-width="1.5"/>')
    o.append(T(bx0, 318, "Norms are under 0.04% everywhere, too thin to see. GPT-2's embeddings: wte 38.6 M + wpe 0.8 M (wte is also the LM head).", "svg-faint", 12.5, "start"))
    o.append("</svg>")
    return "".join(o)

# ---------------------------------------------------------------- code blocks (copied from the scratch scripts that produced the output)
ACT_OUT = """[-0.00405  -0.158655  0.345731  0.841345  2.690639]
[-0.003637 -0.158808  0.345714  0.841192  2.691112]
[ 0.000412 -0.000153 -0.000017 -0.000153  0.000473]
[-0.142278 -0.268941  0.31123   0.731059  2.529972]"""
# cross-check the NumPy output with plain Python
for xv, ge_, gt_, si_ in zip([-3., -1., 0.5, 1., 2.7], [-0.00405, -0.158655, 0.345731, 0.841345, 2.690639],
                             [-0.003637, -0.158808, 0.345714, 0.841192, 2.691112], [-0.142278, -0.268941, 0.31123, 0.731059, 2.529972]):
    assert abs(gelu_exact(xv) - ge_) < 1e-6 and abs(gelu_tanh(xv) - gt_) < 1e-6 and abs(silu(xv) - si_) < 1e-6

BUG_CODE = """import numpy as np
from math import erf, sqrt, pi
rng = np.random.default_rng(0)
x = np.array([-1.069, -0.167, 0.0, 1.104])          <span class="cm"># topic 15's LayerNorm output</span>
W_fc, b_fc = rng.standard_normal((4, 16)) / 2, rng.standard_normal(16) * 0.1
W_proj, b_proj = rng.standard_normal((16, 4)) / 4, rng.standard_normal(4) * 0.1
W_gate, W_up = rng.standard_normal((4, 14)) / 2, rng.standard_normal((4, 14)) / 2
W_down = rng.standard_normal((14, 4)) / sqrt(14)

np.set_printoptions(precision=4, suppress=True)
gelu_new   = lambda z: 0.5 * z * (1 + np.tanh(sqrt(2 / pi) * (z + 0.044715 * z**3)))
gelu_exact = lambda z: 0.5 * z * (1 + np.vectorize(erf)(z / sqrt(2)))
silu       = lambda z: z / (1 + np.exp(-z))

right = gelu_new(x @ W_fc + b_fc) @ W_proj + b_proj
wrong = gelu_exact(x @ W_fc + b_fc) @ W_proj + b_proj
print("GPT-2, gelu_new:  ", right)
print("GPT-2, exact GELU:", wrong, "max diff", round(np.abs(wrong - right).max(), 6))

right = (silu(x @ W_gate) * (x @ W_up)) @ W_down
wrong = (silu(x @ W_up) * (x @ W_gate)) @ W_down    <span class="cm"># gate and up swapped</span>
print("Llama, correct:   ", right)
print("Llama, swapped:   ", wrong, "max diff", round(np.abs(wrong - right).max(), 6))"""
BUG_OUT = """GPT-2, gelu_new:   [ 0.6708  0.3645 -1.0807  0.5278]
GPT-2, exact GELU: [ 0.6709  0.3644 -1.0808  0.5279] max diff 0.00012
Llama, correct:    [ 0.27   -0.2954  0.3502  0.3703]
Llama, swapped:    [ 0.4365 -0.5858  0.5369  0.244 ] max diff 0.290384"""
_ye = [a + b for a, b in zip(vecmat([gelu_exact(v) for v in H_], TOY["W_proj"]), TOY["b_proj"])]
assert abs(max(abs(p - q) for p, q in zip(_ye, Y_)) - 0.00012) < 1e-5
_ys = vecmat([silu(u) * g for u, g in zip(UP, GT)], TOY["W_down"])
assert abs(max(abs(p - q) for p, q in zip(_ys, Y2)) - 0.290384) < 2e-4

# ---------------------------------------------------------------- JS
JS = r"""
(function () {
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var NS = 'http://www.w3.org/2000/svg';
  function $(id) { return document.getElementById(id); }
  function el(tag, attrs, parent) { var e = document.createElementNS(NS, tag); for (var k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
  function fmt(v, d) { var s = v.toFixed(d); if (/^-0\.0+$/.test(s)) s = s.slice(1); return s.replace('-', '−'); }

  // ---------- follow one token
  var F = __FOLLOW__, mode = 'gpt', k = 0, timer = null;
  var svg = $('ft-svg');
  function build() {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var D = F[mode], rows = D.rows, gap = 6, rowH = 40, step = 74, top = 34;
    var edges = [];
    rows.forEach(function (r, ri) {
      var n = r.v.length, cw = Math.min(58, (1040 - (n - 1) * gap) / n), w = n * cw + (n - 1) * gap, x0 = 550 - w / 2, y = top + ri * step;
      edges.push([x0, x0 + w, y]);
      var g = el('g', { 'class': 'ft-row', id: 'ft-r' + ri, opacity: 0 }, svg);
      el('text', { x: 30, y: y - 8, 'class': 'svg-mono', 'font-size': 13.5, 'font-weight': 600 }, g).textContent = r.name;
      el('text', { x: 1070, y: y - 8, 'class': 'svg-soft', 'font-size': 13, 'text-anchor': 'end' }, g).textContent = r.sub;
      var mx = 0; rows.forEach(function (q) { q.v.forEach(function (v) { mx = Math.max(mx, Math.abs(v)); }); });
      r.v.forEach(function (v, i) {
        var x = x0 + i * (cw + gap);
        var c = el('rect', { x: x.toFixed(1), y: y, width: cw.toFixed(1), height: rowH, rx: 5, 'class': v > 0 ? 'c-sky' : (v < 0 ? 'c-peach' : 'c-cell') }, g);
        c.setAttribute('fill-opacity', (0.25 + 0.75 * Math.min(Math.abs(v) / 1.2, 1)).toFixed(2));
        el('title', {}, c).textContent = r.name + ', unit ' + (i + 1) + ': ' + fmt(v, 4);
        var t = el('text', { x: (x + cw / 2).toFixed(1), y: y + 25, 'class': 'svg-mono', 'font-size': 12.5, 'text-anchor': 'middle' }, g);
        t.textContent = fmt(v, 2);
        el('title', {}, t).textContent = r.name + ', unit ' + (i + 1) + ': ' + fmt(v, 4);
      });
    });
    // trapezoids for widening and narrowing
    svg.setAttribute('viewBox', '0 0 1100 ' + (top + (rows.length - 1) * step + rowH + 12));
    D.widen.concat(D.narrow).forEach(function (ri) {
      var a = edges[ri], b = edges[ri + 1];
      var p = el('polygon', { points: [a[0], a[2] + rowH + 3, a[1], a[2] + rowH + 3, b[1], b[2] - 22, b[0], b[2] - 22].join(' '), 'class': 'c-mint ft-row', 'fill-opacity': 0.35, 'stroke-opacity': 0.5, id: 'ft-t' + ri, opacity: 0 }, svg);
      svg.insertBefore(p, svg.firstChild);
    });
  }
  function show(n) {
    var D = F[mode]; k = n;
    for (var i = 0; i < D.rows.length; i++) {
      $('ft-r' + i).setAttribute('opacity', i <= n ? 1 : 0);
      var t = $('ft-t' + i); if (t) t.setAttribute('opacity', i + 1 <= n ? 1 : 0);
    }
    $('ft-cap').innerHTML = D.caps[n];
    $('ft-no').textContent = 'step ' + n + ' of ' + (D.rows.length - 1);
    $('ft-prev').disabled = n === 0; $('ft-next').disabled = n === D.rows.length - 1;
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; $('ft-play').textContent = 'Play'; } }
  function setMode(m) { stop(); mode = m; $('ft-gpt').className = m === 'gpt' ? 'on' : ''; $('ft-llama').className = m === 'llama' ? 'on' : ''; build(); show(0); }
  $('ft-gpt').onclick = function () { setMode('gpt'); };
  $('ft-llama').onclick = function () { setMode('llama'); };
  $('ft-next').onclick = function () { stop(); if (k < F[mode].rows.length - 1) show(k + 1); };
  $('ft-prev').onclick = function () { stop(); if (k > 0) show(k - 1); };
  $('ft-reset').onclick = function () { stop(); show(0); };
  $('ft-play').onclick = function () {
    if (timer) { stop(); return; }
    var last = F[mode].rows.length - 1;
    if (k === last) show(0);
    $('ft-play').textContent = 'Pause';
    timer = setInterval(function () { if (k < last) show(k + 1); if (k === last) stop(); }, reduce ? 3000 : 2200);
  };
  setMode('gpt');

  // ---------- activation explorer
  var A = __ACT__, G = __AX__, names = ['relu', 'gelu', 'tanh', 'silu'], labels = ['ReLU', 'GELU exact', 'GELU tanh', 'SiLU'];
  var asvg = $('ac-svg'), slider = $('ac-x');
  function px(v) { return G.x0 + (v - G.lo) / (G.hi - G.lo) * (G.x1 - G.x0); }
  function py(v) { return G.y1 - (v - G.ylo) / (G.yhi - G.ylo) * (G.y1 - G.y0); }
  function ipx(v) { return G.ix0 + (v - G.lo) / (G.hi - G.lo) * (G.ix1 - G.ix0); }
  function ipy(v) { return G.y1 - (v - G.ilo) / (G.ihi - G.ilo) * (G.y1 - G.y0); }
  var on = { relu: true, gelu: true, tanh: true, silu: true };
  function setX(i) {
    i = Math.max(0, Math.min(A.length - 1, i));
    var row = A[i], x = row[0];
    slider.value = x; $('ac-xv').textContent = fmt(x, 2);
    ['ac-cur'].forEach(function (id) { $(id).setAttribute('x1', px(x)); $(id).setAttribute('x2', px(x)); });
    $('ac-icur').setAttribute('x1', ipx(x)); $('ac-icur').setAttribute('x2', ipx(x));
    names.forEach(function (n, j) {
      var d = $('ac-d-' + n); d.setAttribute('cx', px(x)); d.setAttribute('cy', py(row[j + 1]));
      d.setAttribute('opacity', on[n] ? 1 : 0);
    });
    var diff = row[3] - row[2];
    $('ac-id').setAttribute('cx', ipx(x)); $('ac-id').setAttribute('cy', ipy(diff * 1000));
    var h = '<tr><th>x = ' + fmt(x, 2) + '</th>' + labels.map(function (l) { return '<th>' + l + '</th>'; }).join('') + '<th>tanh − exact</th></tr>';
    h += '<tr><td>f(x)</td>' + names.map(function (n, j) { return '<td>' + fmt(row[j + 1], 5) + '</td>'; }).join('') + '<td>' + fmt(diff, 6) + '</td></tr>';
    $('ac-tbl').innerHTML = h;
  }
  function idxOf(x) { return Math.round((x - G.lo) / 0.05); }
  slider.addEventListener('input', function () { setX(idxOf(+slider.value)); });
  function fromEvt(e, inset) {
    var pt = asvg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
    var p = pt.matrixTransform(asvg.getScreenCTM().inverse());
    var x = inset ? G.lo + (p.x - G.ix0) / (G.ix1 - G.ix0) * (G.hi - G.lo) : G.lo + (p.x - G.x0) / (G.x1 - G.x0) * (G.hi - G.lo);
    setX(idxOf(x));
  }
  $('ac-hit').addEventListener('pointermove', function (e) { fromEvt(e, false); });
  $('ac-hit').addEventListener('pointerdown', function (e) { fromEvt(e, false); });
  $('ac-hit2').addEventListener('pointermove', function (e) { fromEvt(e, true); });
  $('ac-hit2').addEventListener('pointerdown', function (e) { fromEvt(e, true); });
  document.querySelectorAll('[data-curve]').forEach(function (cb) {
    cb.addEventListener('change', function () {
      var n = cb.getAttribute('data-curve'); on[n] = cb.checked;
      $('ac-c-' + n).setAttribute('opacity', cb.checked ? 1 : 0);
      setX(idxOf(+slider.value));
    });
  });
  setX(idxOf(-1));
})();
"""

def build():
    js = (JS.replace("__FOLLOW__", json.dumps(follow_data(), ensure_ascii=False))
            .replace("__ACT__", json.dumps([[round(v, 7) for v in r] for r in act_table()]))
            .replace("__AX__", json.dumps(AX)))
    page = open("tools/notes/note16_body.html").read()
    page = (page.replace("{{FIG_DETECT}}", fig_detect()).replace("{{FIG_FOLLOW}}", fig_follow())
                .replace("{{FIG_TWO}}", fig_two()).replace("{{FIG_ACT}}", fig_act())
                .replace("{{FIG_SHARE}}", fig_share()).replace("{{ACT_OUT}}", ACT_OUT)
                .replace("{{BUG_CODE}}", BUG_CODE).replace("{{BUG_OUT}}", BUG_OUT).replace("{{JS}}", js))
    assert "{{" not in page, "unfilled placeholder"
    import sys; sys.path.insert(0, "tools/notes")
    from highlight import highlight
    page = highlight(page)
    open("inference/16-feed-forward-gelu-swiglu.html", "w").write(page)
    print("toy y:", [round(v, 4) for v in Y_], "swiglu y:", [round(v, 4) for v in Y2])
    print("built inference/16-feed-forward-gelu-swiglu.html")

if __name__ == "__main__":
    build()

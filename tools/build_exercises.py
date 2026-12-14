"""Builds read-only web pages for the exercises: exercises.html (the list) and
exercise-NN.html (one per lesson), with highlighted code and line numbers.

The code is read from git's index (what is staged/committed), NOT from the file on
disk, so your own local solutions are never published. To publish a new exercise,
`git add` it first, then run this.

Usage (from the repo root): python3 tools/build_exercises.py
"""
import html, io, keyword, subprocess, token, tokenize

# (lesson number, title, notes page, section anchor of the exercise, what it needs)
EXERCISES = [
    (1, "A neural network from scratch", "lesson-01-neural-networks.html", "n13", "Plain Python, nothing to install"),
    (2, "Shapes, matrix multiplication and NumPy", "lesson-02-matrices-numpy.html", "m14", "NumPy (set up in Lesson 2 §10)"),
    (6, "Attention and the KV cache", "lesson-06-kv-cache.html", "b10", "Plain Python, nothing to install"),
]

CSS_V = "10"

STYLE = """
  .ex-meta { display: flex; flex-wrap: wrap; gap: 8px 22px; font-size: 15px; color: var(--ink-soft); margin: 14px 0 0; }
  .ex-meta b { color: var(--ink); font-weight: 600; }
  .ex-legend { font-size: 14px; color: var(--ink-soft); margin: 10px 0 0; }
  .ex-legend .sw { display: inline-block; width: 12px; height: 12px; border-left: 3px solid var(--amber); background: var(--amber-soft); vertical-align: -1px; margin-right: 6px; }
  .codefile { background: var(--code-bg); color: #e6edf3; border: 1px solid var(--line); border-radius: var(--radius); padding: 12px 0; margin: 14px 0 22px; font: 14px/1.6 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .codefile .row { display: grid; grid-template-columns: 52px 1fr; }
  .codefile .ln { color: #6e7681; text-align: right; padding-right: 16px; user-select: none; -webkit-user-select: none; }
  .codefile .lc { white-space: pre-wrap; overflow-wrap: anywhere; padding-right: 20px; padding-left: 2.2em; text-indent: -2.2em; }
  .codefile .row.todo { background: rgba(245, 158, 11, 0.13); box-shadow: inset 3px 0 0 #f59e0b; }
  .codefile .c { color: #8b949e; font-style: italic; }
  .codefile .s { color: #a5d6ff; }
  .codefile .kw { color: #ff7b72; }
  .codefile .n { color: #79c0ff; }
  .codefile .fn { color: #d2a8ff; }
  .codefile .bi { color: #ffa657; }
  .codefile .todo-word { color: #fbbf24; font-weight: 600; font-style: normal; }
  .ex-list { display: grid; gap: 14px; margin: 24px 0 0; }
  .ex-card { border: 1px solid var(--line); border-radius: var(--radius); background: var(--paper); padding: 18px 22px; display: grid; grid-template-columns: 1fr auto; gap: 6px 24px; align-items: center; }
  .ex-card h3 { margin: 0; font-size: 19px; }
  .ex-card p { margin: 0; color: var(--ink-soft); font-size: 15px; }
  .ex-card .go { grid-row: 1 / span 2; grid-column: 2; white-space: nowrap; font-weight: 600; }
  @media (max-width: 700px) { .ex-card { grid-template-columns: 1fr; } .ex-card .go { grid-row: auto; grid-column: 1; } }
  @media print {
    .codefile { background: #f6f8fa !important; color: #1f2328 !important; font-size: 8.5pt; padding: 6pt 0; break-inside: avoid; }
    .codefile .ln { color: #8c959f; }
    .codefile .c { color: #6e7781; } .codefile .s { color: #0a3069; } .codefile .kw { color: #cf222e; }
    .codefile .n { color: #0550ae; } .codefile .fn { color: #8250df; } .codefile .bi { color: #953800; }
    .codefile .row.todo { background: #fff8c5 !important; box-shadow: inset 3px 0 0 #d97706; }
    .codefile .todo-word { color: #9a6700; }
    h2 { break-after: avoid; }
  }
"""

BUILTINS = {"print", "len", "range", "zip", "sum", "abs", "min", "max", "list", "tuple", "isinstance",
            "enumerate", "round", "float", "int", "str", "bool", "type", "sorted", "map", "any", "all"}


def git_text(path):
    return subprocess.run(["git", "show", ":" + path], capture_output=True, text=True, check=True).stdout


def highlight(src):
    """Return a list of HTML strings, one per source line."""
    lines = src.split("\n")
    cls = [[None] * len(l) for l in lines]
    prev = None
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            kind = None
            if tok.type == token.COMMENT:
                kind = "c"
            elif tok.type == token.STRING:
                kind = "s"
            elif tok.type == token.NUMBER:
                kind = "n"
            elif tok.type == token.NAME:
                if keyword.iskeyword(tok.string):
                    kind = "kw"
                elif prev is not None and prev.type == token.NAME and prev.string == "def":
                    kind = "fn"
                elif tok.string in BUILTINS:
                    kind = "bi"
            if tok.type not in (token.NL, token.NEWLINE, token.INDENT, token.DEDENT, token.COMMENT):
                prev = tok
            if kind:
                (r0, c0), (r1, c1) = tok.start, tok.end
                for r in range(r0, r1 + 1):
                    a = c0 if r == r0 else 0
                    b = c1 if r == r1 else len(lines[r - 1])
                    for c in range(a, b):
                        cls[r - 1][c] = kind
    except tokenize.TokenError:
        pass
    out = []
    for line, cl in zip(lines, cls):
        parts, i = [], 0
        while i < len(line):
            j = i
            while j < len(line) and cl[j] == cl[i]:
                j += 1
            text = html.escape(line[i:j])
            if cl[i] == "c":
                text = text.replace("TODO", '<span class="todo-word">TODO</span>')
            parts.append(f'<span class="{cl[i]}">{text}</span>' if cl[i] else text)
            i = j
        out.append("".join(parts))
    return out


def split_sections(lines):
    """Split the file at its '# PART N:' and '# Checks' banners.
    Returns [(heading, [(line_no, raw_line), ...]), ...]; banner lines are dropped."""
    is_rule = lambda l: l.startswith("# ----") or l.startswith("# ====")
    sections, cur, heading = [], [], "Setup"
    i = 0
    while i < len(lines):
        l = lines[i]
        if is_rule(l) and i + 2 < len(lines) and is_rule(lines[i + 2]) and lines[i + 1].startswith("# "):
            sections.append((heading, cur))
            title = lines[i + 1][2:].strip()
            heading = "Checks (you don't edit these)" if title.lower().startswith("checks") else title.replace("PART", "Part", 1)
            cur = []
            i += 3
            continue
        cur.append((i + 1, l))
        i += 1
    sections.append((heading, cur))
    return sections


def chunks(rows):
    """Cut a section into blocks at runs of 2+ blank lines (between functions),
    so the PDF can break pages between blocks but never inside one."""
    out, cur, blanks = [], [], 0
    for n, l in rows:
        if not l.strip():
            blanks += 1
            cur.append((n, l))
            continue
        if blanks >= 2 and any(x.strip() for _, x in cur):
            out.append(cur)
            cur = []
        blanks = 0
        cur.append((n, l))
    out.append(cur)
    trimmed = []
    for c in out:
        while c and not c[0][1].strip():
            c = c[1:]
        while c and not c[-1][1].strip():
            c = c[:-1]
        if c:
            trimmed.append(c)
    return trimmed


def nav(active):
    items = [("plan-week-01.html", "Week 1 plan"), ("glossary.html", "Glossary"), ("exercises.html", "Exercises")]
    links = "\n".join(f'  <a href="{h}">{"<b>" + t + "</b>" if active == h else t}</a>' for h, t in items)
    return f'<nav class="topnav">\n  <a class="brand" href="index.html">Inference School</a>\n  <span class="spacer"></span>\n{links}\n</nav>'


def page(title, active, body, home=False):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{html.escape(title)} · Inference School</title>
<link rel="stylesheet" href="assets/style.css?v={CSS_V}">
<script src="assets/theme.js?v={CSS_V}"></script>
<style>{STYLE}</style>
</head>
<body{' class="home"' if home else ''}>
{nav(active)}
<div class="wrap">
{body}
</div>
<script src="assets/common.js?v={CSS_V}"></script>
</body>
</html>
"""


def build_one(num, title, notes, anchor, needs):
    rel = f"exercises/lesson{num:02d}/lesson{num:02d}.py"
    src = git_text(rel)
    hl = highlight(src)
    raw = src.split("\n")
    todos = sum(1 for l in raw if "# TODO" in l)
    blocks = []
    for heading, rows in split_sections(raw):
        cs = chunks(rows)
        if not cs:
            continue
        blocks.append(f"  <h2>{html.escape(heading)}</h2>")
        for c in cs:
            rows_html = []
            for n, l in c:
                todo = " todo" if "TODO" in l and "#" in l else ""
                rows_html.append(f'<div class="row{todo}"><span class="ln">{n}</span><span class="lc">{hl[n - 1] or " "}</span></div>')
            blocks.append('  <div class="codefile">' + "".join(rows_html) + "</div>")
    body = f"""  <header class="hero">
    <span class="tag">Exercise · Lesson {num} · read-only view</span>
    <h1>Lesson {num} exercise: {html.escape(title)}</h1>
    <p>The exercise file exactly as you get it, with the <code>TODO</code>s still empty. This page is for reading on any device. To actually do it, open <code>{rel}</code> on your Mac, fill in the TODOs and run it.</p>
    <div class="ex-meta">
      <span><b>Needs:</b> {html.escape(needs)}</span>
      <span><b>TODOs:</b> {todos}</span>
      <span><b>Notes:</b> <a href="{notes}#{anchor}">Lesson {num}, exercise section</a></span>
      <span><b>File:</b> <a href="{rel}" download>download lesson{num:02d}.py</a></span>
    </div>
    <p class="ex-legend"><span class="sw"></span>Highlighted lines are the TODOs you fill in. Line numbers match the file, so "line 40" means the same thing here and on your Mac.</p>
  </header>
{chr(10).join(blocks)}
  <p class="small no-print" style="margin-top:32px"><a href="exercises.html">← All exercises</a> · <a href="{notes}">Back to the Lesson {num} notes</a></p>"""
    with open(f"exercise-{num:02d}.html", "w") as f:
        f.write(page(f"Lesson {num} exercise", "exercises.html", body))


def build_index():
    cards = []
    for num, title, notes, anchor, needs in EXERCISES:
        cards.append(f"""    <div class="ex-card">
      <h3>Lesson {num} · {html.escape(title)}</h3>
      <p>{html.escape(needs)} · <a href="{notes}">notes</a></p>
      <a class="go" href="exercise-{num:02d}.html">View exercise →</a>
    </div>""")
    body = f"""  <header class="hero">
    <span class="tag">Reference · one exercise per lesson that has code</span>
    <h1>Exercises</h1>
    <p>Read any exercise here, on any device. To do one, open its file in <code>exercises/</code> on your Mac, fill in the TODOs, run it, then tell Claude <strong>"check lesson N"</strong>.</p>
  </header>
  <div class="ex-list">
{chr(10).join(cards)}
  </div>"""
    with open("exercises.html", "w") as f:
        f.write(page("Exercises", "exercises.html", body, home=True))


if __name__ == "__main__":
    for ex in EXERCISES:
        build_one(*ex)
    build_index()
    print(f"Built exercises.html and {len(EXERCISES)} exercise pages.")

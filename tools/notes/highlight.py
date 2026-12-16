"""Build-time syntax colouring for code blocks in topic notes.

Every noteNN.py calls highlight(PAGE) just before writing the page. Python code in
<pre class="code"> and <div class="codeblk"> gets token spans (k, s, n, f, cm).
Text already inside a span (comments, printed output, errors) is left alone, and
blocks that are not Python (class "out", or chat templates with class "sp") are skipped.
"""
import html
import keyword
import re

TOKEN = re.compile(r"""
  (?P<cm>\#[^\n]*)
| (?P<s>[rbfRBF]{0,2}(?:'(?:\\.|[^'\\\n])*'|"(?:\\.|[^"\\\n])*"))
| (?P<id>[A-Za-z_]\w*)
| (?P<n>(?:\d[\d_]*\.?\d*|\.\d+)(?:[eE][+-]?\d+)?j?)
| (?P<other>.)
""", re.S | re.X)

CONSTS = {"True", "False", "None"}
KEYWORDS = set(keyword.kwlist) - CONSTS


def _span(cls, text):
    return f'<span class="{cls}">{html.escape(text, quote=False)}</span>'


def _colour(text):
    out = []
    for m in TOKEN.finditer(text):
        kind, tok = m.lastgroup, m.group()
        if kind == "id":
            rest = text[m.end():].lstrip(" ")
            prev = text[:m.start()].rstrip(" ")
            if tok in KEYWORDS:
                out.append(_span("k", tok))
            elif tok in CONSTS:
                out.append(_span("n", tok))
            elif rest.startswith("(") or prev.endswith(("def", "class")):
                out.append(_span("f", tok))
            else:
                out.append(html.escape(tok, quote=False))
        elif kind in ("cm", "s", "n"):
            out.append(_span(kind, tok))
        else:
            out.append(html.escape(tok, quote=False))
    return "".join(out)


def _block(inner):
    parts = re.split(r"(</?[A-Za-z][^>]*>)", inner)  # only real tags; a stray "<-" stays text
    depth, out = 0, []
    for p in parts:
        if re.match(r"</?[A-Za-z]", p):
            if re.match(r"<span\b", p):
                depth += 1
            elif p.startswith("</span"):
                depth -= 1
            out.append(p)
        elif depth == 0 and p:
            out.append(_colour(html.unescape(p)))
        else:
            out.append(p)
    return "".join(out)


BLOCK = re.compile(r'(<(pre|div) class="(code[^"]*|codeblk)"[^>]*>)(.*?)(</\2>)', re.S)


def highlight(page):
    def sub(m):
        cls, inner = m.group(3), m.group(4)
        if "out" in cls.split() or 'class="sp"' in inner or "hl-done" in cls:
            return m.group(0)
        return m.group(1) + _block(inner) + m.group(5)
    return BLOCK.sub(sub, page)

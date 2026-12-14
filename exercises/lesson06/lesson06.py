"""
Lesson 6 exercise: Attention + KV cache
============================================================
Plain Python only, no installs. Run with:

    python3 lesson06.py

Fill in every TODO. The checks at the bottom print PASS, FAIL or TODO for each part.
When you're done, tell Claude: "check lesson 6".
(Don't look things up for Part 1. Use your notes and think!)
"""

import math


# ---------------------------------------------------------------------------
# PART 1: Attention for ONE query, with plain Python lists
# ---------------------------------------------------------------------------
# Same numbers as section 7 of the notes ("the cat sat").
K = [[1, 0], [0, 1], [1, 1]]
V = [[1, 0], [0, 2], [3, 3]]


def dot(a, b):
    """Dot product of two equal-length lists. dot([1,2],[3,4]) == 11"""
    # TODO 1a
    raise NotImplementedError


def softmax(scores):
    """Turn a list of numbers into probabilities that sum to 1.
    Tip: subtract max(scores) from every score first (numerical safety)."""
    # TODO 1b
    raise NotImplementedError


def attend(q, K, V):
    """Scaled dot-product attention for ONE query vector q.
    1) score each key: dot(q, k) / sqrt(d_k)
    2) softmax the scores -> weights
    3) output = sum over i of weights[i] * V[i]   (a list, same length as a V row)
    Return (weights, output)."""
    # TODO 1c
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 2: How much work does generation take?
# ---------------------------------------------------------------------------
# A "token computation" = pushing ONE token through the model once.
# Prompt has P tokens, and we want T new tokens.

def naive_token_passes(P, T):
    """No cache: every step re-feeds the WHOLE sequence so far.
    Step 1 feeds P tokens, step 2 feeds P+1, ... for T steps."""
    # TODO 2a
    raise NotImplementedError


def cached_token_passes(P, T):
    """With a KV cache: prefill feeds the P prompt tokens once (that gives
    new token #1), then each remaining new token costs exactly 1."""
    # TODO 2b
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 3: KV cache size
# ---------------------------------------------------------------------------
GiB = 1024 ** 3


def kv_bytes_per_token(n_layers, n_kv_heads, head_dim, bytes_per_num):
    # TODO 3a: use the formula from section 7 of the notes
    raise NotImplementedError


def max_users(gpu_gib, weights_gib, n_layers, n_kv_heads, head_dim, bytes_per_num, context_len):
    """How many users, each with `context_len` tokens of KV cache, fit in the
    memory left over after loading the weights? Return a whole number (round down)."""
    # TODO 3b
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 4: Explain it like an interview (no code)
# ---------------------------------------------------------------------------
# In 3-5 sentences, YOUR OWN WORDS: what are prefill and decode, which one is
# compute-bound vs memory-bound, and which metric (TTFT / TPOT) each controls?
MY_EXPLANATION = """
TODO 4: write here
"""


# ===========================================================================
# Checks: don't edit below this line
# ===========================================================================
def _check(name, fn):
    try:
        ok = fn()
        print(("PASS  " if ok else "FAIL  ") + name)
        return bool(ok)
    except NotImplementedError:
        print("TODO  " + name)
    except Exception as e:  # noqa: BLE001
        print(f"FAIL  {name}  (crashed: {type(e).__name__}: {e})")
    return False


def _close(a, b, tol=1e-2):
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    return abs(a - b) < tol


if __name__ == "__main__":
    print("\n— Part 1: attention —")
    _check("dot([1,2],[3,4]) == 11", lambda: dot([1, 2], [3, 4]) == 11)
    _check("softmax sums to 1 and is safe for big numbers",
           lambda: _close(sum(softmax([1000, 1001, 1002])), 1.0) and _close(softmax([0, 0]), [0.5, 0.5]))
    _check('"sat" (q=[1,1]) → weights ≈ [0.25,0.25,0.50], output ≈ [1.76,2.01]',
           lambda: _close(attend([1, 1], K, V)[0], [0.248, 0.248, 0.503]) and _close(attend([1, 1], K, V)[1], [1.759, 2.007]))
    _check('"the" (q=[1,0]) → output ≈ [1.60,1.60]', lambda: _close(attend([1, 0], K, V)[1], [1.604, 1.599]))

    print("\n— Part 2: counting work —")
    _check("naive(P=4, T=3) == 4+5+6 == 15", lambda: naive_token_passes(4, 3) == 15)
    _check("cached(P=4, T=3) == 4+1+1 == 6", lambda: cached_token_passes(4, 3) == 6)
    if _check("P=1000, T=1000: naive is >200× more work",
              lambda: naive_token_passes(1000, 1000) / cached_token_passes(1000, 1000) > 200):
        n, c = naive_token_passes(1000, 1000), cached_token_passes(1000, 1000)
        print(f"   naive = {n:,}  vs  cached = {c:,}  → {n / c:.0f}× less work with the cache")

    print("\n— Part 3: KV cache size —")
    _check("Llama-3-8B: 131,072 bytes per token", lambda: kv_bytes_per_token(32, 8, 128, 2) == 131072)
    if _check("80 GiB GPU, 16 GiB weights, 8192-token users → 64 users",
              lambda: max_users(80, 16, 32, 8, 128, 2, 8192) == 64):
        print(f"   Same GPU with MHA (32 KV heads): {max_users(80, 16, 32, 32, 128, 2, 8192)} users. That's why GQA exists!")

    print("\n— Part 4: explanation —")
    def _explained():
        if "TODO" in MY_EXPLANATION:
            raise NotImplementedError
        return len(MY_EXPLANATION.strip()) > 120
    _check("Wrote an explanation (Claude will review the content)", _explained)
    print()

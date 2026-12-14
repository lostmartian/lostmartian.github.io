"""
Lesson 2 exercise: shapes, matrix multiplication and NumPy
============================================================
Needs NumPy. Set up once (notes section 10), then run:

    cd ~/Desktop/client_projects/notes/inference
    source .venv/bin/activate
    cd exercises/lesson02
    python lesson02.py

Fill in every TODO. The checks at the bottom print a pass or fail line for each part.
When you're done, tell Claude: "check lesson 2".
Parts 1-3 are plain Python on purpose: writing the rules yourself is what makes them stick.
"""

import time
import random

import numpy as np


# ---------------------------------------------------------------------------
# PART 1: The shape rule (notes section 5). Plain Python, no NumPy.
# ---------------------------------------------------------------------------
def matmul_shape(a, b):
    """a and b are 2-D shapes, as tuples like (2, 3) and (3, 4).
    Return the shape of A @ B as a tuple, or None if it's impossible.
    Example: matmul_shape((2, 3), (3, 4)) -> (2, 4);  matmul_shape((2, 3), (2, 3)) -> None"""
    # TODO 1
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 2: Counting the work (notes section 5)
# ---------------------------------------------------------------------------
def matmul_flops(m, k, n):
    """FLOPs for an (m x k) @ (k x n) matrix multiplication: one multiply and one add per pair."""
    # TODO 2a
    raise NotImplementedError


def gpt2_ffn():
    """GPT-2 small's feed-forward block: 768 -> 3072 -> 768, each layer with biases.
    Return a tuple (params, flops_per_token):
      params          = all weights and biases in both layers
      flops_per_token = matmul FLOPs for ONE token going through both layers (ignore the biases here)
    Use matmul_flops."""
    # TODO 2b
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 3: Broadcasting, written by hand (notes section 8). Plain Python.
# ---------------------------------------------------------------------------
def broadcast_shape(a, b):
    """a and b are shapes of any length, as tuples. Return the shape of A + B under
    NumPy's broadcasting rule, or None if it's an error.
      1. Line the shapes up from the RIGHT (pad the shorter one with 1s on the left).
      2. Each pair must be equal, or one of them must be 1.
    Examples: (2, 2) + (2,) -> (2, 2);  (4, 3) + (4, 1) -> (4, 3);  (4, 3) + (4,) -> None"""
    # TODO 3
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 4: Lesson 1's network, in NumPy, for a whole batch (notes section 14)
# ---------------------------------------------------------------------------
W1 = np.array([[0.5, -1.0], [0.2, 0.3], [-0.1, 0.4]])   # (3, 2)
b1 = np.array([0.1, -0.2])                               # (2,)
W2 = np.array([[2.0], [1.0]])                             # (2, 1)
b2 = np.array([-1.0])                                     # (1,)


def relu(Z):
    """ReLU on a whole array at once. One line, no loops. Hint: np.maximum."""
    # TODO 4a
    raise NotImplementedError


def forward(X):
    """X has shape (B, 3): a batch of B inputs. Return shape (B, 1).
    Layer 1: relu(X @ W1 + b1). Layer 2: H @ W2 + b2 (no activation). No loops."""
    # TODO 4b
    raise NotImplementedError


def ffn_output_shape():
    """Make a zero array of shape (4, 10, 768) (4 requests, 10 tokens each) and a zero
    weight matrix of shape (768, 3072). Multiply them with @ and return the result's .shape.
    Before you run it, write down what you expect!"""
    # TODO 4c
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 5: Axes and rearranging (notes sections 12 and 13). NumPy, no loops.
# ---------------------------------------------------------------------------
def row_shares(M):
    """Divide each row of M by its own total, so every row adds up to 1.
    M has shape (rows, cols); return the same shape. Hint: keepdims (section 12).
    Make sure it's right for a SQUARE matrix too: that's where the silent bug hides."""
    # TODO 5a
    raise NotImplementedError


def next_tokens(logits):
    """logits has shape (batch, vocab): one score per word, for each request.
    Return the ID of the highest-scoring word for each request, shape (batch,)."""
    # TODO 5b
    raise NotImplementedError


def split_heads(X, n_heads):
    """X has shape (B, T, D). Cut each token's D numbers into n_heads groups and move
    the heads axis in front of the tokens axis. Return shape (B, n_heads, T, D // n_heads).
    Hint: reshape, then transpose (section 13)."""
    # TODO 5c
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 6: Speed race (notes section 15)
# ---------------------------------------------------------------------------
def python_matmul(A, B):
    """A and B are lists of lists (A is m x k, B is k x n). Return A @ B as a list of
    lists, using only Python loops. Three nested loops: rows of A, columns of B, then k."""
    # TODO 6
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 7: Explain it like an interview (no code)
# ---------------------------------------------------------------------------
# In 3-5 sentences, YOUR OWN WORDS, using shapes: what happens to the shapes in
# X @ W when you serve 64 users instead of 1, and why does that make each user cheaper?
MY_EXPLANATION = """
TODO 7: write here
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


def _np_broadcast(a, b):
    try:
        return tuple(np.broadcast_shapes(a, b))
    except ValueError:
        return None


if __name__ == "__main__":
    print("\n-- Part 1: shape rule --")
    _check("(2,3) @ (3,2) -> (2,2)", lambda: matmul_shape((2, 3), (3, 2)) == (2, 2))
    _check("(64,768) @ (768,3072) -> (64,3072)", lambda: matmul_shape((64, 768), (768, 3072)) == (64, 3072))
    _check("(2,3) @ (2,3) -> None (impossible)", lambda: matmul_shape((2, 3), (2, 3)) is None)
    _check("(4,8) @ (8,4) -> (4,4)  (Q times K-transpose)", lambda: matmul_shape((4, 8), (8, 4)) == (4, 4))

    print("\n-- Part 2: FLOPs --")
    _check("matmul_flops(1, 768, 3072) == 4,718,592", lambda: matmul_flops(1, 768, 3072) == 4718592)
    _check("matmul_flops(1, 4096, 4096) == 33,554,432", lambda: matmul_flops(1, 4096, 4096) == 33554432)
    if _check("gpt2_ffn() == (4,722,432 params, 9,437,184 FLOPs per token)", lambda: gpt2_ffn() == (4722432, 9437184)):
        p, f = gpt2_ffn()
        print(f"   {f / p:.2f} FLOPs per parameter per token: the '2 x P' rule of thumb.")

    print("\n-- Part 3: broadcasting --")
    cases = [((2, 2), (2,)), ((4, 3), (4, 1)), ((4, 3), (4,)), ((64, 3072), (3072,)),
             ((8, 1, 5), (3, 1)), ((2, 3), (3, 2)), ((5,), (1,)), ((1, 4), (3, 1))]
    _check("(2,2) + (2,) -> (2,2)", lambda: broadcast_shape((2, 2), (2,)) == (2, 2))
    _check("(4,3) + (4,) -> None", lambda: broadcast_shape((4, 3), (4,)) is None)
    _check("matches NumPy on 8 tricky cases", lambda: all(broadcast_shape(a, b) == _np_broadcast(a, b) for a, b in cases))

    print("\n-- Part 4: NumPy network --")
    _check("relu works on a whole array", lambda: np.array_equal(relu(np.array([[-2.0, 3.0], [0.5, -0.1]])), np.array([[0.0, 3.0], [0.5, 0.0]])))
    _check("forward([[1,2,3]]) == [[1.0]]  (same as Lesson 1)", lambda: np.allclose(forward(np.array([[1.0, 2.0, 3.0]])), [[1.0]]))
    _check("forward on a batch of 2 == [[1.0], [2.6]]  (section 14)", lambda: np.allclose(forward(np.array([[1.0, 2.0, 3.0], [3.0, 1.0, 0.0]])), [[1.0], [2.6]]))
    _check("forward keeps the batch: 5 inputs -> shape (5, 1)", lambda: forward(np.random.randn(5, 3)).shape == (5, 1))
    _check("(4,10,768) @ (768,3072) shape", lambda: tuple(ffn_output_shape()) == (4, 10, 3072))

    print("\n-- Part 5: axes and rearranging --")
    _S = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    _check("row_shares: every row adds up to 1", lambda: np.allclose(row_shares(np.array([[3.0, 1, 4, 1], [5, 9, 2, 6], [5, 3, 5, 8]])).sum(axis=1), 1))
    _check("row_shares on a square matrix: first row == [1/6, 2/6, 3/6]", lambda: np.allclose(row_shares(_S)[0], [1 / 6, 2 / 6, 3 / 6]))
    _check("next_tokens picks [3, 1, 4] for the notes' logits", lambda: np.array_equal(next_tokens(np.array([[2.0, 0.1, -1.0, 3.5, 0.0], [0.3, 4.2, 1.1, 0.0, -2.0], [1.0, 1.0, 0.5, 0.2, 2.5]])), [3, 1, 4]))
    _X = np.random.randn(2, 5, 768)
    _check("split_heads: (2, 5, 768) with 12 heads -> (2, 12, 5, 64)", lambda: split_heads(_X, 12).shape == (2, 12, 5, 64))
    _check("split_heads puts the right numbers in each head", lambda: np.array_equal(split_heads(_X, 12)[1, 3, 4], _X[1, 4, 3 * 64:4 * 64]))

    print("\n-- Part 6: speed race --")

    def _race():
        n = 150
        A = [[random.random() for _ in range(n)] for _ in range(n)]
        B = [[random.random() for _ in range(n)] for _ in range(n)]
        t = time.perf_counter()
        C = python_matmul(A, B)
        tp = time.perf_counter() - t
        a, b = np.array(A), np.array(B)
        t = time.perf_counter()
        for _ in range(20):
            c = a @ b
        tn = (time.perf_counter() - t) / 20
        ok = np.allclose(np.array(C), c)
        if ok:
            print(f"   {n}x{n} matmul: Python {tp * 1000:.0f} ms, NumPy {tn * 1000:.3f} ms -> about {tp / tn:,.0f}x faster")
        return ok
    _check("python_matmul gives the same answer as NumPy", lambda: np.allclose(np.array(python_matmul([[1, 2, 3], [3, 1, 0]], W1.tolist())), [[0.6, 0.8], [1.7, -2.7]]))
    _check("speed race (same answers, then timing)", _race)

    print("\n-- Part 7: explanation --")

    def _explained():
        if "TODO" in MY_EXPLANATION:
            raise NotImplementedError
        return len(MY_EXPLANATION.strip()) > 120
    _check("Wrote an explanation (Claude will review the content)", _explained)
    print()

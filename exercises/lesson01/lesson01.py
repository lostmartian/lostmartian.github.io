"""
Lesson 1 exercise: a neural network from scratch, in plain Python
============================================================
Nothing to install. Run with:

    python3 lesson01.py

Fill in every TODO. The checks at the bottom print a pass or fail line for each part.
When you're done, tell Claude: "check lesson 1".
Use only plain Python (lists, loops, math). No NumPy yet: Lesson 2 (tonight) is NumPy,
and writing the loops yourself once is what makes Lesson 2 click.
"""

import math


# ---------------------------------------------------------------------------
# PART 1: One neuron (notes section 2)
# ---------------------------------------------------------------------------
def sigmoid(z):
    """Squash any number into 0..1:  1 / (1 + e^(-z))"""
    # TODO 1a
    raise NotImplementedError


def relu(z):
    """Negative -> 0, positive stays the same."""
    # TODO 1b
    raise NotImplementedError


def neuron(x, w, b, activation):
    """x and w are lists of the same length, b is a number.
    Return activation(w[0]*x[0] + w[1]*x[1] + ... + b)."""
    # TODO 1c
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 2: A layer = vector x matrix (notes section 4)
# ---------------------------------------------------------------------------
def vec_mat(x, W):
    """x is a list of n numbers. W is a list of n rows, each a list of m numbers
    (so W has one COLUMN per neuron). Return a list of m numbers, where
    result[j] = x[0]*W[0][j] + x[1]*W[1][j] + ... + x[n-1]*W[n-1][j]."""
    # TODO 2a: two nested loops
    raise NotImplementedError


def layer(x, W, b, activation):
    """y = activation(x W + b), applied to every output number. Return a list."""
    # TODO 2b: use vec_mat
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 3: Forward pass through two layers (notes section 5)
# ---------------------------------------------------------------------------
W1 = [[0.5, -1.0], [0.2, 0.3], [-0.1, 0.4]]   # 3 inputs -> 2 neurons
b1 = [0.1, -0.2]
W2 = [[2.0], [1.0]]                            # 2 inputs -> 1 output
b2 = [-1.0]


def forward(x):
    """Layer 1 with ReLU, then layer 2 with NO activation (use identity: lambda z: z).
    Return the final list (it has 1 number)."""
    # TODO 3
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 4: Sizes (notes section 6)
# ---------------------------------------------------------------------------
def count_params(sizes):
    """sizes like [3, 4, 4, 2] means 3 inputs -> 4 -> 4 -> 2 outputs.
    Each layer has (inputs x outputs) weights + (outputs) biases. Return the total."""
    # TODO 4a
    raise NotImplementedError


def weight_memory_gb(n_params, bytes_per_param=2):
    """Memory to hold the weights, in GB (use 1 GB = 1e9 bytes)."""
    # TODO 4b
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 5: Gradient descent (notes section 9)
# ---------------------------------------------------------------------------
def gradient_descent(w, x, target, lr, steps):
    """Model: prediction = w * x. Loss = (prediction - target)^2.
    Gradient of the loss with respect to w = 2 * (prediction - target) * x.
    Repeat `steps` times: w = w - lr * gradient. Return the final w."""
    # TODO 5
    raise NotImplementedError


# ---------------------------------------------------------------------------
# PART 6: Explain it like an interview (no code)
# ---------------------------------------------------------------------------
# In 3-5 sentences, YOUR OWN WORDS: what is the difference between training and
# inference? What runs in each, and why does inference need less memory per parameter?
MY_EXPLANATION = """
TODO 6: write here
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


def _close(a, b, tol=1e-3):
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    return abs(a - b) < tol


if __name__ == "__main__":
    print("\n-- Part 1: neuron --")
    _check("sigmoid(0) == 0.5 and sigmoid(1.6) ~ 0.832", lambda: _close(sigmoid(0), 0.5) and _close(sigmoid(1.6), 0.8320))
    _check("relu(-2) == 0 and relu(3) == 3", lambda: relu(-2) == 0 and relu(3) == 3)
    _check("movie neuron from the notes gives ~0.832",
           lambda: _close(neuron([0.9, 0.4, 0.8], [2.0, -1.0, 1.5], -1.0, sigmoid), 0.8320))

    print("\n-- Part 2: layer --")
    _check("vec_mat([1,2,3], W1) == [0.6, 0.8]", lambda: _close(vec_mat([1, 2, 3], W1), [0.6, 0.8]))
    _check("layer([1,2,3], W1, b1, relu) == [0.7, 0.6]  (section 4)", lambda: _close(layer([1, 2, 3], W1, b1, relu), [0.7, 0.6]))
    _check("ReLU really zeroes negatives in a layer",
           lambda: _close(layer([1], [[-1.0, 1.0]], [0.0, 0.0], relu), [0.0, 1.0]))

    print("\n-- Part 3: forward pass --")
    _check("forward([1,2,3]) == [1.0]", lambda: _close(forward([1, 2, 3]), [1.0]))

    print("\n-- Part 4: sizes --")
    _check("count_params([3,4,4,2]) == 46  (section 6)", lambda: count_params([3, 4, 4, 2]) == 46)
    _check("count_params([512, 2048]) == 1,050,624", lambda: count_params([512, 2048]) == 1050624)
    if _check("8B params at 2 bytes == 16 GB", lambda: _close(weight_memory_gb(8e9), 16.0)):
        print(f"   70B model: {weight_memory_gb(70e9):.0f} GB of weights. More than one 80 GB GPU!")

    print("\n-- Part 5: gradient descent --")
    _check("1 step from w=1 (x=2, target=6, lr=0.05) gives w = 1.8", lambda: _close(gradient_descent(1.0, 2, 6, 0.05, 1), 1.8))
    if _check("50 steps get w to ~3", lambda: _close(gradient_descent(1.0, 2, 6, 0.05, 50), 3.0)):
        print(f"   lr=0.30 for 20 steps instead: w = {gradient_descent(1.0, 2, 6, 0.30, 20):.1f}  (diverged!)")

    print("\n-- Part 6: explanation --")

    def _explained():
        if "TODO" in MY_EXPLANATION:
            raise NotImplementedError
        return len(MY_EXPLANATION.strip()) > 120
    _check("Wrote an explanation (Claude will review the content)", _explained)
    print()

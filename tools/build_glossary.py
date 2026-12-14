"""Builds glossary.html from a term list. Terms are sorted alphabetically.
Usage (from the repo root): python3 tools/build_glossary.py glossary.html"""
import html, sys

D1 = "lesson-01-neural-networks.html"
D2 = "lesson-02-matrices-numpy.html"
D5 = "lesson-05-attention.html"
D6 = "lesson-06-kv-cache.html"

# (term, definition, [(link text, href)])
TERMS = [
    ("Activation function", "A simple bend applied to each neuron's output, such as ReLU (negatives become 0) or sigmoid (squash to 0–1). Without it, stacked layers collapse into one straight-line function.", [("Lesson 1 §3", D1 + "#n3")]),
    ("Attention", "A way for each word to look at every other word and pull in information from the relevant ones, using a weighted average. The core idea of the Transformer.", [("Lesson 5 §5–6", D5 + "#s5")]),
    ("Autoregressive", "Generating one piece at a time and feeding each new piece back in as input for the next. LLMs write text this way, one token at a time.", [("Lesson 6 §2", D6 + "#b2")]),
    ("Backpropagation", "The efficient way to compute every parameter's gradient: after the forward pass and the loss, walk backwards through the layers with the chain rule.", [("Lesson 1 §10", D1 + "#n10")]),
    ("Batch", "Several inputs processed together in one forward pass, sharing the same weights. The weights are read once for the whole batch, which makes each input cheaper.", [("Lesson 1 §7", D1 + "#n7"), ("Lesson 2 §6", D2 + "#m6")]),
    ("Bias", "An extra number added to a neuron's weighted sum, setting its starting point. A type of parameter.", [("Lesson 1 §2", D1 + "#n2")]),
    ("Causal mask", "A rule that stops each token from looking at tokens that come after it. Implemented by setting those attention scores to −∞ before softmax.", [("Lesson 5 §10", D5 + "#s10")]),
    ("Compute-bound", "Limited by how fast the chip can do math. Prefill is compute-bound.", [("Lesson 6 §6", D6 + "#b6")]),
    ("Cross-attention", "Attention where the questions (Q) come from one sequence and the keys and values (K, V) from another, e.g. the German decoder looking at the English encoder.", [("Lesson 5 §11", D5 + "#s11")]),
    ("Decode (phase)", "The second phase of generation: producing the answer one token at a time, reading all the weights and the KV cache at every step. Memory-bound.", [("Lesson 6 §6", D6 + "#b6")]),
    ("Decoder", "The part of a model that produces output, usually one piece at a time, from what it has been given so far. GPT-style LLMs are decoder-only. Taught properly in Lesson 3.", [("Lesson 5 §2", D5 + "#s2"), ("Lesson 5 §11", D5 + "#s11")]),
    ("Embedding", "A list of numbers (a vector) that represents a token. Looked up from a big learned table. Similar meanings end up with similar vectors. Taught properly in Lesson 3.", [("Lesson 5 §3", D5 + "#s3")]),
    ("Encoder", "The part of a model that reads an input and turns it into an internal representation: numbers that capture its meaning. Taught properly in Lesson 3.", [("Lesson 5 §2", D5 + "#s2")]),
    ("Feed-forward network (FFN)", "The small two-layer neural network applied to each token separately inside every Transformer block. Holds most of the model's parameters.", [("Lesson 5 §12", D5 + "#s12")]),
    ("Forward pass", "Running inputs through every layer, in order, to get an output. Inference consists only of forward passes.", [("Lesson 1 §5", D1 + "#n5")]),
    ("GQA (grouped-query attention)", "Several query heads share one key/value head. Shrinks the KV cache a lot, so more users fit on a GPU.", [("Lesson 5 §9", D5 + "#s9"), ("Lesson 6 §7", D6 + "#b7")]),
    ("Gradient", "For one parameter: the slope of the loss with respect to it. It tells you which direction to nudge the parameter, and how strongly, to reduce the loss.", [("Lesson 1 §9", D1 + "#n9")]),
    ("Gradient descent", "Training by repeatedly nudging every parameter a small step against its gradient.", [("Lesson 1 §9", D1 + "#n9")]),
    ("Hidden layer", "Any layer between the input and the output. You never see its numbers directly.", [("Lesson 1 §5", D1 + "#n5")]),
    ("Hidden state", "In an RNN, the running-summary vector it carries from word to word.", [("Lesson 5 §1", D5 + "#s1")]),
    ("Inference", "Using a trained model, with its weights frozen, to answer real requests. Forward passes only. The focus of this course.", [("Lesson 1 §1", D1 + "#n1"), ("Lesson 1 §11", D1 + "#n11")]),
    ("KV cache", "Stored keys and values of every past token, kept so they aren't recomputed at each generation step. Grows with every token and is a major user of GPU memory.", [("Lesson 6 §5", D6 + "#b5")]),
    ("Layer", "A group of neurons that all read the same inputs. Computing a layer is one matrix multiplication: y = f(xW + b).", [("Lesson 1 §4", D1 + "#n4")]),
    ("LayerNorm", "Rescales each token's vector to a standard average and spread, keeping numbers stable through many layers.", [("Lesson 5 §13", D5 + "#s13")]),
    ("Learning rate", "How big each gradient-descent step is. Too big and training overshoots or diverges; too small and it crawls.", [("Lesson 1 §9", D1 + "#n9")]),
    ("Logits", "The raw output scores of a model, one per possible token, before softmax turns them into probabilities.", [("Lesson 5 §14", D5 + "#s14")]),
    ("Loss", "One number measuring how wrong the network's output is. Training tries to make it small.", [("Lesson 1 §8", D1 + "#n8")]),
    ("Matrix multiplication (matmul)", "Multiplying grids of numbers by the row-times-column rule. Every layer is one, and it's the bulk of all inference work. Written A @ B in Python.", [("Lesson 1 §4", D1 + "#n4"), ("Lesson 2 §4", D2 + "#m4")]),
    ("Memory-bound", "Limited by how fast numbers can be moved from memory, not by the math. Decode is memory-bound.", [("Lesson 6 §6", D6 + "#b6")]),
    ("Multi-head attention", "Running several smaller attentions in parallel, each free to focus on a different kind of relationship, then combining them.", [("Lesson 5 §9", D5 + "#s9")]),
    ("Neural network", "A function with many adjustable numbers (parameters) that turns input numbers into output numbers through layers of multiply, add and bend.", [("Lesson 1 §1", D1 + "#n1")]),
    ("Neuron", "The smallest unit: multiply each input by a weight, add them up with a bias, apply an activation function.", [("Lesson 1 §2", D1 + "#n2")]),
    ("Parameters", "All the adjustable numbers in a network (weights and biases). Their count sets the model's size: \"8B\" means 8 billion. Memory for weights = parameters × bytes per parameter.", [("Lesson 1 §6", D1 + "#n6")]),
    ("Positional encoding", "Extra numbers added to each token's vector to say where it sits in the sentence, since attention alone ignores order.", [("Lesson 5 §4", D5 + "#s4")]),
    ("Prefill", "The first phase of generation: processing the whole prompt in one parallel pass and filling the KV cache. Compute-bound. Sets the time to first token.", [("Lesson 6 §6", D6 + "#b6")]),
    ("Query, Key, Value (Q, K, V)", "Three vectors made from each token for attention. Query: what am I looking for? Key: what do I offer? Value: the information I hand over.", [("Lesson 5 §5–6", D5 + "#s5")]),
    ("ReLU", "Activation function max(0, z): negatives become 0, positives pass through.", [("Lesson 1 §3", D1 + "#n3")]),
    ("Residual connection", "Adding a layer's input back onto its output (x + f(x)), so each layer only learns an edit and deep stacks stay trainable.", [("Lesson 5 §13", D5 + "#s13")]),
    ("RNN (recurrent neural network)", "A network that reads a sequence one item at a time, updating a hidden state. Slow (sequential) and forgetful over long distances.", [("Lesson 5 §1", D5 + "#s1")]),
    ("Sigmoid", "Activation function 1 / (1 + e^(−z)) that squashes any number into the range 0 to 1.", [("Lesson 1 §3", D1 + "#n3")]),
    ("Softmax", "Turns a list of scores into positive weights that add up to 1, giving bigger scores a much bigger share. Taught properly in Lesson 3.", [("Lesson 5 §6", D5 + "#s6")]),
    ("Token", "A chunk of text (a word or part of a word) that the model treats as one unit, with its own ID. Taught properly in Lesson 3.", [("Lesson 5 §3", D5 + "#s3")]),
    ("TTFT and TPOT", "Time to first token (mostly prefill) and time per output token (each decode step). The two main latency numbers in LLM serving.", [("Lesson 6 §6", D6 + "#b6")]),
    ("Training", "Finding good parameter values by repeating forward pass, loss, backpropagation and gradient descent over huge amounts of data. Done once per model.", [("Lesson 1 §11", D1 + "#n11")]),
    ("Transformer", "The architecture from Attention Is All You Need: layers of attention and feed-forward networks with residuals and normalisation. Every modern LLM is one.", [("Lesson 5", D5)]),
    ("Vanishing gradient", "When a gradient shrinks towards zero as it passes back through many steps or layers, so early parts can't learn. A key weakness of RNNs.", [("Lesson 5 §1", D5 + "#s1")]),
    ("Weight", "A number that says how much one input matters to one neuron. A type of parameter.", [("Lesson 1 §2", D1 + "#n2")]),
    ("@ (matrix multiplication symbol)", "Python and NumPy's symbol for matrix multiplication: X @ W. Not used for element-wise multiplying, which is *. Papers usually write no symbol at all: XW written side by side means the same thing.", [("Lesson 2 §4", D2 + "#m4")]),
    ("Vector", "A list of numbers, like [0.9, 0.4, 0.8]. Describes one thing: a movie, a token, one user's input. Shape (n,).", [("Lesson 2 §2", D2 + "#m2")]),
    ("Matrix", "A grid of numbers with rows and columns. Shape (rows, columns), rows first. A layer's weights are a matrix; so is a batch of inputs.", [("Lesson 2 §2", D2 + "#m2")]),
    ("Tensor", "The general word for a block of numbers with any number of axes: a vector is 1-D, a matrix 2-D, a stack of matrices 3-D. LLM activations are usually (batch, tokens, hidden size).", [("Lesson 2 §2", D2 + "#m2")]),
    ("Shape", "The size of a tensor along each axis, like (3, 4) for 3 rows and 4 columns. Checking shapes is the first step of debugging any model.", [("Lesson 2 §2", D2 + "#m2"), ("Lesson 2 §5", D2 + "#m5")]),
    ("Axis", "One direction of a tensor. In a matrix, axis 0 runs down the rows and axis 1 across the columns. In NumPy, sum(axis=0) makes axis 0 disappear.", [("Lesson 2 §2", D2 + "#m2"), ("Lesson 2 §12", D2 + "#m12")]),
    ("Dot product", "Multiply two equal-length vectors pair by pair and add it all up. Measures how much they point the same way. A neuron's weighted sum is a dot product.", [("Lesson 2 §3", D2 + "#m3")]),
    ("Shape rule", "(m x k) @ (k x n) gives (m x n). The inner sizes must match; the outer sizes give the result.", [("Lesson 2 §5", D2 + "#m5")]),
    ("FLOP", "One floating-point operation: a multiply or an add on decimal numbers. An (m x k) @ (k x n) matmul costs about 2mkn FLOPs; one token through a model of P parameters costs about 2P.", [("Lesson 2 §5", D2 + "#m5")]),
    ("Transpose", "Flip a matrix so rows become columns: (2, 3) becomes (3, 2). Written A with a T on top, or A.T in NumPy. Used to make shapes line up, as in Q K-transpose.", [("Lesson 2 §7", D2 + "#m7")]),
    ("Broadcasting", "NumPy's rule for combining different shapes: line them up from the right; each pair must be equal or 1, and 1s stretch. How one bias gets added to every row of a batch.", [("Lesson 2 §8", D2 + "#m8")]),
    ("Reduction", "An operation that squashes one direction of numbers into a single number: sum, mean, max, argmax. The axis argument picks the direction, and that axis disappears from the shape.", [("Lesson 2 §12", D2 + "#m12")]),
    ("argmax", "The position of the biggest number, not the number itself. logits.argmax(axis=-1) gives one token ID per request: greedy decoding.", [("Lesson 2 §12", D2 + "#m12")]),
    ("keepdims", "An option for reductions that keeps the squashed axis as size 1, e.g. (3, 4) summed over axis 1 gives (3, 1) instead of (3,), so the result broadcasts back onto the original.", [("Lesson 2 §12", D2 + "#m12")]),
    ("Reshape", "Regrouping the same numbers into a new shape with the same total count, reading left to right, top to bottom. Not the same as transpose.", [("Lesson 2 §13", D2 + "#m13")]),
    ("Concatenate and stack", "Joining blocks of numbers: concatenate joins along an existing axis (a cache growing by one token), stack along a new axis (requests becoming a batch). Both copy everything.", [("Lesson 2 §13", D2 + "#m13")]),
    ("View (vs copy)", "A new shape or ordering laid over the same numbers in memory, with nothing copied. Reshape, transpose, slicing and broadcasting usually give views; concatenate and stack make copies.", [("Lesson 2 §13", D2 + "#m13")]),
    ("Mask", "A block of True/False values marking which numbers to keep or hide, used with np.where. The causal mask hides future tokens in attention.", [("Lesson 2 §13", D2 + "#m13"), ("Lesson 5 §10", D5 + "#s10")]),
    ("Element-wise operation", "The same operation applied to each number separately, or to matching pairs, like ReLU or A * B. Not the same as matrix multiplication (A @ B).", [("Lesson 2 §8", D2 + "#m8")]),
    ("NumPy", "The standard Python library for fast math on arrays. Runs its loops in compiled code, often thousands of times faster than Python loops.", [("Lesson 2 §10", D2 + "#m10"), ("Lesson 2 §15", D2 + "#m15")]),
    ("dtype", "The number format of an array, such as float32 (4 bytes) or float16 (2 bytes). Decides memory: bytes = number of values x bytes per value.", [("Lesson 2 §15", D2 + "#m15")]),
]

TERMS.sort(key=lambda t: t[0].lower())
rows = []
for term, d, links in TERMS:
    lk = " · ".join(f'<a href="{h}">{html.escape(t)}</a>' for t, h in links)
    rows.append(f'''    <div class="gterm" data-search="{html.escape((term + ' ' + d).lower())}">
      <dt>{html.escape(term)}</dt>
      <dd>{html.escape(d)}<span class="glinks">Learn it: {lk}</span></dd>
    </div>''')

page = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Glossary · Inference School</title>
<link rel="stylesheet" href="assets/style.css?v=9">
<script src="assets/theme.js?v=9"></script>
<style>
  #gsearch {{ width: 100%; max-width: 520px; font: inherit; font-size: 16px; padding: 9px 14px; border: 1px solid var(--line); border-radius: 8px; background: var(--paper); color: var(--ink); }}
  #gsearch:focus {{ outline: 2px solid var(--accent); outline-offset: 1px; }}
  .glist {{ margin: 20px 0 0; }}
  .gterm {{ display: grid; grid-template-columns: minmax(200px, 280px) 1fr; gap: 6px 24px; padding: 14px 0; border-top: 1px solid var(--line); }}
  .gterm dt {{ font-weight: 600; }}
  .gterm dd {{ margin: 0; color: var(--ink-soft); }}
  .glinks {{ display: block; font-size: 14px; margin-top: 4px; }}
  @media (max-width: 700px) {{ .gterm {{ grid-template-columns: 1fr; }} }}
  @media print {{ #gsearch, .gcount {{ display: none; }} .gterm {{ break-inside: avoid; padding: 6pt 0; }} }}
</style>
</head>
<body class="home">
<nav class="topnav">
  <a class="brand" href="index.html">Inference School</a>
  <span class="spacer"></span>
  <a href="plan-week-01.html">Week 1 plan</a>
  <a href="glossary.html"><b>Glossary</b></a>
</nav>
<div class="wrap">
  <header class="hero">
    <span class="tag">Reference · updated as each lesson is added</span>
    <h1>Glossary</h1>
    <p>Every term used in the notes, in one or two plain sentences, with a link to where it's taught. Forgot what something means? Search here first.</p>
  </header>
  <input id="gsearch" type="search" placeholder="Search terms, e.g. gradient, KV cache, encoder" aria-label="Search the glossary">
  <p class="small gcount" id="gcount"></p>
  <dl class="glist">
{chr(10).join(rows)}
  </dl>
</div>
<script src="assets/common.js?v=9"></script>
<script>
  (function () {{
    const q = document.getElementById('gsearch');
    const items = [...document.querySelectorAll('.gterm')];
    const count = document.getElementById('gcount');
    function filter() {{
      const s = q.value.trim().toLowerCase();
      let n = 0;
      items.forEach(it => {{ const show = !s || it.dataset.search.includes(s); it.style.display = show ? '' : 'none'; if (show) n++; }});
      count.textContent = s ? `${{n}} of ${{items.length}} terms` : `${{items.length}} terms`;
    }}
    q.addEventListener('input', filter);
    filter();
  }})();
</script>
</body>
</html>
'''
open(sys.argv[1], "w").write(page)
print("terms:", len(TERMS))

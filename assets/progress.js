// Generated into assets/progress.js by tools/build_inference_map.py. Do not edit assets/progress.js by hand.
// Keeps written-but-locked topics out of reach until the capstone engine needs them:
// links to a locked topic are disabled, Previous/Next skip over it, and opening one directly shows a cover.
(function () {
  var ORDER = [{"file": "01-vectors-matrices-matmul.html", "locked": false, "label": "1 \u00b7 Vectors, matrices and matrix multiplication"}, {"file": "02-tensors-shapes-broadcasting.html", "locked": false, "label": "2 \u00b7 Tensors, shapes and broadcasting"}, {"file": "03-neural-network-forward-pass.html", "locked": false, "label": "3 \u00b7 Neural network forward pass"}, {"file": "04-softmax-probabilities.html", "locked": false, "label": "4 \u00b7 Softmax and probabilities"}, {"file": "05-training-vs-inference.html", "locked": false, "label": "5 \u00b7 Training vs inference"}, {"file": "06-tokenization.html", "locked": false, "label": "6 \u00b7 Tokenization (BPE, byte-level BPE)"}, {"file": "07-embeddings.html", "locked": false, "label": "7 \u00b7 Embeddings"}, {"file": "08-next-token-prediction.html", "locked": false, "label": "8 \u00b7 Next-token prediction"}, {"file": "09-encoder-decoder.html", "locked": false, "label": "9 \u00b7 Encoder, decoder and encoder-decoder models"}, {"file": "10-self-attention.html", "locked": false, "label": "10 \u00b7 Self-attention (Q, K, V)"}, {"file": "11-multi-head-attention.html", "locked": false, "label": "11 \u00b7 Multi-head attention"}, {"file": "12-causal-masking.html", "locked": false, "label": "12 \u00b7 Causal masking"}, {"file": "13-positional-encodings.html", "locked": false, "label": "13 \u00b7 Positional encodings: absolute and learned"}, {"file": "14-rope.html", "locked": true, "label": "14 \u00b7 RoPE (rotary position embeddings)"}, {"file": "15-layernorm-rmsnorm.html", "locked": false, "label": "15 \u00b7 LayerNorm and RMSNorm"}, {"file": "16-feed-forward-gelu-swiglu.html", "locked": false, "label": "16 \u00b7 Feed-forward block: GELU, SwiGLU"}, {"file": "17-residual-stream-transformer-block.html", "locked": false, "label": "17 \u00b7 Residual stream and the Transformer block"}, {"file": "18-decoder-only-llm.html", "locked": false, "label": "18 \u00b7 Decoder-only LLM architecture"}, {"file": "19-mixture-of-experts.html", "locked": true, "label": "19 \u00b7 Mixture of Experts (MoE) architecture"}, {"file": "20-sliding-window-hybrid-attention.html", "locked": true, "label": "20 \u00b7 Sliding-window and hybrid attention"}];
  var LOCK_TITLE = "Locked for now. It unlocks when your engine needs it.";
  var locked = {};
  ORDER.forEach(function (t) { if (t.locked) locked[t.file] = true; });

  function fileOf(href) {
    if (!href || /^[a-z]+:/i.test(href)) return "";
    return href.split("#")[0].split("?")[0].split("/").pop();
  }

  var css = document.createElement("style");
  css.textContent =
    ".ll-locked{color:var(--faint);cursor:default;text-decoration:none}" +
    ".ll-cover{position:fixed;inset:0;z-index:50;background:var(--bg);display:flex;align-items:center;justify-content:center;padding:32px}" +
    ".ll-cover div{max-width:520px}" +
    ".ll-cover h2{margin:0 0 10px;font-size:24px;color:var(--ink)}" +
    ".ll-cover p{color:var(--soft);margin:0 0 18px;line-height:1.6}" +
    ".ll-cover a{color:var(--ink)}" +
    ".ll-cover button{background:none;border:none;padding:0;margin-left:18px;color:var(--faint);font:inherit;font-size:14px;text-decoration:underline;cursor:pointer}";
  document.head.appendChild(css);

  var here = fileOf(location.pathname);
  var idx = -1;
  ORDER.forEach(function (t, i) { if (t.file === here) idx = i; });

  // Previous / Next: jump over locked topics.
  var nav = document.querySelector(".next");
  if (nav && idx >= 0) {
    nav.querySelectorAll("a").forEach(function (a) {
      var f = fileOf(a.getAttribute("href"));
      if (!locked[f]) return;
      var forward = a.style.textAlign === "right";
      var j = idx, target = null;
      while (true) {
        j += forward ? 1 : -1;
        if (j < 0 || j >= ORDER.length) break;
        if (!ORDER[j].locked) { target = ORDER[j]; break; }
      }
      var b = a.querySelector("b");
      if (target) {
        a.setAttribute("href", target.file);
        if (b) b.textContent = target.label;
      } else {
        a.setAttribute("href", "../inference.html");
        if (b) b.textContent = "Back to the topic map";
      }
    });
  }

  // Every other link to a locked topic becomes plain text.
  document.querySelectorAll("a[href]").forEach(function (a) {
    if (!locked[fileOf(a.getAttribute("href"))]) return;
    var s = document.createElement("span");
    s.className = "ll-locked";
    s.title = LOCK_TITLE;
    s.innerHTML = a.innerHTML;
    a.replaceWith(s);
  });

  // Opening a locked topic directly shows a cover.
  if (locked[here]) {
    var cover = document.createElement("div");
    cover.className = "ll-cover";
    cover.innerHTML =
      "<div><h2>This topic is locked for now</h2>" +
      "<p>It is written, but your engine doesn't need it yet. It unlocks when you reach the step that uses it, " +
      "so you can stay focused on what you're building right now.</p>" +
      "<a href=\"../inference.html\">Back to the topic map</a><button type=\"button\">Show it anyway</button></div>";
    document.body.appendChild(cover);
    cover.querySelector("button").addEventListener("click", function () { cover.remove(); });
  }
})();

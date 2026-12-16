"""Builds inference.html: every topic an inference engineer should know, in an order
where each topic comes after everything it depends on.

Each topic is (id, name, short hint, [ids it needs]). The build fails if a topic
needs something that hasn't appeared yet, so the order can't silently break.

Usage (from the repo root): python3 tools/build_inference_map.py
"""
import html, json

# topic id -> note page, for topics that have been written up
NOTES = {
    "linalg": "inference/01-vectors-matrices-matmul.html",
    "tensors": "inference/02-tensors-shapes-broadcasting.html",
    "nn": "inference/03-neural-network-forward-pass.html",
    "softmax": "inference/04-softmax-probabilities.html",
    "train-vs-infer": "inference/05-training-vs-inference.html",
    "tokenization": "inference/06-tokenization.html",
    "embeddings": "inference/07-embeddings.html",
    "lm": "inference/08-next-token-prediction.html",
    "enc-dec": "inference/09-encoder-decoder.html",
    "attention": "inference/10-self-attention.html",
    "mha": "inference/11-multi-head-attention.html",
    "causal": "inference/12-causal-masking.html",
    "positions": "inference/13-positional-encodings.html",
    "rope": "inference/14-rope.html",
    "norm": "inference/15-layernorm-rmsnorm.html",
    "ffn": "inference/16-feed-forward-gelu-swiglu.html",
    "residual": "inference/17-residual-stream-transformer-block.html",
    "decoder-llm": "inference/18-decoder-only-llm.html",
    "moe-arch": "inference/19-mixture-of-experts.html",
    "sliding": "inference/20-sliding-window-hybrid-attention.html",
}

# Written notes that stay locked until the capstone engine needs them.
# A locked topic looks unwritten on the map, and links to it inside other notes are disabled
# (assets/progress.js). To unlock one, remove its id here and run this script again.
LOCKED = {"rope", "moe-arch", "sliding"}

PARTS = [
  ("Foundations", "Just enough maths and ML to read model code.", [
    ("linalg", "Vectors, matrices and matrix multiplication", "Dot products, the shape rule, FLOPs of a matmul", []),
    ("tensors", "Tensors, shapes and broadcasting", "Axes, reductions, reshape and transpose, views vs copies", ["linalg"]),
    ("nn", "Neural network forward pass", "Layers, weights, biases, activations", ["linalg"]),
    ("softmax", "Softmax and probabilities", "Turning scores into a probability distribution", ["nn"]),
    ("train-vs-infer", "Training vs inference", "Backprop, optimizer state and why inference is forward-only", ["nn"]),
  ]),
  ("Language models", "How text goes in and comes out.", [
    ("tokenization", "Tokenization (BPE, byte-level BPE)", "Vocabularies, merges, special tokens, chat templates", []),
    ("embeddings", "Embeddings", "Token IDs to vectors: a table lookup", ["tokenization", "tensors"]),
    ("lm", "Next-token prediction", "What a language model computes; logits", ["embeddings", "softmax"]),
    ("enc-dec", "Encoder, decoder and encoder-decoder models", "BERT vs GPT vs T5, and why LLMs are decoder-only", ["lm"]),
  ]),
  ("The Transformer", "The architecture every LLM is built on.", [
    ("attention", "Self-attention (Q, K, V)", "Scaled dot-product attention", ["lm", "tensors"]),
    ("mha", "Multi-head attention", "Splitting into heads, merging back", ["attention"]),
    ("causal", "Causal masking", "Why a token can't see the future", ["attention"]),
    ("positions", "Positional encodings: absolute and learned", "Telling the model where each token is", ["attention"]),
    ("rope", "RoPE (rotary position embeddings)", "Positions as rotations; context extension (NTK, YaRN)", ["positions"]),
    ("norm", "LayerNorm and RMSNorm", "Keeping activations stable; pre-norm vs post-norm", ["nn"]),
    ("ffn", "Feed-forward block: GELU, SwiGLU", "Where most parameters live", ["nn"]),
    ("residual", "Residual stream and the Transformer block", "How the pieces stack into layers", ["mha", "norm", "ffn"]),
    ("decoder-llm", "Decoder-only LLM architecture", "GPT-2 and Llama end to end; config files and weight layout", ["residual", "causal", "rope", "enc-dec"]),
    ("moe-arch", "Mixture of Experts (MoE) architecture", "Routers, top-k experts, sparse activation", ["decoder-llm"]),
    ("sliding", "Sliding-window and hybrid attention", "Local attention, mixing in state-space layers (Mamba)", ["decoder-llm"]),
  ]),
  ("Generating text", "What happens, step by step, when a model answers.", [
    ("autoregressive", "Autoregressive generation loop", "Feed each new token back in", ["decoder-llm"]),
    ("prefill-decode", "Prefill vs decode", "Two phases with very different costs", ["autoregressive"]),
    ("kv-cache", "KV cache", "Storing past keys and values instead of recomputing them", ["prefill-decode"]),
    ("kv-math", "KV-cache size math", "Bytes per token, per request, per GPU", ["kv-cache"]),
    ("gqa", "MQA and GQA", "Sharing key/value heads to shrink the cache", ["kv-math", "mha"]),
    ("mla", "Multi-head latent attention (MLA)", "DeepSeek's compressed KV cache; cross-layer KV sharing", ["gqa"]),
    ("sampling", "Sampling: greedy, temperature, top-k, top-p, min-p", "Choosing the next token from the logits; parallel sampling (n > 1)", ["autoregressive", "softmax"]),
    ("penalties", "Repetition penalties, logit bias, seeds", "Shaping and reproducing outputs", ["sampling"]),
    ("stopping", "Stop conditions and detokenization", "EOS, stop strings, streaming text safely (UTF-8)", ["autoregressive", "tokenization"]),
    ("beam", "Beam search and n-best", "Keeping several candidates; why chat LLMs rarely use it", ["sampling"]),
    ("logprobs", "Log probabilities", "Returning token probabilities to the user", ["sampling"]),
    ("structured", "Structured outputs and constrained decoding", "JSON schemas and grammars (XGrammar, Outlines)", ["sampling", "tokenization"]),
  ]),
  ("Hardware", "Where the time and memory actually go.", [
    ("cpu-gpu", "CPU vs GPU", "Few fast cores vs thousands of simple ones", []),
    ("gpu-arch", "GPU architecture: SMs, warps, tensor cores", "How a GPU runs work in parallel", ["cpu-gpu"]),
    ("mem-hier", "Memory hierarchy: HBM, SRAM, registers", "Fast-but-small vs big-but-slow memory", ["gpu-arch"]),
    ("dtypes", "Number formats: FP32, FP16, BF16, FP8, FP4, INT8, INT4", "Bytes per number vs precision", ["cpu-gpu"]),
    ("flops-bytes", "FLOPs and bytes per token", "Counting work and memory traffic for one token", ["mem-hier", "dtypes", "kv-math"]),
    ("intensity", "Arithmetic intensity and the roofline model", "Is this operation limited by compute or by memory?", ["flops-bytes"]),
    ("bound", "Why decode is memory-bound and prefill is compute-bound", "The central fact of LLM serving", ["intensity", "prefill-decode"]),
    ("mfu", "MFU and MBU", "How much of the hardware you're really using", ["intensity"]),
    ("launch", "Kernel launch overhead and CUDA graphs", "Why tiny steps waste a fast GPU", ["gpu-arch"]),
    ("interconnect", "Interconnects: PCIe, NVLink, InfiniBand", "How GPUs and machines talk", ["gpu-arch"]),
    ("accelerators", "GPU generations and other accelerators", "A100, H100, H200, B200, MI300, TPU, Trainium; choosing hardware", ["mem-hier", "dtypes", "interconnect"]),
  ]),
  ("Measuring performance", "Knowing what \"fast\" and \"cheap\" mean before optimizing.", [
    ("latency", "Latency metrics: TTFT, TPOT/ITL, end-to-end", "What users feel", ["prefill-decode"]),
    ("throughput", "Throughput: tokens/s and requests/s", "What the operator pays for", ["latency"]),
    ("queueing", "Queueing basics and Little's Law", "Why latency explodes as load approaches capacity", ["throughput"]),
    ("tradeoff", "The latency-throughput trade-off", "Why bigger batches are cheaper but slower per user", ["throughput", "bound"]),
    ("slo", "SLOs, goodput and tail latency (p50, p99)", "Measuring against what users actually need", ["tradeoff"]),
    ("workloads", "Workload modelling", "Prompt/output length distributions, arrival rates, chat vs batch vs agents", ["throughput"]),
    ("online-offline", "Online vs offline (batch) inference", "Interactive latency vs bulk jobs at the lowest cost", ["workloads", "tradeoff"]),
    ("benchmarking", "Benchmarking methodology", "Load generators (vllm bench, aiperf), warm-up, fair comparisons, common mistakes", ["slo", "workloads"]),
    ("cost", "Cost per token and capacity planning", "From GPU-hours to price per million tokens", ["benchmarking", "accelerators"]),
  ]),
  ("Batching and scheduling", "Serving many users on one GPU.", [
    ("static-batch", "Static and dynamic batching", "Grouping requests; why waiting for the slowest wastes the GPU", ["bound", "kv-cache"]),
    ("continuous", "Continuous batching (iteration-level scheduling)", "Adding and removing requests every step (Orca)", ["static-batch"]),
    ("lifecycle", "Request lifecycle and streaming", "Queued, running, finished, cancelled; streaming tokens back", ["continuous", "stopping"]),
    ("scheduler", "Scheduler design and policies", "FCFS, priorities, fairness, admission control", ["continuous", "slo"]),
    ("async-sched", "Async scheduling", "Preparing the next step on the CPU while the GPU runs this one", ["scheduler", "launch"]),
    ("chunked", "Chunked prefill", "Mixing prefill and decode without stalls (Sarathi-Serve)", ["scheduler"]),
    ("preemption", "Preemption: recompute vs swap", "What to do when memory runs out mid-generation", ["scheduler", "kv-math"]),
  ]),
  ("KV-cache memory management", "The memory problem at the heart of serving.", [
    ("fragmentation", "Memory fragmentation", "Why reserving max length per request wastes most memory", ["kv-math", "continuous"]),
    ("paged", "PagedAttention and block tables", "KV cache in fixed-size pages, like virtual memory (vLLM)", ["fragmentation"]),
    ("block-mgr", "Block manager and copy-on-write", "Allocating, freeing and sharing KV blocks", ["paged"]),
    ("prefix", "Prefix caching", "Reusing KV for shared prompts: block hashing, RadixAttention; prompt caching as a product", ["block-mgr"]),
    ("kv-offload", "KV-cache offloading and tiered storage", "Spilling to CPU, SSD or remote storage (LMCache, HiCache); sharing caches across machines", ["prefix", "interconnect"]),
    ("kv-quant", "KV-cache quantization", "Storing the cache in FP8 or INT4", ["kv-math", "dtypes"]),
    ("kv-evict", "KV eviction and compression", "Dropping or merging old tokens (StreamingLLM, H2O)", ["kv-math", "attention"]),
    ("hybrid-kv", "KV management for hybrid and state-space models", "Caching mixed attention, sliding-window and Mamba layers", ["paged", "sliding"]),
  ]),
  ("Kernels and attention optimizations", "How the math is made fast. Concepts first; writing kernels is a specialty.", [
    ("gemm", "GEMM basics: tiling and tensor cores", "How matrix multiplication is computed on a GPU", ["mem-hier", "linalg"]),
    ("cuda-model", "CUDA programming model", "Threads, warps, blocks, shared memory, coalescing, occupancy", ["gpu-arch", "mem-hier"]),
    ("fusion", "Kernel fusion", "Doing several steps without going back to memory", ["mem-hier"]),
    ("online-softmax", "Online softmax", "Softmax in one pass, block by block", ["softmax", "fusion"]),
    ("flash", "FlashAttention (1, 2, 3)", "Exact attention without materialising the score matrix", ["online-softmax", "attention", "gemm"]),
    ("flash-decode", "FlashDecoding and split-K", "Parallelising attention over a long KV cache during decode", ["flash", "bound"]),
    ("paged-kernels", "Paged attention kernels and FlashInfer", "Attention that reads KV from scattered blocks", ["flash-decode", "paged"]),
    ("sparse-attn", "Sparse and specialised attention kernels", "FlashMLA, native sparse attention, quantized attention", ["paged-kernels", "mla"]),
    ("compile", "Graph compilation: torch.compile, CUDA graphs in engines", "Removing Python and launch overhead", ["launch", "fusion"]),
    ("triton-cuda", "Triton and CUDA basics", "Enough to read kernels and know what's possible (CUTLASS, CuTe)", ["gemm", "cuda-model"]),
  ]),
  ("Making models smaller", "Trading a little accuracy for a lot of cost.", [
    ("quant-basics", "Quantization basics", "Scales and zero-points; per-tensor, per-channel, per-group", ["dtypes"]),
    ("weight-only", "Weight-only quantization: GPTQ, AWQ", "4-bit weights with little quality loss; toolkits like ModelOpt and compressed-tensors", ["quant-basics", "bound"]),
    ("w8a8", "Weight-and-activation quantization: SmoothQuant, FP8", "Low-precision math, not just storage", ["quant-basics", "gemm"]),
    ("fp4", "Microscaling formats: MXFP4, NVFP4", "Block-scaled 4-bit formats on new hardware", ["w8a8"]),
    ("qat", "Quantization-aware training (QAT)", "Training models to survive 4-bit inference", ["fp4"]),
    ("quality", "Measuring quality after compression", "Perplexity, evals, what to check before shipping", ["weight-only"]),
    ("distill-prune", "Distillation, pruning and sparsity (2:4)", "Distillation, pruning, 2:4 sparsity, early exit", ["quant-basics"]),
  ]),
  ("Faster decoding", "Producing more than one token per step.", [
    ("spec", "Speculative decoding", "A small draft model guesses, the big model checks", ["sampling", "bound"]),
    ("spec-math", "Acceptance rate and the speedup math", "When speculation pays off; rejection sampling keeps outputs identical", ["spec"]),
    ("medusa-eagle", "Medusa, EAGLE and draft heads", "Drafting with extra heads (EAGLE-3); training draft models", ["spec-math"]),
    ("ngram", "N-gram and prompt-lookup decoding", "Drafting by copying from the prompt; suffix decoding", ["spec"]),
    ("mtp", "Multi-token prediction", "Models trained to predict several tokens at once", ["medusa-eagle"]),
  ]),
  ("Many GPUs", "When one GPU isn't enough.", [
    ("collectives", "Collective communication: all-reduce, all-gather, all-to-all", "How GPUs share partial results (NCCL)", ["interconnect"]),
    ("dp", "Data parallelism (replicas)", "Many copies of the model behind a load balancer", ["throughput"]),
    ("tp", "Tensor parallelism", "Splitting each layer's matrices across GPUs", ["collectives", "residual"]),
    ("pp", "Pipeline parallelism", "Splitting layers across GPUs; bubbles", ["tp"]),
    ("multinode", "Multi-node serving", "One model across several machines (Ray, LeaderWorkerSet)", ["pp", "interconnect"]),
    ("ep", "Expert parallelism", "Placing MoE experts on different GPUs", ["collectives", "moe-arch"]),
    ("wide-ep", "DP attention and wide expert parallelism", "Large MoE deployments, balancing expert load (EPLB, DeepEP)", ["ep", "dp"]),
    ("cp", "Sequence and context parallelism", "Splitting very long prompts across GPUs (ring attention, Helix)", ["tp", "flash"]),
    ("disagg", "Prefill/decode disaggregation", "Separate GPU pools per phase (DistServe, Splitwise, Mooncake); xPyD ratios", ["chunked", "bound", "kv-offload"]),
    ("kv-transfer", "KV-cache transfer between machines", "Moving caches fast (NIXL, RDMA)", ["disagg", "interconnect"]),
  ]),
  ("Inference engines", "The real systems, and how they're built inside.", [
    ("formats", "Model formats and loading", "safetensors, GGUF, ONNX; sharded weights; fast startup", ["decoder-llm", "dtypes"]),
    ("engine-arch", "Inference engine architecture", "API server, engine loop, scheduler, workers, model runner", ["lifecycle", "scheduler", "paged"]),
    ("api", "OpenAI-compatible APIs and streaming (SSE)", "OpenAI and Anthropic Messages shapes, SSE and WebSockets, gRPC", ["lifecycle"]),
    ("vllm", "vLLM internals", "The reference open-source engine, read end to end", ["engine-arch", "prefix", "chunked"]),
    ("sglang", "SGLang internals", "RadixAttention, its scheduler, structured generation", ["engine-arch", "prefix", "structured"]),
    ("trtllm", "TensorRT-LLM and Triton Inference Server", "NVIDIA's compiled engine and serving stack", ["engine-arch", "compile"]),
    ("llamacpp", "llama.cpp and on-device inference", "CPU, Apple silicon and edge serving; GGUF quantization", ["formats", "weight-only"]),
    ("tgi-rust", "TGI and Rust in serving", "A router written in Rust; mistral.rs; candle", ["engine-arch"]),
    ("orchestrators", "Distributed serving stacks: NVIDIA Dynamo, llm-d", "Coordinating many engines, disaggregation and routing", ["disagg", "vllm"]),
  ]),
  ("Advanced serving", "Features real products need.", [
    ("lora", "LoRA and multi-LoRA serving", "Many fine-tuned variants on one base model (S-LoRA, Punica)", ["engine-arch", "gemm"]),
    ("long-ctx", "Long-context serving", "Million-token prompts: memory, attention cost, chunking", ["cp", "kv-offload", "rope"]),
    ("multimodal", "Multimodal serving", "Vision and audio encoders in front of an LLM; encoder disaggregation; ASR, TTS, diffusion", ["engine-arch", "enc-dec"]),
    ("reasoning", "Serving reasoning models", "Very long outputs, test-time compute, thinking budgets", ["tradeoff", "spec"]),
    ("rl-rollouts", "Serving RL rollouts", "Inference engines inside RL training loops; fast weight updates", ["reasoning", "continuous"]),
    ("tools", "Tool calling and agent workloads", "Multi-turn sessions, prefix reuse, tool-call and reasoning parsers", ["structured", "prefix"]),
    ("embed-serve", "Serving embedding and reranker models", "Encoder models such as embeddings, rerankers and reward models: batching without generation", ["enc-dec", "static-batch"]),
    ("determinism", "Deterministic inference", "Same output every time, regardless of batch size (batch invariance)", ["continuous", "gemm"]),
  ]),
  ("Production", "Running it for real users, around the clock.", [
    ("routing", "Routing and load balancing", "Least-loaded, session affinity, KV/prefix- and LoRA-aware routing; inference gateways", ["dp", "prefix"]),
    ("autoscaling", "Autoscaling and cold starts", "Adding GPUs fast enough; loading weights quickly", ["dp", "formats", "slo"]),
    ("multitenancy", "Multi-tenancy, rate limits and priorities", "Fairness between customers, SLO tiers, flow control, isolation", ["scheduler", "slo"]),
    ("observability", "Observability: metrics, tracing, profiling", "Knowing what the system is doing (Prometheus, Nsight)", ["latency", "engine-arch"]),
    ("reliability", "Reliability and failure handling", "GPU failures, retries, timeouts, failover across regions, graceful degradation", ["routing"]),
    ("deploys", "Model releases: canary, blue-green, shadow traffic", "Shipping a new model or engine version safely", ["reliability"]),
    ("k8s", "Kubernetes and GPU clusters", "Containers and images, pods, GPU scheduling, operators, model storage", ["autoscaling"]),
    ("capacity", "GPU capacity: multi-cloud, reserved, spot, MIG", "Getting and sharing GPUs at a sane price", ["k8s", "cost"]),
    ("hw-choice", "Choosing hardware and deployments for a workload", "Putting cost, latency and capacity together", ["cost", "tp", "weight-only"]),
  ]),
  ("Interview readiness", "Showing you can think like an inference engineer.", [
    ("napkin", "Back-of-the-envelope estimates", "Memory, speed and cost of a deployment, on paper", ["hw-choice", "bound"]),
    ("sysdesign", "LLM serving system design", "Designing a service end to end, out loud", ["napkin", "routing", "disagg"]),
    ("papers", "Reading and explaining key papers", "Orca, vLLM, FlashAttention, DistServe, speculative decoding", ["vllm", "flash", "spec"]),
  ]),
]


def check_order():
    seen, names = set(), {}
    for _, _, topics in PARTS:
        for tid, name, _, needs in topics:
            assert tid not in seen, f"duplicate id {tid}"
            for n in needs:
                assert n in seen, f"'{name}' needs '{n}', which hasn't appeared yet"
            seen.add(tid); names[tid] = name
    return names


def build():
    names = check_order()
    data = []
    order = []
    n = 0
    for title, blurb, topics in PARTS:
        items = []
        for tid, name, hint, needs in topics:
            n += 1
            url = NOTES.get(tid, "")
            if url:
                order.append({"file": url.split("/")[-1], "locked": tid in LOCKED, "label": f"{n} · {name}"})
            items.append({"n": n, "id": tid, "name": name, "hint": hint, "url": "" if tid in LOCKED else url})
        data.append({"title": title, "blurb": blurb, "items": items})
    tmpl = open("tools/inference_map_template.html").read()
    page = tmpl.replace("__DATA__", json.dumps(data, ensure_ascii=False)).replace("__COUNT__", str(n))
    open("inference.html", "w").write(page)
    tmpl_js = open("tools/progress_template.js").read()
    open("assets/progress.js", "w").write(tmpl_js.replace("__ORDER__", json.dumps(order)))
    import re
    home = open("index.html").read()
    home = re.sub(r'<span class="meta">[^<]*</span>', f'<span class="meta">{n} topics · in progress</span>', home, count=1)
    open("index.html", "w").write(home)
    print(f"Built inference.html: {n} topics in {len(PARTS)} parts.")


if __name__ == "__main__":
    build()

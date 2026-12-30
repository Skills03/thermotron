# Thermotron

Thermotron accelerates single-batch greedy decoding with CUDA Graphs and target-verified prompt-lookup speculation. It builds a suffix automaton over the prompt, proposes tokens after repeated suffixes, and verifies every proposal with the target model.

The repository contains an installable Python package, a token-equivalence validator, and an interleaved benchmark harness that saves raw timings and environment details.

## Highlights

- CUDA Graph replay for single-token and speculative decoding steps
- Static KV cache with rollback after rejected or unused proposals
- Suffix-automaton prompt lookup with a content-based single-token gate
- Pinned-memory host-to-device transfers with explicit padding
- Exact token-ID comparison against Hugging Face greedy generation
- Interleaved baseline and optimized runs with median latency and throughput
- GPU clock stabilization with per-run power-state and clock records
- JSON reports containing raw timings, acceptance rates, configuration, and runtime versions

## Verified result

Tested with Qwen2.5-0.5B on an RTX 3050 6GB Laptop GPU, Python 3.12.10, PyTorch 2.5.1+cu121, and Transformers 5.8.0. The baseline is Hugging Face `generate()` with compiled StaticCache.

| Workload | HF StaticCache | Thermotron | Median latency speedup |
|---|---:|---:|---:|
| Summarization | 70.4 tok/s | 181.0 tok/s | 2.57× |
| Explanation | 63.2 tok/s | 91.1 tok/s | 1.44× |
| Code generation | 68.7 tok/s | 84.7 tok/s | 1.23× |
| Repetition | 48.5 tok/s | 100.2 tok/s | 2.06× |
| List generation | 78.4 tok/s | 92.7 tok/s | 1.18× |
| **Geometric mean** | — | — | **1.62×** |

All five workloads passed exact token-ID validation, and every timed run reproduced the verified output. Each workload used three warmup runs and five interleaved timed runs per implementation with a 64-token generation limit. The complete raw timings, input-token counts, output digests, acceptance rates, memory measurements, and GPU clock records are in [`results/benchmark-static.json`](results/benchmark-static.json). See [`results/README.md`](results/README.md) for metric definitions and scope limitations.

## Requirements

- Python 3.10 or newer
- A CUDA-capable NVIDIA GPU
- PyTorch 2.5 or newer with CUDA support
- Transformers 5.8 or newer

The packaged implementation has been developed for Qwen2.5 and Transformers' `StaticCache` API. The default model is `Qwen/Qwen2.5-0.5B`.

## Installation

Install a CUDA-enabled PyTorch build appropriate for the machine, then install Thermotron. For the original development environment on Windows with Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e .
```

The model is downloaded from Hugging Face on first use.

## Validate token equivalence

```bash
thermotron validate --baseline dynamic
```

The command evaluates five built-in prompts and compares the complete token-ID sequences from Hugging Face and Thermotron. It exits with a nonzero status on any mismatch.

Use a stronger Hugging Face baseline with a static cache:

```bash
thermotron validate --baseline static
```

To supply custom workloads, repeat `--prompt` or pass a UTF-8 file containing prompts separated by blank lines:

```bash
thermotron validate \
  --prompt "Explain why oceans are salty." \
  --prompt "Repeat this sentence twice: Measure before optimizing."
```

## Benchmark

```bash
thermotron benchmark \
  --baseline dynamic \
  --warmup-runs 3 \
  --runs 5 \
  --output results/benchmark-dynamic.json
```

To compare against Hugging Face StaticCache with compilation:

```bash
thermotron benchmark \
  --baseline static \
  --warmup-runs 3 \
  --runs 5 \
  --output results/benchmark-static.json
```

Use `static-no-compile` to measure StaticCache without Torch compilation.

Model loading, graph capture, and warmups are excluded from timed decoding. Baseline and optimized calls alternate order to reduce systematic drift. Before each timed call, a clock guard attempts to bring the GPU to P0; the report records clock state before and after every run.

Reports use actual generated token counts and include every raw timing. Each decoder must reproduce its own reference tokens on every run. Cross-implementation mismatches abort by default; `--allow-baseline-mismatch` records numerical divergence explicitly when comparing different Hugging Face cache implementations. Use the dynamic-cache validator to check Thermotron's token-equivalence claim.

## How it works

1. The target model prefills the prompt KV cache and produces the first greedy token.
2. A suffix automaton finds repeated prompt suffixes and proposes the tokens that followed them previously.
3. A content gate rejects low-value single-token matches; longer matches remain eligible.
4. A bucketed CUDA Graph processes the current token and proposals in one target-model call.
5. The decoder accepts the matching proposal prefix and appends the target model's correction or bonus token.
6. The KV-cache length is rewound to remove rejected and padded positions.
7. A single-token CUDA Graph handles steps without a useful prompt match.

Proposal acceptance is target-verified for greedy decoding. The validator checks this behavior empirically against the selected Hugging Face baseline.

## Scope

- Batch size: 1
- Decoding mode: greedy
- Draft source: tokens already present in the prompt
- Primary benefit: workloads that reuse prompt text
- Untested workloads: sampling, beam search, continuous batching, and multi-GPU inference

Prompt lookup can provide few proposals when generated text does not reuse prompt content. The benchmark suite therefore includes summarization, explanation, code generation, repetition, and list-generation prompts.

## Resume entry

**Thermotron — CUDA-Graph Speculative Decoding | Python, PyTorch, CUDA, Hugging Face**

- Accelerated Qwen2.5-0.5B greedy decoding by **1.62× geometric mean** across five workloads on an RTX 3050, with up to **2.57×** speedup against compiled Hugging Face StaticCache and token-identical output.
- Implemented CUDA Graphs, static KV-cache rollback, suffix-automaton prompt lookup, and pinned-memory transfers; built a reproducible validator and interleaved benchmark with per-run GPU clock tracking.

## Package layout

```text
src/thermotron/
├── benchmark.py          # Hugging Face baseline and interleaved timing
├── cli.py                # Validation and benchmark commands
├── decoding.py           # CUDA Graph decoder and KV-cache rollback
├── prompts.py            # Built-in evaluation workloads
└── suffix_automaton.py   # Prompt suffix matching and proposal generation
```

# Benchmark evidence

`benchmark-static.json` is the raw result of `thermotron benchmark --baseline static --warmup-runs 3 --runs 5`.

## Configuration

- Model: `Qwen/Qwen2.5-0.5B`
- GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU
- Decoding: greedy, batch size 1, maximum 64 new tokens
- Baseline: Hugging Face `generate()` with compiled `StaticCache`
- Warmups: 3 runs per implementation
- Timed calls: 5 per implementation, interleaved by execution order
- Model loading, graph capture, and warmups are excluded from timed calls

Each result includes `input_tokens`, so input and generated token counts are explicit. Shorter generations are possible when the model emits EOS before the 64-token cap.

## Metrics

- `median_tokens_per_second`: generated tokens divided by median generation time
- `speedup`: baseline median latency divided by Thermotron median latency
- `geometric_mean_speedup`: geometric mean across the five workload speedups
- `runs_ms`, `min_ms`, `max_ms`, `mean_ms`, and `median_ms`: per-call timing evidence
- `token_identical`: exact token-ID equality against the selected baseline
- `accepted_proposals`, `proposed_tokens`, and `acceptance_rate`: prompt-lookup behavior
- `graph_replays`, `bucket_replays`, and `fallback_replays`: CUDA Graph execution behavior
- `gpu_states`: power state, SM/memory clocks, power draw, temperature, and utilization before and after each call
- `peak_memory_allocated_bytes`: absolute peak CUDA memory allocated during that timed call, including model weights and runtime state; it is not an incremental cache-only measurement

The benchmark aborts if either implementation changes its own output during timed calls. Every workload must also pass exact token comparison against the baseline.

## Scope

This is a reproducible single-model, single-batch, consumer-GPU result. It does not establish production-scale serving economics, continuous-batching behavior, sampling behavior, multi-GPU scaling, or datacenter cost per request. Those require a separate evaluation with larger models, datacenter GPUs, and production traffic patterns.

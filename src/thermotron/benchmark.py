import hashlib
import statistics
import subprocess
import time
from collections.abc import Callable
from typing import Any

import torch
from transformers.utils import output_capturing

from thermotron.decoding import CudaGraphPromptLookupDecoder, GenerationResult


@torch.inference_mode()
def generate_baseline(
    model: Any,
    tokenizer: Any,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    baseline: str,
) -> list[int]:
    arguments: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if baseline in {"static", "static-no-compile"}:
        arguments["cache_implementation"] = "static"
    if baseline == "static-no-compile":
        arguments["disable_compile"] = True
    if baseline == "static":
        output_capturing.torch = torch
    output = model.generate(**arguments)
    return output[0].tolist()


def synchronize() -> None:
    torch.cuda.synchronize()


class GpuClockGuard:
    def __init__(self):
        self.wake_a: torch.Tensor | None = None
        self.wake_b: torch.Tensor | None = None

    @staticmethod
    def read_state() -> dict[str, Any] | None:
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=2,
            ).strip()
            pstate, sm, memory, power, temperature, utilization = [
                part.strip() for part in output.split(",")
            ]
            return {
                "pstate": pstate,
                "sm_clock_mhz": int(sm),
                "memory_clock_mhz": int(memory),
                "power_watts": float(power),
                "temperature_celsius": int(temperature),
                "utilization_percent": int(utilization),
            }
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    def wake(self) -> dict[str, Any] | None:
        state = self.read_state()
        if state is None or state["pstate"] == "P0":
            return state
        if self.wake_a is None or self.wake_b is None:
            self.wake_a = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
            self.wake_b = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
            synchronize()
        for _ in range(3):
            deadline = time.perf_counter() + 0.75
            while time.perf_counter() < deadline:
                self.wake_a @ self.wake_b
            synchronize()
            state = self.read_state()
            if state["pstate"] == "P0":
                break
        return state


def timed_call(
    function: Callable[[], Any], clock_guard: GpuClockGuard
) -> tuple[Any, float, dict[str, Any]]:
    before = clock_guard.wake()
    synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = function()
    synchronize()
    elapsed = time.perf_counter() - started
    return result, elapsed, {
        "before": before,
        "after": clock_guard.read_state(),
        "peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }


def summarize_timings(
    timings: list[float], generated_tokens: int, gpu_states: list[dict[str, Any]]
) -> dict[str, Any]:
    median_seconds = statistics.median(timings)
    return {
        "runs_ms": [round(value * 1000, 3) for value in timings],
        "median_ms": round(median_seconds * 1000, 3),
        "mean_ms": round(statistics.fmean(timings) * 1000, 3),
        "min_ms": round(min(timings) * 1000, 3),
        "max_ms": round(max(timings) * 1000, 3),
        "generated_tokens": generated_tokens,
        "median_tokens_per_second": round(generated_tokens / median_seconds, 3),
        "gpu_states": gpu_states,
    }


def token_digest(token_ids: list[int]) -> str:
    serialized = ",".join(map(str, token_ids)).encode("ascii")
    return hashlib.sha256(serialized).hexdigest()


def benchmark_prompt(
    model: Any,
    tokenizer: Any,
    decoder: CudaGraphPromptLookupDecoder,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    baseline: str,
    warmup_runs: int,
    timed_runs: int,
    allow_baseline_mismatch: bool = False,
) -> dict[str, Any]:
    baseline_ids: list[int] = []
    optimized_result: GenerationResult | None = None
    clock_guard = GpuClockGuard()

    for _ in range(warmup_runs):
        clock_guard.wake()
        baseline_ids = generate_baseline(
            model, tokenizer, input_ids, max_new_tokens, baseline
        )
    for _ in range(warmup_runs):
        clock_guard.wake()
        optimized_result = decoder.generate(input_ids, max_new_tokens)

    if optimized_result is None:
        raise ValueError("warmup_runs must be at least 1")
    optimized_ids = optimized_result.token_ids
    token_identical = baseline_ids == optimized_ids
    if not token_identical and not allow_baseline_mismatch:
        raise RuntimeError(
            "Baseline and optimized token IDs differ; use --allow-baseline-mismatch "
            "to measure a numerically different baseline"
        )

    prompt_length = input_ids.shape[1]
    baseline_timings: list[float] = []
    optimized_timings: list[float] = []
    baseline_gpu_states: list[dict[str, Any]] = []
    optimized_gpu_states: list[dict[str, Any]] = []

    for run in range(timed_runs):
        if run % 2 == 0:
            baseline_value, elapsed, state = timed_call(
                lambda: generate_baseline(
                    model, tokenizer, input_ids, max_new_tokens, baseline
                ),
                clock_guard,
            )
            baseline_timings.append(elapsed)
            baseline_gpu_states.append(state)
            optimized_value, elapsed, state = timed_call(
                lambda: decoder.generate(input_ids, max_new_tokens), clock_guard
            )
            optimized_timings.append(elapsed)
            optimized_gpu_states.append(state)
        else:
            optimized_value, elapsed, state = timed_call(
                lambda: decoder.generate(input_ids, max_new_tokens), clock_guard
            )
            optimized_timings.append(elapsed)
            optimized_gpu_states.append(state)
            baseline_value, elapsed, state = timed_call(
                lambda: generate_baseline(
                    model, tokenizer, input_ids, max_new_tokens, baseline
                ),
                clock_guard,
            )
            baseline_timings.append(elapsed)
            baseline_gpu_states.append(state)
        if baseline_value != baseline_ids or optimized_value.token_ids != optimized_ids:
            raise RuntimeError(
                f"A decoder changed its own output during timed run {run + 1}; "
                "benchmark aborted"
            )

    baseline_summary = summarize_timings(
        baseline_timings, len(baseline_ids) - prompt_length, baseline_gpu_states
    )
    optimized_summary = summarize_timings(
        optimized_timings, len(optimized_ids) - prompt_length, optimized_gpu_states
    )
    speedup = baseline_summary["median_ms"] / optimized_summary["median_ms"]
    return {
        "baseline": baseline_summary,
        "optimized": optimized_summary,
        "input_tokens": prompt_length,
        "speedup": round(speedup, 3),
        "token_identical": token_identical,
        "baseline_output_sha256": token_digest(baseline_ids),
        "optimized_output_sha256": token_digest(optimized_ids),
        "accepted_proposals": optimized_result.accepted_proposals,
        "proposed_tokens": optimized_result.proposed_tokens,
        "acceptance_rate": round(optimized_result.acceptance_rate, 4),
        "graph_replays": optimized_result.graph_replays,
        "bucket_replays": optimized_result.bucket_replays,
        "fallback_replays": optimized_result.fallback_replays,
    }

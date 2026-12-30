import argparse
import json
import math
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from thermotron.benchmark import benchmark_prompt, generate_baseline
from thermotron.decoding import CudaGraphPromptLookupDecoder, DecodingConfig
from thermotron.prompts import DEFAULT_PROMPTS


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-cache-length", type=int, default=512)
    parser.add_argument("--max-proposals", type=int, default=13)
    parser.add_argument("--small-proposals", type=int, default=5)
    parser.add_argument("--max-match-tokens", type=int, default=8)
    parser.add_argument(
        "--prompt",
        action="append",
        help="Prompt to evaluate; repeat for multiple prompts",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        help="UTF-8 file containing prompts separated by blank lines",
    )
    parser.add_argument(
        "--baseline",
        choices=["dynamic", "static", "static-no-compile"],
        default="dynamic",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="thermotron",
        description="Validate and benchmark CUDA Graph prompt-lookup decoding",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser(
        "validate", help="Compare optimized token IDs with Hugging Face greedy decoding"
    )
    add_common_arguments(validate)

    benchmark = subparsers.add_parser(
        "benchmark", help="Run interleaved baseline and optimized latency measurements"
    )
    add_common_arguments(benchmark)
    benchmark.add_argument("--warmup-runs", type=int, default=3)
    benchmark.add_argument("--runs", type=int, default=5)
    benchmark.add_argument(
        "--allow-baseline-mismatch",
        action="store_true",
        help="Benchmark a numerically different HF baseline and record the divergence",
    )
    benchmark.add_argument("--output", type=Path, default=Path("results/benchmark.json"))
    return parser


def select_prompts(arguments: argparse.Namespace) -> list[str]:
    prompts = list(arguments.prompt or [])
    if arguments.prompt_file:
        content = arguments.prompt_file.read_text(encoding="utf-8")
        prompts.extend(block.strip() for block in content.split("\n\n") if block.strip())
    return prompts or list(DEFAULT_PROMPTS)


def load_model_and_tokenizer(model_id: str) -> tuple[Any, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float16,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    return model, tokenizer


def first_difference(expected: list[int], actual: list[int]) -> dict[str, Any]:
    for index, (left, right) in enumerate(zip(expected, actual)):
        if left != right:
            return {"index": index, "baseline": left, "optimized": right}
    return {
        "index": min(len(expected), len(actual)),
        "baseline_length": len(expected),
        "optimized_length": len(actual),
    }


def run_validate(arguments: argparse.Namespace) -> int:
    prompts = select_prompts(arguments)
    model, tokenizer = load_model_and_tokenizer(arguments.model)
    decoder = CudaGraphPromptLookupDecoder(
        model,
        tokenizer,
        DecodingConfig(
            max_proposals=arguments.max_proposals,
            small_proposals=arguments.small_proposals,
            max_match_tokens=arguments.max_match_tokens,
        ),
        max_cache_length=arguments.max_cache_length,
    )

    failures = 0
    for index, prompt in enumerate(prompts, start=1):
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
        baseline_ids = generate_baseline(
            model,
            tokenizer,
            input_ids,
            arguments.max_new_tokens,
            arguments.baseline,
        )
        optimized = decoder.generate(input_ids, arguments.max_new_tokens)
        if baseline_ids == optimized.token_ids:
            generated = len(baseline_ids) - input_ids.shape[1]
            print(
                f"[PASS] prompt {index}/{len(prompts)} | {generated} tokens | "
                f"acceptance {optimized.acceptance_rate:.1%} | "
                f"graph replays {optimized.graph_replays}"
            )
        else:
            failures += 1
            difference = first_difference(baseline_ids, optimized.token_ids)
            print(f"[FAIL] prompt {index}/{len(prompts)} | {difference}")
    print(f"Validated {len(prompts) - failures}/{len(prompts)} prompts")
    return 1 if failures else 0


def run_benchmark(arguments: argparse.Namespace) -> int:
    if arguments.warmup_runs < 1 or arguments.runs < 1:
        raise ValueError("warmup-runs and runs must be at least 1")

    prompts = select_prompts(arguments)
    model, tokenizer = load_model_and_tokenizer(arguments.model)
    config = DecodingConfig(
        max_proposals=arguments.max_proposals,
        small_proposals=arguments.small_proposals,
        max_match_tokens=arguments.max_match_tokens,
    )
    decoder = CudaGraphPromptLookupDecoder(
        model,
        tokenizer,
        config,
        max_cache_length=arguments.max_cache_length,
    )

    results = []
    for index, prompt in enumerate(prompts, start=1):
        print(f"Benchmarking prompt {index}/{len(prompts)}...", flush=True)
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
        result = benchmark_prompt(
            model,
            tokenizer,
            decoder,
            input_ids,
            arguments.max_new_tokens,
            arguments.baseline,
            arguments.warmup_runs,
            arguments.runs,
            arguments.allow_baseline_mismatch,
        )
        result["prompt"] = prompt
        results.append(result)
        baseline = result["baseline"]
        optimized = result["optimized"]
        equality = "token-identical" if result["token_identical"] else "tokens differ"
        print(
            f"  HF {baseline['median_ms']:.1f} ms "
            f"({baseline['median_tokens_per_second']:.1f} tok/s) | "
            f"Thermotron {optimized['median_ms']:.1f} ms "
            f"({optimized['median_tokens_per_second']:.1f} tok/s) | "
            f"{result['speedup']:.2f}x | {equality}"
        )

    speedup = math.exp(statistics.fmean(math.log(item["speedup"]) for item in results))
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": arguments.model,
        "baseline": arguments.baseline,
        "decoding": "greedy",
        "batch_size": 1,
        "max_new_tokens": arguments.max_new_tokens,
        "warmup_runs": arguments.warmup_runs,
        "timed_runs_per_prompt": arguments.runs,
        "allow_baseline_mismatch": arguments.allow_baseline_mismatch,
        "clock_guard": "Wake to P0 before timed calls and record GPU state",
        "decoder_config": {
            "max_proposals": config.max_proposals,
            "small_proposals": config.small_proposals,
            "max_match_tokens": config.max_match_tokens,
            "max_cache_length": arguments.max_cache_length,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
        "prompt_count": len(prompts),
        "geometric_mean_speedup": round(speedup, 3),
        "all_token_identical": all(item["token_identical"] for item in results),
        "results": results,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Geometric mean speedup: {speedup:.2f}x across {len(prompts)} prompts")
    print(f"Saved report to {arguments.output}")
    return 0


def main() -> int:
    arguments = build_parser().parse_args()
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        if arguments.command == "validate":
            return run_validate(arguments)
        if arguments.command == "benchmark":
            return run_benchmark(arguments)
    except (RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

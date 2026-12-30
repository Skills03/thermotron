from dataclasses import dataclass
from typing import Any

import torch
from transformers import StaticCache

from thermotron.suffix_automaton import PromptSuffixAutomaton


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "which",
    "with",
}


@dataclass(frozen=True)
class DecodingConfig:
    max_proposals: int = 13
    small_proposals: int = 5
    max_match_tokens: int = 8

    def __post_init__(self) -> None:
        if self.max_proposals < 1:
            raise ValueError("max_proposals must be positive")
        if not 1 <= self.small_proposals <= self.max_proposals:
            raise ValueError("small_proposals must be between 1 and max_proposals")
        if self.max_match_tokens < 1:
            raise ValueError("max_match_tokens must be positive")

    @property
    def bucket_sizes(self) -> list[int]:
        return sorted({self.small_proposals + 1, self.max_proposals + 1})


@dataclass
class GenerationResult:
    token_ids: list[int]
    accepted_proposals: int
    proposed_tokens: int
    graph_replays: int
    bucket_replays: dict[int, int]
    fallback_replays: int

    @property
    def acceptance_rate(self) -> float:
        if not self.proposed_tokens:
            return 0.0
        return self.accepted_proposals / self.proposed_tokens


@dataclass
class GraphBundle:
    graph: torch.cuda.CUDAGraph
    device_input: torch.Tensor
    device_prediction: torch.Tensor
    host_input: torch.Tensor
    host_prediction: torch.Tensor


class TokenContentGate:
    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.cache: dict[int, bool] = {}

    def is_content_token(self, token_id: int) -> bool:
        if token_id not in self.cache:
            piece = self.tokenizer.decode([token_id]).strip().lower()
            self.cache[token_id] = (
                len(piece) >= 4
                and piece not in STOPWORDS
                and any(character.isalpha() for character in piece)
            )
        return self.cache[token_id]

    def __call__(self, match_tokens: list[int]) -> bool:
        if len(match_tokens) >= 2:
            return True
        return bool(match_tokens and self.is_content_token(match_tokens[0]))


class CudaGraphPromptLookupDecoder:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        config: DecodingConfig | None = None,
        max_cache_length: int = 512,
    ):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.config = config or DecodingConfig()
        self.max_cache_length = max_cache_length
        self.device = next(self.model.parameters()).device
        if self.device.type != "cuda":
            raise ValueError("CudaGraphPromptLookupDecoder requires a CUDA model")
        if max_cache_length < 16:
            raise ValueError("max_cache_length must be at least 16")

        self.dtype = next(self.model.parameters()).dtype
        self.pad_token_id = tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = tokenizer.eos_token_id
        if self.pad_token_id is None:
            self.pad_token_id = 0
        self.eos_token_id = tokenizer.eos_token_id
        self.content_gate = TokenContentGate(tokenizer)
        self.cache = StaticCache(
            config=self.model.config,
            max_batch_size=1,
            max_cache_len=max_cache_length,
            device=self.device,
            dtype=self.dtype,
        )
        self.graphs = {
            size: self._capture_graph(size)
            for size in sorted({1, *self.config.bucket_sizes})
        }

    def _capture_graph(self, token_count: int) -> GraphBundle:
        static_input = torch.ones(
            (1, token_count), dtype=torch.long, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.model(
                    input_ids=static_input,
                    past_key_values=self.cache,
                    use_cache=True,
                )
                self.cache.reset()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self.cache.reset()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = self.model(
                input_ids=static_input,
                past_key_values=self.cache,
                use_cache=True,
            )
            static_prediction = output.logits[0].argmax(dim=-1)
        self.cache.reset()

        return GraphBundle(
            graph=graph,
            device_input=static_input,
            device_prediction=static_prediction,
            host_input=torch.empty(
                (1, token_count), dtype=torch.long, pin_memory=True
            ),
            host_prediction=torch.empty(
                (token_count,), dtype=torch.long, pin_memory=True
            ),
        )

    def _rewind_cache(self, length: int) -> None:
        for layer in self.cache.layers:
            cumulative_length = getattr(layer, "cumulative_length", None)
            if not isinstance(cumulative_length, torch.Tensor):
                raise RuntimeError("Unsupported StaticCache layer implementation")
            cumulative_length.fill_(length)

    @torch.inference_mode()
    def generate(
        self, input_ids: torch.Tensor, max_new_tokens: int
    ) -> GenerationResult:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Only batch size 1 is supported")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")

        prompt_length = input_ids.shape[1]
        required_cache = prompt_length + max_new_tokens + self.config.max_proposals + 1
        if required_cache > self.max_cache_length:
            raise ValueError(
                f"Sequence requires {required_cache} cache positions; "
                f"max_cache_length is {self.max_cache_length}"
            )
        if input_ids.device != self.device:
            input_ids = input_ids.to(self.device)

        prompt_ids = input_ids[0].tolist()
        automaton = PromptSuffixAutomaton(prompt_ids)
        self.cache.reset()
        output = self.model(
            input_ids=input_ids,
            past_key_values=self.cache,
            use_cache=True,
        )
        last_token = int(output.logits[:, -1].argmax(dim=-1).item())
        sequence = [*prompt_ids, last_token]
        generated = 1
        accepted_total = 0
        proposed_total = 0
        graph_replays = 0
        bucket_replays = {size: 0 for size in self.config.bucket_sizes}
        fallback_replays = 0

        while generated < max_new_tokens and last_token != self.eos_token_id:
            remaining = max_new_tokens - generated
            max_proposals = min(self.config.max_proposals, max(0, remaining - 1))
            proposals, match_length = automaton.propose(
                sequence,
                self.config.max_match_tokens,
                max_proposals,
                self.content_gate,
            )
            if match_length == 2:
                proposals = proposals[: self.config.small_proposals]

            if proposals:
                proposal_count = len(proposals)
                bucket_size = next(
                    size
                    for size in self.config.bucket_sizes
                    if size >= proposal_count + 1
                )
                bundle = self.graphs[bucket_size]
                bundle.host_input.fill_(self.pad_token_id)
                bundle.host_input[0, 0] = last_token
                for index, token_id in enumerate(proposals, start=1):
                    bundle.host_input[0, index] = token_id
                bundle.device_input.copy_(bundle.host_input, non_blocking=True)
                bundle.graph.replay()
                bundle.host_prediction.copy_(
                    bundle.device_prediction, non_blocking=False
                )
                predictions = bundle.host_prediction.tolist()
                graph_replays += 1
                bucket_replays[bucket_size] += 1

                new_tokens: list[int] = []
                accepted = proposal_count
                for index, proposal in enumerate(proposals):
                    if predictions[index] == proposal:
                        new_tokens.append(proposal)
                    else:
                        new_tokens.append(predictions[index])
                        accepted = index
                        break
                else:
                    new_tokens.append(predictions[proposal_count])

                proposed_total += proposal_count
                accepted_total += accepted
                for token_id in new_tokens:
                    if generated >= max_new_tokens:
                        break
                    sequence.append(token_id)
                    generated += 1
                    last_token = token_id
                    if token_id == self.eos_token_id:
                        break
                self._rewind_cache(len(sequence) - 1)
                continue

            bundle = self.graphs[1]
            bundle.host_input[0, 0] = last_token
            bundle.device_input.copy_(bundle.host_input, non_blocking=True)
            bundle.graph.replay()
            bundle.host_prediction.copy_(bundle.device_prediction, non_blocking=False)
            last_token = int(bundle.host_prediction[0])
            sequence.append(last_token)
            generated += 1
            graph_replays += 1
            fallback_replays += 1

        return GenerationResult(
            token_ids=sequence,
            accepted_proposals=accepted_total,
            proposed_tokens=proposed_total,
            graph_replays=graph_replays,
            bucket_replays=bucket_replays,
            fallback_replays=fallback_replays,
        )

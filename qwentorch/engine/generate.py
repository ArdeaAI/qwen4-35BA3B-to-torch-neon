"""Autoregressive decoding using Qwen4HybridCache with streaming and sampling controls."""

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from qwentorch.config import GenerateConfig
from qwentorch.data.tokenizer import Tokenizer
from qwentorch.engine.device import resolve_device
from qwentorch.engine.pretrain import load_checkpoint
from qwentorch.model.cache import Qwen4HybridCache
from qwentorch.model.decoder import Qwen4ForCausalLM
from qwentorch.runs import (
    DEFAULT_MODELS_ROOT,
    DEFAULT_RESULTS_ROOT,
    latest_run,
    resolve_run_paths,
)


@dataclass(frozen=True)
class GenerationResult:
    """Structured output returned by `generate_tokens` and `generate_from_run`."""

    prompt: str
    completion: str
    full_text: str
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    stopped_on_eos: bool
    elapsed_sec: float
    tokens_per_sec: float
    run_id: str | None = None


def sample_next_token(
    logits: Tensor,
    *,
    temperature: float,
    top_k: int | None = None,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> int:
    """Sample a single token ID from 1D logits `(vocab_size,)` on CPU for cross-device determinism."""
    if logits.ndim != 1:
        raise ValueError(f"Expected 1D logits of shape (vocab_size,), got {tuple(logits.shape)}.")
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}.")
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be positive when set, got {top_k}.")
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}.")

    logits_cpu = logits.detach().float().cpu()
    if temperature == 0.0:
        return int(torch.argmax(logits_cpu).item())

    scaled = logits_cpu / temperature
    vocab_size = scaled.shape[0]

    if top_k is not None and top_k < vocab_size:
        threshold = torch.topk(scaled, top_k).values[-1]
        scaled = scaled.masked_fill(scaled < threshold, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Shift right by one slot so the highest-probability token is always retained.
        remove_mask = cumulative_probs > top_p
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False

        filtered_sorted = sorted_logits.masked_fill(remove_mask, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf"))
        scaled.scatter_(0, sorted_indices, filtered_sorted)

    probs = F.softmax(scaled, dim=-1)
    sampled = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(sampled.item())


@torch.no_grad()
def generate_tokens(
    model: Qwen4ForCausalLM,
    tokenizer: Tokenizer,
    prompt: str,
    config: GenerateConfig,
    *,
    use_cache: bool = True,
    stop_on_eos: bool = True,
    deterministic_indexer: bool = False,
    on_token: Callable[[str], None] | None = None,
) -> GenerationResult:
    """Generate tokens autoregressively from `prompt` using Qwen4's hybrid cache."""
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_token_id]

    max_context = model.config.max_position_embeddings
    if len(prompt_ids) >= max_context:
        raise ValueError(f"Prompt length ({len(prompt_ids)} tokens) must be strictly less than max_position_embeddings ({max_context}).")

    allowed_new_tokens = min(config.max_new_tokens, max_context - len(prompt_ids))
    generator = torch.Generator(device="cpu").manual_seed(config.seed) if config.seed is not None else None

    was_training = model.training
    model.eval()
    start_time = time.perf_counter()

    generated_ids: list[int] = []
    emitted_text = ""
    stopped_on_eos = False

    try:
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        cache = Qwen4HybridCache() if use_cache else None

        # Prefill prompt in one parallel pass.
        prefill_out = model(
            input_tensor,
            cache=cache,
            use_cache=use_cache,
            deterministic_indexer=deterministic_indexer,
        )
        next_logits = prefill_out.logits[0, -1, :]
        running_ids = input_tensor

        for _ in range(allowed_new_tokens):
            next_token_id = sample_next_token(
                next_logits,
                temperature=config.temperature,
                top_k=config.top_k,
                top_p=config.top_p,
                generator=generator,
            )

            if stop_on_eos and next_token_id == tokenizer.eos_token_id:
                stopped_on_eos = True
                break

            generated_ids.append(next_token_id)
            if on_token is not None:
                decoded_now = tokenizer.decode(generated_ids)
                # Hold back incomplete multi-byte UTF-8 fragments until the next byte arrives.
                if not decoded_now.endswith("\ufffd") and len(decoded_now) > len(emitted_text):
                    on_token(decoded_now[len(emitted_text) :])
                    emitted_text = decoded_now

            if len(generated_ids) >= allowed_new_tokens:
                break

            step_tensor = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
            if use_cache:
                step_out = model(
                    step_tensor,
                    cache=cache,
                    use_cache=True,
                    deterministic_indexer=deterministic_indexer,
                )
            else:
                running_ids = torch.cat((running_ids, step_tensor), dim=1)
                step_out = model(
                    running_ids,
                    use_cache=False,
                    deterministic_indexer=deterministic_indexer,
                )
            next_logits = step_out.logits[0, -1, :]

        completion = tokenizer.decode(generated_ids)
        if on_token is not None and len(completion) > len(emitted_text):
            on_token(completion[len(emitted_text) :])
    finally:
        model.train(was_training)

    elapsed = max(time.perf_counter() - start_time, 1e-6)
    return GenerationResult(
        prompt=prompt,
        completion=completion,
        full_text=prompt + completion,
        prompt_token_ids=tuple(prompt_ids),
        generated_token_ids=tuple(generated_ids),
        stopped_on_eos=stopped_on_eos,
        elapsed_sec=elapsed,
        tokens_per_sec=len(generated_ids) / elapsed,
    )


def generate_from_run(
    prompt: str,
    config: GenerateConfig,
    *,
    run_id: str | None = None,
    models_root: Path = DEFAULT_MODELS_ROOT,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    use_cache: bool = True,
    stop_on_eos: bool = True,
    on_token: Callable[[str], None] | None = None,
) -> GenerationResult:
    """Load the requested (or latest) saved snapshot and generate a completion for `prompt`."""
    if run_id is not None:
        run_paths = resolve_run_paths(run_id, models_root=models_root, results_root=results_root)
    else:
        resolved = latest_run(models_root=models_root, results_root=results_root)
        if resolved is None:
            raise FileNotFoundError(f"No saved runs found under {models_root}/. Run `uv run train` first.")
        run_paths = resolved

    device = resolve_device(config.device)
    model, _, tokenizer, _ = load_checkpoint(run_paths, device=device)
    result = generate_tokens(
        model,
        tokenizer,
        prompt,
        config,
        use_cache=use_cache,
        stop_on_eos=stop_on_eos,
        on_token=on_token,
    )
    return replace(result, run_id=run_paths.run_id)

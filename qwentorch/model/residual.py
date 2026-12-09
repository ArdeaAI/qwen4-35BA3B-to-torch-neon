"""Gated Residual (Hyper-Connections) widening the residual stream into parallel branches."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.config import Qwen4Config
from qwentorch.model.norms import Qwen4RMSNorm


def expand_hyper_streams(hidden_states: Tensor, hc_count: int) -> Tensor:
    """Replicate `(..., hidden_size)` embeddings across `hc_count` parallel residual streams."""
    if hc_count < 1:
        raise ValueError(f"hc_count must be >= 1, got {hc_count}.")
    repeat_factors = (*([1] * (hidden_states.ndim - 1)), hc_count)
    return hidden_states.repeat(*repeat_factors)


def inject_hyper_residual(hyper_input: Tensor, block_output: Tensor, injection_weights: Tensor) -> Tensor:
    """Inject a sublayer output `(..., hidden_size)` back into all `hc_count` parallel streams."""
    expected_hyper_dim = injection_weights.shape[-1] * block_output.shape[-1]
    if hyper_input.shape[-1] != expected_hyper_dim:
        raise ValueError(f"Expected hyper_input last dimension {expected_hyper_dim}, got {hyper_input.shape[-1]}.")
    injection = block_output.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    return hyper_input + injection.flatten(-2)


class Qwen4GatedResidual(nn.Module):
    """Dynamic low-rank hyper-connection mixer and residual injector.

    Qwen4 widens the residual highway from `hidden_size` to `hc_count * hidden_size`.
    Before each attention or MoE sublayer, `prepare()` normalizes each stream
    independently, mixes them via a low-rank gated bottleneck into a single
    `hidden_size` sublayer input, and produces per-stream injection weights in `(0, 2)`
    for writing the sublayer output back into the parallel highway.

    With `use_combine=False`, the module acts as the final stream collapser before `lm_head`.
    """

    def __init__(self, config: Qwen4Config, *, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.hyper_hidden_size = config.hyper_hidden_size

        self.hc_norm = Qwen4RMSNorm(
            self.hyper_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.input_mix_weight_down = nn.Linear(self.hyper_hidden_size, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, self.hyper_hidden_size, bias=False)
        self.block_inject_weight: nn.Linear | None = nn.Linear(self.hyper_hidden_size, self.hc_count, bias=False) if use_combine else None

    def _validate_input(self, hyper_input: Tensor) -> None:
        if hyper_input.shape[-1] != self.hyper_hidden_size:
            raise ValueError(f"Expected {self.hyper_hidden_size} hyper-connection features, got {hyper_input.shape[-1]}.")

    def _compute_mixed_and_normed(self, hyper_input: Tensor) -> tuple[Tensor, Tensor]:
        self._validate_input(hyper_input)
        hyper_normed = self.hc_norm(hyper_input)
        # Dividing by hc_count keeps pre-activations scale-invariant as stream width grows.
        mix_hidden = F.silu(self.input_mix_weight_down(hyper_normed) / self.hc_count)
        mix_gate = torch.sigmoid(self.input_mix_weight_up(mix_hidden)).unflatten(-1, (self.hc_count, self.hidden_size))
        streams_normed = hyper_normed.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed_input = (mix_gate * streams_normed).mean(dim=-2)
        return mixed_input, hyper_normed

    def collapse(self, hyper_input: Tensor) -> Tensor:
        """Mix parallel residual streams down to a single `(..., hidden_size)` tensor."""
        mixed_input, _ = self._compute_mixed_and_normed(hyper_input)
        return mixed_input

    def prepare(self, hyper_input: Tensor) -> tuple[Tensor, Tensor]:
        """Return `(mixed_sublayer_input, injection_weights)` for a decoder sublayer."""
        if self.block_inject_weight is None:
            raise RuntimeError("prepare() requires use_combine=True.")
        mixed_input, hyper_normed = self._compute_mixed_and_normed(hyper_input)
        # 2 * sigmoid(0) == 1.0 gives unit residual injection at zero-centered initialization.
        injection_weights = 2.0 * torch.sigmoid(self.block_inject_weight(hyper_normed) / self.hc_count)
        return mixed_input, injection_weights

    def forward(self, hyper_input: Tensor) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        if self.block_inject_weight is None:
            return self.collapse(hyper_input)
        mixed_input, injection_weights = self.prepare(hyper_input)
        return mixed_input, hyper_input, injection_weights

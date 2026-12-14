"""Pure-PyTorch Qwen4-35B-A3B model components."""

from qwentorch.model.cache import Qwen4HybridCache
from qwentorch.model.decoder import (
    Qwen4CausalLMOutput,
    Qwen4DecoderLayer,
    Qwen4ForCausalLM,
    Qwen4MTPLayer,
    Qwen4TextModel,
    Qwen4TextModelOutput,
)
from qwentorch.model.deltanet import (
    DeltaNetState,
    Qwen4GatedDeltaNet,
    chunk_gated_delta_rule,
    recurrent_gated_delta_rule,
)
from qwentorch.model.gdm import (
    GDMState,
    GradientDeltaMemory,
    chunk_additive_linear_rule,
    recurrent_additive_linear_rule,
)
from qwentorch.model.moe import (
    Qwen4Experts,
    Qwen4MLP,
    Qwen4SparseMoeBlock,
    Qwen4TopKRouter,
    compute_expert_utilization,
    load_balancing_loss_func,
)
from qwentorch.model.norms import Qwen4RMSNorm, Qwen4RMSNormGated
from qwentorch.model.ple import PLELayerState, Qwen4NGramEmbedding, Qwen4PLELayer
from qwentorch.model.qsa import (
    QSACacheState,
    Qwen4QSAIndexer,
    Qwen4SparseAttention,
    build_compression_mask,
    build_selection_mask,
)
from qwentorch.model.residual import Qwen4GatedResidual, expand_hyper_streams, inject_hyper_residual
from qwentorch.model.rope import Qwen4RotaryEmbedding, apply_rotary_pos_emb, rotate_half

__all__ = [
    "DeltaNetState",
    "GDMState",
    "GradientDeltaMemory",
    "PLELayerState",
    "QSACacheState",
    "Qwen4CausalLMOutput",
    "Qwen4DecoderLayer",
    "Qwen4Experts",
    "Qwen4ForCausalLM",
    "Qwen4GatedDeltaNet",
    "Qwen4GatedResidual",
    "Qwen4HybridCache",
    "Qwen4MLP",
    "Qwen4MTPLayer",
    "Qwen4NGramEmbedding",
    "Qwen4PLELayer",
    "Qwen4QSAIndexer",
    "Qwen4RMSNorm",
    "Qwen4RMSNormGated",
    "Qwen4RotaryEmbedding",
    "Qwen4SparseAttention",
    "Qwen4SparseMoeBlock",
    "Qwen4TextModel",
    "Qwen4TextModelOutput",
    "Qwen4TopKRouter",
    "apply_rotary_pos_emb",
    "build_compression_mask",
    "build_selection_mask",
    "chunk_additive_linear_rule",
    "chunk_gated_delta_rule",
    "compute_expert_utilization",
    "expand_hyper_streams",
    "inject_hyper_residual",
    "load_balancing_loss_func",
    "recurrent_additive_linear_rule",
    "recurrent_gated_delta_rule",
    "rotate_half",
]

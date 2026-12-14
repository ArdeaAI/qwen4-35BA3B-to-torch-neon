"""Strongly typed configuration contracts for Qwen4-35B-A3B and local runs."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

LayerType = Literal["linear_attention", "full_attention"]
OutputGateType = Literal["sigmoid", "silu"]
PostTrainStage = Literal["sft", "dpo"]
TokenizerKind = Literal["tiktoken", "char"]
ModelPreset = Literal["qwen4-35b-a3b", "small", "tiny", "micro"]
GDMMode = Literal["none", "gradient_delta", "gradient_additive", "token_delta"]


def build_hybrid_layer_types(num_hidden_layers: int, full_attention_interval: int) -> tuple[LayerType, ...]:
    """Generate the repeating (k-1 linear, 1 full) hybrid attention schedule."""
    if num_hidden_layers <= 0:
        raise ValueError(f"num_hidden_layers must be positive, got {num_hidden_layers}.")
    if full_attention_interval <= 0:
        raise ValueError(f"full_attention_interval must be positive, got {full_attention_interval}.")
    return tuple("full_attention" if (layer_index + 1) % full_attention_interval == 0 else "linear_attention" for layer_index in range(num_hidden_layers))


def parse_positive_steps(value: str) -> int:
    """Parse and validate a positive integer optimizer step count."""
    stripped = value.strip()
    if not stripped or not (stripped.isascii() and stripped.isdigit()):
        raise ValueError(f"steps must be a positive integer, got {value!r}.")
    parsed = int(stripped)
    if parsed <= 0:
        raise ValueError(f"steps must be a positive integer, got {value!r}.")
    return parsed


@dataclass(frozen=True)
class Qwen4Config:
    """Architecture configuration matching Qwen/Qwen4-35B-A3B text_config.

    Default values mirror the official 35B-A3B topology. Use preset classmethods
    (`micro`, `tiny`, `small`, `qwen4_35b_a3b`) to construct validated geometries.
    """

    vocab_size: int = 248_320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    full_attention_interval: int = 4
    layer_types: tuple[LayerType, ...] = ()
    hidden_act: Literal["silu"] = "silu"
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 1_048_576
    bos_token_id: int = 248_044
    eos_token_id: int = 248_044
    pad_token_id: int | None = None

    # Rotary position embeddings (partial RoPE + interleaved MRoPE sections)
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    mrope_interleaved: bool = True
    mrope_section: tuple[int, int, int] | None = (11, 11, 10)

    # Qwen Sparse Attention (full_attention layers)
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    attention_bias: bool = False
    attention_dropout: float = 0.0
    output_gate_type: OutputGateType = "sigmoid"
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4

    # Gated DeltaNet (linear_attention layers)
    linear_conv_kernel_dim: int = 4
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_num_value_heads: int = 32
    linear_value_head_dim: int = 128
    mamba_ssm_dtype: Literal["float32", "bfloat16"] = "float32"

    # Gated Residual / Hyper-Connections
    hc_count: int = 4
    hc_lowrank: int = 256

    # Sparse MoE + Shared Expert
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True
    router_aux_loss_coef: float = 0.001

    # Per-Layer N-gram Embedding (PLE)
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128
    ple_seed: int = 1234

    # Multi-Token Prediction (MTP)
    mtp_num_hidden_layers: int = 1
    mtp_use_dedicated_embeddings: bool = False

    # Opt-in Closed-Form Gradient-Delta Memory (GDM) head (disabled by default)
    gdm_mode: GDMMode = "none"
    gdm_num_key_heads: int | None = None
    gdm_num_value_heads: int | None = None
    gdm_key_head_dim: int | None = None
    gdm_value_head_dim: int | None = None
    gdm_base_loss_weight: float = 0.25
    gdm_chunk_size: int = 64
    gdm_top_k_expectation: int | None = None

    def __post_init__(self) -> None:
        if not self.layer_types:
            object.__setattr__(self, "layer_types", build_hybrid_layer_types(self.num_hidden_layers, self.full_attention_interval))

        self._validate_core_dimensions()
        self._validate_rotary_and_attention()
        self._validate_linear_attention()
        self._validate_residual_and_moe()
        self._validate_ple_and_mtp()
        self._validate_gdm()

    def _validate_core_dimensions(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}.")
        if self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {self.hidden_size}.")
        if self.num_hidden_layers <= 0:
            raise ValueError(f"num_hidden_layers must be positive, got {self.num_hidden_layers}.")
        if self.full_attention_interval <= 0:
            raise ValueError(f"full_attention_interval must be positive, got {self.full_attention_interval}.")
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(f"layer_types length ({len(self.layer_types)}) must equal num_hidden_layers ({self.num_hidden_layers}).")
        invalid_layer_types = [layer_type for layer_type in self.layer_types if layer_type not in ("linear_attention", "full_attention")]
        if invalid_layer_types:
            raise ValueError(f"Unsupported layer_types: {invalid_layer_types}.")
        if self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be positive, got {self.rms_norm_eps}.")
        if self.initializer_range <= 0.0:
            raise ValueError(f"initializer_range must be positive, got {self.initializer_range}.")
        if self.max_position_embeddings <= 0:
            raise ValueError(f"max_position_embeddings must be positive, got {self.max_position_embeddings}.")
        if not (0 <= self.bos_token_id < self.vocab_size):
            raise ValueError(f"bos_token_id ({self.bos_token_id}) must be in [0, {self.vocab_size}).")
        if not (0 <= self.eos_token_id < self.vocab_size):
            raise ValueError(f"eos_token_id ({self.eos_token_id}) must be in [0, {self.vocab_size}).")
        if self.pad_token_id is not None and not (0 <= self.pad_token_id < self.vocab_size):
            raise ValueError(f"pad_token_id ({self.pad_token_id}) must be in [0, {self.vocab_size}).")

    def _validate_rotary_and_attention(self) -> None:
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("Attention head counts must be positive.")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(f"num_attention_heads ({self.num_attention_heads}) must be divisible by num_key_value_heads ({self.num_key_value_heads}).")
        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}.")
        if not (0.0 <= self.attention_dropout < 1.0):
            raise ValueError(f"attention_dropout must be in [0, 1), got {self.attention_dropout}.")
        if self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be positive, got {self.rope_theta}.")
        if not (0.0 < self.partial_rotary_factor <= 1.0):
            raise ValueError(f"partial_rotary_factor must be in (0, 1], got {self.partial_rotary_factor}.")

        rotary_dim = self.rotary_dim
        if rotary_dim <= 0 or rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim (int(head_dim * partial_rotary_factor) = {rotary_dim}) must be a positive even integer.")
        if self.mrope_section is not None:
            if len(self.mrope_section) != 3 or any(section < 0 for section in self.mrope_section):
                raise ValueError(f"mrope_section must be a 3-tuple of non-negative ints, got {self.mrope_section}.")
            if sum(self.mrope_section) != rotary_dim // 2:
                raise ValueError(f"sum(mrope_section) ({sum(self.mrope_section)}) must equal rotary_dim // 2 ({rotary_dim // 2}).")

        if self.indexer_n_heads <= 0:
            raise ValueError(f"indexer_n_heads must be positive, got {self.indexer_n_heads}.")
        if self.indexer_kv_heads != 1:
            raise ValueError(f"Qwen4 QSA indexer requires indexer_kv_heads == 1, got {self.indexer_kv_heads}.")
        if self.indexer_head_dim <= 0:
            raise ValueError(f"indexer_head_dim must be positive, got {self.indexer_head_dim}.")
        if self.indexer_head_dim < rotary_dim:
            raise ValueError(f"indexer_head_dim ({self.indexer_head_dim}) must be >= rotary_dim ({rotary_dim}).")
        if self.indexer_compress_ratio <= 0:
            raise ValueError(f"indexer_compress_ratio must be positive, got {self.indexer_compress_ratio}.")
        if self.indexer_budget < self.indexer_compress_ratio:
            raise ValueError(f"indexer_budget ({self.indexer_budget}) must be >= indexer_compress_ratio ({self.indexer_compress_ratio}).")

    def _validate_linear_attention(self) -> None:
        if self.linear_conv_kernel_dim <= 0:
            raise ValueError(f"linear_conv_kernel_dim must be positive, got {self.linear_conv_kernel_dim}.")
        if self.linear_num_key_heads <= 0 or self.linear_num_value_heads <= 0:
            raise ValueError("Linear attention head counts must be positive.")
        if self.linear_num_value_heads % self.linear_num_key_heads != 0:
            raise ValueError(f"linear_num_value_heads ({self.linear_num_value_heads}) must be divisible by linear_num_key_heads ({self.linear_num_key_heads}).")
        if self.linear_key_head_dim <= 0 or self.linear_value_head_dim <= 0:
            raise ValueError("Linear attention head dimensions must be positive.")

    def _validate_residual_and_moe(self) -> None:
        if self.hc_count < 1:
            raise ValueError(f"hc_count must be >= 1, got {self.hc_count}.")
        if self.hc_lowrank <= 0:
            raise ValueError(f"hc_lowrank must be positive, got {self.hc_lowrank}.")
        if self.num_experts < 1:
            raise ValueError(f"num_experts must be >= 1, got {self.num_experts}.")
        if not (1 <= self.num_experts_per_tok <= self.num_experts):
            raise ValueError(f"num_experts_per_tok ({self.num_experts_per_tok}) must be in [1, {self.num_experts}].")
        if self.moe_intermediate_size <= 0 or self.shared_expert_intermediate_size <= 0:
            raise ValueError("MoE and shared expert intermediate sizes must be positive.")
        if self.router_aux_loss_coef < 0.0:
            raise ValueError(f"router_aux_loss_coef must be non-negative, got {self.router_aux_loss_coef}.")

    def _validate_ple_and_mtp(self) -> None:
        if len(set(self.ple_layer_ids)) != len(self.ple_layer_ids):
            raise ValueError(f"ple_layer_ids must not contain duplicates, got {self.ple_layer_ids}.")
        for layer_id in self.ple_layer_ids:
            if not (1 <= layer_id <= self.num_hidden_layers):
                raise ValueError(f"1-indexed PLE layer id {layer_id} out of range [1, {self.num_hidden_layers}].")
        if self.ple_layer_ids:
            if self.ngram_size < 2:
                raise ValueError(f"ngram_size must be >= 2 when PLE is enabled, got {self.ngram_size}.")
            if self.heads_per_ngram < 1:
                raise ValueError(f"heads_per_ngram must be >= 1, got {self.heads_per_ngram}.")
            if self.ple_embed_dim <= 0:
                raise ValueError(f"ple_embed_dim must be positive, got {self.ple_embed_dim}.")
            if self.ple_embed_dim % self.ple_ngram_heads != 0:
                raise ValueError(f"ple_embed_dim ({self.ple_embed_dim}) must be divisible by (ngram_size - 1) * heads_per_ngram ({self.ple_ngram_heads}).")
            if self.ple_conv_kernel_size <= 0:
                raise ValueError(f"ple_conv_kernel_size must be positive, got {self.ple_conv_kernel_size}.")
            if self.ngram_vocab_size_base <= 0:
                raise ValueError(f"ngram_vocab_size_base must be positive, got {self.ngram_vocab_size_base}.")
            if self.make_ngram_vocab_size_divisible_by <= 0:
                raise ValueError(f"make_ngram_vocab_size_divisible_by must be positive, got {self.make_ngram_vocab_size_divisible_by}.")
            if self.split_ngram_parts <= 0:
                raise ValueError(f"split_ngram_parts must be positive, got {self.split_ngram_parts}.")
        if self.mtp_num_hidden_layers < 0:
            raise ValueError(f"mtp_num_hidden_layers must be >= 0, got {self.mtp_num_hidden_layers}.")

    def _validate_gdm(self) -> None:
        valid_modes = ("none", "gradient_delta", "gradient_additive", "token_delta")
        if self.gdm_mode not in valid_modes:
            raise ValueError(f"Unsupported gdm_mode {self.gdm_mode!r}; expected one of {valid_modes}.")
        if self.gdm_base_loss_weight < 0.0:
            raise ValueError(f"gdm_base_loss_weight must be non-negative, got {self.gdm_base_loss_weight}.")
        if self.gdm_chunk_size <= 0:
            raise ValueError(f"gdm_chunk_size must be positive, got {self.gdm_chunk_size}.")
        if self.gdm_top_k_expectation is not None and self.gdm_top_k_expectation <= 0:
            raise ValueError(f"gdm_top_k_expectation must be positive when set, got {self.gdm_top_k_expectation}.")

        k_heads = self.effective_gdm_num_key_heads
        v_heads = self.effective_gdm_num_value_heads
        k_dim = self.effective_gdm_key_head_dim
        v_dim = self.effective_gdm_value_head_dim
        if k_heads <= 0 or v_heads <= 0:
            raise ValueError("GDM head counts must be positive.")
        if v_heads % k_heads != 0:
            raise ValueError(f"effective_gdm_num_value_heads ({v_heads}) must be divisible by effective_gdm_num_key_heads ({k_heads}).")
        if k_dim <= 0 or v_dim <= 0:
            raise ValueError("GDM head dimensions must be positive.")

    @property
    def effective_gdm_num_key_heads(self) -> int:
        return self.linear_num_key_heads if self.gdm_num_key_heads is None else self.gdm_num_key_heads

    @property
    def effective_gdm_num_value_heads(self) -> int:
        return self.linear_num_value_heads if self.gdm_num_value_heads is None else self.gdm_num_value_heads

    @property
    def effective_gdm_key_head_dim(self) -> int:
        return self.linear_key_head_dim if self.gdm_key_head_dim is None else self.gdm_key_head_dim

    @property
    def effective_gdm_value_head_dim(self) -> int:
        return self.linear_value_head_dim if self.gdm_value_head_dim is None else self.gdm_value_head_dim

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def linear_value_groups(self) -> int:
        return self.linear_num_value_heads // self.linear_num_key_heads

    @property
    def num_linear_layers(self) -> int:
        return sum(1 for layer_type in self.layer_types if layer_type == "linear_attention")

    @property
    def num_full_layers(self) -> int:
        return sum(1 for layer_type in self.layer_types if layer_type == "full_attention")

    @property
    def ple_ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ple_head_dim(self) -> int:
        if not self.ple_layer_ids:
            return 0
        return self.ple_embed_dim // self.ple_ngram_heads

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["layer_types"] = list(self.layer_types)
        payload["ple_layer_ids"] = list(self.ple_layer_ids)
        payload["mrope_section"] = list(self.mrope_section) if self.mrope_section is not None else None
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Qwen4Config":
        normalized = dict(payload)
        if "layer_types" in normalized and normalized["layer_types"] is not None:
            normalized["layer_types"] = tuple(normalized["layer_types"])
        if "ple_layer_ids" in normalized and normalized["ple_layer_ids"] is not None:
            normalized["ple_layer_ids"] = tuple(normalized["ple_layer_ids"])
        if "mrope_section" in normalized and normalized["mrope_section"] is not None:
            normalized["mrope_section"] = tuple(normalized["mrope_section"])
        return cls(**normalized)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "Qwen4Config":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def qwen4_35b_a3b(cls) -> "Qwen4Config":
        """Exact Qwen/Qwen4-35B-A3B text decoder geometry (for meta-device verification)."""
        return cls()

    @classmethod
    def small(cls, *, vocab_size: int = 4096) -> "Qwen4Config":
        """Trainable 8-layer (2x 3:1 macro-block) topology for Apple Silicon experiments."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=256,
            num_hidden_layers=8,
            full_attention_interval=4,
            max_position_embeddings=2048,
            bos_token_id=0,
            eos_token_id=0,
            partial_rotary_factor=0.25,
            mrope_section=(3, 3, 2),
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=32,
            indexer_budget=64,
            indexer_compress_ratio=4,
            linear_conv_kernel_dim=4,
            linear_num_key_heads=4,
            linear_key_head_dim=32,
            linear_num_value_heads=8,
            linear_value_head_dim=32,
            hc_count=4,
            hc_lowrank=64,
            num_experts=16,
            num_experts_per_tok=2,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
            ple_layer_ids=(2,),
            ple_embed_dim=256,
            ple_conv_kernel_size=4,
            ngram_size=3,
            heads_per_ngram=4,
            ngram_vocab_size_base=4096,
            make_ngram_vocab_size_divisible_by=64,
            split_ngram_parts=4,
            mtp_num_hidden_layers=1,
        )

    @classmethod
    def tiny(cls, *, vocab_size: int = 256) -> "Qwen4Config":
        """Fast 4-layer (1x 3:1 macro-block) topology for quick local learning loops."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=128,
            num_hidden_layers=4,
            full_attention_interval=4,
            max_position_embeddings=512,
            bos_token_id=0,
            eos_token_id=0,
            partial_rotary_factor=0.25,
            mrope_section=(3, 3, 2),
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_budget=32,
            indexer_compress_ratio=4,
            linear_conv_kernel_dim=4,
            linear_num_key_heads=4,
            linear_key_head_dim=16,
            linear_num_value_heads=8,
            linear_value_head_dim=16,
            hc_count=4,
            hc_lowrank=32,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            ple_layer_ids=(2,),
            ple_embed_dim=128,
            ple_conv_kernel_size=4,
            ngram_size=3,
            heads_per_ngram=4,
            ngram_vocab_size_base=1024,
            make_ngram_vocab_size_divisible_by=32,
            split_ngram_parts=2,
            mtp_num_hidden_layers=0,
        )

    @classmethod
    def micro(cls, *, vocab_size: int = 64) -> "Qwen4Config":
        """Minimal 4-layer topology exercising every Qwen4 block for fast unit tests."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=32,
            num_hidden_layers=4,
            full_attention_interval=4,
            max_position_embeddings=128,
            bos_token_id=0,
            eos_token_id=0,
            partial_rotary_factor=0.25,
            mrope_section=(2, 1, 1),
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=8,
            indexer_budget=8,
            indexer_compress_ratio=2,
            linear_conv_kernel_dim=4,
            linear_num_key_heads=2,
            linear_key_head_dim=8,
            linear_num_value_heads=4,
            linear_value_head_dim=8,
            hc_count=4,
            hc_lowrank=16,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            ple_layer_ids=(2,),
            ple_embed_dim=32,
            ple_conv_kernel_size=4,
            ngram_size=3,
            heads_per_ngram=2,
            ngram_vocab_size_base=64,
            make_ngram_vocab_size_divisible_by=16,
            split_ngram_parts=1,
            mtp_num_hidden_layers=0,
        )

    @classmethod
    def from_preset(cls, preset: ModelPreset, *, vocab_size: int | None = None) -> "Qwen4Config":
        if preset == "qwen4-35b-a3b":
            if vocab_size is not None:
                raise ValueError("vocab_size override is not supported for the fixed qwen4-35b-a3b reference preset.")
            return cls.qwen4_35b_a3b()
        if preset == "small":
            return cls.small() if vocab_size is None else cls.small(vocab_size=vocab_size)
        if preset == "tiny":
            return cls.tiny() if vocab_size is None else cls.tiny(vocab_size=vocab_size)
        if preset == "micro":
            return cls.micro() if vocab_size is None else cls.micro(vocab_size=vocab_size)
        raise ValueError(f"Unknown model preset: {preset!r}.")


@dataclass(frozen=True)
class PretrainConfig:
    """Hyperparameters and I/O locations for causal pre-training."""

    preset: ModelPreset = "tiny"
    tokenizer: TokenizerKind = "char"
    dataset_path: Path | None = None
    slug: str = "pretrain"
    max_steps: int = 200
    batch_size: int = 8
    sequence_length: int = 128
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_steps: int = 20
    grad_clip_norm: float = 1.0
    eval_interval: int = 25
    save_interval: int = 50
    seed: int = 42
    device: str = "auto"
    gdm_mode: GDMMode = "none"
    gdm_base_loss_weight: float = 0.25

    def __post_init__(self) -> None:
        if isinstance(self.max_steps, bool) or self.max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {self.max_steps}.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}.")
        if self.sequence_length < 2:
            raise ValueError(f"sequence_length must be >= 2, got {self.sequence_length}.")
        if self.learning_rate <= 0.0 or self.min_learning_rate <= 0.0:
            raise ValueError("Learning rates must be positive.")
        if self.min_learning_rate > self.learning_rate:
            raise ValueError(f"min_learning_rate ({self.min_learning_rate}) cannot exceed learning_rate ({self.learning_rate}).")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative, got {self.weight_decay}.")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {self.warmup_steps}.")
        if self.grad_clip_norm < 0.0:
            raise ValueError(f"grad_clip_norm must be non-negative, got {self.grad_clip_norm}.")
        if self.eval_interval <= 0 or self.save_interval <= 0:
            raise ValueError("eval_interval and save_interval must be positive.")
        if self.gdm_mode not in ("none", "gradient_delta", "gradient_additive", "token_delta"):
            raise ValueError(f"Unsupported gdm_mode {self.gdm_mode!r}.")
        if self.gdm_base_loss_weight < 0.0:
            raise ValueError(f"gdm_base_loss_weight must be non-negative, got {self.gdm_base_loss_weight}.")


@dataclass(frozen=True)
class PostTrainConfig:
    """Hyperparameters for SFT and DPO post-training stages."""

    stage: PostTrainStage = "sft"
    base_run_id: str | None = None
    dataset_path: Path | None = None
    slug: str = "posttrain"
    max_steps: int = 100
    batch_size: int = 4
    sequence_length: int = 128
    learning_rate: float = 1e-4
    dpo_beta: float = 0.1
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    eval_interval: int = 20
    save_interval: int = 50
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        if isinstance(self.max_steps, bool) or self.max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {self.max_steps}.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}.")
        if self.sequence_length < 2:
            raise ValueError(f"sequence_length must be >= 2, got {self.sequence_length}.")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}.")
        if self.dpo_beta <= 0.0:
            raise ValueError(f"dpo_beta must be positive, got {self.dpo_beta}.")
        if self.weight_decay < 0.0 or self.grad_clip_norm < 0.0:
            raise ValueError("weight_decay and grad_clip_norm must be non-negative.")
        if self.eval_interval <= 0 or self.save_interval <= 0:
            raise ValueError("eval_interval and save_interval must be positive.")


@dataclass(frozen=True)
class GenerateConfig:
    """Sampling controls for autoregressive text generation."""

    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int | None = 40
    top_p: float = 0.95
    seed: int | None = None
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {self.max_new_tokens}.")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}.")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError(f"top_k must be positive when set, got {self.top_k}.")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}.")

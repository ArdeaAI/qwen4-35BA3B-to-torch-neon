"""Full Qwen4-35B-A3B hybrid decoder, Multi-Token Prediction head, and Causal LM."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.config import LayerType, Qwen4Config
from qwentorch.model.cache import Qwen4HybridCache
from qwentorch.model.deltanet import Qwen4GatedDeltaNet
from qwentorch.model.gdm import GradientDeltaMemory
from qwentorch.model.moe import Qwen4Experts, Qwen4SparseMoeBlock, Qwen4TopKRouter, load_balancing_loss_func
from qwentorch.model.norms import Qwen4RMSNorm, Qwen4RMSNormGated
from qwentorch.model.ple import Qwen4PLELayer
from qwentorch.model.qsa import Qwen4SparseAttention
from qwentorch.model.residual import Qwen4GatedResidual, expand_hyper_streams, inject_hyper_residual
from qwentorch.model.rope import Qwen4RotaryEmbedding


@dataclass(frozen=True)
class Qwen4TextModelOutput:
    """Structured output of the Qwen4 decoder backbone."""

    last_hidden_state: Tensor
    router_logits: tuple[Tensor, ...]
    cache: Qwen4HybridCache | None = None


@dataclass(frozen=True)
class Qwen4CausalLMOutput:
    """Structured output of `Qwen4ForCausalLM` with decomposed training losses."""

    logits: Tensor
    loss: Tensor | None = None
    ce_loss: Tensor | None = None
    aux_loss: Tensor | None = None
    mtp_loss: Tensor | None = None
    router_logits: tuple[Tensor, ...] = ()
    cache: Qwen4HybridCache | None = None
    base_ce_loss: Tensor | None = None


class Qwen4DecoderLayer(nn.Module):
    """Single Qwen4 decoder block: optional PLE + GatedResidual + (GDN | QSA) + Sparse MoE."""

    def __init__(
        self,
        config: Qwen4Config,
        layer_idx: int,
        *,
        layer_type_override: LayerType | None = None,
        enable_ple: bool = True,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type: LayerType = layer_type_override if layer_type_override is not None else config.layer_types[layer_idx]

        self.linear_attn: Qwen4GatedDeltaNet | None = None
        self.self_attn: Qwen4SparseAttention | None = None
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(config, layer_idx=layer_idx)
        else:
            self.self_attn = Qwen4SparseAttention(config, layer_idx=layer_idx)

        self.mlp = Qwen4SparseMoeBlock(config)

        ple_layer_index: int | None = None
        if enable_ple and (layer_idx + 1) in config.ple_layer_ids:
            ple_layer_index = config.ple_layer_ids.index(layer_idx + 1)
        self.ple: Qwen4PLELayer | None = Qwen4PLELayer(config, layer_idx=layer_idx, ple_layer_index=ple_layer_index) if ple_layer_index is not None else None

        self.attn_hyper_connection = Qwen4GatedResidual(config, use_combine=True)
        self.mlp_hyper_connection = Qwen4GatedResidual(config, use_combine=True)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        *,
        attention_mask: Tensor | None = None,
        ple_input_ids: Tensor | None = None,
        cache: Qwen4HybridCache | None = None,
        deterministic_indexer: bool = False,
    ) -> tuple[Tensor, Tensor]:
        step_mask = attention_mask[:, -hidden_states.shape[1] :] if attention_mask is not None else None

        if self.ple is not None:
            if ple_input_ids is None:
                raise ValueError(f"Layer {self.layer_idx + 1} has PLE enabled and requires input_ids.")
            ple_delta, next_ple_state = self.ple(
                hidden_states,
                ple_input_ids,
                attention_mask=step_mask,
                state=cache.get_ple(self.layer_idx) if cache is not None else None,
                return_state=cache is not None,
            )
            if cache is not None and next_ple_state is not None:
                cache.set_ple(self.layer_idx, next_ple_state)
            hidden_states = hidden_states + ple_delta

        attn_input, attn_injection = self.attn_hyper_connection.prepare(hidden_states)
        if self.linear_attn is not None:
            attn_output, next_gdn_state = self.linear_attn(
                attn_input,
                attention_mask=step_mask,
                state=cache.get_deltanet(self.layer_idx) if cache is not None else None,
                return_state=cache is not None,
            )
            if cache is not None and next_gdn_state is not None:
                cache.set_deltanet(self.layer_idx, next_gdn_state)
        else:
            assert self.self_attn is not None
            attn_output, next_qsa_state = self.self_attn(
                attn_input,
                position_embeddings,
                attention_mask=attention_mask,
                state=cache.get_qsa(self.layer_idx) if cache is not None else None,
                return_state=cache is not None,
                deterministic_indexer=deterministic_indexer,
            )
            if cache is not None and next_qsa_state is not None:
                cache.set_qsa(self.layer_idx, next_qsa_state)

        hidden_states = inject_hyper_residual(hidden_states, attn_output, attn_injection)

        mlp_input, mlp_injection = self.mlp_hyper_connection.prepare(hidden_states)
        mlp_output, router_logits = self.mlp(mlp_input)
        hidden_states = inject_hyper_residual(hidden_states, mlp_output, mlp_injection)
        return hidden_states, router_logits


class Qwen4MTPLayer(nn.Module):
    """Single Multi-Token Prediction depth fusing previous hidden states with shifted token embeddings."""

    def __init__(self, config: Qwen4Config, depth_idx: int) -> None:
        super().__init__()
        self.hc_count = config.hc_count
        self.pre_fc_norm_hidden = Qwen4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_embedding = Qwen4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.fc = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.decoder_layer = Qwen4DecoderLayer(
            config,
            layer_idx=config.num_hidden_layers + depth_idx,
            layer_type_override="full_attention",
            enable_ple=False,
        )
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)

    def forward(
        self,
        previous_hidden_states: Tensor,
        next_token_embeddings: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        *,
        attention_mask: Tensor | None = None,
        deterministic_indexer: bool = False,
    ) -> tuple[Tensor, Tensor]:
        fused = self.fc(torch.cat((self.pre_fc_norm_hidden(previous_hidden_states), self.pre_fc_norm_embedding(next_token_embeddings)), dim=-1))
        hyper_states = expand_hyper_streams(fused, self.hc_count)
        hyper_states, router_logits = self.decoder_layer(
            hyper_states,
            position_embeddings,
            attention_mask=attention_mask,
            deterministic_indexer=deterministic_indexer,
        )
        collapsed = self.hyper_connection_mixer.collapse(hyper_states)
        return collapsed, router_logits


class Qwen4TextModel(nn.Module):
    """Qwen4-35B-A3B hybrid 3:1 text decoder backbone."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.layers = nn.ModuleList([Qwen4DecoderLayer(config, layer_idx=idx) for idx in range(config.num_hidden_layers)])
        self.rotary_emb = Qwen4RotaryEmbedding(config)
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)

    def forward(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        cache: Qwen4HybridCache | None = None,
        use_cache: bool = False,
        deterministic_indexer: bool = False,
    ) -> Qwen4TextModelOutput:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must have shape (batch, seq_len), got {tuple(input_ids.shape)}.")

        batch_size, seq_len = input_ids.shape
        active_cache = cache if cache is not None else (Qwen4HybridCache() if use_cache else None)

        if position_ids is None:
            past_tokens = active_cache.seen_tokens if active_cache is not None else 0
            position_ids = torch.arange(past_tokens, past_tokens + seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)

        ple_input_ids = input_ids
        if self.config.ple_layer_ids and attention_mask is not None:
            # Replace padded token positions with EOS so padding never forms spurious n-grams.
            ple_input_ids = torch.where(attention_mask[:, -seq_len:].bool(), input_ids, input_ids.new_full((), self.config.eos_token_id))

        inputs_embeds = self.embed_tokens(input_ids)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden_states = expand_hyper_streams(inputs_embeds, self.config.hc_count)

        all_router_logits: list[Tensor] = []
        for layer in self.layers:
            assert isinstance(layer, Qwen4DecoderLayer)
            hidden_states, router_logits = layer(
                hidden_states,
                position_embeddings,
                attention_mask=attention_mask,
                ple_input_ids=ple_input_ids,
                cache=active_cache,
                deterministic_indexer=deterministic_indexer,
            )
            all_router_logits.append(router_logits)

        last_hidden_state = self.hyper_connection_mixer.collapse(hidden_states)
        if active_cache is not None:
            active_cache.seen_tokens += seq_len

        return Qwen4TextModelOutput(
            last_hidden_state=last_hidden_state,
            router_logits=tuple(all_router_logits),
            cache=active_cache,
        )


class Qwen4ForCausalLM(nn.Module):
    """Qwen4-35B-A3B autoregressive language model with MoE auxiliary and optional MTP losses."""

    def __init__(self, config: Qwen4Config, *, mtp_loss_weight: float = 0.1) -> None:
        super().__init__()
        if mtp_loss_weight < 0.0:
            raise ValueError(f"mtp_loss_weight must be non-negative, got {mtp_loss_weight}.")

        self.config = config
        self.mtp_loss_weight = mtp_loss_weight
        self.model = Qwen4TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.mtp_layers = nn.ModuleList([Qwen4MTPLayer(config, depth_idx=idx) for idx in range(config.mtp_num_hidden_layers)])
        self.gdm: GradientDeltaMemory | None = None

        # Initialize the base architecture before constructing opt-in GDM so baseline and
        # GDM arms share identical initial backbone/head weights under the same RNG seed.
        self.apply(self._init_weights)
        if config.gdm_mode != "none":
            self.gdm = GradientDeltaMemory(config)
            self.gdm.apply(self._init_weights)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, Qwen4RMSNorm):
            nn.init.zeros_(module.weight)
        elif isinstance(module, Qwen4RMSNormGated):
            nn.init.ones_(module.weight)
        elif isinstance(module, Qwen4TopKRouter):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, Qwen4Experts):
            nn.init.normal_(module.gate_up_proj, mean=0.0, std=std)
            nn.init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, Qwen4GatedDeltaNet):
            nn.init.ones_(module.dt_bias)
            with torch.no_grad():
                module.A_log.copy_(torch.empty(module.num_v_heads, device=module.A_log.device).uniform_(0.01, 16.0).log_())
        elif isinstance(module, Qwen4PLELayer):
            nn.init.zeros_(module.conv1d.weight)
        elif isinstance(module, GradientDeltaMemory):
            module.reset_special_parameters()

    def _compute_mtp_loss(
        self,
        base_hidden_states: Tensor,
        input_ids: Tensor,
        labels: Tensor,
        *,
        attention_mask: Tensor | None,
        deterministic_indexer: bool,
    ) -> Tensor | None:
        if not self.mtp_layers:
            return None

        batch_size, seq_len = input_ids.shape
        hidden = base_hidden_states
        mtp_losses: list[Tensor] = []

        for depth_offset, mtp_layer in enumerate(self.mtp_layers, start=1):
            # Depth k predicts token at position (t + 1 + k) from hidden[t] + embed[t + k].
            usable_len = seq_len - depth_offset - 1
            if usable_len <= 0:
                break
            assert isinstance(mtp_layer, Qwen4MTPLayer)
            prev_hidden = hidden[:, :usable_len]
            next_embeds = self.model.embed_tokens(input_ids[:, depth_offset : depth_offset + usable_len])
            mtp_pos = torch.arange(usable_len, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
            mtp_pos_emb = self.model.rotary_emb(prev_hidden, mtp_pos)
            mtp_mask = attention_mask[:, :usable_len] if attention_mask is not None else None

            mtp_hidden, _ = mtp_layer(
                prev_hidden,
                next_embeds,
                mtp_pos_emb,
                attention_mask=mtp_mask,
                deterministic_indexer=deterministic_indexer,
            )
            mtp_logits = self.lm_head(mtp_hidden)
            mtp_targets = labels[:, depth_offset + 1 : depth_offset + 1 + usable_len]
            if (mtp_targets != -100).any():
                depth_loss = F.cross_entropy(mtp_logits.reshape(-1, self.config.vocab_size), mtp_targets.reshape(-1), ignore_index=-100)
                mtp_losses.append(depth_loss)
            hidden = mtp_hidden

        if not mtp_losses:
            return None
        return torch.stack(mtp_losses).mean()

    def forward(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        labels: Tensor | None = None,
        cache: Qwen4HybridCache | None = None,
        use_cache: bool = False,
        deterministic_indexer: bool = False,
    ) -> Qwen4CausalLMOutput:
        backbone_out = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            deterministic_indexer=deterministic_indexer,
        )
        base_logits = self.lm_head(backbone_out.last_hidden_state)
        active_cache = backbone_out.cache

        if self.gdm is not None:
            delta_h, next_gdm_state = self.gdm(
                backbone_out.last_hidden_state,
                input_ids,
                base_logits,
                self.lm_head.weight,
                attention_mask=attention_mask,
                state=active_cache.get_gdm() if active_cache is not None else None,
                return_state=active_cache is not None,
            )
            if active_cache is not None and next_gdm_state is not None:
                active_cache.set_gdm(next_gdm_state)
            logits = self.lm_head(backbone_out.last_hidden_state + delta_h)
        else:
            logits = base_logits

        ce_loss: Tensor | None = None
        base_ce_loss: Tensor | None = None
        aux_loss: Tensor | None = None
        mtp_loss: Tensor | None = None
        total_loss: Tensor | None = None

        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError(f"labels shape {tuple(labels.shape)} must match input_ids shape {tuple(input_ids.shape)}.")
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ce_loss = F.cross_entropy(
                shift_logits.reshape(-1, self.config.vocab_size),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )

            aux_loss = load_balancing_loss_func(
                backbone_out.router_logits,
                num_experts=self.config.num_experts,
                top_k=self.config.num_experts_per_tok,
                attention_mask=attention_mask,
            )
            total_loss = ce_loss + self.config.router_aux_loss_coef * aux_loss

            if self.gdm is not None:
                shift_base_logits = base_logits[:, :-1, :].contiguous()
                base_ce_loss = F.cross_entropy(
                    shift_base_logits.reshape(-1, self.config.vocab_size),
                    shift_labels.reshape(-1),
                    ignore_index=-100,
                )
                if self.config.gdm_base_loss_weight > 0.0:
                    total_loss = total_loss + self.config.gdm_base_loss_weight * base_ce_loss

            mtp_loss = self._compute_mtp_loss(
                backbone_out.last_hidden_state,
                input_ids,
                labels,
                attention_mask=attention_mask,
                deterministic_indexer=deterministic_indexer,
            )
            if mtp_loss is not None:
                total_loss = total_loss + self.mtp_loss_weight * mtp_loss

        return Qwen4CausalLMOutput(
            logits=logits,
            loss=total_loss,
            ce_loss=ce_loss,
            aux_loss=aux_loss,
            mtp_loss=mtp_loss,
            router_logits=backbone_out.router_logits,
            cache=active_cache,
            base_ce_loss=base_ce_loss,
        )

    def parameter_breakdown(self) -> dict[str, int]:
        """Group parameter counts by architectural subsystem (works on `meta` device too)."""
        buckets = {
            "embeddings": 0,
            "lm_head": 0,
            "linear_attention": 0,
            "full_attention_qsa": 0,
            "moe_routed_experts": 0,
            "moe_shared_and_router": 0,
            "gated_residuals": 0,
            "ple_ngram_table": 0,
            "ple_projections": 0,
            "mtp": 0,
            "gdm": 0,
        }
        seen_ids: set[int] = set()
        for name, param in self.named_parameters():
            if id(param) in seen_ids:
                continue
            seen_ids.add(id(param))
            count = param.numel()
            if name.startswith("gdm."):
                buckets["gdm"] += count
            elif name.startswith("mtp_layers."):
                buckets["mtp"] += count
            elif name.startswith("model.embed_tokens."):
                buckets["embeddings"] += count
            elif name.startswith("lm_head."):
                buckets["lm_head"] += count
            elif ".linear_attn." in name:
                buckets["linear_attention"] += count
            elif ".self_attn." in name:
                buckets["full_attention_qsa"] += count
            elif ".mlp.experts." in name:
                buckets["moe_routed_experts"] += count
            elif ".mlp." in name:
                buckets["moe_shared_and_router"] += count
            elif ".ple.ple_embedding." in name:
                buckets["ple_ngram_table"] += count
            elif ".ple." in name:
                buckets["ple_projections"] += count
            else:
                buckets["gated_residuals"] += count

        buckets["base_without_ple_and_mtp"] = sum(v for k, v in buckets.items() if k not in ("ple_ngram_table", "mtp"))
        buckets["total"] = sum(v for k, v in buckets.items() if k != "base_without_ple_and_mtp")
        return buckets

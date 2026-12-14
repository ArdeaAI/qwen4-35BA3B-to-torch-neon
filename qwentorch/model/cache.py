"""Hybrid autoregressive cache coordinating Gated DeltaNet, QSA, and PLE states."""

from dataclasses import dataclass, field

from qwentorch.model.deltanet import DeltaNetState
from qwentorch.model.gdm import GDMState
from qwentorch.model.ple import PLELayerState
from qwentorch.model.qsa import QSACacheState


@dataclass
class Qwen4HybridCache:
    """Stores per-layer incremental decoding states across Qwen4's hybrid stack."""

    deltanet_states: dict[int, DeltaNetState] = field(default_factory=dict)
    qsa_states: dict[int, QSACacheState] = field(default_factory=dict)
    ple_states: dict[int, PLELayerState] = field(default_factory=dict)
    gdm_state: GDMState | None = None
    seen_tokens: int = 0

    def get_deltanet(self, layer_idx: int) -> DeltaNetState | None:
        return self.deltanet_states.get(layer_idx)

    def set_deltanet(self, layer_idx: int, state: DeltaNetState) -> None:
        self.deltanet_states[layer_idx] = state

    def get_qsa(self, layer_idx: int) -> QSACacheState | None:
        return self.qsa_states.get(layer_idx)

    def set_qsa(self, layer_idx: int, state: QSACacheState) -> None:
        self.qsa_states[layer_idx] = state

    def get_ple(self, layer_idx: int) -> PLELayerState | None:
        return self.ple_states.get(layer_idx)

    def set_ple(self, layer_idx: int, state: PLELayerState) -> None:
        self.ple_states[layer_idx] = state

    def get_gdm(self) -> GDMState | None:
        return self.gdm_state

    def set_gdm(self, state: GDMState) -> None:
        self.gdm_state = state

    def reset(self) -> None:
        self.deltanet_states.clear()
        self.qsa_states.clear()
        self.ple_states.clear()
        self.gdm_state = None
        self.seen_tokens = 0

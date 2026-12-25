"""rightlora: Right-Action Exact Online LoRA-FA for Matrix-State Sequence Models."""

from .adapters import (
    RightActionLoRAAdapter,
    RightActionLoRAState,
    RightActionValueLoRA,
    wrap_rightlora,
)
from .cells import (
    ALL_CELL_TYPES,
    GLACell,
    GatedDeltaNetCell,
    Mamba2SSDCell,
    RWKV7Cell,
    RightActionBlock,
    RightActionCell,
    RightActionLM,
    build_right_action_cell,
    canonical_cell_type,
    mLSTMCell,
    rms_norm,
)
from .fast_cpp import (
    accum_lora_grad_cpp,
    is_cpp_available,
    scan_gdn_xi_cpp,
    scan_gla_xi_cpp,
    scan_mamba2_xi_cpp,
    scan_mamba2_xi_lazy_cpp,
    scan_rwkv7_xi_cpp,
    step_gdn_xi_cpp,
    step_gla_xi_cpp,
    step_mamba2_xi_cpp,
    step_rwkv7_xi_cpp,
)
from .verify import (
    rel_err_and_cos,
    verify_bptt_equivalence,
    verify_stacked_bptt_equivalence,
)

__version__ = "0.7.0"

__all__ = [
    "ALL_CELL_TYPES",
    "GLACell",
    "GatedDeltaNetCell",
    "Mamba2SSDCell",
    "RWKV7Cell",
    "RightActionBlock",
    "RightActionCell",
    "RightActionLM",
    "RightActionLoRAAdapter",
    "RightActionLoRAState",
    "RightActionValueLoRA",
    "accum_lora_grad_cpp",
    "build_right_action_cell",
    "canonical_cell_type",
    "is_cpp_available",
    "mLSTMCell",
    "rel_err_and_cos",
    "rms_norm",
    "scan_gdn_xi_cpp",
    "scan_gla_xi_cpp",
    "scan_mamba2_xi_cpp",
    "scan_mamba2_xi_lazy_cpp",
    "scan_rwkv7_xi_cpp",
    "step_gdn_xi_cpp",
    "step_gla_xi_cpp",
    "step_mamba2_xi_cpp",
    "step_rwkv7_xi_cpp",
    "verify_bptt_equivalence",
    "verify_stacked_bptt_equivalence",
    "wrap_rightlora",
]

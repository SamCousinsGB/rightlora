# Fused Triton / Flash-Linear-Attention Plugin Spec

RightLoRA's GPU benchmarks currently use vectorized PyTorch chunkwise matmuls (Section 3.6 of the paper). Fusing the `Xi_t` trace scan into a Triton kernel (for `flash-linear-attention` or `mamba-ssm`) is the cleanest next engineering step.

## Core Idea (Why Fusion Is Cheap)

In chunkwise execution with chunk size `C` (e.g., `C = 64`), the forward pass already computes the key-side intra-chunk operator `M_intra` (Mamba-2 SSD causal decay matrix `L_C * (C_t B_t^T)`, or Gated DeltaNet UT/WY block factors `W_C, U_C`) on SRAM to update `H_t` (`P x k`).

Because `Xi_t` (`r x k`) obeys the exact same right-action recurrence with `z_t = B_r u_t` (`r`) replacing `v_t` (`P`), reusing `M_intra` inside the same Triton kernel computes both `phi_t = Xi_t q_t` (`C x r`) and `Xi_new` (`r x k`) at only **`r / P` extra FLOPs** (`12.5%` at `r = 8, P = 64`), with zero extra HBM round-trips for keys, gates, or decays.

## Proposed Kernel Interface

```python
def chunk_rightlora_ssd_fwd(
    x: Tensor,          # [B, T, H, P] value stream (including A_r z_t bypass)
    z: Tensor,          # [B, T, r]    frozen down-projection z_t = scale * (u_t @ B_r^T)
    dt: Tensor,         # [B, T, H]    step sizes
    A: Tensor,          # [H]          negative decay rates (-exp(A_log))
    B_key: Tensor,      # [B, T, G, K] write keys
    C_qry: Tensor,      # [B, T, G, K] read queries
    H_init: Tensor,     # [B, H, P, K] incoming state
    Xi_init: Tensor,    # [B, H, r, K] incoming RightLoRA trace
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Returns:
      y:      [B, T, H, P] chunk outputs
      phi:    [B, T, H, r] exact sensitivity readouts (phi_t = Xi_t q_t)
      H_out:  [B, H, P, K] updated end-of-chunk state
      Xi_out: [B, H, r, K] updated end-of-chunk trace
    """
```

In backward, given spatial adjoint `grad_y` (`[B, T, H, P]`), the exact fixed-weight LoRA-FA gradient is a single batched GEMM with no temporal recurrence:

```python
grad_A_r = torch.einsum("bthp,bthr->hpr", grad_y, phi)  # [H, P, r]
```

## Acceptance Test for Any Triton PR

1. Match `rightlora.verify_bptt_equivalence` (and `scripts/v7_chunkwise_gpu_bench.py` Part A) across `C in {32, 64, 128}` and `T in {256, 1024, 4096}`:
   - `fp64` max relative L2 error `< 1e-13` (if fp64 supported)
   - `fp32` max relative L2 error `< 1e-5`
   - `bf16` / `fp16` cosine similarity `> 0.999`
2. Hold peak VRAM flat (`O(1)` in `T`) across `T = 512..65,536` on a 48L/64L stack.
3. Beat the vectorized PyTorch chunkwise baseline in `scripts/v7_chunkwise_gpu_bench.py` on wall-clock tok/s.

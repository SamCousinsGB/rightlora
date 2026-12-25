"""
Suite V7-GPU-Chunk: Exact Vectorized Chunkwise Parallel Right-Action Xi_t Scan
(Mamba-2 SSD + Gated DeltaNet UT/WY) & Real AMD Radeon RX 7900 XTX GPU Benchmarks.

Implements:
  Part A: Exact Vectorized Chunkwise Parallel Right-Action Xi_t Scans (C in {32, 64, 128})
          for BOTH:
            1. Mamba-2 SSD chunkwise Xi_t scan (intra-chunk causal decay matrix L_C +
               parallel batched matmul + exact inter-chunk state carryover Xi_{chunk})
            2. Gated DeltaNet chunkwise UT/WY Xi_t scan (Householder block factors W_C, U_C
               via unit lower-triangular solve + dense batched matmuls + inter-chunk carryover)
          Verifies exact mathematical equivalence against BOTH frozen `src/rightlora/` sequential
          Xi_t AND PyTorch autograd Full-BPTT across n=5 held-out seeds (51001..51005),
          T in {256, 1024, 4096}, non-zero A_r init_A_std=0.05 held chunk-fixed:
            - fp64 max rel err < 1e-13
            - fp32 max rel err < 1e-5
          Verified on BOTH CPU and real AMD Radeon RX 7900 XTX GPU (when ROCm GPU is active).

  Part B: Real AMD Radeon RX 7900 XTX (24 GB VRAM) GPU Throughput & Live VRAM Scaling
          (or CPU fallback if no GPU is present) across T in {512, 2048, 8192, 16384} and
          3 full LLM geometries:
            - Mamba-2-130M shape : L=24, D=768,  M=24, P=64, k=128, r=8
            - Mamba-2-1.3B shape : L=48, D=2048, M=64, P=64, k=128, r=8
            - 7B shape           : L=64, D=4096, M=64, P=64, k=128, r=8
          Comparing:
            (a) Sequential PyTorch Xi_t scan on GPU
            (b) Vectorized Chunkwise Parallel Xi_t (C=64) on GPU (streaming O(1) VRAM)
            (c) Vectorized Chunkwise Full-BPTT (C=64) on GPU (O(T) autograd VRAM)
          Plus chunk-size sensitivity sweep C in {32, 64, 128} and CPU AVX2 comparison.

Output: results/v7_chunkwise_gpu_bench.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import torch
import torch.nn.functional as F

from rightlora import (
    build_right_action_cell,
    is_cpp_available,
    rel_err_and_cos,
    scan_gdn_xi_cpp,
    scan_mamba2_xi_cpp,
)

PROTOCOL_PATH = ROOT / "configs" / "protocol_rightlora.json"
OUT_PATH = ROOT / "results" / "v7_chunkwise_gpu_bench.json"

EXACT_SEEDS = [51001, 51002, 51003, 51004, 51005]
EXACT_HORIZONS = [256, 1024, 4096]
CHUNK_SIZES = [32, 64, 128]
GPU_HORIZONS = [512, 2048, 8192, 16384]

LLM_SHAPES = [
    {"name": "Mamba-2-130M", "L": 24, "D": 768, "M": 24, "P": 64, "k": 128, "r": 8},
    {"name": "Mamba-2-1.3B", "L": 48, "D": 2048, "M": 64, "P": 64, "k": 128, "r": 8},
    {"name": "7B-shape", "L": 64, "D": 4096, "M": 64, "P": 64, "k": 128, "r": 8},
]

# ---------------------------------------------------------------------------
# Cached small triangular masks & identity matrices (avoid per-chunk allocs)
# ---------------------------------------------------------------------------
_MASK_CACHE: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
_EYE_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def _get_tril_masks(C: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (C, str(device))
    cached = _MASK_CACHE.get(key)
    if cached is None:
        tril = torch.ones((C, C), dtype=torch.bool, device=device).tril()
        strict_tril = tril.tril(-1)
        cached = (tril, strict_tril)
        _MASK_CACHE[key] = cached
    return cached


def _get_eye(C: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (C, str(device), dtype)
    cached = _EYE_CACHE.get(key)
    if cached is None:
        cached = torch.eye(C, dtype=dtype, device=device)
        _EYE_CACHE[key] = cached
    return cached


def verify_sha256_lock() -> Dict[str, Any]:
    with open(PROTOCOL_PATH, "r", encoding="utf-8") as f:
        proto = json.load(f)
    mismatches = []
    verified = {}
    for rel_path, expected in proto["frozen_sha256"].items():
        actual = hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()
        verified[rel_path] = {"expected": expected, "actual": actual, "match": actual == expected}
        if actual != expected:
            mismatches.append(rel_path)
    if mismatches:
        raise RuntimeError(f"SHA-256 lock verification FAILED for: {mismatches}")
    return {
        "protocol_id": proto["protocol_id"],
        "n_files": len(verified),
        "all_matched": True,
        "files": verified,
    }


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ===========================================================================
# CORE PART A: Exact Vectorized Chunkwise Parallel Right-Action Scans
# ===========================================================================
# 1. Mamba-2 SSD Chunkwise Parallel Scan (exact for both H_t [W=P] and Xi_t [W=r])
#    Recurrence: S_t = lam_t * S_{t-1} + w_t b_t^T,  o_t = S_t q_t + D_skip * w_t
# ===========================================================================
def mamba2_ssd_prepare_chunk(
    lam_c: torch.Tensor,  # [B, M, C]
    b_c: torch.Tensor,    # [B, M, C, k]
    q_c: torch.Tensor,    # [B, M, C, k]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute shared Mamba-2 SSD intra-chunk causal decay matrix & decayed keys.

    Returns:
      M_intra    : [B, M, C, C] = (q_c @ b_c^T) * L_C
      exp_g      : [B, M, C, 1] = exp(cumsum(log lam_c))
      exp_g_last : [B, M, 1, 1] = exp(g_{C-1})
      b_decayed  : [B, M, C, k] = exp(g_{C-1} - g) * b_c
    """
    C = lam_c.shape[-1]
    tril, _ = _get_tril_masks(C, lam_c.device)

    log_lam = torch.log(lam_c)                         # [B, M, C]
    g = torch.cumsum(log_lam, dim=-1)                  # [B, M, C]
    diff = g.unsqueeze(-1) - g.unsqueeze(-2)           # [B, M, C, C], diff[i,j] = g_i - g_j <= 0 for i >= j
    zeros = torch.zeros_like(diff)
    L_C = torch.where(tril, torch.exp(torch.where(tril, diff, zeros)), zeros)

    M_intra = torch.matmul(q_c, b_c.transpose(-1, -2)) * L_C
    exp_g = torch.exp(g).unsqueeze(-1)                 # [B, M, C, 1]
    g_last = g[..., -1:]                               # [B, M, 1]
    exp_g_last = torch.exp(g_last).unsqueeze(-1)       # [B, M, 1, 1]
    b_decayed = torch.exp(g_last - g).unsqueeze(-1) * b_c  # [B, M, C, k]
    return M_intra, exp_g, exp_g_last, b_decayed


def mamba2_ssd_apply_chunk(
    S_prev: torch.Tensor,                              # [B, M, W, k]
    write_c: torch.Tensor,                             # [B, M, C, W] (or [B, 1, C, W])
    q_c: torch.Tensor,                                 # [B, M, C, k]
    ssd_cache: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    D_skip: Optional[torch.Tensor] = None,             # [M]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Mamba-2 SSD chunkwise parallel readout + inter-chunk state update.

    Works identically for state H_t (W=P) and trace Xi_t (W=r).
    Returns:
      out_c : [B, M, C, W]
      S_new : [B, M, W, k]
    """
    M_intra, exp_g, exp_g_last, b_decayed = ssd_cache
    out_inter = exp_g * torch.matmul(q_c, S_prev.transpose(-1, -2))  # [B, M, C, W]
    out_intra = torch.matmul(M_intra, write_c)                       # [B, M, C, W]
    out_c = out_inter + out_intra
    if D_skip is not None:
        out_c = out_c + D_skip.view(1, -1, 1, 1) * write_c
    S_new = exp_g_last * S_prev + torch.matmul(write_c.transpose(-1, -2), b_decayed)
    return out_c, S_new


def chunkwise_mamba2_scan(
    S0: torch.Tensor,                                  # [B, M, W, k]
    write_seq: torch.Tensor,                           # [B, T, M, W] or [B, T, 1, W]
    lam_seq: torch.Tensor,                             # [B, T, M]
    b_seq: torch.Tensor,                               # [B, T, M, k]
    q_seq: torch.Tensor,                               # [B, T, M, k]
    D_skip: Optional[torch.Tensor] = None,             # [M]
    chunk_size: int = 64,
    return_all_outputs: bool = True,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Exact streaming chunkwise parallel Mamba-2 SSD scan over length T.

    Returns (out_seq [B, T, M, W], S_final [B, M, W, k]).
    """
    B, T, M, k = b_seq.shape
    W = write_seq.shape[-1]
    S = S0
    out_chunks: Optional[List[torch.Tensor]] = [] if return_all_outputs else None

    for s in range(0, T, chunk_size):
        e = min(T, s + chunk_size)
        lam_c = lam_seq[:, s:e].transpose(1, 2)        # [B, M, C]
        b_c = b_seq[:, s:e].transpose(1, 2)            # [B, M, C, k]
        q_c = q_seq[:, s:e].transpose(1, 2)            # [B, M, C, k]
        w_c = write_seq[:, s:e].transpose(1, 2)        # [B, M or 1, C, W]
        cache = mamba2_ssd_prepare_chunk(lam_c, b_c, q_c)
        out_c, S = mamba2_ssd_apply_chunk(S, w_c, q_c, cache, D_skip=D_skip)
        if out_chunks is not None:
            out_chunks.append(out_c.transpose(1, 2))   # [B, C, M, W]

    out_seq = torch.cat(out_chunks, dim=1) if out_chunks is not None else None
    return out_seq, S


# ===========================================================================
# 2. Gated DeltaNet Chunkwise UT / WY Householder Parallel Scan
#    (Identical to FlashLinearAttention / Yang et al. 2024 Gated DeltaNet)
#    Recurrence:
#      delta_t = beta_t * (w_t - lam_t * (S_{t-1} @ k_hat_t))
#      S_t     = lam_t * S_{t-1} + delta_t k_hat_t^T
#              = lam_t * S_{t-1} (I - beta_t k_hat_t k_hat_t^T) + beta_t w_t k_hat_t^T
#      o_t     = S_t q_t
#    UT/WY Block Form on chunk of length C:
#      T_C     = I_C + strict_tril(beta_i * exp(g_i - g_j) * (k_i^T k_j))
#      W_C     = T_C^{-1} (beta * exp(g) * K_C)            [B, M, C, k]
#      U_C     = T_C^{-1} (beta * Write_C)                 [B, M, C, W]
#      Delta_C = U_C - W_C @ S_{prev}^T                    [B, M, C, W]
#      Out_C   = exp(g) * (Q_C @ S_{prev}^T) + ((Q_C @ K_C^T) * L_C) @ Delta_C
#      S_new   = exp(g_{C-1}) * S_{prev} + Delta_C^T @ (exp(g_{C-1} - g) * K_C)
# ===========================================================================
def gdn_wy_prepare_chunk(
    lam_c: torch.Tensor,   # [B, M, C]
    beta_c: torch.Tensor,  # [B, M, C]
    khat_c: torch.Tensor,  # [B, M, C, k]
    q_c: torch.Tensor,     # [B, M, C, k]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute UT triangular factor T_C and WY block matrix W_C for a GDN chunk.

    All returned tensors depend ONLY on (lam_c, beta_c, khat_c, q_c), so they are
    computed ONCE and shared across both H_t (width P) and Xi_t (width r).
    """
    C = lam_c.shape[-1]
    tril, strict_tril = _get_tril_masks(C, lam_c.device)
    eye_c = _get_eye(C, lam_c.device, lam_c.dtype)

    log_lam = torch.log(lam_c)                         # [B, M, C]
    g = torch.cumsum(log_lam, dim=-1)                  # [B, M, C]
    diff = g.unsqueeze(-1) - g.unsqueeze(-2)           # [B, M, C, C]
    zeros = torch.zeros_like(diff)
    L_C = torch.where(tril, torch.exp(torch.where(tril, diff, zeros)), zeros)
    L_strict = torch.where(strict_tril, L_C, zeros)

    KK = torch.matmul(khat_c, khat_c.transpose(-1, -2))  # [B, M, C, C]
    T_C = eye_c + (beta_c.unsqueeze(-1) * L_strict) * KK  # unit lower-triangular [B, M, C, C]

    exp_g = torch.exp(g).unsqueeze(-1)                 # [B, M, C, 1]
    K_scaled = (beta_c.unsqueeze(-1) * exp_g) * khat_c # [B, M, C, k]
    W_C = torch.linalg.solve_triangular(T_C, K_scaled, upper=False, unitriangular=True)  # [B, M, C, k]

    QK_L = torch.matmul(q_c, khat_c.transpose(-1, -2)) * L_C  # [B, M, C, C]
    g_last = g[..., -1:]                                      # [B, M, 1]
    exp_g_last = torch.exp(g_last).unsqueeze(-1)              # [B, M, 1, 1]
    K_end = torch.exp(g_last - g).unsqueeze(-1) * khat_c      # [B, M, C, k]
    return T_C, W_C, QK_L, exp_g, exp_g_last, K_end, beta_c.unsqueeze(-1)


def gdn_wy_apply_chunk(
    S_prev: torch.Tensor,                              # [B, M, W, k]
    write_c: torch.Tensor,                             # [B, M, C, W] (or [B, 1, C, W])
    q_c: torch.Tensor,                                 # [B, M, C, k]
    wy_cache: Tuple[torch.Tensor, ...],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Gated DeltaNet WY chunkwise readout + inter-chunk state update.

    Computes U_C = T_C^{-1} (beta * write_c), Delta_C = U_C - W_C @ S_prev^T,
    then dense parallel readout and end-of-chunk state update.
    Works identically for H_t (W=P) and Xi_t (W=r).
    """
    T_C, W_C, QK_L, exp_g, exp_g_last, K_end, beta_u = wy_cache
    V_scaled = beta_u * write_c                        # [B, M, C, W]
    U_C = torch.linalg.solve_triangular(T_C, V_scaled, upper=False, unitriangular=True)  # [B, M, C, W]
    Delta_C = U_C - torch.matmul(W_C, S_prev.transpose(-1, -2))                          # [B, M, C, W]

    out_inter = exp_g * torch.matmul(q_c, S_prev.transpose(-1, -2))                      # [B, M, C, W]
    out_intra = torch.matmul(QK_L, Delta_C)                                              # [B, M, C, W]
    out_c = out_inter + out_intra
    S_new = exp_g_last * S_prev + torch.matmul(Delta_C.transpose(-1, -2), K_end)         # [B, M, W, k]
    return out_c, S_new


def chunkwise_gdn_wy_scan(
    S0: torch.Tensor,                                  # [B, M, W, k]
    write_seq: torch.Tensor,                           # [B, T, M, W] or [B, T, 1, W]
    lam_seq: torch.Tensor,                             # [B, T, M]
    beta_seq: torch.Tensor,                            # [B, T, M]
    khat_seq: torch.Tensor,                            # [B, T, M, k]
    q_seq: torch.Tensor,                               # [B, T, M, k]
    chunk_size: int = 64,
    return_all_outputs: bool = True,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Exact streaming chunkwise parallel Gated DeltaNet UT/WY scan over length T.

    Returns (out_seq [B, T, M, W], S_final [B, M, W, k]).
    """
    B, T, M, k = khat_seq.shape
    S = S0
    out_chunks: Optional[List[torch.Tensor]] = [] if return_all_outputs else None

    for s in range(0, T, chunk_size):
        e = min(T, s + chunk_size)
        lam_c = lam_seq[:, s:e].transpose(1, 2)        # [B, M, C]
        beta_c = beta_seq[:, s:e].transpose(1, 2)      # [B, M, C]
        khat_c = khat_seq[:, s:e].transpose(1, 2)      # [B, M, C, k]
        q_c = q_seq[:, s:e].transpose(1, 2)            # [B, M, C, k]
        w_c = write_seq[:, s:e].transpose(1, 2)        # [B, M or 1, C, W]
        cache = gdn_wy_prepare_chunk(lam_c, beta_c, khat_c, q_c)
        out_c, S = gdn_wy_apply_chunk(S, w_c, q_c, cache)
        if out_chunks is not None:
            out_chunks.append(out_c.transpose(1, 2))   # [B, C, M, W]

    out_seq = torch.cat(out_chunks, dim=1) if out_chunks is not None else None
    return out_seq, S


# ===========================================================================
# End-to-End Single-Cell Chunkwise Online Gradient (for Part A Exactness)
# ===========================================================================
def cell_chunkwise_online_grad(
    cell,
    u_seq: torch.Tensor,       # [1, T, D]
    target: torch.Tensor,      # [1, T, D]
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact chunkwise parallel online LoRA-FA forward + Xi_t trace + grad A_r.

    Streaming chunk-by-chunk: holds only O(C) intermediate activations per chunk
    (zero per-token H_prev history, zero BPTT graph across chunks).
    Returns: (grad_A_r [M, P, r], phi_all [1, T, M, r], Xi_final [1, M, r, k]).
    """
    B, T, _ = u_seq.shape
    device, dtype = u_seq.device, u_seq.dtype
    M, P, k, r = cell.M, cell.P, cell.k, cell.r
    ct = cell.cell_type

    H = torch.zeros((B, M, P, k), dtype=dtype, device=device)
    Xi = torch.zeros((B, M, r, k), dtype=dtype, device=device)
    grad_A_r = torch.zeros_like(cell.A_r)
    phi_chunks: List[torch.Tensor] = []

    A_mat = cell.A_r.detach().reshape(cell.d_inner, r).T
    D_skip = cell.D_skip.detach() if ct == "mamba2_ssd" else None

    for s in range(0, T, chunk_size):
        e = min(T, s + chunk_size)
        C_len = e - s
        u_c = u_seq[:, s:e].detach()
        t_c = target[:, s:e].detach()

        with torch.no_grad():
            z_c = (u_c @ cell.B_r.detach().T) * cell.lora_scale                      # [B, C, r]
            v_c = (u_c @ cell.W_v0.detach().T).view(B, C_len, M, P)
            v_c = v_c + (z_c @ A_mat).view(B, C_len, M, P)
            aux_c = cell._compute_gates_and_kq(u_c)

            q_m = aux_c["q"].transpose(1, 2)                                         # [B, M, C, k]
            v_m = v_c.transpose(1, 2)                                                # [B, M, C, P]
            z_m = z_c.unsqueeze(1)                                                   # [B, 1, C, r]

            if ct == "mamba2_ssd":
                lam_m = aux_c["lam"].transpose(1, 2)                                 # [B, M, C]
                b_m = aux_c["b"].transpose(1, 2)                                     # [B, M, C, k]
                cache = mamba2_ssd_prepare_chunk(lam_m, b_m, q_m)
                o_m, H = mamba2_ssd_apply_chunk(H, v_m, q_m, cache, D_skip=D_skip)
                phi_m, Xi = mamba2_ssd_apply_chunk(Xi, z_m, q_m, cache, D_skip=D_skip)
            elif ct == "gated_deltanet":
                lam_m = aux_c["lam"].transpose(1, 2)
                beta_m = aux_c["beta"].transpose(1, 2)
                khat_m = aux_c["k_hat"].transpose(1, 2)
                cache = gdn_wy_prepare_chunk(lam_m, beta_m, khat_m, q_m)
                o_m, H = gdn_wy_apply_chunk(H, v_m, q_m, cache)
                phi_m, Xi = gdn_wy_apply_chunk(Xi, z_m, q_m, cache)
            else:
                raise ValueError(f"Unsupported cell_type for chunkwise scan: {ct}")

            o_c = o_m.transpose(1, 2)                                                # [B, C, M, P]
            phi_c = phi_m.transpose(1, 2)                                            # [B, C, M, r]
            phi_chunks.append(phi_c)

        # Local spatial readout backward ONLY over chunk C (no recurrence graph!)
        o_var = o_c.detach().requires_grad_(True)
        y_c = cell._output_projection(o_var, u_c)
        loss_c = 0.5 * ((y_c - t_c) ** 2).mean() * (float(C_len) / float(T))
        (g_o_c,) = torch.autograd.grad(loss_c, [o_var])
        grad_A_r.add_(torch.einsum("btmp,btmr->mpr", g_o_c.detach(), phi_c))

    phi_all = torch.cat(phi_chunks, dim=1)
    return grad_A_r, phi_all, Xi


def cell_chunkwise_full_bptt_grad(
    cell,
    u_seq: torch.Tensor,       # [1, T, D]
    target: torch.Tensor,      # [1, T, D]
    chunk_size: int = 64,
) -> torch.Tensor:
    """Differentiable vectorized chunkwise Full-BPTT reference on CPU or GPU."""
    B, T, _ = u_seq.shape
    device, dtype = u_seq.device, u_seq.dtype
    M, P, k, r = cell.M, cell.P, cell.k, cell.r
    ct = cell.cell_type

    cell.zero_grad(set_to_none=True)
    z_seq = (u_seq @ cell.B_r.T) * cell.lora_scale
    v_seq = (u_seq @ cell.W_v0.T).view(B, T, M, P) + (z_seq @ cell.A_r.reshape(cell.d_inner, r).T).view(B, T, M, P)
    aux_seq = cell._compute_gates_and_kq(u_seq)
    H0 = torch.zeros((B, M, P, k), dtype=dtype, device=device)

    if ct == "mamba2_ssd":
        o_seq, _ = chunkwise_mamba2_scan(
            H0, v_seq, aux_seq["lam"], aux_seq["b"], aux_seq["q"],
            D_skip=cell.D_skip, chunk_size=chunk_size, return_all_outputs=True,
        )
    elif ct == "gated_deltanet":
        o_seq, _ = chunkwise_gdn_wy_scan(
            H0, v_seq, aux_seq["lam"], aux_seq["beta"], aux_seq["k_hat"], aux_seq["q"],
            chunk_size=chunk_size, return_all_outputs=True,
        )
    else:
        raise ValueError(ct)

    assert o_seq is not None
    y_seq = cell._output_projection(o_seq, u_seq)
    loss = 0.5 * ((y_seq - target) ** 2).mean()
    loss.backward()
    assert cell.A_r.grad is not None
    return cell.A_r.grad.detach().clone()


# ===========================================================================
# PART A: Exactness Verification Suite (CPU fp64/fp32 + GPU fp32/fp64)
# ===========================================================================
def run_part_a_exactness(device: torch.device, label: str, dtypes: Tuple[str, ...] = ("fp64", "fp32")) -> Dict[str, Any]:
    print(f"\n[Part A | {label}] Verifying exact chunkwise parallel Xi_t (Mamba-2 SSD + GDN WY)...")
    t0 = time.perf_counter()
    D, M, P, k, r = 64, 4, 16, 16, 8
    init_A_std = 0.05

    cells_out: Dict[str, Any] = {}
    all_fp64_pass = True
    all_fp32_pass = True
    all_finite = True

    for ct in ("mamba2_ssd", "gated_deltanet"):
        cells_out[ct] = {}
        for dt_name in dtypes:
            dtype = torch.float64 if dt_name == "fp64" else torch.float32
            tol = 1e-13 if dt_name == "fp64" else 1e-5
            cells_out[ct][dt_name] = {}

            for T in EXACT_HORIZONS:
                per_chunk: Dict[str, List[Dict[str, Any]]] = {str(C): [] for C in CHUNK_SIZES}

                for seed in EXACT_SEEDS:
                    # Build frozen src/rightlora/ cell (non-zero A_r init 0.05 held chunk-fixed)
                    cell = build_right_action_cell(
                        ct,
                        d_model=D,
                        M=M,
                        P=P,
                        k=k,
                        r=r,
                        init_A_std=init_A_std,
                        use_output_block=True,
                        normalize_kq=False,
                        dtype=dtype,
                        seed=seed,
                    ).to(device=device)
                    cell.freeze_base_enable_lora_only()

                    g = torch.Generator().manual_seed(int(seed) + 77)
                    u_seq = (torch.randn((1, T, D), generator=g, dtype=torch.float64) * 0.5).to(dtype=dtype, device=device)
                    target = (torch.randn((1, T, D), generator=g, dtype=torch.float64) * 0.5).to(dtype=dtype, device=device)

                    # Reference 1: Exact PyTorch autograd Full-BPTT via frozen src/rightlora/ forward_parallel
                    cell.zero_grad(set_to_none=True)
                    st0 = cell.init_state(batch_size=1, device=device, dtype=dtype)
                    y_bptt, _ = cell.forward_parallel(u_seq, state=st0, use_lora=True)
                    loss_bptt = 0.5 * ((y_bptt - target) ** 2).mean()
                    loss_bptt.backward()
                    grad_bptt = cell.A_r.grad.detach().clone()

                    # Reference 2: Sequential src/rightlora/ forward_online_scan Xi_t
                    loss_idx = torch.arange(T, dtype=torch.long, device=device)
                    _, st_seq, phi_seq, prev_b, _, _ = cell.forward_online_scan(
                        u_seq,
                        cell.init_state(batch_size=1, device=device, dtype=dtype),
                        loss_indices=loss_idx,
                        use_lora=True,
                        update_xi=True,
                    )
                    Xi_seq_final = st_seq["Xi"].detach()
                    y_sp, o_sp = cell.single_step_spatial(u_seq[0].detach(), prev_b, use_lora=True)
                    loss_sp = 0.5 * ((y_sp - target[0].detach()) ** 2).mean()
                    (g_o_sp,) = torch.autograd.grad(loss_sp, [o_sp])
                    grad_seq = torch.einsum("nmp,nmr->mpr", g_o_sp.detach(), phi_seq[0].detach())

                    # Evaluate Chunkwise Parallel Xi_t for C in {32, 64, 128}
                    for C in CHUNK_SIZES:
                        grad_cw, phi_cw, Xi_cw_final = cell_chunkwise_online_grad(cell, u_seq, target, chunk_size=C)

                        finite_ok = bool(
                            torch.isfinite(grad_cw).all()
                            and torch.isfinite(phi_cw).all()
                            and torch.isfinite(Xi_cw_final).all()
                        )
                        if not finite_ok:
                            all_finite = False

                        rel_bptt, cos_bptt = rel_err_and_cos(grad_cw, grad_bptt)
                        rel_seq, cos_seq = rel_err_and_cos(grad_cw, grad_seq)
                        rel_phi, _ = rel_err_and_cos(phi_cw, phi_seq)
                        rel_xi, _ = rel_err_and_cos(Xi_cw_final, Xi_seq_final)
                        passed = bool(
                            finite_ok
                            and rel_bptt < tol
                            and rel_seq < tol
                            and rel_phi < tol
                            and rel_xi < tol
                        )
                        if dt_name == "fp64" and not passed:
                            all_fp64_pass = False
                        if dt_name == "fp32" and not passed:
                            all_fp32_pass = False

                        per_chunk[str(C)].append(
                            {
                                "seed": seed,
                                "passed": passed,
                                "finite_ok": finite_ok,
                                "rel_err_vs_bptt": rel_bptt,
                                "cos_vs_bptt": cos_bptt,
                                "rel_err_vs_seq_ralora": rel_seq,
                                "cos_vs_seq_ralora": cos_seq,
                                "rel_err_phi_vs_seq": rel_phi,
                                "rel_err_xi_final_vs_seq": rel_xi,
                            }
                        )

                # Aggregate across 5 seeds for each C
                agg_T: Dict[str, Any] = {}
                for C in CHUNK_SIZES:
                    runs = per_chunk[str(C)]
                    agg_T[f"C={C}"] = {
                        "chunk_size": C,
                        "n_seeds": len(runs),
                        "all_passed": all(x["passed"] for x in runs),
                        "all_finite": all(x["finite_ok"] for x in runs),
                        "threshold": tol,
                        "max_rel_err_vs_bptt": float(max(x["rel_err_vs_bptt"] for x in runs)),
                        "mean_rel_err_vs_bptt": float(np.mean([x["rel_err_vs_bptt"] for x in runs])),
                        "min_cos_vs_bptt": float(min(x["cos_vs_bptt"] for x in runs)),
                        "max_rel_err_vs_seq_ralora": float(max(x["rel_err_vs_seq_ralora"] for x in runs)),
                        "max_rel_err_phi_vs_seq": float(max(x["rel_err_phi_vs_seq"] for x in runs)),
                        "max_rel_err_xi_final_vs_seq": float(max(x["rel_err_xi_final_vs_seq"] for x in runs)),
                        "per_seed_rel_err_vs_bptt": [x["rel_err_vs_bptt"] for x in runs],
                    }
                cells_out[ct][dt_name][str(T)] = agg_T

                c64 = agg_T["C=64"]
                print(
                    f"  [{label:4s}] {ct:14s} | {dt_name} | T={T:4d} | "
                    f"C=32:{agg_T['C=32']['max_rel_err_vs_bptt']:.2e} "
                    f"C=64:{c64['max_rel_err_vs_bptt']:.2e} "
                    f"C=128:{agg_T['C=128']['max_rel_err_vs_bptt']:.2e} | "
                    f"phi:{c64['max_rel_err_phi_vs_seq']:.2e} | "
                    f"PASS={all(agg_T[f'C={c}']['all_passed'] for c in CHUNK_SIZES)}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    verdict = {
        "device": label,
        "fp64_lt_1e-13_all_pass": bool(all_fp64_pass) if "fp64" in dtypes else None,
        "fp32_lt_1e-5_all_pass": bool(all_fp32_pass) if "fp32" in dtypes else None,
        "all_finite": all_finite,
        "PASS": bool((all_fp64_pass or "fp64" not in dtypes) and (all_fp32_pass or "fp32" not in dtypes) and all_finite),
        "elapsed_s": round(elapsed, 2),
    }
    return {
        "config": {
            "device": str(device),
            "D": D,
            "M": M,
            "P": P,
            "k": k,
            "r": r,
            "init_A_std": init_A_std,
            "seeds": EXACT_SEEDS,
            "horizons": EXACT_HORIZONS,
            "chunk_sizes": CHUNK_SIZES,
        },
        "cells": cells_out,
        "verdict": verdict,
    }


# ===========================================================================
# PART B: Real AMD Radeon RX 7900 XTX GPU Throughput & Live VRAM Benchmarks
# ===========================================================================
def _time_gpu_fn(
    fn,
    device: torch.device,
    T: int,
    chunk_size: int = 64,
    warmup: int = 2,
    repeats: int = 5,
) -> Dict[str, Any]:
    """Benchmark a GPU (or CPU) callable, returning timing + live peak VRAM MiB."""
    is_cuda = device.type == "cuda"
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        base_alloc = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        base_alloc = 0

    try:
        for _ in range(warmup):
            res = fn()
            _sync_device(device)
            del res

        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            base_alloc = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)

        times_ms: List[float] = []
        finite_ok = True
        for _ in range(repeats):
            _sync_device(device)
            t0 = time.perf_counter()
            res = fn()
            _sync_device(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)
            if isinstance(res, torch.Tensor):
                if not bool(torch.isfinite(res).all()):
                    finite_ok = False
            elif isinstance(res, (tuple, list)):
                for item in res:
                    if isinstance(item, torch.Tensor) and not bool(torch.isfinite(item).all()):
                        finite_ok = False
            del res

        if is_cuda:
            peak_alloc = torch.cuda.max_memory_allocated(device)
            peak_reserved = torch.cuda.max_memory_reserved(device)
        else:
            peak_alloc = 0
            peak_reserved = 0

        med_ms = float(np.median(times_ms))
        n_chunks = max(1.0, float(T) / float(chunk_size))
        return {
            "oom": False,
            "finite_ok": finite_ok,
            "T": int(T),
            "chunk_size": int(chunk_size),
            "median_total_ms": round(med_ms, 4),
            "min_total_ms": round(float(np.min(times_ms)), 4),
            "ms_per_chunk": round(med_ms / n_chunks, 4),
            "us_per_tok": round((med_ms * 1000.0) / float(T), 4),
            "tok_per_sec": round(float(T) / (med_ms / 1000.0), 1),
            "base_vram_MiB": round(base_alloc / (1024.0 ** 2), 3),
            "peak_vram_MiB": round(peak_alloc / (1024.0 ** 2), 3),
            "delta_peak_vram_MiB": round(max(0, peak_alloc - base_alloc) / (1024.0 ** 2), 3),
            "peak_reserved_vram_MiB": round(peak_reserved / (1024.0 ** 2), 3),
        }
    except torch.cuda.OutOfMemoryError as e:
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            props = torch.cuda.get_device_properties(device)
            lim_gib = round(props.total_memory / (1024.0 ** 3), 2)
        else:
            lim_gib = 0.0
        return {
            "oom": True,
            "oom_message": str(e)[:220],
            "vram_limit_GiB": lim_gib,
            "vram_enforced_cap_GiB": round(0.95 * lim_gib, 2),
            "T": int(T),
            "chunk_size": int(chunk_size),
        }


def _sequential_xi_and_h_gpu_chunk(
    ct: str,
    H: torch.Tensor,          # [1, M, P, k]
    Xi: torch.Tensor,         # [1, M, r, k]
    v_c: torch.Tensor,        # [1, C, M, P]
    z_c: torch.Tensor,        # [1, C, r]
    q_c: torch.Tensor,        # [1, C, M, k]
    lam_c: torch.Tensor,      # [1, C, M]
    b_or_khat_c: torch.Tensor,# [1, C, M, k]
    beta_c: Optional[torch.Tensor],
    D_skip: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sequential per-token PyTorch H_t + Xi_t scan over C tokens (exact baseline)."""
    B, C, M, P = v_c.shape
    r = z_c.shape[-1]
    o_c = torch.empty((B, C, M, P), dtype=v_c.dtype, device=v_c.device)
    phi_c = torch.empty((B, C, M, r), dtype=v_c.dtype, device=v_c.device)

    if ct == "mamba2_ssd":
        d_s = D_skip.view(1, M, 1) if D_skip is not None else None
        for t in range(C):
            lt = lam_c[:, t][:, :, None, None]
            bt = b_or_khat_c[:, t].unsqueeze(-2)
            qt = q_c[:, t].unsqueeze(-1)
            vt = v_c[:, t]
            zt = z_c[:, t].unsqueeze(1).expand(B, M, r)
            H = lt * H + vt.unsqueeze(-1) * bt
            Xi = lt * Xi + zt.unsqueeze(-1) * bt
            ot = torch.matmul(H, qt).squeeze(-1)
            phit = torch.matmul(Xi, qt).squeeze(-1)
            if d_s is not None:
                ot = ot + d_s * vt
                phit = phit + d_s * zt
            o_c[:, t] = ot
            phi_c[:, t] = phit
    elif ct == "gated_deltanet":
        assert beta_c is not None
        for t in range(C):
            lt = lam_c[:, t].unsqueeze(-1)
            bt = beta_c[:, t].unsqueeze(-1)
            kt = b_or_khat_c[:, t]
            qt = q_c[:, t].unsqueeze(-1)
            vt = v_c[:, t]
            zt = z_c[:, t].unsqueeze(1).expand(B, M, r)
            Sk = torch.matmul(H, kt.unsqueeze(-1)).squeeze(-1)
            dH = bt * (vt - lt * Sk)
            H = lt.unsqueeze(-1) * H + dH.unsqueeze(-1) * kt.unsqueeze(-2)
            Xik = torch.matmul(Xi, kt.unsqueeze(-1)).squeeze(-1)
            dXi = bt * (zt - lt * Xik)
            Xi = lt.unsqueeze(-1) * Xi + dXi.unsqueeze(-1) * kt.unsqueeze(-2)
            o_c[:, t] = torch.matmul(H, qt).squeeze(-1)
            phi_c[:, t] = torch.matmul(Xi, qt).squeeze(-1)
    else:
        raise ValueError(ct)
    return o_c, phi_c, H, Xi


def run_part_b_gpu_benchmarks(device: torch.device) -> Dict[str, Any]:
    """Run real RX 7900 XTX GPU benchmarks across all 3 LLM shapes & T in {512, 2048, 8192, 16384}."""
    print(f"\n[Part B] Running Real GPU Benchmarks on {torch.cuda.get_device_name(device)} (fp32)...", flush=True)
    dtype = torch.float32
    C_main = 64

    out: Dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(device),
        "vram_total_GiB": round(torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3), 2),
        "dtype": "fp32",
        "chunk_size_main": C_main,
        "horizons": GPU_HORIZONS,
        "llm_shapes": LLM_SHAPES,
        "single_layer_bench": {},
        "chunk_size_sweep_T8192": {},
        "full_multilayer_vram_and_speed": {},
    }

    # -----------------------------------------------------------------------
    # B1: Single-Layer (L=1) Complete Throughput + VRAM Benchmark
    #     across ALL 3 LLM shapes, BOTH Mamba-2 SSD & GDN WY, T in {512, 2048, 8192, 16384}
    #     Arms:
    #       1. seq_pytorch_xi_gpu     (Sequential per-token H + Xi + grad A_r)
    #       2. chunkwise_xi_c64_gpu   (Chunkwise Parallel C=64 H + Xi + grad A_r, O(1) VRAM)
    #       3. chunkwise_xi_only_c64  (Pure Xi_t chunkwise parallel scan C=64 only)
    #       4. seq_xi_only_gpu        (Pure Xi_t sequential scan only)
    #       5. chunkwise_full_bptt    (Differentiable Chunkwise Full-BPTT over all T tokens)
    # -----------------------------------------------------------------------
    for shape in LLM_SHAPES:
        sname = shape["name"]
        L, D, M, P, k, r = shape["L"], shape["D"], shape["M"], shape["P"], shape["k"], shape["r"]
        out["single_layer_bench"][sname] = {"shape": shape, "cells": {}}

        # Reusable chunk-sized streaming input buffers [1, C_main, ...] (strictly O(C) memory!)
        g = torch.Generator(device="cpu").manual_seed(6001 + M + D)
        u_chunk = (torch.randn((1, C_main, D), generator=g) * 0.3).to(device=device, dtype=dtype)
        v0_chunk = (torch.randn((1, M, C_main, P), generator=g) * 0.3).to(device=device, dtype=dtype)
        q_chunk = (torch.randn((1, M, C_main, k), generator=g) * 0.3).to(device=device, dtype=dtype)
        b_chunk = (torch.randn((1, M, C_main, k), generator=g) * 0.3).to(device=device, dtype=dtype)
        kr = torch.randn((1, M, C_main, k), generator=g)
        khat_chunk = (kr / (kr.norm(dim=-1, keepdim=True) + 1e-6)).to(device=device, dtype=dtype)
        lam_chunk = torch.sigmoid(torch.randn((1, M, C_main), generator=g) + 2.5).to(device=device, dtype=dtype)
        beta_chunk = torch.sigmoid(torch.randn((1, M, C_main), generator=g) - 0.5).to(device=device, dtype=dtype)
        tgt_chunk = (torch.randn((1, M, C_main, P), generator=g) * 0.3).to(device=device, dtype=dtype)
        D_skip = (torch.randn((M,), generator=g) * 0.2).to(device=device, dtype=dtype)

        # Seq-layout views [1, C, M, ...]
        v0_seq_c = v0_chunk.transpose(1, 2).contiguous()
        q_seq_c = q_chunk.transpose(1, 2).contiguous()
        b_seq_c = b_chunk.transpose(1, 2).contiguous()
        khat_seq_c = khat_chunk.transpose(1, 2).contiguous()
        lam_seq_c = lam_chunk.transpose(1, 2).contiguous()
        beta_seq_c = beta_chunk.transpose(1, 2).contiguous()
        tgt_seq_c = tgt_chunk.transpose(1, 2).contiguous()

        B_r = (torch.randn((r, D), generator=g) / math.sqrt(D)).to(device=device, dtype=dtype)
        A_r = torch.nn.Parameter((torch.randn((M, P, r), generator=g) * 0.05).to(device=device, dtype=dtype))
        z_chunk_base = (u_chunk @ B_r.T).detach()  # [1, C, r]
        z_m_base = z_chunk_base.unsqueeze(1).contiguous()  # [1, 1, C, r]

        for ct in ("mamba2_ssd", "gated_deltanet"):
            out["single_layer_bench"][sname]["cells"][ct] = {}
            print(f"\n  --- Single-Layer (L=1) | {sname} (M={M}, P={P}, k={k}, r={r}) | {ct} ---", flush=True)

            for T in GPU_HORIZONS:
                n_chunks = T // C_main
                reps = 5 if T <= 8192 else 3
                reps_seq = 3 if T <= 2048 else 2

                # 1. Pure Xi_t Chunkwise Parallel (C=64)
                def fn_pure_cw_xi():
                    with torch.no_grad():
                        Xi = torch.zeros((1, M, r, k), dtype=dtype, device=device)
                        acc = torch.zeros((1, M, C_main, r), dtype=dtype, device=device)
                        for _ in range(n_chunks):
                            if ct == "mamba2_ssd":
                                cache = mamba2_ssd_prepare_chunk(lam_chunk, b_chunk, q_chunk)
                                phi_c, Xi = mamba2_ssd_apply_chunk(Xi, z_m_base, q_chunk, cache, D_skip=D_skip)
                            else:
                                cache = gdn_wy_prepare_chunk(lam_chunk, beta_chunk, khat_chunk, q_chunk)
                                phi_c, Xi = gdn_wy_apply_chunk(Xi, z_m_base, q_chunk, cache)
                            acc = phi_c
                        return Xi, acc

                # 2. Pure Xi_t Sequential PyTorch on GPU
                def fn_pure_seq_xi():
                    with torch.no_grad():
                        Xi = torch.zeros((1, M, r, k), dtype=dtype, device=device)
                        phi_last = torch.empty((1, M, r), dtype=dtype, device=device)
                        bk = b_seq_c if ct == "mamba2_ssd" else khat_seq_c
                        d_s = D_skip.view(1, M, 1) if ct == "mamba2_ssd" else None
                        for _ in range(n_chunks):
                            for t in range(C_main):
                                zt = z_chunk_base[:, t].unsqueeze(1).expand(1, M, r)
                                qt = q_seq_c[:, t].unsqueeze(-1)
                                if ct == "mamba2_ssd":
                                    lt = lam_seq_c[:, t][:, :, None, None]
                                    bt = bk[:, t].unsqueeze(-2)
                                    Xi = lt * Xi + zt.unsqueeze(-1) * bt
                                    phi_last = torch.matmul(Xi, qt).squeeze(-1) + d_s * zt
                                else:
                                    lt = lam_seq_c[:, t].unsqueeze(-1)
                                    bt = beta_seq_c[:, t].unsqueeze(-1)
                                    kt = bk[:, t]
                                    xik = torch.matmul(Xi, kt.unsqueeze(-1)).squeeze(-1)
                                    dxi = bt * (zt - lt * xik)
                                    Xi = lt.unsqueeze(-1) * Xi + dxi.unsqueeze(-1) * kt.unsqueeze(-2)
                                    phi_last = torch.matmul(Xi, qt).squeeze(-1)
                        return Xi, phi_last

                # 3. Full Online Step Chunkwise Parallel (C=64): H + Xi + exact grad A_r
                def fn_e2e_cw_xi():
                    with torch.no_grad():
                        H = torch.zeros((1, M, P, k), dtype=dtype, device=device)
                        Xi = torch.zeros((1, M, r, k), dtype=dtype, device=device)
                        grad_A = torch.zeros_like(A_r)
                        inv_N = 1.0 / float(T * M * P)
                        for _ in range(n_chunks):
                            z_c = u_chunk @ B_r.T
                            z_m = z_c.unsqueeze(1)
                            v_m = v0_chunk + torch.einsum("bcr,mpr->bmcp", z_c, A_r)
                            if ct == "mamba2_ssd":
                                cache = mamba2_ssd_prepare_chunk(lam_chunk, b_chunk, q_chunk)
                                o_m, H = mamba2_ssd_apply_chunk(H, v_m, q_chunk, cache, D_skip=D_skip)
                                phi_m, Xi = mamba2_ssd_apply_chunk(Xi, z_m, q_chunk, cache, D_skip=D_skip)
                            else:
                                cache = gdn_wy_prepare_chunk(lam_chunk, beta_chunk, khat_chunk, q_chunk)
                                o_m, H = gdn_wy_apply_chunk(H, v_m, q_chunk, cache)
                                phi_m, Xi = gdn_wy_apply_chunk(Xi, z_m, q_chunk, cache)
                            g_o = (o_m - tgt_chunk) * inv_N
                            grad_A.add_(torch.einsum("bmcp,bmcr->mpr", g_o, phi_m))
                        return grad_A, H, Xi

                # 4. Full Online Step Sequential PyTorch on GPU: H + Xi + exact grad A_r
                def fn_e2e_seq_xi():
                    with torch.no_grad():
                        H = torch.zeros((1, M, P, k), dtype=dtype, device=device)
                        Xi = torch.zeros((1, M, r, k), dtype=dtype, device=device)
                        grad_A = torch.zeros_like(A_r)
                        inv_N = 1.0 / float(T * M * P)
                        bk = b_seq_c if ct == "mamba2_ssd" else khat_seq_c
                        b_arg = None if ct == "mamba2_ssd" else beta_seq_c
                        d_arg = D_skip if ct == "mamba2_ssd" else None
                        for _ in range(n_chunks):
                            z_c = u_chunk @ B_r.T
                            v_c = v0_seq_c + torch.einsum("bcr,mpr->bcmp", z_c, A_r)
                            o_c, phi_c, H, Xi = _sequential_xi_and_h_gpu_chunk(
                                ct, H, Xi, v_c, z_c, q_seq_c, lam_seq_c, bk, b_arg, d_arg
                            )
                            g_o = (o_c - tgt_seq_c) * inv_N
                            grad_A.add_(torch.einsum("bcmp,bcmr->mpr", g_o, phi_c))
                        return grad_A, H, Xi

                # 5. Differentiable Chunkwise Full-BPTT (C=64) over all T tokens
                def fn_cw_full_bptt():
                    A_r.grad = None
                    H = torch.zeros((1, M, P, k), dtype=dtype, device=device)
                    loss_acc = torch.zeros((), dtype=dtype, device=device)
                    inv_chunks = 1.0 / float(n_chunks)
                    for _ in range(n_chunks):
                        z_c = u_chunk @ B_r.T
                        v_m = v0_chunk + torch.einsum("bcr,mpr->bmcp", z_c, A_r)
                        if ct == "mamba2_ssd":
                            cache = mamba2_ssd_prepare_chunk(lam_chunk, b_chunk, q_chunk)
                            o_m, H = mamba2_ssd_apply_chunk(H, v_m, q_chunk, cache, D_skip=D_skip)
                        else:
                            cache = gdn_wy_prepare_chunk(lam_chunk, beta_chunk, khat_chunk, q_chunk)
                            o_m, H = gdn_wy_apply_chunk(H, v_m, q_chunk, cache)
                        loss_acc = loss_acc + 0.5 * ((o_m - tgt_chunk) ** 2).mean() * inv_chunks
                    loss_acc.backward()
                    return A_r.grad.detach()

                r_pure_cw = _time_gpu_fn(fn_pure_cw_xi, device, T, C_main, warmup=2, repeats=reps)
                r_pure_seq = _time_gpu_fn(fn_pure_seq_xi, device, T, C_main, warmup=1, repeats=reps_seq)
                r_e2e_cw = _time_gpu_fn(fn_e2e_cw_xi, device, T, C_main, warmup=2, repeats=reps)
                r_e2e_seq = _time_gpu_fn(fn_e2e_seq_xi, device, T, C_main, warmup=1, repeats=reps_seq)
                r_bptt = _time_gpu_fn(fn_cw_full_bptt, device, T, C_main, warmup=1, repeats=reps)

                entry = {
                    "pure_xi_chunkwise_c64": r_pure_cw,
                    "pure_xi_sequential": r_pure_seq,
                    "e2e_chunkwise_xi_c64": r_e2e_cw,
                    "e2e_sequential_xi": r_e2e_seq,
                    "chunkwise_full_bptt": r_bptt,
                    "speedup_pure_cw_vs_seq": round(
                        r_pure_seq["median_total_ms"] / max(r_pure_cw["median_total_ms"], 1e-9), 2
                    ),
                    "speedup_e2e_cw_vs_seq": round(
                        r_e2e_seq["median_total_ms"] / max(r_e2e_cw["median_total_ms"], 1e-9), 2
                    ),
                    "speedup_e2e_cw_vs_bptt": (
                        round(r_bptt["median_total_ms"] / max(r_e2e_cw["median_total_ms"], 1e-9), 2)
                        if not r_bptt.get("oom")
                        else None
                    ),
                    "vram_ratio_bptt_over_cw": (
                        round(r_bptt["peak_vram_MiB"] / max(r_e2e_cw["peak_vram_MiB"], 1e-9), 2)
                        if not r_bptt.get("oom")
                        else None
                    ),
                }
                out["single_layer_bench"][sname]["cells"][ct][str(T)] = entry
                bptt_str = (
                    f"{r_bptt['tok_per_sec']:9.0f} tok/s ({r_bptt['peak_vram_MiB']:7.1f} MiB)"
                    if not r_bptt.get("oom")
                    else "OOM"
                )
                print(
                    f"    T={T:5d} | PureXi CW:{r_pure_cw['tok_per_sec']:9.0f} vs Seq:{r_pure_seq['tok_per_sec']:7.0f} ({entry['speedup_pure_cw_vs_seq']:5.1f}x) | "
                    f"E2E CW:{r_e2e_cw['tok_per_sec']:9.0f} tok/s ({r_e2e_cw['peak_vram_MiB']:5.1f} MiB) vs "
                    f"Seq:{r_e2e_seq['tok_per_sec']:7.0f} ({entry['speedup_e2e_cw_vs_seq']:5.1f}x) vs "
                    f"BPTT:{bptt_str}",
                    flush=True,
                )

        del u_chunk, v0_chunk, q_chunk, b_chunk, khat_chunk, lam_chunk, beta_chunk, tgt_chunk, D_skip
        del v0_seq_c, q_seq_c, b_seq_c, khat_seq_c, lam_seq_c, beta_seq_c, tgt_seq_c, B_r, A_r, z_chunk_base, z_m_base
        gc.collect()
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # B2: Chunk-Size Sensitivity Sweep C in {32, 64, 128} at T=8192 (130M & 1.3B/7B head dims)
    # -----------------------------------------------------------------------
    T_sw = 8192
    for shape in (LLM_SHAPES[0], LLM_SHAPES[1]):
        sname = shape["name"]
        D, M, P, k, r = shape["D"], shape["M"], shape["P"], shape["k"], shape["r"]
        out["chunk_size_sweep_T8192"][sname] = {}
        for ct in ("mamba2_ssd", "gated_deltanet"):
            out["chunk_size_sweep_T8192"][sname][ct] = {}
            for C in CHUNK_SIZES:
                g = torch.Generator(device="cpu").manual_seed(7000 + M + C)
                q_c = (torch.randn((1, M, C, k), generator=g) * 0.3).to(device=device, dtype=dtype)
                b_c = (torch.randn((1, M, C, k), generator=g) * 0.3).to(device=device, dtype=dtype)
                kr = torch.randn((1, M, C, k), generator=g)
                kh_c = (kr / (kr.norm(dim=-1, keepdim=True) + 1e-6)).to(device=device, dtype=dtype)
                lam_c = torch.sigmoid(torch.randn((1, M, C), generator=g) + 2.5).to(device=device, dtype=dtype)
                beta_c = torch.sigmoid(torch.randn((1, M, C), generator=g) - 0.5).to(device=device, dtype=dtype)
                z_m = (torch.randn((1, 1, C, r), generator=g) * 0.3).to(device=device, dtype=dtype)
                d_s = (torch.randn((M,), generator=g) * 0.2).to(device=device, dtype=dtype)
                n_ch = T_sw // C

                def fn_sw():
                    with torch.no_grad():
                        Xi = torch.zeros((1, M, r, k), dtype=dtype, device=device)
                        for _ in range(n_ch):
                            if ct == "mamba2_ssd":
                                cache = mamba2_ssd_prepare_chunk(lam_c, b_c, q_c)
                                phi_c, Xi = mamba2_ssd_apply_chunk(Xi, z_m, q_c, cache, D_skip=d_s)
                            else:
                                cache = gdn_wy_prepare_chunk(lam_c, beta_c, kh_c, q_c)
                                phi_c, Xi = gdn_wy_apply_chunk(Xi, z_m, q_c, cache)
                        return Xi, phi_c

                res_sw = _time_gpu_fn(fn_sw, device, T_sw, C, warmup=2, repeats=5)
                out["chunk_size_sweep_T8192"][sname][ct][f"C={C}"] = res_sw
                del q_c, b_c, kh_c, lam_c, beta_c, z_m, d_s
            gc.collect()
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # B3: Full Multi-Layer (L=24 / 48 / 64) Live GPU VRAM & Throughput Scaling
    #     Allocates ALL L layers' distinct live states (H, Xi, A_r, B_r, grad_A_r)
    #     on RX 7900 XTX and compares:
    #       - Streaming Chunkwise Parallel Xi_t (C=64) [FLAT GPU VRAM across T=512..16384!]
    #       - Differentiable Chunkwise Full-BPTT (C=64) [O(L*T) VRAM -> real 24 GB OOM!]
    # -----------------------------------------------------------------------
    print("\n  === Full Multi-Layer (L=24, 48, 64) Live RX 7900 XTX VRAM & Throughput ===", flush=True)
    for shape in LLM_SHAPES:
        sname = shape["name"]
        L, D, M, P, k, r = shape["L"], shape["D"], shape["M"], shape["P"], shape["k"], shape["r"]
        out["full_multilayer_vram_and_speed"][sname] = {"shape": shape, "cells": {}}

        for ct in ("mamba2_ssd", "gated_deltanet"):
            out["full_multilayer_vram_and_speed"][sname]["cells"][ct] = {}
            print(f"\n  --- Full {L}-Layer {sname} (D={D}, M={M}, P={P}, k={k}, r={r}) | {ct} ---", flush=True)

            # Allocate ALL L layers' distinct per-layer states & LoRA adapters in VRAM
            gc.collect()
            torch.cuda.empty_cache()
            g = torch.Generator(device="cpu").manual_seed(9001 + L + M)
            B_r_layers = [(torch.randn((r, D), generator=g) / math.sqrt(D)).to(device=device, dtype=dtype) for _ in range(L)]
            A_r_layers = [
                torch.nn.Parameter((torch.randn((M, P, r), generator=g) * 0.05).to(device=device, dtype=dtype))
                for _ in range(L)
            ]
            D_skip_layers = (
                [(torch.randn((M,), generator=g) * 0.2).to(device=device, dtype=dtype) for _ in range(L)]
                if ct == "mamba2_ssd"
                else [None] * L
            )

            # Compact streaming chunk input template [1, C_main, ...] (strictly O(C)!)
            u_c = (torch.randn((1, C_main, D), generator=g) * 0.3).to(device=device, dtype=dtype)
            v0_c = (torch.randn((1, M, C_main, P), generator=g) * 0.3).to(device=device, dtype=dtype)
            q_c = (torch.randn((1, M, C_main, k), generator=g) * 0.3).to(device=device, dtype=dtype)
            b_c = (torch.randn((1, M, C_main, k), generator=g) * 0.3).to(device=device, dtype=dtype)
            kr = torch.randn((1, M, C_main, k), generator=g)
            khat_c = (kr / (kr.norm(dim=-1, keepdim=True) + 1e-6)).to(device=device, dtype=dtype)
            lam_c = torch.sigmoid(torch.randn((1, M, C_main), generator=g) + 2.5).to(device=device, dtype=dtype)
            beta_c = torch.sigmoid(torch.randn((1, M, C_main), generator=g) - 0.5).to(device=device, dtype=dtype)
            tgt_c = (torch.randn((1, M, C_main, P), generator=g) * 0.3).to(device=device, dtype=dtype)
            v0_seq_c = v0_c.transpose(1, 2).contiguous()
            q_seq_c = q_c.transpose(1, 2).contiguous()
            bk_seq_c = (b_c if ct == "mamba2_ssd" else khat_c).transpose(1, 2).contiguous()
            lam_seq_c = lam_c.transpose(1, 2).contiguous()
            beta_seq_c = beta_c.transpose(1, 2).contiguous()
            tgt_seq_c = tgt_c.transpose(1, 2).contiguous()

            for T in GPU_HORIZONS:
                n_chunks = T // C_main
                reps = 3 if T <= 2048 else 2

                # (a) Full L-layer Streaming Chunkwise Parallel Xi_t (C=64)
                def fn_full_L_cw_xi():
                    with torch.no_grad():
                        H_list = [torch.zeros((1, M, P, k), dtype=dtype, device=device) for _ in range(L)]
                        Xi_list = [torch.zeros((1, M, r, k), dtype=dtype, device=device) for _ in range(L)]
                        grad_list = [torch.zeros_like(A_r_layers[l]) for l in range(L)]
                        inv_N = 1.0 / float(T * M * P * L)
                        for _ in range(n_chunks):
                            for l in range(L):
                                z_c = u_c @ B_r_layers[l].T
                                z_m = z_c.unsqueeze(1)
                                v_m = v0_c + torch.einsum("bcr,mpr->bmcp", z_c, A_r_layers[l])
                                if ct == "mamba2_ssd":
                                    cache = mamba2_ssd_prepare_chunk(lam_c, b_c, q_c)
                                    o_m, H_list[l] = mamba2_ssd_apply_chunk(H_list[l], v_m, q_c, cache, D_skip=D_skip_layers[l])
                                    phi_m, Xi_list[l] = mamba2_ssd_apply_chunk(Xi_list[l], z_m, q_c, cache, D_skip=D_skip_layers[l])
                                else:
                                    cache = gdn_wy_prepare_chunk(lam_c, beta_c, khat_c, q_c)
                                    o_m, H_list[l] = gdn_wy_apply_chunk(H_list[l], v_m, q_c, cache)
                                    phi_m, Xi_list[l] = gdn_wy_apply_chunk(Xi_list[l], z_m, q_c, cache)
                                g_o = (o_m - tgt_c) * inv_N
                                grad_list[l].add_(torch.einsum("bmcp,bmcr->mpr", g_o, phi_m))
                        return grad_list[-1], H_list[-1], Xi_list[-1]

                # (b) Full L-layer Sequential PyTorch Xi_t at T=512 (direct multi-layer speedup check)
                r_seq_L = None
                if T == 512:
                    def fn_full_L_seq_xi():
                        with torch.no_grad():
                            H_list = [torch.zeros((1, M, P, k), dtype=dtype, device=device) for _ in range(L)]
                            Xi_list = [torch.zeros((1, M, r, k), dtype=dtype, device=device) for _ in range(L)]
                            grad_list = [torch.zeros_like(A_r_layers[l]) for l in range(L)]
                            inv_N = 1.0 / float(T * M * P * L)
                            b_arg = None if ct == "mamba2_ssd" else beta_seq_c
                            for _ in range(n_chunks):
                                for l in range(L):
                                    z_c = u_c @ B_r_layers[l].T
                                    v_c = v0_seq_c + torch.einsum("bcr,mpr->bcmp", z_c, A_r_layers[l])
                                    o_c, phi_c, H_list[l], Xi_list[l] = _sequential_xi_and_h_gpu_chunk(
                                        ct, H_list[l], Xi_list[l], v_c, z_c, q_seq_c, lam_seq_c, bk_seq_c, b_arg, D_skip_layers[l]
                                    )
                                    g_o = (o_c - tgt_seq_c) * inv_N
                                    grad_list[l].add_(torch.einsum("bcmp,bcmr->mpr", g_o, phi_c))
                            return grad_list[-1], H_list[-1], Xi_list[-1]
                    r_seq_L = _time_gpu_fn(fn_full_L_seq_xi, device, T, C_main, warmup=1, repeats=2 if L <= 24 else 1)

                # (c) Full L-layer Differentiable Chunkwise Full-BPTT (C=64)
                #     Note: retains autograd graph across all L layers & all T/C chunks until backward().
                def fn_full_L_bptt():
                    for p in A_r_layers:
                        p.grad = None
                    H_list = [torch.zeros((1, M, P, k), dtype=dtype, device=device) for _ in range(L)]
                    loss_total = torch.zeros((), dtype=dtype, device=device)
                    inv_denom = 1.0 / float(n_chunks * L)
                    for _ in range(n_chunks):
                        for l in range(L):
                            z_c = u_c @ B_r_layers[l].T
                            v_m = v0_c + torch.einsum("bcr,mpr->bmcp", z_c, A_r_layers[l])
                            if ct == "mamba2_ssd":
                                cache = mamba2_ssd_prepare_chunk(lam_c, b_c, q_c)
                                o_m, H_list[l] = mamba2_ssd_apply_chunk(H_list[l], v_m, q_c, cache, D_skip=D_skip_layers[l])
                            else:
                                cache = gdn_wy_prepare_chunk(lam_c, beta_c, khat_c, q_c)
                                o_m, H_list[l] = gdn_wy_apply_chunk(H_list[l], v_m, q_c, cache)
                            loss_total = loss_total + 0.5 * ((o_m - tgt_c) ** 2).mean() * inv_denom
                    loss_total.backward()
                    res_g = A_r_layers[-1].grad.detach().clone()
                    for p in A_r_layers:
                        p.grad = None
                    return res_g

                r_cw = _time_gpu_fn(fn_full_L_cw_xi, device, T, C_main, warmup=1, repeats=reps)
                r_bptt = _time_gpu_fn(fn_full_L_bptt, device, T, C_main, warmup=1, repeats=2 if T <= 2048 else 1)

                # Clear any lingering grads after OOM or normal run
                for p in A_r_layers:
                    p.grad = None
                gc.collect()
                torch.cuda.empty_cache()

                vram_ratio = (
                    round(r_bptt["peak_vram_MiB"] / max(r_cw["peak_vram_MiB"], 1e-9), 2)
                    if not r_bptt.get("oom")
                    else None
                )
                spd_ratio = (
                    round(r_bptt["median_total_ms"] / max(r_cw["median_total_ms"], 1e-9), 2)
                    if not r_bptt.get("oom")
                    else None
                )
                spd_vs_seq = (
                    round(r_seq_L["median_total_ms"] / max(r_cw["median_total_ms"], 1e-9), 2)
                    if r_seq_L is not None
                    else None
                )
                out["full_multilayer_vram_and_speed"][sname]["cells"][ct][str(T)] = {
                    "chunkwise_xi_c64": r_cw,
                    "sequential_xi": r_seq_L,
                    "chunkwise_full_bptt": r_bptt,
                    "vram_ratio_bptt_over_cw": vram_ratio,
                    "speedup_cw_vs_bptt": spd_ratio,
                    "speedup_cw_vs_seq": spd_vs_seq,
                }
                seq_msg = f" | Seq: {r_seq_L['tok_per_sec']:5.0f} tok/s ({spd_vs_seq:4.1f}x)" if r_seq_L else ""
                bptt_msg = (
                    f"{r_bptt['peak_vram_MiB']:8.1f} MiB ({vram_ratio:5.1f}x VRAM) | {r_bptt['tok_per_sec']:8.0f} tok/s ({spd_ratio:4.2f}x)"
                    if not r_bptt.get("oom")
                    else f"OOM (> {r_bptt['vram_enforced_cap_GiB']} / {r_bptt['vram_limit_GiB']} GiB VRAM!)"
                )
                print(
                    f"    T={T:5d} | CW-Xi(C=64): {r_cw['peak_vram_MiB']:6.1f} MiB FLAT | "
                    f"{r_cw['tok_per_sec']:8.0f} tok/s ({r_cw['ms_per_chunk']:5.2f} ms/chunk){seq_msg} | "
                    f"Full-BPTT: {bptt_msg}",
                    flush=True,
                )

            del B_r_layers, A_r_layers, D_skip_layers, u_c, v0_c, q_c, b_c, khat_c, lam_c, beta_c, tgt_c
            del v0_seq_c, q_seq_c, bk_seq_c, lam_seq_c, beta_seq_c, tgt_seq_c
            gc.collect()
            torch.cuda.empty_cache()

    return out


# ===========================================================================
# PART C: CPU Comparison (Chunkwise Parallel C=64 vs Sequential PyTorch vs AVX2 C++)
# ===========================================================================
def run_part_c_cpu_comparison() -> Dict[str, Any]:
    """Complementary CPU single-thread benchmark matching Suite V7-1 dims (D=256, M=8, P=32, k=64, r=8)."""
    print("\n[Part C | CPU] Comparing Chunkwise Parallel (C=64) vs Sequential PyTorch vs AVX2 C++ on CPU...", flush=True)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    dtype = torch.float32
    D, M, P, k, r = 256, 8, 32, 64, 8
    C_main = 64
    horizons = [256, 1024, 4096]
    has_cpp = is_cpp_available()

    out: Dict[str, Any] = {
        "config": {"device": "cpu", "threads": 1, "dtype": "fp32", "D": D, "M": M, "P": P, "k": k, "r": r, "chunk_size": C_main},
        "cpp_avx2_available": has_cpp,
        "cells": {},
    }

    for ct in ("mamba2_ssd", "gated_deltanet"):
        out["cells"][ct] = {}
        for T in horizons:
            g = torch.Generator().manual_seed(8801 + T)
            z_seq = torch.randn((1, T, 1, r), generator=g)
            q_seq = torch.randn((1, T, M, k), generator=g)
            b_seq = torch.randn((1, T, M, k), generator=g)
            kr = torch.randn((1, T, M, k), generator=g)
            khat_seq = (kr / (kr.norm(dim=-1, keepdim=True) + 1e-6)).contiguous()
            lam_seq = torch.sigmoid(torch.randn((1, T, M), generator=g) + 2.0)
            beta_seq = torch.sigmoid(torch.randn((1, T, M), generator=g) - 0.5)
            D_skip = torch.randn((M,), generator=g) * 0.2

            z_cpp = z_seq[0, :, 0, :].contiguous()
            q_cpp = q_seq[0].contiguous()
            b_cpp = b_seq[0].contiguous()
            khat_cpp = khat_seq[0].contiguous()
            lam_cpp = lam_seq[0].contiguous()
            beta_cpp = beta_seq[0].contiguous()

            def fn_cw_cpu():
                with torch.no_grad():
                    Xi0 = torch.zeros((1, M, r, k), dtype=dtype)
                    if ct == "mamba2_ssd":
                        return chunkwise_mamba2_scan(Xi0, z_seq, lam_seq, b_seq, q_seq, D_skip=D_skip, chunk_size=C_main)
                    return chunkwise_gdn_wy_scan(Xi0, z_seq, lam_seq, beta_seq, khat_seq, q_seq, chunk_size=C_main)

            def fn_seq_cpu():
                with torch.no_grad():
                    Xi = torch.zeros((M, r, k), dtype=dtype)
                    phi = torch.empty((T, M, r), dtype=dtype)
                    for t in range(T):
                        zt = z_cpp[t].unsqueeze(0).expand(M, r)
                        qt = q_cpp[t].unsqueeze(-1)
                        if ct == "mamba2_ssd":
                            Xi = lam_cpp[t][:, None, None] * Xi + zt.unsqueeze(-1) * b_cpp[t].unsqueeze(-2)
                            phi[t] = torch.matmul(Xi, qt).squeeze(-1) + D_skip[:, None] * zt
                        else:
                            lt = lam_cpp[t].unsqueeze(-1)
                            bt = beta_cpp[t].unsqueeze(-1)
                            kt = khat_cpp[t]
                            xik = torch.matmul(Xi, kt.unsqueeze(-1)).squeeze(-1)
                            dxi = bt * (zt - lt * xik)
                            Xi = lt.unsqueeze(-1) * Xi + dxi.unsqueeze(-1) * kt.unsqueeze(-2)
                            phi[t] = torch.matmul(Xi, qt).squeeze(-1)
                    return phi, Xi

            def fn_cpp_cpu():
                Xi = torch.zeros((M, r, k), dtype=dtype)
                if ct == "mamba2_ssd":
                    return scan_mamba2_xi_cpp(Xi, z_cpp, lam_cpp, b_cpp, q_cpp, D_skip)
                return scan_gdn_xi_cpp(Xi, z_cpp, lam_cpp, beta_cpp, khat_cpp, q_cpp)

            reps = 5 if T <= 1024 else 3
            r_cw = _time_gpu_fn(fn_cw_cpu, device, T, C_main, warmup=1, repeats=reps)
            r_seq = _time_gpu_fn(fn_seq_cpu, device, T, C_main, warmup=1, repeats=3 if T <= 1024 else 2)
            r_cpp = _time_gpu_fn(fn_cpp_cpu, device, T, C_main, warmup=2, repeats=reps) if has_cpp else None

            out["cells"][ct][str(T)] = {
                "chunkwise_c64_cpu": r_cw,
                "seq_pytorch_cpu": r_seq,
                "cpp_avx2_cpu": r_cpp,
                "speedup_cw_vs_seq_cpu": round(r_seq["median_total_ms"] / max(r_cw["median_total_ms"], 1e-9), 2),
                "speedup_cpp_vs_cw_cpu": (
                    round(r_cw["median_total_ms"] / max(r_cpp["median_total_ms"], 1e-9), 2) if r_cpp else None
                ),
            }
            cpp_s = f" | AVX2 C++: {r_cpp['us_per_tok']:6.2f} us/tok" if r_cpp else ""
            print(
                f"  [CPU] {ct:14s} | T={T:4d} | CW(C=64): {r_cw['us_per_tok']:6.2f} us/tok | "
                f"SeqPy: {r_seq['us_per_tok']:6.2f} us/tok ({out['cells'][ct][str(T)]['speedup_cw_vs_seq_cpu']:5.2f}x){cpp_s}",
                flush=True,
            )

    torch.set_num_threads(prev_threads)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="V7 Exact Chunkwise Parallel Xi_t Scan & AMD RX 7900 XTX GPU Benchmark")
    parser.add_argument("--skip-gpu", action="store_true", help="Run CPU-only even if GPU is available")
    parser.add_argument("--out", type=str, default=str(OUT_PATH), help="Output JSON path")
    args = parser.parse_args()

    t_global = time.perf_counter()
    print("=" * 96, flush=True)
    print("V7 CHUNKWISE PARALLEL RIGHT-ACTION Xi_t SCAN & REAL AMD RX 7900 XTX GPU BENCHMARK", flush=True)
    print("=" * 96, flush=True)

    sha_before = verify_sha256_lock()
    print(f"[Lock] Verified {sha_before['n_files']}/6 frozen SHA-256 hashes ({sha_before['protocol_id']}).", flush=True)

    gpu_available = bool(torch.cuda.is_available() and not args.skip_gpu)
    if gpu_available:
        # Enforce the true physical 24 GB VRAM ceiling (preventing Windows WDDM host-RAM spill)
        torch.cuda.set_per_process_memory_fraction(0.95, device=0)
    gpu_total_gib = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3), 2) if gpu_available else None
    )
    env_info: Dict[str, Any] = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "cuda_version": getattr(torch.version, "cuda", None),
        "gpu_available": gpu_available,
        "gpu_name": torch.cuda.get_device_name(0) if gpu_available else None,
        "gpu_vram_GiB": gpu_total_gib,
        "gpu_vram_enforced_cap_GiB": round(0.95 * gpu_total_gib, 2) if gpu_total_gib is not None else None,
        "cpp_avx2_available": is_cpp_available(),
    }
    print(f"[Env] {env_info}", flush=True)

    # Part A1: Exactness on CPU (fp64 < 1e-13, fp32 < 1e-5)
    part_a_cpu = run_part_a_exactness(torch.device("cpu"), label="CPU", dtypes=("fp64", "fp32"))

    # Part A2 + Part B: Real RX 7900 XTX GPU Exactness + Benchmarks
    part_a_gpu = None
    part_b_gpu = None
    if gpu_available:
        gpu_dev = torch.device("cuda:0")
        part_a_gpu = run_part_a_exactness(gpu_dev, label="GPU", dtypes=("fp64", "fp32"))
        part_b_gpu = run_part_b_gpu_benchmarks(gpu_dev)

    # Part C: Complementary CPU benchmark (Chunkwise vs Sequential PyTorch vs AVX2 C++)
    part_c_cpu = run_part_c_cpu_comparison()

    # Final SHA-256 verification
    sha_after = verify_sha256_lock()
    total_elapsed = time.perf_counter() - t_global

    all_passed = bool(
        part_a_cpu["verdict"]["PASS"]
        and (part_a_gpu["verdict"]["PASS"] if part_a_gpu is not None else True)
        and sha_after["all_matched"]
    )

    result = {
        "suite": "V7-Chunkwise-GPU",
        "environment": env_info,
        "sha256_lock_start": sha_before,
        "sha256_lock_end": sha_after,
        "part_a_exactness_cpu": part_a_cpu,
        "part_a_exactness_gpu": part_a_gpu,
        "part_b_gpu_benchmarks": part_b_gpu,
        "part_c_cpu_comparison": part_c_cpu,
        "overall_verdict": {
            "all_exactness_passed": all_passed,
            "sha256_6_of_6_intact": sha_after["all_matched"],
            "gpu_executed_on_rx7900xtx": bool(gpu_available and "7900 XTX" in str(env_info["gpu_name"])),
            "total_elapsed_s": round(total_elapsed, 2),
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 96, flush=True)
    print(f"DONE in {total_elapsed:.1f}s | Saved: {out_path}", flush=True)
    print(f"Overall Verdict: {result['overall_verdict']}", flush=True)
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()

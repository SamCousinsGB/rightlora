#!/usr/bin/env python3
"""Live GPU Online Adaptation of Real 48-Layer Mamba-2-1.3B on AMD Radeon RX 7900 XTX.

End-to-end joint proof on real 48-layer pretrained `state-spaces/mamba2-1.3b` (1.344B unique
params, L=48, D=2048, M=64, P=64, K=128) running natively on AMD Radeon RX 7900 XTX (24 GB
VRAM, ROCm 7.2.1 + PyTorch 2.9.1+rocm7.2.1), streaming genuinely long unmodified 8,192-token
Basque Wikipedia articles (`data/pretrained_v7/datasets_ood8k/`, max_16gram_overlap=0):

  Step 0: GPU Parity & Precision Gate:
    - Verify 6/6 SHA-256 frozen `src/rightlora/` lock & corpus manifest.
    - Load `Mamba-2-1.3B` in mixed precision (`bf16` linear/embedding weights + `fp32` residuals,
      norms, conv1d, SSM state `H_t`, persistent trace `Xi_t`, `A_r`, `B_r`, and Adam moments).
    - Verify checkpoint sanity on GPU ("The Eiffel tower is in the city of" -> ' Paris').
    - Verify `fp32` parity of top-layer L47 chunkwise `RightLoRA` (`C=32`, `T=64` = 2 chunks,
      non-zero `init_A_std=0.05`) vs exact GPU autograd Full-BPTT (`rel_err < 1e-5`).
    - Verify ALL-48-layer `fp32` parity of `Mamba2ChunkedSpatialSSM` (`rightlora_xi`, `d0_online`)
      and differentiable chunkwise SSD (`tbptt_w4`, `tbptt_w16`) vs exact sequential token-by-token
      reference on GPU (`rel_err < 1e-5`).

  Step 1: Independent Per-Arm Dev-Article LR Tuning (`dev_wiki_eu_ai`, `T=8,192`, `accum=32`, `C=32`):
    - Independently sweep `lr in [1e-4, 2e-4, 5e-4, 1e-3]` for:
        `d0_online`, `tbptt_w4`, `tbptt_w32`, `rightlora_xi`
      selecting each arm's OWN best LR strictly by lowest dev `overall_nll` (zero test leakage).
    - Run 1-article dev comparison of SVD-initialized frozen `B_r` (top-r right singular vectors of
      each layer's pretrained `in_proj` value slice `W_v`, unit-norm rows, zero extra trace RAM)
      vs random frozen `B_r` at `rightlora_xi`'s selected LR.

  Step 2: Locked Held-Out Real GPU Streaming Evaluation (`n=10` unseen 8,192-token Basque articles):
    - Evaluate all 6 arms on RX 7900 XTX (`torch.cuda.reset_peak_memory_stats()` per run):
        1. `frozen`
        2. `d0_online` (dev-optimal LR)
        3. `tbptt_w4` (dev-optimal LR, exact 4-token GPU autograd window)
        4. `tbptt_w32` (dev-optimal LR, exact 32-token GPU autograd chunk)
        5. `rightlora_xi` (dev-optimal LR, chunkwise `C=32` persistent `Xi_t`, random frozen `B_r`)
        6. `rightlora_xi_svdB` (same dev-optimal LR, SVD-initialized frozen `B_r`)
    - Record NLL/PPL (Overall, H1, H2, Q1..Q4, Octiles), wall time, tok/s, peak allocated &
      reserved VRAM (MiB), max|A_r|, finiteness, and exact paired t-test, exact Wilcoxon
      signed-rank, Cohen's d_z, and Holm-Bonferroni FWER across all pairwise comparisons.

  Step 3: Live 1.3B GPU VRAM Scaling Ladder (`T=8,192`, physical VRAM cap 22.5 GiB):
    - Measure live peak GPU VRAM on real 48-layer `Mamba-2-1.3B` (`bf16` weights + `fp32` states)
      for `rightlora_xi (C=32)` across `T in [128, 512, 2048, 8192]` (FLAT O(1) VRAM) vs
      sub-chunked `TBPTT` (`C_sub = min(w, 32)`) across
      `w in [4, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]` until physical 22.5 GiB OOM!

Outputs:
  - results/v7_gpu_1b_live_adapt.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Keep CPU threads minimal so sibling CPU workers experience zero contention
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F

torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from rightlora import RightActionValueLoRA, is_cpp_available

PROTOCOL_PATH = REPO_ROOT / "configs" / "protocol_rightlora.json"
DATA_DIR = REPO_ROOT / "data" / "pretrained_v7"
OOD8K_DIR = DATA_DIR / "datasets_ood8k"
MANIFEST_PATH = OOD8K_DIR / "manifest.json"
MAMBA2_1B_CKPT = DATA_DIR / "mamba2_1.3b" / "pytorch_model.bin"
MAMBA2_TOK = DATA_DIR / "mamba2_130m" / "tokenizer.json"
OUT_PATH = REPO_ROOT / "results" / "v7_gpu_1b_live_adapt.json"

SPEC: Dict[str, Any] = {
    "name": "mamba2_1.3b",
    "hf_repo": "state-spaces/mamba2-1.3b",
    "checkpoint": "pytorch_model.bin",
    "L": 48,
    "D": 2048,
    "d_inner": 4096,
    "conv_dim": 4352,
    "M": 64,
    "P": 64,
    "K": 128,
    "V": 50288,
    "params_total": 1446747136,
    "params_unique": 1343757312,
}

T_LEN = 8192
RANK = 8
ALPHA = 8.0
ACCUM = 32
CHUNK_SIZE = 32
GRAD_CLIP = 5.0
DEV_SEED = 35001
DEV_LR_GRID = [1e-4, 2e-4, 5e-4, 1e-3]
DEV_LR_EXTEND_UP = [2e-3, 3e-3, 5e-3, 1e-2, 2e-2]
DEV_LR_EXTEND_DOWN = [5e-5, 2e-5]
VRAM_CAP_GIB = 22.5

# Cached causal triangular masks on GPU
_TRIL_CACHE: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_tril_masks(C: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (C, str(device))
    cached = _TRIL_CACHE.get(key)
    if cached is None:
        tril = torch.ones((C, C), dtype=torch.bool, device=device).tril()
        strict_tril = tril.tril(-1)
        cached = (tril, strict_tril)
        _TRIL_CACHE[key] = cached
    return cached


# =============================================================================
# Integrity, Tokenizer, and JSON Utilities
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_protocol_sha256() -> Dict[str, Any]:
    with open(PROTOCOL_PATH, "r", encoding="utf-8") as f:
        proto = json.load(f)
    checks: Dict[str, Any] = {}
    all_ok = True
    for rel, expected in proto["frozen_sha256"].items():
        actual = sha256_file(REPO_ROOT / rel)
        ok = actual == expected
        if not ok:
            all_ok = False
        checks[rel] = {"expected": expected, "actual": actual, "match": ok}
    if not all_ok:
        raise RuntimeError(f"Frozen SHA-256 verification FAILED: {checks}")
    return {
        "protocol_id": proto["protocol_id"],
        "all_verified": all_ok,
        "n_verified": len(checks),
        "files": checks,
    }


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _check_finite_recursive(obj: Any, path: str = "root") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_finite_recursive(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_finite_recursive(v, f"{path}[{i}]"))
    return bad


class SimpleGPTNeoXTokenizer:
    """Zero-dependency GPT-NeoX BPE tokenizer (identical to Suite V7-3 / v7_scale_1b_check)."""

    def __init__(self, path: Path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab: Dict[str, int] = data["model"]["vocab"]
        self.id2tok = {v: k for k, v in self.vocab.items()}
        merges = data["model"]["merges"]
        self.bpe_ranks = {
            (tuple(m.split(" ")) if isinstance(m, str) else tuple(m)): rank
            for rank, m in enumerate(merges)
        }
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.byte_encoder = {b: chr(c) for b, c in zip(bs, cs)}
        self.byte_decoder = {chr(c): b for b, c in zip(bs, cs)}
        self.pat = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
        )
        self.cache: Dict[str, Tuple[str, ...]] = {}

    def bpe(self, token: str) -> Tuple[str, ...]:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        if len(word) <= 1:
            return word
        while True:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**18))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            nw = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    nw.append(first + second)
                    i += 2
                else:
                    nw.append(word[i])
                    i += 1
            word = tuple(nw)
            if len(word) == 1:
                break
        self.cache[token] = word
        return word

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        for tok in self.pat.findall(text):
            enc = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
            for piece in self.bpe(enc):
                ids.append(self.vocab[piece])
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        s = "".join(self.id2tok.get(i, "") for i in ids)
        return bytes([self.byte_decoder[c] for c in s if c in self.byte_decoder]).decode(
            "utf-8", errors="replace"
        )


# =============================================================================
# Mixed-Precision GPU Model Loader & SVD-B_r Computation
# =============================================================================

def rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight


def load_mamba2_1b_gpu_mixed(device: torch.device) -> Dict[str, Any]:
    """Load 48-layer Mamba-2-1.3B on GPU: bf16 heavy 2D matrices (tied emb/head), fp32 1D/conv."""
    t0 = time.perf_counter()
    sd = torch.load(MAMBA2_1B_CKPT, map_location="cpu", weights_only=True, mmap=True)

    emb_cpu = sd["backbone.embedding.weight"]
    head_cpu = sd["lm_head.weight"]
    tied = (emb_cpu.data_ptr() == head_cpu.data_ptr()) or torch.equal(emb_cpu, head_cpu)
    emb_bf16 = emb_cpu.to(device=device, dtype=torch.bfloat16)
    lm_head_bf16 = emb_bf16 if tied else head_cpu.to(device=device, dtype=torch.bfloat16)
    norm_f_fp32 = sd["backbone.norm_f.weight"].to(device=device, dtype=torch.float32)

    L = SPEC["L"]
    layers: List[Dict[str, torch.Tensor]] = []
    for l in range(L):
        p = f"backbone.layers.{l}."
        a_log = sd[p + "mixer.A_log"].to(device=device, dtype=torch.float32)
        conv_w = sd[p + "mixer.conv1d.weight"].to(device=device, dtype=torch.float32)
        layers.append(
            {
                "norm_w": sd[p + "norm.weight"].to(device=device, dtype=torch.float32),
                "in_proj_w": sd[p + "mixer.in_proj.weight"].to(device=device, dtype=torch.bfloat16),
                "conv_w": conv_w,
                "conv_w_pre3": conv_w[:, :, :3].contiguous(),
                "conv_w_cur": conv_w[:, 0, 3].contiguous(),
                "conv_b": sd[p + "mixer.conv1d.bias"].to(device=device, dtype=torch.float32),
                "dt_bias": sd[p + "mixer.dt_bias"].to(device=device, dtype=torch.float32),
                "A_log": a_log,
                "A": -torch.exp(a_log),
                "D": sd[p + "mixer.D"].to(device=device, dtype=torch.float32),
                "mixer_norm_w": sd[p + "mixer.norm.weight"].to(device=device, dtype=torch.float32),
                "out_proj_w": sd[p + "mixer.out_proj.weight"].to(device=device, dtype=torch.bfloat16),
            }
        )

    del sd
    gc.collect()
    torch.cuda.synchronize(device)
    load_s = time.perf_counter() - t0
    return {
        "embedding": emb_bf16,
        "lm_head": lm_head_bf16,
        "norm_f": norm_f_fp32,
        "layers": layers,
        "tied_embeddings": bool(tied),
        "load_s": round(load_s, 2),
        "weights_vram_mib": round(torch.cuda.memory_allocated(device) / (1024.0 ** 2), 2),
    }


@torch.no_grad()
def compute_svd_B_r_layers(
    model: Dict[str, Any], rank: int, device: torch.device
) -> Tuple[List[torch.Tensor], Dict[str, Any]]:
    """Compute top-r right singular vectors V_r^T [r, D] of each layer's in_proj value slice W_v.

    Uses exact eigendecomposition of the Gram matrix G = W_v^T @ W_v ([2048, 2048] fp32 on GPU),
    with deterministic sign canonicalization (largest-magnitude entry per row positive).
    Each row has exact unit L2 norm (matching E[||b_rand||^2] = 1 for N(0, 1/D) Gaussian init).
    """
    t0 = time.perf_counter()
    d_inner = SPEC["d_inner"]
    B_r_list: List[torch.Tensor] = []
    top1_svs: List[float] = []
    top8_energy_fracs: List[float] = []
    max_ortho_err = 0.0

    for l in range(SPEC["L"]):
        w_v = model["layers"][l]["in_proj_w"][d_inner : 2 * d_inner, :].to(dtype=torch.float32)  # [4096, 2048]
        gram = w_v.T @ w_v  # [2048, 2048] symmetric PSD
        evals, evecs = torch.linalg.eigh(gram)  # ascending eigenvalues
        top_evals = evals[-rank:].flip(0).clamp_min(0.0)
        V_r = evecs[:, -rank:].flip(1).T.contiguous()  # [r, D]

        # Deterministic sign canonicalization
        max_idx = V_r.abs().argmax(dim=1, keepdim=True)
        signs = torch.sign(V_r.gather(1, max_idx))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        V_r = (V_r * signs).contiguous()

        ortho_err = float((V_r @ V_r.T - torch.eye(rank, device=device)).abs().max().item())
        max_ortho_err = max(max_ortho_err, ortho_err)
        tot_energy = float(evals.clamp_min(0.0).sum().item())
        top8_energy = float(top_evals.sum().item())
        top1_svs.append(math.sqrt(float(top_evals[0].item())))
        top8_energy_fracs.append(top8_energy / max(tot_energy, 1e-12))
        B_r_list.append(V_r)

    torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0
    meta = {
        "rank": rank,
        "elapsed_s": round(elapsed_s, 3),
        "max_orthonormality_err": max_ortho_err,
        "mean_top1_sv": round(float(np.mean(top1_svs)), 4),
        "mean_top_r_energy_frac": round(float(np.mean(top8_energy_fracs)), 6),
        "min_top_r_energy_frac": round(float(np.min(top8_energy_fracs)), 6),
        "max_top_r_energy_frac": round(float(np.max(top8_energy_fracs)), 6),
    }
    return B_r_list, meta


def init_gpu_states(device: torch.device, include_xi: bool = False, rank: int = RANK) -> List[Dict[str, torch.Tensor]]:
    L, conv_dim, M, P, K = SPEC["L"], SPEC["conv_dim"], SPEC["M"], SPEC["P"], SPEC["K"]
    states: List[Dict[str, torch.Tensor]] = []
    for _ in range(L):
        st: Dict[str, torch.Tensor] = {
            "conv": torch.zeros((conv_dim, 4), dtype=torch.float32, device=device),
            "H": torch.zeros((M, P, K), dtype=torch.float32, device=device),
        }
        if include_xi:
            st["Xi"] = torch.zeros((M, rank, K), dtype=torch.float32, device=device)
        states.append(st)
    return states


def build_adapters(
    seed: int,
    device: torch.device,
    *,
    rank: int = RANK,
    alpha: float = ALPHA,
    init_A_std: float = 0.0,
    svd_B_r_layers: Optional[List[torch.Tensor]] = None,
    require_A_grad: bool = False,
) -> List[RightActionValueLoRA]:
    """Create 48 fp32 RightActionValueLoRA adapters on GPU (standard random B_r or SVD B_r)."""
    L, D, M, P, K = SPEC["L"], SPEC["D"], SPEC["M"], SPEC["P"], SPEC["K"]
    ads: List[RightActionValueLoRA] = []
    for l in range(L):
        ad = RightActionValueLoRA(
            in_features=D,
            M=M,
            P=P,
            k=K,
            rank=rank,
            alpha=alpha,
            freeze_B=True,
            init_A_std=init_A_std,
            dtype=torch.float32,
            device=device,
            seed=seed + 131 * l,
            use_cpp=False,
        )
        if svd_B_r_layers is not None:
            with torch.no_grad():
                ad.B_r.copy_(svd_B_r_layers[l])
        ad.A_r.requires_grad_(require_A_grad)
        ads.append(ad)
    return ads


# =============================================================================
# Core GPU Kernels:
#   1. Mamba2ChunkedSpatialSSM (exact 0-hop spatial autograd + chunkwise SSD H_t & Xi_t)
#   2. mamba2_ssd_chunk_differentiable (exact differentiable chunkwise SSD for TBPTT-w)
#   3. mamba2_ssd_chunk_frozen (no_grad chunkwise SSD for frozen baseline)
# =============================================================================

class Mamba2ChunkedSpatialSSM(torch.autograd.Function):
    """Exact 0-hop spatial autograd function for chunkwise Mamba-2 SSD (+ persistent Xi_t).

    Executes the exact chunkwise parallel Mamba-2 SSD recurrence (n_groups=1) in fp32
    using log_lam = dt * A directly (unconditionally NaN-free), updates H_t and (optionally)
    Xi_t in-place to end-of-chunk state, and computes exact 0-hop spatial partial derivatives
    in backward with ZERO [C, M, P, K] saved tensors.
    """

    @staticmethod
    def forward(
        ctx,
        x_write: torch.Tensor,          # [C, M, P] fp32
        dt: torch.Tensor,               # [C, M]    fp32
        B_t: torch.Tensor,              # [C, K]    fp32
        C_t: torch.Tensor,              # [C, K]    fp32
        grad_trigger: torch.Tensor,     # 0-D scalar tensor with requires_grad=True
        A: torch.Tensor,                # [M]       fp32 (-exp(A_log))
        state_d: Dict[str, torch.Tensor],
        z_seq: torch.Tensor,            # [C, r]    fp32 (detached)
        mode: str,                      # "xi" or "d0"
        grad_out_holder: List[Optional[torch.Tensor]],
    ) -> torch.Tensor:
        C, M, P = x_write.shape
        tril, strict_tril = _get_tril_masks(C, x_write.device)

        H_0 = state_d["H"]  # [M, P, K]
        log_lam = (dt * A.unsqueeze(0)).transpose(0, 1)  # [M, C], <= 0
        g = torch.cumsum(log_lam, dim=-1)  # [M, C]
        diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # [M, C, C]
        zeros = torch.zeros_like(diff)
        L_C = torch.where(tril, torch.exp(torch.where(tril, diff, zeros)), zeros)  # [M, C, C]

        exp_g = torch.exp(g).unsqueeze(-1)  # [M, C, 1]
        g_last = g[:, -1:]  # [M, 1]
        exp_g_last = torch.exp(g_last).unsqueeze(-1)  # [M, 1, 1]
        scale_end = torch.exp(g_last - g)  # [M, C]

        CB = torch.matmul(C_t, B_t.transpose(0, 1))  # [C, C]
        M_intra = CB.unsqueeze(0) * L_C  # [M, C, C]
        M_intra_strict = torch.where(strict_tril, M_intra, zeros)

        w_m = (dt.unsqueeze(-1) * x_write).transpose(0, 1).contiguous()  # [M, C, P]
        out_inter = exp_g * torch.matmul(C_t, H_0.transpose(-1, -2))  # [M, C, P]
        y_carry_m = out_inter + torch.bmm(M_intra_strict, w_m)  # [M, C, P] = exact lam_t * (H_{t-1} C_t)
        bc_diag = (B_t * C_t).sum(dim=-1)  # [C]
        y_state_m = y_carry_m + bc_diag.view(1, C, 1) * w_m  # [M, C, P]

        w_scaled = w_m * scale_end.unsqueeze(-1)  # [M, C, P]
        H_new = exp_g_last * H_0 + torch.matmul(w_scaled.transpose(-1, -2), B_t)  # [M, P, K]
        state_d["H"] = H_new

        if mode == "xi":
            Xi_0 = state_d["Xi"]  # [M, r, K]
            z_w_m = dt.transpose(0, 1).unsqueeze(-1) * z_seq.unsqueeze(0)  # [M, C, r]
            phi_inter_m = exp_g * torch.matmul(C_t, Xi_0.transpose(-1, -2))  # [M, C, r]
            phi_intra_m = torch.bmm(M_intra, z_w_m)  # [M, C, r]
            phi_m = phi_inter_m + phi_intra_m  # [M, C, r]
            z_w_scaled = z_w_m * scale_end.unsqueeze(-1)  # [M, C, r]
            state_d["Xi"] = exp_g_last * Xi_0 + torch.matmul(z_w_scaled.transpose(-1, -2), B_t)
            phi_c = phi_m.transpose(0, 1).contiguous()  # [C, M, r]
        elif mode == "d0":
            phi_c = (dt * bc_diag.unsqueeze(-1)).unsqueeze(-1) * z_seq.unsqueeze(1)  # [C, M, r]
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        ctx.save_for_backward(H_0, w_m, L_C, exp_g, y_carry_m, x_write, dt, B_t, C_t, A, phi_c)
        ctx.grad_out_holder = grad_out_holder
        return y_state_m.transpose(0, 1).contiguous()

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        H_0, w_m, L_C, exp_g, y_carry_m, x_write, dt, B_t, C_t, A, phi_c = ctx.saved_tensors
        grad_y_f = grad_y.float()

        # Exact LoRA-FA gradient: grad A_r = sum_t g_{y,t} (x) phi_t
        ctx.grad_out_holder[0] = torch.einsum("chp,chr->hpr", grad_y_f, phi_c)

        if not any(ctx.needs_input_grad[:4]):
            return None, None, None, None, None, None, None, None, None, None

        bc_diag = (B_t * C_t).sum(dim=-1)  # [C]
        dt_bc = dt * bc_diag.unsqueeze(-1)  # [C, M]
        grad_x_write = dt_bc.unsqueeze(-1) * grad_y_f  # [C, M, P]

        g_dot_xw = (grad_y_f * x_write).sum(dim=-1)  # [C, M]
        coeff_B = (g_dot_xw * dt).sum(dim=-1)  # [C]
        grad_B = coeff_B.unsqueeze(-1) * C_t  # [C, K]

        y_carry = y_carry_m.transpose(0, 1)  # [C, M, P]
        grad_dt = (grad_y_f * y_carry).sum(dim=-1) * A.unsqueeze(0) + g_dot_xw * bc_diag.unsqueeze(-1)  # [C, M]

        g_m = grad_y_f.transpose(0, 1).contiguous()  # [M, C, P]
        inter_C = (exp_g * torch.bmm(g_m, H_0)).sum(dim=0)  # [C, K]
        GW = torch.bmm(g_m, w_m.transpose(-1, -2))  # [M, C, C]
        GW_L = (GW * L_C).sum(dim=0)  # [C, C]
        intra_C = torch.matmul(GW_L, B_t)  # [C, K]
        grad_C = inter_C + intra_C  # [C, K]

        return grad_x_write, grad_dt, grad_B, grad_C, None, None, None, None, None, None


def mamba2_ssd_chunk_differentiable(
    H_0: torch.Tensor,      # [M, P, K] fp32
    x_write: torch.Tensor,  # [C, M, P] fp32
    dt: torch.Tensor,       # [C, M]    fp32
    B_t: torch.Tensor,      # [C, K]    fp32
    C_t: torch.Tensor,      # [C, K]    fp32
    A: torch.Tensor,        # [M]       fp32 (-exp(A_log))
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable chunkwise Mamba-2 SSD scan (n_groups=1) in fp32 for TBPTT-w / frozen."""
    C = x_write.shape[0]
    tril, _ = _get_tril_masks(C, x_write.device)

    log_lam = (dt * A.unsqueeze(0)).transpose(0, 1)  # [M, C]
    g = torch.cumsum(log_lam, dim=-1)  # [M, C]
    diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # [M, C, C]
    zeros = torch.zeros_like(diff)
    L_C = torch.where(tril, torch.exp(torch.where(tril, diff, zeros)), zeros)  # [M, C, C]

    exp_g = torch.exp(g).unsqueeze(-1)  # [M, C, 1]
    g_last = g[:, -1:]  # [M, 1]
    exp_g_last = torch.exp(g_last).unsqueeze(-1)  # [M, 1, 1]
    scale_end = torch.exp(g_last - g)  # [M, C]

    CB = torch.matmul(C_t, B_t.transpose(0, 1))  # [C, C]
    M_intra = CB.unsqueeze(0) * L_C  # [M, C, C]

    w_m = (dt.unsqueeze(-1) * x_write).transpose(0, 1)  # [M, C, P]
    out_inter = exp_g * torch.matmul(C_t, H_0.transpose(-1, -2))  # [M, C, P]
    out_intra = torch.bmm(M_intra, w_m)  # [M, C, P]
    y_state = (out_inter + out_intra).transpose(0, 1)  # [C, M, P]

    w_scaled = w_m * scale_end.unsqueeze(-1)  # [M, C, P]
    H_new = exp_g_last * H_0 + torch.matmul(w_scaled.transpose(-1, -2), B_t)  # [M, P, K]
    return y_state, H_new


# =============================================================================
# Full 48-Layer Forward/Backward Step Functions (Mixed-Precision GPU)
# =============================================================================

def forward_chunk_frozen(
    inp_ids: torch.Tensor,
    model: Dict[str, Any],
    states: List[Dict[str, torch.Tensor]],
) -> torch.Tensor:
    d_inner, conv_dim, M, P, K = SPEC["d_inner"], SPEC["conv_dim"], SPEC["M"], SPEC["P"], SPEC["K"]
    C = inp_ids.shape[0]
    h = model["embedding"][inp_ids].float()
    res: Optional[torch.Tensor] = None
    for l, lw in enumerate(model["layers"]):
        stl = states[l]
        res = h if res is None else (res + h)
        x = rms_norm_fp32(res, lw["norm_w"])
        zxbcdt = F.linear(x.to(torch.bfloat16), lw["in_proj_w"])
        z = zxbcdt[:, :d_inner]
        xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim].float()
        dt_in = zxbcdt[:, d_inner + conv_dim :].float()

        conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.T], dim=-1)
        stl["conv"] = conv_buf[:, -4:].contiguous()
        xBC = F.silu(
            F.conv1d(conv_buf.unsqueeze(0), lw["conv_w"], lw["conv_b"], groups=conv_dim).squeeze(0).T
        )
        x_conv = xBC[:, :d_inner].view(C, M, P)
        B_t = xBC[:, d_inner : d_inner + K]
        C_t = xBC[:, d_inner + K :]
        dt = F.softplus(dt_in + lw["dt_bias"])

        y_state, H_new = mamba2_ssd_chunk_differentiable(stl["H"], x_conv, dt, B_t, C_t, lw["A"])
        stl["H"] = H_new
        y = y_state + lw["D"].view(1, M, 1) * x_conv
        y_gated = rms_norm_fp32(y.reshape(C, d_inner) * F.silu(z.float()), lw["mixer_norm_w"])
        h = F.linear(y_gated.to(torch.bfloat16), lw["out_proj_w"]).float()

    h_f = rms_norm_fp32(res + h, model["norm_f"])
    return F.linear(h_f.to(torch.bfloat16), model["lm_head"]).float()


def forward_chunk_online(
    inp_ids: torch.Tensor,
    model: Dict[str, Any],
    states: List[Dict[str, torch.Tensor]],
    ads: List[RightActionValueLoRA],
    mode: str,
) -> Tuple[torch.Tensor, List[List[Optional[torch.Tensor]]]]:
    """1-step spatial graph over C tokens + exact chunkwise SSD (mode in {'xi', 'd0'})."""
    d_inner, conv_dim, M, P, K = SPEC["d_inner"], SPEC["conv_dim"], SPEC["M"], SPEC["P"], SPEC["K"]
    C = inp_ids.shape[0]
    h = model["embedding"][inp_ids].float().detach()
    grad_trigger = torch.zeros((), dtype=torch.float32, device=inp_ids.device, requires_grad=True)
    res: Optional[torch.Tensor] = None
    grad_holders: List[List[Optional[torch.Tensor]]] = [[None] for _ in range(SPEC["L"])]

    for l, lw in enumerate(model["layers"]):
        stl = states[l]
        ad = ads[l]
        res = h if res is None else (res + h)
        x = rms_norm_fp32(res, lw["norm_w"])
        zxbcdt = F.linear(x.to(torch.bfloat16), lw["in_proj_w"])
        z = zxbcdt[:, :d_inner]
        xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim].float()
        dt_in = zxbcdt[:, d_inner + conv_dim :].float()

        # Causal conv1d with detached past-3 taps (exact 1-step spatial graph!)
        with torch.no_grad():
            conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.detach().T], dim=-1)
            stl["conv"] = conv_buf[:, -4:].contiguous()
            conv_prev_part = F.conv1d(
                conv_buf[:, : C + 2].unsqueeze(0),
                lw["conv_w_pre3"],
                lw["conv_b"],
                groups=conv_dim,
            ).squeeze(0).T
            z_seq = ad.state.project_z(x)  # [C, r] fp32
            dv = (z_seq @ ad.A_r.detach().reshape(d_inner, ad.rank).T).view(C, M, P)

        xBC = F.silu(conv_prev_part + xBC_in * lw["conv_w_cur"].unsqueeze(0))
        x_conv = xBC[:, :d_inner].view(C, M, P)
        B_t = xBC[:, d_inner : d_inner + K]
        C_t = xBC[:, d_inner + K :]
        x_write = x_conv + dv
        dt = F.softplus(dt_in + lw["dt_bias"])

        y_state = Mamba2ChunkedSpatialSSM.apply(
            x_write, dt, B_t, C_t, grad_trigger, lw["A"], stl, z_seq, mode, grad_holders[l]
        )
        y = y_state + lw["D"].view(1, M, 1) * x_conv
        y_gated = rms_norm_fp32(y.reshape(C, d_inner) * F.silu(z.float()), lw["mixer_norm_w"])
        h = F.linear(y_gated.to(torch.bfloat16), lw["out_proj_w"]).float()

    h_f = rms_norm_fp32(res + h, model["norm_f"])
    logits = F.linear(h_f.to(torch.bfloat16), model["lm_head"]).float()
    return logits, grad_holders


def forward_chunk_tbptt(
    inp_ids: torch.Tensor,
    model: Dict[str, Any],
    states: List[Dict[str, torch.Tensor]],
    ads: List[RightActionValueLoRA],
) -> torch.Tensor:
    """Exact differentiable chunk forward through conv1d and SSD (does NOT detach states)."""
    d_inner, conv_dim, M, P, K = SPEC["d_inner"], SPEC["conv_dim"], SPEC["M"], SPEC["P"], SPEC["K"]
    C = inp_ids.shape[0]
    h = model["embedding"][inp_ids].float()
    res: Optional[torch.Tensor] = None

    for l, lw in enumerate(model["layers"]):
        stl = states[l]
        ad = ads[l]
        res = h if res is None else (res + h)
        x = rms_norm_fp32(res, lw["norm_w"])
        zxbcdt = F.linear(x.to(torch.bfloat16), lw["in_proj_w"])
        z = zxbcdt[:, :d_inner]
        xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim].float()
        dt_in = zxbcdt[:, d_inner + conv_dim :].float()

        conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.T], dim=-1)
        stl["conv"] = conv_buf[:, -4:]
        xBC = F.silu(
            F.conv1d(conv_buf.unsqueeze(0), lw["conv_w"], lw["conv_b"], groups=conv_dim).squeeze(0).T
        )
        x_conv = xBC[:, :d_inner].view(C, M, P)
        B_t = xBC[:, d_inner : d_inner + K]
        C_t = xBC[:, d_inner + K :]
        x_write = x_conv + ad(x)
        dt = F.softplus(dt_in + lw["dt_bias"])

        y_state, H_new = mamba2_ssd_chunk_differentiable(stl["H"], x_write, dt, B_t, C_t, lw["A"])
        stl["H"] = H_new
        y = y_state + lw["D"].view(1, M, 1) * x_conv
        y_gated = rms_norm_fp32(y.reshape(C, d_inner) * F.silu(z.float()), lw["mixer_norm_w"])
        h = F.linear(y_gated.to(torch.bfloat16), lw["out_proj_w"]).float()

    h_f = rms_norm_fp32(res + h, model["norm_f"])
    return F.linear(h_f.to(torch.bfloat16), model["lm_head"]).float()


def mamba2_ssd_batched_differentiable(
    H_0: torch.Tensor,      # [B, M, P, K] fp32
    x_write: torch.Tensor,  # [B, W, M, P] fp32
    dt: torch.Tensor,       # [B, W, M]    fp32
    B_t: torch.Tensor,      # [B, W, K]    fp32
    C_t: torch.Tensor,      # [B, W, K]    fp32
    A: torch.Tensor,        # [M]          fp32 (-exp(A_log))
) -> torch.Tensor:
    """Exact differentiable batched chunkwise Mamba-2 SSD readout for B parallel windows of length W."""
    W = x_write.shape[1]
    tril, _ = _get_tril_masks(W, x_write.device)

    log_lam = (dt * A.view(1, 1, -1)).transpose(1, 2)  # [B, M, W]
    g = torch.cumsum(log_lam, dim=-1)  # [B, M, W]
    diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # [B, M, W, W]
    zeros = torch.zeros_like(diff)
    L_C = torch.where(tril, torch.exp(torch.where(tril, diff, zeros)), zeros)  # [B, M, W, W]
    exp_g = torch.exp(g).unsqueeze(-1)  # [B, M, W, 1]

    CB = torch.bmm(C_t, B_t.transpose(1, 2))  # [B, W, W]
    M_intra = CB.unsqueeze(1) * L_C  # [B, M, W, W]

    w_m = (dt.unsqueeze(-1) * x_write).transpose(1, 2)  # [B, M, W, P]
    out_inter = exp_g * torch.matmul(C_t.unsqueeze(1), H_0.transpose(-1, -2))  # [B, M, W, P]
    out_intra = torch.matmul(M_intra, w_m)  # [B, M, W, P]
    return (out_inter + out_intra).transpose(1, 2)  # [B, W, M, P]


def forward_chunk_tbptt_w4_batched(
    inp_ids: torch.Tensor,
    model: Dict[str, Any],
    states: List[Dict[str, torch.Tensor]],
    ads: List[RightActionValueLoRA],
    tbptt_w: int = 4,
) -> torch.Tensor:
    """Exact algebraic batched-window TBPTT-w4 over an accum-token chunk (A_r fixed within chunk).

    Pass 1 (no_grad): advances persistent states causally over all C tokens and snapshots exact
    detached (conv_pre3, H_start) at every w-token boundary in a single batched pass per layer.
    Pass 2 (autograd): runs all n_ch = C // w windows simultaneously as batch dimension B = n_ch,
    producing mathematically identical losses & gradients to sequential w-token TBPTT at ~7x GPU speed.
    """
    d_inner, conv_dim, M, P, K, L = (
        SPEC["d_inner"], SPEC["conv_dim"], SPEC["M"], SPEC["P"], SPEC["K"], SPEC["L"]
    )
    C = inp_ids.shape[0]
    assert C % tbptt_w == 0
    n_ch = C // tbptt_w
    device = inp_ids.device

    conv_pre3_starts: List[torch.Tensor] = []
    H_starts: List[torch.Tensor] = []

    with torch.no_grad():
        h = model["embedding"][inp_ids].float()
        res: Optional[torch.Tensor] = None
        for l, lw in enumerate(model["layers"]):
            stl = states[l]
            ad = ads[l]
            res = h if res is None else (res + h)
            x = rms_norm_fp32(res, lw["norm_w"])
            zxbcdt = F.linear(x.to(torch.bfloat16), lw["in_proj_w"])
            z = zxbcdt[:, :d_inner]
            xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim].float()
            dt_in = zxbcdt[:, d_inner + conv_dim :].float()

            conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.T], dim=-1)  # [conv_dim, 3 + C]
            stl["conv"] = conv_buf[:, -4:].contiguous()
            # Previous 3 conv taps before each sub-window ci = 0..n_ch-1
            c_pre3 = conv_buf[:, : (n_ch - 1) * tbptt_w + 3].unfold(1, 3, tbptt_w).permute(1, 0, 2).contiguous()
            conv_pre3_starts.append(c_pre3)

            xBC = F.silu(
                F.conv1d(conv_buf.unsqueeze(0), lw["conv_w"], lw["conv_b"], groups=conv_dim).squeeze(0).T
            )
            x_conv = xBC[:, :d_inner].view(C, M, P)
            B_t = xBC[:, d_inner : d_inner + K]
            C_t = xBC[:, d_inner + K :]
            x_write = x_conv + ad(x)
            dt = F.softplus(dt_in + lw["dt_bias"])

            # Batched block state deltas + tiny n_ch-step scalar scan for exact H_starts[l]
            x_write_b = x_write.view(n_ch, tbptt_w, M, P)
            dt_b = dt.view(n_ch, tbptt_w, M)
            B_b = B_t.view(n_ch, tbptt_w, K)
            C_b = C_t.view(n_ch, tbptt_w, K)

            log_lam_b = (dt_b * lw["A"].view(1, 1, M)).transpose(1, 2)  # [n_ch, M, w]
            g_b = torch.cumsum(log_lam_b, dim=-1)  # [n_ch, M, w]
            g_last_b = g_b[:, :, -1:]  # [n_ch, M, 1]
            exp_g_last_b = torch.exp(g_last_b).unsqueeze(-1)  # [n_ch, M, 1, 1]
            scale_end_b = torch.exp(g_last_b - g_b)  # [n_ch, M, w]

            w_b = (dt_b.unsqueeze(-1) * x_write_b).transpose(1, 2)  # [n_ch, M, w, P]
            w_scaled_b = w_b * scale_end_b.unsqueeze(-1)  # [n_ch, M, w, P]
            dH_b = torch.matmul(w_scaled_b.transpose(-1, -2), B_b.unsqueeze(1))  # [n_ch, M, P, K]

            H_st_l = torch.empty((n_ch, M, P, K), dtype=torch.float32, device=device)
            H_cur = stl["H"]
            for ci in range(n_ch):
                H_st_l[ci] = H_cur
                H_cur = exp_g_last_b[ci] * H_cur + dH_b[ci]
            stl["H"] = H_cur
            H_starts.append(H_st_l)

            if l < L - 1:
                y_state_b = mamba2_ssd_batched_differentiable(H_st_l, x_write_b, dt_b, B_b, C_b, lw["A"])
                y = y_state_b.reshape(C, M, P) + lw["D"].view(1, M, 1) * x_conv
                y_gated = rms_norm_fp32(y.reshape(C, d_inner) * F.silu(z.float()), lw["mixer_norm_w"])
                h = F.linear(y_gated.to(torch.bfloat16), lw["out_proj_w"]).float()

    # Pass 2: Differentiable batched [n_ch, tbptt_w] pass across all n_ch windows simultaneously
    inp_b = inp_ids.view(n_ch, tbptt_w)
    h = model["embedding"][inp_b].float()
    res_b: Optional[torch.Tensor] = None
    for l, lw in enumerate(model["layers"]):
        ad = ads[l]
        res_b = h if res_b is None else (res_b + h)
        x = rms_norm_fp32(res_b, lw["norm_w"])  # [n_ch, w, D]
        zxbcdt = F.linear(x.to(torch.bfloat16), lw["in_proj_w"])  # [n_ch, w, 8512]
        z = zxbcdt[:, :, :d_inner]
        xBC_in = zxbcdt[:, :, d_inner : d_inner + conv_dim].float()
        dt_in = zxbcdt[:, :, d_inner + conv_dim :].float()

        cb = torch.cat([conv_pre3_starts[l], xBC_in.transpose(1, 2)], dim=-1)  # [n_ch, conv_dim, 3 + w]
        xBC = F.silu(
            F.conv1d(cb, lw["conv_w"], lw["conv_b"], groups=conv_dim).transpose(1, 2)
        )  # [n_ch, w, conv_dim]
        x_conv = xBC[:, :, :d_inner].view(n_ch, tbptt_w, M, P)
        B_t = xBC[:, :, d_inner : d_inner + K]
        C_t = xBC[:, :, d_inner + K :]
        x_write = x_conv + ad(x)
        dt = F.softplus(dt_in + lw["dt_bias"])

        y_state = mamba2_ssd_batched_differentiable(H_starts[l], x_write, dt, B_t, C_t, lw["A"])
        y = y_state + lw["D"].view(1, 1, M, 1) * x_conv
        y_gated = rms_norm_fp32(y.reshape(n_ch, tbptt_w, d_inner) * F.silu(z.float()), lw["mixer_norm_w"])
        h = F.linear(y_gated.to(torch.bfloat16), lw["out_proj_w"]).float()

    h_f = rms_norm_fp32((res_b + h).reshape(C, SPEC["D"]), model["norm_f"])
    return F.linear(h_f.to(torch.bfloat16), model["lm_head"]).float()


def detach_states(states: List[Dict[str, torch.Tensor]]) -> None:
    for stl in states:
        stl["conv"] = stl["conv"].detach().contiguous()
        stl["H"] = stl["H"].detach().contiguous()


# =============================================================================
# Step 0: Strict GPU Sanity & Exactness Parity Gate
# =============================================================================

def _fp32_layer_from_bf16(lw: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        "norm_w": lw["norm_w"],
        "in_proj_w": lw["in_proj_w"].float(),
        "conv_w": lw["conv_w"],
        "conv_w_pre3": lw["conv_w_pre3"],
        "conv_w_cur": lw["conv_w_cur"],
        "conv_b": lw["conv_b"],
        "dt_bias": lw["dt_bias"],
        "A_log": lw["A_log"],
        "A": lw["A"],
        "D": lw["D"],
        "mixer_norm_w": lw["mixer_norm_w"],
        "out_proj_w": lw["out_proj_w"].float(),
    }


def _seq_layer_step_bptt_fp32(
    res_in: Optional[torch.Tensor],
    h_in: torch.Tensor,
    conv_in: torch.Tensor,
    H_in: torch.Tensor,
    lw32: Dict[str, torch.Tensor],
    ad: Optional[RightActionValueLoRA],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    d_inner, conv_dim, M, P, K = SPEC["d_inner"], SPEC["conv_dim"], SPEC["M"], SPEC["P"], SPEC["K"]
    res = h_in if res_in is None else (res_in + h_in)
    x = rms_norm_fp32(res, lw32["norm_w"])
    zxbcdt = F.linear(x, lw32["in_proj_w"])
    z = zxbcdt[:d_inner]
    xBC_in = zxbcdt[d_inner : d_inner + conv_dim]
    dt_in = zxbcdt[d_inner + conv_dim :]
    cs = torch.cat([conv_in[:, 1:], xBC_in[:, None]], dim=-1)
    xBC = F.silu((cs * lw32["conv_w"].squeeze(1)).sum(dim=-1) + lw32["conv_b"])
    x_conv = xBC[:d_inner].view(M, P)
    B_t, C_t = xBC[d_inner : d_inner + K], xBC[d_inner + K :]
    x_write = x_conv + (ad(x) if ad is not None else 0.0)
    dt = F.softplus(dt_in + lw32["dt_bias"])
    dA = torch.exp(dt * lw32["A"])
    H = H_in * dA[:, None, None] + (dt[:, None] * x_write)[:, :, None] * B_t[None, None, :]
    y = torch.einsum("hpn,n->hp", H, C_t) + lw32["D"][:, None] * x_conv
    h = F.linear(rms_norm_fp32(y.reshape(d_inner) * F.silu(z), lw32["mixer_norm_w"]), lw32["out_proj_w"])
    return res, h, cs, H


def run_step0_parity_and_sanity(
    model: Dict[str, Any],
    tok: SimpleGPTNeoXTokenizer,
    dev_toks: Sequence[int],
    device: torch.device,
) -> Dict[str, Any]:
    print("\n=== Step 0: GPU Sanity Check & Strict fp32 Exactness Parity Gate ===", flush=True)
    d_inner, conv_dim, M, P, K, L = (
        SPEC["d_inner"], SPEC["conv_dim"], SPEC["M"], SPEC["P"], SPEC["K"], SPEC["L"]
    )

    # 0a. Checkpoint sanity ("The Eiffel tower is in the city of" -> ' Paris')
    prompt = "The Eiffel tower is in the city of"
    p_ids = tok.encode(prompt)
    with torch.no_grad():
        st_san = init_gpu_states(device, include_xi=False)
        logits_p = forward_chunk_frozen(torch.tensor(p_ids, dtype=torch.long, device=device), model, st_san)
        probs = F.softmax(logits_p[-1], dim=-1)
        top5_p, top5_i = torch.topk(probs, 5)
        top5 = [(tok.decode([int(idx)]), round(float(pr), 5)) for pr, idx in zip(top5_p.tolist(), top5_i.tolist())]
    pred_tok = top5[0][0]
    assert pred_tok == " Paris", f"Checkpoint sanity FAILED: got {pred_tok!r}, top5={top5}"
    print(f"  [0a SANITY PASS] {prompt!r} -> {pred_tok!r} (prob={top5[0][1]:.4f}, top5={top5})", flush=True)

    # 0b. Top-Layer L47 Exact fp32 Parity on T=64 (C=32 = 2 chunks, init_A_std=0.05) vs GPU Autograd Full-BPTT
    T_l47 = 64
    C_l47 = 32
    inp_64 = torch.tensor(dev_toks[:T_l47], dtype=torch.long, device=device)
    tgt_64 = torch.tensor(dev_toks[1 : T_l47 + 1], dtype=torch.long, device=device)

    with torch.no_grad():
        st_pre = init_gpu_states(device, include_xi=False)
        h = model["embedding"][inp_64].float()
        res = None
        for l in range(L - 1):
            lw = model["layers"][l]
            stl = st_pre[l]
            res = h if res is None else (res + h)
            x = rms_norm_fp32(res, lw["norm_w"])
            zxbcdt = F.linear(x.to(torch.bfloat16), lw["in_proj_w"])
            z = zxbcdt[:, :d_inner]
            xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim].float()
            dt_in = zxbcdt[:, d_inner + conv_dim :].float()
            conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.T], dim=-1)
            stl["conv"] = conv_buf[:, -4:].contiguous()
            xBC = F.silu(
                F.conv1d(conv_buf.unsqueeze(0), lw["conv_w"], lw["conv_b"], groups=conv_dim).squeeze(0).T
            )
            x_conv = xBC[:, :d_inner].view(T_l47, M, P)
            B_t, C_t = xBC[:, d_inner : d_inner + K], xBC[:, d_inner + K :]
            dt = F.softplus(dt_in + lw["dt_bias"])
            y_state, H_new = mamba2_ssd_chunk_differentiable(stl["H"], x_conv, dt, B_t, C_t, lw["A"])
            stl["H"] = H_new
            y = y_state + lw["D"].view(1, M, 1) * x_conv
            h = F.linear(
                rms_norm_fp32(y.reshape(T_l47, d_inner) * F.silu(z.float()), lw["mixer_norm_w"]).to(torch.bfloat16),
                lw["out_proj_w"],
            ).float()
        res_47_in = res.detach().clone()
        h_47_in = h.detach().clone()
        del st_pre

    lw47 = _fp32_layer_from_bf16(model["layers"][L - 1])
    lm_head_32 = model["lm_head"].float()
    norm_f_32 = model["norm_f"]

    # Reference: Sequential GPU Autograd Full-BPTT over all T=64 tokens on L47
    ad_bptt = RightActionValueLoRA(
        SPEC["D"], M, P, K, rank=RANK, alpha=ALPHA, init_A_std=0.05, dtype=torch.float32, device=device, seed=DEV_SEED
    )
    conv_b = torch.zeros((conv_dim, 4), dtype=torch.float32, device=device)
    H_b = torch.zeros((M, P, K), dtype=torch.float32, device=device)
    l_bptt_list: List[torch.Tensor] = []
    for t in range(T_l47):
        res_o, h_o, conv_b, H_b = _seq_layer_step_bptt_fp32(
            res_47_in[t], h_47_in[t], conv_b, H_b, lw47, ad_bptt
        )
        logits_t = F.linear(rms_norm_fp32(res_o + h_o, norm_f_32), lm_head_32)
        l_bptt_list.append(F.cross_entropy(logits_t.unsqueeze(0), tgt_64[t : t + 1]))
    loss_bptt = torch.stack(l_bptt_list).mean()
    loss_bptt.backward()
    grad_bptt_47 = ad_bptt.A_r.grad.detach().clone()
    losses_bptt_47 = [float(x.item()) for x in l_bptt_list]

    # Candidate: Chunkwise C=32 (2 chunks!) RightLoRA on L47 using Mamba2ChunkedSpatialSSM
    ad_cw = RightActionValueLoRA(
        SPEC["D"], M, P, K, rank=RANK, alpha=ALPHA, init_A_std=0.05, dtype=torch.float32, device=device, seed=DEV_SEED
    )
    ad_cw.A_r.requires_grad_(False)
    st_cw = {
        "conv": torch.zeros((conv_dim, 4), dtype=torch.float32, device=device),
        "H": torch.zeros((M, P, K), dtype=torch.float32, device=device),
        "Xi": torch.zeros((M, RANK, K), dtype=torch.float32, device=device),
    }
    grad_cw_47 = torch.zeros_like(ad_cw.A_r)
    losses_cw_47: List[float] = []
    for s in range(0, T_l47, C_l47):
        e = s + C_l47
        res_c = (res_47_in[s:e] + h_47_in[s:e]).detach()
        x = rms_norm_fp32(res_c, lw47["norm_w"])
        zxbcdt = F.linear(x, lw47["in_proj_w"])
        z = zxbcdt[:, :d_inner]
        xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim]
        dt_in = zxbcdt[:, d_inner + conv_dim :]
        with torch.no_grad():
            conv_buf = torch.cat([st_cw["conv"][:, 1:], xBC_in.detach().T], dim=-1)
            st_cw["conv"] = conv_buf[:, -4:].contiguous()
            conv_prev_part = F.conv1d(
                conv_buf[:, : C_l47 + 2].unsqueeze(0), lw47["conv_w_pre3"], lw47["conv_b"], groups=conv_dim
            ).squeeze(0).T
            z_seq = ad_cw.state.project_z(x)
            dv = (z_seq @ ad_cw.A_r.detach().reshape(d_inner, RANK).T).view(C_l47, M, P)
        xBC = F.silu(conv_prev_part + xBC_in * lw47["conv_w_cur"].unsqueeze(0))
        x_conv = xBC[:, :d_inner].view(C_l47, M, P)
        B_t, C_t = xBC[:, d_inner : d_inner + K], xBC[:, d_inner + K :]
        x_write = x_conv + dv
        dt = F.softplus(dt_in + lw47["dt_bias"])
        holder: List[Optional[torch.Tensor]] = [None]
        trig_47 = torch.zeros((), dtype=torch.float32, device=device, requires_grad=True)
        y_state = Mamba2ChunkedSpatialSSM.apply(
            x_write, dt, B_t, C_t, trig_47, lw47["A"], st_cw, z_seq, "xi", holder
        )
        y = y_state + lw47["D"].view(1, M, 1) * x_conv
        h_out = F.linear(rms_norm_fp32(y.reshape(C_l47, d_inner) * F.silu(z), lw47["mixer_norm_w"]), lw47["out_proj_w"])
        logits_c = F.linear(rms_norm_fp32(res_c + h_out, norm_f_32), lm_head_32)
        l_vec = F.cross_entropy(logits_c, tgt_64[s:e], reduction="none")
        losses_cw_47.extend(l_vec.detach().tolist())
        (l_vec.sum() / float(T_l47)).backward()
        assert holder[0] is not None
        grad_cw_47.add_(holder[0])

    l47_rel_err = float((grad_cw_47 - grad_bptt_47).norm().item() / (grad_bptt_47.norm().item() + 1e-12))
    l47_cos = float(F.cosine_similarity(grad_cw_47.reshape(1, -1), grad_bptt_47.reshape(1, -1)).item())
    l47_loss_diff = max(abs(a - b) for a, b in zip(losses_bptt_47, losses_cw_47))
    l47_pass = bool(l47_rel_err < 1e-5 and l47_cos > 0.999999 and l47_loss_diff < 1e-4)
    assert l47_pass, f"L47 fp32 parity FAILED: rel={l47_rel_err}, cos={l47_cos}, ldiff={l47_loss_diff}"
    print(
        f"  [0b L47 T=64 C=32 fp32 PARITY PASS] rel_err={l47_rel_err:.3e} (<1e-5), "
        f"cos={l47_cos:.8f}, max_loss_diff={l47_loss_diff:.3e}",
        flush=True,
    )

    # 0c. All-48-Layer Exact fp32 Parity on T=16 (chunkwise GPU kernels vs sequential token-by-token)
    T_all = 16
    inp_16 = torch.tensor(dev_toks[:T_all], dtype=torch.long, device=device)
    tgt_16 = torch.tensor(dev_toks[1 : T_all + 1], dtype=torch.long, device=device)
    emb_32 = model["embedding"].float()
    # Share ONE fp32 layer list across all timesteps (avoids per-step duplicate weight copies in autograd)
    layers_32 = [_fp32_layer_from_bf16(model["layers"][l]) for l in range(L)]

    def _run_all48_seq_online_fp32(mode: str) -> Tuple[List[float], List[torch.Tensor]]:
        ads_s = build_adapters(DEV_SEED, device, init_A_std=0.05, require_A_grad=False)
        st_s = init_gpu_states(device, include_xi=(mode == "xi"))
        grads_s = [torch.zeros_like(ad.A_r) for ad in ads_s]
        losses_s: List[float] = []
        for t in range(T_all):
            h = emb_32[inp_16[t]].detach()
            res = None
            probes: List[torch.Tensor] = []
            phis: List[torch.Tensor] = []
            for l in range(L):
                lw = layers_32[l]
                stl = st_s[l]
                ad = ads_s[l]
                res = h if res is None else (res + h)
                x = rms_norm_fp32(res, lw["norm_w"])
                zxbcdt = F.linear(x, lw["in_proj_w"])
                z = zxbcdt[:d_inner]
                xBC_in = zxbcdt[d_inner : d_inner + conv_dim]
                dt_in = zxbcdt[d_inner + conv_dim :]
                cs = torch.cat([stl["conv"].detach()[:, 1:], xBC_in[:, None]], dim=-1)
                stl["conv"] = cs.detach()
                xBC = F.silu((cs * lw["conv_w"].squeeze(1)).sum(dim=-1) + lw["conv_b"])
                x_conv = xBC[:d_inner].view(M, P)
                B_t, C_t = xBC[d_inner : d_inner + K], xBC[d_inner + K :]
                dv = ad(x.detach())
                x_write = x_conv + dv
                dt = F.softplus(dt_in + lw["dt_bias"])
                dA = torch.exp(dt * lw["A"])
                H = stl["H"].detach() * dA[:, None, None] + (dt[:, None] * x_write)[:, :, None] * B_t[None, None, :]
                stl["H"] = H.detach()
                with torch.no_grad():
                    z_t = ad.state.project_z(x)[0]  # [r]
                    if mode == "xi":
                        Xi = stl["Xi"] * dA[:, None, None] + (dt[:, None] * z_t[None, :])[:, :, None] * B_t[None, None, :]
                        stl["Xi"] = Xi
                        phis.append(torch.einsum("hrn,n->hr", Xi, C_t))
                    else:
                        coeff = dt.detach() * torch.dot(B_t.detach(), C_t.detach())
                        phis.append(coeff[:, None] * z_t[None, :])
                pr = torch.zeros((M, P), dtype=torch.float32, device=device, requires_grad=True)
                probes.append(pr)
                y = torch.einsum("hpn,n->hp", H, C_t) + lw["D"][:, None] * x_conv + pr
                h = F.linear(rms_norm_fp32(y.reshape(d_inner) * F.silu(z), lw["mixer_norm_w"]), lw["out_proj_w"])
            logits_t = F.linear(rms_norm_fp32(res + h, norm_f_32), lm_head_32)
            lt = F.cross_entropy(logits_t.unsqueeze(0), tgt_16[t : t + 1])
            losses_s.append(float(lt.item()))
            (lt / float(T_all)).backward()
            with torch.no_grad():
                for l in range(L):
                    grads_s[l].add_(torch.einsum("hp,hr->hpr", probes[l].grad, phis[l]))
        return losses_s, grads_s

    def _run_all48_chunk_online_fp32(mode: str) -> Tuple[List[float], List[torch.Tensor]]:
        ads_c = build_adapters(DEV_SEED, device, init_A_std=0.05, require_A_grad=False)
        st_c = init_gpu_states(device, include_xi=(mode == "xi"))
        h = emb_32[inp_16].detach()
        trig_all = torch.zeros((), dtype=torch.float32, device=device, requires_grad=True)
        res = None
        holders: List[List[Optional[torch.Tensor]]] = [[None] for _ in range(L)]
        for l in range(L):
            lw = layers_32[l]
            stl = st_c[l]
            ad = ads_c[l]
            res = h if res is None else (res + h)
            x = rms_norm_fp32(res, lw["norm_w"])
            zxbcdt = F.linear(x, lw["in_proj_w"])
            z = zxbcdt[:, :d_inner]
            xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim]
            dt_in = zxbcdt[:, d_inner + conv_dim :]
            with torch.no_grad():
                conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.detach().T], dim=-1)
                stl["conv"] = conv_buf[:, -4:].contiguous()
                conv_prev_part = F.conv1d(
                    conv_buf[:, : T_all + 2].unsqueeze(0), lw["conv_w_pre3"], lw["conv_b"], groups=conv_dim
                ).squeeze(0).T
                z_seq = ad.state.project_z(x)
                dv = (z_seq @ ad.A_r.detach().reshape(d_inner, RANK).T).view(T_all, M, P)
            xBC = F.silu(conv_prev_part + xBC_in * lw["conv_w_cur"].unsqueeze(0))
            x_conv = xBC[:, :d_inner].view(T_all, M, P)
            B_t, C_t = xBC[:, d_inner : d_inner + K], xBC[:, d_inner + K :]
            x_write = x_conv + dv
            dt = F.softplus(dt_in + lw["dt_bias"])
            y_state = Mamba2ChunkedSpatialSSM.apply(
                x_write, dt, B_t, C_t, trig_all, lw["A"], stl, z_seq, mode, holders[l]
            )
            y = y_state + lw["D"].view(1, M, 1) * x_conv
            h = F.linear(rms_norm_fp32(y.reshape(T_all, d_inner) * F.silu(z), lw["mixer_norm_w"]), lw["out_proj_w"])
        logits_c = F.linear(rms_norm_fp32(res + h, norm_f_32), lm_head_32)
        l_vec = F.cross_entropy(logits_c, tgt_16, reduction="none")
        (l_vec.sum() / float(T_all)).backward()
        return l_vec.detach().tolist(), [h_l[0].detach().clone() for h_l in holders]

    def _run_all48_tbptt_pair_fp32(w_win: int) -> Tuple[float, float, float]:
        # Sequential reference
        ads_r = build_adapters(DEV_SEED, device, init_A_std=0.05, require_A_grad=True)
        st_r = init_gpu_states(device, include_xi=False)
        l_ref: List[float] = []
        acc_l = torch.zeros((), dtype=torch.float32, device=device)
        for t in range(T_all):
            h = emb_32[inp_16[t]]
            res = None
            for l in range(L):
                lw32 = layers_32[l]
                stl = st_r[l]
                res, h, ncs, nH = _seq_layer_step_bptt_fp32(res, h, stl["conv"], stl["H"], lw32, ads_r[l])
                stl["conv"], stl["H"] = ncs, nH
            logits_t = F.linear(rms_norm_fp32(res + h, norm_f_32), lm_head_32)
            lt = F.cross_entropy(logits_t.unsqueeze(0), tgt_16[t : t + 1])
            l_ref.append(float(lt.item()))
            acc_l = acc_l + lt
            if (t + 1) % w_win == 0:
                (acc_l / float(T_all)).backward()
                acc_l = torch.zeros((), dtype=torch.float32, device=device)
                detach_states(st_r)
        gr = torch.cat([ad.A_r.grad.detach().reshape(-1) for ad in ads_r])

        # Chunkwise candidate
        ads_c = build_adapters(DEV_SEED, device, init_A_std=0.05, require_A_grad=True)
        st_c = init_gpu_states(device, include_xi=False)
        l_cw: List[float] = []
        for s in range(0, T_all, w_win):
            e = s + w_win
            h = emb_32[inp_16[s:e]]
            res = None
            for l in range(L):
                lw = layers_32[l]
                stl = st_c[l]
                res = h if res is None else (res + h)
                x = rms_norm_fp32(res, lw["norm_w"])
                zxbcdt = F.linear(x, lw["in_proj_w"])
                z = zxbcdt[:, :d_inner]
                xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim]
                dt_in = zxbcdt[:, d_inner + conv_dim :]
                conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.T], dim=-1)
                stl["conv"] = conv_buf[:, -4:]
                xBC = F.silu(
                    F.conv1d(conv_buf.unsqueeze(0), lw["conv_w"], lw["conv_b"], groups=conv_dim).squeeze(0).T
                )
                x_conv = xBC[:, :d_inner].view(w_win, M, P)
                B_t, C_t = xBC[:, d_inner : d_inner + K], xBC[:, d_inner + K :]
                x_write = x_conv + ads_c[l](x)
                dt = F.softplus(dt_in + lw["dt_bias"])
                y_state, H_new = mamba2_ssd_chunk_differentiable(stl["H"], x_write, dt, B_t, C_t, lw["A"])
                stl["H"] = H_new
                y = y_state + lw["D"].view(1, M, 1) * x_conv
                h = F.linear(rms_norm_fp32(y.reshape(w_win, d_inner) * F.silu(z), lw["mixer_norm_w"]), lw["out_proj_w"])
            logits_c = F.linear(rms_norm_fp32(res + h, norm_f_32), lm_head_32)
            l_vec = F.cross_entropy(logits_c, tgt_16[s:e], reduction="none")
            l_cw.extend(l_vec.detach().tolist())
            (l_vec.sum() / float(T_all)).backward()
            detach_states(st_c)
        gc_vec = torch.cat([ad.A_r.grad.detach().reshape(-1) for ad in ads_c])

        rel = float((gc_vec - gr).norm().item() / (gr.norm().item() + 1e-12))
        cos = float(F.cosine_similarity(gc_vec.unsqueeze(0), gr.unsqueeze(0)).item())
        ldiff = max(abs(a - b) for a, b in zip(l_ref, l_cw))
        return rel, cos, ldiff

    all48_checks: Dict[str, Any] = {}
    for mode_name, arm_label in (("xi", "rightlora_xi"), ("d0", "d0_online")):
        ls, gs = _run_all48_seq_online_fp32(mode_name)
        lc, gc_list = _run_all48_chunk_online_fp32(mode_name)
        gr = torch.cat([x.reshape(-1) for x in gs])
        gf = torch.cat([x.reshape(-1) for x in gc_list])
        rel = float((gf - gr).norm().item() / (gr.norm().item() + 1e-12))
        cos = float(F.cosine_similarity(gf.unsqueeze(0), gr.unsqueeze(0)).item())
        ldiff = max(abs(a - b) for a, b in zip(ls, lc))
        assert rel < 1e-5 and cos > 0.999999 and ldiff < 1e-4, f"All-48 {arm_label} FAILED: {rel}, {cos}, {ldiff}"
        all48_checks[arm_label] = {
            "T": T_all,
            "grad_rel_err_fp32": rel,
            "grad_cos_fp32": cos,
            "max_loss_abs_diff": ldiff,
            "pass": True,
        }
        print(
            f"  [0c ALL-48 {arm_label:12s} PASS] rel_err={rel:.3e}, cos={cos:.8f}, max_loss_diff={ldiff:.3e}",
            flush=True,
        )

    for w_win, arm_label in ((4, "tbptt_w4"), (16, "tbptt_w16_chunk_kernel")):
        rel, cos, ldiff = _run_all48_tbptt_pair_fp32(w_win)
        assert rel < 1e-5 and cos > 0.999999 and ldiff < 1e-4, f"All-48 {arm_label} FAILED: {rel}, {cos}, {ldiff}"
        all48_checks[arm_label] = {
            "T": T_all,
            "w": w_win,
            "grad_rel_err_fp32": rel,
            "grad_cos_fp32": cos,
            "max_loss_abs_diff": ldiff,
            "pass": True,
        }
        print(
            f"  [0c ALL-48 {arm_label:22s} PASS] rel_err={rel:.3e}, cos={cos:.8f}, max_loss_diff={ldiff:.3e}",
            flush=True,
        )

    # Also verify batched-window TBPTT-w4 kernel in fp32 against sequential token-by-token TBPTT-w4!
    def _run_all48_tbptt_w4_batched_fp32() -> Tuple[float, float, float]:
        # Sequential reference (w=4)
        w_win = 4
        ads_r = build_adapters(DEV_SEED, device, init_A_std=0.05, require_A_grad=True)
        st_r = init_gpu_states(device, include_xi=False)
        l_ref: List[float] = []
        acc_l = torch.zeros((), dtype=torch.float32, device=device)
        for t in range(T_all):
            h = emb_32[inp_16[t]]
            res = None
            for l in range(L):
                stl = st_r[l]
                res, h, ncs, nH = _seq_layer_step_bptt_fp32(res, h, stl["conv"], stl["H"], layers_32[l], ads_r[l])
                stl["conv"], stl["H"] = ncs, nH
            logits_t = F.linear(rms_norm_fp32(res + h, norm_f_32), lm_head_32)
            lt = F.cross_entropy(logits_t.unsqueeze(0), tgt_16[t : t + 1])
            l_ref.append(float(lt.item()))
            acc_l = acc_l + lt
            if (t + 1) % w_win == 0:
                (acc_l / float(T_all)).backward()
                acc_l = torch.zeros((), dtype=torch.float32, device=device)
                detach_states(st_r)
        gr = torch.cat([ad.A_r.grad.detach().reshape(-1) for ad in ads_r])

        # Batched-window candidate (n_ch = T_all // 4 = 4 windows simultaneously in fp32)
        n_ch = T_all // w_win
        ads_b = build_adapters(DEV_SEED, device, init_A_std=0.05, require_A_grad=True)
        st_b = init_gpu_states(device, include_xi=False)
        conv_pre3_starts: List[torch.Tensor] = []
        H_starts: List[torch.Tensor] = []
        with torch.no_grad():
            h = emb_32[inp_16]
            res = None
            for l in range(L):
                lw = layers_32[l]
                stl = st_b[l]
                res = h if res is None else (res + h)
                x = rms_norm_fp32(res, lw["norm_w"])
                zxbcdt = F.linear(x, lw["in_proj_w"])
                z = zxbcdt[:, :d_inner]
                xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim]
                dt_in = zxbcdt[:, d_inner + conv_dim :]
                conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.T], dim=-1)
                stl["conv"] = conv_buf[:, -4:].contiguous()
                c_pre3 = conv_buf[:, : (n_ch - 1) * w_win + 3].unfold(1, 3, w_win).permute(1, 0, 2).contiguous()
                conv_pre3_starts.append(c_pre3)
                xBC = F.silu(
                    F.conv1d(conv_buf.unsqueeze(0), lw["conv_w"], lw["conv_b"], groups=conv_dim).squeeze(0).T
                )
                x_conv = xBC[:, :d_inner].view(T_all, M, P)
                B_t, C_t = xBC[:, d_inner : d_inner + K], xBC[:, d_inner + K :]
                x_write = x_conv + ads_b[l](x)
                dt = F.softplus(dt_in + lw["dt_bias"])
                x_write_b = x_write.view(n_ch, w_win, M, P)
                dt_b = dt.view(n_ch, w_win, M)
                B_b, C_b = B_t.view(n_ch, w_win, K), C_t.view(n_ch, w_win, K)
                log_lam_b = (dt_b * lw["A"].view(1, 1, M)).transpose(1, 2)
                g_b = torch.cumsum(log_lam_b, dim=-1)
                g_last_b = g_b[:, :, -1:]
                exp_g_last_b = torch.exp(g_last_b).unsqueeze(-1)
                scale_end_b = torch.exp(g_last_b - g_b)
                w_b = (dt_b.unsqueeze(-1) * x_write_b).transpose(1, 2)
                dH_b = torch.matmul((w_b * scale_end_b.unsqueeze(-1)).transpose(-1, -2), B_b.unsqueeze(1))
                H_st_l = torch.empty((n_ch, M, P, K), dtype=torch.float32, device=device)
                H_cur = stl["H"]
                for ci in range(n_ch):
                    H_st_l[ci] = H_cur
                    H_cur = exp_g_last_b[ci] * H_cur + dH_b[ci]
                stl["H"] = H_cur
                H_starts.append(H_st_l)
                if l < L - 1:
                    y_state_b = mamba2_ssd_batched_differentiable(H_st_l, x_write_b, dt_b, B_b, C_b, lw["A"])
                    y = y_state_b.reshape(T_all, M, P) + lw["D"].view(1, M, 1) * x_conv
                    h = F.linear(rms_norm_fp32(y.reshape(T_all, d_inner) * F.silu(z), lw["mixer_norm_w"]), lw["out_proj_w"])

        h = emb_32[inp_16.view(n_ch, w_win)]
        res_b = None
        for l in range(L):
            lw = layers_32[l]
            res_b = h if res_b is None else (res_b + h)
            x = rms_norm_fp32(res_b, lw["norm_w"])
            zxbcdt = F.linear(x, lw["in_proj_w"])
            z = zxbcdt[:, :, :d_inner]
            xBC_in = zxbcdt[:, :, d_inner : d_inner + conv_dim]
            dt_in = zxbcdt[:, :, d_inner + conv_dim :]
            cb = torch.cat([conv_pre3_starts[l], xBC_in.transpose(1, 2)], dim=-1)
            xBC = F.silu(F.conv1d(cb, lw["conv_w"], lw["conv_b"], groups=conv_dim).transpose(1, 2))
            x_conv = xBC[:, :, :d_inner].view(n_ch, w_win, M, P)
            B_t, C_t = xBC[:, :, d_inner : d_inner + K], xBC[:, :, d_inner + K :]
            x_write = x_conv + ads_b[l](x)
            dt = F.softplus(dt_in + lw["dt_bias"])
            y_state = mamba2_ssd_batched_differentiable(H_starts[l], x_write, dt, B_t, C_t, lw["A"])
            y = y_state + lw["D"].view(1, 1, M, 1) * x_conv
            h = F.linear(rms_norm_fp32(y.reshape(n_ch, w_win, d_inner) * F.silu(z), lw["mixer_norm_w"]), lw["out_proj_w"])
        logits_b = F.linear(rms_norm_fp32((res_b + h).reshape(T_all, SPEC["D"]), norm_f_32), lm_head_32)
        l_vec = F.cross_entropy(logits_b, tgt_16, reduction="none")
        (l_vec.sum() / float(T_all)).backward()
        gb = torch.cat([ad.A_r.grad.detach().reshape(-1) for ad in ads_b])
        rel = float((gb - gr).norm().item() / (gr.norm().item() + 1e-12))
        cos = float(F.cosine_similarity(gb.unsqueeze(0), gr.unsqueeze(0)).item())
        ldiff = max(abs(a - b) for a, b in zip(l_ref, l_vec.detach().tolist()))
        return rel, cos, ldiff

    rel_b4, cos_b4, ldiff_b4 = _run_all48_tbptt_w4_batched_fp32()
    assert rel_b4 < 1e-5 and cos_b4 > 0.999999 and ldiff_b4 < 1e-4, f"Batched TBPTT-w4 FAILED: {rel_b4}, {cos_b4}, {ldiff_b4}"
    all48_checks["tbptt_w4_batched"] = {
        "T": T_all,
        "w": 4,
        "grad_rel_err_fp32": rel_b4,
        "grad_cos_fp32": cos_b4,
        "max_loss_abs_diff": ldiff_b4,
        "pass": True,
    }
    print(
        f"  [0c ALL-48 tbptt_w4_batched       PASS] rel_err={rel_b4:.3e}, cos={cos_b4:.8f}, max_loss_diff={ldiff_b4:.3e}",
        flush=True,
    )

    # Free temporary fp32 sanity tensors cleanly
    del layers_32, emb_32, lm_head_32, lw47, res_47_in, h_47_in, ad_bptt, ad_cw, grad_bptt_47, grad_cw_47
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    return {
        "checkpoint_sanity": {
            "prompt": prompt,
            "top1_token": pred_tok,
            "top1_prob": top5[0][1],
            "top5": top5,
            "pass": True,
        },
        "top_layer_L47_chunkwise_vs_bptt_fp32": {
            "T": T_l47,
            "C": C_l47,
            "n_chunks": T_l47 // C_l47,
            "init_A_std": 0.05,
            "grad_rel_err_fp32": l47_rel_err,
            "grad_cos_fp32": l47_cos,
            "max_loss_abs_diff": l47_loss_diff,
            "threshold": 1e-5,
            "pass": l47_pass,
        },
        "all_48_layers_chunkwise_vs_sequential_fp32": all48_checks,
        "all_passed": True,
    }


# =============================================================================
# Core Live GPU Streaming Runner (All 6 Arms)
# =============================================================================

def run_live_gpu_stream(
    toks: Sequence[int],
    n_bytes: int,
    model: Dict[str, Any],
    arm: str,
    lr: float,
    seed: int,
    device: torch.device,
    *,
    svd_B_r_layers: Optional[List[torch.Tensor]] = None,
    accum: int = ACCUM,
    grad_clip: float = GRAD_CLIP,
) -> Dict[str, Any]:
    """Run one complete live streaming adaptation pass on 48-layer Mamba-2-1.3B on RX 7900 XTX."""
    assert arm in ("frozen", "d0_online", "tbptt_w4", "tbptt_w32", "rightlora_xi", "rightlora_xi_svdB")
    T_actual = len(toks) - 1
    assert T_actual > 0 and T_actual % accum == 0

    # Clean GPU memory & reset peak stats strictly per run
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    base_alloc_mib = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
    torch.cuda.reset_peak_memory_stats(device)

    toks_t = torch.tensor(toks, dtype=torch.long, device=device)
    use_xi = arm in ("rightlora_xi", "rightlora_xi_svdB")
    use_tbptt = arm in ("tbptt_w4", "tbptt_w32")
    tbptt_w = 4 if arm == "tbptt_w4" else (32 if arm == "tbptt_w32" else 0)

    ads: Optional[List[RightActionValueLoRA]] = None
    opt: Optional[torch.optim.Adam] = None
    if arm != "frozen":
        ads = build_adapters(
            seed=seed,
            device=device,
            rank=RANK,
            alpha=ALPHA,
            init_A_std=0.0,
            svd_B_r_layers=(svd_B_r_layers if arm == "rightlora_xi_svdB" else None),
            require_A_grad=use_tbptt,
        )
        opt = torch.optim.Adam([ad.A_r for ad in ads], lr=lr)

    states = init_gpu_states(device, include_xi=use_xi, rank=RANK)

    losses_gpu = torch.empty((T_actual,), dtype=torch.float32, device=device)
    pre_clip_norms: List[float] = []
    clipped_steps = 0
    n_adam_steps = 0
    all_finite = True

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for s in range(0, T_actual, accum):
        e = s + accum
        inp_ids = toks_t[s:e]
        tgt_ids = toks_t[s + 1 : e + 1]

        if arm == "frozen":
            with torch.no_grad():
                logits = forward_chunk_frozen(inp_ids, model, states)
                l_vec = F.cross_entropy(logits, tgt_ids, reduction="none")
                losses_gpu[s:e] = l_vec

        elif arm in ("rightlora_xi", "rightlora_xi_svdB", "d0_online"):
            assert ads is not None and opt is not None
            mode_str = "xi" if use_xi else "d0"
            logits, grad_holders = forward_chunk_online(inp_ids, model, states, ads, mode=mode_str)
            l_vec = F.cross_entropy(logits, tgt_ids, reduction="none")
            losses_gpu[s:e] = l_vec.detach()
            (l_vec.sum() / float(accum)).backward()

            with torch.no_grad():
                grads = [gh[0] for gh in grad_holders]
                tot_sq = torch.zeros((), dtype=torch.float32, device=device)
                for g in grads:
                    assert g is not None
                    tot_sq.add_(g.square().sum())
                gnorm = math.sqrt(float(tot_sq.item()))
                if not math.isfinite(gnorm):
                    all_finite = False
                pre_clip_norms.append(gnorm)
                if gnorm > grad_clip:
                    clipped_steps += 1
                sc = min(1.0, grad_clip / (gnorm + 1e-12))
                for ad, g in zip(ads, grads):
                    assert g is not None
                    ad.A_r.grad = g * sc
            opt.step()
            opt.zero_grad(set_to_none=True)
            n_adam_steps += 1

        elif arm == "tbptt_w4":
            assert ads is not None and opt is not None
            opt.zero_grad(set_to_none=True)
            logits_w = forward_chunk_tbptt_w4_batched(inp_ids, model, states, ads, tbptt_w=4)
            l_vec_w = F.cross_entropy(logits_w, tgt_ids, reduction="none")
            losses_gpu[s:e] = l_vec_w.detach()
            (l_vec_w.sum() / float(accum)).backward()

            with torch.no_grad():
                tot_sq = torch.zeros((), dtype=torch.float32, device=device)
                for ad in ads:
                    if ad.A_r.grad is not None:
                        tot_sq.add_(ad.A_r.grad.square().sum())
                gnorm = math.sqrt(float(tot_sq.item()))
                if not math.isfinite(gnorm):
                    all_finite = False
                pre_clip_norms.append(gnorm)
                if gnorm > grad_clip:
                    clipped_steps += 1
                sc = min(1.0, grad_clip / (gnorm + 1e-12))
                for ad in ads:
                    if ad.A_r.grad is not None:
                        ad.A_r.grad.mul_(sc)
            opt.step()
            opt.zero_grad(set_to_none=True)
            n_adam_steps += 1

        elif arm == "tbptt_w32":
            assert ads is not None and opt is not None
            opt.zero_grad(set_to_none=True)
            logits_w = forward_chunk_tbptt(inp_ids, model, states, ads)
            l_vec_w = F.cross_entropy(logits_w, tgt_ids, reduction="none")
            losses_gpu[s:e] = l_vec_w.detach()
            (l_vec_w.sum() / float(accum)).backward()
            detach_states(states)

            with torch.no_grad():
                tot_sq = torch.zeros((), dtype=torch.float32, device=device)
                for ad in ads:
                    if ad.A_r.grad is not None:
                        tot_sq.add_(ad.A_r.grad.square().sum())
                gnorm = math.sqrt(float(tot_sq.item()))
                if not math.isfinite(gnorm):
                    all_finite = False
                pre_clip_norms.append(gnorm)
                if gnorm > grad_clip:
                    clipped_steps += 1
                sc = min(1.0, grad_clip / (gnorm + 1e-12))
                for ad in ads:
                    if ad.A_r.grad is not None:
                        ad.A_r.grad.mul_(sc)
            opt.step()
            opt.zero_grad(set_to_none=True)
            n_adam_steps += 1

    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)

    losses_cpu = losses_gpu.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(losses_cpu).all():
        all_finite = False

    if ads is not None:
        with torch.no_grad():
            a_all = torch.cat([ad.A_r.detach().reshape(-1) for ad in ads])
            if not bool(torch.isfinite(a_all).all().item()):
                all_finite = False
            final_a_fro = float(a_all.norm().item())
            max_abs_a = float(a_all.abs().max().item())
    else:
        final_a_fro = 0.0
        max_abs_a = 0.0

    # Release stream allocations cleanly before returning
    del toks_t, states, ads, opt, losses_gpu
    gc.collect()
    torch.cuda.empty_cache()

    q = T_actual // 4
    h_len = T_actual // 2
    o_len = T_actual // 8
    q_nll = [float(np.mean(losses_cpu[i * q : (i + 1) * q])) for i in range(4)]
    q_ppl = [float(math.exp(min(x, 50.0))) for x in q_nll]
    h1_nll = float(np.mean(losses_cpu[:h_len]))
    h2_nll = float(np.mean(losses_cpu[h_len:]))
    o_nll = [float(np.mean(losses_cpu[i * o_len : (i + 1) * o_len])) for i in range(8)]
    ov_nll = float(np.mean(losses_cpu))
    max_tok_loss = float(np.max(losses_cpu))
    ov_bpb = float((ov_nll * T_actual / math.log(2.0)) / float(n_bytes))

    return {
        "arm": arm,
        "lr": float(lr),
        "seed": int(seed),
        "n_tokens": int(T_actual),
        "n_bytes": int(n_bytes),
        "overall_nll": ov_nll,
        "overall_ppl": float(math.exp(min(ov_nll, 50.0))),
        "overall_bpb": ov_bpb,
        "h1_nll": h1_nll,
        "h1_ppl": float(math.exp(min(h1_nll, 50.0))),
        "h2_nll": h2_nll,
        "h2_ppl": float(math.exp(min(h2_nll, 50.0))),
        "q1_nll": q_nll[0],
        "q2_nll": q_nll[1],
        "q3_nll": q_nll[2],
        "q4_nll": q_nll[3],
        "q_nll": q_nll,
        "q_ppl": q_ppl,
        "q4_ppl": q_ppl[3],
        "octile_nll": o_nll,
        "max_token_loss": max_tok_loss,
        "n_adam_steps": int(n_adam_steps),
        "clip_frac": float(clipped_steps) / float(max(1, n_adam_steps)) if arm != "frozen" else 0.0,
        "mean_pre_clip_grad_norm": float(np.mean(pre_clip_norms)) if pre_clip_norms else 0.0,
        "max_pre_clip_grad_norm": float(np.max(pre_clip_norms)) if pre_clip_norms else 0.0,
        "final_A_fro_norm": final_a_fro,
        "max_abs_A": max_abs_a,
        "finite": bool(all_finite and math.isfinite(ov_nll) and math.isfinite(final_a_fro)),
        "wall_time_s": round(wall_s, 3),
        "ms_per_tok": round(wall_s * 1000.0 / float(T_actual), 3),
        "tok_per_s": round(float(T_actual) / max(wall_s, 1e-9), 2),
        "base_vram_allocated_mib": round(base_alloc_mib, 2),
        "peak_vram_allocated_mib": round(peak_alloc_mib, 2),
        "delta_vram_allocated_mib": round(max(0.0, peak_alloc_mib - base_alloc_mib), 2),
        "peak_vram_reserved_mib": round(peak_res_mib, 2),
    }


# =============================================================================
# Step 3: Live 1.3B GPU VRAM Scaling Ladder (T=8,192, Physical Cap 22.5 GiB)
# =============================================================================

def run_step3_vram_ladder(
    dev_toks: Sequence[int],
    model: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Measure live peak GPU VRAM on real 48-layer Mamba-2-1.3B (bf16 weights + fp32 states):
      - RightLoRA (C=32) across T in [128, 512, 2048, 8192] (FLAT O(1) VRAM)
      - Sub-chunked TBPTT (C_sub = min(w, 32)) across w in [4, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
        stopping cleanly on physical 22.5 GiB OOM!
    """
    print("\n=== Step 3: Live 1.3B GPU VRAM Scaling Ladder (Physical Cap = 22.5 GiB) ===", flush=True)
    toks_t = torch.tensor(dev_toks[: T_LEN + 1], dtype=torch.long, device=device)

    # 3a. RightLoRA (C=32) across T in [128, 512, 2048, 8192]
    rl_horizons = [128, 512, 2048, 8192]
    rightlora_ladder: List[Dict[str, Any]] = []
    for T_h in rl_horizons:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        base_mib = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
        torch.cuda.reset_peak_memory_stats(device)

        ads = build_adapters(DEV_SEED, device, require_A_grad=False)
        opt = torch.optim.Adam([ad.A_r for ad in ads], lr=5e-4)
        states = init_gpu_states(device, include_xi=True, rank=RANK)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for s in range(0, T_h, CHUNK_SIZE):
            e = s + CHUNK_SIZE
            logits, holders = forward_chunk_online(toks_t[s:e], model, states, ads, mode="xi")
            loss = F.cross_entropy(logits, toks_t[s + 1 : e + 1])
            loss.backward()
            with torch.no_grad():
                for ad, gh in zip(ads, holders):
                    ad.A_r.grad = gh[0]
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        dt_s = time.perf_counter() - t0
        pk_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        pk_res = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
        entry = {
            "method": "rightlora_xi_c32",
            "T": T_h,
            "credit_horizon": T_h,
            "chunk_size": CHUNK_SIZE,
            "oom": False,
            "base_vram_allocated_mib": round(base_mib, 2),
            "peak_vram_allocated_mib": round(pk_alloc, 2),
            "delta_vram_allocated_mib": round(max(0.0, pk_alloc - base_mib), 2),
            "peak_vram_reserved_mib": round(pk_res, 2),
            "wall_time_s": round(dt_s, 3),
            "tok_per_s": round(float(T_h) / max(dt_s, 1e-9), 2),
        }
        rightlora_ladder.append(entry)
        print(
            f"  [RightLoRA C=32] T={T_h:4d} (credit={T_h:4d}): "
            f"alloc={pk_alloc:7.1f} MiB (delta={entry['delta_vram_allocated_mib']:6.1f} MiB), "
            f"res={pk_res:7.1f} MiB | {entry['tok_per_s']:7.1f} tok/s",
            flush=True,
        )
        del ads, opt, states
        gc.collect()
        torch.cuda.empty_cache()

    # 3b. Sub-Chunked TBPTT-w (C_sub = min(w, 32), strictly O(w) activation graph)
    w_grid = [4, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    tbptt_ladder: List[Dict[str, Any]] = []
    first_oom_w: Optional[int] = None

    for w_win in w_grid:
        if first_oom_w is not None:
            tbptt_ladder.append(
                {
                    "method": "tbptt_subchunked",
                    "w": w_win,
                    "sub_chunk": min(w_win, CHUNK_SIZE),
                    "oom": True,
                    "skipped_after_prior_oom": True,
                    "oom_cap_gib": VRAM_CAP_GIB,
                }
            )
            continue

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        base_mib = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
        torch.cuda.reset_peak_memory_stats(device)

        ads = build_adapters(DEV_SEED, device, require_A_grad=True)
        opt = torch.optim.Adam([ad.A_r for ad in ads], lr=5e-4)
        states = init_gpu_states(device, include_xi=False)
        c_sub = min(w_win, CHUNK_SIZE)

        loss_acc = None
        logits = None
        try:
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), dtype=torch.float32, device=device)
            for s in range(0, w_win, c_sub):
                e = s + c_sub
                logits = forward_chunk_tbptt(toks_t[s:e], model, states, ads)
                loss_acc = loss_acc + F.cross_entropy(logits, toks_t[s + 1 : e + 1], reduction="sum") / float(w_win)
            loss_acc.backward()
            detach_states(states)
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            dt_s = time.perf_counter() - t0
            pk_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            pk_res = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
            entry = {
                "method": "tbptt_subchunked",
                "w": w_win,
                "sub_chunk": c_sub,
                "oom": False,
                "base_vram_allocated_mib": round(base_mib, 2),
                "peak_vram_allocated_mib": round(pk_alloc, 2),
                "delta_vram_allocated_mib": round(max(0.0, pk_alloc - base_mib), 2),
                "peak_vram_reserved_mib": round(pk_res, 2),
                "window_wall_time_s": round(dt_s, 4),
                "tok_per_s": round(float(w_win) / max(dt_s, 1e-9), 2),
            }
            tbptt_ladder.append(entry)
            print(
                f"  [TBPTT w={w_win:4d}, C_sub={c_sub:2d}] "
                f"alloc={pk_alloc:8.1f} MiB (delta={entry['delta_vram_allocated_mib']:8.1f} MiB), "
                f"res={pk_res:8.1f} MiB | {entry['tok_per_s']:7.1f} tok/s",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError as e:
            first_oom_w = w_win
            pk_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            pk_res = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
            entry = {
                "method": "tbptt_subchunked",
                "w": w_win,
                "sub_chunk": c_sub,
                "oom": True,
                "skipped_after_prior_oom": False,
                "oom_cap_gib": VRAM_CAP_GIB,
                "peak_vram_allocated_before_oom_mib": round(pk_alloc, 2),
                "peak_vram_reserved_before_oom_mib": round(pk_res, 2),
                "oom_message": str(e)[:240],
            }
            tbptt_ladder.append(entry)
            print(
                f"  [TBPTT w={w_win:4d}, C_sub={c_sub:2d}] OOM (> {VRAM_CAP_GIB:.1f} GiB cap; "
                f"peak_before_oom={pk_alloc:.1f} MiB alloc / {pk_res:.1f} MiB res)!",
                flush=True,
            )
        finally:
            del loss_acc, logits, ads, opt, states
            gc.collect()
            torch.cuda.empty_cache()

    # Fit linear activation VRAM slope (MiB / token) across successful TBPTT points
    fit_pts = [x for x in tbptt_ladder if not x.get("oom") and x["w"] >= 32]
    if len(fit_pts) < 2:
        fit_pts = [x for x in tbptt_ladder if not x.get("oom") and x["w"] >= 16]
    slope_mib_per_tok = None
    proj_w8192_gib = None
    if len(fit_pts) >= 2:
        ws = np.array([x["w"] for x in fit_pts], dtype=np.float64)
        ds = np.array([x["delta_vram_allocated_mib"] for x in fit_pts], dtype=np.float64)
        slope, intercept = np.polyfit(ws, ds, 1)
        slope_mib_per_tok = round(float(slope), 4)
        base_m = fit_pts[0]["base_vram_allocated_mib"]
        proj_w8192_gib = round((base_m + intercept + slope * 8192.0) / 1024.0, 2)

    del toks_t
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "vram_cap_gib": VRAM_CAP_GIB,
        "rightlora_c32_flat_scaling": rightlora_ladder,
        "tbptt_subchunked_scaling": tbptt_ladder,
        "first_tbptt_oom_w": first_oom_w,
        "tbptt_linear_slope_mib_per_tok": slope_mib_per_tok,
        "tbptt_projected_w8192_total_vram_gib": proj_w8192_gib,
    }


# =============================================================================
# Exact Statistical Helpers (Full Float64 Precision)
# =============================================================================

def summarize_exact(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    ci95 = t_crit * se
    return {
        "n": int(n),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "se": round(se, 4),
        "ci95_half": round(ci95, 4),
        "ci95_low": round(mean - ci95, 4),
        "ci95_high": round(mean + ci95, 4),
        "median": round(float(np.median(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "raw": [float(x) for x in arr],
    }


def paired_test_exact(a: Sequence[float], b: Sequence[float], lower_is_better: bool = True) -> Dict[str, Any]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    n = len(diff)
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = std_diff / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    dz = (mean_diff / std_diff) if std_diff > 1e-15 else 0.0

    if std_diff < 1e-15:
        t_stat = float("inf") if abs(mean_diff) > 1e-15 else 0.0
        p_t = 0.0 if abs(mean_diff) > 1e-15 else 1.0
    else:
        tres = stats.ttest_rel(xa, xb)
        t_stat = float(tres.statistic)
        p_t = float(tres.pvalue)

    if np.all(np.abs(diff) < 1e-15):
        w_stat, p_w = 0.0, 1.0
    else:
        wres = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox", method="exact")
        w_stat = float(wres.statistic)
        p_w = float(wres.pvalue)

    wins_a = int(np.sum(xa < xb)) if lower_is_better else int(np.sum(xa > xb))
    return {
        "n": int(n),
        "mean_diff": round(mean_diff, 4),
        "mean_diff_exact": mean_diff,
        "std_diff": round(std_diff, 4),
        "ci95_half": round(t_crit * se, 4),
        "ci95_low": round(mean_diff - t_crit * se, 4),
        "ci95_high": round(mean_diff + t_crit * se, 4),
        "cohens_dz": round(dz, 4),
        "t_stat": round(t_stat, 4) if math.isfinite(t_stat) else str(t_stat),
        "p_ttest": float(p_t),
        "w_stat": round(w_stat, 4),
        "p_wilcoxon": float(p_w),
        "wins_a_over_b": wins_a,
        "per_article_diff": [round(float(x), 6) for x in diff],
    }


def apply_holm(family: Dict[str, Dict[str, Any]], p_key: str) -> None:
    keys = list(family.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: family[k][p_key])
    running_max = 0.0
    for rank, k in enumerate(order):
        adj = min(1.0, family[k][p_key] * (m - rank))
        running_max = max(running_max, adj)
        family[k][f"{p_key}_holm"] = float(running_max)


# =============================================================================
# Main End-to-End Orchestrator
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Live GPU Online Adaptation of 48-Layer Mamba-2-1.3B on RX 7900 XTX")
    parser.add_argument("--only-step0", action="store_true", help="Run only Step 0 parity & sanity gate")
    parser.add_argument("--n-test", type=int, default=10, help="Number of held-out test articles (default 10; auto-capped to 5 only if slow)")
    parser.add_argument("--force-n-test", action="store_true", help="Always use --n-test without timing auto-cap")
    args = parser.parse_args()

    t_global = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU is required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    tot_gib = props.total_memory / (1024.0 ** 3)
    cap_frac = min(0.95, VRAM_CAP_GIB / tot_gib)
    torch.cuda.set_per_process_memory_fraction(cap_frac, device=0)

    print("=" * 96, flush=True)
    print(f"V7 LIVE GPU ONLINE ADAPTATION: REAL 48-LAYER MAMBA-2-1.3B ON {torch.cuda.get_device_name(device)}", flush=True)
    print(f"ROCm/PyTorch={torch.__version__} | VRAM={tot_gib:.2f} GiB | Enforced Cap={cap_frac * tot_gib:.2f} GiB", flush=True)
    print("=" * 96, flush=True)

    # Verify frozen SHA-256 lock & manifest
    sha_start = verify_protocol_sha256()
    ckpt_sha = sha256_file(MAMBA2_1B_CKPT)
    print(f"[Lock] 6/6 frozen src/rightlora/ SHA-256 VERIFIED ({sha_start['protocol_id']}), ckpt_sha={ckpt_sha[:12]}", flush=True)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    dev_doc = manifest["dev"]
    test_docs_all = manifest["test"]
    assert len(test_docs_all) == 10
    assert manifest["verification"]["max_16gram_token_overlap_across_all_11_streams"] == 0

    tok = SimpleGPTNeoXTokenizer(MAMBA2_TOK)

    def _load_doc_tokens(slug: str) -> Tuple[List[int], int]:
        txt = (OOD8K_DIR / f"{slug}.txt").read_text(encoding="utf-8")
        ids = tok.encode(txt)[: T_LEN + 1]
        assert len(ids) == T_LEN + 1, f"{slug} had only {len(ids)} tokens!"
        n_bytes = len(tok.decode(ids[1:]).encode("utf-8"))
        return ids, n_bytes

    dev_toks, dev_bytes = _load_doc_tokens(dev_doc["slug"])
    print(f"[Data] Loaded dev={dev_doc['slug']} (T={T_LEN}, {dev_bytes} UTF-8 bytes) + 10 test articles ready.", flush=True)

    # Load 48-layer Mamba-2-1.3B on GPU
    model = load_mamba2_1b_gpu_mixed(device)
    print(
        f"[Model] Loaded Mamba-2-1.3B (bf16 weights + fp32 norms/conv/states, tied={model['tied_embeddings']}) "
        f"in {model['load_s']:.2f}s | static VRAM = {model['weights_vram_mib']:.1f} MiB",
        flush=True,
    )

    # Precompute deterministic SVD-initialized frozen B_r for all 48 layers
    svd_B_r_layers, svd_meta = compute_svd_B_r_layers(model, rank=RANK, device=device)
    print(
        f"[SVD-B_r] Computed 48-layer top-{RANK} right singular vectors of W_v in {svd_meta['elapsed_s']:.2f}s "
        f"(ortho_err={svd_meta['max_orthonormality_err']:.2e}, mean_top{RANK}_energy={svd_meta['mean_top_r_energy_frac']:.4f})",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Step 0: GPU Sanity & Strict fp32 Parity Gate
    # -------------------------------------------------------------------------
    step0 = run_step0_parity_and_sanity(model, tok, dev_toks, device)
    if args.only_step0:
        print(f"\n[Step 0 ONLY DONE in {time.perf_counter() - t_global:.1f}s] All parity & sanity gates PASSED!", flush=True)
        return

    # -------------------------------------------------------------------------
    # Step 1: Independent Per-Arm Dev-Article LR Tuning (ZERO Test Leakage!)
    # -------------------------------------------------------------------------
    print("\n=== Step 1: Independent Per-Arm Dev-Article LR Sweep (dev_wiki_eu_ai, T=8,192, accum=32, C=32) ===", flush=True)
    dev_frozen = run_live_gpu_stream(dev_toks, dev_bytes, model, "frozen", 0.0, DEV_SEED, device)
    print(
        f"  [DEV frozen       ] NLL={dev_frozen['overall_nll']:.4f} (PPL={dev_frozen['overall_ppl']:6.2f}) "
        f"H2={dev_frozen['h2_nll']:.4f} Q4={dev_frozen['q4_nll']:.4f} | "
        f"{dev_frozen['wall_time_s']:5.2f}s ({dev_frozen['tok_per_s']:6.1f} tok/s) | "
        f"VRAM={dev_frozen['peak_vram_allocated_mib']:6.1f}/{dev_frozen['peak_vram_reserved_mib']:6.1f} MiB",
        flush=True,
    )

    dev_sweep_arms = ["d0_online", "tbptt_w4", "tbptt_w32", "rightlora_xi"]
    dev_runs: Dict[str, Any] = {"frozen": dev_frozen}
    selected_lrs: Dict[str, float] = {"frozen": 0.0}
    dev_selection_summary: Dict[str, Any] = {}

    for arm in dev_sweep_arms:
        rows: List[Dict[str, Any]] = []
        tested_lrs: List[float] = []

        def _eval_dev_lr(lr_val: float, tag: str = "") -> Dict[str, Any]:
            r = run_live_gpu_stream(dev_toks, dev_bytes, model, arm, lr_val, DEV_SEED, device)
            rows.append(r)
            tested_lrs.append(float(lr_val))
            print(
                f"  [DEV {arm:13s}{tag}] lr={lr_val:.1e} | NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) "
                f"H2={r['h2_nll']:.4f} Q4={r['q4_nll']:.4f} | max|A|={r['max_abs_A']:.3f} fin={r['finite']} | "
                f"{r['wall_time_s']:5.2f}s ({r['tok_per_s']:6.1f} tok/s) | "
                f"VRAM={r['peak_vram_allocated_mib']:6.1f}/{r['peak_vram_reserved_mib']:6.1f} MiB",
                flush=True,
            )
            return r

        for lr in DEV_LR_GRID:
            _eval_dev_lr(lr)

        # Auto-extend upward if best LR hits the upper grid boundary (ensures true interior dev optimum!)
        for lr_up in DEV_LR_EXTEND_UP:
            finite_now = [x for x in rows if x["finite"]]
            assert finite_now, f"All dev LR runs diverged for {arm}!"
            cur_best = min(finite_now, key=lambda x: (x["overall_nll"], x["q4_nll"]))
            if cur_best["lr"] < max(tested_lrs) - 1e-12:
                break
            _eval_dev_lr(lr_up, tag=" +UP")

        # Auto-extend downward if best LR hits the lower grid boundary
        for lr_dn in DEV_LR_EXTEND_DOWN:
            finite_now = [x for x in rows if x["finite"]]
            cur_best = min(finite_now, key=lambda x: (x["overall_nll"], x["q4_nll"]))
            if cur_best["lr"] > min(tested_lrs) + 1e-12:
                break
            _eval_dev_lr(lr_dn, tag=" +DN")

        rows.sort(key=lambda x: x["lr"])
        dev_runs[arm] = rows
        finite_rows = [x for x in rows if x["finite"]]
        assert finite_rows, f"All dev LR runs diverged for {arm}!"
        best = min(finite_rows, key=lambda x: (x["overall_nll"], x["q4_nll"]))
        best_q4 = min(finite_rows, key=lambda x: x["q4_nll"])
        selected_lrs[arm] = float(best["lr"])
        arm_grid = [float(x["lr"]) for x in rows]
        dev_selection_summary[arm] = {
            "selection_criterion": "lowest_dev_overall_nll",
            "base_lr_grid": DEV_LR_GRID,
            "evaluated_lr_grid": arm_grid,
            "selected_lr": float(best["lr"]),
            "selected_overall_nll": round(best["overall_nll"], 4),
            "selected_overall_ppl": round(best["overall_ppl"], 4),
            "selected_h2_nll": round(best["h2_nll"], 4),
            "selected_q4_nll": round(best["q4_nll"], 4),
            "delta_vs_frozen_overall_nll": round(best["overall_nll"] - dev_frozen["overall_nll"], 4),
            "delta_vs_frozen_q4_nll": round(best["q4_nll"] - dev_frozen["q4_nll"], 4),
            "interior_optimum_in_grid": bool(min(arm_grid) < best["lr"] < max(arm_grid)),
            "best_lr_by_q4_diagnostic": float(best_q4["lr"]),
            "overall_nll_by_lr": {f"{x['lr']:.1e}": round(x["overall_nll"], 4) for x in rows},
            "q4_nll_by_lr": {f"{x['lr']:.1e}": round(x["q4_nll"], 4) for x in rows},
        }
        print(
            f"  --> LOCKED {arm:13s}: best_lr={best['lr']:.1e} "
            f"(dev overall_nll={best['overall_nll']:.4f}, delta={best['overall_nll'] - dev_frozen['overall_nll']:+.4f}, "
            f"interior={dev_selection_summary[arm]['interior_optimum_in_grid']}, grid={[f'{g:.1e}' for g in arm_grid]})",
            flush=True,
        )

    # Dev 1-article check of SVD-initialized frozen B_r at rightlora_xi's selected LR
    selected_lrs["rightlora_xi_svdB"] = selected_lrs["rightlora_xi"]
    dev_svd = run_live_gpu_stream(
        dev_toks,
        dev_bytes,
        model,
        "rightlora_xi_svdB",
        selected_lrs["rightlora_xi"],
        DEV_SEED,
        device,
        svd_B_r_layers=svd_B_r_layers,
    )
    dev_runs["rightlora_xi_svdB"] = dev_svd
    dev_rl_best = next(x for x in dev_runs["rightlora_xi"] if abs(x["lr"] - selected_lrs["rightlora_xi"]) < 1e-12)
    print(
        f"  [DEV rightlora_svdB] lr={dev_svd['lr']:.1e} | NLL={dev_svd['overall_nll']:.4f} (PPL={dev_svd['overall_ppl']:6.2f}) "
        f"H2={dev_svd['h2_nll']:.4f} Q4={dev_svd['q4_nll']:.4f} (vs randB={dev_svd['overall_nll'] - dev_rl_best['overall_nll']:+.4f}) | "
        f"max|A|={dev_svd['max_abs_A']:.3f} fin={dev_svd['finite']} | "
        f"{dev_svd['wall_time_s']:5.2f}s | VRAM={dev_svd['peak_vram_allocated_mib']:6.1f} MiB",
        flush=True,
    )

    # Check timing budget for Step 2 (prefer full n=10 whenever <= 10 min!)
    est_1_article_all_6_s = (
        dev_frozen["wall_time_s"]
        + dev_runs["d0_online"][0]["wall_time_s"]
        + dev_runs["tbptt_w4"][0]["wall_time_s"]
        + dev_runs["tbptt_w32"][0]["wall_time_s"]
        + dev_rl_best["wall_time_s"]
        + dev_svd["wall_time_s"]
    )
    n_test = args.n_test
    if not args.force_n_test and (est_1_article_all_6_s * n_test > 660.0) and n_test > 5:
        n_test = 5
    test_docs = test_docs_all[:n_test]
    print(
        f"\n[Timing Budget] Measured 1-article all-6-arms total = {est_1_article_all_6_s:.1f}s -> "
        f"running locked held-out n={n_test} (projected ~{est_1_article_all_6_s * n_test:.0f}s)!",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Step 2: Locked Held-Out Real GPU Streaming Evaluation (6 Arms x n Articles)
    # -------------------------------------------------------------------------
    arms_order = ["frozen", "d0_online", "tbptt_w4", "tbptt_w32", "rightlora_xi", "rightlora_xi_svdB"]
    print(f"\n=== Step 2: Locked Held-Out Evaluation (n={n_test} Unseen 8,192-Token Basque Articles, 6 Arms) ===", flush=True)

    # Pre-tokenize held-out articles cleanly
    test_token_cache: Dict[str, Tuple[List[int], int]] = {
        td["slug"]: _load_doc_tokens(td["slug"]) for td in test_docs
    }

    by_arm: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in arms_order}
    raw_held_out_runs: List[Dict[str, Any]] = []
    total_runs = len(test_docs) * len(arms_order)
    done_runs = 0

    for td in test_docs:
        slug = td["slug"]
        seed = int(td["seed"])
        toks_art, n_bytes_art = test_token_cache[slug]
        for arm in arms_order:
            lr = selected_lrs[arm]
            r = run_live_gpu_stream(
                toks_art,
                n_bytes_art,
                model,
                arm,
                lr,
                seed,
                device,
                svd_B_r_layers=(svd_B_r_layers if arm == "rightlora_xi_svdB" else None),
            )
            r["index"] = int(td["index"])
            r["slug"] = slug
            r["title"] = td["title"]
            r["domain"] = td["domain"]
            by_arm[arm].append(r)
            raw_held_out_runs.append(r)
            done_runs += 1
            print(
                f"  [TEST {done_runs:2d}/{total_runs:2d}] {slug:25s} {arm:17s} lr={lr:.1e} | "
                f"NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) H2={r['h2_nll']:.4f} Q4={r['q4_nll']:.4f} | "
                f"VRAM={r['peak_vram_allocated_mib']:6.1f} MiB | {r['wall_time_s']:5.2f}s ({r['tok_per_s']:6.1f} t/s) "
                f"max|A|={r['max_abs_A']:.3f} fin={r['finite']}",
                flush=True,
            )

    # Aggregate arm summaries
    arm_summaries: Dict[str, Any] = {}
    for arm in arms_order:
        rows = by_arm[arm]
        q_traj_mean = [round(float(np.mean([r["q_nll"][i] for r in rows])), 4) for i in range(4)]
        q_traj_std = [round(float(np.std([r["q_nll"][i] for r in rows], ddof=1)), 4) for i in range(4)]
        q_ppl_mean = [round(float(np.mean([r["q_ppl"][i] for r in rows])), 4) for i in range(4)]
        o_traj_mean = [round(float(np.mean([r["octile_nll"][i] for r in rows])), 4) for i in range(8)]
        arm_summaries[arm] = {
            "locked_dev_lr": float(selected_lrs[arm]),
            "overall_nll": summarize_exact([r["overall_nll"] for r in rows]),
            "overall_ppl": summarize_exact([r["overall_ppl"] for r in rows]),
            "overall_bpb": summarize_exact([r["overall_bpb"] for r in rows]),
            "h1_nll": summarize_exact([r["h1_nll"] for r in rows]),
            "h2_nll": summarize_exact([r["h2_nll"] for r in rows]),
            "h2_ppl": summarize_exact([r["h2_ppl"] for r in rows]),
            "q4_nll": summarize_exact([r["q4_nll"] for r in rows]),
            "q4_ppl": summarize_exact([r["q4_ppl"] for r in rows]),
            "q1_to_q4_nll_mean": q_traj_mean,
            "q1_to_q4_nll_std": q_traj_std,
            "q1_to_q4_ppl_mean": q_ppl_mean,
            "octile_1_to_8_nll_mean": o_traj_mean,
            "wall_time_s": summarize_exact([r["wall_time_s"] for r in rows]),
            "tok_per_s": summarize_exact([r["tok_per_s"] for r in rows]),
            "peak_vram_allocated_mib": summarize_exact([r["peak_vram_allocated_mib"] for r in rows]),
            "delta_vram_allocated_mib": summarize_exact([r["delta_vram_allocated_mib"] for r in rows]),
            "peak_vram_reserved_mib": summarize_exact([r["peak_vram_reserved_mib"] for r in rows]),
            "mean_clip_frac": round(float(np.mean([r["clip_frac"] for r in rows])), 4),
            "mean_final_A_fro_norm": round(float(np.mean([r["final_A_fro_norm"] for r in rows])), 4),
            "max_abs_A_across_all": round(float(max(r["max_abs_A"] for r in rows)), 4),
            "max_token_loss_across_all": round(float(max(r["max_token_loss"] for r in rows)), 4),
            "all_finite": bool(all(r["finite"] for r in rows)),
            "per_article": [
                {
                    "index": r["index"],
                    "seed": r["seed"],
                    "slug": r["slug"],
                    "title": r["title"],
                    "domain": r["domain"],
                    "overall_nll": round(r["overall_nll"], 4),
                    "overall_ppl": round(r["overall_ppl"], 4),
                    "h2_nll": round(r["h2_nll"], 4),
                    "h2_ppl": round(r["h2_ppl"], 4),
                    "q4_nll": round(r["q4_nll"], 4),
                    "q4_ppl": round(r["q4_ppl"], 4),
                    "q_nll": [round(x, 4) for x in r["q_nll"]],
                    "wall_time_s": r["wall_time_s"],
                    "tok_per_s": r["tok_per_s"],
                    "peak_vram_allocated_mib": r["peak_vram_allocated_mib"],
                    "peak_vram_reserved_mib": r["peak_vram_reserved_mib"],
                    "max_abs_A": round(r["max_abs_A"], 4),
                    "finite": r["finite"],
                }
                for r in rows
            ],
        }

    # Exact paired statistical comparisons across all metrics
    metrics_spec = [
        ("overall_nll", True),
        ("overall_ppl", True),
        ("overall_bpb", True),
        ("q1_nll", True),
        ("h1_nll", True),
        ("h2_nll", True),
        ("h2_ppl", True),
        ("q4_nll", True),
        ("q4_ppl", True),
    ]
    paired_stats: Dict[str, Any] = {}
    for metric, lower_better in metrics_spec:
        vals = {arm: [r[metric] for r in by_arm[arm]] for arm in arms_order}

        # Primary 5-way Holm-Bonferroni family: RightLoRA vs {Frozen, d=0, TBPTT-w4, TBPTT-w32} + svdB vs randB
        primary_5way = {
            "rightlora_xi_vs_frozen": paired_test_exact(vals["rightlora_xi"], vals["frozen"], lower_better),
            "rightlora_xi_vs_d0_online": paired_test_exact(vals["rightlora_xi"], vals["d0_online"], lower_better),
            "rightlora_xi_vs_tbptt_w4": paired_test_exact(vals["rightlora_xi"], vals["tbptt_w4"], lower_better),
            "rightlora_xi_vs_tbptt_w32": paired_test_exact(vals["rightlora_xi"], vals["tbptt_w32"], lower_better),
            "rightlora_xi_svdB_vs_rightlora_xi": paired_test_exact(vals["rightlora_xi_svdB"], vals["rightlora_xi"], lower_better),
        }
        apply_holm(primary_5way, "p_ttest")
        apply_holm(primary_5way, "p_wilcoxon")

        # 4-way Holm family strictly for RightLoRA vs the 4 non-SVD baselines
        primary_4way_baselines = {
            "rightlora_xi_vs_frozen": paired_test_exact(vals["rightlora_xi"], vals["frozen"], lower_better),
            "rightlora_xi_vs_d0_online": paired_test_exact(vals["rightlora_xi"], vals["d0_online"], lower_better),
            "rightlora_xi_vs_tbptt_w4": paired_test_exact(vals["rightlora_xi"], vals["tbptt_w4"], lower_better),
            "rightlora_xi_vs_tbptt_w32": paired_test_exact(vals["rightlora_xi"], vals["tbptt_w32"], lower_better),
        }
        apply_holm(primary_4way_baselines, "p_ttest")
        apply_holm(primary_4way_baselines, "p_wilcoxon")

        # Additional pairwise comparisons (svdB vs all baselines + baselines vs frozen)
        secondary_pairwise = {
            "rightlora_xi_svdB_vs_frozen": paired_test_exact(vals["rightlora_xi_svdB"], vals["frozen"], lower_better),
            "rightlora_xi_svdB_vs_d0_online": paired_test_exact(vals["rightlora_xi_svdB"], vals["d0_online"], lower_better),
            "rightlora_xi_svdB_vs_tbptt_w4": paired_test_exact(vals["rightlora_xi_svdB"], vals["tbptt_w4"], lower_better),
            "rightlora_xi_svdB_vs_tbptt_w32": paired_test_exact(vals["rightlora_xi_svdB"], vals["tbptt_w32"], lower_better),
            "d0_online_vs_frozen": paired_test_exact(vals["d0_online"], vals["frozen"], lower_better),
            "tbptt_w4_vs_frozen": paired_test_exact(vals["tbptt_w4"], vals["frozen"], lower_better),
            "tbptt_w32_vs_frozen": paired_test_exact(vals["tbptt_w32"], vals["frozen"], lower_better),
            "tbptt_w32_vs_tbptt_w4": paired_test_exact(vals["tbptt_w32"], vals["tbptt_w4"], lower_better),
        }
        apply_holm(secondary_pairwise, "p_ttest")
        apply_holm(secondary_pairwise, "p_wilcoxon")

        d_xi = primary_5way["rightlora_xi_vs_frozen"]["mean_diff_exact"]
        d_svd = secondary_pairwise["rightlora_xi_svdB_vs_frozen"]["mean_diff_exact"]
        d_d0 = secondary_pairwise["d0_online_vs_frozen"]["mean_diff_exact"]
        d_w4 = secondary_pairwise["tbptt_w4_vs_frozen"]["mean_diff_exact"]
        d_w32 = secondary_pairwise["tbptt_w32_vs_frozen"]["mean_diff_exact"]
        paired_stats[metric] = {
            "primary_5way_holm": primary_5way,
            "primary_4way_baselines_holm": primary_4way_baselines,
            "secondary_pairwise_holm": secondary_pairwise,
            "gain_ratios_vs_frozen": {
                "rightlora_to_d0": round(d_xi / d_d0, 4) if abs(d_d0) > 1e-9 else None,
                "rightlora_to_tbptt_w4": round(d_xi / d_w4, 4) if abs(d_w4) > 1e-9 else None,
                "rightlora_to_tbptt_w32": round(d_xi / d_w32, 4) if abs(d_w32) > 1e-9 else None,
                "svdB_to_randB": round(d_svd / d_xi, 4) if abs(d_xi) > 1e-9 else None,
            },
        }

    # -------------------------------------------------------------------------
    # Step 3: Live 1.3B GPU VRAM Scaling Ladder (T=8,192, Cap 22.5 GiB)
    # -------------------------------------------------------------------------
    step3_vram = run_step3_vram_ladder(dev_toks, model, device)

    # Final SHA-256 lock verification
    sha_end = verify_protocol_sha256()
    assert sha_end["all_verified"]

    env_info = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_vram_total_gib": round(tot_gib, 2),
        "gpu_vram_enforced_cap_gib": round(cap_frac * tot_gib, 2),
        "omp_num_threads": 2,
        "precision": "bf16_weights_gemms_fp32_residuals_norms_conv_ssm_H_Xi_lora_adam",
    }

    payload = {
        "benchmark": "V7-GPU-1.3B-Live-Adapt",
        "title": "Live GPU Online Adaptation of Real 48-Layer Mamba-2-1.3B on Unmodified 8,192-Token Basque Wikipedia Streams (AMD RX 7900 XTX)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": round(time.perf_counter() - t_global, 2),
        "environment": env_info,
        "model": {
            "spec": SPEC,
            "checkpoint_sha256": ckpt_sha,
            "tied_embeddings": model["tied_embeddings"],
            "load_s": model["load_s"],
            "static_weights_vram_mib": model["weights_vram_mib"],
            "svd_B_r_init_meta": svd_meta,
        },
        "protocol_verification_start": sha_start,
        "protocol_verification_end": sha_end,
        "protocol_hparams": {
            "T_tokens": T_LEN,
            "n_held_out_articles": n_test,
            "rank": RANK,
            "alpha": ALPHA,
            "accum": ACCUM,
            "chunk_size": CHUNK_SIZE,
            "n_adam_steps_per_stream": T_LEN // ACCUM,
            "grad_clip": GRAD_CLIP,
            "include_D_skip": False,
            "dev_seed": DEV_SEED,
            "held_out_seeds": [int(x["seed"]) for x in test_docs],
            "dev_lr_grid": DEV_LR_GRID,
            "dev_selection_criterion": "lowest_dev_overall_nll",
            "wilcoxon_exact_floor": round(2.0 / (2 ** n_test), 6),
        },
        "step0_parity_and_sanity": step0,
        "step1_dev_lr_tuning": {
            "dev_slug": dev_doc["slug"],
            "selected_lrs": selected_lrs,
            "selection_summary": dev_selection_summary,
            "raw_runs": dev_runs,
        },
        "step2_held_out_evaluation": {
            "n_articles": n_test,
            "arms": arm_summaries,
            "paired_statistics": paired_stats,
        },
        "step3_vram_scaling_ladder": step3_vram,
        "raw_held_out_runs": raw_held_out_runs,
    }

    bad_vals = _check_finite_recursive(payload)
    assert not bad_vals, f"Non-finite values detected in payload: {bad_vals[:10]}"
    payload["all_payload_values_finite"] = True
    payload["sha256_6_of_6_intact"] = bool(sha_end["all_verified"])

    _atomic_write_json(OUT_PATH, payload)

    print("\n" + "=" * 96, flush=True)
    print(f"=== FINAL HELD-OUT SUMMARY (n={n_test}, T=8,192, Mamba-2-1.3B on RX 7900 XTX) | total={payload['total_wall_seconds']:.1f}s ===", flush=True)
    for arm in arms_order:
        a = arm_summaries[arm]
        print(
            f"  {arm:17s} (lr={a['locked_dev_lr']:.1e}): "
            f"NLL={a['overall_nll']['mean']:.4f} +/- {a['overall_nll']['ci95_half']:.4f} (PPL={a['overall_ppl']['mean']:6.2f}) | "
            f"H2={a['h2_nll']['mean']:.4f} (PPL={a['h2_ppl']['mean']:6.2f}) | "
            f"Q4={a['q4_nll']['mean']:.4f} (PPL={a['q4_ppl']['mean']:6.2f}) | "
            f"VRAM={a['peak_vram_allocated_mib']['mean']:6.1f}/{a['peak_vram_reserved_mib']['mean']:6.1f} MiB | "
            f"{a['wall_time_s']['mean']:5.2f}s ({a['tok_per_s']['mean']:6.1f} t/s) | fin={a['all_finite']}",
            flush=True,
        )
    print("\n=== PAIRED STATISTICS (Primary 5-Way Holm-Bonferroni) ===", flush=True)
    for metric in ("overall_nll", "h2_nll", "q4_nll", "overall_ppl", "q4_ppl"):
        print(f"  [{metric}]", flush=True)
        for cname, c in paired_stats[metric]["primary_5way_holm"].items():
            print(
                f"    {cname:34s}: diff={c['mean_diff']:+.4f} +/- {c['ci95_half']:.4f} "
                f"(dz={c['cohens_dz']:+.4f}, t={c['t_stat']}, p_t={c['p_ttest']:.4g}, p_t_holm={c['p_ttest_holm']:.4g} | "
                f"W={c['w_stat']}, p_w={c['p_wilcoxon']:.5g}, p_w_holm={c['p_wilcoxon_holm']:.5g}) "
                f"wins={c['wins_a_over_b']}/{n_test}",
                flush=True,
            )
    print(
        f"\n[Step 3 VRAM Ladder] RightLoRA(C=32) T=8192: {step3_vram['rightlora_c32_flat_scaling'][-1]['peak_vram_allocated_mib']:.1f} MiB FLAT | "
        f"TBPTT first OOM w={step3_vram['first_tbptt_oom_w']} (> {VRAM_CAP_GIB} GiB cap) | "
        f"slope={step3_vram['tbptt_linear_slope_mib_per_tok']} MiB/tok (proj w=8192: {step3_vram['tbptt_projected_w8192_total_vram_gib']} GiB)",
        flush=True,
    )
    print(f"Saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    import traceback
    try:
        main()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)

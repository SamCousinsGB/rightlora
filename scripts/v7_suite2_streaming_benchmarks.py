"""
Suite V7-2: Full 10-Seed Rigorous Multi-Architecture Benchmark Suite
====================================================================
Evaluates Right-Action Online LoRA-FA (Xi_t) using the SHA-256 frozen `src/rightlora/`
package across held-out test seeds 51001..51010 (n=10), with all per-arm learning
rates tuned strictly on dev seeds 35001..35002 (never on test seeds).

Parts:
  - Part A: Multi-Architecture MQAR-Shift (k in {32, 128, 256}, n=10 seeds)
            across 4 Right-Action architectures (Gated DeltaNet, Mamba-2 SSD,
            GLA, RWKV-7).
  - Part B: Single-Pass CodeLM-Shift (k in [64, 96], n=10 seeds) across
            Gated DeltaNet, Mamba-2 SSD, and RWKV-7.
  - Part C: Real Unmodified Multi-Domain Text Streaming (Python source ->
            Markdown docs AND Python source -> LaTeX prose, Q1->Q4 streaming
            BPB, n=10 seeds) across Gated DeltaNet, Mamba-2 SSD, and RWKV-7.
  - Part D: Deep Depth & Ablation Study:
            D1: Rank sweep r in {2, 4, 8, 16} (accuracy/BPB vs RAM Pareto, n=10)
            D2: Depth sweep L in {2, 4, 6} (layer-wise gradient cosine n=10 + MQAR n=5)
            D3: 0-hop Xi_t vs 1-hop Psi_t vs Frozen-B vs Unfrozen-B (n=10)
            D4: Optimizer ablation (Adam vs SGD vs SGD+momentum, n=10)

Outputs:
  - results/v7_suite2_streaming_benchmarks.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import os
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import rightlora
from rightlora import RightActionLM, verify_stacked_bptt_equivalence

RESULTS_PATH = REPO_ROOT / "results" / "v7_suite2_streaming_benchmarks.json"
PROTOCOL_PATH = REPO_ROOT / "configs" / "protocol_rightlora.json"

# Intermediate checkpoint/resume cache lives strictly in scratch dir (keeps repo clean)
CACHE_DIR = REPO_ROOT / "data" / "v7_cache" / "suite2"
CKPT_DIR = CACHE_DIR / "ckpts"

DEV_SEEDS: List[int] = [35001, 35002]
TEST_SEEDS: List[int] = list(range(51001, 51011))       # n = 10 held-out test seeds
DEPTH_TEST_SEEDS: List[int] = list(range(51001, 51006))  # n = 5 held-out seeds for heavy L=4,6 online runs

PART_A_ARCHS: List[str] = ["gated_deltanet", "mamba2_ssd", "gla", "rwkv7_goose"]
PART_BC_ARCHS: List[str] = ["gated_deltanet", "mamba2_ssd", "rwkv7_goose"]
PART_D_ARCHS: List[str] = ["gated_deltanet", "mamba2_ssd"]

MQAR_LAGS: List[int] = [32, 128, 256]
PRIMARY_ARMS_MQAR: List[str] = [
    "frozen",
    "d0_online",
    "tbptt_w4_ra",
    "tbptt_w8_ra",
    "tbptt_w16_ra",
    "ra_lora_0hop",
    "full_bptt_lora",
]
PRIMARY_ARMS_STREAM: List[str] = [
    "frozen",
    "d0_online",
    "tbptt_w4",
    "tbptt_w8",
    "tbptt_w16",
    "ra_lora_0hop",
    "full_bptt_lora",
]

RANK_SWEEP: List[int] = [2, 4, 8, 16]
RANK_SWEEP_ARMS_MQAR: List[str] = [
    "frozen",
    "d0_online",
    "tbptt_w4_ra",
    "ra_lora_0hop",
    "full_bptt_lora",
]
RANK_SWEEP_ARMS_TEXT: List[str] = [
    "frozen",
    "d0_online",
    "tbptt_w4",
    "ra_lora_0hop",
    "full_bptt_lora",
]

DEPTH_SWEEP: List[int] = [2, 4, 6]
DEPTH_ARMS: List[str] = [
    "frozen",
    "d0_online",
    "tbptt_w4_ra",
    "tbptt_w16_ra",
    "ra_lora_0hop",
    "full_bptt_lora",
]

D3_HOP_B_ARMS: List[str] = [
    "ra_lora_0hop",
    "ra_lora_1hop",
    "ra_lora_unfrozen_B_d0",
    "ra_lora_unfrozen_B_fulltrace",
    "full_bptt_lora",
    "full_bptt_lora_unfrozen_B",
]

D4_OPT_ARMS: List[str] = ["d0_online", "tbptt_w4_ra", "ra_lora_0hop", "full_bptt_lora"]
D4_OPT_ARMS_CODELM: List[str] = ["d0_online", "tbptt_w4", "ra_lora_0hop", "full_bptt_lora"]
D4_OPTIMIZERS: List[str] = ["adam", "sgd", "sgd_mom"]

# Base model hyperparameters (modern nonlinear LLM block: Pre-RMSNorm + Right-Action + SiLU gate + GELU MLP)
D_MODEL = 64
N_HEADS = 4
HEAD_P = 16
HEAD_K = 16
DEFAULT_RANK = 8
DEFAULT_LAYERS = 2
USE_MLP = True
MLP_MULT = 2.0

# Streaming lengths
MQAR_EPISODES = 300
CODELM_BLOCKS = 300
TEXT_CHUNKS = 160  # 160 x 128 bytes = 20,480 bytes (Q1..Q4 = 40 chunks = 5,120 bytes each; matches MX4b!)
TEXT_SEQ_LEN = 128

# ==============================================================================
# 1. SHA-256 INTEGRITY CHECK AGAINST FROZEN src/rightlora/ PACKAGE
# ==============================================================================
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_rightlora_hashes() -> Dict[str, Any]:
    """Verify live SHA-256 hashes of src/rightlora/ against configs/protocol_rightlora.json."""
    rightlora_dir = SRC_DIR / "rightlora"
    if not rightlora_dir.exists():
        raise RuntimeError(f"src/rightlora package not found at {rightlora_dir}")
    live_hashes = {}
    for fp in sorted(rightlora_dir.glob("*.py")):
        rel = fp.relative_to(REPO_ROOT).as_posix()
        live_hashes[rel] = sha256_file(fp)
    csrc_kernel = REPO_ROOT / "csrc" / "rightlora_avx2_kernel.cpp"
    if csrc_kernel.exists():
        live_hashes["csrc/rightlora_avx2_kernel.cpp"] = sha256_file(csrc_kernel)

    protocol_match = False
    protocol_hashes = {}
    mismatches = []
    if PROTOCOL_PATH.exists():
        proto = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        for key in ("frozen_sha256", "sha256", "sha256_hashes", "frozen_hashes", "files", "file_hashes"):
            if isinstance(proto.get(key), dict):
                protocol_hashes = proto[key]
                break
        if protocol_hashes:
            protocol_match = True
            for rel, expected in protocol_hashes.items():
                rel_norm = rel.replace("\\", "/")
                actual = live_hashes.get(rel_norm)
                if actual is None:
                    fp = REPO_ROOT / rel_norm
                    actual = sha256_file(fp) if fp.exists() else None
                if actual != expected:
                    protocol_match = False
                    mismatches.append({"file": rel_norm, "expected": expected, "actual": actual})

    return {
        "protocol_exists": PROTOCOL_PATH.exists(),
        "protocol_sha256_match": protocol_match,
        "mismatches": mismatches,
        "live_hashes": live_hashes,
    }


# ==============================================================================
# 2. EXACT 4-DECIMAL STATISTICAL ENGINE (ZERO 2-DECIMAL PRE-ROUNDING BUGS!)
# ==============================================================================
def _r4(x: float) -> float:
    return round(float(x), 4)


def _sig6(x: float) -> float:
    if not math.isfinite(x):
        return float(x)
    return float(f"{float(x):.6g}")


def summarize_exact(vals_by_seed: Dict[int, float], seeds: Sequence[int]) -> Dict[str, Any]:
    ordered = [float(vals_by_seed[s]) for s in seeds]
    arr = np.asarray(ordered, dtype=np.float64)
    n = int(len(arr))
    mean = float(arr.mean()) if n > 0 else 0.0
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tcrit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    ci_lo = mean - tcrit * se
    ci_hi = mean + tcrit * se
    med = float(np.median(arr)) if n > 0 else 0.0
    return {
        "n": n,
        "mean": _r4(mean),
        "std": _r4(sd),
        "se": _r4(se),
        "median": _r4(med),
        "t_crit_95": round(tcrit, 6),
        "t_ci95": [_r4(ci_lo), _r4(ci_hi)],
        "min": _r4(float(arr.min())) if n > 0 else 0.0,
        "max": _r4(float(arr.max())) if n > 0 else 0.0,
        "mean_raw": mean,
        "std_raw": sd,
        "t_ci95_raw": [ci_lo, ci_hi],
        "per_seed": {str(s): float(vals_by_seed[s]) for s in seeds},
    }


def paired_tests_exact(
    a_by_seed: Dict[int, float],
    b_by_seed: Dict[int, float],
    seeds: Sequence[int],
    higher_is_better: bool = True,
) -> Dict[str, Any]:
    xa = np.asarray([float(a_by_seed[s]) for s in seeds], dtype=np.float64)
    xb = np.asarray([float(b_by_seed[s]) for s in seeds], dtype=np.float64)
    n = int(len(xa))
    assert n == len(xb) and n >= 2
    d = xa - xb
    md = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, df=n - 1))
    ci_lo = md - tcrit * se
    ci_hi = md + tcrit * se

    if sd <= 1e-15:
        if abs(md) <= 1e-15:
            t_stat, p_t = 0.0, 1.0
        else:
            t_stat, p_t = math.copysign(1e9, md), 0.0
    else:
        res_t = stats.ttest_rel(xa, xb, alternative="two-sided")
        t_stat = float(res_t.statistic)
        p_t = float(res_t.pvalue)

    nz = d[np.abs(d) > 1e-15]
    if len(nz) == 0:
        w_stat, p_w = 0.0, 1.0
        w_method = "all_zero"
    else:
        has_ties = len(np.unique(np.round(np.abs(nz), 12))) < len(nz)
        use_exact = (len(nz) == n) and (not has_ties) and (n <= 25)
        w_method = "exact" if use_exact else "auto"
        res_w = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method=w_method)
        w_stat = float(res_w.statistic)
        p_w = float(res_w.pvalue)

    obs = abs(md)
    if n <= 16:
        signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
        perm_means = np.abs((signs @ d) / n)
        p_sf = float(np.mean(perm_means >= obs - 1e-12))
    else:
        rng = np.random.default_rng(0)
        n_mc = 100000
        ge = 0
        for _ in range(n_mc // 10000):
            s = rng.choice([-1.0, 1.0], size=(10000, n))
            ge += int(np.sum(np.abs((s @ d) / n) >= obs - 1e-12))
        p_sf = (ge + 1.0) / (n_mc + 1.0)

    if higher_is_better:
        wins = int(np.sum(d > 1e-12))
        losses = int(np.sum(d < -1e-12))
    else:
        wins = int(np.sum(d < -1e-12))
        losses = int(np.sum(d > 1e-12))
    ties = n - wins - losses

    return {
        "n": n,
        "mean_diff": _r4(md),
        "mean_diff_raw": md,
        "std_diff": _r4(sd),
        "diff_t_ci95": [_r4(ci_lo), _r4(ci_hi)],
        "diff_t_ci95_raw": [ci_lo, ci_hi],
        "t_stat": _r4(t_stat),
        "p_paired_t": _sig6(p_t),
        "p_paired_t_raw": p_t,
        "wilcoxon_stat": _r4(w_stat),
        "wilcoxon_method": w_method,
        "p_wilcoxon": _sig6(p_w),
        "p_wilcoxon_raw": p_w,
        "p_signflip": _sig6(p_sf),
        "p_signflip_raw": p_sf,
        "wins_a_over_b": wins,
        "ties": ties,
        "losses": losses,
    }


def holm_bonferroni(p_map: Dict[str, float]) -> Dict[str, float]:
    if not p_map:
        return {}
    items = sorted(p_map.items(), key=lambda kv: float(kv[1]))
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, float(p) * (m - i))
        running_max = max(running_max, val)
        adj[k] = _sig6(running_max)
    return adj


def attach_holm_to_comparisons(comps: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    ht = holm_bonferroni({k: v["p_paired_t_raw"] for k, v in comps.items()})
    hw = holm_bonferroni({k: v["p_wilcoxon_raw"] for k, v in comps.items()})
    hs = holm_bonferroni({k: v["p_signflip_raw"] for k, v in comps.items()})
    m = len(comps)
    for k, v in comps.items():
        v["holm_family_size"] = m
        v["p_holm_t"] = ht[k]
        v["p_holm_wilcoxon"] = hw[k]
        v["p_holm_signflip"] = hs[k]
    return comps


def compute_gap_closed(
    arm_by_seed: Dict[int, float],
    frozen_by_seed: Dict[int, float],
    bptt_by_seed: Dict[int, float],
    seeds: Sequence[int],
    higher_is_better: bool = True,
) -> Dict[str, Any]:
    fa = float(np.mean([frozen_by_seed[s] for s in seeds]))
    ba = float(np.mean([bptt_by_seed[s] for s in seeds]))
    aa = float(np.mean([arm_by_seed[s] for s in seeds]))
    if higher_is_better:
        rom = 100.0 * (aa - fa) / max(ba - fa, 1e-9)
        per_seed = {
            s: 100.0 * float(arm_by_seed[s] - frozen_by_seed[s]) / max(float(bptt_by_seed[s] - frozen_by_seed[s]), 1e-9)
            for s in seeds
        }
    else:
        rom = 100.0 * (fa - aa) / max(fa - ba, 1e-9)
        per_seed = {
            s: 100.0 * float(frozen_by_seed[s] - arm_by_seed[s]) / max(float(frozen_by_seed[s] - bptt_by_seed[s]), 1e-9)
            for s in seeds
        }
    ps_sum = summarize_exact(per_seed, seeds)
    return {
        "ratio_of_means_pct": _r4(rom),
        "per_seed_mean_pct": ps_sum["mean"],
        "per_seed_std_pct": ps_sum["std"],
        "per_seed_t_ci95_pct": ps_sum["t_ci95"],
    }


# ==============================================================================
# 3. BENCHMARK DATA GENERATORS & REAL UNMODIFIED TEXT CORPUS LOADERS
# ==============================================================================
N_KEYS = 8
N_VALS = 8
N_KV = 4
MQAR_DIM = 3 + N_KEYS + N_VALS
SHIFT_PERM = torch.tensor([3, 5, 7, 1, 6, 0, 2, 4], dtype=torch.long)  # 0 fixed points


def sample_mqar_batch(batch_size: int, k: int, gen: torch.Generator, shifted: bool = False):
    T = N_KV + k + N_KV
    x = torch.zeros((batch_size, T, MQAR_DIM), dtype=torch.float32)
    targets = torch.zeros((batch_size, T), dtype=torch.long)
    mask = torch.zeros((batch_size, T), dtype=torch.bool)

    scores = torch.rand((batch_size, N_KEYS), generator=gen)
    keys = torch.topk(scores, N_KV, dim=1).indices
    vals = torch.randint(0, N_VALS, (batch_size, N_KV), generator=gen)

    b_idx = torch.arange(batch_size)[:, None]
    t_w = torch.arange(N_KV)[None, :]
    x[:, :N_KV, 0] = 1.0
    x[b_idx, t_w, 3 + keys] = 1.0
    x[b_idx, t_w, 3 + N_KEYS + vals] = 1.0

    if k > 0:
        x[:, N_KV : N_KV + k, 1] = 1.0
        dk = torch.randint(0, N_KEYS, (batch_size, k), generator=gen)
        dv = torch.randint(0, N_VALS, (batch_size, k), generator=gen)
        t_d = torch.arange(N_KV, N_KV + k)[None, :]
        x[b_idx, t_d, 3 + dk] = 0.5
        x[b_idx, t_d, 3 + N_KEYS + dv] = 0.5

    q_ord = torch.argsort(torch.rand((batch_size, N_KV), generator=gen), dim=1)
    q_keys = torch.gather(keys, 1, q_ord)
    q_vals = torch.gather(vals, 1, q_ord)
    q_targets = SHIFT_PERM[q_vals] if shifted else q_vals

    t_q = torch.arange(N_KV + k, T)[None, :]
    x[:, N_KV + k :, 2] = 1.0
    x[b_idx, t_q, 3 + q_keys] = 1.0
    targets[:, N_KV + k :] = q_targets
    mask[:, N_KV + k :] = True
    return x, targets, mask


# CodeLM-Shift (V=32, unweighted causal LM over continuous stream)
V_CODE = 32
N_VARS = 4
N_TYPES = 8
N_BODY = 10
TOK_DECL = 30
TOK_QUERY = 31


def _build_body_markov(shifted: bool = False) -> torch.Tensor:
    P = torch.full((N_BODY, N_BODY), 0.10 / N_BODY)
    for i in range(N_BODY):
        if not shifted:
            P[i, (i + 1) % N_BODY] += 0.65
            P[i, (i + 2) % N_BODY] += 0.25
        else:
            P[i, (i + 3) % N_BODY] += 0.65
            P[i, (i + 7) % N_BODY] += 0.25
    return P


P_BODY_BASE = _build_body_markov(False)
P_BODY_SHIFT = _build_body_markov(True)


def sample_codelm_batch(batch_size: int, body_len: int, gen: torch.Generator, shifted: bool = False):
    L = 1 + 2 * N_VARS + body_len + 3 * N_VARS
    seq = torch.zeros((batch_size, L), dtype=torch.long)
    ret_mask = torch.zeros((batch_size, L - 1), dtype=torch.bool)
    body_mask = torch.zeros((batch_size, L - 1), dtype=torch.bool)

    seq[:, 0] = TOK_DECL
    var_perm = torch.argsort(torch.rand((batch_size, N_VARS), generator=gen), dim=1)
    var_types = torch.randint(0, N_TYPES, (batch_size, N_VARS), generator=gen)
    table = torch.zeros((batch_size, N_VARS), dtype=torch.long)
    b_idx = torch.arange(batch_size)[:, None]
    table[b_idx, var_perm] = var_types
    for j in range(N_VARS):
        seq[:, 1 + 2 * j] = var_perm[:, j]
        seq[:, 2 + 2 * j] = 4 + var_types[:, j]

    P_mat = P_BODY_SHIFT if shifted else P_BODY_BASE
    pos = 1 + 2 * N_VARS
    cur = torch.randint(0, N_BODY, (batch_size,), generator=gen)
    seq[:, pos] = 20 + cur
    for s in range(1, body_len):
        cur = torch.multinomial(P_mat[cur], 1, generator=gen).squeeze(-1)
        seq[:, pos + s] = 20 + cur
        body_mask[:, pos + s - 1] = True

    q_perm = torch.argsort(torch.rand((batch_size, N_VARS), generator=gen), dim=1)
    q_types = table[b_idx, q_perm]
    q_ret = 12 + (SHIFT_PERM[q_types] if shifted else q_types)

    q_start = pos + body_len
    for j in range(N_VARS):
        seq[:, q_start + 3 * j] = TOK_QUERY
        seq[:, q_start + 3 * j + 1] = q_perm[:, j]
        seq[:, q_start + 3 * j + 2] = q_ret[:, j]
        ret_mask[:, q_start + 3 * j + 1] = True

    return seq[:, :-1], seq[:, 1:], ret_mask, body_mask


# Real Unmodified Multi-Domain Text Corpus Loader (byte-level V=97)
V_TEXT = 97


def load_unmodified_text_corpus(
    folder: Path,
    pattern: str,
    max_bytes: Optional[int] = None,
    exclude_substrings: Sequence[str] = ("rightlora",),
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    files = sorted(folder.rglob(pattern))
    chunks: List[str] = []
    used_files: List[str] = []
    total = 0
    for fp in files:
        rel = fp.relative_to(REPO_ROOT).as_posix()
        if any(ex in rel for ex in exclude_substrings):
            continue
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        chunks.append(txt)
        used_files.append(rel)
        total += len(txt)
        if max_bytes is not None and total >= max_bytes:
            break
    full = "\n".join(chunks)
    if max_bytes is not None:
        full = full[:max_bytes]
    raw_bytes = full.encode("utf-8", errors="ignore")
    arr = np.empty(len(full), dtype=np.int64)
    for i, ch in enumerate(full):
        c = ord(ch)
        if 32 <= c <= 126:
            arr[i] = c - 31
        elif ch == "\n":
            arr[i] = 96
        else:
            arr[i] = 0
    meta = {
        "folder": folder.relative_to(REPO_ROOT).as_posix(),
        "pattern": pattern,
        "n_files": len(used_files),
        "n_tokens": int(len(arr)),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }
    return torch.from_numpy(arr), meta


def stream_offset_for_seed(seed: int, corpus_len: int, stream_tokens: int) -> int:
    max_off = max(0, corpus_len - stream_tokens - 2)
    if seed in DEV_SEEDS:
        off = DEV_SEEDS.index(seed) * 4096
    elif seed in TEST_SEEDS:
        idx = TEST_SEEDS.index(seed)
        step = min(8192, max(1, (max_off - 16384) // max(1, len(TEST_SEEDS) - 1))) if max_off > 16384 else 0
        off = 16384 + idx * step if max_off > 16384 else (idx * max_off) // max(1, len(TEST_SEEDS) - 1)
    else:
        off = (seed * 1009) % max(1, max_off + 1)
    return int(min(off, max_off))


# ==============================================================================
# 4. MODEL FACTORY, ONLINE EXECUTION DRIVERS & FULL-TRACE UNFROZEN-B ABLATION
# ==============================================================================
def build_model(
    arch: str,
    vocab_size: int,
    num_classes: int,
    input_mode: str,
    n_layers: int = DEFAULT_LAYERS,
    r: int = DEFAULT_RANK,
    freeze_B: bool = True,
    seed: int = 0,
) -> RightActionLM:
    return RightActionLM(
        cell_type=arch,
        vocab_size=vocab_size,
        num_classes=num_classes,
        n_layers=n_layers,
        d_model=D_MODEL,
        M=N_HEADS,
        P=HEAD_P,
        k=HEAD_K,
        r=r,
        alpha=None,
        freeze_B=freeze_B,
        init_A_std=0.0,
        input_mode=input_mode,
        use_output_block=True,
        use_mlp=USE_MLP,
        mlp_mult=MLP_MULT,
        normalize_kq=True,
        dtype=torch.float32,
        seed=seed,
    )


def load_pretrained_for_online(
    arch: str,
    vocab_size: int,
    num_classes: int,
    input_mode: str,
    ckpt_path: Path,
    n_layers: int = DEFAULT_LAYERS,
    r: int = DEFAULT_RANK,
    freeze_B: bool = True,
    seed: int = 0,
) -> RightActionLM:
    """Load base checkpoint into a RightActionLM and configure LoRA rank r and freeze_B cleanly."""
    model = build_model(
        arch=arch,
        vocab_size=vocab_size,
        num_classes=num_classes,
        input_mode=input_mode,
        n_layers=n_layers,
        r=DEFAULT_RANK,
        freeze_B=True,
        seed=seed,
    )
    sd = torch.load(ckpt_path, weights_only=True)
    model.load_state_dict(sd)
    if r != DEFAULT_RANK:
        for l_idx, blk in enumerate(model.blocks):
            blk.cell.reconfigure_lora(r=r, alpha=None, freeze_B=freeze_B, init_A_std=0.0, seed=seed + 911 * (l_idx + 1))
        model.r = r
        model.freeze_B = freeze_B
    else:
        model.freeze_B = freeze_B
        for blk in model.blocks:
            blk.cell.freeze_B = freeze_B
            blk.cell.B_r.requires_grad_(not freeze_B)
    model.freeze_base_enable_lora_only()
    model.reset_lora(init_A_std=0.0)
    return model


def build_optimizer(params: List[nn.Parameter], opt_name: str, lr: float) -> torch.optim.Optimizer:
    if opt_name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if opt_name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.0)
    if opt_name == "sgd_mom":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    raise ValueError(f"Unknown optimizer '{opt_name}'")


def online_step_unfrozen_B_fulltrace(
    model: RightActionLM,
    x_seq: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    states: Dict[str, Any],
) -> Tuple[torch.Tensor, float, Dict[str, Any]]:
    """
    Exact within-layer temporal credit for BOTH A_r and unfrozen B_r via the full
    O(M * D * k) input trace Xi_tilde_t = lam_t Xi_tilde_{t-1} A_t + (scale * u_t) b_t^T.
    Demonstrates the D/r memory overhead required to avoid trace staleness when B_r is unfrozen.
    """
    B, T = x_seq.shape[0], x_seq.shape[1]
    assert B == 1
    n_loss = int(loss_mask.sum().item())
    for p in model.lora_parameters():
        p.grad = None

    if "Xi_full" not in states:
        states = dict(states)
        states["Xi_full"] = [
            torch.zeros((1, model.M, model.d_model, model.k), dtype=model.final_norm_w.dtype)
            for _ in range(model.n_layers)
        ]

    loss_idx = torch.nonzero(loss_mask[0], as_tuple=False).squeeze(-1)
    loss_list = loss_idx.tolist()
    loss_set = set(loss_list)

    with torch.no_grad():
        h_cur = model.embed_input(x_seq)  # [1, T, D]
        h_in_layers: List[torch.Tensor] = []
        new_layers: List[Dict[str, torch.Tensor]] = []
        prev_batches: List[Dict[str, torch.Tensor]] = []
        new_xi_full: List[torch.Tensor] = []
        phi_full_loss: List[Optional[torch.Tensor]] = []

        for l_idx, (blk, st, xi_f_prev) in enumerate(zip(model.blocks, states["layers"], states["Xi_full"])):
            h_in_layers.append(h_cur)
            u_seq = rightlora.rms_norm(h_cur, blk.in_norm_w)
            y_all, nst, _, prev_b, aux_seq, _ = blk.cell.forward_online_scan(
                u_seq, st, loss_indices=loss_idx, use_lora=True, update_xi=False
            )
            h_cur = blk._apply_mlp(h_cur + y_all)
            new_layers.append(nst)
            prev_batches.append(prev_b)

            # Propagate full D x k right-action input trace Xi_full
            cell = blk.cell
            Xi_f = xi_f_prev.clone()  # [1, M, D, k]
            saved_pf: Dict[int, torch.Tensor] = {}
            m_cur = st.get("m")
            n_cur = st.get("n")
            for t in range(T):
                aux_t = {kk: vv[:, t] for kk, vv in aux_seq.items()}
                u_t_rep = (u_seq[:, t] * cell.lora_scale).unsqueeze(1).expand(1, cell.M, cell.d_model)
                Xi_f, m_next, n_next = cell.apply_right_action(Xi_f, u_t_rep, aux_t, m_prev=m_cur, n_prev=n_cur)
                if t in loss_set:
                    pf = cell._readout_tensor(Xi_f, u_t_rep, aux_t["q"], n_new=n_next)  # [1, M, D]
                    saved_pf[t] = pf
                m_cur = m_next
                n_cur = n_next
            new_xi_full.append(Xi_f)
            if n_loss > 0:
                phi_full_loss.append(torch.cat([saved_pf[t] for t in loss_list], dim=0))  # [N_loss, M, D]
            else:
                phi_full_loss.append(None)

        logits_all = model.lm_head(rightlora.rms_norm(h_cur, model.final_norm_w))

    if n_loss == 0:
        for p in model.lora_parameters():
            p.grad = torch.zeros_like(p)
        return logits_all, 0.0, {
            "layers": [blk.detach_state(s) for blk, s in zip(model.blocks, new_layers)],
            "Psi": [p.detach() for p in states["Psi"]],
            "Xi_full": [x.detach() for x in new_xi_full],
        }

    # Vectorized single-step spatial forward+backward across all N_loss detached steps
    h_b = h_in_layers[0][0, loss_idx].detach()
    y_b = targets[0, loss_idx]
    o_raw_b_list: List[torch.Tensor] = []
    for blk, prev_b in zip(model.blocks, prev_batches):
        h_b, o_b = blk.single_step_spatial(h_b, prev_b, use_lora=True)
        o_raw_b_list.append(o_b)
    logits_b = model.lm_head(rightlora.rms_norm(h_b, model.final_norm_w))
    loss = F.cross_entropy(logits_b, y_b)
    loss_val = float(loss.item())

    g_o_list = torch.autograd.grad(loss, o_raw_b_list, allow_unused=True)
    with torch.no_grad():
        for l_idx, blk in enumerate(model.blocks):
            g_o = g_o_list[l_idx]
            pf = phi_full_loss[l_idx]
            if g_o is not None and pf is not None:
                # Exact within-layer grad for A_r: g_o (x) (B_r @ phi_full)
                phi_r = torch.einsum("rd,nmd->nmr", blk.cell.B_r.detach(), pf)
                blk.cell.A_r.grad = torch.einsum("nmp,nmr->mpr", g_o.detach(), phi_r)
                # Exact within-layer grad for unfrozen B_r: sum_m (A_r^T g_o) (x) phi_full
                g_z = torch.einsum("nmp,mpr->nmr", g_o.detach(), blk.cell.A_r.detach())
                blk.cell.B_r.grad = torch.einsum("nmr,nmd->rd", g_z, pf)
            else:
                blk.cell.A_r.grad = torch.zeros_like(blk.cell.A_r)
                blk.cell.B_r.grad = torch.zeros_like(blk.cell.B_r)

    new_states = {
        "layers": [blk.detach_state(s) for blk, s in zip(model.blocks, new_layers)],
        "Psi": [p.detach() for p in states["Psi"]],
        "Xi_full": [x.detach() for x in new_xi_full],
    }
    return logits_all, loss_val, new_states


def dispatch_online_grad(
    model: RightActionLM,
    x_seq: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    states: Dict[str, Any],
    arm: str,
    sparse_tail_only: bool = False,
) -> Tuple[torch.Tensor, float, Dict[str, Any]]:
    """Unified arm dispatcher calling frozen src/rightlora/ RightActionLM methods."""
    if arm == "frozen":
        return model.online_chunk_grad(x_seq, targets, loss_mask, states, mode="frozen")
    if arm == "d0_online":
        return model.online_chunk_grad(x_seq, targets, loss_mask, states, mode="d0")
    if arm == "ra_lora_0hop" or arm == "ra_lora_unfrozen_B_d0":
        return model.online_chunk_grad(x_seq, targets, loss_mask, states, mode="0hop")
    if arm == "ra_lora_1hop":
        return model.online_chunk_grad(x_seq, targets, loss_mask, states, mode="1hop")
    if arm == "ra_lora_unfrozen_B_fulltrace":
        return online_step_unfrozen_B_fulltrace(model, x_seq, targets, loss_mask, states)
    if arm in ("full_bptt_lora", "full_bptt_lora_unfrozen_B"):
        return model.online_chunk_grad(x_seq, targets, loss_mask, states, mode="full_bptt")
    if arm.startswith("tbptt_w"):
        raw = arm.split("tbptt_w")[1]
        is_ra = raw.endswith("_ra")
        w = int(raw[:-3] if is_ra else raw)
        if sparse_tail_only and is_ra:
            # Bit-identical fast path when all loss tokens lie strictly inside [T-w:T]
            T = x_seq.shape[1]
            split = max(0, T - w)
            assert int(loss_mask[:, :split].sum().item()) == 0
            st = model.detach_states(states)
            if split > 0:
                with torch.no_grad():
                    log_pre, st = model.forward_parallel(x_seq[:, :split], states=st, use_lora=True)
            else:
                log_pre = None
            log_tail, lval, st_new = model.online_chunk_grad(
                x_seq[:, split:], targets[:, split:], loss_mask[:, split:], st, mode="full_bptt"
            )
            logits = torch.cat([log_pre, log_tail], dim=1) if log_pre is not None else log_tail
            return logits, lval, st_new
        return model.online_chunk_grad(
            x_seq, targets, loss_mask, states, mode="tbptt", tbptt_window=w, right_aligned=True
        )
    raise ValueError(f"Unknown arm '{arm}'")


# ==============================================================================
# 5. ANALYTIC & TRACEMALLOC-MEASURED BATCH-1 RAM FOOTPRINTS
# ==============================================================================
def analytic_ram_bytes(
    T: int = 264, L: int = 2, D: int = 64, M: int = 4, P: int = 16, k: int = 16, r: int = 8
) -> Dict[str, Any]:
    """Exact batch-1 fp32 trace/activation RAM (excluding frozen inference state H_t)."""
    # Minimal per-step per-layer cache for single-step / TBPTT backward:
    # u_t (D) + v_t (D) + og_t (D) + o_t (D) + k_t (M*k) + q_t (M*k) + gates (2*M) = 4*D + 2*M*k + 2*M
    per_step_floats = L * (4 * D + 2 * M * k + 2 * M)
    xi_floats = L * M * r * k
    psi_floats = max(0, L - 1) * M * M * r * k
    full_u_trace_floats = L * M * D * k
    lora_A_params = L * M * P * r
    lora_B_params = L * r * D
    h_inf_bytes = int(L * M * P * k * 4)

    arms = {
        "frozen": 0,
        "d0_online": int(per_step_floats * 4),
        "tbptt_w4": int(4 * per_step_floats * 4),
        "tbptt_w4_ra": int(4 * per_step_floats * 4),
        "tbptt_w8": int(8 * per_step_floats * 4),
        "tbptt_w8_ra": int(8 * per_step_floats * 4),
        "tbptt_w16": int(16 * per_step_floats * 4),
        "tbptt_w16_ra": int(16 * per_step_floats * 4),
        "ra_lora_0hop": int((xi_floats + per_step_floats) * 4),
        "ra_lora_0hop_trace_only": int(xi_floats * 4),
        "ra_lora_1hop": int((xi_floats + psi_floats + per_step_floats) * 4),
        "ra_lora_1hop_trace_only": int((xi_floats + psi_floats) * 4),
        "ra_lora_unfrozen_B_d0": int((xi_floats + per_step_floats) * 4),
        "ra_lora_unfrozen_B_fulltrace": int((full_u_trace_floats + per_step_floats) * 4),
        "ra_lora_unfrozen_B_fulltrace_only": int(full_u_trace_floats * 4),
        "full_bptt_lora": int(T * per_step_floats * 4),
    }
    ra0 = max(1, arms["ra_lora_0hop"])
    ratios_vs_ra0 = {name: round(val / ra0, 3) for name, val in arms.items()}
    return {
        "config": {"T": T, "L": L, "D": D, "M": M, "P": P, "k": k, "r": r},
        "inference_state_H_bytes": h_inf_bytes,
        "trainable_A_r_params": lora_A_params,
        "frozen_B_r_params": lora_B_params,
        "arm_ram_bytes": arms,
        "ratio_vs_ra_lora_0hop": ratios_vs_ra0,
    }


def measure_live_ram_footprints(arch: str = "gated_deltanet", T: int = 264) -> Dict[str, Any]:
    """Measure live Python tracemalloc peak bytes & persistent trace tensor bytes for batch-1."""
    torch.set_num_threads(1)
    model = build_model(arch, MQAR_DIM, N_VALS, input_mode="vec", n_layers=2, r=8, freeze_B=True, seed=51001)
    model.freeze_base_enable_lora_only()
    gen = torch.Generator().manual_seed(999)
    xs, ys, ms = sample_mqar_batch(1, T - 2 * N_KV, gen, shifted=True)

    measured: Dict[str, Any] = {}
    for arm in ["d0_online", "tbptt_w4_ra", "tbptt_w8_ra", "tbptt_w16_ra", "ra_lora_0hop", "ra_lora_1hop", "full_bptt_lora"]:
        st = model.init_states(1)
        # Warmup once
        dispatch_online_grad(model, xs, ys, ms, st, arm, sparse_tail_only=False)
        gc.collect()
        tracemalloc.start()
        if arm in ("d0_online", "ra_lora_0hop", "ra_lora_1hop"):
            # True step-by-step O(1) execution to measure genuine step-online peak
            mode = "d0" if arm == "d0_online" else ("0hop" if arm == "ra_lora_0hop" else "1hop")
            st_run = model.init_states(1)
            for t in range(T):
                tgt = ys[:, t] if bool(ms[0, t].item()) else None
                _, _, st_run = model.step_online(xs[:, t], st_run, target_t=tgt, mode=mode, loss_scale=0.25)
            xi_bytes = sum(s["Xi"].element_size() * s["Xi"].nelement() for s in st_run["layers"]) if mode != "d0" else 0
            psi_bytes = sum(p.element_size() * p.nelement() for p in st_run["Psi"]) if mode == "1hop" else 0
        else:
            dispatch_online_grad(model, xs, ys, ms, model.init_states(1), arm, sparse_tail_only=False)
            xi_bytes = 0
            psi_bytes = 0
        cur_b, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        measured[arm] = {
            "tracemalloc_peak_bytes": int(peak_b),
            "tracemalloc_current_bytes": int(cur_b),
            "persistent_trace_tensor_bytes": int(xi_bytes + psi_bytes),
        }
    return measured


# ==============================================================================
# 6. WORKER FUNCTIONS (PRETRAINING, ONLINE ADAPTATION, ABLATIONS)
# ==============================================================================
def _ckpt_path(bench: str, arch: str, seed: int, n_layers: int = DEFAULT_LAYERS) -> Path:
    suffix = "" if n_layers == DEFAULT_LAYERS else f"_L{n_layers}"
    return CKPT_DIR / f"{bench}_{arch}{suffix}_s{seed}.pt"


def pretrain_worker(bench: str, arch: str, seed: int, n_layers: int = DEFAULT_LAYERS) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = _ckpt_path(bench, arch, seed, n_layers)
    meta_path = ckpt_path.with_suffix(".json")
    if ckpt_path.exists() and meta_path.exists():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        cached["cached"] = True
        return cached

    if bench == "mqar":
        model = build_model(arch, MQAR_DIM, N_VALS, input_mode="vec", n_layers=n_layers, r=DEFAULT_RANK, seed=seed)
        bp = [p for n, p in model.named_parameters() if not n.endswith(".A_r") and not n.endswith(".B_r")]
        lr_pre = 5e-3 if n_layers <= 2 else (4e-3 if n_layers == 4 else 3e-3)
        opt = torch.optim.Adam(bp, lr=lr_pre)
        gen = torch.Generator().manual_seed(seed * 17 + 123 + n_layers * 7)

        def eval_mqar_base():
            bm = {}
            with torch.no_grad():
                for k_ev in MQAR_LAGS:
                    evg = torch.Generator().manual_seed(seed * 31 + k_ev)
                    xv, yv, mv = sample_mqar_batch(64, k_ev, evg, shifted=False)
                    lv, _ = model.forward_parallel(xv, use_lora=False)
                    bm[f"base_acc_k{k_ev}"] = float((lv[mv].argmax(-1) == yv[mv]).float().mean().item()) * 100.0
            return bm

        for step in range(260):
            k_cur = 16 if step < 80 else (32 if step < 140 else [32, 128, 256][step % 3])
            xb, yb, mb = sample_mqar_batch(32, k_cur, gen, shifted=False)
            opt.zero_grad(set_to_none=True)
            logits, _ = model.forward_parallel(xb, use_lora=False)
            F.cross_entropy(logits[mb], yb[mb]).backward()
            torch.nn.utils.clip_grad_norm_(bp, 2.0)
            opt.step()
        base_metrics = eval_mqar_base()
        # Adaptive extra steps if any lag < 95% (prevents GLA/RWKV-7 saddle stalls)
        extra_rounds = 0
        while min(base_metrics.values()) < 95.0 and extra_rounds < 4:
            for step in range(60):
                k_cur = [32, 128, 256][step % 3]
                xb, yb, mb = sample_mqar_batch(32, k_cur, gen, shifted=False)
                opt.zero_grad(set_to_none=True)
                logits, _ = model.forward_parallel(xb, use_lora=False)
                F.cross_entropy(logits[mb], yb[mb]).backward()
                torch.nn.utils.clip_grad_norm_(bp, 2.0)
                opt.step()
            base_metrics = eval_mqar_base()
            extra_rounds += 1

    elif bench == "codelm":
        model = build_model(arch, V_CODE, V_CODE, input_mode="token", n_layers=n_layers, r=DEFAULT_RANK, seed=seed)
        bp = [p for n, p in model.named_parameters() if not n.endswith(".A_r") and not n.endswith(".B_r")]
        opt = torch.optim.Adam(bp, lr=5e-3)
        gen = torch.Generator().manual_seed(seed * 19 + 456)

        def eval_codelm_base():
            with torch.no_grad():
                evg = torch.Generator().manual_seed(seed * 37 + 999)
                xv, yv, rmv, bmv = sample_codelm_batch(64, 80, evg, shifted=False)
                lv, _ = model.forward_parallel(xv, use_lora=False)
                return {
                    "base_ret_acc": float((lv[rmv].argmax(-1) == yv[rmv]).float().mean().item()) * 100.0,
                    "base_bpt_all": float(F.cross_entropy(lv.reshape(-1, V_CODE), yv.reshape(-1)).item()) / math.log(2),
                    "base_bpt_body": float(F.cross_entropy(lv[bmv], yv[bmv]).item()) / math.log(2),
                }

        for step in range(280):
            blen = 16 if step < 80 else (40 if step < 150 else int(torch.randint(64, 97, (1,), generator=gen).item()))
            xb, yb, rm, _ = sample_codelm_batch(32, blen, gen, shifted=False)
            opt.zero_grad(set_to_none=True)
            logits, _ = model.forward_parallel(xb, use_lora=False)
            loss = F.cross_entropy(logits.reshape(-1, V_CODE), yb.reshape(-1)) + 2.5 * F.cross_entropy(logits[rm], yb[rm])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bp, 2.0)
            opt.step()
        base_metrics = eval_codelm_base()
        extra_rounds = 0
        while base_metrics["base_ret_acc"] < 95.0 and extra_rounds < 4:
            for step in range(60):
                blen = int(torch.randint(64, 97, (1,), generator=gen).item())
                xb, yb, rm, _ = sample_codelm_batch(32, blen, gen, shifted=False)
                opt.zero_grad(set_to_none=True)
                logits, _ = model.forward_parallel(xb, use_lora=False)
                loss = F.cross_entropy(logits.reshape(-1, V_CODE), yb.reshape(-1)) + 3.0 * F.cross_entropy(logits[rm], yb[rm])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bp, 2.0)
                opt.step()
            base_metrics = eval_codelm_base()
            extra_rounds += 1

    elif bench == "real_text":
        py_toks, _ = load_unmodified_text_corpus(REPO_ROOT / "src", "*.py", max_bytes=360000)
        train_toks = py_toks[:350000]
        val_toks = py_toks[350000:358193]
        model = build_model(arch, V_TEXT, V_TEXT, input_mode="token", n_layers=n_layers, r=DEFAULT_RANK, seed=seed)
        bp = [p for n, p in model.named_parameters() if not n.endswith(".A_r") and not n.endswith(".B_r")]
        opt = torch.optim.Adam(bp, lr=5e-3)
        gen = torch.Generator().manual_seed(seed * 23 + 789)
        max_start = len(train_toks) - TEXT_SEQ_LEN - 2
        for step in range(260):
            starts = torch.randint(0, max_start, (32,), generator=gen)
            batch = torch.stack([train_toks[s : s + TEXT_SEQ_LEN + 1] for s in starts.tolist()], dim=0)
            opt.zero_grad(set_to_none=True)
            logits, _ = model.forward_parallel(batch[:, :-1], use_lora=False)
            F.cross_entropy(logits.reshape(-1, V_TEXT), batch[:, 1:].reshape(-1)).backward()
            torch.nn.utils.clip_grad_norm_(bp, 2.0)
            opt.step()
        with torch.no_grad():
            losses = []
            for c in range(60):
                seg = val_toks[c * TEXT_SEQ_LEN : (c + 1) * TEXT_SEQ_LEN + 1].unsqueeze(0)
                lv, _ = model.forward_parallel(seg[:, :-1], use_lora=False)
                losses.append(float(F.cross_entropy(lv.reshape(-1, V_TEXT), seg[:, 1:].reshape(-1)).item()) / math.log(2))
            base_metrics = {"base_py_bpb": float(np.mean(losses))}
    else:
        raise ValueError(bench)

    torch.save(model.state_dict(), ckpt_path)
    res = {
        "bench": bench,
        "arch": arch,
        "n_layers": n_layers,
        "seed": seed,
        "base_metrics": base_metrics,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cached": False,
    }
    meta_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_mqar_online(
    arch: str,
    k: int,
    arm: str,
    seed: int,
    lr: float,
    n_episodes: int = MQAR_EPISODES,
    n_layers: int = DEFAULT_LAYERS,
    r: int = DEFAULT_RANK,
    opt_name: str = "adam",
    tag: str = "partA",
) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    freeze_B = arm not in ("ra_lora_unfrozen_B_d0", "ra_lora_unfrozen_B_fulltrace", "full_bptt_lora_unfrozen_B")
    ckpt_path = _ckpt_path("mqar", arch, seed, n_layers)
    model = load_pretrained_for_online(
        arch, MQAR_DIM, N_VALS, input_mode="vec", ckpt_path=ckpt_path,
        n_layers=n_layers, r=r, freeze_B=freeze_B, seed=seed,
    )
    opt = build_optimizer(model.lora_parameters(), opt_name, lr) if arm != "frozen" else None
    sgen = torch.Generator().manual_seed(seed * 1009 + k * 7 + 55)

    all_accs: List[float] = []
    for _ in range(n_episodes):
        xs, ys, ms = sample_mqar_batch(1, k, sgen, shifted=True)
        logits, _, _ = dispatch_online_grad(
            model, xs, ys, ms, model.init_states(1), arm, sparse_tail_only=True
        )
        ep_acc = float((logits[ms].argmax(-1) == ys[ms]).float().mean().item()) * 100.0
        all_accs.append(ep_acc)
        if arm != "frozen":
            torch.nn.utils.clip_grad_norm_(model.lora_parameters(), 2.0)
            assert opt is not None
            opt.step()
            opt.zero_grad(set_to_none=True)

    with torch.no_grad():
        evg = torch.Generator().manual_seed(seed * 2027 + k * 11 + 88)
        xv, yv, mv = sample_mqar_batch(64, k, evg, shifted=True)
        lv, _ = model.forward_parallel(xv, use_lora=(arm != "frozen"))
        heldout_acc = float((lv[mv].argmax(-1) == yv[mv]).float().mean().item()) * 100.0

    q = n_episodes // 4
    return {
        "tag": tag,
        "bench": "mqar",
        "arch": arch,
        "n_layers": n_layers,
        "r": r,
        "opt": opt_name,
        "k": k,
        "arm": arm,
        "seed": seed,
        "lr": lr,
        "online_all_acc": float(np.mean(all_accs)),
        "online_last50_acc": float(np.mean(all_accs[-50:])),
        "q1_acc": float(np.mean(all_accs[:q])),
        "q4_acc": float(np.mean(all_accs[3 * q :])),
        "heldout_acc": heldout_acc,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_codelm_online(
    arch: str,
    arm: str,
    seed: int,
    lr: float,
    n_blocks: int = CODELM_BLOCKS,
    opt_name: str = "adam",
    tag: str = "partB",
) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    ckpt_path = _ckpt_path("codelm", arch, seed, DEFAULT_LAYERS)
    model = load_pretrained_for_online(
        arch, V_CODE, V_CODE, input_mode="token", ckpt_path=ckpt_path,
        n_layers=DEFAULT_LAYERS, r=DEFAULT_RANK, freeze_B=True, seed=seed,
    )
    opt = build_optimizer(model.lora_parameters(), opt_name, lr) if arm != "frozen" else None
    sg = torch.Generator().manual_seed(seed * 3037 + 91)
    st = model.init_states(1)

    bpt_all, bpt_tail, ret_acc_tail, ret_bpt_tail, body_bpt_tail = [], [], [], [], []
    for blk in range(n_blocks):
        blen = int(torch.randint(64, 97, (1,), generator=sg).item())
        xs, ys, rm, bm = sample_codelm_batch(1, blen, sg, shifted=True)
        all_mask = torch.ones_like(rm)
        logits, lval, st = dispatch_online_grad(model, xs, ys, all_mask, st, arm, sparse_tail_only=False)
        bpt = lval / math.log(2)
        bpt_all.append(bpt)
        if blk >= n_blocks - 100:
            bpt_tail.append(bpt)
            ret_acc_tail.append(float((logits[rm].argmax(-1) == ys[rm]).float().mean().item()) * 100.0)
            ret_bpt_tail.append(float(F.cross_entropy(logits[rm], ys[rm]).item()) / math.log(2))
            body_bpt_tail.append(float(F.cross_entropy(logits[bm], ys[bm]).item()) / math.log(2))
        if arm != "frozen":
            torch.nn.utils.clip_grad_norm_(model.lora_parameters(), 2.0)
            assert opt is not None
            opt.step()
            opt.zero_grad(set_to_none=True)

    q = n_blocks // 4
    return {
        "tag": tag,
        "bench": "codelm",
        "arch": arch,
        "opt": opt_name,
        "arm": arm,
        "seed": seed,
        "lr": lr,
        "full_bpt": float(np.mean(bpt_all)),
        "q1_bpt": float(np.mean(bpt_all[:q])),
        "q2_bpt": float(np.mean(bpt_all[q : 2 * q])),
        "q3_bpt": float(np.mean(bpt_all[2 * q : 3 * q])),
        "q4_bpt": float(np.mean(bpt_all[3 * q :])),
        "tail100_bpt": float(np.mean(bpt_tail)),
        "tail100_ret_acc": float(np.mean(ret_acc_tail)),
        "tail100_ret_bpt": float(np.mean(ret_bpt_tail)),
        "tail100_body_bpt": float(np.mean(body_bpt_tail)),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_real_text_online(
    domain: str,
    arch: str,
    arm: str,
    seed: int,
    lr: float,
    n_chunks: int = TEXT_CHUNKS,
    seq_len: int = TEXT_SEQ_LEN,
    r: int = DEFAULT_RANK,
    opt_name: str = "adam",
    tag: str = "partC",
) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    if domain == "py_to_md":
        toks, _ = load_unmodified_text_corpus(REPO_ROOT / "docs", "*.md")
    elif domain == "py_to_latex":
        toks, _ = load_unmodified_text_corpus(REPO_ROOT / "paper_v6", "*.tex")
    else:
        raise ValueError(f"Unknown text domain '{domain}'")

    stream_tokens = n_chunks * seq_len
    offset = stream_offset_for_seed(seed, len(toks), stream_tokens)

    freeze_B = arm not in ("ra_lora_unfrozen_B_d0", "ra_lora_unfrozen_B_fulltrace", "full_bptt_lora_unfrozen_B")
    ckpt_path = _ckpt_path("real_text", arch, seed, DEFAULT_LAYERS)
    model = load_pretrained_for_online(
        arch, V_TEXT, V_TEXT, input_mode="token", ckpt_path=ckpt_path,
        n_layers=DEFAULT_LAYERS, r=r, freeze_B=freeze_B, seed=seed,
    )
    opt = build_optimizer(model.lora_parameters(), opt_name, lr) if arm != "frozen" else None
    st = model.init_states(1)

    bpb_chunks: List[float] = []
    for c in range(n_chunks):
        s0 = offset + c * seq_len
        seg = toks[s0 : s0 + seq_len + 1].unsqueeze(0)
        xs, ys = seg[:, :-1], seg[:, 1:]
        _, lval, st = dispatch_online_grad(
            model, xs, ys, torch.ones_like(ys, dtype=torch.bool), st, arm, sparse_tail_only=False
        )
        bpb_chunks.append(lval / math.log(2))
        if arm != "frozen":
            torch.nn.utils.clip_grad_norm_(model.lora_parameters(), 2.0)
            assert opt is not None
            opt.step()
            opt.zero_grad(set_to_none=True)

    q = n_chunks // 4
    q1 = float(np.mean(bpb_chunks[:q]))
    q2 = float(np.mean(bpb_chunks[q : 2 * q]))
    q3 = float(np.mean(bpb_chunks[2 * q : 3 * q]))
    q4 = float(np.mean(bpb_chunks[3 * q :]))
    return {
        "tag": tag,
        "bench": "real_text",
        "domain": domain,
        "arch": arch,
        "r": r,
        "opt": opt_name,
        "arm": arm,
        "seed": seed,
        "lr": lr,
        "offset": offset,
        "full_bpb": float(np.mean(bpb_chunks)),
        "half2_bpb": float(np.mean(bpb_chunks[2 * q :])),
        "q1_bpb": q1,
        "q2_bpb": q2,
        "q3_bpb": q3,
        "q4_bpb": q4,
        "q4_minus_q1_bpb": q4 - q1,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_depth_cosine_worker(arch: str, n_layers: int, seed: int) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    res = verify_stacked_bptt_equivalence(
        cell_type=arch,
        n_layers=n_layers,
        T=160,
        mode="nonlinear_llm",
        d_model=D_MODEL,
        M=N_HEADS,
        P=HEAD_P,
        k=HEAD_K,
        r=DEFAULT_RANK,
        dtype=torch.float64,
        seed=seed,
    )
    res["seed"] = seed
    return res


# ==============================================================================
# 7. STAGE CACHE HELPERS & PARALLEL EXECUTOR
# ==============================================================================
def _stage_cache_path(name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{name}.json"


def _load_or_run_stage(name: str, fn, force: bool = False):
    p = _stage_cache_path(name)
    if p.exists() and not force:
        print(f"  [CACHE HIT] {name} loaded from {p.name}", flush=True)
        return json.loads(p.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    print(f"=== Running stage: {name} ===", flush=True)
    data = fn()
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"  [DONE] {name} in {time.perf_counter() - t0:.1f}s\n", flush=True)
    return data


def _run_parallel(fn, job_list: List[Tuple], max_workers: int, label: str) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    total = len(job_list)
    if total == 0:
        return []
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    partial_path = CACHE_DIR / f"_partial_{label}.jsonl"
    completed: Dict[int, Dict[str, Any]] = {}
    if partial_path.exists():
        for line in partial_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                completed[int(rec["idx"])] = rec["res"]
            except Exception:
                continue
        if completed:
            print(f"    [{label}] resumed {len(completed)}/{total} jobs from partial cache", flush=True)

    step_report = max(1, total // 8)
    next_report = ((len(completed) // step_report) + 1) * step_report
    batch_size = 120
    cur_workers = max(1, min(max_workers, total))

    pending = [i for i in range(total) if i not in completed]
    while pending:
        batch = pending[:batch_size]
        try:
            with ProcessPoolExecutor(max_workers=min(cur_workers, len(batch))) as ex:
                fut_to_idx = {ex.submit(fn, *job_list[i]): i for i in batch}
                with open(partial_path, "a", encoding="utf-8") as pf:
                    for fut in as_completed(fut_to_idx):
                        idx = fut_to_idx[fut]
                        res = fut.result()
                        completed[idx] = res
                        pf.write(json.dumps({"idx": idx, "res": res}) + "\n")
                        pf.flush()
                        done = len(completed)
                        if done >= next_report or done == total:
                            print(
                                f"    [{label}] {done}/{total} done ({time.perf_counter() - t0:.1f}s elapsed)",
                                flush=True,
                            )
                            next_report = ((done // step_report) + 1) * step_report
        except BrokenProcessPool:
            cur_workers = max(4, cur_workers // 2)
            print(
                f"    [{label}] BrokenProcessPool at {len(completed)}/{total}; retrying with workers={cur_workers}",
                flush=True,
            )
            gc.collect()
            time.sleep(3.0)
        pending = [i for i in range(total) if i not in completed]
        gc.collect()

    out = [completed[i] for i in range(total)]
    try:
        partial_path.unlink(missing_ok=True)
    except Exception:
        pass
    return out


# ==============================================================================
# 8. SUITE V7-2 STAGES
# ==============================================================================
def run_stage1_pretrain(max_workers: int) -> Dict[str, Any]:
    all_seeds = DEV_SEEDS + TEST_SEEDS
    depth_seeds = DEV_SEEDS + DEPTH_TEST_SEEDS
    jobs: List[Tuple] = []
    for arch in PART_A_ARCHS:
        for s in all_seeds:
            jobs.append(("mqar", arch, s, 2))
    for arch in PART_BC_ARCHS:
        for s in all_seeds:
            jobs.append(("codelm", arch, s, 2))
            jobs.append(("real_text", arch, s, 2))
    for arch in PART_D_ARCHS:
        for L in (4, 6):
            for s in depth_seeds:
                jobs.append(("mqar", arch, s, L))
    rows = _run_parallel(pretrain_worker, jobs, max_workers, "pretrain")
    # Summarize pretrain sanity
    summary: Dict[str, Any] = {}
    for bench, arch, L in sorted({(r["bench"], r["arch"], r["n_layers"]) for r in rows}):
        sub = [r for r in rows if r["bench"] == bench and r["arch"] == arch and r["n_layers"] == L and r["seed"] in TEST_SEEDS]
        key = f"{bench}_{arch}_L{L}"
        metrics = {}
        if sub:
            for mkey in sub[0]["base_metrics"]:
                metrics[mkey] = summarize_exact({r["seed"]: r["base_metrics"][mkey] for r in sub}, [r["seed"] for r in sub])
        summary[key] = metrics
        if sub:
            brief = ", ".join(f"{mk}={mv['mean']:.2f}" for mk, mv in metrics.items())
            print(f"    [Pretrain test summary] {key:32s}: {brief}", flush=True)
    return {"rows": rows, "test_summary": summary}


def _pick_best_mqar(rows, **flt):
    sub = [r for r in rows if all(r[k] == v for k, v in flt.items())]
    by_lr: Dict[float, List[Dict[str, Any]]] = {}
    for r in sub:
        by_lr.setdefault(r["lr"], []).append(r)
    best_lr = max(
        by_lr.keys(),
        key=lambda lr: (
            float(np.mean([x["heldout_acc"] for x in by_lr[lr]])),
            float(np.mean([x["online_last50_acc"] for x in by_lr[lr]])),
        ),
    )
    return best_lr, {str(lr): round(float(np.mean([x["heldout_acc"] for x in xs])), 4) for lr, xs in sorted(by_lr.items())}


def _pick_best_min(rows, metric, **flt):
    sub = [r for r in rows if all(r[k] == v for k, v in flt.items())]
    by_lr: Dict[float, List[Dict[str, Any]]] = {}
    for r in sub:
        by_lr.setdefault(r["lr"], []).append(r)
    best_lr = min(by_lr.keys(), key=lambda lr: float(np.mean([x[metric] for x in by_lr[lr]])))
    return best_lr, {str(lr): round(float(np.mean([x[metric] for x in xs])), 4) for lr, xs in sorted(by_lr.items())}


def run_stage2a_tune_primary(max_workers: int) -> Dict[str, Any]:
    """Tune primary Part A, B, C per-arm LRs strictly on DEV_SEEDS (35001, 35002)."""
    lr_grid_mqar = [3e-2, 1e-1, 2.5e-1]
    lr_grid_codelm = [2e-2, 6e-2, 1.5e-1]
    lr_grid_text = [1e-2, 3e-2, 1e-1]

    mqar_jobs, codelm_jobs, text_jobs = [], [], []
    for arch in PART_A_ARCHS:
        for arm in [a for a in PRIMARY_ARMS_MQAR if a != "frozen"]:
            for lr in lr_grid_mqar:
                for s in DEV_SEEDS:
                    mqar_jobs.append((arch, 128, arm, s, lr, MQAR_EPISODES, 2, DEFAULT_RANK, "adam", "tune_partA"))
    for arch in PART_BC_ARCHS:
        for arm in [a for a in PRIMARY_ARMS_STREAM if a != "frozen"]:
            for lr in lr_grid_codelm:
                for s in DEV_SEEDS:
                    codelm_jobs.append((arch, arm, s, lr, CODELM_BLOCKS, "adam", "tune_partB"))
            for lr in lr_grid_text:
                for s in DEV_SEEDS:
                    text_jobs.append(("py_to_md", arch, arm, s, lr, TEXT_CHUNKS, TEXT_SEQ_LEN, DEFAULT_RANK, "adam", "tune_partC"))

    mqar_raw = _run_parallel(run_mqar_online, mqar_jobs, max_workers, "tune2a_mqar")
    codelm_raw = _run_parallel(run_codelm_online, codelm_jobs, max_workers, "tune2a_codelm")
    text_raw = _run_parallel(run_real_text_online, text_jobs, max_workers, "tune2a_text")

    best: Dict[str, Any] = {
        "dev_seeds": DEV_SEEDS,
        "partA_mqar": {},
        "partB_codelm": {},
        "partC_realtext": {},
        "dev_grid_scores": {},
    }
    for arch in PART_A_ARCHS:
        best["partA_mqar"][arch] = {"frozen": 0.0}
        for arm in [a for a in PRIMARY_ARMS_MQAR if a != "frozen"]:
            lr_b, scores = _pick_best_mqar(mqar_raw, tag="tune_partA", arch=arch, arm=arm)
            best["partA_mqar"][arch][arm] = lr_b
            best["dev_grid_scores"][f"partA_{arch}_{arm}"] = scores
    for arch in PART_BC_ARCHS:
        best["partB_codelm"][arch] = {"frozen": 0.0}
        best["partC_realtext"][arch] = {"frozen": 0.0}
        for arm in [a for a in PRIMARY_ARMS_STREAM if a != "frozen"]:
            lr_b, sc_b = _pick_best_min(codelm_raw, "tail100_bpt", tag="tune_partB", arch=arch, arm=arm)
            best["partB_codelm"][arch][arm] = lr_b
            best["dev_grid_scores"][f"partB_{arch}_{arm}"] = sc_b
            lr_c, sc_c = _pick_best_min(text_raw, "half2_bpb", tag="tune_partC", arch=arch, arm=arm)
            best["partC_realtext"][arch][arm] = lr_c
            best["dev_grid_scores"][f"partC_{arch}_{arm}"] = sc_c

    print(f"    Best LRs Part A (MQAR): {best['partA_mqar']}", flush=True)
    print(f"    Best LRs Part B (CodeLM): {best['partB_codelm']}", flush=True)
    print(f"    Best LRs Part C (Text): {best['partC_realtext']}", flush=True)
    return best


def run_stage2b_tune_ablations(primary_lrs: Dict[str, Any], max_workers: int) -> Dict[str, Any]:
    """Tune Part D ablation LRs strictly on DEV_SEEDS (35001, 35002)."""
    lr_grid_mqar = [3e-2, 1e-1, 2.5e-1]
    lr_grid_text = [1e-2, 3e-2, 1e-1]
    lr_grid_depth = [3e-2, 1e-1, 2.5e-1]
    lr_grid_sgd = [1e-1, 3e-1, 1.0, 3.0]
    lr_grid_sgdm = [3e-2, 1e-1, 3e-1, 1.0]

    mqar_jobs, codelm_jobs, text_jobs = [], [], []
    # D1 Rank sweep (r in {2, 4, 16} on gated_deltanet; r=8 reuses Part A/C)
    for r in (2, 4, 16):
        for arm in [a for a in RANK_SWEEP_ARMS_MQAR if a != "frozen"]:
            for lr in lr_grid_mqar:
                for s in DEV_SEEDS:
                    mqar_jobs.append(("gated_deltanet", 128, arm, s, lr, MQAR_EPISODES, 2, r, "adam", f"tune_D1_r{r}"))
        for arm in [a for a in RANK_SWEEP_ARMS_TEXT if a != "frozen"]:
            for lr in lr_grid_text:
                for s in DEV_SEEDS:
                    text_jobs.append(("py_to_md", "gated_deltanet", arm, s, lr, TEXT_CHUNKS, TEXT_SEQ_LEN, r, "adam", f"tune_D1_r{r}"))

    # D2 Depth sweep (L in {4, 6} on GDN + Mamba-2)
    for arch in PART_D_ARCHS:
        for L in (4, 6):
            for arm in [a for a in DEPTH_ARMS if a != "frozen"]:
                for lr in lr_grid_depth:
                    for s in DEV_SEEDS:
                        mqar_jobs.append((arch, 128, arm, s, lr, MQAR_EPISODES, L, DEFAULT_RANK, "adam", f"tune_D2_L{L}"))

    # D3 Hop & Unfrozen-B extra arms
    extra_d3_arms = ["ra_lora_1hop", "ra_lora_unfrozen_B_d0", "ra_lora_unfrozen_B_fulltrace", "full_bptt_lora_unfrozen_B"]
    for arch in PART_D_ARCHS:
        for arm in extra_d3_arms:
            for lr in lr_grid_mqar:
                for s in DEV_SEEDS:
                    mqar_jobs.append((arch, 128, arm, s, lr, MQAR_EPISODES, 2, DEFAULT_RANK, "adam", "tune_D3"))
            for lr in lr_grid_text:
                for s in DEV_SEEDS:
                    text_jobs.append(("py_to_md", arch, arm, s, lr, TEXT_CHUNKS, TEXT_SEQ_LEN, DEFAULT_RANK, "adam", "tune_D3"))

    # D4 Optimizer ablation (SGD & SGD+mom on MQAR; pure SGD on CodeLM)
    for arch in PART_D_ARCHS:
        for opt_name, grid in [("sgd", lr_grid_sgd), ("sgd_mom", lr_grid_sgdm)]:
            for arm in D4_OPT_ARMS:
                for lr in grid:
                    for s in DEV_SEEDS:
                        mqar_jobs.append((arch, 128, arm, s, lr, MQAR_EPISODES, 2, DEFAULT_RANK, opt_name, f"tune_D4_{opt_name}"))
        for arm in D4_OPT_ARMS_CODELM:
            for lr in lr_grid_sgd:
                for s in DEV_SEEDS:
                    codelm_jobs.append((arch, arm, s, lr, CODELM_BLOCKS, "sgd", "tune_D4_sgd"))

    mqar_raw = _run_parallel(run_mqar_online, mqar_jobs, max_workers, "tune2b_mqar")
    codelm_raw = _run_parallel(run_codelm_online, codelm_jobs, max_workers, "tune2b_codelm")
    text_raw = _run_parallel(run_real_text_online, text_jobs, max_workers, "tune2b_text")

    best: Dict[str, Any] = dict(primary_lrs)
    best.update({
        "partD1_rank_mqar": {},
        "partD1_rank_text": {},
        "partD2_depth_mqar": {},
        "partD3_mqar": {},
        "partD3_text": {},
        "partD4_mqar": {},
        "partD4_codelm": {},
    })

    for r in RANK_SWEEP:
        best["partD1_rank_mqar"][str(r)] = {"frozen": 0.0}
        best["partD1_rank_text"][str(r)] = {"frozen": 0.0}
        if r == DEFAULT_RANK:
            for arm in [a for a in RANK_SWEEP_ARMS_MQAR if a != "frozen"]:
                best["partD1_rank_mqar"][str(r)][arm] = primary_lrs["partA_mqar"]["gated_deltanet"][arm]
            for arm in [a for a in RANK_SWEEP_ARMS_TEXT if a != "frozen"]:
                best["partD1_rank_text"][str(r)][arm] = primary_lrs["partC_realtext"]["gated_deltanet"][arm]
        else:
            for arm in [a for a in RANK_SWEEP_ARMS_MQAR if a != "frozen"]:
                lr_b, _ = _pick_best_mqar(mqar_raw, tag=f"tune_D1_r{r}", arch="gated_deltanet", arm=arm)
                best["partD1_rank_mqar"][str(r)][arm] = lr_b
            for arm in [a for a in RANK_SWEEP_ARMS_TEXT if a != "frozen"]:
                lr_b, _ = _pick_best_min(text_raw, "half2_bpb", tag=f"tune_D1_r{r}", arch="gated_deltanet", arm=arm)
                best["partD1_rank_text"][str(r)][arm] = lr_b

    for arch in PART_D_ARCHS:
        best["partD2_depth_mqar"][arch] = {"2": dict(primary_lrs["partA_mqar"][arch])}
        for L in (4, 6):
            best["partD2_depth_mqar"][arch][str(L)] = {"frozen": 0.0}
            for arm in [a for a in DEPTH_ARMS if a != "frozen"]:
                lr_b, _ = _pick_best_mqar(mqar_raw, tag=f"tune_D2_L{L}", arch=arch, arm=arm)
                best["partD2_depth_mqar"][arch][str(L)][arm] = lr_b

        best["partD3_mqar"][arch] = {
            "ra_lora_0hop": primary_lrs["partA_mqar"][arch]["ra_lora_0hop"],
            "full_bptt_lora": primary_lrs["partA_mqar"][arch]["full_bptt_lora"],
        }
        best["partD3_text"][arch] = {
            "ra_lora_0hop": primary_lrs["partC_realtext"][arch]["ra_lora_0hop"],
            "full_bptt_lora": primary_lrs["partC_realtext"][arch]["full_bptt_lora"],
        }
        for arm in extra_d3_arms:
            lr_m, _ = _pick_best_mqar(mqar_raw, tag="tune_D3", arch=arch, arm=arm)
            best["partD3_mqar"][arch][arm] = lr_m
            lr_t, _ = _pick_best_min(text_raw, "half2_bpb", tag="tune_D3", arch=arch, arm=arm)
            best["partD3_text"][arch][arm] = lr_t

        best["partD4_mqar"][arch] = {
            "adam": {arm: primary_lrs["partA_mqar"][arch][arm] for arm in D4_OPT_ARMS},
            "sgd": {},
            "sgd_mom": {},
        }
        best["partD4_codelm"][arch] = {
            "adam": {arm: primary_lrs["partB_codelm"][arch][arm] for arm in D4_OPT_ARMS_CODELM},
            "sgd": {},
        }
        for opt_name in ("sgd", "sgd_mom"):
            for arm in D4_OPT_ARMS:
                lr_m, _ = _pick_best_mqar(mqar_raw, tag=f"tune_D4_{opt_name}", arch=arch, arm=arm)
                best["partD4_mqar"][arch][opt_name][arm] = lr_m
        for arm in D4_OPT_ARMS_CODELM:
            lr_c, _ = _pick_best_min(codelm_raw, "tail100_bpt", tag="tune_D4_sgd", arch=arch, arm=arm)
            best["partD4_codelm"][arch]["sgd"][arm] = lr_c
    return best


def run_partA_mqar(best_lrs: Dict[str, Any], max_workers: int) -> List[Dict[str, Any]]:
    jobs: List[Tuple] = []
    # Submit slowest lag (k=256) first for optimal load balancing across workers
    for k in [256, 128, 32]:
        for arch in PART_A_ARCHS:
            for arm in PRIMARY_ARMS_MQAR:
                lr = best_lrs["partA_mqar"][arch][arm]
                for s in TEST_SEEDS:
                    jobs.append((arch, k, arm, s, lr, MQAR_EPISODES, 2, DEFAULT_RANK, "adam", "partA"))
    return _run_parallel(run_mqar_online, jobs, max_workers, "partA_mqar")


def run_partB_codelm(best_lrs: Dict[str, Any], max_workers: int) -> List[Dict[str, Any]]:
    jobs: List[Tuple] = []
    for arch in PART_BC_ARCHS:
        for arm in PRIMARY_ARMS_STREAM:
            lr = best_lrs["partB_codelm"][arch][arm]
            for s in TEST_SEEDS:
                jobs.append((arch, arm, s, lr, CODELM_BLOCKS, "adam", "partB"))
    return _run_parallel(run_codelm_online, jobs, max_workers, "partB_codelm")


def run_partC_realtext(best_lrs: Dict[str, Any], max_workers: int) -> List[Dict[str, Any]]:
    jobs: List[Tuple] = []
    for domain in ("py_to_md", "py_to_latex"):
        for arch in PART_BC_ARCHS:
            for arm in PRIMARY_ARMS_STREAM:
                lr = best_lrs["partC_realtext"][arch][arm]
                for s in TEST_SEEDS:
                    jobs.append((domain, arch, arm, s, lr, TEXT_CHUNKS, TEXT_SEQ_LEN, DEFAULT_RANK, "adam", "partC"))
    return _run_parallel(run_real_text_online, jobs, max_workers, "partC_realtext")


def run_partD1_rank(best_lrs: Dict[str, Any], max_workers: int) -> Dict[str, List[Dict[str, Any]]]:
    mqar_jobs, text_jobs = [], []
    # r=8 is reused directly from Part A / Part C; run r in {2, 4, 16}
    for r in (16, 4, 2):
        for arm in [a for a in RANK_SWEEP_ARMS_MQAR if a != "frozen"]:
            lr = best_lrs["partD1_rank_mqar"][str(r)][arm]
            for s in TEST_SEEDS:
                mqar_jobs.append(("gated_deltanet", 128, arm, s, lr, MQAR_EPISODES, 2, r, "adam", f"partD1_r{r}"))
        for arm in [a for a in RANK_SWEEP_ARMS_TEXT if a != "frozen"]:
            lr = best_lrs["partD1_rank_text"][str(r)][arm]
            for s in TEST_SEEDS:
                text_jobs.append(("py_to_md", "gated_deltanet", arm, s, lr, TEXT_CHUNKS, TEXT_SEQ_LEN, r, "adam", f"partD1_r{r}"))
    return {
        "mqar": _run_parallel(run_mqar_online, mqar_jobs, max_workers, "partD1_rank_mqar"),
        "text": _run_parallel(run_real_text_online, text_jobs, max_workers, "partD1_rank_text"),
    }


def run_partD2_depth(best_lrs: Dict[str, Any], max_workers: int) -> Dict[str, Any]:
    # D2a: exact layer-wise gradient cosine vs Full BPTT at L in {2, 4, 6} (n=10 seeds)
    cos_jobs = [(arch, L, s) for L in DEPTH_SWEEP for arch in PART_D_ARCHS for s in TEST_SEEDS]
    cos_raw = _run_parallel(run_depth_cosine_worker, cos_jobs, max_workers, "partD2a_cosines")

    # D2b: online MQAR-Shift k=128 adaptation at L in {4, 6} (n=5 held-out seeds; L=2 reuses Part A)
    online_jobs: List[Tuple] = []
    for L in (6, 4):
        for arch in PART_D_ARCHS:
            for arm in DEPTH_ARMS:
                lr = best_lrs["partD2_depth_mqar"][arch][str(L)][arm]
                for s in DEPTH_TEST_SEEDS:
                    online_jobs.append((arch, 128, arm, s, lr, MQAR_EPISODES, L, DEFAULT_RANK, "adam", f"partD2_L{L}"))
    online_raw = _run_parallel(run_mqar_online, online_jobs, max_workers, "partD2b_depth_mqar")
    return {"cosines_raw": cos_raw, "online_raw": online_raw}


def run_partD3_hop_and_B(best_lrs: Dict[str, Any], max_workers: int) -> Dict[str, List[Dict[str, Any]]]:
    extra_arms = ["ra_lora_1hop", "ra_lora_unfrozen_B_d0", "ra_lora_unfrozen_B_fulltrace", "full_bptt_lora_unfrozen_B"]
    mqar_jobs, text_jobs = [], []
    for arch in PART_D_ARCHS:
        for arm in extra_arms:
            lr_m = best_lrs["partD3_mqar"][arch][arm]
            lr_t = best_lrs["partD3_text"][arch][arm]
            for s in TEST_SEEDS:
                mqar_jobs.append((arch, 128, arm, s, lr_m, MQAR_EPISODES, 2, DEFAULT_RANK, "adam", "partD3"))
                text_jobs.append(("py_to_md", arch, arm, s, lr_t, TEXT_CHUNKS, TEXT_SEQ_LEN, DEFAULT_RANK, "adam", "partD3"))
    return {
        "mqar": _run_parallel(run_mqar_online, mqar_jobs, max_workers, "partD3_mqar"),
        "text": _run_parallel(run_real_text_online, text_jobs, max_workers, "partD3_text"),
    }


def run_partD4_optimizer(best_lrs: Dict[str, Any], max_workers: int) -> Dict[str, List[Dict[str, Any]]]:
    mqar_jobs, codelm_jobs = [], []
    for arch in PART_D_ARCHS:
        for opt_name in ("sgd", "sgd_mom"):
            for arm in D4_OPT_ARMS:
                lr_m = best_lrs["partD4_mqar"][arch][opt_name][arm]
                for s in TEST_SEEDS:
                    mqar_jobs.append((arch, 128, arm, s, lr_m, MQAR_EPISODES, 2, DEFAULT_RANK, opt_name, f"partD4_{opt_name}"))
        for arm in D4_OPT_ARMS_CODELM:
            lr_c = best_lrs["partD4_codelm"][arch]["sgd"][arm]
            for s in TEST_SEEDS:
                codelm_jobs.append((arch, arm, s, lr_c, CODELM_BLOCKS, "sgd", "partD4_sgd"))
    return {
        "mqar": _run_parallel(run_mqar_online, mqar_jobs, max_workers, "partD4_mqar"),
        "codelm": _run_parallel(run_codelm_online, codelm_jobs, max_workers, "partD4_codelm"),
    }


# ==============================================================================
# 9. AGGREGATION & EXACT 4-DECIMAL STATISTICAL REPORTING
# ==============================================================================
def _by_seed(rows: List[Dict[str, Any]], key: str) -> Dict[int, float]:
    return {int(r["seed"]): float(r[key]) for r in rows}


def aggregate_all(
    sha_info: Dict[str, Any],
    pretrain_data: Dict[str, Any],
    best_lrs: Dict[str, Any],
    partA_raw: List[Dict[str, Any]],
    partB_raw: List[Dict[str, Any]],
    partC_raw: List[Dict[str, Any]],
    partD1_raw: Dict[str, Any],
    partD2_raw: Dict[str, Any],
    partD3_raw: Dict[str, Any],
    partD4_raw: Dict[str, Any],
    live_ram: Dict[str, Any],
    total_elapsed_s: float,
) -> Dict[str, Any]:
    # --- Part A: Multi-Arch MQAR-Shift ---
    partA_summary: Dict[str, Any] = {}
    global_A_p_t: Dict[str, float] = {}
    global_A_p_w: Dict[str, float] = {}
    for arch in PART_A_ARCHS:
        partA_summary[arch] = {}
        for k in MQAR_LAGS:
            k_key = f"k{k}"
            arms_dict: Dict[str, Any] = {}
            by_arm_held: Dict[str, Dict[int, float]] = {}
            for arm in PRIMARY_ARMS_MQAR:
                rows = [r for r in partA_raw if r["arch"] == arch and r["k"] == k and r["arm"] == arm]
                held_map = _by_seed(rows, "heldout_acc")
                l50_map = _by_seed(rows, "online_last50_acc")
                all_map = _by_seed(rows, "online_all_acc")
                by_arm_held[arm] = held_map
                arms_dict[arm] = {
                    "lr": best_lrs["partA_mqar"][arch][arm],
                    "heldout_acc": summarize_exact(held_map, TEST_SEEDS),
                    "online_last50_acc": summarize_exact(l50_map, TEST_SEEDS),
                    "online_all_acc": summarize_exact(all_map, TEST_SEEDS),
                }
            for arm in PRIMARY_ARMS_MQAR:
                arms_dict[arm]["gap_closed_heldout"] = compute_gap_closed(
                    by_arm_held[arm], by_arm_held["frozen"], by_arm_held["full_bptt_lora"], TEST_SEEDS, higher_is_better=True
                )
            comps = {}
            for base in ["frozen", "d0_online", "tbptt_w4_ra", "tbptt_w8_ra", "tbptt_w16_ra", "full_bptt_lora"]:
                c = paired_tests_exact(by_arm_held["ra_lora_0hop"], by_arm_held[base], TEST_SEEDS, higher_is_better=True)
                comps[f"ra_lora_0hop_vs_{base}"] = c
                if base != "full_bptt_lora":
                    global_A_p_t[f"{arch}_{k_key}_vs_{base}"] = c["p_paired_t_raw"]
                    global_A_p_w[f"{arch}_{k_key}_vs_{base}"] = c["p_wilcoxon_raw"]
            attach_holm_to_comparisons(comps)
            partA_summary[arch][k_key] = {"arms": arms_dict, "paired_vs_ra_lora_0hop": comps}

    partA_global_holm = {
        "family_size": len(global_A_p_t),
        "p_holm_t": holm_bonferroni(global_A_p_t),
        "p_holm_wilcoxon": holm_bonferroni(global_A_p_w),
    }

    # --- Part B: Single-Pass CodeLM-Shift ---
    partB_summary: Dict[str, Any] = {}
    for arch in PART_BC_ARCHS:
        arms_dict = {}
        bpt_by_arm, ret_bpt_by_arm, ret_acc_by_arm = {}, {}, {}
        for arm in PRIMARY_ARMS_STREAM:
            rows = [r for r in partB_raw if r["arch"] == arch and r["arm"] == arm]
            bpt_by_arm[arm] = _by_seed(rows, "tail100_bpt")
            ret_bpt_by_arm[arm] = _by_seed(rows, "tail100_ret_bpt")
            ret_acc_by_arm[arm] = _by_seed(rows, "tail100_ret_acc")
            arms_dict[arm] = {
                "lr": best_lrs["partB_codelm"][arch][arm],
                "full_bpt": summarize_exact(_by_seed(rows, "full_bpt"), TEST_SEEDS),
                "tail100_bpt": summarize_exact(bpt_by_arm[arm], TEST_SEEDS),
                "tail100_ret_bpt": summarize_exact(ret_bpt_by_arm[arm], TEST_SEEDS),
                "tail100_ret_acc": summarize_exact(ret_acc_by_arm[arm], TEST_SEEDS),
                "tail100_body_bpt": summarize_exact(_by_seed(rows, "tail100_body_bpt"), TEST_SEEDS),
                "quartiles_bpt": {
                    f"q{qi}": summarize_exact(_by_seed(rows, f"q{qi}_bpt"), TEST_SEEDS) for qi in (1, 2, 3, 4)
                },
            }
        for arm in PRIMARY_ARMS_STREAM:
            arms_dict[arm]["gap_closed_tail100_bpt"] = compute_gap_closed(
                bpt_by_arm[arm], bpt_by_arm["frozen"], bpt_by_arm["full_bptt_lora"], TEST_SEEDS, higher_is_better=False
            )
            arms_dict[arm]["gap_closed_ret_bpt"] = compute_gap_closed(
                ret_bpt_by_arm[arm], ret_bpt_by_arm["frozen"], ret_bpt_by_arm["full_bptt_lora"], TEST_SEEDS, higher_is_better=False
            )
        comps_bpt, comps_ret = {}, {}
        for base in ["frozen", "d0_online", "tbptt_w4", "tbptt_w8", "tbptt_w16", "full_bptt_lora"]:
            comps_bpt[f"ra_lora_0hop_vs_{base}"] = paired_tests_exact(
                bpt_by_arm["ra_lora_0hop"], bpt_by_arm[base], TEST_SEEDS, higher_is_better=False
            )
            comps_ret[f"ra_lora_0hop_vs_{base}"] = paired_tests_exact(
                ret_bpt_by_arm["ra_lora_0hop"], ret_bpt_by_arm[base], TEST_SEEDS, higher_is_better=False
            )
        attach_holm_to_comparisons(comps_bpt)
        attach_holm_to_comparisons(comps_ret)
        partB_summary[arch] = {
            "arms": arms_dict,
            "paired_tail100_bpt_vs_ra_lora_0hop": comps_bpt,
            "paired_ret_bpt_vs_ra_lora_0hop": comps_ret,
        }

    # --- Part C: Real Unmodified Multi-Domain Text Streaming ---
    _, py_meta = load_unmodified_text_corpus(REPO_ROOT / "src", "*.py", max_bytes=360000)
    _, md_meta = load_unmodified_text_corpus(REPO_ROOT / "docs", "*.md")
    _, tex_meta = load_unmodified_text_corpus(REPO_ROOT / "paper_v6", "*.tex")
    partC_summary: Dict[str, Any] = {
        "corpora": {"source_python": py_meta, "target_markdown": md_meta, "target_latex": tex_meta},
        "domains": {},
    }
    for domain in ("py_to_md", "py_to_latex"):
        partC_summary["domains"][domain] = {}
        for arch in PART_BC_ARCHS:
            arms_dict = {}
            h2_by_arm, q4_by_arm = {}, {}
            for arm in PRIMARY_ARMS_STREAM:
                rows = [r for r in partC_raw if r["domain"] == domain and r["arch"] == arch and r["arm"] == arm]
                h2_by_arm[arm] = _by_seed(rows, "half2_bpb")
                q4_by_arm[arm] = _by_seed(rows, "q4_bpb")
                arms_dict[arm] = {
                    "lr": best_lrs["partC_realtext"][arch][arm],
                    "full_bpb": summarize_exact(_by_seed(rows, "full_bpb"), TEST_SEEDS),
                    "half2_bpb": summarize_exact(h2_by_arm[arm], TEST_SEEDS),
                    "q1_bpb": summarize_exact(_by_seed(rows, "q1_bpb"), TEST_SEEDS),
                    "q2_bpb": summarize_exact(_by_seed(rows, "q2_bpb"), TEST_SEEDS),
                    "q3_bpb": summarize_exact(_by_seed(rows, "q3_bpb"), TEST_SEEDS),
                    "q4_bpb": summarize_exact(q4_by_arm[arm], TEST_SEEDS),
                    "q4_minus_q1_bpb": summarize_exact(_by_seed(rows, "q4_minus_q1_bpb"), TEST_SEEDS),
                }
            for arm in PRIMARY_ARMS_STREAM:
                arms_dict[arm]["gap_closed_half2_bpb"] = compute_gap_closed(
                    h2_by_arm[arm], h2_by_arm["frozen"], h2_by_arm["full_bptt_lora"], TEST_SEEDS, higher_is_better=False
                )
                arms_dict[arm]["gap_closed_q4_bpb"] = compute_gap_closed(
                    q4_by_arm[arm], q4_by_arm["frozen"], q4_by_arm["full_bptt_lora"], TEST_SEEDS, higher_is_better=False
                )
            comps_h2, comps_q4 = {}, {}
            for base in ["frozen", "d0_online", "tbptt_w4", "tbptt_w8", "tbptt_w16", "full_bptt_lora"]:
                comps_h2[f"ra_lora_0hop_vs_{base}"] = paired_tests_exact(
                    h2_by_arm["ra_lora_0hop"], h2_by_arm[base], TEST_SEEDS, higher_is_better=False
                )
                comps_q4[f"ra_lora_0hop_vs_{base}"] = paired_tests_exact(
                    q4_by_arm["ra_lora_0hop"], q4_by_arm[base], TEST_SEEDS, higher_is_better=False
                )
            attach_holm_to_comparisons(comps_h2)
            attach_holm_to_comparisons(comps_q4)
            partC_summary["domains"][domain][arch] = {
                "arms": arms_dict,
                "paired_half2_bpb_vs_ra_lora_0hop": comps_h2,
                "paired_q4_bpb_vs_ra_lora_0hop": comps_q4,
            }

    # --- Part D1: Rank Sweep (r in {2, 4, 8, 16}, Gated DeltaNet, n=10) ---
    d1_summary: Dict[str, Any] = {"arch": "gated_deltanet", "ranks": {}}
    mqar_frozen_gdn = _by_seed(
        [r for r in partA_raw if r["arch"] == "gated_deltanet" and r["k"] == 128 and r["arm"] == "frozen"], "heldout_acc"
    )
    text_frozen_gdn = _by_seed(
        [r for r in partC_raw if r["domain"] == "py_to_md" and r["arch"] == "gated_deltanet" and r["arm"] == "frozen"], "half2_bpb"
    )
    for r in RANK_SWEEP:
        ram_r = analytic_ram_bytes(T=136, L=2, D=D_MODEL, M=N_HEADS, P=HEAD_P, k=HEAD_K, r=r)
        mqar_arms, text_arms = {}, {}
        mqar_arms["frozen"] = summarize_exact(mqar_frozen_gdn, TEST_SEEDS)
        text_arms["frozen"] = summarize_exact(text_frozen_gdn, TEST_SEEDS)
        for arm in [a for a in RANK_SWEEP_ARMS_MQAR if a != "frozen"]:
            if r == DEFAULT_RANK:
                rows = [x for x in partA_raw if x["arch"] == "gated_deltanet" and x["k"] == 128 and x["arm"] == arm]
            else:
                rows = [x for x in partD1_raw["mqar"] if x["r"] == r and x["arm"] == arm]
            mqar_arms[arm] = summarize_exact(_by_seed(rows, "heldout_acc"), TEST_SEEDS)
        for arm in [a for a in RANK_SWEEP_ARMS_TEXT if a != "frozen"]:
            if r == DEFAULT_RANK:
                rows = [x for x in partC_raw if x["domain"] == "py_to_md" and x["arch"] == "gated_deltanet" and x["arm"] == arm]
            else:
                rows = [x for x in partD1_raw["text"] if x["r"] == r and x["arm"] == arm]
            text_arms[arm] = summarize_exact(_by_seed(rows, "half2_bpb"), TEST_SEEDS)
        d1_summary["ranks"][str(r)] = {
            "ram": ram_r,
            "mqar_k128_heldout_acc": mqar_arms,
            "real_text_py_to_md_half2_bpb": text_arms,
        }

    # --- Part D2: Depth Sweep (L in {2, 4, 6}, GDN + Mamba-2) ---
    d2_cosines: Dict[str, Any] = {}
    for arch in PART_D_ARCHS:
        d2_cosines[arch] = {}
        for L in DEPTH_SWEEP:
            rows = [r for r in partD2_raw["cosines_raw"] if r["cell_type"] == arch and r["n_layers"] == L]
            per_layer_stats = []
            for l_idx in range(L):
                d0_map = {int(r["seed"]): float(r["per_layer"][l_idx]["d0_cos"]) for r in rows}
                h0_map = {int(r["seed"]): float(r["per_layer"][l_idx]["0hop_cos"]) for r in rows}
                h1_map = {int(r["seed"]): float(r["per_layer"][l_idx]["1hop_cos"]) for r in rows}
                per_layer_stats.append({
                    "layer": l_idx + 1,
                    "d0_cos": summarize_exact(d0_map, TEST_SEEDS),
                    "0hop_cos": summarize_exact(h0_map, TEST_SEEDS),
                    "1hop_cos": summarize_exact(h1_map, TEST_SEEDS),
                })
            top_errs = [float(r["top_layer_rel_err"]) for r in rows]
            d2_cosines[arch][f"L{L}"] = {
                "top_layer_fp64_max_rel_err": float(max(top_errs)),
                "per_layer": per_layer_stats,
            }

    d2_online: Dict[str, Any] = {"seeds": DEPTH_TEST_SEEDS, "archs": {}}
    for arch in PART_D_ARCHS:
        d2_online["archs"][arch] = {}
        for L in DEPTH_SWEEP:
            arms_dict = {}
            held_by_arm = {}
            for arm in DEPTH_ARMS:
                if L == 2:
                    rows = [r for r in partA_raw if r["arch"] == arch and r["k"] == 128 and r["arm"] == arm and r["seed"] in DEPTH_TEST_SEEDS]
                else:
                    rows = [r for r in partD2_raw["online_raw"] if r["arch"] == arch and r["n_layers"] == L and r["arm"] == arm]
                held_by_arm[arm] = _by_seed(rows, "heldout_acc")
                arms_dict[arm] = {
                    "lr": best_lrs["partD2_depth_mqar"][arch][str(L)][arm],
                    "heldout_acc": summarize_exact(held_by_arm[arm], DEPTH_TEST_SEEDS),
                }
            for arm in DEPTH_ARMS:
                arms_dict[arm]["gap_closed"] = compute_gap_closed(
                    held_by_arm[arm], held_by_arm["frozen"], held_by_arm["full_bptt_lora"], DEPTH_TEST_SEEDS, higher_is_better=True
                )
            comps = {}
            for base in ["frozen", "d0_online", "tbptt_w4_ra", "tbptt_w16_ra", "full_bptt_lora"]:
                comps[f"ra_lora_0hop_vs_{base}"] = paired_tests_exact(
                    held_by_arm["ra_lora_0hop"], held_by_arm[base], DEPTH_TEST_SEEDS, higher_is_better=True
                )
            attach_holm_to_comparisons(comps)
            d2_online["archs"][arch][f"L{L}"] = {
                "ram": analytic_ram_bytes(T=136, L=L, D=D_MODEL, M=N_HEADS, P=HEAD_P, k=HEAD_K, r=DEFAULT_RANK),
                "arms": arms_dict,
                "paired_vs_ra_lora_0hop": comps,
            }

    # --- Part D3: 0-hop vs 1-hop vs Frozen-B vs Unfrozen-B (n=10) ---
    d3_summary: Dict[str, Any] = {}
    for arch in PART_D_ARCHS:
        mqar_arms, text_arms = {}, {}
        mqar_maps, text_maps = {}, {}
        for arm in D3_HOP_B_ARMS:
            if arm in ("ra_lora_0hop", "full_bptt_lora"):
                m_rows = [r for r in partA_raw if r["arch"] == arch and r["k"] == 128 and r["arm"] == arm]
                t_rows = [r for r in partC_raw if r["domain"] == "py_to_md" and r["arch"] == arch and r["arm"] == arm]
            else:
                m_rows = [r for r in partD3_raw["mqar"] if r["arch"] == arch and r["arm"] == arm]
                t_rows = [r for r in partD3_raw["text"] if r["arch"] == arch and r["arm"] == arm]
            mqar_maps[arm] = _by_seed(m_rows, "heldout_acc")
            text_maps[arm] = _by_seed(t_rows, "half2_bpb")
            mqar_arms[arm] = {
                "lr": best_lrs["partD3_mqar"][arch][arm],
                "heldout_acc": summarize_exact(mqar_maps[arm], TEST_SEEDS),
            }
            text_arms[arm] = {
                "lr": best_lrs["partD3_text"][arch][arm],
                "half2_bpb": summarize_exact(text_maps[arm], TEST_SEEDS),
            }
        m_comps, t_comps = {}, {}
        for other in [a for a in D3_HOP_B_ARMS if a != "ra_lora_0hop"]:
            m_comps[f"ra_lora_0hop_vs_{other}"] = paired_tests_exact(
                mqar_maps["ra_lora_0hop"], mqar_maps[other], TEST_SEEDS, higher_is_better=True
            )
            t_comps[f"ra_lora_0hop_vs_{other}"] = paired_tests_exact(
                text_maps["ra_lora_0hop"], text_maps[other], TEST_SEEDS, higher_is_better=False
            )
        attach_holm_to_comparisons(m_comps)
        attach_holm_to_comparisons(t_comps)
        d3_summary[arch] = {
            "mqar_k128": {"arms": mqar_arms, "paired_vs_ra_lora_0hop": m_comps},
            "real_text_py_to_md": {"arms": text_arms, "paired_vs_ra_lora_0hop": t_comps},
        }

    # --- Part D4: Optimizer Ablation (Adam vs SGD vs SGD+mom, n=10) ---
    d4_summary: Dict[str, Any] = {}
    for arch in PART_D_ARCHS:
        d4_summary[arch] = {"mqar_k128": {}, "codelm": {}}
        for opt_name in D4_OPTIMIZERS:
            m_arms, m_maps = {}, {}
            for arm in D4_OPT_ARMS:
                if opt_name == "adam":
                    rows = [r for r in partA_raw if r["arch"] == arch and r["k"] == 128 and r["arm"] == arm]
                else:
                    rows = [r for r in partD4_raw["mqar"] if r["arch"] == arch and r["opt"] == opt_name and r["arm"] == arm]
                m_maps[arm] = _by_seed(rows, "heldout_acc")
                m_arms[arm] = {
                    "lr": best_lrs["partD4_mqar"][arch][opt_name][arm],
                    "heldout_acc": summarize_exact(m_maps[arm], TEST_SEEDS),
                }
            m_comps = {
                f"ra_lora_0hop_vs_{base}": paired_tests_exact(
                    m_maps["ra_lora_0hop"], m_maps[base], TEST_SEEDS, higher_is_better=True
                )
                for base in ("d0_online", "tbptt_w4_ra", "full_bptt_lora")
            }
            attach_holm_to_comparisons(m_comps)
            d4_summary[arch]["mqar_k128"][opt_name] = {"arms": m_arms, "paired_vs_ra_lora_0hop": m_comps}

        for opt_name_c in ("adam", "sgd"):
            c_arms, c_maps = {}, {}
            for arm in D4_OPT_ARMS_CODELM:
                if opt_name_c == "adam":
                    rows = [r for r in partB_raw if r["arch"] == arch and r["arm"] == arm]
                else:
                    rows = [r for r in partD4_raw["codelm"] if r["arch"] == arch and r["opt"] == opt_name_c and r["arm"] == arm]
                c_maps[arm] = _by_seed(rows, "tail100_bpt")
                c_arms[arm] = {
                    "lr": best_lrs["partD4_codelm"][arch][opt_name_c][arm],
                    "tail100_bpt": summarize_exact(c_maps[arm], TEST_SEEDS),
                    "tail100_ret_acc": summarize_exact(_by_seed(rows, "tail100_ret_acc"), TEST_SEEDS),
                }
            c_comps = {
                f"ra_lora_0hop_vs_{base}": paired_tests_exact(
                    c_maps["ra_lora_0hop"], c_maps[base], TEST_SEEDS, higher_is_better=False
                )
                for base in ("d0_online", "tbptt_w4", "full_bptt_lora")
            }
            attach_holm_to_comparisons(c_comps)
            d4_summary[arch]["codelm"][opt_name_c] = {"arms": c_arms, "paired_vs_ra_lora_0hop": c_comps}

    return {
        "suite": "V7-2",
        "protocol_id": "RightLoRA_blind51001",
        "rightlora_version": getattr(rightlora, "__version__", "unknown"),
        "rightlora_sha256_verification": sha_info,
        "seeds": {
            "dev_tuning_seeds": DEV_SEEDS,
            "held_out_test_seeds": TEST_SEEDS,
            "depth_online_test_seeds": DEPTH_TEST_SEEDS,
        },
        "model_config": {
            "d_model": D_MODEL,
            "M": N_HEADS,
            "P": HEAD_P,
            "k": HEAD_K,
            "default_rank": DEFAULT_RANK,
            "default_layers": DEFAULT_LAYERS,
            "use_mlp": USE_MLP,
            "mlp_mult": MLP_MULT,
            "normalize_kq": True,
        },
        "memory_footprints": {
            "analytic_T264_L2_r8": analytic_ram_bytes(T=264, L=2, D=D_MODEL, M=N_HEADS, P=HEAD_P, k=HEAD_K, r=DEFAULT_RANK),
            "analytic_T128_L2_r8": analytic_ram_bytes(T=128, L=2, D=D_MODEL, M=N_HEADS, P=HEAD_P, k=HEAD_K, r=DEFAULT_RANK),
            "measured_tracemalloc_T264_L2_r8": live_ram,
        },
        "pretrain_test_summary": pretrain_data["test_summary"],
        "dev_tuned_lrs": best_lrs,
        "partA_mqar_shift": {
            "summary": partA_summary,
            "global_holm_vs_baselines": partA_global_holm,
        },
        "partB_codelm_shift": partB_summary,
        "partC_real_text_streaming": partC_summary,
        "partD_ablations": {
            "D1_rank_sweep": d1_summary,
            "D2_depth_sweep": {"layerwise_gradient_cosines": d2_cosines, "mqar_k128_online": d2_online},
            "D3_hop_and_frozen_B": d3_summary,
            "D4_optimizer_ablation": d4_summary,
        },
        "total_elapsed_s": round(total_elapsed_s, 2),
    }


def _self_test_all():
    """Verify SHA-256 lock, stats engine, corpus loaders, and unfrozen-B fulltrace exactness."""
    sha = verify_frozen_rightlora_hashes()
    assert sha["protocol_sha256_match"] is True, f"SHA-256 mismatch: {sha}"

    # Verify stats engine
    a = {s: 80.1234 + 0.31 * i for i, s in enumerate(TEST_SEEDS)}
    b = {s: 20.4567 + 0.17 * i for i, s in enumerate(TEST_SEEDS)}
    sa = summarize_exact(a, TEST_SEEDS)
    pc = paired_tests_exact(a, b, TEST_SEEDS, higher_is_better=True)
    assert sa["n"] == 10 and abs(sa["t_crit_95"] - 2.262157) < 1e-5
    assert pc["wins_a_over_b"] == 10 and abs(pc["p_wilcoxon"] - 2.0 / 1024.0) < 1e-6

    # Verify unfrozen-B fulltrace matches Full BPTT on single-layer GDN & Mamba-2
    for arch in ("gated_deltanet", "mamba2_ssd"):
        m = build_model(arch, MQAR_DIM, N_VALS, input_mode="vec", n_layers=1, r=4, freeze_B=False, seed=42)
        m.freeze_base_enable_lora_only()
        m.reset_lora(init_A_std=0.2, seed=43)
        gen = torch.Generator().manual_seed(123)
        xs, ys, ms = sample_mqar_batch(1, 24, gen, shifted=True)
        m.online_chunk_grad(xs, ys, ms, m.init_states(1), mode="full_bptt")
        ga_ref = m.blocks[0].cell.A_r.grad.detach().clone()
        gb_ref = m.blocks[0].cell.B_r.grad.detach().clone()
        online_step_unfrozen_B_fulltrace(m, xs, ys, ms, m.init_states(1))
        ga_ft = m.blocks[0].cell.A_r.grad.detach().clone()
        gb_ft = m.blocks[0].cell.B_r.grad.detach().clone()
        ea = (ga_ft - ga_ref).norm().item() / max(ga_ref.norm().item(), 1e-12)
        eb = (gb_ft - gb_ref).norm().item() / max(gb_ref.norm().item(), 1e-12)
        assert ea < 1e-5 and eb < 1e-5, f"Unfrozen-B fulltrace mismatch on {arch}: ea={ea}, eb={eb}"
    print(f"[SELF-TEST PASS] SHA-256 lock=TRUE ({len(sha['live_hashes'])} files), stats exact, unfrozen-B fulltrace exact (<1e-5 fp32)!")


def main():
    parser = argparse.ArgumentParser(description="Suite V7-2: Full 10-Seed Rigorous Multi-Architecture Benchmark Suite")
    parser.add_argument("--self-test", action="store_true", help="Run fast integrity & unit checks only")
    parser.add_argument("--workers", type=int, default=24, help="Parallel worker processes")
    parser.add_argument("--force", action="store_true", help="Re-run cached stages from scratch")
    args = parser.parse_args()

    if args.self_test:
        _self_test_all()
        return

    t_start = time.perf_counter()
    sha_info = verify_frozen_rightlora_hashes()
    if not sha_info["protocol_sha256_match"]:
        raise RuntimeError(f"Frozen src/rightlora/ SHA-256 verification FAILED: {sha_info}")
    print(f"=== Suite V7-2 starting | SHA-256 LOCK VERIFIED ({len(sha_info['live_hashes'])} files) | workers={args.workers} ===", flush=True)

    pretrain_data = _load_or_run_stage("stage1_pretrain", lambda: run_stage1_pretrain(args.workers), force=args.force)
    primary_lrs = _load_or_run_stage("stage2a_tune_primary", lambda: run_stage2a_tune_primary(args.workers), force=args.force)
    partA_raw = _load_or_run_stage("partA_mqar", lambda: run_partA_mqar(primary_lrs, args.workers), force=args.force)
    partB_raw = _load_or_run_stage("partB_codelm", lambda: run_partB_codelm(primary_lrs, args.workers), force=args.force)
    partC_raw = _load_or_run_stage("partC_realtext", lambda: run_partC_realtext(primary_lrs, args.workers), force=args.force)
    best_lrs = _load_or_run_stage("stage2b_tune_ablations", lambda: run_stage2b_tune_ablations(primary_lrs, args.workers), force=args.force)
    partD1_raw = _load_or_run_stage("partD1_rank", lambda: run_partD1_rank(best_lrs, args.workers), force=args.force)
    partD2_raw = _load_or_run_stage("partD2_depth", lambda: run_partD2_depth(best_lrs, args.workers), force=args.force)
    partD3_raw = _load_or_run_stage("partD3_hop_b", lambda: run_partD3_hop_and_B(best_lrs, args.workers), force=args.force)
    partD4_raw = _load_or_run_stage("partD4_opt", lambda: run_partD4_optimizer(best_lrs, args.workers), force=args.force)
    live_ram = _load_or_run_stage("stage_live_ram", lambda: measure_live_ram_footprints("gated_deltanet", T=264), force=args.force)

    total_elapsed = time.perf_counter() - t_start
    result = aggregate_all(
        sha_info=sha_info,
        pretrain_data=pretrain_data,
        best_lrs=best_lrs,
        partA_raw=partA_raw,
        partB_raw=partB_raw,
        partC_raw=partC_raw,
        partD1_raw=partD1_raw,
        partD2_raw=partD2_raw,
        partD3_raw=partD3_raw,
        partD4_raw=partD4_raw,
        live_ram=live_ram,
        total_elapsed_s=total_elapsed,
    )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"=== Suite V7-2 COMPLETE in {total_elapsed:.1f}s -> saved {RESULTS_PATH} ===", flush=True)


if __name__ == "__main__":
    main()

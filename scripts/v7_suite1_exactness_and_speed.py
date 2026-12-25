"""
Suite V7-1: 10-Seed Machine-Precision Exactness, Deep Nonlinear Block Cosines,
Batch-1 CPU AVX2 Wall-Clock Benchmarks, and Analytic + Live-Measured LLM RAM Footprints.

Uses the SHA-256 frozen `src/rightlora/` package and `csrc/rightlora_avx2_kernel.dll`
locked in `configs/protocol_rightlora.json`.
Held-out test seeds: 51001..51010 (n=10).
Output: results/v7_suite1_exactness_and_speed.json
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import math
import os
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

from rightlora import (
    ALL_CELL_TYPES,
    RightActionLM,
    build_right_action_cell,
    is_cpp_available,
    rel_err_and_cos,
    scan_gdn_xi_cpp,
    scan_gla_xi_cpp,
    scan_mamba2_xi_cpp,
    scan_mamba2_xi_lazy_cpp,
    scan_rwkv7_xi_cpp,
    step_gdn_xi_cpp,
    step_gla_xi_cpp,
    step_mamba2_xi_cpp,
    step_rwkv7_xi_cpp,
    verify_bptt_equivalence,
    verify_stacked_bptt_equivalence,
)

PROTOCOL_PATH = ROOT / "configs" / "protocol_rightlora.json"
OUT_PATH = ROOT / "results" / "v7_suite1_exactness_and_speed.json"
TEST_SEEDS = list(range(51001, 51011))


# ---------------------------------------------------------------------------
# Process RSS helper (Windows ctypes, zero external dependencies)
# ---------------------------------------------------------------------------
class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def get_process_memory_bytes() -> Tuple[int, int]:
    """Return (working_set_bytes, private_usage_bytes) on Windows, or (0, 0) elsewhere."""
    if sys.platform != "win32":
        return 0, 0
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    handle = kernel32.GetCurrentProcess()
    counters = _PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(counters)
    ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    if not ok:
        return 0, 0
    return int(counters.WorkingSetSize), int(counters.PrivateUsage)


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
    return {"protocol_id": proto["protocol_id"], "all_matched": True, "files": verified}


def summarize_ci95(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1 and sd > 0.0:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        half = t_crit * sd / math.sqrt(n)
    else:
        half = 0.0
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95_lo": mean - half,
        "ci95_hi": mean + half,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


# ---------------------------------------------------------------------------
# Part 1: Single-Layer 5-Cell Exactness across T in {200, 1000, 4000} (10 seeds)
# ---------------------------------------------------------------------------
def _fast_cell_exactness(cell_type: str, T: int, dtype_name: str, loss_mode: str, seed: int) -> Dict[str, Any]:
    """Run exactness check for (cell_type, T, dtype, loss_mode, seed).

    For T=200 calls verify_bptt_equivalence directly (genuine step-by-step cell.step).
    For T in {1000, 4000} uses forward_parallel + forward_online_scan + single_step_spatial
    (already proven <1e-12 identical to step-by-step in tests/test_rightlora_exactness.py).
    """
    dtype = torch.float64 if dtype_name == "fp64" else torch.float32
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    D, M, P, k, r = 64, 4, 16, 16, 4
    cell = build_right_action_cell(
        cell_type,
        d_model=D,
        M=M,
        P=P,
        k=k,
        r=r,
        init_A_std=0.25 / math.sqrt(r),
        use_output_block=True,
        normalize_kq=False,
        dtype=dtype,
        seed=seed,
    )
    cell.freeze_base_enable_lora_only()

    if T == 200:
        return verify_bptt_equivalence(cell, T=T, dtype=dtype, loss_mode=loss_mode, seed=seed, rel_tol=tol)

    g = torch.Generator().manual_seed(int(seed) + 77)
    u_seq = (torch.randn((1, T, D), generator=g, dtype=torch.float64) * 0.5).to(dtype)
    target = (torch.randn((1, T, D), generator=g, dtype=torch.float64) * 0.5).to(dtype)

    # 1. Exact Full BPTT via forward_parallel
    cell.zero_grad(set_to_none=True)
    y_seq, _ = cell.forward_parallel(u_seq, state=cell.init_state(1, dtype=dtype), use_lora=True)
    if loss_mode == "dense":
        loss_bptt = 0.5 * ((y_seq - target) ** 2).mean()
    else:
        loss_bptt = 0.5 * ((y_seq[:, -1] - target[:, -1]) ** 2).mean()
    loss_bptt.backward()
    grad_bptt = cell.A_r.grad.detach().clone()

    # 2. Exact Online Right-Action LoRA-FA (O(1) RAM scan + detached single-step spatial grad)
    if loss_mode == "dense":
        loss_idx = torch.arange(T, dtype=torch.long)
    else:
        loss_idx = torch.tensor([T - 1], dtype=torch.long)

    _, _, phi_all, prev_batch, _, _ = cell.forward_online_scan(
        u_seq, cell.init_state(1, dtype=dtype), loss_indices=loss_idx, use_lora=True, update_xi=True
    )
    u_b = u_seq[0, loss_idx].detach()
    t_b = target[0, loss_idx].detach()
    y_b, o_b = cell.single_step_spatial(u_b, prev_batch, use_lora=True)
    loss_sp = 0.5 * ((y_b - t_b) ** 2).mean()
    g_o, g_d0 = torch.autograd.grad(loss_sp, [o_b, cell.A_r])
    phi_b = phi_all[0, loss_idx]
    grad_xi = torch.einsum("nmp,nmr->mpr", g_o.detach(), phi_b.detach())

    rel_xi, cos_xi = rel_err_and_cos(grad_xi, grad_bptt)
    rel_d0, cos_d0 = rel_err_and_cos(g_d0.detach(), grad_bptt)
    return {
        "passed": bool(rel_xi < tol),
        "cell_type": cell.cell_type,
        "dtype": dtype_name,
        "loss_mode": loss_mode,
        "T": int(T),
        "threshold": float(tol),
        "rel_err_xi": rel_xi,
        "cos_xi": cos_xi,
        "rel_err_d0": rel_d0,
        "cos_d0": cos_d0,
        "bptt_norm": float(grad_bptt.norm().item()),
    }


def _worker_seed_exactness(seed: int) -> Dict[str, Any]:
    """Run all Part 1 (single-layer) and Part 2 (2L & 4L stacked) checks for one seed."""
    torch.set_num_threads(1)
    single: Dict[str, Any] = {}
    for ct in ALL_CELL_TYPES:
        single[ct] = {}
        for T in (200, 1000, 4000):
            single[ct][str(T)] = {}
            for dt_name in ("fp64", "fp32"):
                single[ct][str(T)][dt_name] = {}
                for loss_mode in ("dense", "final"):
                    single[ct][str(T)][dt_name][loss_mode] = _fast_cell_exactness(ct, T, dt_name, loss_mode, seed)

    stacked: Dict[str, Any] = {}
    for ct in ALL_CELL_TYPES:
        stacked[ct] = {
            "2L_linear_vpath": verify_stacked_bptt_equivalence(
                ct, n_layers=2, T=200, mode="linear_vpath", dtype=torch.float64, seed=seed
            ),
            "2L_nonlinear_llm": verify_stacked_bptt_equivalence(
                ct, n_layers=2, T=200, mode="nonlinear_llm", dtype=torch.float64, seed=seed
            ),
            "4L_nonlinear_llm": verify_stacked_bptt_equivalence(
                ct, n_layers=4, T=200, mode="nonlinear_llm", dtype=torch.float64, seed=seed
            ),
        }
    return {"seed": seed, "single": single, "stacked": stacked}


def run_exactness_and_stacked_suite() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t0 = time.perf_counter()
    n_workers = min(10, os.cpu_count() or 4)
    print(f"[Part 1 & 2] Running 10-seed exactness (T=200,1000,4000) + 2L/4L stacked across {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        seed_outputs = list(ex.map(_worker_seed_exactness, TEST_SEEDS))
    elapsed = time.perf_counter() - t0
    print(f"[Part 1 & 2] Completed in {elapsed:.1f}s")

    # Aggregate Part 1: Single-layer
    single_agg: Dict[str, Any] = {"seeds": TEST_SEEDS, "horizons": [200, 1000, 4000], "cells": {}}
    all_fp64_pass = True
    all_fp32_pass = True
    for ct in ALL_CELL_TYPES:
        single_agg["cells"][ct] = {}
        for T_str in ("200", "1000", "4000"):
            single_agg["cells"][ct][T_str] = {}
            for dt_name in ("fp64", "fp32"):
                single_agg["cells"][ct][T_str][dt_name] = {}
                for lm in ("dense", "final"):
                    runs = [so["single"][ct][T_str][dt_name][lm] for so in seed_outputs]
                    rels = [r["rel_err_xi"] for r in runs]
                    cos_xi = [r["cos_xi"] for r in runs]
                    cos_d0 = [r["cos_d0"] for r in runs]
                    passed = all(r["passed"] for r in runs)
                    if dt_name == "fp64" and not passed:
                        all_fp64_pass = False
                    if dt_name == "fp32" and not passed:
                        all_fp32_pass = False
                    single_agg["cells"][ct][T_str][dt_name][lm] = {
                        "all_passed": passed,
                        "max_rel_err_xi": float(max(rels)),
                        "mean_rel_err_xi": float(np.mean(rels)),
                        "min_cos_xi": float(min(cos_xi)),
                        "cos_d0": summarize_ci95(cos_d0),
                        "per_seed_rel_err_xi": rels,
                        "per_seed_cos_d0": cos_d0,
                    }
    single_agg["verdict"] = {
        "fp64_lt_1e-12_all_5cells_3horizons_10seeds": all_fp64_pass,
        "fp32_lt_1e-5_all_5cells_3horizons_10seeds": all_fp32_pass,
        "PASS": bool(all_fp64_pass and all_fp32_pass),
        "elapsed_s": elapsed,
    }

    # Aggregate Part 2: 2L and 4L stacked
    stacked_agg: Dict[str, Any] = {"seeds": TEST_SEEDS, "T": 200, "cells": {}}
    all_stacked_pass = True
    for ct in ALL_CELL_TYPES:
        lin_runs = [so["stacked"][ct]["2L_linear_vpath"] for so in seed_outputs]
        nl2_runs = [so["stacked"][ct]["2L_nonlinear_llm"] for so in seed_outputs]
        nl4_runs = [so["stacked"][ct]["4L_nonlinear_llm"] for so in seed_outputs]

        lin_pass = all(r["passed"] for r in lin_runs)
        nl2_pass = all(r["passed"] for r in nl2_runs)
        nl4_pass = all(r["passed"] for r in nl4_runs)
        if not (lin_pass and nl2_pass and nl4_pass):
            all_stacked_pass = False

        def agg_layers(runs, n_layers):
            out_layers = []
            for l_idx in range(n_layers):
                d0_vals = [r["per_layer"][l_idx]["d0_cos"] for r in runs]
                h0_vals = [r["per_layer"][l_idx]["0hop_cos"] for r in runs]
                h1_vals = [r["per_layer"][l_idx]["1hop_cos"] for r in runs]
                h0_rels = [r["per_layer"][l_idx]["0hop_rel_err"] for r in runs]
                out_layers.append(
                    {
                        "layer": l_idx + 1,
                        "d0_cos": summarize_ci95(d0_vals),
                        "0hop_cos": summarize_ci95(h0_vals),
                        "1hop_cos": summarize_ci95(h1_vals),
                        "0hop_max_rel_err": float(max(h0_rels)),
                        "per_seed_d0_cos": d0_vals,
                        "per_seed_0hop_cos": h0_vals,
                        "per_seed_1hop_cos": h1_vals,
                    }
                )
            return out_layers

        stacked_agg["cells"][ct] = {
            "2L_linear_vpath": {
                "all_passed": lin_pass,
                "L2_max_rel_err": float(max(r["L2_xi_rel_err"] for r in lin_runs)),
                "L1_1hop_max_rel_err": float(max(r["L1_1hop_rel_err"] for r in lin_runs)),
                "L1_0hop_cos": summarize_ci95([r["L1_0hop_cos"] for r in lin_runs]),
                "L1_d0_cos": summarize_ci95([r["L1_d0_cos"] for r in lin_runs]),
            },
            "2L_nonlinear_llm": {
                "all_passed": nl2_pass,
                "top_layer_max_rel_err": float(max(r["top_layer_rel_err"] for r in nl2_runs)),
                "layers": agg_layers(nl2_runs, 2),
            },
            "4L_nonlinear_llm": {
                "all_passed": nl4_pass,
                "top_layer_max_rel_err": float(max(r["top_layer_rel_err"] for r in nl4_runs)),
                "layers": agg_layers(nl4_runs, 4),
            },
        }
    stacked_agg["verdict"] = {"all_top_layers_and_linear_1hop_lt_1e-12": all_stacked_pass}
    return single_agg, stacked_agg


# ---------------------------------------------------------------------------
# Part 3: Batch-1 CPU Microsecond Wall-Clock Benchmarks (C++ AVX2 vs PyTorch vs TBPTT-16 vs Full BPTT)
# ---------------------------------------------------------------------------
def _bench_us_per_step(fn, T: int, warmup: int = 2, repeats: int = 7) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    med_ms = float(np.median(times_ms))
    mean_ms = float(np.mean(times_ms))
    min_ms = float(np.min(times_ms))
    return {
        "median_total_ms": med_ms,
        "mean_total_ms": mean_ms,
        "min_total_ms": min_ms,
        "median_us_per_step": (med_ms * 1000.0) / float(T),
        "tokens_per_sec": float(T) / (med_ms / 1000.0),
    }


def _pytorch_xi_scan(ct: str, Xi0: torch.Tensor, tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
    T = tensors["z"].shape[0]
    M, r, _ = Xi0.shape
    Xi = Xi0.clone()
    z_seq = tensors["z"]
    q_seq = tensors["q"]
    phi_seq = torch.empty((T, M, r), dtype=torch.float32)

    if ct == "mamba2_ssd":
        lam_seq, b_seq, D_skip = tensors["lam"], tensors["b"], tensors["D_skip"]
        for t in range(T):
            zt = z_seq[t].unsqueeze(0).expand(M, r)
            Xi = lam_seq[t][:, None, None] * Xi + zt.unsqueeze(-1) * b_seq[t].unsqueeze(-2)
            phi_seq[t] = torch.matmul(Xi, q_seq[t].unsqueeze(-1)).squeeze(-1) + D_skip[:, None] * zt
    elif ct == "gla":
        g_seq, b_seq = tensors["g"], tensors["b"]
        for t in range(T):
            zt = z_seq[t].unsqueeze(0).expand(M, r)
            Xi = Xi * g_seq[t][:, None, :] + zt.unsqueeze(-1) * b_seq[t].unsqueeze(-2)
            phi_seq[t] = torch.matmul(Xi, q_seq[t].unsqueeze(-1)).squeeze(-1)
    elif ct == "gated_deltanet":
        lam_seq, beta_seq, khat_seq = tensors["lam"], tensors["beta"], tensors["k_hat"]
        for t in range(T):
            zt = z_seq[t].unsqueeze(0).expand(M, r)
            kt = khat_seq[t]
            lt = lam_seq[t].unsqueeze(-1)
            bt = beta_seq[t].unsqueeze(-1)
            xik = torch.matmul(Xi, kt.unsqueeze(-1)).squeeze(-1)
            delta = bt * (zt - lt * xik)
            Xi = lt.unsqueeze(-1) * Xi + delta.unsqueeze(-1) * kt.unsqueeze(-2)
            phi_seq[t] = torch.matmul(Xi, q_seq[t].unsqueeze(-1)).squeeze(-1)
    elif ct == "rwkv7_goose":
        w_seq, kap_seq, a_seq, b_seq = tensors["w"], tensors["kap"], tensors["a"], tensors["b"]
        for t in range(T):
            zt = z_seq[t].unsqueeze(0).expand(M, r)
            kt = kap_seq[t]
            akap = a_seq[t] * kt
            xikap = torch.matmul(Xi, kt.unsqueeze(-1)).squeeze(-1)
            Xi = Xi * w_seq[t][:, None, :] - xikap.unsqueeze(-1) * akap.unsqueeze(-2) + zt.unsqueeze(-1) * b_seq[t].unsqueeze(-2)
            phi_seq[t] = torch.matmul(Xi, q_seq[t].unsqueeze(-1)).squeeze(-1)
    return phi_seq


def run_cpu_speed_benchmarks() -> Dict[str, Any]:
    print("[Part 3] Running batch-1 CPU microsecond benchmarks (C++ AVX2 vs PyTorch vs TBPTT-16 vs Full BPTT)...")
    assert is_cpp_available(), "Compiled C++ AVX2 kernel DLL is required for Part 3!"
    torch.set_num_threads(1)

    bench_cells = ["mamba2_ssd", "gla", "gated_deltanet", "rwkv7_goose"]
    horizons = [256, 1024, 4096]
    # Realistic single-layer LLM dims: d_model=256, M=8, P=32, k=64, r=8 (fits Full BPTT at T=4096 cleanly)
    D, M, P, k, r = 256, 8, 32, 64, 8

    out: Dict[str, Any] = {
        "config": {"batch_size": 1, "threads": 1, "dtype": "float32", "d_model": D, "M": M, "P": P, "k": k, "r": r},
        "xi_kernel_microbench": {},
        "full_layer_e2e_bench": {},
        "mamba2_130m_layer_lazy_skip": {},
    }

    # 3A. Pure Xi_t trace + readout phi_t microbenchmark (C++ AVX2 scan vs C++ AVX2 per-step vs PyTorch)
    for ct in bench_cells:
        out["xi_kernel_microbench"][ct] = {}
        for T in horizons:
            g = torch.Generator().manual_seed(8001 + T)
            tensors = {
                "z": torch.randn((T, r), generator=g),
                "q": torch.randn((T, M, k), generator=g),
                "b": torch.randn((T, M, k), generator=g),
                "lam": torch.sigmoid(torch.randn((T, M), generator=g) + 2.0),
                "beta": torch.sigmoid(torch.randn((T, M), generator=g) - 0.5),
                "g": torch.sigmoid(torch.randn((T, M, k), generator=g) + 1.5),
                "w": torch.exp(-math.exp(-0.5) * torch.sigmoid(-(torch.randn((T, M, k), generator=g) + 1.5))),
                "a": torch.sigmoid(torch.randn((T, M, k), generator=g) - 1.0),
                "D_skip": torch.randn((M,), generator=g) * 0.2,
            }
            kr = torch.randn((T, M, k), generator=g)
            tensors["k_hat"] = (kr / (kr.norm(dim=-1, keepdim=True) + 1e-6)).contiguous()
            kp = torch.randn((T, M, k), generator=g)
            tensors["kap"] = (kp / (kp.norm(dim=-1, keepdim=True) + 1e-6)).contiguous()

            Xi_buf = torch.zeros((M, r, k), dtype=torch.float32)

            def run_cpp_scan():
                Xi_buf.zero_()
                if ct == "mamba2_ssd":
                    return scan_mamba2_xi_cpp(Xi_buf, tensors["z"], tensors["lam"], tensors["b"], tensors["q"], tensors["D_skip"])
                if ct == "gla":
                    return scan_gla_xi_cpp(Xi_buf, tensors["z"], tensors["g"], tensors["b"], tensors["q"])
                if ct == "gated_deltanet":
                    return scan_gdn_xi_cpp(Xi_buf, tensors["z"], tensors["lam"], tensors["beta"], tensors["k_hat"], tensors["q"])
                return scan_rwkv7_xi_cpp(Xi_buf, tensors["z"], tensors["w"], tensors["kap"], tensors["a"], tensors["b"], tensors["q"])

            def run_cpp_step_loop():
                Xi_buf.zero_()
                phi_o = torch.empty((M, r), dtype=torch.float32)
                for t in range(T):
                    if ct == "mamba2_ssd":
                        step_mamba2_xi_cpp(Xi_buf, tensors["z"][t], tensors["lam"][t], tensors["b"][t], tensors["q"][t], tensors["D_skip"], phi_o)
                    elif ct == "gla":
                        step_gla_xi_cpp(Xi_buf, tensors["z"][t], tensors["g"][t], tensors["b"][t], tensors["q"][t], phi_o)
                    elif ct == "gated_deltanet":
                        step_gdn_xi_cpp(Xi_buf, tensors["z"][t], tensors["lam"][t], tensors["beta"][t], tensors["k_hat"][t], tensors["q"][t], phi_o)
                    else:
                        step_rwkv7_xi_cpp(Xi_buf, tensors["z"][t], tensors["w"][t], tensors["kap"][t], tensors["a"][t], tensors["b"][t], tensors["q"][t], phi_o)

            def run_py():
                with torch.no_grad():
                    return _pytorch_xi_scan(ct, Xi_buf, tensors)

            reps = 7 if T <= 1024 else 5
            cpp_scan_res = _bench_us_per_step(run_cpp_scan, T, warmup=2, repeats=reps)
            cpp_step_res = _bench_us_per_step(run_cpp_step_loop, T, warmup=1, repeats=3)
            py_res = _bench_us_per_step(run_py, T, warmup=1, repeats=3)

            out["xi_kernel_microbench"][ct][str(T)] = {
                "cpp_avx2_scan": cpp_scan_res,
                "cpp_avx2_step_loop": cpp_step_res,
                "pytorch_xi": py_res,
                "speedup_cpp_scan_vs_pytorch": py_res["median_us_per_step"] / max(cpp_scan_res["median_us_per_step"], 1e-9),
                "speedup_cpp_step_vs_pytorch": py_res["median_us_per_step"] / max(cpp_step_res["median_us_per_step"], 1e-9),
            }

    # 3B. Full Single-Layer End-to-End Dense Streaming Step (loss at every token: H_t + Xi_t + grad A_r)
    #     comparing Online C++ AVX2 Xi_t vs Online PyTorch Xi_t vs TBPTT-16 vs Full BPTT
    for ct in bench_cells:
        out["full_layer_e2e_bench"][ct] = {}
        cell = build_right_action_cell(ct, d_model=D, M=M, P=P, k=k, r=r, init_A_std=0.05, dtype=torch.float32, seed=8100)
        cell.freeze_base_enable_lora_only()

        for T in horizons:
            g = torch.Generator().manual_seed(8200 + T)
            u_seq = torch.randn((1, T, D), generator=g) * 0.5
            tgt = torch.randn((1, T, D), generator=g) * 0.5
            w_chunk = 16

            def run_full_bptt():
                cell.A_r.grad = None
                y_s, _ = cell.forward_parallel(u_seq, state=cell.init_state(1), use_lora=True)
                loss = 0.5 * ((y_s - tgt) ** 2).mean()
                loss.backward()

            def run_tbptt16():
                cell.A_r.grad = None
                st = cell.init_state(1)
                g_acc = torch.zeros_like(cell.A_r)
                for s in range(0, T, w_chunk):
                    e = min(T, s + w_chunk)
                    st = cell.detach_state(st)
                    ys, st = cell.forward_parallel(u_seq[:, s:e], state=st, use_lora=True)
                    loss = 0.5 * ((ys - tgt[:, s:e]) ** 2).mean() * (float(e - s) / float(T))
                    (g_c,) = torch.autograd.grad(loss, [cell.A_r])
                    g_acc.add_(g_c.detach())
                cell.A_r.grad = g_acc

            def run_online_py_xi():
                cell.A_r.grad = None
                st = cell.init_state(1)
                g_acc = torch.zeros_like(cell.A_r)
                for s in range(0, T, w_chunk):
                    e = min(T, s + w_chunk)
                    idx = torch.arange(e - s, dtype=torch.long)
                    _, st, phi_c, prev_b, _, _ = cell.forward_online_scan(
                        u_seq[:, s:e], st, loss_indices=idx, use_lora=True, update_xi=True
                    )
                    y_b, o_b = cell.single_step_spatial(u_seq[0, s:e].detach(), prev_b, use_lora=True)
                    loss = 0.5 * ((y_b - tgt[0, s:e]) ** 2).mean() * (float(e - s) / float(T))
                    (g_o,) = torch.autograd.grad(loss, [o_b])
                    g_acc.add_(torch.einsum("nmp,nmr->mpr", g_o.detach(), phi_c[0]))
                cell.A_r.grad = g_acc

            def run_online_cpp_xi():
                cell.A_r.grad = None
                st = cell.init_state(1)
                Xi_buf = torch.zeros((M, r, k), dtype=torch.float32)
                g_acc = torch.zeros_like(cell.A_r)
                d_skip_c = cell.D_skip.detach().contiguous() if ct == "mamba2_ssd" else None
                for s in range(0, T, w_chunk):
                    e = min(T, s + w_chunk)
                    idx = torch.arange(e - s, dtype=torch.long)
                    with torch.no_grad():
                        _, st, _, prev_b, aux_s, _ = cell.forward_online_scan(
                            u_seq[:, s:e], st, loss_indices=idx, use_lora=True, update_xi=False
                        )
                        z_c = ((u_seq[0, s:e] @ cell.B_r.T) * cell.lora_scale).contiguous()
                        q_c = aux_s["q"][0].contiguous()
                        if ct == "mamba2_ssd":
                            phi_c = scan_mamba2_xi_cpp(Xi_buf, z_c, aux_s["lam"][0].contiguous(), aux_s["b"][0].contiguous(), q_c, d_skip_c)
                        elif ct == "gla":
                            phi_c = scan_gla_xi_cpp(Xi_buf, z_c, aux_s["g"][0].contiguous(), aux_s["b"][0].contiguous(), q_c)
                        elif ct == "gated_deltanet":
                            phi_c = scan_gdn_xi_cpp(Xi_buf, z_c, aux_s["lam"][0].contiguous(), aux_s["beta"][0].contiguous(), aux_s["k_hat"][0].contiguous(), q_c)
                        else:
                            phi_c = scan_rwkv7_xi_cpp(Xi_buf, z_c, aux_s["w"][0].contiguous(), aux_s["kap_hat"][0].contiguous(), aux_s["a"][0].contiguous(), aux_s["b"][0].contiguous(), q_c)
                    y_b, o_b = cell.single_step_spatial(u_seq[0, s:e].detach(), prev_b, use_lora=True)
                    loss = 0.5 * ((y_b - tgt[0, s:e]) ** 2).mean() * (float(e - s) / float(T))
                    (g_o,) = torch.autograd.grad(loss, [o_b])
                    g_acc.add_(torch.einsum("nmp,nmr->mpr", g_o.detach(), phi_c))
                cell.A_r.grad = g_acc

            reps = 5 if T <= 1024 else 3
            res_cpp = _bench_us_per_step(run_online_cpp_xi, T, warmup=2, repeats=reps)
            res_py = _bench_us_per_step(run_online_py_xi, T, warmup=2, repeats=reps)
            res_tb16 = _bench_us_per_step(run_tbptt16, T, warmup=2, repeats=reps)
            res_bptt = _bench_us_per_step(run_full_bptt, T, warmup=2, repeats=reps)

            out["full_layer_e2e_bench"][ct][str(T)] = {
                "online_cpp_avx2_xi": res_cpp,
                "online_pytorch_xi": res_py,
                "tbptt_16": res_tb16,
                "full_bptt": res_bptt,
                "speedup_cpp_vs_full_bptt": res_bptt["median_us_per_step"] / max(res_cpp["median_us_per_step"], 1e-9),
                "speedup_cpp_vs_tbptt16": res_tb16["median_us_per_step"] / max(res_cpp["median_us_per_step"], 1e-9),
                "speedup_cpp_vs_py_xi": res_py["median_us_per_step"] / max(res_cpp["median_us_per_step"], 1e-9),
            }

    # 3C. Mamba-2-130M Single-Layer Lazy Event Skipping (M=24, k=128, r=8, T=4096)
    T_lz, M_lz, k_lz, r_lz = 4096, 24, 128, 8
    g_lz = torch.Generator().manual_seed(8500)
    log_a_idle = -torch.linspace(0.005, 0.05, M_lz)
    a_idle = torch.exp(log_a_idle)
    D_skip_lz = torch.randn((M_lz,), generator=g_lz) * 0.2
    q_full = torch.randn((T_lz, M_lz, k_lz), generator=g_lz) * 0.3

    lazy_results = {"config": {"T": T_lz, "M": M_lz, "k": k_lz, "r": r_lz}, "active_fractions": {}}
    # Dense baseline timing (100% active)
    z_100 = torch.randn((T_lz, r_lz), generator=g_lz) * 0.4
    lam_100 = torch.sigmoid(torch.randn((T_lz, M_lz), generator=g_lz) + 2.0)
    b_100 = torch.randn((T_lz, M_lz, k_lz), generator=g_lz) * 0.25
    Xi_lz = torch.zeros((M_lz, r_lz, k_lz), dtype=torch.float32)

    def run_dense_100():
        Xi_lz.zero_()
        return scan_mamba2_xi_cpp(Xi_lz, z_100, lam_100, b_100, q_full, D_skip_lz)

    dense_bench = _bench_us_per_step(run_dense_100, T_lz, warmup=2, repeats=7)
    lazy_results["dense_cpp_baseline"] = dense_bench

    for frac in (0.05, 0.10, 0.25, 0.50, 1.00):
        n_act = max(1, int(round(T_lz * frac)))
        steps = torch.linspace(0, T_lz - 1, n_act).round().to(torch.int32).unique()
        n_act = int(steps.numel())

        z_f = torch.zeros((T_lz, r_lz), dtype=torch.float32)
        lam_f = a_idle.unsqueeze(0).expand(T_lz, M_lz).clone()
        b_f = torch.zeros((T_lz, M_lz, k_lz), dtype=torch.float32)

        z_a = z_100[steps.long()].contiguous()
        lam_a = lam_100[steps.long()].contiguous()
        b_a = b_100[steps.long()].contiguous()
        q_a = q_full[steps.long()].contiguous()

        z_f[steps.long()] = z_a
        lam_f[steps.long()] = lam_a
        b_f[steps.long()] = b_a

        # Verify exactness vs dense
        Xi_d = torch.zeros((M_lz, r_lz, k_lz), dtype=torch.float32)
        phi_d = scan_mamba2_xi_cpp(Xi_d, z_f, lam_f, b_f, q_full, D_skip_lz)
        Xi_l = torch.zeros((M_lz, r_lz, k_lz), dtype=torch.float32)
        phi_l = scan_mamba2_xi_lazy_cpp(T_lz, Xi_l, z_a, lam_a, b_a, q_a, log_a_idle, steps, D_skip_lz)
        rel_phi, _ = rel_err_and_cos(phi_l, phi_d[steps.long()])
        rel_xi, _ = rel_err_and_cos(Xi_l, Xi_d)

        def run_lazy():
            Xi_l.zero_()
            return scan_mamba2_xi_lazy_cpp(T_lz, Xi_l, z_a, lam_a, b_a, q_a, log_a_idle, steps, D_skip_lz)

        lz_bench = _bench_us_per_step(run_lazy, T_lz, warmup=2, repeats=7)
        lazy_results["active_fractions"][f"{int(round(frac * 100))}%"] = {
            "n_active": n_act,
            "rel_err_phi": rel_phi,
            "rel_err_final_xi": rel_xi,
            "lazy_cpp": lz_bench,
            "speedup_vs_dense_cpp": dense_bench["median_us_per_step"] / max(lz_bench["median_us_per_step"], 1e-9),
        }

    out["mamba2_130m_layer_lazy_skip"] = lazy_results
    return out


# ---------------------------------------------------------------------------
# Part 4: Analytic AND Live tracemalloc + PyTorch + RSS Measured RAM Footprints
# ---------------------------------------------------------------------------
LLM_MODELS = [
    {"name": "Mamba-2-130M", "L": 24, "d_model": 768, "M": 24, "P": 64, "k": 128, "d_ff": 0},
    {"name": "Gated-DeltaNet-340M", "L": 24, "d_model": 1024, "M": 6, "P": 256, "k": 128, "d_ff": 2688},
    {"name": "Mamba-2-2.7B", "L": 64, "d_model": 2560, "M": 80, "P": 64, "k": 128, "d_ff": 0},
    {"name": "RWKV-7-7B", "L": 32, "d_model": 4096, "M": 64, "P": 64, "k": 64, "d_ff": 16384},
]


def run_ram_footprints_suite() -> Dict[str, Any]:
    print("[Part 4] Computing analytic + live-allocated (tracemalloc + tensor storage + RSS) RAM footprints...")
    rank = 8
    chunk_c = 64
    seq_lens = [4096, 32768, 131072]

    out: Dict[str, Any] = {
        "rank": rank,
        "chunk_size_for_chunked_bptt": chunk_c,
        "seq_lens": seq_lens,
        "llm_models": {},
        "live_runtime_scaling_measurement": {},
    }

    # 4A. Exact analytic + live tensor/tracemalloc allocation of ALL 4 full-scale LLM online states!
    for m in LLM_MODELS:
        L, D, M, P, k, d_ff = m["L"], m["d_model"], m["M"], m["P"], m["k"], m["d_ff"]
        name = m["name"]
        out["llm_models"][name] = {"config": m, "dtypes": {}}

        for dt_name, bpe, torch_dt, np_dt in [
            ("fp16", 2, torch.float16, np.float16),
            ("fp32", 4, torch.float32, np.float32),
        ]:
            H_bytes = L * M * P * k * bpe
            Xi_bytes = L * M * rank * k * bpe
            Ar_elems = L * (M * P) * rank
            Br_elems = L * rank * D
            lora_opt_bytes = Ar_elems * (bpe + bpe + 8) + Br_elems * bpe
            total_online_bytes = Xi_bytes + lora_opt_bytes

            # Live allocation verification:
            # (1) Python tracemalloc on numpy arrays (numpy routes through C/Python allocator tracked cleanly)
            gc.collect()
            tracemalloc.start()
            xi_np = [np.zeros((M, rank, k), dtype=np_dt) for _ in range(L)]
            ar_np = [np.zeros((M, P, rank), dtype=np_dt) for _ in range(L)]
            gr_np = [np.zeros((M, P, rank), dtype=np_dt) for _ in range(L)]
            m1_np = [np.zeros((M, P, rank), dtype=np.float32) for _ in range(L)]
            m2_np = [np.zeros((M, P, rank), dtype=np.float32) for _ in range(L)]
            br_np = [np.zeros((rank, D), dtype=np_dt) for _ in range(L)]
            tm_cur, tm_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            xi_np_nbytes = sum(a.nbytes for a in xi_np)
            tot_np_nbytes = xi_np_nbytes + sum(a.nbytes for a in ar_np + gr_np + m1_np + m2_np + br_np)
            del xi_np, ar_np, gr_np, m1_np, m2_np, br_np
            gc.collect()

            # (2) Live PyTorch untyped_storage().nbytes() + Windows RSS delta (ones touches pages!)
            ws0, priv0 = get_process_memory_bytes()
            xi_pt = [torch.ones((1, M, rank, k), dtype=torch_dt) for _ in range(L)]
            ar_pt = [torch.ones((M, P, rank), dtype=torch_dt) for _ in range(L)]
            gr_pt = [torch.ones((M, P, rank), dtype=torch_dt) for _ in range(L)]
            m1_pt = [torch.ones((M, P, rank), dtype=torch.float32) for _ in range(L)]
            m2_pt = [torch.ones((M, P, rank), dtype=torch.float32) for _ in range(L)]
            br_pt = [torch.ones((rank, D), dtype=torch_dt) for _ in range(L)]
            ws1, priv1 = get_process_memory_bytes()
            pt_xi_storage = sum(t.untyped_storage().nbytes() for t in xi_pt)
            pt_tot_storage = pt_xi_storage + sum(t.untyped_storage().nbytes() for t in ar_pt + gr_pt + m1_pt + m2_pt + br_pt)
            del xi_pt, ar_pt, gr_pt, m1_pt, m2_pt, br_pt
            gc.collect()

            bptt_dict = {}
            for T in seq_lens:
                tok_elems_full = D + 2 * M * k + 2 * M * P + 2 * M + (2 * d_ff)
                chunk_state_elems = (T // chunk_c) * M * P * k
                bptt_full = L * (T * tok_elems_full + chunk_state_elems) * bpe
                tok_elems_mixer = D + 2 * M * k + M * P + 2 * M
                bptt_mixer = L * (T * tok_elems_mixer + chunk_state_elems) * bpe
                bptt_naive = T * L * M * P * k * bpe
                bptt_dict[str(T)] = {
                    "bptt_chunk64_fullblock_bytes": bptt_full,
                    "bptt_chunk64_mixeronly_bytes": bptt_mixer,
                    "bptt_naive_state_bytes": bptt_naive,
                    "ratio_fullblock_over_xi": bptt_full / Xi_bytes,
                    "ratio_mixeronly_over_xi": bptt_mixer / Xi_bytes,
                    "ratio_fullblock_over_total_online": bptt_full / total_online_bytes,
                }

            out["llm_models"][name]["dtypes"][dt_name] = {
                "analytic": {
                    "H_state_bytes": H_bytes,
                    "Xi_trace_bytes": Xi_bytes,
                    "Xi_trace_MiB": Xi_bytes / (1024 ** 2),
                    "lora_params_and_adam_bytes": lora_opt_bytes,
                    "total_online_overhead_bytes": total_online_bytes,
                    "total_online_overhead_MiB": total_online_bytes / (1024 ** 2),
                },
                "measured": {
                    "tracemalloc_peak_bytes": int(tm_peak),
                    "tracemalloc_current_bytes": int(tm_cur),
                    "numpy_xi_nbytes": int(xi_np_nbytes),
                    "numpy_total_online_nbytes": int(tot_np_nbytes),
                    "pytorch_xi_storage_bytes": int(pt_xi_storage),
                    "pytorch_total_online_storage_bytes": int(pt_tot_storage),
                    "windows_rss_delta_bytes": max(0, int(ws1 - ws0)),
                    "windows_private_delta_bytes": max(0, int(priv1 - priv0)),
                    "exact_match_analytic_vs_measured": bool(
                        pt_xi_storage == Xi_bytes and pt_tot_storage == total_online_bytes
                    ),
                },
                "bptt": bptt_dict,
            }

    # 4B. Live streaming runtime RAM scaling across T in {256, 1024, 4096} (2-layer GDN LM, D=128, M=4, P=32, k=32, r=8)
    lm = RightActionLM(
        "gated_deltanet", vocab_size=64, n_layers=2, d_model=128, M=4, P=32, k=32, r=8,
        use_mlp=True, dtype=torch.float32, seed=9001,
    )
    lm.freeze_base_enable_lora_only()

    # Warmup once so lazy caches/allocators settle before measuring T-scaling
    w_x = torch.randint(0, 64, (1, 16))
    w_y = torch.randint(0, 64, (1, 16))
    lm.step_online(w_x[:, 0], lm.init_states(1), target_t=w_y[:, 0], mode="0hop")
    del w_x, w_y
    gc.collect()

    scaling = {}
    for T in (256, 1024, 4096):
        g = torch.Generator().manual_seed(9100 + T)
        x = torch.randint(0, 64, (1, T), generator=g)
        y = torch.randint(0, 64, (1, T), generator=g)
        mask = torch.ones((1, T), dtype=torch.bool)
        scaling[str(T)] = {}

        for mode_label, run_mode in [("online_step_0hop", "step_0hop"), ("tbptt_16", "tbptt"), ("full_bptt", "full_bptt")]:
            gc.collect()
            tracemalloc.start()
            ws0, priv0 = get_process_memory_bytes()
            peak_ws, peak_priv = ws0, priv0

            if run_mode == "step_0hop":
                for p in lm.lora_parameters():
                    p.grad = None
                st = lm.init_states(1)
                for t in range(T):
                    _, _, st = lm.step_online(x[:, t], st, target_t=y[:, t], mode="0hop", loss_scale=1.0 / float(T))
                    if (t + 1) % 256 == 0:
                        ws_now, priv_now = get_process_memory_bytes()
                        peak_ws = max(peak_ws, ws_now)
                        peak_priv = max(peak_priv, priv_now)
            elif run_mode == "tbptt":
                lm.online_chunk_grad(x, y, mask, lm.init_states(1), mode="tbptt", tbptt_window=16, right_aligned=True)
                ws_now, priv_now = get_process_memory_bytes()
                peak_ws = max(peak_ws, ws_now)
                peak_priv = max(peak_priv, priv_now)
            else:
                for p in lm.lora_parameters():
                    p.grad = None
                logits, _ = lm.forward_parallel(x, states=lm.init_states(1), use_lora=True)
                ws_now, priv_now = get_process_memory_bytes()
                peak_ws = max(peak_ws, ws_now)
                peak_priv = max(peak_priv, priv_now)
                loss = F.cross_entropy(logits[mask], y[mask])
                loss.backward()
                ws_now, priv_now = get_process_memory_bytes()
                peak_ws = max(peak_ws, ws_now)
                peak_priv = max(peak_priv, priv_now)
                del logits, loss

            tm_cur, tm_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            gc.collect()
            scaling[str(T)][mode_label] = {
                "tracemalloc_peak_bytes": int(tm_peak),
                "windows_rss_peak_delta_bytes": max(0, int(peak_ws - ws0)),
                "windows_private_peak_delta_bytes": max(0, int(peak_priv - priv0)),
            }

    out["live_runtime_scaling_measurement"] = {
        "model": "RightActionLM(gated_deltanet, L=2, d_model=128, M=4, P=32, k=32, r=8, fp32)",
        "horizons": scaling,
    }
    return out


def main():
    t_start = time.perf_counter()
    print("=== Suite V7-1: Exactness, Stacked Cosines, AVX2 CPU Speed & RAM Footprints ===")
    sha_lock = verify_sha256_lock()
    print(f"[Lock] Verified SHA-256 lock: {sha_lock['protocol_id']} ({len(sha_lock['files'])} files matched)")

    single_agg, stacked_agg = run_exactness_and_stacked_suite()
    speed_res = run_cpu_speed_benchmarks()
    ram_res = run_ram_footprints_suite()

    total_elapsed = time.perf_counter() - t_start
    result = {
        "suite": "V7-1",
        "sha256_lock": sha_lock,
        "part1_single_layer_exactness": single_agg,
        "part2_stacked_nonlinear_cosines": stacked_agg,
        "part3_batch1_cpu_speed": speed_res,
        "part4_ram_footprints": ram_res,
        "total_elapsed_s": total_elapsed,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    # Print crisp summary tables
    print("\n--- PART 1: 5-Cell Exactness (10 seeds: 51001..51010) ---")
    print(f"{'Cell':16s} | {'T':4s} | {'fp64 Dense':10s} | {'fp64 Final':10s} | {'fp32 Dense':10s} | {'fp32 Final':10s} | {'d=0 Cos (D/F)':15s}")
    print("-" * 92)
    for ct in ALL_CELL_TYPES:
        for T_str in ("200", "1000", "4000"):
            c = single_agg["cells"][ct][T_str]
            print(
                f"{ct:16s} | {T_str:>4s} | "
                f"{c['fp64']['dense']['max_rel_err_xi']:10.2e} | "
                f"{c['fp64']['final']['max_rel_err_xi']:10.2e} | "
                f"{c['fp32']['dense']['max_rel_err_xi']:10.2e} | "
                f"{c['fp32']['final']['max_rel_err_xi']:10.2e} | "
                f"{c['fp64']['dense']['cos_d0']['mean']:+6.3f} / {c['fp64']['final']['cos_d0']['mean']:+6.3f}"
            )

    print("\n--- PART 2: 2L & 4L Stacked Nonlinear LLM Block Cosines (10 seeds, fp64, T=200) ---")
    print(f"{'Cell':16s} | {'2L L2 MaxRel':12s} | {'2L L1 d0/0h/1h':22s} | {'4L L4 MaxRel':12s} | {'4L L1..L3 0h vs d0'}")
    print("-" * 100)
    for ct in ALL_CELL_TYPES:
        s2 = stacked_agg["cells"][ct]["2L_nonlinear_llm"]
        s4 = stacked_agg["cells"][ct]["4L_nonlinear_llm"]
        l1_2 = s2["layers"][0]
        l13_str = ", ".join(
            f"L{l['layer']}:{l['0hop_cos']['mean']:.3f}({l['d0_cos']['mean']:.3f})" for l in s4["layers"][:3]
        )
        print(
            f"{ct:16s} | {s2['top_layer_max_rel_err']:12.2e} | "
            f"{l1_2['d0_cos']['mean']:+.3f}/{l1_2['0hop_cos']['mean']:+.3f}/{l1_2['1hop_cos']['mean']:+.3f} | "
            f"{s4['top_layer_max_rel_err']:12.2e} | {l13_str}"
        )

    print("\n--- PART 3: Batch-1 CPU Speed (us/step at T=1024, D=256, M=8, P=32, k=64, r=8) ---")
    print(f"{'Cell':16s} | {'C++ Xi':9s} | {'Py Xi':9s} | {'Xi Speedup':10s} | {'E2E C++':9s} | {'TBPTT-16':9s} | {'Full BPTT':9s} | {'vs BPTT':8s}")
    print("-" * 96)
    for ct in ("mamba2_ssd", "gla", "gated_deltanet", "rwkv7_goose"):
        mk = speed_res["xi_kernel_microbench"][ct]["1024"]
        e2 = speed_res["full_layer_e2e_bench"][ct]["1024"]
        print(
            f"{ct:16s} | {mk['cpp_avx2_scan']['median_us_per_step']:7.2f}us | "
            f"{mk['pytorch_xi']['median_us_per_step']:7.2f}us | "
            f"{mk['speedup_cpp_scan_vs_pytorch']:8.2f}x | "
            f"{e2['online_cpp_avx2_xi']['median_us_per_step']:7.1f}us | "
            f"{e2['tbptt_16']['median_us_per_step']:7.1f}us | "
            f"{e2['full_bptt']['median_us_per_step']:7.1f}us | "
            f"{e2['speedup_cpp_vs_full_bptt']:6.2f}x"
        )

    print("\n--- PART 3C: Mamba-2-130M Layer Lazy Event Skipping (T=4096, M=24, k=128, r=8) ---")
    lz = speed_res["mamba2_130m_layer_lazy_skip"]
    print(f"Dense C++ baseline: {lz['dense_cpp_baseline']['median_us_per_step']:.2f} us/step")
    for k_f, v in lz["active_fractions"].items():
        print(
            f"  Active {k_f:>4s}: {v['lazy_cpp']['median_us_per_step']:6.2f} us/step "
            f"({v['speedup_vs_dense_cpp']:5.2f}x speedup, rel_phi={v['rel_err_phi']:.2e}, rel_xi={v['rel_err_final_xi']:.2e})"
        )

    print("\n--- PART 4: LLM RAM Footprints (fp16 / fp32, r=8) ---")
    for name, info in ram_res["llm_models"].items():
        d16 = info["dtypes"]["fp16"]
        d32 = info["dtypes"]["fp32"]
        print(
            f"  {name:20s}: Xi={d16['analytic']['Xi_trace_MiB']:.2f}/{d32['analytic']['Xi_trace_MiB']:.2f} MiB "
            f"(Total={d16['analytic']['total_online_overhead_MiB']:.2f}/{d32['analytic']['total_online_overhead_MiB']:.2f} MiB, "
            f"128k Ratio={d16['bptt']['131072']['ratio_fullblock_over_xi']:.0f}x, "
            f"ExactMeasured={d16['measured']['exact_match_analytic_vs_measured'] and d32['measured']['exact_match_analytic_vs_measured']})"
        )

    print(f"\nSaved {OUT_PATH} in {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()

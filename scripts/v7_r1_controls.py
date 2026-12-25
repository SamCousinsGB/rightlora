"""
Round 1 Scientific Controls for Paper V7 (CJ-2):
  Control 1: CodeLM-Shift Block-BPTT Extended LR Sweep & Cross-Block Xi_t Carryover Isolation
  Control 2: Non-Degenerate Log-Stabilized mLSTM Exactness Verification (Beck et al. 2024 Eq. 77)

Strictly zero-leakage (all LR tuning on DEV_SEEDS=[35001, 35002], all held-out evaluation on
TEST_SEEDS=51001..51010, n=10). Does NOT modify frozen src/rightlora/ or any frozen Suite 1/2/3 JSONs.

Output:
  results/v7_r1_controls.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import rightlora
from rightlora import rel_err_and_cos, rms_norm
import v7_suite2_streaming_benchmarks as s2

RESULTS_PATH = REPO_ROOT / "results" / "v7_r1_controls.json"
SUITE2_RESULTS_PATH = REPO_ROOT / "results" / "v7_suite2_streaming_benchmarks.json"

# Prefer exact Suite 2 checkpoint cache if present; otherwise deterministic local scratch cache
# (bit-for-bit verified against results/v7_suite2_streaming_benchmarks.json pretrain_test_summary).
SUITE2_CKPT_DIR = REPO_ROOT / "data" / "v7_cache" / "suite2_ckpts"
LOCAL_CKPT_DIR = REPO_ROOT / "data" / "v7_cache" / "r1_controls_ckpts"

DEV_SEEDS: List[int] = [35001, 35002]
TEST_SEEDS: List[int] = list(range(51001, 51011))
CODELM_ARCHS: List[str] = ["gated_deltanet", "mamba2_ssd", "rwkv7_goose"]

# Extended LR grids on DEV_SEEDS only:
# - Block-BPTT: requested [0.05, 0.1, 0.25, 0.5, 1.0] plus Suite 2 baseline 0.15
BLOCK_BPTT_LR_GRID: List[float] = [0.05, 0.1, 0.15, 0.25, 0.5, 1.0]
# - Block-reset Xi_t: requested [0.01, 0.03, 0.1, 0.25] plus matched 0.15 and upper check 0.5
BLOCK_RESET_LR_GRID: List[float] = [0.01, 0.03, 0.1, 0.15, 0.25, 0.5]
BLOCK_RESET_REQ_GRID: List[float] = [0.01, 0.03, 0.1, 0.25]
# - Also check unconstrained persistent ra_lora_0hop on dev to verify whether 0.15 was boundary-clipped
PERSISTENT_RA0_LR_GRID: List[float] = [0.05, 0.1, 0.15, 0.25, 0.5, 1.0]

MLSTM_HORIZONS: List[int] = [64, 512, 4000]


def _resolve_ckpt_dir() -> Path:
    if SUITE2_CKPT_DIR.exists():
        return SUITE2_CKPT_DIR
    LOCAL_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    return LOCAL_CKPT_DIR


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


# ==============================================================================
# CONTROL 1: CodeLM-Shift Extended Block-BPTT LR Sweep & Xi_t Block-Reset
# ==============================================================================
def _pretrain_codelm_worker(arch: str, seed: int, ckpt_dir_str: str) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    s2.CKPT_DIR = Path(ckpt_dir_str)
    return s2.pretrain_worker("codelm", arch, seed, s2.DEFAULT_LAYERS)


def run_codelm_control_worker(
    arch: str,
    arm: str,
    seed: int,
    lr: float,
    ckpt_dir_str: str,
    n_blocks: int = s2.CODELM_BLOCKS,
    opt_name: str = "adam",
    tag: str = "ctrl1",
) -> Dict[str, Any]:
    """
    Runs CodeLM-Shift streaming evaluation using exact Suite 2 functions/checkpoints.
    Supports:
      - 'ra_lora_0hop': persistent H_t AND persistent Xi_t across blocks (Suite 2 arm)
      - 'ra_lora_0hop_block_reset': persistent H_t across blocks, Xi_t reset to 0 at each block boundary
      - 'full_bptt_lora': persistent H_t across blocks, autograd detached at each block boundary (Block-BPTT)
      - 'frozen': frozen pretrained base
    Records exact grad-norm clipping statistics alongside all Suite 2 metrics.
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    s2.CKPT_DIR = Path(ckpt_dir_str)
    ckpt_path = s2._ckpt_path("codelm", arch, seed, s2.DEFAULT_LAYERS)
    model = s2.load_pretrained_for_online(
        arch,
        s2.V_CODE,
        s2.V_CODE,
        input_mode="token",
        ckpt_path=ckpt_path,
        n_layers=s2.DEFAULT_LAYERS,
        r=s2.DEFAULT_RANK,
        freeze_B=True,
        seed=seed,
    )
    opt = s2.build_optimizer(model.lora_parameters(), opt_name, lr) if arm != "frozen" else None
    sg = torch.Generator().manual_seed(seed * 3037 + 91)
    st = model.init_states(1)

    dispatch_arm = "ra_lora_0hop" if arm == "ra_lora_0hop_block_reset" else arm

    bpt_all: List[float] = []
    bpt_tail: List[float] = []
    ret_acc_tail: List[float] = []
    ret_bpt_tail: List[float] = []
    body_bpt_tail: List[float] = []
    pre_clip_norms: List[float] = []
    clipped_steps = 0

    for blk in range(n_blocks):
        blen = int(torch.randint(64, 97, (1,), generator=sg).item())
        xs, ys, rm, bm = s2.sample_codelm_batch(1, blen, sg, shifted=True)
        all_mask = torch.ones_like(rm)

        if arm == "ra_lora_0hop_block_reset":
            # Reset ONLY Xi_t traces to zero at each block boundary; keep H_t carryover identical
            for layer_st in st["layers"]:
                layer_st["Xi"] = torch.zeros_like(layer_st["Xi"])

        logits, lval, st = s2.dispatch_online_grad(
            model, xs, ys, all_mask, st, dispatch_arm, sparse_tail_only=False
        )
        bpt = lval / math.log(2)
        bpt_all.append(bpt)
        if blk >= n_blocks - 100:
            bpt_tail.append(bpt)
            ret_acc_tail.append(float((logits[rm].argmax(-1) == ys[rm]).float().mean().item()) * 100.0)
            ret_bpt_tail.append(float(F.cross_entropy(logits[rm], ys[rm]).item()) / math.log(2))
            body_bpt_tail.append(float(F.cross_entropy(logits[bm], ys[bm]).item()) / math.log(2))

        if arm != "frozen":
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.lora_parameters(), 2.0).item())
            pre_clip_norms.append(gnorm)
            if gnorm > 2.0:
                clipped_steps += 1
            assert opt is not None
            opt.step()
            opt.zero_grad(set_to_none=True)

    q = n_blocks // 4
    return {
        "tag": tag,
        "arch": arch,
        "arm": arm,
        "seed": seed,
        "lr": float(lr),
        "full_bpt": float(np.mean(bpt_all)),
        "q1_bpt": float(np.mean(bpt_all[:q])),
        "q2_bpt": float(np.mean(bpt_all[q : 2 * q])),
        "q3_bpt": float(np.mean(bpt_all[2 * q : 3 * q])),
        "q4_bpt": float(np.mean(bpt_all[3 * q :])),
        "tail100_bpt": float(np.mean(bpt_tail)),
        "tail100_ret_acc": float(np.mean(ret_acc_tail)),
        "tail100_ret_bpt": float(np.mean(ret_bpt_tail)),
        "tail100_body_bpt": float(np.mean(body_bpt_tail)),
        "clip_frac": float(clipped_steps) / float(max(1, n_blocks)) if arm != "frozen" else 0.0,
        "mean_pre_clip_grad_norm": float(np.mean(pre_clip_norms)) if pre_clip_norms else 0.0,
        "median_pre_clip_grad_norm": float(np.median(pre_clip_norms)) if pre_clip_norms else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _run_pool(fn, jobs: List[Tuple], max_workers: int, label: str) -> List[Dict[str, Any]]:
    if not jobs:
        return []
    t0 = time.perf_counter()
    workers = max(1, min(max_workers, len(jobs)))
    results: List[Optional[Dict[str, Any]]] = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut_to_idx = {ex.submit(fn, *job): i for i, job in enumerate(jobs)}
        done = 0
        for fut in as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            results[idx] = fut.result()
            done += 1
            if done == len(jobs) or done % max(1, len(jobs) // 4) == 0:
                print(f"  [{label}] {done}/{len(jobs)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    return [r for r in results if r is not None]


def run_control1_codelm(max_workers: int) -> Dict[str, Any]:
    t_c1 = time.perf_counter()
    ckpt_dir = _resolve_ckpt_dir()
    ckpt_dir_str = str(ckpt_dir)
    used_existing_suite2_cache = ckpt_dir == SUITE2_CKPT_DIR
    print(f"=== Control 1: CodeLM Extended LR Sweep & Xi_t Carryover Isolation (ckpt_dir={ckpt_dir}) ===", flush=True)

    # 1. Ensure all 36 CodeLM checkpoints (3 archs x 12 seeds) exist and match Suite 2 bit-for-bit
    all_seeds = DEV_SEEDS + TEST_SEEDS
    pre_jobs = [(arch, seed, ckpt_dir_str) for arch in CODELM_ARCHS for seed in all_seeds]
    pre_rows = _run_pool(_pretrain_codelm_worker, pre_jobs, max_workers, "c1_pretrain")

    suite2 = json.loads(SUITE2_RESULTS_PATH.read_text(encoding="utf-8"))
    max_ckpt_diff = 0.0
    for r in pre_rows:
        if r["seed"] in TEST_SEEDS:
            saved_pre = suite2["pretrain_test_summary"][f"codelm_{r['arch']}_L2"]
            for mk in ("base_ret_acc", "base_bpt_all", "base_bpt_body"):
                ref = float(saved_pre[mk]["per_seed"][str(r["seed"])])
                got = float(r["base_metrics"][mk])
                max_ckpt_diff = max(max_ckpt_diff, abs(ref - got))
    if max_ckpt_diff > 1e-10:
        raise RuntimeError(f"CodeLM checkpoint parity check FAILED: max_diff={max_ckpt_diff}")
    print(f"  [PARITY PASS] All 30 test CodeLM checkpoints match Suite 2 JSON (max_abs_diff={max_ckpt_diff:.3e})", flush=True)

    # 2. Dev LR sweeps on DEV_SEEDS = [35001, 35002] ONLY (zero leakage)
    dev_jobs: List[Tuple] = []
    for arch in CODELM_ARCHS:
        for lr in BLOCK_BPTT_LR_GRID:
            for s in DEV_SEEDS:
                dev_jobs.append((arch, "full_bptt_lora", s, lr, ckpt_dir_str, s2.CODELM_BLOCKS, "adam", "dev_block_bptt"))
        for lr in BLOCK_RESET_LR_GRID:
            for s in DEV_SEEDS:
                dev_jobs.append((arch, "ra_lora_0hop_block_reset", s, lr, ckpt_dir_str, s2.CODELM_BLOCKS, "adam", "dev_block_reset"))
        for lr in PERSISTENT_RA0_LR_GRID:
            for s in DEV_SEEDS:
                dev_jobs.append((arch, "ra_lora_0hop", s, lr, ckpt_dir_str, s2.CODELM_BLOCKS, "adam", "dev_ra0"))

    dev_rows = _run_pool(run_codelm_control_worker, dev_jobs, max_workers, "c1_dev_sweep")

    def summarize_dev_grid(arm: str, arch: str, grid: List[float]) -> Dict[str, Any]:
        sub = [r for r in dev_rows if r["arch"] == arch and r["arm"] == arm and r["lr"] in grid]
        by_lr: Dict[float, List[Dict[str, Any]]] = {}
        for r in sub:
            by_lr.setdefault(r["lr"], []).append(r)
        scores_full = {str(lr): s2._r4(float(np.mean([x["full_bpt"] for x in xs]))) for lr, xs in sorted(by_lr.items())}
        scores_tail = {str(lr): s2._r4(float(np.mean([x["tail100_bpt"] for x in xs]))) for lr, xs in sorted(by_lr.items())}
        scores_ret_acc = {str(lr): s2._r4(float(np.mean([x["tail100_ret_acc"] for x in xs]))) for lr, xs in sorted(by_lr.items())}
        scores_clip = {str(lr): s2._r4(float(np.mean([x["clip_frac"] for x in xs]))) for lr, xs in sorted(by_lr.items())}
        best_lr_full = min(by_lr.keys(), key=lambda lr: float(np.mean([x["full_bpt"] for x in by_lr[lr]])))
        best_lr_tail = min(by_lr.keys(), key=lambda lr: float(np.mean([x["tail100_bpt"] for x in by_lr[lr]])))
        return {
            "grid": grid,
            "dev_full_bpt_by_lr": scores_full,
            "dev_tail100_bpt_by_lr": scores_tail,
            "dev_tail100_ret_acc_by_lr": scores_ret_acc,
            "dev_clip_frac_by_lr": scores_clip,
            "best_lr_by_full_bpt": float(best_lr_full),
            "best_lr_by_tail100_bpt": float(best_lr_tail),
            "best_dev_full_bpt": scores_full[str(best_lr_full)],
            "best_dev_tail100_bpt": scores_tail[str(best_lr_tail)],
            "interior_opt_full_bpt": bool(min(grid) < best_lr_full < max(grid)),
            "interior_opt_tail100_bpt": bool(min(grid) < best_lr_tail < max(grid)),
        }

    dev_summary: Dict[str, Any] = {
        "dev_seeds": DEV_SEEDS,
        "full_bptt_lora": {},
        "ra_lora_0hop_block_reset_req_grid": {},
        "ra_lora_0hop_block_reset_ext_grid": {},
        "ra_lora_0hop_persistent": {},
    }
    for arch in CODELM_ARCHS:
        dev_summary["full_bptt_lora"][arch] = summarize_dev_grid("full_bptt_lora", arch, BLOCK_BPTT_LR_GRID)
        dev_summary["ra_lora_0hop_block_reset_req_grid"][arch] = summarize_dev_grid(
            "ra_lora_0hop_block_reset", arch, BLOCK_RESET_REQ_GRID
        )
        dev_summary["ra_lora_0hop_block_reset_ext_grid"][arch] = summarize_dev_grid(
            "ra_lora_0hop_block_reset", arch, BLOCK_RESET_LR_GRID
        )
        dev_summary["ra_lora_0hop_persistent"][arch] = summarize_dev_grid("ra_lora_0hop", arch, PERSISTENT_RA0_LR_GRID)
        fb_d = dev_summary["full_bptt_lora"][arch]
        br_d = dev_summary["ra_lora_0hop_block_reset_ext_grid"][arch]
        ra_d = dev_summary["ra_lora_0hop_persistent"][arch]
        print(
            f"  [DEV {arch}] Block-BPTT best lr (full/tail)={fb_d['best_lr_by_full_bpt']}/{fb_d['best_lr_by_tail100_bpt']} "
            f"| Block-Reset best lr (full/tail)={br_d['best_lr_by_full_bpt']}/{br_d['best_lr_by_tail100_bpt']} "
            f"| RA0-Persist best lr (full/tail)={ra_d['best_lr_by_full_bpt']}/{ra_d['best_lr_by_tail100_bpt']}",
            flush=True,
        )

    # 3. Build held-out TEST_SEEDS (51001..51010) job set (deduplicated by (arch, arm, lr))
    # Evaluate:
    #   - ra_lora_0hop at Suite 2 LR (0.15) (verifies parity + records clip_frac)
    #   - ra_lora_0hop at unconstrained dev-optimal LR (both full_bpt & tail100_bpt optima if different from 0.15)
    #   - full_bptt_lora at Suite 2 LR (0.15) (verifies parity + records clip_frac)
    #   - full_bptt_lora at unconstrained dev-optimal LR (both full_bpt & tail100_bpt optima if different)
    #   - ra_lora_0hop_block_reset at matched LR (0.15) AND at dev-optimal LRs (req grid & ext grid, full & tail)
    test_configs: Dict[Tuple[str, str, float], str] = {}
    for arch in CODELM_ARCHS:
        # Suite 2 baselines at lr=0.15
        test_configs[(arch, "ra_lora_0hop", 0.15)] = "test_suite2_ra0"
        test_configs[(arch, "full_bptt_lora", 0.15)] = "test_suite2_bptt"
        test_configs[(arch, "ra_lora_0hop_block_reset", 0.15)] = "test_block_reset_matched015"

        # Unconstrained dev-optimal LRs
        for arm_name, key_name in [
            ("full_bptt_lora", "full_bptt_lora"),
            ("ra_lora_0hop_block_reset", "ra_lora_0hop_block_reset_req_grid"),
            ("ra_lora_0hop_block_reset", "ra_lora_0hop_block_reset_ext_grid"),
            ("ra_lora_0hop", "ra_lora_0hop_persistent"),
        ]:
            info = dev_summary[key_name][arch]
            for metric_lr in (info["best_lr_by_full_bpt"], info["best_lr_by_tail100_bpt"]):
                test_configs.setdefault((arch, arm_name, float(metric_lr)), f"test_{key_name}")

    test_jobs: List[Tuple] = []
    # Put slower full_bptt_lora jobs first for optimal load balancing across workers
    sorted_cfgs = sorted(test_configs.items(), key=lambda kv: (0 if kv[0][1] == "full_bptt_lora" else 1, kv[0]))
    for (arch, arm, lr), tag in sorted_cfgs:
        for s in TEST_SEEDS:
            test_jobs.append((arch, arm, s, lr, ckpt_dir_str, s2.CODELM_BLOCKS, "adam", tag))

    test_rows = _run_pool(run_codelm_control_worker, test_jobs, max_workers, "c1_test_eval")

    # Verify exact parity of replayed lr=0.15 arms vs Suite 2 JSON
    max_replay_diff = 0.0
    for arch in CODELM_ARCHS:
        for arm in ("ra_lora_0hop", "full_bptt_lora"):
            ref_arm = suite2["partB_codelm_shift"][arch]["arms"][arm]
            sub = [r for r in test_rows if r["arch"] == arch and r["arm"] == arm and abs(r["lr"] - 0.15) < 1e-12]
            for r in sub:
                for mk in ("full_bpt", "tail100_bpt", "tail100_ret_acc", "tail100_ret_bpt"):
                    ref_v = float(ref_arm[mk]["per_seed"][str(r["seed"])])
                    max_replay_diff = max(max_replay_diff, abs(ref_v - float(r[mk])))
    if max_replay_diff > 1e-10:
        raise RuntimeError(f"CodeLM online replay parity check FAILED: max_diff={max_replay_diff}")
    print(f"  [PARITY PASS] Replayed lr=0.15 ra_lora_0hop & full_bptt_lora match Suite 2 JSON (max_abs_diff={max_replay_diff:.3e})", flush=True)

    # 4. Aggregate held-out test metrics and paired statistics
    def _extract(arch: str, arm: str, lr: float) -> List[Dict[str, Any]]:
        rows = [r for r in test_rows if r["arch"] == arch and r["arm"] == arm and abs(r["lr"] - lr) < 1e-12]
        assert len(rows) == len(TEST_SEEDS), f"Missing rows for {(arch, arm, lr)}: got {len(rows)}"
        return rows

    def _summarize_arm(rows: List[Dict[str, Any]], lr: float, label: str) -> Dict[str, Any]:
        return {
            "label": label,
            "lr": float(lr),
            "full_bpt": s2.summarize_exact(s2._by_seed(rows, "full_bpt"), TEST_SEEDS),
            "tail100_bpt": s2.summarize_exact(s2._by_seed(rows, "tail100_bpt"), TEST_SEEDS),
            "tail100_ret_acc": s2.summarize_exact(s2._by_seed(rows, "tail100_ret_acc"), TEST_SEEDS),
            "tail100_ret_bpt": s2.summarize_exact(s2._by_seed(rows, "tail100_ret_bpt"), TEST_SEEDS),
            "tail100_body_bpt": s2.summarize_exact(s2._by_seed(rows, "tail100_body_bpt"), TEST_SEEDS),
            "quartiles_bpt": {
                f"q{qi}": s2.summarize_exact(s2._by_seed(rows, f"q{qi}_bpt"), TEST_SEEDS) for qi in (1, 2, 3, 4)
            },
            "clip_frac": s2.summarize_exact(s2._by_seed(rows, "clip_frac"), TEST_SEEDS),
            "mean_pre_clip_grad_norm": s2.summarize_exact(s2._by_seed(rows, "mean_pre_clip_grad_norm"), TEST_SEEDS),
        }

    per_arch_summary: Dict[str, Any] = {}
    # Global Holm across 3 archs x 3 primary pairwise comparisons (family_size = 9)
    global_tail_p_t: Dict[str, float] = {}
    global_tail_p_w: Dict[str, float] = {}
    global_full_p_t: Dict[str, float] = {}
    global_full_p_w: Dict[str, float] = {}

    for arch in CODELM_ARCHS:
        # Primary unconstrained LR selection uses dev tail100_bpt (exact Suite 2 protocol)
        # AND we also expose full_bpt-selected LR if it differs!
        fb_lr_tail = dev_summary["full_bptt_lora"][arch]["best_lr_by_tail100_bpt"]
        fb_lr_full = dev_summary["full_bptt_lora"][arch]["best_lr_by_full_bpt"]
        br_lr_req_tail = dev_summary["ra_lora_0hop_block_reset_req_grid"][arch]["best_lr_by_tail100_bpt"]
        br_lr_req_full = dev_summary["ra_lora_0hop_block_reset_req_grid"][arch]["best_lr_by_full_bpt"]
        br_lr_ext_tail = dev_summary["ra_lora_0hop_block_reset_ext_grid"][arch]["best_lr_by_tail100_bpt"]
        br_lr_ext_full = dev_summary["ra_lora_0hop_block_reset_ext_grid"][arch]["best_lr_by_full_bpt"]
        ra0_lr_ext_tail = dev_summary["ra_lora_0hop_persistent"][arch]["best_lr_by_tail100_bpt"]
        ra0_lr_ext_full = dev_summary["ra_lora_0hop_persistent"][arch]["best_lr_by_full_bpt"]

        rows_ra0_s2 = _extract(arch, "ra_lora_0hop", 0.15)
        rows_ra0_opt = _extract(arch, "ra_lora_0hop", ra0_lr_ext_tail)
        rows_bptt_s2 = _extract(arch, "full_bptt_lora", 0.15)
        rows_bptt_opt_tail = _extract(arch, "full_bptt_lora", fb_lr_tail)
        rows_bptt_opt_full = _extract(arch, "full_bptt_lora", fb_lr_full)
        rows_br_matched = _extract(arch, "ra_lora_0hop_block_reset", 0.15)
        rows_br_req = _extract(arch, "ra_lora_0hop_block_reset", br_lr_req_tail)
        rows_br_ext = _extract(arch, "ra_lora_0hop_block_reset", br_lr_ext_tail)

        arms_out: Dict[str, Any] = {
            "ra_lora_0hop_suite2_lr015": _summarize_arm(rows_ra0_s2, 0.15, "RightLoRA 0-hop (persistent Xi_t, Suite 2 lr=0.15)"),
            "ra_lora_0hop_unconstrained": _summarize_arm(
                rows_ra0_opt, ra0_lr_ext_tail, f"RightLoRA 0-hop (persistent Xi_t, dev-opt lr={ra0_lr_ext_tail})"
            ),
            "ra_lora_0hop_block_reset_matched015": _summarize_arm(
                rows_br_matched, 0.15, "RightLoRA 0-hop (block-reset Xi_t, matched lr=0.15)"
            ),
            "ra_lora_0hop_block_reset_req_grid": _summarize_arm(
                rows_br_req, br_lr_req_tail, f"RightLoRA 0-hop (block-reset Xi_t, dev-opt on [0.01..0.25] lr={br_lr_req_tail})"
            ),
            "ra_lora_0hop_block_reset_ext_grid": _summarize_arm(
                rows_br_ext, br_lr_ext_tail, f"RightLoRA 0-hop (block-reset Xi_t, dev-opt on [0.01..0.5] lr={br_lr_ext_tail})"
            ),
            "block_bptt_lora_suite2_lr015": _summarize_arm(
                rows_bptt_s2, 0.15, "Block-BPTT-LoRA (Suite 2 lr=0.15)"
            ),
            "block_bptt_lora_unconstrained": _summarize_arm(
                rows_bptt_opt_tail, fb_lr_tail, f"Block-BPTT-LoRA (unconstrained dev-opt tail100 lr={fb_lr_tail})"
            ),
        }
        if abs(fb_lr_full - fb_lr_tail) > 1e-12:
            arms_out["block_bptt_lora_unconstrained_fullbpt_opt"] = _summarize_arm(
                rows_bptt_opt_full, fb_lr_full, f"Block-BPTT-LoRA (unconstrained dev-opt full_bpt lr={fb_lr_full})"
            )
        if abs(ra0_lr_ext_full - ra0_lr_ext_tail) > 1e-12:
            arms_out["ra_lora_0hop_unconstrained_fullbpt_opt"] = _summarize_arm(
                _extract(arch, "ra_lora_0hop", ra0_lr_ext_full),
                ra0_lr_ext_full,
                f"RightLoRA 0-hop (persistent Xi_t, dev-opt full_bpt lr={ra0_lr_ext_full})",
            )
        if abs(br_lr_req_full - br_lr_req_tail) > 1e-12:
            arms_out["ra_lora_0hop_block_reset_req_fullbpt_opt"] = _summarize_arm(
                _extract(arch, "ra_lora_0hop_block_reset", br_lr_req_full),
                br_lr_req_full,
                f"RightLoRA 0-hop (block-reset Xi_t, req grid full_bpt lr={br_lr_req_full})",
            )
        if abs(br_lr_ext_full - br_lr_ext_tail) > 1e-12:
            arms_out["ra_lora_0hop_block_reset_ext_fullbpt_opt"] = _summarize_arm(
                _extract(arch, "ra_lora_0hop_block_reset", br_lr_ext_full),
                br_lr_ext_full,
                f"RightLoRA 0-hop (block-reset Xi_t, ext grid full_bpt lr={br_lr_ext_full})",
            )

        # Paired tests: use Suite 2 ra_lora_0hop (0.15), block-reset (req_grid dev-opt AND matched 0.15 AND ext_grid),
        # unconstrained Block-BPTT (tail100 dev-opt AND full_bpt dev-opt), and unconstrained persistent RightLoRA!
        def _pair_dict(metric: str, higher_is_better: bool) -> Dict[str, Any]:
            m_ra0 = s2._by_seed(rows_ra0_s2, metric)
            m_ra0_opt = s2._by_seed(rows_ra0_opt, metric)
            m_br_req = s2._by_seed(rows_br_req, metric)
            m_br_ext = s2._by_seed(rows_br_ext, metric)
            m_br_015 = s2._by_seed(rows_br_matched, metric)
            m_fb_s2 = s2._by_seed(rows_bptt_s2, metric)
            m_fb_opt = s2._by_seed(rows_bptt_opt_tail, metric)
            m_fb_full = s2._by_seed(rows_bptt_opt_full, metric)

            core_comps = {
                "ra0_persist_vs_ra0_block_reset_req": s2.paired_tests_exact(m_ra0, m_br_req, TEST_SEEDS, higher_is_better),
                "ra0_persist_vs_block_bptt_unconstrained": s2.paired_tests_exact(m_ra0, m_fb_opt, TEST_SEEDS, higher_is_better),
                "ra0_block_reset_req_vs_block_bptt_unconstrained": s2.paired_tests_exact(
                    m_br_req, m_fb_opt, TEST_SEEDS, higher_is_better
                ),
            }
            s2.attach_holm_to_comparisons(core_comps)

            extra_comps = {
                "ra0_persist_lr015_vs_ra0_block_reset_matched_lr015": s2.paired_tests_exact(
                    m_ra0, m_br_015, TEST_SEEDS, higher_is_better
                ),
                "ra0_persist_lr015_vs_ra0_block_reset_ext": s2.paired_tests_exact(
                    m_ra0, m_br_ext, TEST_SEEDS, higher_is_better
                ),
                "ra0_block_reset_ext_vs_block_bptt_unconstrained": s2.paired_tests_exact(
                    m_br_ext, m_fb_opt, TEST_SEEDS, higher_is_better
                ),
                "ra0_unconstrained_vs_block_bptt_unconstrained": s2.paired_tests_exact(
                    m_ra0_opt, m_fb_opt, TEST_SEEDS, higher_is_better
                ),
                "ra0_unconstrained_vs_ra0_block_reset_ext": s2.paired_tests_exact(
                    m_ra0_opt, m_br_ext, TEST_SEEDS, higher_is_better
                ),
                "block_bptt_unconstrained_vs_block_bptt_suite2_lr015": s2.paired_tests_exact(
                    m_fb_opt, m_fb_s2, TEST_SEEDS, higher_is_better
                ),
                "ra0_persist_vs_block_bptt_fullbpt_opt": s2.paired_tests_exact(
                    m_ra0, m_fb_full, TEST_SEEDS, higher_is_better
                ),
            }
            s2.attach_holm_to_comparisons(extra_comps)
            return {"core_3way_holm": core_comps, "additional_paired_holm": extra_comps}

        tail_pairs = _pair_dict("tail100_bpt", higher_is_better=False)
        full_pairs = _pair_dict("full_bpt", higher_is_better=False)
        ret_acc_pairs = _pair_dict("tail100_ret_acc", higher_is_better=True)
        ret_bpt_pairs = _pair_dict("tail100_ret_bpt", higher_is_better=False)

        for cname, cval in tail_pairs["core_3way_holm"].items():
            global_tail_p_t[f"{arch}_{cname}"] = cval["p_paired_t_raw"]
            global_tail_p_w[f"{arch}_{cname}"] = cval["p_wilcoxon_raw"]
        for cname, cval in full_pairs["core_3way_holm"].items():
            global_full_p_t[f"{arch}_{cname}"] = cval["p_paired_t_raw"]
            global_full_p_w[f"{arch}_{cname}"] = cval["p_wilcoxon_raw"]

        per_arch_summary[arch] = {
            "arms": arms_out,
            "paired_tail100_bpt": tail_pairs,
            "paired_full_bpt": full_pairs,
            "paired_tail100_ret_acc": ret_acc_pairs,
            "paired_tail100_ret_bpt": ret_bpt_pairs,
        }

    return {
        "description": (
            "CodeLM-Shift Block-BPTT extended LR sweep (dev-tuned, zero leakage) and cross-block "
            "Xi_t trace carryover isolation (ra_lora_0hop vs ra_lora_0hop_block_reset vs Block-BPTT)."
        ),
        "checkpoint_source": ckpt_dir_str,
        "used_existing_suite2_cache": used_existing_suite2_cache,
        "suite2_checkpoint_parity_max_abs_diff": max_ckpt_diff,
        "suite2_online_lr015_replay_max_abs_diff": max_replay_diff,
        "dev_seeds": DEV_SEEDS,
        "held_out_test_seeds": TEST_SEEDS,
        "dev_lr_sweeps": dev_summary,
        "per_arch_test_results": per_arch_summary,
        "global_9way_holm_tail100_bpt": {
            "family_size": len(global_tail_p_t),
            "p_holm_t": s2.holm_bonferroni(global_tail_p_t),
            "p_holm_wilcoxon": s2.holm_bonferroni(global_tail_p_w),
        },
        "global_9way_holm_full_bpt": {
            "family_size": len(global_full_p_t),
            "p_holm_t": s2.holm_bonferroni(global_full_p_t),
            "p_holm_wilcoxon": s2.holm_bonferroni(global_full_p_w),
        },
        "elapsed_s": round(time.perf_counter() - t_c1, 2),
    }


# ==============================================================================
# CONTROL 2: Non-Degenerate Log-Stabilized mLSTM (Beck et al. 2024 Eq. 77)
# ==============================================================================
class NonDegenerateMLSTMCell(nn.Module):
    """
    Standalone non-degenerate log-stabilized mLSTM cell with:
      1. Bounded negative log-forget gates: log_f_t in [-0.35, -0.02] (f_t in [0.7047, 0.9802] subset [0.70, 0.98])
         so m_t NEVER diverges monotonically and exp(i_t - m_t) NEVER underflows!
      2. Bounded log-input gates: log_i_t in [-2.0, 0.0], guaranteeing exp(i_t - m_t) >= exp(-2.0) ~ 0.1353 >> 1e-6
         at EVERY single step t = 0..T-1!
      3. Exact Beck et al. (2024) Appendix A.3 Eq. (77) & (84) stabilized denominator:
         denom_t = max(|n_t^T q_t|, exp(-m_t))
         which is mathematically invariant to log-domain stabilization (matching unstabilized max(|n_t^T q_t|, 1)).
      4. Right-Action LoRA-FA value adapter: v_t = W_v0 u_t + A_r (B_r u_t), frozen B_r, non-zero A_r init (0.05).
    """

    def __init__(
        self,
        d_model: int = 64,
        M: int = 4,
        P: int = 16,
        k: int = 16,
        r: int = 4,
        init_A_std: float = 0.05,
        use_output_block: bool = True,
        dtype: torch.dtype = torch.float64,
        seed: int = 0,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.M = int(M)
        self.P = int(P)
        self.d_inner = self.M * self.P
        self.k = int(k)
        self.r = int(r)
        self.use_output_block = bool(use_output_block)

        g = torch.Generator().manual_seed(int(seed))

        def randn(shape, scale=None):
            if scale is None:
                scale = 1.0 / math.sqrt(shape[-1])
            return (torch.randn(shape, generator=g, dtype=torch.float64) * scale).to(dtype)

        self.W_v0 = nn.Parameter(randn((self.d_inner, self.d_model)))
        self.W_k = nn.Parameter(randn((self.M * self.k, self.d_model)))
        self.W_q = nn.Parameter(randn((self.M * self.k, self.d_model)))

        # LoRA-FA: frozen B_r, trainable non-zero A_r (std = 0.05)
        self.B_r = nn.Parameter(randn((self.r, self.d_model)), requires_grad=False)
        self.A_r = nn.Parameter(randn((self.M, self.P, self.r), scale=init_A_std), requires_grad=True)

        # Multi-timescale bounded forget gates & input gates
        self.W_f = nn.Parameter(randn((self.M, self.d_model), scale=2.0 / math.sqrt(self.d_model)))
        self.b_f = nn.Parameter(torch.linspace(-1.2, 1.2, self.M, dtype=dtype))
        self.W_i = nn.Parameter(randn((self.M, self.d_model), scale=2.0 / math.sqrt(self.d_model)))
        self.b_i = nn.Parameter(torch.zeros((self.M,), dtype=dtype))

        # Output block: SiLU output gate + RMSNorm + W_o (matches RightActionCell)
        self.W_og = nn.Parameter(randn((self.d_inner, self.d_model)))
        self.b_og = nn.Parameter(torch.ones((self.d_inner,), dtype=dtype))
        self.out_norm_w = nn.Parameter(torch.ones((self.d_inner,), dtype=dtype))
        self.W_o = nn.Parameter(randn((self.d_model, self.d_inner), scale=0.5 / math.sqrt(self.d_inner)))

        self.freeze_base_enable_lora_only()

    def freeze_base_enable_lora_only(self) -> None:
        for name, p in self.named_parameters():
            p.requires_grad_(name == "A_r")

    def init_state(self, batch_size: int = 1, dtype: Optional[torch.dtype] = None) -> Dict[str, torch.Tensor]:
        dt = dtype if dtype is not None else self.W_v0.dtype
        dev = self.W_v0.device
        return {
            "C": torch.zeros((batch_size, self.M, self.P, self.k), dtype=dt, device=dev),
            "Xi": torch.zeros((batch_size, self.M, self.r, self.k), dtype=dt, device=dev),
            "n": torch.zeros((batch_size, self.M, self.k), dtype=dt, device=dev),
            "m": torch.zeros((batch_size, self.M), dtype=dt, device=dev),
        }

    def compute_gates_and_kq(self, u: torch.Tensor) -> Dict[str, torch.Tensor]:
        prefix = u.shape[:-1]
        M, k = self.M, self.k
        k_t = (u @ self.W_k.T).view(*prefix, M, k)
        # Match RightActionCell unnormalized k, q scale (so both branches of Eq. 77 max(|n_t^T q_t|, exp(-m_t)) activate)
        q_t = (u @ self.W_q.T).view(*prefix, M, k)
        # Bounded non-degenerate log gates:
        # log_f in (-0.35, -0.0205) subset [-0.35, -0.02] => f_t = exp(log_f) in (0.7047, 0.9797) subset [0.70, 0.98]
        # log_i in (-2.0, 0.0)                            => i_t = exp(log_i) in (0.1353, 1.0)
        log_f = -0.35 + 0.3295 * torch.sigmoid(u @ self.W_f.T + self.b_f)
        log_i = -2.0 * torch.sigmoid(u @ self.W_i.T + self.b_i)
        return {"k": k_t, "q": q_t, "log_f": log_f, "log_i": log_i}

    def output_projection(self, o_raw: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        prefix = u.shape[:-1]
        o_flat = o_raw.reshape(*prefix, self.d_inner)
        if self.use_output_block:
            og = F.silu(u @ self.W_og.T + self.b_og)
            y_flat = rms_norm(o_flat * og, self.out_norm_w)
            return y_flat @ self.W_o.T
        return o_flat @ self.W_o.T

    def forward_bptt(self, u_seq: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Differentiable log-stabilized mLSTM sequence forward with Beck et al. Eq. (77) denominator."""
        B, T, _ = u_seq.shape
        st = self.init_state(B, dtype=u_seq.dtype)
        C, n_cur, m_cur = st["C"], st["n"], st["m"]

        z_seq = u_seq @ self.B_r.T
        v_seq = (u_seq @ self.W_v0.T).view(B, T, self.M, self.P) + (
            z_seq @ self.A_r.reshape(self.d_inner, self.r).T
        ).view(B, T, self.M, self.P)
        aux = self.compute_gates_and_kq(u_seq)
        log_f_seq, log_i_seq, k_seq, q_seq = aux["log_f"], aux["log_i"], aux["k"], aux["q"]

        o_list: List[torch.Tensor] = []
        min_ip = float("inf")
        min_fp = float("inf")
        max_m = float("-inf")
        min_m = float("inf")
        n_ip_lt_1 = 0
        n_fp_lt_1 = 0
        n_floor_active = 0
        total_hm = 0

        for t in range(T):
            lf = log_f_seq[:, t]
            li = log_i_seq[:, t]
            kt = k_seq[:, t]
            qt = q_seq[:, t]
            vt = v_seq[:, t]

            m_new = torch.maximum(lf + m_cur, li)
            fp = torch.exp(lf + m_cur - m_new)
            ip = torch.exp(li - m_new)

            C = fp[:, :, None, None] * C + (ip.unsqueeze(-1) * vt).unsqueeze(-1) * kt.unsqueeze(-2)
            n_cur = fp.unsqueeze(-1) * n_cur + ip.unsqueeze(-1) * kt
            m_cur = m_new

            nq = (n_cur * qt).sum(dim=-1, keepdim=True)
            floor_val = torch.exp(-m_cur).unsqueeze(-1)
            denom = torch.maximum(nq.abs(), floor_val)
            o_list.append(torch.matmul(C, qt.unsqueeze(-1)).squeeze(-1) / denom)

            with torch.no_grad():
                min_ip = min(min_ip, float(ip.min().item()))
                min_fp = min(min_fp, float(fp.min().item()))
                max_m = max(max_m, float(m_cur.max().item()))
                min_m = min(min_m, float(m_cur.min().item()))
                n_ip_lt_1 += int((ip < 1.0 - 1e-12).sum().item())
                n_fp_lt_1 += int((fp < 1.0 - 1e-12).sum().item())
                n_floor_active += int((floor_val > nq.abs()).sum().item())
                total_hm += int(ip.numel())

        o_seq = torch.stack(o_list, dim=1)
        y_seq = self.output_projection(o_seq, u_seq)

        with torch.no_grad():
            f_seq = torch.exp(log_f_seq)
            diag = {
                "min_log_f": float(log_f_seq.min().item()),
                "max_log_f": float(log_f_seq.max().item()),
                "min_f": float(f_seq.min().item()),
                "max_f": float(f_seq.max().item()),
                "min_log_i": float(log_i_seq.min().item()),
                "max_log_i": float(log_i_seq.max().item()),
                "min_m": min_m,
                "max_m": max_m,
                "min_ip": min_ip,
                "min_fp": min_fp,
                "zero_underflow_ip_gt_1e6": bool(min_ip > 1e-6),
                "frac_ip_lt_1": float(n_ip_lt_1) / float(total_hm),
                "frac_fp_lt_1": float(n_fp_lt_1) / float(total_hm),
                "frac_eq77_exp_neg_m_floor_active": float(n_floor_active) / float(total_hm),
            }
        return y_seq, diag

    def forward_unstabilized_reference(self, u_seq: torch.Tensor) -> torch.Tensor:
        """Unstabilized Beck et al. Eq. (19-21) mLSTM for T=64 exact invariance verification."""
        B, T, _ = u_seq.shape
        dt = u_seq.dtype
        C = torch.zeros((B, self.M, self.P, self.k), dtype=dt, device=u_seq.device)
        n_cur = torch.zeros((B, self.M, self.k), dtype=dt, device=u_seq.device)

        z_seq = u_seq @ self.B_r.T
        v_seq = (u_seq @ self.W_v0.T).view(B, T, self.M, self.P) + (
            z_seq @ self.A_r.reshape(self.d_inner, self.r).T
        ).view(B, T, self.M, self.P)
        aux = self.compute_gates_and_kq(u_seq)
        f_seq = torch.exp(aux["log_f"])
        i_seq = torch.exp(aux["log_i"])
        k_seq, q_seq = aux["k"], aux["q"]

        o_list: List[torch.Tensor] = []
        for t in range(T):
            ft = f_seq[:, t]
            it = i_seq[:, t]
            kt = k_seq[:, t]
            qt = q_seq[:, t]
            vt = v_seq[:, t]
            C = ft[:, :, None, None] * C + (it.unsqueeze(-1) * vt).unsqueeze(-1) * kt.unsqueeze(-2)
            n_cur = ft.unsqueeze(-1) * n_cur + it.unsqueeze(-1) * kt
            nq = (n_cur * qt).sum(dim=-1, keepdim=True)
            denom = torch.maximum(nq.abs(), torch.ones_like(nq))
            o_list.append(torch.matmul(C, qt.unsqueeze(-1)).squeeze(-1) / denom)
        return self.output_projection(torch.stack(o_list, dim=1), u_seq)

    def online_xi_and_d0_grads(
        self, u_seq: torch.Tensor, target: torch.Tensor, loss_mode: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """O(1)-RAM online forward scan updating C, n, m, Xi + single-step spatial backward for Xi and d=0."""
        B, T, _ = u_seq.shape
        assert B == 1
        loss_idx = torch.arange(T, dtype=torch.long) if loss_mode == "dense" else torch.tensor([T - 1], dtype=torch.long)
        loss_list = loss_idx.tolist()
        loss_set = set(loss_list)

        with torch.no_grad():
            st = self.init_state(1, dtype=u_seq.dtype)
            C, Xi, n_cur, m_cur = st["C"], st["Xi"], st["n"], st["m"]
            z_seq = u_seq @ self.B_r.T
            v_seq = (u_seq @ self.W_v0.T).view(1, T, self.M, self.P) + (
                z_seq @ self.A_r.reshape(self.d_inner, self.r).T
            ).view(1, T, self.M, self.P)
            aux = self.compute_gates_and_kq(u_seq)
            log_f_seq, log_i_seq, k_seq, q_seq = aux["log_f"], aux["log_i"], aux["k"], aux["q"]

            phi_saved: Dict[int, torch.Tensor] = {}
            C_prev_saved: Dict[int, torch.Tensor] = {}
            n_prev_saved: Dict[int, torch.Tensor] = {}
            m_prev_saved: Dict[int, torch.Tensor] = {}

            for t in range(T):
                if t in loss_set:
                    C_prev_saved[t] = C.clone()
                    n_prev_saved[t] = n_cur.clone()
                    m_prev_saved[t] = m_cur.clone()

                lf = log_f_seq[:, t]
                li = log_i_seq[:, t]
                kt = k_seq[:, t]
                qt = q_seq[:, t]
                vt = v_seq[:, t]
                zt = z_seq[:, t].unsqueeze(1).expand(1, self.M, self.r)

                m_new = torch.maximum(lf + m_cur, li)
                fp = torch.exp(lf + m_cur - m_new)
                ip = torch.exp(li - m_new)

                C = fp[:, :, None, None] * C + (ip.unsqueeze(-1) * vt).unsqueeze(-1) * kt.unsqueeze(-2)
                Xi = fp[:, :, None, None] * Xi + (ip.unsqueeze(-1) * zt).unsqueeze(-1) * kt.unsqueeze(-2)
                n_cur = fp.unsqueeze(-1) * n_cur + ip.unsqueeze(-1) * kt
                m_cur = m_new

                if t in loss_set:
                    nq = (n_cur * qt).sum(dim=-1, keepdim=True)
                    denom = torch.maximum(nq.abs(), torch.exp(-m_cur).unsqueeze(-1))
                    phi_saved[t] = torch.matmul(Xi, qt.unsqueeze(-1)).squeeze(-1) / denom

            C_prev_b = torch.cat([C_prev_saved[t] for t in loss_list], dim=0)
            n_prev_b = torch.cat([n_prev_saved[t] for t in loss_list], dim=0)
            m_prev_b = torch.cat([m_prev_saved[t] for t in loss_list], dim=0)
            phi_b = torch.cat([phi_saved[t] for t in loss_list], dim=0)

        # Single-step detached spatial forward+backward across N_loss steps (O(1) temporal memory)
        u_b = u_seq[0, loss_idx].detach()
        t_b = target[0, loss_idx].detach()
        N = u_b.shape[0]
        z_b = u_b @ self.B_r.T
        v_b = (u_b @ self.W_v0.T).view(N, self.M, self.P) + (
            z_b @ self.A_r.reshape(self.d_inner, self.r).T
        ).view(N, self.M, self.P)
        aux_b = self.compute_gates_and_kq(u_b)
        lf_b, li_b, k_b, q_b = aux_b["log_f"], aux_b["log_i"], aux_b["k"], aux_b["q"]

        m_new_b = torch.maximum(lf_b + m_prev_b, li_b)
        fp_b = torch.exp(lf_b + m_prev_b - m_new_b)
        ip_b = torch.exp(li_b - m_new_b)
        C_new_b = fp_b[:, :, None, None] * C_prev_b + (ip_b.unsqueeze(-1) * v_b).unsqueeze(-1) * k_b.unsqueeze(-2)
        n_new_b = fp_b.unsqueeze(-1) * n_prev_b + ip_b.unsqueeze(-1) * k_b
        nq_b = (n_new_b * q_b).sum(dim=-1, keepdim=True)
        denom_b = torch.maximum(nq_b.abs(), torch.exp(-m_new_b).unsqueeze(-1))
        o_b = torch.matmul(C_new_b, q_b.unsqueeze(-1)).squeeze(-1) / denom_b
        y_b = self.output_projection(o_b, u_b)

        loss_sp = 0.5 * ((y_b - t_b) ** 2).mean()
        g_o, g_d0 = torch.autograd.grad(loss_sp, [o_b, self.A_r])
        g_xi = torch.einsum("nmp,nmr->mpr", g_o.detach(), phi_b.detach())
        return g_xi, g_d0.detach()


def _mlstm_seed_worker(seed: int) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    D, M, P, k, r = 64, 4, 16, 16, 4
    out: Dict[str, Any] = {"seed": seed, "runs": {}, "eq77_invariance_T64_fp64": {}}

    # 1. Exact stabilization invariance check at T=64 fp64 vs unstabilized Beck Eq. (19-21)
    cell_inv = NonDegenerateMLSTMCell(d_model=D, M=M, P=P, k=k, r=r, init_A_std=0.05, dtype=torch.float64, seed=seed)
    g_inv = torch.Generator().manual_seed(seed + 77)
    u_64 = (torch.randn((1, 64, D), generator=g_inv, dtype=torch.float64) * 0.5)
    t_64 = (torch.randn((1, 64, D), generator=g_inv, dtype=torch.float64) * 0.5)

    cell_inv.zero_grad(set_to_none=True)
    y_stab, _ = cell_inv.forward_bptt(u_64)
    (0.5 * ((y_stab - t_64) ** 2).mean()).backward()
    g_stab = cell_inv.A_r.grad.detach().clone()

    cell_inv.zero_grad(set_to_none=True)
    y_unstab = cell_inv.forward_unstabilized_reference(u_64)
    (0.5 * ((y_unstab - t_64) ** 2).mean()).backward()
    g_unstab = cell_inv.A_r.grad.detach().clone()

    y_rel, _ = rel_err_and_cos(y_stab.detach(), y_unstab.detach())
    g_rel, g_cos = rel_err_and_cos(g_stab, g_unstab)
    out["eq77_invariance_T64_fp64"] = {
        "output_rel_err": y_rel,
        "grad_rel_err": g_rel,
        "grad_cos": g_cos,
        "passed_lt_1e12": bool(y_rel < 1e-12 and g_rel < 1e-12),
    }

    # 2. Full exactness verification across T in {64, 512, 4000}, dtype in {fp64, fp32}, loss in {dense, final}
    for T in MLSTM_HORIZONS:
        out["runs"][str(T)] = {}
        for dt_name, dtype, tol in [("fp64", torch.float64, 1e-12), ("fp32", torch.float32, 1e-5)]:
            out["runs"][str(T)][dt_name] = {}
            cell = NonDegenerateMLSTMCell(d_model=D, M=M, P=P, k=k, r=r, init_A_std=0.05, dtype=dtype, seed=seed)
            g = torch.Generator().manual_seed(seed + 77 + T)
            u_seq = (torch.randn((1, T, D), generator=g, dtype=torch.float64) * 0.5).to(dtype)
            target = (torch.randn((1, T, D), generator=g, dtype=torch.float64) * 0.5).to(dtype)

            for loss_mode in ("dense", "final"):
                cell.zero_grad(set_to_none=True)
                y_seq, diag = cell.forward_bptt(u_seq)
                if loss_mode == "dense":
                    loss_bptt = 0.5 * ((y_seq - target) ** 2).mean()
                else:
                    loss_bptt = 0.5 * ((y_seq[:, -1] - target[:, -1]) ** 2).mean()
                loss_bptt.backward()
                grad_bptt = cell.A_r.grad.detach().clone()

                grad_xi, grad_d0 = cell.online_xi_and_d0_grads(u_seq, target, loss_mode=loss_mode)
                rel_xi, cos_xi = rel_err_and_cos(grad_xi, grad_bptt)
                rel_d0, cos_d0 = rel_err_and_cos(grad_d0, grad_bptt)

                # Hard scientific assertions against degenerate underflow
                assert diag["min_ip"] > 1e-6, f"Underflow detected: min_ip={diag['min_ip']}"
                assert -0.35 <= diag["min_log_f"] and diag["max_log_f"] <= -0.02
                assert 0.70 <= diag["min_f"] and diag["max_f"] <= 0.98
                assert -2.0 <= diag["min_log_i"] and diag["max_log_i"] <= 0.0
                d0_norm = float(grad_d0.norm().item())
                bptt_norm = float(grad_bptt.norm().item())
                assert d0_norm > 1e-12, f"Degenerate zero d=0 grad: norm={d0_norm}"

                out["runs"][str(T)][dt_name][loss_mode] = {
                    "passed": bool(rel_xi < tol),
                    "threshold": tol,
                    "rel_err_xi": rel_xi,
                    "cos_xi": cos_xi,
                    "rel_err_d0": rel_d0,
                    "cos_d0": cos_d0,
                    "bptt_norm": bptt_norm,
                    "d0_norm": d0_norm,
                    "d0_to_bptt_norm_ratio": d0_norm / max(bptt_norm, 1e-30),
                    "diagnostics": diag,
                }
    return out


def run_control2_mlstm(max_workers: int) -> Dict[str, Any]:
    t_c2 = time.perf_counter()
    print("=== Control 2: Non-Degenerate Log-Stabilized mLSTM (Beck Eq. 77) Exactness ===", flush=True)
    seed_outputs = _run_pool(_mlstm_seed_worker, [(s,) for s in TEST_SEEDS], max_workers, "c2_mlstm")
    seed_outputs.sort(key=lambda x: x["seed"])

    inv_y_max = max(so["eq77_invariance_T64_fp64"]["output_rel_err"] for so in seed_outputs)
    inv_g_max = max(so["eq77_invariance_T64_fp64"]["grad_rel_err"] for so in seed_outputs)
    inv_all_pass = all(so["eq77_invariance_T64_fp64"]["passed_lt_1e12"] for so in seed_outputs)

    summary: Dict[str, Any] = {}
    all_fp64_pass = True
    all_fp32_pass = True
    global_min_ip = float("inf")
    global_min_f = float("inf")
    global_max_f = float("-inf")
    global_min_log_f = float("inf")
    global_max_log_f = float("-inf")
    global_min_log_i = float("inf")
    global_max_log_i = float("-inf")

    for T in MLSTM_HORIZONS:
        T_s = str(T)
        summary[T_s] = {}
        for dt_name in ("fp64", "fp32"):
            summary[T_s][dt_name] = {}
            for lm in ("dense", "final"):
                runs = [so["runs"][T_s][dt_name][lm] for so in seed_outputs]
                rels = [r["rel_err_xi"] for r in runs]
                cos_xi = [r["cos_xi"] for r in runs]
                cos_d0_map = {so["seed"]: so["runs"][T_s][dt_name][lm]["cos_d0"] for so in seed_outputs}
                d0_ratio_map = {so["seed"]: so["runs"][T_s][dt_name][lm]["d0_to_bptt_norm_ratio"] for so in seed_outputs}
                min_ip_run = min(r["diagnostics"]["min_ip"] for r in runs)
                min_fp_run = min(r["diagnostics"]["min_fp"] for r in runs)
                frac_ip_lt1 = float(np.mean([r["diagnostics"]["frac_ip_lt_1"] for r in runs]))
                frac_fp_lt1 = float(np.mean([r["diagnostics"]["frac_fp_lt_1"] for r in runs]))
                frac_floor = float(np.mean([r["diagnostics"]["frac_eq77_exp_neg_m_floor_active"] for r in runs]))

                global_min_ip = min(global_min_ip, min_ip_run)
                global_min_f = min(global_min_f, min(r["diagnostics"]["min_f"] for r in runs))
                global_max_f = max(global_max_f, max(r["diagnostics"]["max_f"] for r in runs))
                global_min_log_f = min(global_min_log_f, min(r["diagnostics"]["min_log_f"] for r in runs))
                global_max_log_f = max(global_max_log_f, max(r["diagnostics"]["max_log_f"] for r in runs))
                global_min_log_i = min(global_min_log_i, min(r["diagnostics"]["min_log_i"] for r in runs))
                global_max_log_i = max(global_max_log_i, max(r["diagnostics"]["max_log_i"] for r in runs))

                passed = all(r["passed"] for r in runs)
                if dt_name == "fp64" and not passed:
                    all_fp64_pass = False
                if dt_name == "fp32" and not passed:
                    all_fp32_pass = False

                cos_d0_sum = s2.summarize_exact(cos_d0_map, TEST_SEEDS)
                d0_ratio_sum = s2.summarize_exact(d0_ratio_map, TEST_SEEDS)
                summary[T_s][dt_name][lm] = {
                    "all_passed": passed,
                    "max_rel_err_xi": float(max(rels)),
                    "mean_rel_err_xi": float(np.mean(rels)),
                    "min_cos_xi": float(min(cos_xi)),
                    "cos_d0": cos_d0_sum,
                    "d0_to_bptt_norm_ratio": d0_ratio_sum,
                    "min_d0_norm": float(min(r["d0_norm"] for r in runs)),
                    "min_bptt_norm": float(min(r["bptt_norm"] for r in runs)),
                    "min_ip_across_all_steps_and_seeds": float(min_ip_run),
                    "min_fp_across_all_steps_and_seeds": float(min_fp_run),
                    "zero_underflow_ip_gt_1e6": bool(min_ip_run > 1e-6),
                    "mean_frac_ip_lt_1": s2._r4(frac_ip_lt1),
                    "mean_frac_fp_lt_1": s2._r4(frac_fp_lt1),
                    "mean_frac_eq77_floor_active": s2._r4(frac_floor),
                    "per_seed_rel_err_xi": {str(so["seed"]): so["runs"][T_s][dt_name][lm]["rel_err_xi"] for so in seed_outputs},
                }
                print(
                    f"  [mLSTM T={T:<4d} {dt_name} {lm:5s}] max_rel={max(rels):.3e} min_cos_xi={min(cos_xi):.6f} "
                    f"cos_d0={cos_d0_sum['mean']:.4f} (std={cos_d0_sum['std']:.4f}) min_ip={min_ip_run:.4f} "
                    f"floor_act={frac_floor:.3f}",
                    flush=True,
                )

    return {
        "description": (
            "Standalone non-degenerate log-stabilized mLSTM exactness verification with bounded forget gates "
            "log_f in [-0.35, -0.02] (f_t in [0.70, 0.98]), log_i in [-2.0, 0.0], non-zero A_r init=0.05, "
            "and exact Beck et al. (2024) Appendix A.3 Eq. (77) denominator max(|n_t^T q_t|, exp(-m_t))."
        ),
        "config": {
            "d_model": 64,
            "M": 4,
            "P": 16,
            "k": 16,
            "r": 4,
            "init_A_std": 0.05,
            "use_output_block": True,
            "seeds": TEST_SEEDS,
            "horizons": MLSTM_HORIZONS,
        },
        "eq77_stabilization_invariance_T64_fp64": {
            "all_passed_lt_1e12": inv_all_pass,
            "max_output_rel_err": float(inv_y_max),
            "max_grad_rel_err": float(inv_g_max),
        },
        "global_non_degeneracy_bounds": {
            "min_log_f": s2._r4(global_min_log_f),
            "max_log_f": s2._r4(global_max_log_f),
            "min_f": s2._r4(global_min_f),
            "max_f": s2._r4(global_max_f),
            "min_log_i": s2._r4(global_min_log_i),
            "max_log_i": s2._r4(global_max_log_i),
            "global_min_exp_i_minus_m": s2._r4(global_min_ip),
            "zero_underflow_all_steps_ip_gt_1e6": bool(global_min_ip > 1e-6),
        },
        "results_by_horizon": summary,
        "verdict": {
            "fp64_all_lt_1e12": all_fp64_pass,
            "fp32_all_lt_1e5": all_fp32_pass,
            "eq77_invariance_lt_1e12": inv_all_pass,
            "zero_underflow_all_steps": bool(global_min_ip > 1e-6),
            "PASS": bool(all_fp64_pass and all_fp32_pass and inv_all_pass and global_min_ip > 1e-6),
        },
        "elapsed_s": round(time.perf_counter() - t_c2, 2),
    }


def _self_test():
    sha = s2.verify_frozen_rightlora_hashes()
    assert sha["protocol_sha256_match"] is True, f"SHA-256 mismatch: {sha}"

    # Quick Control 2 unit check on 1 seed at T=64
    c2_one = _mlstm_seed_worker(51001)
    assert c2_one["eq77_invariance_T64_fp64"]["passed_lt_1e12"]
    for dt in ("fp64", "fp32"):
        for lm in ("dense", "final"):
            r = c2_one["runs"]["64"][dt][lm]
            assert r["passed"], f"Failed T=64 {dt} {lm}: {r}"
            assert r["diagnostics"]["zero_underflow_ip_gt_1e6"]
            assert r["d0_norm"] > 1e-6
    print(
        f"[SELF-TEST PASS] SHA-256 lock=TRUE | mLSTM Eq.77 invariance={c2_one['eq77_invariance_T64_fp64']['grad_rel_err']:.2e} "
        f"| T=64 fp64 final rel_err={c2_one['runs']['64']['fp64']['final']['rel_err_xi']:.2e}, "
        f"cos_d0={c2_one['runs']['64']['fp64']['final']['cos_d0']:.4f}, "
        f"min_ip={c2_one['runs']['64']['fp64']['final']['diagnostics']['min_ip']:.4f}, "
        f"floor_act={c2_one['runs']['64']['fp64']['final']['diagnostics']['frac_eq77_exp_neg_m_floor_active']:.3f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Round 1 Scientific Controls (CJ-2) for Paper V7")
    parser.add_argument("--workers", type=int, default=12, help="Parallel worker processes (default: 12)")
    parser.add_argument("--self-test", action="store_true", help="Run fast integrity & unit checks only")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return

    t0 = time.perf_counter()
    sha_info = s2.verify_frozen_rightlora_hashes()
    if not sha_info["protocol_sha256_match"]:
        raise RuntimeError(f"Frozen src/rightlora/ SHA-256 verification FAILED: {sha_info}")
    print(
        f"=== V7 Round 1 Controls starting | SHA-256 LOCK VERIFIED ({len(sha_info['live_hashes'])} files) | workers={args.workers} ===",
        flush=True,
    )

    ctrl2 = run_control2_mlstm(max_workers=args.workers)
    ctrl1 = run_control1_codelm(max_workers=args.workers)
    total_elapsed = time.perf_counter() - t0

    payload: Dict[str, Any] = {
        "suite": "V7-R1-Controls",
        "protocol_id": "RightLoRA_blind51001",
        "rightlora_version": getattr(rightlora, "__version__", "unknown"),
        "rightlora_sha256_verification": sha_info,
        "control1_codelm_lr_and_carryover": ctrl1,
        "control2_nondegenerate_mlstm_eq77": ctrl2,
        "total_elapsed_s": round(total_elapsed, 2),
    }

    bad_vals = _check_finite_recursive(payload)
    if bad_vals:
        raise RuntimeError(f"Non-finite values detected in output payload: {bad_vals[:10]}")
    payload["finite_check"] = {"zero_nans_or_infs": True}

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"=== V7 Round 1 Controls COMPLETE in {total_elapsed:.1f}s -> saved {RESULTS_PATH} (0 NaNs/Infs) ===", flush=True)


if __name__ == "__main__":
    main()

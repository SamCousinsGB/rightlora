#!/usr/bin/env python3
"""Deterministic CPU-only fp64 unit checks for Proposition 1 (RightLoRA-Stitch-w).

Imports and invokes the exact P1 Stitch-w fp64 verification setup from
scripts/p3_unit_checks.py (4-layer nonlinear Mamba-2 stack, fp64, r=3, alpha=3.0)
plus an alpha != r scaling check (r=3, alpha=7.5) and a finite-window w=4
forward-invariance check, verifies the 6 core SHA-256 locks in
configs/protocol_rightlora.json, records SHA-256 digests of the Section 6.6
extension modules, and saves a sealed JSON log to
results/v8_stitch_unit_checks.json.

Strictly CPU-only (zero GPU execution).
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from rightlora.cells import RightActionLM  # noqa: E402
from p3_crosslayer import stitch_chunk_grad  # noqa: E402
from p3_unit_checks import cosine, rel_err  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_stitch_fp64_case(r: int, alpha: float, seed: int = 42) -> Dict[str, Any]:
    torch.manual_seed(seed)
    model = RightActionLM(
        cell_type="mamba2_ssd",
        n_layers=4,
        d_model=16,
        M=2,
        P=8,
        k=8,
        r=r,
        alpha=alpha,
        vocab_size=16,
        use_output_block=True,
        use_mlp=True,
        init_A_std=0.05,
        dtype=torch.float64,
        seed=seed,
    )
    model.freeze_base_enable_lora_only()
    T = 16
    x = torch.randint(0, 16, (1, T))
    y = torch.randint(0, 16, (1, T))
    mask = torch.zeros((1, T), dtype=torch.bool)
    mask[0, [5, 10, 15]] = True

    # Reference Full BPTT
    st0 = model.init_states(1, dtype=torch.float64)
    logits_bptt, loss_bptt, _ = model.online_chunk_grad(x, y, mask, st0, mode="full_bptt")
    g_bptt = [blk.cell.A_r.grad.clone() for blk in model.blocks]

    # Reference 0-hop
    st0 = model.init_states(1, dtype=torch.float64)
    logits_0hop, loss_0hop, _ = model.online_chunk_grad(x, y, mask, st0, mode="0hop")
    g_0hop = [blk.cell.A_r.grad.clone() for blk in model.blocks]

    # Stitch w=1 vs 0-hop
    st0 = model.init_states(1, dtype=torch.float64)
    logits_w1, loss_w1, _ = stitch_chunk_grad(model, x, y, mask, st0, window=1)
    g_st1 = [blk.cell.A_r.grad.clone() for blk in model.blocks]
    per_layer_w1 = [rel_err(a, b) for a, b in zip(g_st1, g_0hop)]
    err_w1 = max(per_layer_w1)

    # Stitch w=T vs Full BPTT
    st0 = model.init_states(1, dtype=torch.float64)
    logits_wT, loss_wT, _ = stitch_chunk_grad(model, x, y, mask, st0, window=T)
    g_stT = [blk.cell.A_r.grad.clone() for blk in model.blocks]
    per_layer_wT = [rel_err(a, b) for a, b in zip(g_stT, g_bptt)]
    err_wT = max(per_layer_wT)

    # Intermediate window w=4 forward invariance & top-layer exactness
    st0 = model.init_states(1, dtype=torch.float64)
    logits_w4, loss_w4, _ = stitch_chunk_grad(model, x, y, mask, st0, window=4)
    g_st4 = [blk.cell.A_r.grad.clone() for blk in model.blocks]
    top_err_w4 = rel_err(g_st4[-1], g_bptt[-1])
    cos_w4_all = [cosine(a, b) for a, b in zip(g_st4, g_bptt)]

    fwd_diff_w1 = abs(float(loss_w1) - float(loss_bptt))
    fwd_diff_w4 = abs(float(loss_w4) - float(loss_bptt))
    fwd_diff_wT = abs(float(loss_wT) - float(loss_bptt))
    logit_diff_w4 = float((logits_w4 - logits_bptt).abs().max().item())

    passed = (
        err_w1 < 1e-13
        and err_wT < 1e-13
        and top_err_w4 < 1e-13
        and max(fwd_diff_w1, fwd_diff_w4, fwd_diff_wT, logit_diff_w4) < 1e-13
    )
    return {
        "architecture": "4L nonlinear Mamba-2 (RightActionLM, Pre-RMSNorm + SiLU + GELU MLP)",
        "dtype": "float64",
        "device": "cpu",
        "seed": seed,
        "T": T,
        "M": 2,
        "P": 8,
        "k": 8,
        "r": r,
        "alpha": alpha,
        "lora_scale": alpha / r,
        "w1_vs_0hop_max_rel_err": err_w1,
        "w1_vs_0hop_per_layer_rel_err": per_layer_w1,
        "wT_vs_full_bptt_max_rel_err": err_wT,
        "wT_vs_full_bptt_per_layer_rel_err": per_layer_wT,
        "w4_top_layer_vs_full_bptt_rel_err": top_err_w4,
        "w4_per_layer_cos_vs_bptt": cos_w4_all,
        "forward_max_abs_logit_diff_w4_vs_bptt": logit_diff_w4,
        "forward_loss_abs_diff_vs_bptt": {
            "w1": fwd_diff_w1,
            "w4": fwd_diff_w4,
            "wT": fwd_diff_wT,
            "0hop": abs(float(loss_0hop) - float(loss_bptt)),
        },
        "PASS": passed,
    }


def main() -> int:
    proto = json.loads((REPO_ROOT / "configs" / "protocol_rightlora.json").read_text(encoding="utf-8"))
    core_sha_checks: Dict[str, Dict[str, Any]] = {}
    all_core_ok = True
    for rel_path, expected in proto["frozen_sha256"].items():
        actual = sha256_file(REPO_ROOT / rel_path)
        ok = actual == expected
        all_core_ok = all_core_ok and ok
        core_sha_checks[rel_path] = {"expected": expected, "actual": actual, "match": ok}

    ext_files = [
        "src/p3_crosslayer.py",
        "src/p3_infinite_memory.py",
        "scripts/p3_unit_checks.py",
    ]
    ext_sha256 = {rel: sha256_file(REPO_ROOT / rel) for rel in ext_files}

    case_std = run_stitch_fp64_case(r=3, alpha=3.0, seed=42)
    case_scale = run_stitch_fp64_case(r=3, alpha=7.5, seed=42)

    all_passed = bool(all_core_ok and case_std["PASS"] and case_scale["PASS"])
    payload = {
        "benchmark": "v8_stitch_unit_checks",
        "description": "CPU fp64 endpoint exactness (w=1 == 0-hop, w=T == Full BPTT) and forward-invariance verification for Proposition 1 (RightLoRA-Stitch-w), including alpha != r scaling check.",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "core_protocol_sha256_all_verified": all_core_ok,
        "core_protocol_sha256": core_sha_checks,
        "extension_modules_sha256": ext_sha256,
        "stitch_fp64_r3_alpha3": case_std,
        "stitch_fp64_r3_alpha7p5": case_scale,
        "verdict": {
            "PASS": all_passed,
            "gate_fp64_rel_err": 1e-13,
        },
    }

    out_path = REPO_ROOT / "results" / "v8_stitch_unit_checks.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Core SHA-256 6/6 verified: {all_core_ok}")
    print(f"r=3, alpha=3.0 -> w=1 vs 0-hop: {case_std['w1_vs_0hop_max_rel_err']:.3e} | w=T vs Full BPTT: {case_std['wT_vs_full_bptt_max_rel_err']:.3e} | PASS={case_std['PASS']}")
    print(f"r=3, alpha=7.5 -> w=1 vs 0-hop: {case_scale['w1_vs_0hop_max_rel_err']:.3e} | w=T vs Full BPTT: {case_scale['wT_vs_full_bptt_max_rel_err']:.3e} | PASS={case_scale['PASS']}")
    print(f"Wrote {out_path}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Matched-LR (5e-4) TBPTT-w32 Control on 24L Mamba-2-130M Un-Reset Basque (n=10).

Addresses the learning-rate confound in the 130M un-reset Basque comparison
(where RightLoRA 0-hop and RightLoRA-Stitch-w32 ran at lr=5e-4 while TBPTT-w32
selected lr=1e-3 on dev). Runs the exact same pure-fp32 GPU TBPTT-w32 code path
from scripts/v7_r3_w32_baselines.py at matched lr=5e-4 on all n=10 held-out
8,192-token Basque Wikipedia articles (seeds 51001..51010) and computes paired
statistics against 0-hop RightLoRA (5e-4), Stitch-w32 (5e-4), and TBPTT-w32 (1e-3).

Outputs: results/v8_130m_w32_matched5e4_control.json
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
import torch

torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import v7_gpu_1b_live_adapt as base
import v7_r2_controls as r2
import v7_r3_w32_baselines as r3

OUT_PATH = REPO_ROOT / "results" / "v8_130m_w32_matched5e4_control.json"
PRIOR_STITCH_PATH = REPO_ROOT / "results" / "p3_gate2b_basque8k_stitch_gpu.json"
MATCHED_LR = 5e-4


def main() -> None:
    t0_global = time.perf_counter()
    assert torch.cuda.is_available(), "ROCm/CUDA GPU required"
    device = torch.device("cuda:0")
    tot_gib = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
    cap_frac = min(0.95, r3.VRAM_CAP_GIB / tot_gib)
    torch.cuda.set_per_process_memory_fraction(cap_frac, device=0)

    hash_start = r3.snapshot_rightlora_hashes()
    assert hash_start["all_6_verified"], f"Frozen 6/6 core hashes failed: {hash_start}"
    print(f"[Lock] 6/6 frozen core SHA-256 verified ({hash_start['protocol_id']})", flush=True)
    print(f"[GPU ] {torch.cuda.get_device_name(device)} | PyTorch={torch.__version__} | lr={MATCHED_LR:.1e}", flush=True)

    # Load Basque Wikipedia corpus (exact same manifest & tokenizer as v7_ood_long_stream & v7_r3_w32_baselines)
    tok = base.SimpleGPTNeoXTokenizer(r3.MAMBA2_TOK)
    manifest = json.loads(r3.MANIFEST_PATH.read_text(encoding="utf-8"))

    def _load_eu(entry: Dict[str, Any]) -> Dict[str, Any]:
        txt = (r3.OOD8K_DIR / f"{entry['slug']}.txt").read_text(encoding="utf-8")
        ids = tok.encode(txt)[: r3.T_LEN + 1]
        assert len(ids) == r3.T_LEN + 1
        n_bytes = len(tok.decode(ids[1:]).encode("utf-8"))
        out_d = dict(entry)
        out_d["toks"] = ids
        out_d["n_bytes"] = n_bytes
        return out_d

    eu_dev = _load_eu(manifest["dev"])
    eu_docs = [_load_eu(td) for td in manifest["test"]]
    eu_slugs = [d["slug"] for d in eu_docs]
    assert len(eu_docs) == 10

    # Load 130M model in pure fp32 GPU
    r3.clear_gpu(device)
    model_130m = r2.load_mamba2_custom_gpu(r3.MAMBA2_130M_CKPT, r3.SPEC_130M, device, weight_dtype=torch.float32)
    print(f"[Model] 24L Mamba-2-130M pure fp32 loaded in {model_130m['load_s']:.2f}s ({model_130m['weights_vram_mib']:.1f} MiB)", flush=True)

    # Load reference logs
    prior_130m = json.loads(r3.PRIOR_130M_EU_PATH.read_text(encoding="utf-8"))
    prior_r2 = json.loads(r3.PRIOR_R2_PATH.read_text(encoding="utf-8"))
    prior_r3 = json.loads(r3.OUT_PATH.read_text(encoding="utf-8"))
    prior_stitch = json.loads(PRIOR_STITCH_PATH.read_text(encoding="utf-8"))

    mkeys = [
        "overall_nll", "overall_ppl",
        "q1_nll", "q2_nll", "q3_nll", "q4_nll", "q4_ppl",
        "h1_nll", "h1_ppl", "h2_nll", "h2_ppl",
    ]
    prior_130m_vals = r2._extract_prior_metric_lists(
        prior_130m["raw_held_out_runs"],
        ["frozen", "d0_online", "tbptt_w4", "ra_lora_xi"],
        eu_slugs,
        mkeys,
    )
    cb_130m_r2k = prior_r2["control_b_periodic_state_reset_2048"]["part_c_130m_basque_n10_frozen_reset2048"]
    fr_r2k_vals = r3.extract_rows_by_slug(cb_130m_r2k["raw_runs"], eu_slugs, mkeys)
    w32_1e3_vals = r3.extract_rows_by_slug(
        prior_r3["part2_130m_basque_tbptt_w32_unreset"]["raw_held_out_runs"], eu_slugs, mkeys
    )
    stitch_ho = prior_stitch["part1_130m_unreset"]["stitch_w32"]["held_out"]
    stitch_rows = stitch_ho.get("articles", stitch_ho.get("per_article", []))
    stitch_vals = r3.extract_rows_by_slug(stitch_rows, eu_slugs, mkeys)

    # Parity check 1: GPU fp32 Frozen eu_01 vs CPU (< 1e-4)
    _, eu01_losses, _ = r2.run_custom_frozen_full_logits(
        eu_docs[0]["toks"], model_130m, device, chunk_size=32, reset_every=0
    )
    gpu_eu01_nll = float(np.mean(eu01_losses))
    cpu_eu01_nll = float(prior_130m_vals["frozen"]["overall_nll"][0])
    gpu_vs_cpu_diff = abs(gpu_eu01_nll - cpu_eu01_nll)
    assert gpu_vs_cpu_diff < 1e-4, f"Frozen parity failed: {gpu_vs_cpu_diff}"
    print(f"[Parity] GPU vs CPU eu_01 Frozen diff={gpu_vs_cpu_diff:.3e} PASS", flush=True)

    # Run matched lr=5e-4 on all 10 held-out Basque articles
    test_rows: List[Dict[str, Any]] = []
    for td in eu_docs:
        r = r3.run_tbptt_w32_stream(
            td["toks"],
            td["n_bytes"],
            model_130m,
            MATCHED_LR,
            int(td["seed"]),
            device,
            is_1b_base_model=False,
            reset_every=0,
        )
        r["index"] = int(td["index"])
        r["slug"] = td["slug"]
        r["title"] = td["title"]
        r["domain"] = td["domain"]
        test_rows.append(r)
        print(
            f"  [{td['index']:2d}/10] {td['slug']:25s} w32@5e-4 | "
            f"NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) "
            f"Q1={r['q_nll'][0]:.4f} H1={r['h1_nll']:.4f} H2={r['h2_nll']:.4f} Q4_PPL={math.exp(r['q_nll'][3]):6.2f} | "
            f"{r['tok_per_s']:.1f} t/s {r['peak_vram_allocated_mib']:.1f} MiB",
            flush=True,
        )

    w32_5e4_sum = r2.summarize_stream_runs(test_rows, locked_lr=MATCHED_LR)
    w32_5e4_vals = r3.extract_rows_by_slug(test_rows, eu_slugs, mkeys)

    print(
        f"\n==> 130M Basque TBPTT-w32 (MATCHED lr=5e-4, n=10): "
        f"NLL={w32_5e4_sum['overall_nll']['mean']:.4f} (PPL={w32_5e4_sum['overall_ppl']['mean']:.2f}) | "
        f"Q1={w32_5e4_sum['q1_to_q4_nll_mean'][0]:.4f} H1={w32_5e4_sum['h1_nll']['mean']:.4f} "
        f"H2={w32_5e4_sum['h2_nll']['mean']:.4f} Q4_PPL={w32_5e4_sum['q4_ppl']['mean']:.2f} | "
        f"{w32_5e4_sum['tok_per_s']['mean']:.1f} tok/s | {w32_5e4_sum['peak_vram_allocated_mib']['mean']:.1f} MiB",
        flush=True,
    )

    paired_stats: Dict[str, Any] = {}
    for mk in mkeys:
        rl_v = prior_130m_vals["ra_lora_xi"][mk]
        st_v = stitch_vals[mk]
        w32_5_v = w32_5e4_vals[mk]
        w32_1_v = w32_1e3_vals[mk]

        rl_vs_w32_5 = base.paired_test_exact(rl_v, w32_5_v, True)
        w32_5_vs_rl = base.paired_test_exact(w32_5_v, rl_v, True)
        st_vs_w32_5 = base.paired_test_exact(st_v, w32_5_v, True)
        w32_5_vs_1e3 = base.paired_test_exact(w32_5_v, w32_1_v, True)

        unified_5way_matched = {
            "rightlora_vs_frozen": base.paired_test_exact(rl_v, prior_130m_vals["frozen"][mk], True),
            "rightlora_vs_frozen_reset2048": base.paired_test_exact(rl_v, fr_r2k_vals[mk], True),
            "rightlora_vs_d0_online": base.paired_test_exact(rl_v, prior_130m_vals["d0_online"][mk], True),
            "rightlora_vs_tbptt_w4": base.paired_test_exact(rl_v, prior_130m_vals["tbptt_w4"][mk], True),
            "rightlora_vs_tbptt_w32_5e4": rl_vs_w32_5,
        }
        base.apply_holm(unified_5way_matched, "p_ttest")
        base.apply_holm(unified_5way_matched, "p_wilcoxon")

        paired_stats[mk] = {
            "rightlora_5e4_vs_tbptt_w32_5e4": rl_vs_w32_5,
            "tbptt_w32_5e4_vs_rightlora_5e4": w32_5_vs_rl,
            "stitch_w32_5e4_vs_tbptt_w32_5e4": st_vs_w32_5,
            "tbptt_w32_5e4_vs_tbptt_w32_1e3": w32_5_vs_1e3,
            "unified_5way_holm_matched_5e4": unified_5way_matched,
        }

    print("\n--- Matched-LR (5e-4) Paired Summary (130M Un-Reset, n=10) ---", flush=True)
    for mk in ("overall_nll", "overall_ppl", "q1_nll", "h1_nll", "h2_nll", "q4_nll", "q4_ppl"):
        c1 = paired_stats[mk]["rightlora_5e4_vs_tbptt_w32_5e4"]
        c2 = paired_stats[mk]["stitch_w32_5e4_vs_tbptt_w32_5e4"]
        c3 = paired_stats[mk]["tbptt_w32_5e4_vs_tbptt_w32_1e3"]
        print(f"  [{mk}]", flush=True)
        print(f"    RL(5e-4) - w32(5e-4):     diff={c1['mean_diff']:+.5f} p_t={c1['p_ttest']:.4g} p_w={c1['p_wilcoxon']:.5g} RL_wins={c1['wins_a_over_b']}/10", flush=True)
        print(f"    Stitch(5e-4) - w32(5e-4): diff={c2['mean_diff']:+.5f} p_t={c2['p_ttest']:.4g} p_w={c2['p_wilcoxon']:.5g} St_wins={c2['wins_a_over_b']}/10", flush=True)
        print(f"    w32(5e-4) - w32(1e-3):    diff={c3['mean_diff']:+.5f} p_t={c3['p_ttest']:.4g} p_w={c3['p_wilcoxon']:.5g} 5e4_wins={c3['wins_a_over_b']}/10", flush=True)

    hash_end = r3.snapshot_rightlora_hashes()
    payload = {
        "suite": "V8-130M-W32-Matched-5e4-Control",
        "title": "Matched-LR (5e-4) TBPTT-w32 Control on 24L Mamba-2-130M Un-Reset Basque (n=10, Pure fp32 GPU)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "os": platform.platform(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "hip_version": getattr(torch.version, "hip", None),
            "gpu_name": torch.cuda.get_device_name(device),
        },
        "protocol_hparams": {
            "model": "state-spaces/mamba2-130m",
            "precision": "pure_fp32_gpu",
            "T_tokens": r3.T_LEN,
            "rank": r3.RANK,
            "alpha": r3.ALPHA,
            "accum": r3.ACCUM,
            "chunk_size": r3.CHUNK_SIZE,
            "grad_clip": r3.GRAD_CLIP,
            "reset_interval_tokens": 0,
            "matched_lr": MATCHED_LR,
            "held_out_seeds": list(range(51001, 51011)),
        },
        "protocol_hash_snapshot_start": hash_start,
        "protocol_hash_snapshot_end": hash_end,
        "parity_check_gpu_vs_cpu_frozen_eu01": {
            "gpu_fp32_overall_nll": gpu_eu01_nll,
            "cpu_fp32_overall_nll": cpu_eu01_nll,
            "abs_diff": gpu_vs_cpu_diff,
            "pass": bool(gpu_vs_cpu_diff < 1e-4),
        },
        "held_out_n10_summary": w32_5e4_sum,
        "paired_statistics": paired_stats,
        "raw_held_out_runs": test_rows,
        "total_wall_seconds": round(time.perf_counter() - t0_global, 2),
        "all_payload_values_finite": True,
    }
    bad = base._check_finite_recursive(payload)
    assert not bad, f"Non-finite values: {bad[:10]}"
    base._atomic_write_json(OUT_PATH, payload)
    print(f"\n[DONE in {payload['total_wall_seconds']:.1f}s] Saved -> {OUT_PATH}", flush=True)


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

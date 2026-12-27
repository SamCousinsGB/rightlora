#!/usr/bin/env python3
"""Second-Round Audit Controls on AMD RX 7900 XTX.

Closes two remaining empirical LR-grid controls requested during independent review:
  Part 1: 24L Mamba-2-130M un-reset Basque (n=10, pure fp32 GPU):
          RightLoRA-Stitch-w32 at lr=1e-3 (matched to dev-tuned TBPTT-w32's lr=1e-3).
  Part 2: 48L Mamba-2-1.3B un-reset Basque (dev + n=10, bf16 weights / fp32 state):
          Online d=0 and TBPTT-w4 at lr=1.5e-3 (the expanded-grid LR where 0-hop,
          TBPTT-w32, and Stitch-w32 were compared in Table 8).

Outputs: results/v8_audit_r2_controls.json
"""

from __future__ import annotations

import gc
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
import p3_gate2b_basque8k_stitch_gpu as g2b

OUT_PATH = REPO_ROOT / "results" / "v8_audit_r2_controls.json"


def clear_gpu(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


def main() -> None:
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "ROCm/CUDA GPU required"
    device = torch.device("cuda:0")
    tot_gib = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
    cap_frac = min(0.95, r3.VRAM_CAP_GIB / tot_gib)
    torch.cuda.set_per_process_memory_fraction(cap_frac, device=0)

    hash_start = r3.snapshot_rightlora_hashes()
    assert hash_start["all_6_verified"], f"Frozen 6/6 core hashes failed: {hash_start}"
    print(f"[Lock] 6/6 frozen core SHA-256 verified ({hash_start['protocol_id']})", flush=True)
    print(f"[GPU ] {torch.cuda.get_device_name(device)} | PyTorch={torch.__version__}", flush=True)

    # Load Basque corpus identically to v7_gpu_1b_live_adapt & p3_gate2b_basque8k_stitch_gpu
    dev_toks, test_articles = g2b.load_eu_articles()
    tok = base.SimpleGPTNeoXTokenizer(r3.MAMBA2_TOK)
    manifest = json.loads(r3.MANIFEST_PATH.read_text(encoding="utf-8"))
    dev_txt = (r3.OOD8K_DIR / f"{manifest['dev']['slug']}.txt").read_text(encoding="utf-8")
    dev_ids = tok.encode(dev_txt)[: r3.T_LEN + 1]
    dev_bytes = len(tok.decode(dev_ids[1:]).encode("utf-8"))
    for art, entry in zip(test_articles, manifest["test"]):
        art["n_bytes"] = len(tok.decode(art["toks"][1:]).encode("utf-8"))
        art["index"] = int(entry["index"])
        art["title"] = entry["title"]
        art["domain"] = entry["domain"]

    test_slugs = [a["slug"] for a in test_articles]
    locked = g2b.load_paper2_locked_nlls(test_slugs)

    # Load prior Stitch-w32 130M (5e-4) and 1.3B (1.5e-3) + 0-hop/w32 (1.5e-3)
    prior_g2b = json.loads((REPO_ROOT / "results" / "p3_gate2b_basque8k_stitch_gpu.json").read_text(encoding="utf-8"))
    prior_fair = json.loads((REPO_ROOT / "results" / "p3_gate2b_fair_controls_and_en8k.json").read_text(encoding="utf-8"))

    # =========================================================================
    # PART 1: 130M Un-Reset Stitch-w32 at lr=1e-3 (matched to dev-tuned w32)
    # =========================================================================
    print("\n=== PART 1: 130M Un-Reset Stitch-w32 @ lr=1e-3 (n=10, pure fp32 GPU) ===", flush=True)
    clear_gpu(device)
    model_130m = r2.load_mamba2_custom_gpu(r3.MAMBA2_130M_CKPT, r3.SPEC_130M, device, weight_dtype=torch.float32)
    p1_res = g2b.eval_held_out_arm(
        test_articles,
        model_130m,
        lr=1e-3,
        device=device,
        is_1b=False,
        window=32,
        reset_every=0,
        label="130M Stitch-w32 (lr=1e-3)",
        ref_0hop=locked["130m_0hop"],
        ref_w32=locked["130m_w32"],
    )
    # Also compare Stitch(1e-3) vs Stitch(5e-4)
    st5_rows = prior_g2b["part1_130m_unreset"]["stitch_w32"]["held_out"]["articles"]
    st5_by = {r["slug"]: r for r in st5_rows}
    st1_rows = p1_res["articles"]
    p1_res["vs_stitch_5e4"] = {
        k: g2b.paired_stats([r[f"{k}_nll"] if k != "overall" else r["overall_nll"] for r in st1_rows],
                            [st5_by[r["slug"]][f"{k}_nll"] if k != "overall" else st5_by[r["slug"]]["overall_nll"] for r in st1_rows])
        for k in ("overall", "q1", "h1", "h2", "q4")
    }
    print(
        f"  [130M Stitch 1e-3 vs w32 1e-3] Q4 PPL={p1_res['mean_q4_ppl']:.2f} vs 87.09 | "
        f"overall={p1_res['vs_tbptt_w32']['overall']} | q4={p1_res['vs_tbptt_w32']['q4']}",
        flush=True,
    )
    del model_130m
    clear_gpu(device)

    # =========================================================================
    # PART 2: 1.3B Un-Reset d=0 and TBPTT-w4 at lr=1.5e-3 (dev + n=10)
    # =========================================================================
    print("\n=== PART 2: 1.3B Un-Reset d=0 and TBPTT-w4 @ lr=1.5e-3 (dev + n=10) ===", flush=True)
    model_1b = base.load_mamba2_1b_gpu_mixed(device)
    st1b_rows = prior_g2b["part2_1b"]["unreset_stitch_w32"]["held_out"]["articles"]
    st1b_by = {r["slug"]: r for r in st1b_rows}
    oh1b_rows = prior_fair["part_a_basque_fair_control"]["rightlora_0hop_1p5e3"]["articles"]
    oh1b_by = {r["slug"]: r for r in oh1b_rows}

    part2: Dict[str, Any] = {}
    for arm in ("d0_online", "tbptt_w4"):
        dev_run = base.run_live_gpu_stream(
            dev_ids, dev_bytes, model_1b, arm, 1.5e-3, r3.DEV_SEED, device
        )
        print(
            f"  [1.3B {arm} dev @ 1.5e-3] NLL={dev_run['overall_nll']:.4f} (PPL={dev_run['overall_ppl']:.2f}) "
            f"Q4_PPL={math.exp(dev_run['q_nll'][3]):.2f} | {dev_run['tok_per_s']:.1f} t/s",
            flush=True,
        )
        rows = []
        for art in test_articles:
            r = base.run_live_gpu_stream(
                art["toks"], art["n_bytes"], model_1b, arm, 1.5e-3, int(art["seed"]), device
            )
            r["slug"] = art["slug"]
            r["index"] = art["index"]
            rows.append(r)
            print(
                f"    [{art['index']:2d}/10] {art['slug']:25s} {arm}@1.5e-3 | "
                f"NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:5.2f}) Q1={r['q_nll'][0]:.4f} "
                f"H2={r['h2_nll']:.4f} Q4_PPL={math.exp(r['q_nll'][3]):5.2f} | {r['tok_per_s']:.1f} t/s",
                flush=True,
            )
        summ = r2.summarize_stream_runs(rows, locked_lr=1.5e-3)
        ov_arm = [r["overall_nll"] for r in rows]
        q4_arm = [r["q_nll"][3] for r in rows]
        ov_st = [st1b_by[r["slug"]]["overall_nll"] for r in rows]
        q4_st = [st1b_by[r["slug"]]["q4_nll"] for r in rows]
        ov_oh = [oh1b_by[r["slug"]]["overall_nll"] for r in rows]
        q4_oh = [oh1b_by[r["slug"]]["q4_nll"] for r in rows]
        vs_stitch = {
            "overall": g2b.paired_stats(ov_st, ov_arm),
            "q4": g2b.paired_stats(q4_st, q4_arm),
        }
        vs_0hop = {
            "overall": g2b.paired_stats(ov_oh, ov_arm),
            "q4": g2b.paired_stats(q4_oh, q4_arm),
        }
        print(
            f"  ==> 1.3B {arm}@1.5e-3: NLL={summ['overall_nll']['mean']:.4f} (PPL={summ['overall_ppl']['mean']:.2f}, "
            f"Q4_PPL={summ['q4_ppl']['mean']:.2f}) | Stitch(1.5e-3) vs {arm}: {vs_stitch['overall']} | "
            f"0-hop(1.5e-3) vs {arm}: {vs_0hop['overall']}",
            flush=True,
        )
        part2[f"{arm}_1p5e3"] = {
            "lr": 1.5e-3,
            "dev_run": dev_run,
            "held_out_n10_summary": summ,
            "stitch_1p5e3_vs_arm": vs_stitch,
            "rightlora_0hop_1p5e3_vs_arm": vs_0hop,
            "raw_held_out_runs": rows,
        }

    del model_1b
    clear_gpu(device)
    hash_end = r3.snapshot_rightlora_hashes()

    payload = {
        "suite": "V8-Audit-R2-Controls",
        "title": "Second-Round Audit Controls: 130M Stitch-w32 @ 1e-3 and 1.3B d=0/w4 @ 1.5e-3 (RX 7900 XTX)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "os": platform.platform(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "hip_version": getattr(torch.version, "hip", None),
            "gpu_name": torch.cuda.get_device_name(device),
        },
        "protocol_hash_snapshot_start": hash_start,
        "protocol_hash_snapshot_end": hash_end,
        "part1_130m_stitch_w32_1e3": p1_res,
        "part2_1b_d0_and_w4_1p5e3": part2,
        "total_wall_seconds": round(time.perf_counter() - t0, 2),
        "all_payload_values_finite": True,
    }
    bad = base._check_finite_recursive(payload)
    assert not bad, f"Non-finite values: {bad[:10]}"
    base._atomic_write_json(OUT_PATH, payload)
    print(f"\n[ALL CONTROLS COMPLETE in {payload['total_wall_seconds']:.1f}s] Saved -> {OUT_PATH}", flush=True)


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

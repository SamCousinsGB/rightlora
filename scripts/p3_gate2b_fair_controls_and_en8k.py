#!/usr/bin/env python3
"""Paper 3 Gate 2B-Fair: Matched-Grid Controls on 1.3B Un-Reset Basque + 1.3B English 8k (n=6).

Resolves two critical verification gaps in p3_gate2b_basque8k_stitch_gpu.py:
  Part A (Fair LR-Grid Control on 48L Mamba-2-1.3B Un-Reset 8k Basque, n=10):
    Paper 2's dev grid for TBPTT-w32 and 0-hop RightLoRA was [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3]
    (without 1.5e-3), whereas p3_gate2b added 1.5e-3 ONLY for Stitch-w32!
    Here we run BOTH:
      1. Exact original Paper 2 grid: Stitch-w32 @ 2.0e-3 (its best on Paper 2's grid) vs locked
         TBPTT-w32 @ 2.0e-3 and 0-hop @ 2.0e-3 on all n=10 Basque articles.
      2. Expanded grid including 1.5e-3 for ALL arms: check TBPTT-w32 @ 1.5e-3 and 0-hop @ 1.5e-3
         on dev_wiki_eu_ai, and run any arm where 1.5e-3 beats 2.0e-3 on all n=10 Basque articles!

  Part B (48L Mamba-2-1.3B English Technical & Codebase 8k Streaming, n=1 dev + n=6 held-out):
    Tests Stitch-w32 on Paper 2's EXACT English 8k corpus (where TBPTT-w32 beat 0-hop 5/6:
    9.89 vs 10.55 PPL) using the IDENTICAL Paper 2 dev grid [2e-4, 5e-4, 1e-3, 2e-3, 3e-3]
    on dev_arxiv_2501_00663 (Titans LaTeX), then all n=6 held-out streams.

Outputs:
  - results/p3_gate2b_fair_controls_and_en8k.json
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F

torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import v7_gpu_1b_live_adapt as base
import v7_r3_w32_baselines as r3
import p3_gate2b_basque8k_stitch_gpu as g2b

DATA_DIR = REPO_ROOT / "data" / "pretrained_v7"
EN_DIR = DATA_DIR / "datasets"
PRIOR_1B_EU = REPO_ROOT / "results" / "v7_gpu_1b_live_adapt.json"
PRIOR_1B_EN = REPO_ROOT / "results" / "v7_gpu_1b_en_and_ckpt.json"
PRIOR_P3_G2B = REPO_ROOT / "results" / "p3_gate2b_basque8k_stitch_gpu.json"
OUT_JSON = REPO_ROOT / "results" / "p3_gate2b_fair_controls_and_en8k.json"

T_LEN = 8192
RANK = 8
ALPHA = 8.0
ACCUM = 32
GRAD_CLIP = 5.0
DEV_SEED = 35001


def paired_stats_n(cand: List[float], ref: List[float]) -> Dict[str, Any]:
    diff = np.array(cand) - np.array(ref)
    mean_diff = float(diff.mean())
    n = len(diff)
    wins = int(np.sum(diff < 0.0))
    t_stat, p_t = stats.ttest_rel(cand, ref)
    try:
        _, p_w = stats.wilcoxon(diff, alternative="two-sided", method="exact")
    except Exception:
        p_w = float("nan")
    dz = float(mean_diff / (diff.std(ddof=1) + 1e-12))
    return {
        "n": n,
        "mean_diff_nats": round(mean_diff, 5),
        "wins": wins,
        "cohen_dz": round(dz, 3),
        "p_t": float(p_t),
        "p_wilcoxon": float(p_w),
    }


def run_1b_baseline_stream(
    toks: Sequence[int],
    model: Dict[str, Any],
    arm: str,  # "tbptt_w32" or "rightlora_xi"
    lr: float,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Run Paper 2's exact 1.3B un-reset TBPTT-w32 or 0-hop RightLoRA via v7_gpu_1b_live_adapt."""
    res = base.run_live_gpu_stream(
        toks=toks,
        n_bytes=1,
        model=model,
        arm=arm,
        lr=lr,
        seed=seed,
        device=device,
        accum=ACCUM,
        grad_clip=GRAD_CLIP,
    )
    return {
        "overall_nll": float(res["overall_nll"]),
        "overall_ppl": float(res["overall_ppl"]),
        "h1_nll": float(res["h1_nll"]),
        "h2_nll": float(res["h2_nll"]),
        "q1_nll": float(res["q1_nll"]),
        "q2_nll": float(res["q2_nll"]),
        "q3_nll": float(res["q3_nll"]),
        "q4_nll": float(res["q4_nll"]),
        "q4_ppl": float(res["q4_ppl"]),
        "wall_s": round(float(res["wall_time_s"]), 3),
        "tok_s": round(float(res["tok_per_s"]), 1),
        "peak_alloc_mib": round(float(res["peak_vram_allocated_mib"]), 2),
        "finite": bool(res["finite"]),
    }


def load_english_corpus() -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Dict[str, List[float]]]]:
    d_en = json.loads(PRIOR_1B_EN.read_text(encoding="utf-8"))
    manifest = d_en["english_corpus_manifest"]
    tok = base.SimpleGPTNeoXTokenizer(base.MAMBA2_TOK)

    def get_toks(filename: str) -> List[int]:
        txt = (EN_DIR / filename).read_text(encoding="utf-8", errors="ignore")
        ids = tok.encode(txt)
        assert len(ids) >= T_LEN + 1, f"{filename} too short: {len(ids)}"
        return ids[: T_LEN + 1]

    dev_doc = dict(manifest["dev_doc"])
    dev_doc["toks"] = get_toks(dev_doc["filename"])

    held_out = []
    slugs = []
    for entry in manifest["held_out_docs"]:
        e = dict(entry)
        e["toks"] = get_toks(entry["filename"])
        held_out.append(e)
        slugs.append(entry["slug"])

    raw = d_en["part2_english_technical_streaming"]["raw_held_out_runs"]
    locked_en: Dict[str, Dict[str, List[float]]] = {}
    for arm in ("frozen", "d0_online", "tbptt_w32", "rightlora_xi"):
        by_slug = {r["slug"]: r for r in raw if r["arm"] == arm}
        locked_en[arm] = {
            k: [float(by_slug[s][k]) for s in slugs]
            for k in ("overall_nll", "q1_nll", "h1_nll", "h2_nll", "q4_nll")
        }
    return dev_doc, held_out, locked_en


def main():
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.92, device)
    t_all = time.perf_counter()

    model_1b = base.load_mamba2_1b_gpu_mixed(device)
    dev_eu, test_eu = g2b.load_eu_articles()
    eu_slugs = [a["slug"] for a in test_eu]
    locked_eu = g2b.load_paper2_locked_nlls(eu_slugs)
    p3_g2b = json.loads(PRIOR_P3_G2B.read_text(encoding="utf-8"))
    stitch_15_rows = p3_g2b["part2_1b"]["unreset_stitch_w32"]["held_out"]["articles"]
    stitch_15_by_slug = {r["slug"]: r for r in stitch_15_rows}
    stitch_15_nlls = {
        k: [float(stitch_15_by_slug[s][k]) for s in eu_slugs]
        for k in ("overall_nll", "q1_nll", "h1_nll", "h2_nll", "q4_nll")
    }

    out: Dict[str, Any] = {"device": torch.cuda.get_device_name(0), "part_a_basque_fair_control": {}, "part_b_english_8k": {}}

    # =========================================================================
    # Part A: Fair Matched-Grid Control on 1.3B Un-Reset Basque
    # =========================================================================
    print("=====================================================================")
    print("Part A: Fair Matched-Grid Control on 48L Mamba-2-1.3B Un-Reset Basque")
    print("=====================================================================")

    # 1. Check TBPTT-w32 @ 1.5e-3 and 0-hop @ 1.5e-3 on dev_wiki_eu_ai
    dev_w32_15 = run_1b_baseline_stream(dev_eu, model_1b, "tbptt_w32", 1.5e-3, DEV_SEED, device)
    dev_0h_15 = run_1b_baseline_stream(dev_eu, model_1b, "rightlora_xi", 1.5e-3, DEV_SEED, device)
    print(f"  Dev check @ lr=1.5e-3:")
    print(f"    TBPTT-w32    @ 1.5e-3: dev_nll={dev_w32_15['overall_nll']:.5f} (vs Paper 2 2.0e-3: 3.11140, 1.0e-3: 3.11240)")
    print(f"    0-hop Xi     @ 1.5e-3: dev_nll={dev_0h_15['overall_nll']:.5f} (vs Paper 2 2.0e-3: 3.15510, 1.0e-3: 3.19600)")
    print(f"    Stitch-w32   @ 1.5e-3: dev_nll=3.06598 (vs 2.0e-3: 3.07881)")
    out["part_a_basque_fair_control"]["dev_1p5e3"] = {"tbptt_w32": dev_w32_15, "rightlora_xi": dev_0h_15}

    # 2. Run TBPTT-w32 @ 1.5e-3 on all n=10 held-out Basque articles (apples-to-apples matched lr=1.5e-3!)
    print("\n  [Held-Out n=10: TBPTT-w32 @ lr=1.5e-3 (matched expanded grid)]")
    w32_15_rows = []
    for art in test_eu:
        r = run_1b_baseline_stream(art["toks"], model_1b, "tbptt_w32", 1.5e-3, art["seed"], device)
        r["slug"] = art["slug"]
        w32_15_rows.append(r)
    w32_15_nlls = {k: [r[k] for r in w32_15_rows] for k in ("overall_nll", "q1_nll", "h1_nll", "h2_nll", "q4_nll")}
    w32_15_ppl = float(np.mean([r["overall_ppl"] for r in w32_15_rows]))
    st15_vs_w32_15 = {k: paired_stats_n(stitch_15_nlls[k], w32_15_nlls[k]) for k in ("overall_nll", "q1_nll", "h1_nll", "h2_nll", "q4_nll")}
    print(
        f"    TBPTT-w32 @ 1.5e-3 MEAN PPL = {w32_15_ppl:.2f} (NLL={np.mean(w32_15_nlls['overall_nll']):.4f}, "
        f"Q1={np.mean(w32_15_nlls['q1_nll']):.4f}, H2={np.mean(w32_15_nlls['h2_nll']):.4f}, Q4_PPL={np.mean([r['q4_ppl'] for r in w32_15_rows]):.2f})"
    )
    print(
        f"    Stitch-w32 @ 1.5e-3 (27.65 PPL) vs TBPTT-w32 @ 1.5e-3 ({w32_15_ppl:.2f} PPL): "
        f"overall={st15_vs_w32_15['overall_nll']['mean_diff_nats']:+.4f} nats ({st15_vs_w32_15['overall_nll']['wins']}/10, "
        f"p_t={st15_vs_w32_15['overall_nll']['p_t']:.2e}, p_w={st15_vs_w32_15['overall_nll']['p_wilcoxon']:.4f}) | "
        f"H2={st15_vs_w32_15['h2_nll']['wins']}/10 (p={st15_vs_w32_15['h2_nll']['p_t']:.2e}) | "
        f"Q4={st15_vs_w32_15['q4_nll']['wins']}/10 (p={st15_vs_w32_15['q4_nll']['p_t']:.2e})"
    )
    out["part_a_basque_fair_control"]["tbptt_w32_1p5e3"] = {
        "mean_overall_nll": round(float(np.mean(w32_15_nlls["overall_nll"])), 5),
        "mean_overall_ppl": round(w32_15_ppl, 2),
        "mean_q1_nll": round(float(np.mean(w32_15_nlls["q1_nll"])), 5),
        "mean_h2_nll": round(float(np.mean(w32_15_nlls["h2_nll"])), 5),
        "mean_q4_ppl": round(float(np.mean([r["q4_ppl"] for r in w32_15_rows])), 2),
        "stitch_1p5e3_vs_tbptt_1p5e3": st15_vs_w32_15,
        "articles": w32_15_rows,
    }

    # 3. Also run 0-hop @ 1.5e-3 if it beat 2.0e-3 on dev (3.15510), AND run Stitch-w32 @ 2.0e-3 (exact Paper 2 grid!)
    if dev_0h_15["overall_nll"] < 3.15510:
        print("\n  [Held-Out n=10: 0-hop RightLoRA @ lr=1.5e-3 (beat 2.0e-3 on dev!)]")
        oh_15_rows = []
        for art in test_eu:
            r = run_1b_baseline_stream(art["toks"], model_1b, "rightlora_xi", 1.5e-3, art["seed"], device)
            r["slug"] = art["slug"]
            oh_15_rows.append(r)
        oh_15_nlls = {k: [r[k] for r in oh_15_rows] for k in ("overall_nll", "q1_nll", "h1_nll", "h2_nll", "q4_nll")}
        oh_15_ppl = float(np.mean([r["overall_ppl"] for r in oh_15_rows]))
        st15_vs_0h_15 = {k: paired_stats_n(stitch_15_nlls[k], oh_15_nlls[k]) for k in ("overall_nll", "q1_nll", "h1_nll", "h2_nll", "q4_nll")}
        print(
            f"    0-hop @ 1.5e-3 MEAN PPL = {oh_15_ppl:.2f} (NLL={np.mean(oh_15_nlls['overall_nll']):.4f}) | "
            f"Stitch@1.5e-3 vs 0-hop@1.5e-3: {st15_vs_0h_15['overall_nll']['mean_diff_nats']:+.4f} nats "
            f"({st15_vs_0h_15['overall_nll']['wins']}/10, p_t={st15_vs_0h_15['overall_nll']['p_t']:.2e})"
        )
        out["part_a_basque_fair_control"]["rightlora_0hop_1p5e3"] = {
            "mean_overall_nll": round(float(np.mean(oh_15_nlls["overall_nll"])), 5),
            "mean_overall_ppl": round(oh_15_ppl, 2),
            "stitch_1p5e3_vs_0hop_1p5e3": st15_vs_0h_15,
            "articles": oh_15_rows,
        }

    print("\n  [Held-Out n=10: Stitch-w32 @ lr=2.0e-3 (EXACT Paper 2 original grid)]")
    st20_rows = []
    for art in test_eu:
        r = g2b.run_stitch_stream(art["toks"], model_1b, lr=2.0e-3, seed=art["seed"], device=device, is_1b=True, window=32, reset_every=0)
        r["slug"] = art["slug"]
        st20_rows.append(r)
    st20_nlls = {k: [r[k] for r in st20_rows] for k in ("overall_nll", "q1_nll", "h1_nll", "h2_nll", "q4_nll")}
    st20_ppl = float(np.mean([r["overall_ppl"] for r in st20_rows]))
    st20_vs_0h = {k: paired_stats_n(st20_nlls[k], locked_eu["1b_unreset_0hop"][k]) for k in ("overall_nll", "q1_nll", "h1_nll", "h2_nll", "q4_nll")}
    st20_vs_w32 = {k: paired_stats_n(st20_nlls[k], locked_eu["1b_unreset_w32"][k]) for k in ("overall_nll", "q1_nll", "h1_nll", "h2_nll", "q4_nll")}
    print(
        f"    Stitch-w32 @ 2.0e-3 MEAN PPL = {st20_ppl:.2f} (NLL={np.mean(st20_nlls['overall_nll']):.4f}, "
        f"Q1={np.mean(st20_nlls['q1_nll']):.4f}, H2={np.mean(st20_nlls['h2_nll']):.4f}, Q4_PPL={np.mean([r['q4_ppl'] for r in st20_rows]):.2f})"
    )
    print(
        f"    vs locked 0-hop @ 2.0e-3 (28.88 PPL): {st20_vs_0h['overall_nll']['mean_diff_nats']:+.4f} nats "
        f"({st20_vs_0h['overall_nll']['wins']}/10, p_t={st20_vs_0h['overall_nll']['p_t']:.2e}, p_w={st20_vs_0h['overall_nll']['p_wilcoxon']:.4f})"
    )
    print(
        f"    vs locked TBPTT-w32 @ 2.0e-3 (28.47 PPL): {st20_vs_w32['overall_nll']['mean_diff_nats']:+.4f} nats "
        f"({st20_vs_w32['overall_nll']['wins']}/10, p_t={st20_vs_w32['overall_nll']['p_t']:.2e}, p_w={st20_vs_w32['overall_nll']['p_wilcoxon']:.4f})"
    )
    out["part_a_basque_fair_control"]["stitch_w32_2p0e3"] = {
        "mean_overall_nll": round(float(np.mean(st20_nlls["overall_nll"])), 5),
        "mean_overall_ppl": round(st20_ppl, 2),
        "mean_q1_nll": round(float(np.mean(st20_nlls["q1_nll"])), 5),
        "mean_h2_nll": round(float(np.mean(st20_nlls["h2_nll"])), 5),
        "mean_q4_ppl": round(float(np.mean([r["q4_ppl"] for r in st20_rows])), 2),
        "vs_locked_0hop_2p0e3": st20_vs_0h,
        "vs_locked_tbptt_w32_2p0e3": st20_vs_w32,
        "articles": st20_rows,
    }

    # Incremental save after Part A
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # =========================================================================
    # Part B: 48L Mamba-2-1.3B English Technical & Codebase 8k (n=6)
    # =========================================================================
    print("\n=====================================================================")
    print("Part B: 48L Mamba-2-1.3B English Technical & Codebase 8k (n=6)")
    print("=====================================================================")
    dev_en, held_en, locked_en = load_english_corpus()
    # Exact Paper 2 English dev grid: [2e-4, 5e-4, 1e-3, 2e-3, 3e-3]
    lr_en, grid_en = g2b.sweep_dev_lr(
        dev_en["toks"], model_1b, device, [2e-4, 5e-4, 1e-3, 2e-3, 3e-3],
        is_1b=True, window=32, reset_every=0, label="1.3B Stitch-w32 English 8k",
    )
    en_rows = []
    for doc in held_en:
        r = g2b.run_stitch_stream(doc["toks"], model_1b, lr=lr_en, seed=int(doc["seed"]), device=device, is_1b=True, window=32, reset_every=0)
        r["slug"] = doc["slug"]
        r["domain"] = doc["domain"]
        en_rows.append(r)
        print(f"    {doc['slug']:24s} ({doc['domain']:16s}): NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:5.2f}, Q4_PPL={r['q4_ppl']:5.2f})")

    en_nlls = {k: [r[k] for r in en_rows] for k in ("overall_nll", "q1_nll", "h1_nll", "h2_nll", "q4_nll")}
    en_ppl = float(np.mean([r["overall_ppl"] for r in en_rows]))
    en_vs_0h = {k: paired_stats_n(en_nlls[k], locked_en["rightlora_xi"][k]) for k in ("overall_nll", "q1_nll", "h1_nll", "h2_nll", "q4_nll")}
    en_vs_w32 = {k: paired_stats_n(en_nlls[k], locked_en["tbptt_w32"][k]) for k in ("overall_nll", "q1_nll", "h1_nll", "h2_nll", "q4_nll")}
    en_vs_frz = {k: paired_stats_n(en_nlls[k], locked_en["frozen"][k]) for k in ("overall_nll", "q1_nll", "h1_nll", "h2_nll", "q4_nll")}

    print(
        f"\n  English 8k (n=6) Stitch-w32 (lr={lr_en:.1e}): MEAN NLL={np.mean(en_nlls['overall_nll']):.4f}, PPL={en_ppl:.2f}, "
        f"Q1={np.mean(en_nlls['q1_nll']):.4f}, H2={np.mean(en_nlls['h2_nll']):.4f}, Q4_PPL={np.mean([r['q4_ppl'] for r in en_rows]):.2f}"
    )
    print(
        f"    vs locked 0-hop (2.3035 / 10.55 PPL): {en_vs_0h['overall_nll']['mean_diff_nats']:+.4f} nats "
        f"({en_vs_0h['overall_nll']['wins']}/6, p_t={en_vs_0h['overall_nll']['p_t']:.3f}, p_w={en_vs_0h['overall_nll']['p_wilcoxon']:.4f})"
    )
    print(
        f"    vs locked TBPTT-w32 (2.2278 / 9.89 PPL): {en_vs_w32['overall_nll']['mean_diff_nats']:+.4f} nats "
        f"({en_vs_w32['overall_nll']['wins']}/6, p_t={en_vs_w32['overall_nll']['p_t']:.3f}, p_w={en_vs_w32['overall_nll']['p_wilcoxon']:.4f})"
    )

    out["part_b_english_8k"] = {
        "dev_grid": grid_en,
        "selected_lr": lr_en,
        "mean_overall_nll": round(float(np.mean(en_nlls["overall_nll"])), 5),
        "mean_overall_ppl": round(en_ppl, 2),
        "mean_q1_nll": round(float(np.mean(en_nlls["q1_nll"])), 5),
        "mean_h1_nll": round(float(np.mean(en_nlls["h1_nll"])), 5),
        "mean_h2_nll": round(float(np.mean(en_nlls["h2_nll"])), 5),
        "mean_q4_nll": round(float(np.mean(en_nlls["q4_nll"])), 5),
        "mean_q4_ppl": round(float(np.mean([r["q4_ppl"] for r in en_rows])), 2),
        "mean_peak_alloc_mib": round(float(np.mean([r["peak_alloc_mib"] for r in en_rows])), 2),
        "mean_tok_s": round(float(np.mean([r["tok_s"] for r in en_rows])), 1),
        "vs_locked_0hop": en_vs_0h,
        "vs_locked_tbptt_w32": en_vs_w32,
        "vs_locked_frozen": en_vs_frz,
        "docs": en_rows,
    }

    out["wall_s"] = round(time.perf_counter() - t_all, 2)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Part A + Part B results to {OUT_JSON} in {out['wall_s']}s.")


if __name__ == "__main__":
    main()

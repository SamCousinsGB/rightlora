#!/usr/bin/env python3
"""Paper 3 Shot A Gate 2: Fair lr=5e-4 Controls, Mid-Stream Diagnostic, and O(1) Consolidation on 32k Stream.

Runs on the EXACT same 32,768-token Linux C + Needles stream and 48L Mamba-2-1.3B as Gate 1:
  Part A (Fair LR-Matched Controls + Mid-Stream t=16,384 Diagnostic):
    1. rightlora_0hop @ lr=5e-4 (apples-to-apples vs stitch_w32 @ 5e-4)
    2. tbptt_w32      @ lr=5e-4 (apples-to-apples vs stitch_w32 @ 5e-4)
    3. stitch_w32     @ lr=1.5e-3 WITH mid-stream reset eval at t=16,384 (separates under-writing vs tail forgetting!)

  Part B (Fixed Principled O(1)-in-T Online Consolidation Mechanisms, strictly post-step decoupled):
    - Compute tempered diagonal English Fisher F_tilde (fisher_power=0.5, clip=10.0, mean=1.0) ONCE on
      disjoint 2,048-token `wikitext2_valid.txt` (~24 MiB, O(1) in T, zero replay tokens!).
    4. stitch_l2_1p5e3             (plain proximal L2 decay wd=0.005 — isotropic baseline control)
    5. stitch_xi_damp_1p5e3        (Xi-staleness damping ablation, xi_staleness_beta=1.0)
    6. stitch_fisher_prox_1p5e3    (Decoupled proximal Fisher EWC, ewc_lambda=0.005 matched to L2 wd=0.005!)
    7. stitch_fisher_orth_1p5e3    (Decoupled orthogonal Fisher trust-region gating, gamma=2.0, zero decay!)
    8. stitch_fisher_orth_3e3      (Orthogonal Fisher trust-region gating at aggressive lr=3e-3, gamma=4.0, ewc=0.001)
    9. stitch_cls_multiscale       (Genuine Fast/Slow shared-Xi CLS: fast lr=1.5e-3 wd=0.03 + slow lr=5e-4 orth gamma=2.0)
   10. stitch_surp_ring64_unsup    (Fixed 100% unsupervised O(1) 64-tok rolling-window consolidation, tau=9.5, full-window anchor + orth Fisher)
   11. stitch_oracle_needle_cons   (Diagnostic upper-bound: O(1) 64-tok local consolidation on ONLY true needle spans, zero replay!)

Outputs:
  - results/p3_shota_gate2_32k.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import torch

torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import v7_gpu_1b_live_adapt as base
import v7_r3_w32_baselines as r3
import p3_infinite_memory as infmem

DATA_DIR = REPO_ROOT / "data" / "pretrained_v7" / "datasets"
OUT_JSON = REPO_ROOT / "results" / "p3_shota_gate2_32k.json"
GATE1_JSON = REPO_ROOT / "results" / "p3_shota_gate1.json"

T_STREAM = 32768
SEED = 42001


def fmt_ev(ev: Dict[str, Any], frozen_wiki: float) -> str:
    s_ex = ev["single_1x_needles"]["exact_prompt"]
    s_pa = ev["single_1x_needles"]["para_prompt"]
    m_ex = ev["early_multi_needles"]["exact_prompt"]
    m_pa = ev["early_multi_needles"]["para_prompt"]
    e_ppl = ev["early_stream_2k"]["ppl"]
    w_ppl = ev["wikitext2_4k"]["ppl"]
    w_pct = 100.0 * (w_ppl - frozen_wiki) / frozen_wiki
    return (
        f"1x[ex={s_ex['exact_match_pct']:4.1f}%/top5={s_ex['top5_pct']:4.1f}%/nll={s_ex['mean_ans_nll']:.2f}, pa={s_pa['exact_match_pct']:4.1f}%] | "
        f"Early5x[ex={m_ex['exact_match_pct']:5.1f}%/1st={m_ex['first_match_pct']:5.1f}%/top5={m_ex['top5_pct']:5.1f}%/nll={m_ex['mean_ans_nll']:.2f}/p0={m_ex['mean_first_prob']:.3f}, "
        f"pa={m_pa['exact_match_pct']:4.1f}%/nll={m_pa['mean_ans_nll']:.2f}] | "
        f"Early2k={e_ppl:.2f} | Wiki2={w_ppl:.2f} ({w_pct:+.1f}%)"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-controls", action="store_true", help="Reuse unchanged Gate 2 controls from existing JSON.")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.92, device)
    t_all = time.perf_counter()

    tok = base.SimpleGPTNeoXTokenizer(base.MAMBA2_TOK)
    s_needles, m_needles = infmem.build_needle_suite(tok)

    sched_ids = tok.encode((DATA_DIR / "linux_sched_core.c").read_text(encoding="utf-8", errors="ignore"))
    mm_ids = tok.encode((DATA_DIR / "linux_mm_memory.c").read_text(encoding="utf-8", errors="ignore"))
    bg_ids = sched_ids[:17000] + mm_ids[:25000]

    wiki_test_ids = tok.encode((DATA_DIR / "wikitext2_test.txt").read_text(encoding="utf-8", errors="ignore"))[:4097]
    wiki_valid_ids = tok.encode((DATA_DIR / "wikitext2_valid.txt").read_text(encoding="utf-8", errors="ignore"))[:2049]

    stream_toks, pos_map = infmem.build_stream_with_needles(
        bg_ids, T_STREAM, s_needles, m_needles, multi_repeats=5, multi_max_pos=16384
    )
    early_2k_toks = stream_toks[:2049]

    # Build exact needle spans (start, end) strictly for the diagnostic oracle capacity upper-bound arm
    needle_len_map = {nd.needle_id: len(nd.statement_ids) for nd in (s_needles + m_needles)}
    oracle_spans: List[Tuple[int, int]] = []
    for nid, ps in pos_map.items():
        nlen = needle_len_map[nid]
        for p in ps:
            oracle_spans.append((p, p + nlen))
    oracle_spans.sort()

    g1 = json.loads(GATE1_JSON.read_text(encoding="utf-8"))
    frozen_wiki = float(g1["part2_32k_arms"]["frozen"]["post_reset_eval"]["wikitext2_4k"]["ppl"])

    prev_arms: Dict[str, Any] = {}
    if args.reuse_controls and OUT_JSON.exists():
        prev_data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        for keep_k in ("rightlora_0hop_5e4", "tbptt_w32_5e4", "stitch_w32_1p5e3_ckpt16k", "stitch_l2_1p5e3", "stitch_xi_damp_1p5e3"):
            if keep_k in prev_data.get("arms", {}):
                prev_arms[keep_k] = prev_data["arms"][keep_k]
        print(f"Loaded {len(prev_arms)} unchanged baseline control arms from existing {OUT_JSON.name}.")

    print(f"Loading 48L Mamba-2-1.3B on {torch.cuda.get_device_name(0)}...")
    model = base.load_mamba2_1b_gpu_mixed(device)

    out: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "T_stream": T_STREAM,
        "frozen_wiki_ppl": frozen_wiki,
        "fisher_calib": {},
        "arms": dict(prev_arms),
    }

    # Compute tempered diagonal English Fisher (fisher_power=0.5, clip=10.0) on disjoint wikitext2_valid.txt
    print("\nComputing tempered diagonal English Fisher (p=0.5, clip=10.0) on 2,048 tokens of wikitext2_valid.txt...")
    t_f = time.perf_counter()
    ads_tpl_r8 = base.build_adapters(seed=SEED, device=device, rank=8, alpha=8.0, init_A_std=0.0, require_A_grad=False)
    fisher_r8 = infmem.compute_english_fisher_diagonal_1b(
        wiki_valid_ids, model, ads_tpl_r8, device, window=32, fisher_power=0.5, fisher_clip=10.0
    )
    del ads_tpl_r8
    r3.clear_gpu(device)
    f_wall = round(time.perf_counter() - t_f, 2)
    f8_mib = sum(f.numel() * f.element_size() for f in fisher_r8) / (1024.0 ** 2)
    f_all = torch.cat([f.reshape(-1) for f in fisher_r8])
    f_stats = {
        "mean": round(float(f_all.mean().item()), 4),
        "p50": round(float(torch.quantile(f_all, 0.5).item()), 4),
        "p90": round(float(torch.quantile(f_all, 0.9).item()), 4),
        "p99": round(float(torch.quantile(f_all, 0.99).item()), 4),
        "max": round(float(f_all.max().item()), 4),
    }
    del f_all
    print(f"  Fisher computed in {f_wall}s (rank8={f8_mib:.1f} MiB, stats={f_stats}).")
    out["fisher_calib"] = {
        "calib_tokens": 2048,
        "fisher_power": 0.5,
        "fisher_clip": 10.0,
        "wall_s": f_wall,
        "rank8_mib": round(f8_mib, 2),
        "stats": f_stats,
    }

    def make_ckpt_fn():
        def fn(tok_done, ads, ads_slow):
            ev = infmem.evaluate_post_reset_full(
                s_needles, m_needles, early_2k_toks, wiki_test_ids, model, device, ads=ads, ads_slow=ads_slow
            )
            print(f"      [MID-STREAM CKPT @ t={tok_done}] {fmt_ev(ev, frozen_wiki)}")
            return ev
        return fn

    configs = [
        # Part A: Fair lr=5e-4 baseline controls + mid-stream diagnostic + isotropic L2 / Xi-damping
        ("rightlora_0hop_5e4", dict(arm="rightlora_0hop", lr=5e-4, rank=8, alpha=8.0)),
        ("tbptt_w32_5e4", dict(arm="tbptt_w32", lr=5e-4, rank=8, alpha=8.0)),
        ("stitch_w32_1p5e3_ckpt16k", dict(arm="stitch_w32", lr=1.5e-3, rank=8, alpha=8.0, checkpoint_toks=[16384], checkpoint_fn=make_ckpt_fn())),
        ("stitch_l2_1p5e3", dict(arm="stitch_w32", lr=1.5e-3, rank=8, alpha=8.0, weight_decay=0.005)),
        ("stitch_xi_damp_1p5e3", dict(arm="stitch_w32", lr=1.5e-3, rank=8, alpha=8.0, xi_staleness_beta=1.0)),
        # Part B: FIXED Principled O(1)-in-T Consolidation Mechanisms (post-step decoupled!)
        (
            "stitch_fisher_prox_1p5e3",
            dict(arm="stitch_w32", lr=1.5e-3, rank=8, alpha=8.0, ewc_lambda=0.005, fisher_diag=fisher_r8),
        ),
        (
            "stitch_fisher_orth_1p5e3",
            dict(arm="stitch_w32", lr=1.5e-3, rank=8, alpha=8.0, fisher_gate_gamma=2.0, fisher_diag=fisher_r8),
        ),
        (
            "stitch_fisher_orth_3e3",
            dict(
                arm="stitch_w32", lr=3.0e-3, rank=8, alpha=8.0,
                fisher_gate_gamma=4.0, ewc_lambda=0.001, fisher_diag=fisher_r8,
                checkpoint_toks=[16384], checkpoint_fn=make_ckpt_fn(),
            ),
        ),
        (
            "stitch_cls_multiscale",
            dict(
                arm="stitch_cls", lr=1.5e-3, rank=8, alpha=8.0,
                cls_slow_lr_mult=0.35, cls_fast_wd=0.03, cls_slow_wd=0.0,
                fisher_gate_gamma=2.0, ewc_lambda=0.001, fisher_diag=fisher_r8,
                checkpoint_toks=[16384], checkpoint_fn=make_ckpt_fn(),
            ),
        ),
        (
            "stitch_surp_ring64_unsup",
            dict(
                arm="stitch_w32", lr=5e-4, rank=8, alpha=8.0,
                fisher_gate_gamma=2.0, fisher_diag=fisher_r8,
                surprise_cons_steps=3, surprise_cons_tau=9.5, surprise_cons_lr=1.5e-3,
                surprise_cons_target="main", surprise_cons_ring_len=64, surprise_cons_hi_weight=3.0,
            ),
        ),
        (
            "stitch_oracle_needle_cons",
            dict(
                arm="stitch_w32", lr=5e-4, rank=8, alpha=8.0,
                fisher_gate_gamma=2.0, fisher_diag=fisher_r8,
                surprise_cons_steps=5, surprise_cons_lr=3.0e-3,
                surprise_cons_target="main", surprise_cons_ring_len=64, surprise_cons_hi_weight=5.0,
                surprise_cons_oracle_spans=oracle_spans,
                checkpoint_toks=[16384], checkpoint_fn=make_ckpt_fn(),
            ),
        ),
    ]

    for label, kw in configs:
        if label in prev_arms:
            print(f"\n  >>> [REUSED] {label} (unchanged control)")
            continue
        print(f"\n  >>> Running {label} ...", flush=True)
        res = infmem.run_infinite_stream_1b(stream_toks, model, seed=SEED, device=device, return_adapters=True, **kw)
        ads = res.pop("_ads")
        ads_slow = res.pop("_ads_slow")

        post_ev = infmem.evaluate_post_reset_full(
            s_needles, m_needles, early_2k_toks, wiki_test_ids, model, device, ads=ads, ads_slow=ads_slow
        )
        slow_only_ev = None
        if ads_slow is not None:
            slow_only_ev = infmem.evaluate_post_reset_full(
                s_needles, m_needles, early_2k_toks, wiki_test_ids, model, device, ads=None, ads_slow=ads_slow
            )

        del ads, ads_slow
        r3.clear_gpu(device)

        res["post_reset_eval"] = post_ev
        if slow_only_ev is not None:
            res["post_reset_eval_slow_only"] = slow_only_ev
        out["arms"][label] = res
        OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

        cs = res["cons_stats"]
        last_n = res["norm_trace"][-1] if res["norm_trace"] else {}
        print(
            f"      STREAM 32k: PPL={res['overall_ppl']:.3f} (NLL={res['overall_nll']:.4f}, "
            f"H1={res['h1_nll']:.4f}, H2={res['h2_nll']:.4f}, Q4={res['q_nlls'][3]:.4f}) | "
            f"VRAM={res['peak_alloc_mib']:.1f} MiB | {res['tok_s']:.0f} tok/s | norm={last_n}",
            flush=True,
        )
        if cs["chunks_triggered"] > 0:
            print(
                f"      CONSOLIDATION TRIGGERS: {cs['chunks_triggered']}/{cs['total_chunks']} chunks ({cs['chunk_trigger_pct']}%), "
                f"{cs['tokens_triggered']}/{T_STREAM} toks ({cs['token_trigger_pct']}%)",
                flush=True,
            )
        print(f"      POST-RESET (FULL): {fmt_ev(post_ev, frozen_wiki)}", flush=True)
        if slow_only_ev is not None:
            print(f"      POST-RESET (SLOW): {fmt_ev(slow_only_ev, frozen_wiki)}", flush=True)

    out["wall_s"] = round(time.perf_counter() - t_all, 2)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    del model, fisher_r8
    r3.clear_gpu(device)
    print(f"\nSaved FIXED Shot A Gate 2 results to {OUT_JSON} in {out['wall_s']}s.", flush=True)


if __name__ == "__main__":
    main()

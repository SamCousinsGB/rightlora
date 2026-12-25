#!/usr/bin/env python3
"""Paper 3 Shot A Gate 3: 65,536-Token 4-Domain Infinite-Horizon Streams (2 Disjoint Streams) on 48L Mamba-2-1.3B.

Tests flat O(1) VRAM scaling (8k -> 32k -> 65,536 tokens, 2,048 updates), 4-domain streaming
stability, post-reset retention across 49,152+ intervening multi-domain tokens, and general
English WikiText-2 forgetting across TWO completely disjoint 65,536-token 4-domain streams:

  Stream 1 (SEED=64001): linux_sched_core.c -> linux_mm_memory.c -> arxiv_2501_12948.tex -> cpython_decimal.py
  Stream 2 (SEED=64002): sqlite3_shell.c    -> arxiv_2502_01563.tex -> cpython_typing.py -> picorv32.v (Verilog!)

Contenders on BOTH streams:
  1. frozen
  2. rightlora_0hop @ lr=5e-4
  3. tbptt_w32      @ lr=5e-4
  4. stitch_w32     @ lr=5e-4
  5. stitch_fisher_orth @ lr=1.5e-3 (Fixed decoupled orthogonal Fisher trust-region gating, gamma=2.0!)

Outputs:
  - results/p3_shota_gate3_64k.json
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
OUT_JSON = REPO_ROOT / "results" / "p3_shota_gate3_64k.json"

T_STREAM = 65536
SEED = 64001


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-stream1", action="store_true", help="Reuse unchanged Stream 1 baseline arms from existing JSON.")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.92, device)
    t_all = time.perf_counter()

    tok = base.SimpleGPTNeoXTokenizer(base.MAMBA2_TOK)
    s_needles, m_needles = infmem.build_needle_suite(tok)

    wiki_test_ids = tok.encode((DATA_DIR / "wikitext2_test.txt").read_text(encoding="utf-8", errors="ignore"))[:4097]
    wiki_valid_ids = tok.encode((DATA_DIR / "wikitext2_valid.txt").read_text(encoding="utf-8", errors="ignore"))[:2049]

    def build_domain_stream(files: List[Tuple[str, int]]) -> Tuple[List[int], Dict[str, List[int]], int]:
        bg: List[int] = []
        for fn, n_take in files:
            bg.extend(tok.encode((DATA_DIR / fn).read_text(encoding="utf-8", errors="ignore"))[:n_take])
        assert len(bg) >= T_STREAM + 2000
        st_toks, pmap = infmem.build_stream_with_needles(
            bg, T_STREAM, s_needles, m_needles, multi_repeats=5, multi_max_pos=16384
        )
        max_ep = max(max(pmap[n.needle_id]) for n in m_needles)
        return st_toks, pmap, max_ep

    s1_files = [
        ("linux_sched_core.c", 17000),
        ("linux_mm_memory.c", 17000),
        ("arxiv_2501_12948.tex", 17000),
        ("cpython_decimal.py", 20000),
    ]
    s2_files = [
        ("sqlite3_shell.c", 17000),
        ("arxiv_2502_01563.tex", 17000),
        ("cpython_typing.py", 17000),
        ("picorv32.v", 20000),
    ]

    prev_s1_arms: Dict[str, Any] = {}
    if args.reuse_stream1 and OUT_JSON.exists():
        prev_d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        for k in ("frozen_64k", "rightlora_0hop_5e4_64k", "tbptt_w32_5e4_64k", "stitch_w32_5e4_64k"):
            if k in prev_d.get("arms", {}):
                prev_s1_arms[k] = prev_d["arms"][k]
        print(f"Loaded {len(prev_s1_arms)} unchanged Stream 1 arms from {OUT_JSON.name}.", flush=True)

    model = base.load_mamba2_1b_gpu_mixed(device)

    out: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "T_stream": T_STREAM,
        "domains": [f[0] for f in s1_files],
        "arms": dict(prev_s1_arms),
        "stream2_disjoint": {
            "seed": 64002,
            "domains": [f[0] for f in s2_files],
            "arms": {},
        },
    }

    stream_specs = [
        ("stream1", SEED, s1_files, out["arms"], prev_s1_arms),
        ("stream2_disjoint", 64002, s2_files, out["stream2_disjoint"]["arms"], {}),
    ]

    for tag, st_seed, f_spec, target_dict, reuse_map in stream_specs:
        stream_toks, pos_map, max_early_pos = build_domain_stream(f_spec)
        early_2k_toks = stream_toks[:2049]
        if tag == "stream1":
            out["max_early_needle_pos"] = max_early_pos
        else:
            out["stream2_disjoint"]["max_early_needle_pos"] = max_early_pos
        print(
            f"\n=== [{tag}] 65,536-tok 4-domain stream ({[f[0] for f in f_spec]}) | "
            f"max Early-5x pos={max_early_pos}, tail={T_STREAM - max_early_pos} ===",
            flush=True,
        )

        # Compute tempered diagonal English Fisher matching this stream's B_r seed!
        ads_tpl = base.build_adapters(seed=st_seed, device=device, rank=8, alpha=8.0, init_A_std=0.0, require_A_grad=False)
        fisher_r8 = infmem.compute_english_fisher_diagonal_1b(
            wiki_valid_ids, model, ads_tpl, device, window=32, fisher_power=0.5, fisher_clip=10.0
        )
        del ads_tpl
        r3.clear_gpu(device)

        configs = [
            ("frozen_64k", dict(arm="frozen", lr=0.0)),
            ("rightlora_0hop_5e4_64k", dict(arm="rightlora_0hop", lr=5e-4)),
            ("tbptt_w32_5e4_64k", dict(arm="tbptt_w32", lr=5e-4)),
            ("stitch_w32_5e4_64k", dict(arm="stitch_w32", lr=5e-4)),
            ("stitch_fisher_orth_1p5e3_64k", dict(arm="stitch_w32", lr=1.5e-3, fisher_gate_gamma=2.0, fisher_diag=fisher_r8)),
        ]

        frozen_wiki = None
        if "frozen_64k" in reuse_map:
            frozen_wiki = float(reuse_map["frozen_64k"]["post_reset_eval"]["wikitext2_4k"]["ppl"])

        for label, kw in configs:
            if label in reuse_map:
                print(f"  >>> [REUSED] {label}", flush=True)
                continue
            print(f"\n  >>> [{tag}] Running {label} (T={T_STREAM}) ...", flush=True)
            res = infmem.run_infinite_stream_1b(
                stream_toks, model, seed=st_seed, device=device, return_adapters=True, **kw
            )
            ads = res.pop("_ads")
            ads_slow = res.pop("_ads_slow")
            post_ev = infmem.evaluate_post_reset_full(
                s_needles, m_needles, early_2k_toks, wiki_test_ids, model, device, ads=ads, ads_slow=ads_slow
            )
            if frozen_wiki is None:
                frozen_wiki = post_ev["wikitext2_4k"]["ppl"]

            del ads, ads_slow
            r3.clear_gpu(device)

            res["post_reset_eval"] = post_ev
            target_dict[label] = res
            OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

            m_ex = post_ev["early_multi_needles"]["exact_prompt"]
            s_ex = post_ev["single_1x_needles"]["exact_prompt"]
            w_ppl = post_ev["wikitext2_4k"]["ppl"]
            w_pct = 100.0 * (w_ppl - frozen_wiki) / frozen_wiki
            e_ppl = post_ev["early_stream_2k"]["ppl"]
            last_n = res["norm_trace"][-1] if res["norm_trace"] else {"max_abs_A": 0.0, "frob_A": 0.0}
            print(
                f"      64k STREAM: PPL={res['overall_ppl']:.3f} (NLL={res['overall_nll']:.4f}, "
                f"Q1={res['q_nlls'][0]:.4f}, Q2={res['q_nlls'][1]:.4f}, Q3={res['q_nlls'][2]:.4f}, Q4={res['q_nlls'][3]:.4f}) | "
                f"VRAM={res['peak_alloc_mib']:.1f} MiB | {res['tok_s']:.0f} tok/s | ||A||_F={last_n['frob_A']:.2f} | finite={res['finite']}",
                flush=True,
            )
            print(
                f"      POST-RESET (after 49k+ multi-domain tail): "
                f"1x[ex={s_ex['exact_match_pct']:4.1f}%/nll={s_ex['mean_ans_nll']:.2f}] | "
                f"Early5x[ex={m_ex['exact_match_pct']:4.1f}%/top5={m_ex['top5_pct']:4.1f}%/nll={m_ex['mean_ans_nll']:.2f}] | "
                f"Early2k_PPL={e_ppl:.2f} | Wiki2_PPL={w_ppl:.2f} ({w_pct:+.1f}%)",
                flush=True,
            )

        del fisher_r8
        r3.clear_gpu(device)

    out["wall_s"] = round(time.perf_counter() - t_all, 2)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    del model
    r3.clear_gpu(device)
    print(f"\nSaved Shot A Gate 3 (2 disjoint 64k streams) results to {OUT_JSON} in {out['wall_s']}s.", flush=True)


if __name__ == "__main__":
    main()

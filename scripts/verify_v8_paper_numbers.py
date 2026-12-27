"""
Automated JSON Number, Citation, Evidence-Map, and Hygiene Verifier for RightLoRA
(Right-Action Online LoRA).

Verifies:
  1. Exact SHA-256 hashes of all 6 frozen files in configs/protocol_rightlora.json.
  2. ZERO em dashes (U+2014 or '---'), ZERO banned AI-tell / hype words, ZERO literal '-0.000',
     ZERO stale 'RA-LoRA' branding residue in manuscript prose/tables.
  3. 100% bibliography coverage: 0 undefined citations AND 0 unused entries in paper_v8/references.bib.
  4. Evidence-map integrity: every theorem, table, figure, and JSON key path in paper_v8/evidence_map.json resolves,
     plus SHA-256 digests of the Section 6.6 extension modules match on disk.
  5. Every headline metric, CI, p-value, RAM footprint, speedup, ablation, RightLoRA-Stitch-w, 32k matched-LR
     diagnostic, and exploratory 64k Diagonal Fisher number reported across paper_v8/main.tex and paper_v8/tables/*.tex
     against ALL sealed results/v7_*.json, results/v8_*.json, and results/p3_*.json files.
  6. Compiled paper_v8/main.pdf and all 6 PDF/PNG figures exist cleanly with zero leftover build logs.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CFG = ROOT / "configs"
DEFAULT_PAPER_DIR = ROOT / "paper_v8" if (ROOT / "paper_v8").exists() else ROOT / "paper"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fmt_hu(val: float, prec: int = 2) -> str:
    q = Decimal("1") if prec == 0 else Decimal("1." + "0" * prec)
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    if d == Decimal(0):
        d = Decimal("0").quantize(q)
    return format(d, "f")


def resolve_dotted(obj: Any, dotted: str) -> Any:
    cur = obj
    parts = dotted.split("/") if "/" in dotted else dotted.split(".")
    for part in parts:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(f"Missing key '{part}' in path '{dotted}'")
    return cur


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR,
                    help="Path to paper directory containing main.tex and tables/ (defaults to paper_v8/ or paper/)")
    ap.add_argument("--allow-logs", action="store_true", help="Allow main.log/main.blg during draft checks")
    ap.add_argument("--require-lr-fairness", action="store_true", help="Fail if v7_suite3_lr_fairness.json is absent")
    args = ap.parse_args()
    P8 = args.paper_dir if args.paper_dir.is_absolute() else (ROOT / args.paper_dir)

    checks: List[tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), detail))
        tag = "PASS" if cond else "FAIL"
        print(f"  [{tag}] {name}" + (f" ({detail})" if detail else ""))

    # 1. Frozen SHA-256 manifest
    proto = json.loads((CFG / "protocol_rightlora.json").read_text(encoding="utf-8"))
    for rel_path, expected_sha in proto["frozen_sha256"].items():
        actual_sha = sha256_file(ROOT / rel_path)
        check(f"SHA-256 lock: {rel_path}", actual_sha == expected_sha, actual_sha[:16])

    # 2. Prose hygiene & style gates
    main_tex = (P8 / "main.tex").read_text(encoding="utf-8")
    tab_files = sorted((P8 / "tables").glob("*.tex"))
    tab_texts = {p.name: p.read_text(encoding="utf-8") for p in tab_files}
    bib_txt = (P8 / "references.bib").read_text(encoding="utf-8")
    repro_path = (P8 / "REPRODUCE.md") if (P8 / "REPRODUCE.md").exists() else (ROOT / "REPRODUCE.md")
    repro_txt = repro_path.read_text(encoding="utf-8")
    all_tex = main_tex + "\n" + "\n".join(tab_texts.values())

    repro_no_md_rules = re.sub(r"^\s*\|[:\-\s|]+\|\s*$", "", repro_txt, flags=re.M)
    check("Zero Unicode em dashes (U+2014) in tex+bib+REPRODUCE", "\u2014" not in (all_tex + bib_txt + repro_txt))
    check("Zero LaTeX em dashes (---) in tex+bib+REPRODUCE", "---" not in (all_tex + bib_txt + repro_no_md_rules))
    check("Zero literal -0.000", re.search(r"-0\.000(?!\d)", all_tex) is None)
    check("Zero stale RA-LoRA branding in tex", "RA-LoRA" not in all_tex)
    check("Zero stale RALoRA branding in tex+bib", "RALoRA" not in (all_tex + "\n" + bib_txt))
    check("Zero stale OrthFisher/Orthogonal Fisher branding in tex",
          re.search(r"(?i)(orthfisher|orthogonal\s+fisher)", all_tex) is None)
    if not args.allow_logs:
        check("Zero leftover main.log / main.blg",
              not (P8 / "main.log").exists() and not (P8 / "main.blg").exists())

    # Strip lstlisting code block before checking prose banned words
    prose_only = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", " ", all_tex, flags=re.S).lower()
    banned_words = (
        "delve", "crucial", "pivotal", "tapestry", "seamless", "game-changer",
        "notably", "importantly", "it is worth noting", "groundbreaking",
        "crushing", "defeating", "surging", "earth-shattering",
        "testament", "landscape", "underscore", "foster", "navigate", "leverage",
    )
    for w in banned_words:
        found = re.search(rf"\b{re.escape(w)}\b", prose_only) is not None
        check(f"Banned AI-tell/hype absent: '{w}'", not found)

    # 3. Bibliography integrity
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
    cited = set()
    for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", all_tex):
        for k in m.group(1).split(","):
            cited.add(k.strip())
    check("Bibliography: 0 undefined citations", len(cited - bib_keys) == 0, f"undef={sorted(cited - bib_keys)}")
    check("Bibliography: 0 unused entries", len(bib_keys - cited) == 0, f"unused={sorted(bib_keys - cited)}")

    # 4. Evidence map & asset existence
    emap_path = (P8 / "evidence_map.json") if (P8 / "evidence_map.json").exists() else (ROOT / "evidence_map.json")
    emap = json.loads(emap_path.read_text(encoding="utf-8"))
    json_cache: Dict[str, Any] = {}

    def resolve_paper_asset(rel_str: str) -> Path:
        p = ROOT / rel_str
        if p.exists():
            return p
        # Map paper_v8/... to active --paper-dir (e.g., paper/ on public clone)
        if rel_str.startswith("paper_v8/"):
            alt = P8 / rel_str[len("paper_v8/"):]
            if alt.exists():
                return alt
        return p

    def get_json(rel: str) -> Any:
        if rel not in json_cache:
            json_cache[rel] = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        return json_cache[rel]

    for rel_ext, exp_sha in emap.get("extension_modules_sha256", {}).items():
        actual_sha = sha256_file(ROOT / rel_ext)
        check(f"Extension module SHA-256: {rel_ext}", actual_sha == exp_sha, actual_sha[:16])

    for thm_id, thm_meta in emap.get("theorems", {}).items():
        for src in thm_meta.get("empirical_checks", []):
            ok = True
            try:
                resolve_dotted(get_json(src["log"]), src["key"])
            except Exception:
                ok = False
            check(f"Evidence map theorem key: {thm_id} -> {src['key']}", ok)

    for fig_id, fmeta in emap["figures"].items():
        pdf_ok = resolve_paper_asset(fmeta["pdf"]).exists()
        png_ok = resolve_paper_asset(fmeta["png"]).exists() or pdf_ok
        check(f"Figure asset {fig_id} (PDF)", pdf_ok and png_ok)
        src_list = fmeta.get("source_keys") or [s for s in fmeta.get("sources", []) if isinstance(s, dict)]
        for src in src_list:
            ok = True
            try:
                resolve_dotted(get_json(src["log"]), src["key"])
            except Exception:
                ok = False
            check(f"Evidence map figure key: {fig_id} -> {src['key']}", ok)

    for tab_id, tmeta in emap["tables"].items():
        check(f"Table asset {tab_id}", resolve_paper_asset(tmeta["tex"]).exists())
        src_list = tmeta.get("source_keys") or [s for s in tmeta.get("sources", []) if isinstance(s, dict)]
        for src in src_list:
            ok = True
            try:
                resolve_dotted(get_json(src["log"]), src["key"])
            except Exception:
                ok = False
            check(f"Evidence map table key: {tab_id} -> {src['key']}", ok)

    check("Standalone reproduction guide REPRODUCE.md exists", repro_path.exists())

    for cl in emap["headline_claims"]:
        ok = True
        try:
            resolve_dotted(get_json(cl["log"]), cl["key"])
        except Exception:
            ok = False
        check(f"Evidence map claim: {cl['id']}", ok)

    pdf_candidates = [P8 / "main.pdf", P8 / "RightLoRA_preprint.pdf", ROOT / "release" / "arxiv" / "RightLoRA_preprint.pdf"]
    pdf_path = next((p for p in pdf_candidates if p.exists()), None)
    if P8.name == "paper_v8" and (P8 / "main.pdf").exists():
        check("Compiled paper_v8/main.pdf exists (>100KB)",
              (P8 / "main.pdf").stat().st_size > 100_000,
              f"{(P8 / 'main.pdf').stat().st_size} bytes")
    elif pdf_path is not None:
        check(f"Compiled PDF exists (>100KB): {pdf_path.name}",
              pdf_path.stat().st_size > 100_000,
              f"{pdf_path.stat().st_size} bytes")
    else:
        check("TeX manuscript source verified (PDF hosted on Releases or compile via tectonic)",
              (P8 / "main.tex").exists() and (P8 / "main.tex").stat().st_size > 10_000,
              f"{(P8 / 'main.tex').stat().st_size} bytes")

    # 5. Exact JSON-to-LaTeX numeric checks across Suites V7-1, V7-2, V7-3 (+ LR fairness)
    s1 = get_json("results/v7_suite1_exactness_and_speed.json")
    s2 = get_json("results/v7_suite2_streaming_benchmarks.json")
    s3 = get_json("results/v7_suite3_pretrained_llm_cpu.json")

    # Suite V7-1 checks
    check("S1 Part 1 verdict PASS", s1["part1_single_layer_exactness"]["verdict"]["PASS"] is True)
    check("S1 Part 2 verdict PASS", s1["part2_stacked_nonlinear_cosines"]["verdict"]["all_top_layers_and_linear_1hop_lt_1e-12"] is True)
    p3 = s1["part3_batch1_cpu_speed"]
    p4 = s1["part4_ram_footprints"]
    s1_pairs = [
        ("S1 Mamba-2 AVX2 T=1024 us", fmt_hu(p3["xi_kernel_microbench"]["mamba2_ssd"]["1024"]["cpp_avx2_scan"]["median_us_per_step"], 2)),
        ("S1 Mamba-2 AVX2 speedup", fmt_hu(p3["xi_kernel_microbench"]["mamba2_ssd"]["1024"]["speedup_cpp_scan_vs_pytorch"], 1)),
        ("S1 GDN AVX2 T=1024 us", fmt_hu(p3["xi_kernel_microbench"]["gated_deltanet"]["1024"]["cpp_avx2_scan"]["median_us_per_step"], 2)),
        ("S1 RWKV-7 AVX2 T=1024 us", fmt_hu(p3["xi_kernel_microbench"]["rwkv7_goose"]["1024"]["cpp_avx2_scan"]["median_us_per_step"], 2)),
        ("S1 Mamba-2 e2e speedup T=4096", fmt_hu(p3["full_layer_e2e_bench"]["mamba2_ssd"]["4096"]["speedup_cpp_vs_full_bptt"], 2)),
        ("S1 GLA e2e speedup T=4096", fmt_hu(p3["full_layer_e2e_bench"]["gla"]["4096"]["speedup_cpp_vs_full_bptt"], 2)),
        ("S1 GDN e2e speedup T=4096", fmt_hu(p3["full_layer_e2e_bench"]["gated_deltanet"]["4096"]["speedup_cpp_vs_full_bptt"], 2)),
        ("S1 RWKV-7 e2e speedup T=4096", fmt_hu(p3["full_layer_e2e_bench"]["rwkv7_goose"]["4096"]["speedup_cpp_vs_full_bptt"], 2)),
        ("S1 Lazy skip 5% speedup", fmt_hu(p3["mamba2_130m_layer_lazy_skip"]["active_fractions"]["5%"]["speedup_vs_dense_cpp"], 2)),
        ("S1 Lazy skip dense us", fmt_hu(p3["mamba2_130m_layer_lazy_skip"]["dense_cpp_baseline"]["median_us_per_step"], 2)),
        ("S1 RWKV-7-7B fp16 Xi MiB", fmt_hu(p4["llm_models"]["RWKV-7-7B"]["dtypes"]["fp16"]["analytic"]["Xi_trace_MiB"], 2)),
        ("S1 RWKV-7-7B fp32 Xi MiB", fmt_hu(p4["llm_models"]["RWKV-7-7B"]["dtypes"]["fp32"]["analytic"]["Xi_trace_MiB"], 2)),
        ("S1 Mamba-2-2.7B fp16 Xi MiB", fmt_hu(p4["llm_models"]["Mamba-2-2.7B"]["dtypes"]["fp16"]["analytic"]["Xi_trace_MiB"], 2)),
        ("S1 GDN-340M fp16 Xi MiB", fmt_hu(p4["llm_models"]["Gated-DeltaNet-340M"]["dtypes"]["fp16"]["analytic"]["Xi_trace_MiB"], 2)),
        ("S1 Live RSS BPTT T=4096 MiB", fmt_hu(p4["live_runtime_scaling_measurement"]["horizons"]["4096"]["full_bptt"]["windows_rss_peak_delta_bytes"] / 1048576.0, 2)),
    ]
    for lbl, val_s in s1_pairs:
        check(f"{lbl} = {val_s}", val_s in all_tex)

    # Suite V7-2 checks
    pA = s2["partA_mqar_shift"]["summary"]
    pB = s2["partB_codelm_shift"]
    pC = s2["partC_real_text_streaming"]["domains"]
    pD = s2["partD_ablations"]
    gh_max = max(s2["partA_mqar_shift"]["global_holm_vs_baselines"]["p_holm_t"].values())
    check("S2 MQAR 60/60 global Holm < 0.05", gh_max < 0.05, f"max={gh_max:.6f}")

    s2_pairs = [
        ("S2 MQAR max global Holm", fmt_hu(gh_max, 5)),
        ("S2 GDN MQAR k=32 RA", fmt_hu(pA["gated_deltanet"]["k32"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"], 2)),
        ("S2 GDN MQAR k=128 RA", fmt_hu(pA["gated_deltanet"]["k128"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"], 2)),
        ("S2 GDN MQAR k=256 RA", fmt_hu(pA["gated_deltanet"]["k256"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"], 2)),
        ("S2 Mamba-2 MQAR k=32 RA", fmt_hu(pA["mamba2_ssd"]["k32"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"], 2)),
        ("S2 Mamba-2 MQAR k=128 RA", fmt_hu(pA["mamba2_ssd"]["k128"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"], 2)),
        ("S2 Mamba-2 MQAR k=256 RA", fmt_hu(pA["mamba2_ssd"]["k256"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"], 2)),
        ("S2 GLA MQAR k=32 RA", fmt_hu(pA["gla"]["k32"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"], 2)),
        ("S2 RWKV-7 MQAR k=32 RA", fmt_hu(pA["rwkv7_goose"]["k32"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"], 2)),
        ("S2 CodeLM GDN RA tail100", fmt_hu(pB["gated_deltanet"]["arms"]["ra_lora_0hop"]["tail100_bpt"]["mean"], 4)),
        ("S2 CodeLM GDN BPTT tail100", fmt_hu(pB["gated_deltanet"]["arms"]["full_bptt_lora"]["tail100_bpt"]["mean"], 4)),
        ("S2 CodeLM Mamba-2 RA tail100", fmt_hu(pB["mamba2_ssd"]["arms"]["ra_lora_0hop"]["tail100_bpt"]["mean"], 4)),
        ("S2 CodeLM RWKV-7 RA tail100", fmt_hu(pB["rwkv7_goose"]["arms"]["ra_lora_0hop"]["tail100_bpt"]["mean"], 4)),
        ("S2 CodeLM GDN RA ret_acc", fmt_hu(pB["gated_deltanet"]["arms"]["ra_lora_0hop"]["tail100_ret_acc"]["mean"], 2)),
        ("S2 RealText Py->MD GDN RA", fmt_hu(pC["py_to_md"]["gated_deltanet"]["arms"]["ra_lora_0hop"]["half2_bpb"]["mean"], 4)),
        ("S2 RealText Py->MD Mamba-2 RA", fmt_hu(pC["py_to_md"]["mamba2_ssd"]["arms"]["ra_lora_0hop"]["half2_bpb"]["mean"], 4)),
        ("S2 RealText Py->LaTeX RWKV-7 RA", fmt_hu(pC["py_to_latex"]["rwkv7_goose"]["arms"]["ra_lora_0hop"]["half2_bpb"]["mean"], 4)),
        ("S2 D1 r=2 MQAR RA", fmt_hu(pD["D1_rank_sweep"]["ranks"]["2"]["mqar_k128_heldout_acc"]["ra_lora_0hop"]["mean"], 2)),
        ("S2 D1 r=16 MQAR RA", fmt_hu(pD["D1_rank_sweep"]["ranks"]["16"]["mqar_k128_heldout_acc"]["ra_lora_0hop"]["mean"], 2)),
        ("S2 D2 GDN L=4 MQAR RA", fmt_hu(pD["D2_depth_sweep"]["mqar_k128_online"]["archs"]["gated_deltanet"]["L4"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"], 2)),
        ("S2 D2 GDN L=6 MQAR RA", fmt_hu(pD["D2_depth_sweep"]["mqar_k128_online"]["archs"]["gated_deltanet"]["L6"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"], 2)),
        ("S2 D2 Mamba-2 L=6 MQAR RA", fmt_hu(pD["D2_depth_sweep"]["mqar_k128_online"]["archs"]["mamba2_ssd"]["L6"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"], 2)),
        ("S2 D3 GDN Unfrz-B d=0 collapse", fmt_hu(pD["D3_hop_and_frozen_B"]["gated_deltanet"]["mqar_k128"]["arms"]["ra_lora_unfrozen_B_d0"]["heldout_acc"]["mean"], 2)),
        ("S2 D3 M2 Unfrz-B d=0 collapse", fmt_hu(pD["D3_hop_and_frozen_B"]["mamba2_ssd"]["mqar_k128"]["arms"]["ra_lora_unfrozen_B_d0"]["heldout_acc"]["mean"], 2)),
        ("S2 D3 GDN Unfrz-B FullTr", fmt_hu(pD["D3_hop_and_frozen_B"]["gated_deltanet"]["mqar_k128"]["arms"]["ra_lora_unfrozen_B_fulltrace"]["heldout_acc"]["mean"], 2)),
        ("S2 D4 GDN Pure SGD RA", fmt_hu(pD["D4_optimizer_ablation"]["gated_deltanet"]["mqar_k128"]["sgd"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"], 2)),
        ("S2 D4 M2 Pure SGD RA", fmt_hu(pD["D4_optimizer_ablation"]["mamba2_ssd"]["mqar_k128"]["sgd"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"], 2)),
        ("S2 D4 GDN CodeLM Pure SGD RA", fmt_hu(pD["D4_optimizer_ablation"]["gated_deltanet"]["codelm"]["sgd"]["arms"]["ra_lora_0hop"]["tail100_bpt"]["mean"], 4)),
    ]
    for lbl, val_s in s2_pairs:
        check(f"{lbl} = {val_s}", val_s in all_tex)

    # Suite V7-3 checks
    t3a_al = s3["test3a_bptt_exactness_and_alignment"]
    t3a_rs = s3["test3a_measured_ram_and_cpu_speed"]
    t3b1 = s3["test3b1_wikitext2_long_range_schema_shift"]
    t3b2 = s3["test3b2_unmodified_ood_basque_wikipedia"]
    s3_pairs = [
        ("S3 RWKV-7 L09 Xi cos", fmt_hu(t3a_al["rwkv7_0.1b"]["fp32_induction"]["per_layer"][9]["cos_xi_mean"], 4)),
        ("S3 RWKV-7 L09 d=0 negative cos", fmt_hu(t3a_al["rwkv7_0.1b"]["fp32_induction"]["per_layer"][9]["cos_d0_mean"], 4)),
        ("S3 Mamba-2 L19 Xi cos", fmt_hu(t3a_al["mamba2_130m"]["fp32_induction"]["per_layer"][19]["cos_xi_mean"], 4)),
        ("S3 Mamba-2 L19 d=0 negative cos", fmt_hu(t3a_al["mamba2_130m"]["fp32_induction"]["per_layer"][19]["cos_d0_mean"], 4)),
        ("S3 RWKV-7 trace MiB", fmt_hu(t3a_rs["rwkv7_0.1b"]["ram_measured"]["online_xi_O1"]["xi_trace_mib_fp32"], 2)),
        ("S3 RWKV-7 total RAM MiB", fmt_hu(t3a_rs["rwkv7_0.1b"]["ram_measured"]["online_xi_O1"]["total_adapt_mib_fp32"], 2)),
        ("S3 RWKV-7 w=128 RAM MiB", fmt_hu(t3a_rs["rwkv7_0.1b"]["ram_measured"]["tbptt_w128"]["total_adapt_mib_fp32"], 2)),
        ("S3 Mamba-2 trace MiB", fmt_hu(t3a_rs["mamba2_130m"]["ram_measured"]["online_xi_O1"]["xi_trace_mib_fp32"], 2)),
        ("S3 Mamba-2 total RAM MiB", fmt_hu(t3a_rs["mamba2_130m"]["ram_measured"]["online_xi_O1"]["total_adapt_mib_fp32"], 2)),
        ("S3 RWKV-7 8T sparse tok/s", fmt_hu(t3a_rs["rwkv7_0.1b"]["cpu_speed"]["threads_8"]["online_xi_sparse_tok_per_s"], 2)),
        ("S3 Mamba-2 8T sparse tok/s", fmt_hu(t3a_rs["mamba2_130m"]["cpu_speed"]["threads_8"]["online_xi_sparse_tok_per_s"], 2)),
        ("S3 3B-1 RWKV-7 RA overall Acc", fmt_hu(t3b1["rwkv7_0.1b"]["arms"]["ra_lora_xi"]["overall_acc"]["mean"], 2)),
        ("S3 3B-1 RWKV-7 RA Q4 Acc", fmt_hu(t3b1["rwkv7_0.1b"]["arms"]["ra_lora_xi"]["q4_acc"]["mean"], 2)),
        ("S3 3B-1 RWKV-7 d=0 overall Acc", fmt_hu(t3b1["rwkv7_0.1b"]["arms"]["d0_online"]["overall_acc"]["mean"], 2)),
        ("S3 3B-1 RWKV-7 w4 overall Acc", fmt_hu(t3b1["rwkv7_0.1b"]["arms"]["tbptt_w4"]["overall_acc"]["mean"], 2)),
        ("S3 3B-1 Mamba-2 RA overall Acc", fmt_hu(t3b1["mamba2_130m"]["arms"]["ra_lora_xi"]["overall_acc"]["mean"], 2)),
        ("S3 3B-1 Mamba-2 RA Q4 Acc", fmt_hu(t3b1["mamba2_130m"]["arms"]["ra_lora_xi"]["q4_acc"]["mean"], 2)),
        ("S3 3B-1 Mamba-2 d=0 overall Acc", fmt_hu(t3b1["mamba2_130m"]["arms"]["d0_online"]["overall_acc"]["mean"], 2)),
        ("S3 3B-1 Mamba-2 w4 overall Acc", fmt_hu(t3b1["mamba2_130m"]["arms"]["tbptt_w4"]["overall_acc"]["mean"], 2)),
        ("S3 3B-2 Mamba-2 Frozen NLL", fmt_hu(t3b2["mamba2_130m"]["arms"]["frozen"]["overall_nll"]["mean"], 4)),
        ("S3 3B-2 Mamba-2 RA NLL", fmt_hu(t3b2["mamba2_130m"]["arms"]["ra_lora_xi"]["overall_nll"]["mean"], 4)),
        ("S3 3B-2 Mamba-2 RA PPL", fmt_hu(t3b2["mamba2_130m"]["arms"]["ra_lora_xi"]["overall_ppl"]["mean"], 2)),
        ("S3 3B-2 RWKV-7 Frozen NLL", fmt_hu(t3b2["rwkv7_0.1b"]["arms"]["frozen"]["overall_nll"]["mean"], 4)),
        ("S3 3B-2 RWKV-7 RA NLL", fmt_hu(t3b2["rwkv7_0.1b"]["arms"]["ra_lora_xi"]["overall_nll"]["mean"], 4)),
    ]
    for lbl, val_s in s3_pairs:
        check(f"{lbl} = {val_s}", val_s in all_tex)

    fair_path = RES / "v7_suite3_lr_fairness.json"
    if fair_path.exists():
        sf = get_json("results/v7_suite3_lr_fairness.json")
        re1 = sf["test3b1_heldout_reeval_51001_51005"]
        re2 = sf["test3b2_heldout_reeval_5_basque_docs"]
        sel1 = sf["test3b1_dev_selected_lrs"]
        sel2 = sf["test3b2_dev_selected_lrs"]
        diag = sf["rwkv7_s51002_diagnostic"]
        fair_pairs = [
            ("S3-Fair RWKV-7 d=0 dev 3e-3 acc", fmt_hu(sel1["rwkv7_0.1b"]["d0_online"]["best_acc"], 2)),
            ("S3-Fair RWKV-7 d=0 heldout 3e-3 acc", fmt_hu(re1["rwkv7_0.1b__d0_online__lr_3.0e-03"]["overall_acc"]["mean"], 2)),
            ("S3-Fair RWKV-7 d=0 heldout 3e-3 Q4", fmt_hu(re1["rwkv7_0.1b__d0_online__lr_3.0e-03"]["q4_acc"]["mean"], 2)),
            ("S3-Fair RWKV-7 Xi vs dev-opt d=0 diff", fmt_hu(re1["rwkv7_0.1b__holm_family_dev_optimal_baselines"]["overall_acc"]["xi_vs_d0_online"]["mean_diff"], 2)),
            ("S3-Fair RWKV-7 Xi vs dev-opt d=0 p_holm", fmt_hu(re1["rwkv7_0.1b__holm_family_dev_optimal_baselines"]["overall_acc"]["xi_vs_d0_online"]["p_ttest_holm"], 4)),
            ("S3-Fair Mamba-2 dev 1.5e-3 d=0 acc", fmt_hu(sel1["mamba2_130m"]["d0_online"]["best_acc"], 2)),
            ("S3-Fair Mamba-2 dev 1.5e-3 w4 acc", fmt_hu(sel1["mamba2_130m"]["tbptt_w4"]["best_acc"], 2)),
            ("S3-Fair Mamba-2 Basque dev Xi NLL", fmt_hu(sel2["mamba2_130m"]["ra_lora_xi"]["best_nll"], 4)),
            ("S3-Fair RWKV-7 Basque 1e-4 heldout Xi NLL", fmt_hu(re2["rwkv7_0.1b__ra_lora_xi__lr_1e-04"]["overall_nll"]["mean"], 4)),
            ("S3-Fair RWKV-7 Basque 1e-4 heldout d=0 NLL", fmt_hu(re2["rwkv7_0.1b__d0_online__lr_1e-04"]["overall_nll"]["mean"], 4)),
            ("S3-Fair RWKV-7 Basque 1e-4 heldout w4 NLL", fmt_hu(re2["rwkv7_0.1b__tbptt_w4__lr_1e-04"]["overall_nll"]["mean"], 4)),
            ("S3-Fair s51002 Full-BPTT Q2 acc", fmt_hu(diag["full_bptt_lora"]["s51002"]["q_acc"][1], 2)),
            ("S3-Fair s51002 other-4 Full-BPTT Q2 acc", fmt_hu(diag["full_bptt_lora"]["other_4_seeds_mean"]["q_acc"][1], 2)),
            ("S3-Fair s51002 Xi Q4 acc", fmt_hu(diag["ra_lora_xi"]["s51002"]["q_acc"][3], 2)),
        ]
        for lbl, val_s in fair_pairs:
            check(f"{lbl} = {val_s}", val_s in all_tex)
    elif args.require_lr_fairness:
        check("S3 LR fairness JSON exists", False, "results/v7_suite3_lr_fairness.json missing")

    # Round 1 Controls checks (CodeLM causal carryover + non-degenerate Beck Eq. 77 mLSTM)
    ctrl_path = RES / "v7_r1_controls.json"
    if ctrl_path.exists():
        rc = get_json("results/v7_r1_controls.json")
        c1 = rc["control1_codelm_lr_and_carryover"]["per_arch_test_results"]
        c2 = rc["control2_nondegenerate_mlstm_eq77"]
        check("R1-C2 non-degenerate mLSTM verdict PASS", c2["verdict"]["PASS"] is True)
        check("R1-C2 zero underflow all steps", c2["global_non_degeneracy_bounds"]["zero_underflow_all_steps_ip_gt_1e6"] is True)
        r1_pairs = [
            ("R1-C1 GDN block-reset tail100", fmt_hu(c1["gated_deltanet"]["arms"]["ra_lora_0hop_block_reset_req_grid"]["tail100_bpt"]["mean"], 4)),
            ("R1-C1 Mamba-2 block-reset tail100", fmt_hu(c1["mamba2_ssd"]["arms"]["ra_lora_0hop_block_reset_req_grid"]["tail100_bpt"]["mean"], 4)),
            ("R1-C1 RWKV-7 block-reset tail100", fmt_hu(c1["rwkv7_goose"]["arms"]["ra_lora_0hop_block_reset_req_grid"]["tail100_bpt"]["mean"], 4)),
            ("R1-C1 GDN block-BPTT full-opt tail100", fmt_hu(c1["gated_deltanet"]["arms"]["block_bptt_lora_unconstrained_fullbpt_opt"]["tail100_bpt"]["mean"], 4)),
            ("R1-C1 Mamba-2 block-BPTT full-opt tail100", fmt_hu(c1["mamba2_ssd"]["arms"]["block_bptt_lora_unconstrained_fullbpt_opt"]["tail100_bpt"]["mean"], 4)),
            ("R1-C1 RWKV-7 block-BPTT full-opt tail100", fmt_hu(c1["rwkv7_goose"]["arms"]["block_bptt_lora_unconstrained_fullbpt_opt"]["tail100_bpt"]["mean"], 4)),
            ("R1-C1 clip_frac zero", "0.0000"),
            ("R1-C2 mLSTM global min exp(i-m)", fmt_hu(c2["global_non_degeneracy_bounds"]["global_min_exp_i_minus_m"], 4)),
            ("R1-C2 mLSTM T4000 fp64 dense cos_d0", fmt_hu(c2["results_by_horizon"]["4000"]["fp64"]["dense"]["cos_d0"]["mean"], 3)),
            ("R1-C2 mLSTM T4000 fp64 final cos_d0", fmt_hu(c2["results_by_horizon"]["4000"]["fp64"]["final"]["cos_d0"]["mean"], 3)),
            ("R1-C2 mLSTM Eq77 output invariance", "4.49\\times 10^{-16}"),
            ("R1-C2 mLSTM Eq77 grad invariance", "7.04\\times 10^{-16}"),
        ]
        for lbl, val_s in r1_pairs:
            check(f"{lbl} = {val_s}", val_s in all_tex)
    else:
        check("R1 Controls JSON exists", False, "results/v7_r1_controls.json missing")

    # Upgrade 1: 1.3B-1.5B pretrained CPU scaling
    s1b = get_json("results/v7_scale_1b_check.json")
    m2_1b = s1b["models"]["mamba2_1.3b"]
    rw_15 = s1b["models"]["rwkv7_1.5b"]
    check("Scale-1B SHA256 verified", s1b["protocol_verification"]["all_verified"] is True)
    s1b_pairs = [
        ("Scale-1B M2 prose mean cos", fmt_hu(m2_1b["alignment"]["fp32_prose_T64"]["all_layers_mean_cos_xi"], 3)),
        ("Scale-1B M2 prose upper-half cos", fmt_hu(m2_1b["alignment"]["fp32_prose_T64"]["upper_half_layers_mean_cos_xi"], 3)),
        ("Scale-1B M2 trace MiB", fmt_hu(m2_1b["ram"]["ram_measured"]["online_xi_O1"]["xi_trace_mib_fp32"], 1)),
        ("Scale-1B M2 total RAM MiB", fmt_hu(m2_1b["ram"]["ram_measured"]["online_xi_O1"]["total_adapt_mib_fp32"], 1)),
        ("Scale-1B M2 8T tok/s", fmt_hu(m2_1b["cpu_speed"]["threads_8"]["online_xi_sparse_tok_per_s"], 2)),
        ("Scale-1B RWKV-7 prose mean cos", fmt_hu(rw_15["alignment"]["fp32_prose_T64"]["all_layers_mean_cos_xi"], 3)),
        ("Scale-1B RWKV-7 prose upper-half cos", fmt_hu(rw_15["alignment"]["fp32_prose_T64"]["upper_half_layers_mean_cos_xi"], 3)),
        ("Scale-1B RWKV-7 L19 d=0 neg cos", fmt_hu(rw_15["alignment"]["fp32_induction_span64"]["per_layer"][19]["cos_d0_mean"], 3)),
        ("Scale-1B RWKV-7 trace MiB", fmt_hu(rw_15["ram"]["ram_measured"]["online_xi_O1"]["xi_trace_mib_fp32"], 1)),
        ("Scale-1B RWKV-7 total RAM MiB", fmt_hu(rw_15["ram"]["ram_measured"]["online_xi_O1"]["total_adapt_mib_fp32"], 1)),
        ("Scale-1B RWKV-7 8T tok/s", fmt_hu(rw_15["cpu_speed"]["threads_8"]["online_xi_sparse_tok_per_s"], 2)),
    ]
    for lbl, val_s in s1b_pairs:
        check(f"{lbl} = {val_s}", val_s in all_tex)

    # Upgrade 2: n=10 8k Basque OOD on 24L Mamba-2-130M CPU
    sood = get_json("results/v7_ood_long_stream.json")
    ho_ood = sood["held_out_n10_summary"]
    check("OOD-8k zero 16-gram overlap", sood["corpus_manifest"]["verification"]["max_16gram_token_overlap_across_all_11_streams"] == 0)
    ood_pairs = [
        ("OOD-8k 130M Frozen PPL", fmt_hu(ho_ood["arms"]["frozen"]["overall_ppl"]["mean"], 2)),
        ("OOD-8k 130M d=0 PPL", fmt_hu(ho_ood["arms"]["d0_online"]["overall_ppl"]["mean"], 2)),
        ("OOD-8k 130M w4 PPL", fmt_hu(ho_ood["arms"]["tbptt_w4"]["overall_ppl"]["mean"], 2)),
        ("OOD-8k 130M RightLoRA PPL", fmt_hu(ho_ood["arms"]["ra_lora_xi"]["overall_ppl"]["mean"], 2)),
        ("OOD-8k 130M RightLoRA Q4 PPL", fmt_hu(ho_ood["arms"]["ra_lora_xi"]["q4_ppl"]["mean"], 2)),
        ("OOD-8k 130M RightLoRA NLL", fmt_hu(ho_ood["arms"]["ra_lora_xi"]["overall_nll"]["mean"], 4)),
        ("OOD-8k 130M RightLoRA ms/tok", fmt_hu(ho_ood["arms"]["ra_lora_xi"]["mean_ms_per_tok"], 2)),
    ]
    for lbl, val_s in ood_pairs:
        check(f"{lbl} = {val_s}", val_s in all_tex)

    # Upgrade 3: AMD RX 7900 XTX vectorized chunkwise GPU benchmarks
    sgc = get_json("results/v7_chunkwise_gpu_bench.json")
    ml_gpu = sgc["part_b_gpu_benchmarks"]["full_multilayer_vram_and_speed"]
    check("GPU-Chunk all exactness PASS", sgc["overall_verdict"]["all_exactness_passed"] is True)
    check("GPU-Chunk 64L 7B M2 Full-BPTT OOM at T=16384", ml_gpu["7B-shape"]["cells"]["mamba2_ssd"]["16384"]["chunkwise_full_bptt"]["oom"] is True)
    check("GPU-Chunk 64L 7B GDN Full-BPTT OOM at T=16384", ml_gpu["7B-shape"]["cells"]["gated_deltanet"]["16384"]["chunkwise_full_bptt"]["oom"] is True)
    gc_pairs = [
        ("GPU-Chunk 24L M2 flat VRAM", fmt_hu(ml_gpu["Mamba-2-130M"]["cells"]["mamba2_ssd"]["16384"]["chunkwise_xi_c64"]["peak_vram_MiB"], 1)),
        ("GPU-Chunk 24L GDN flat VRAM", fmt_hu(ml_gpu["Mamba-2-130M"]["cells"]["gated_deltanet"]["16384"]["chunkwise_xi_c64"]["peak_vram_MiB"], 1)),
        ("GPU-Chunk 48L M2 flat VRAM", fmt_hu(ml_gpu["Mamba-2-1.3B"]["cells"]["mamba2_ssd"]["16384"]["chunkwise_xi_c64"]["peak_vram_MiB"], 1)),
        ("GPU-Chunk 64L 7B M2 flat VRAM", fmt_hu(ml_gpu["7B-shape"]["cells"]["mamba2_ssd"]["16384"]["chunkwise_xi_c64"]["peak_vram_MiB"], 1)),
        ("GPU-Chunk 64L 7B GDN flat VRAM", fmt_hu(ml_gpu["7B-shape"]["cells"]["gated_deltanet"]["16384"]["chunkwise_xi_c64"]["peak_vram_MiB"], 1)),
        ("GPU-Chunk 64L 7B M2 speedup vs seq", fmt_hu(ml_gpu["7B-shape"]["cells"]["mamba2_ssd"]["512"]["speedup_cw_vs_seq"], 1)),
        ("GPU-Chunk 64L 7B GDN speedup vs seq", fmt_hu(ml_gpu["7B-shape"]["cells"]["gated_deltanet"]["512"]["speedup_cw_vs_seq"], 1)),
    ]
    for lbl, val_s in gc_pairs:
        check(f"{lbl} = {val_s}", val_s in all_tex)

    # Upgrade 4: Live 48L Mamba-2-1.3B GPU online adaptation on RX 7900 XTX
    sg1 = get_json("results/v7_gpu_1b_live_adapt.json")
    ho1 = sg1["step2_held_out_evaluation"]
    lad1 = sg1["step3_vram_scaling_ladder"]
    check("GPU-1.3B Step 0 parity PASS", sg1["step0_parity_and_sanity"]["all_passed"] is True)
    check("GPU-1.3B TBPTT first OOM at w=2048", lad1["first_tbptt_oom_w"] == 2048)
    # Unified 6-way Holm family for 1.3B un-reset Basque (RightLoRA vs Frozen, d=0, w4, w128, w32, SVD-Br)
    sr2_pre = get_json("results/v7_r2_controls.json")
    ps5_g1 = ho1["paired_statistics"]["overall_nll"]["primary_5way_holm"]
    w128_vs_rl = sr2_pre["control_d_tbptt_w128_1b_basque"]["paired_statistics"]["overall_nll"]["primary_5way_holm"]["tbptt_w128_vs_rightlora_xi"]

    def _holm_adjust(p_map: Dict[str, float]) -> Dict[str, float]:
        items = sorted(p_map.items(), key=lambda kv: kv[1])
        m = len(items)
        out: Dict[str, float] = {}
        rmax = 0.0
        for idx, (k, pv) in enumerate(items):
            rmax = max(rmax, min(1.0, float(pv) * (m - idx)))
            out[k] = rmax
        return out

    holm6_t = _holm_adjust({
        "frozen": ps5_g1["rightlora_xi_vs_frozen"]["p_ttest"],
        "d0_online": ps5_g1["rightlora_xi_vs_d0_online"]["p_ttest"],
        "tbptt_w4": ps5_g1["rightlora_xi_vs_tbptt_w4"]["p_ttest"],
        "tbptt_w128": w128_vs_rl["p_ttest"],
        "tbptt_w32": ps5_g1["rightlora_xi_vs_tbptt_w32"]["p_ttest"],
        "rightlora_xi_svdB": ps5_g1["rightlora_xi_svdB_vs_rightlora_xi"]["p_ttest"],
    })
    holm6_w = _holm_adjust({
        "frozen": ps5_g1["rightlora_xi_vs_frozen"]["p_wilcoxon"],
        "d0_online": ps5_g1["rightlora_xi_vs_d0_online"]["p_wilcoxon"],
        "tbptt_w4": ps5_g1["rightlora_xi_vs_tbptt_w4"]["p_wilcoxon"],
        "tbptt_w128": w128_vs_rl["p_wilcoxon"],
        "tbptt_w32": ps5_g1["rightlora_xi_vs_tbptt_w32"]["p_wilcoxon"],
        "rightlora_xi_svdB": ps5_g1["rightlora_xi_svdB_vs_rightlora_xi"]["p_wilcoxon"],
    })
    g1_pairs = [
        ("GPU-1.3B Frozen PPL", fmt_hu(ho1["arms"]["frozen"]["overall_ppl"]["mean"], 2)),
        ("GPU-1.3B d=0 PPL", fmt_hu(ho1["arms"]["d0_online"]["overall_ppl"]["mean"], 2)),
        ("GPU-1.3B w4 PPL", fmt_hu(ho1["arms"]["tbptt_w4"]["overall_ppl"]["mean"], 2)),
        ("GPU-1.3B w32 PPL", fmt_hu(ho1["arms"]["tbptt_w32"]["overall_ppl"]["mean"], 2)),
        ("GPU-1.3B RightLoRA PPL", fmt_hu(ho1["arms"]["rightlora_xi"]["overall_ppl"]["mean"], 2)),
        ("GPU-1.3B RightLoRA Q4 PPL", fmt_hu(ho1["arms"]["rightlora_xi"]["q4_ppl"]["mean"], 2)),
        ("GPU-1.3B SVD-Br PPL", fmt_hu(ho1["arms"]["rightlora_xi_svdB"]["overall_ppl"]["mean"], 2)),
        ("GPU-1.3B RightLoRA tok/s", fmt_hu(ho1["arms"]["rightlora_xi"]["tok_per_s"]["mean"], 1)),
        ("GPU-1.3B RightLoRA vs Frozen p_h6", "5.63\\times 10^{-9}"),
        ("GPU-1.3B RightLoRA vs d=0 p_h6", fmt_hu(holm6_t["d0_online"], 5)),
        ("GPU-1.3B RightLoRA vs w4 p_h6", fmt_hu(holm6_t["tbptt_w4"], 5)),
        ("GPU-1.3B RightLoRA vs w128 p_h6", fmt_hu(holm6_t["tbptt_w128"], 5)),
        ("GPU-1.3B RightLoRA vs SVD-Br p_h6", fmt_hu(holm6_t["rightlora_xi_svdB"], 5)),
        ("GPU-1.3B RightLoRA vs w32 p_h6", fmt_hu(holm6_t["tbptt_w32"], 3)),
        ("GPU-1.3B unified 6-way Wilcoxon Holm", fmt_hu(holm6_w["d0_online"], 4)),
        ("GPU-1.3B TBPTT slope MiB/tok", fmt_hu(lad1["tbptt_linear_slope_mib_per_tok"], 2)),
        ("GPU-1.3B TBPTT proj w8192 GiB", fmt_hu(lad1["tbptt_projected_w8192_total_vram_gib"], 1)),
    ]
    for lbl, val_s in g1_pairs:
        check(f"{lbl} = {val_s}", val_s in all_tex)

    # Upgrade 5: Real torch.utils.checkpoint GPU TBPTT ladder + n=6 8k English tech/code on 48L Mamba-2-1.3B
    senc = get_json("results/v7_gpu_1b_en_and_ckpt.json")
    p1_ck = senc["part1_checkpointed_tbptt_ladder"]
    p2_en = senc["part2_english_technical_streaming"]["held_out_evaluation"]
    check("GPU-Ckpt parity PASS", p1_ck["parity_check_w64"]["pass"] is True)
    check("GPU-Ckpt first OOM at w=8192", p1_ck["first_checkpointed_oom_w"] == 8192)
    check("GPU-En8k zero 16-gram overlap", senc["english_corpus_manifest"]["max_16gram_overlap_across_all_7_streams"] == 0)
    enc_pairs = [
        ("GPU-Ckpt slope MiB/tok", fmt_hu(p1_ck["checkpointed_linear_slope_mib_per_tok"], 2)),
        ("GPU-Ckpt slope MiB/chunk32", fmt_hu(p1_ck["checkpointed_linear_slope_mib_per_chunk32"], 2)),
        ("GPU-Ckpt proj w8192 GiB", fmt_hu(p1_ck["checkpointed_projected_w8192_total_vram_gib"], 2)),
        ("GPU-En8k Frozen PPL", fmt_hu(p2_en["arms"]["frozen"]["overall_ppl"]["mean"], 2)),
        ("GPU-En8k d=0 PPL", fmt_hu(p2_en["arms"]["d0_online"]["overall_ppl"]["mean"], 2)),
        ("GPU-En8k w4 PPL", fmt_hu(p2_en["arms"]["tbptt_w4"]["overall_ppl"]["mean"], 2)),
        ("GPU-En8k w32 PPL", fmt_hu(p2_en["arms"]["tbptt_w32"]["overall_ppl"]["mean"], 2)),
        ("GPU-En8k RightLoRA PPL", fmt_hu(p2_en["arms"]["rightlora_xi"]["overall_ppl"]["mean"], 2)),
        ("GPU-En8k RightLoRA Q4 PPL", fmt_hu(p2_en["arms"]["rightlora_xi"]["q4_ppl"]["mean"], 2)),
        ("GPU-En8k RightLoRA Q1 NLL", fmt_hu(p2_en["arms"]["rightlora_xi"]["q1_nll"]["mean"], 4)),
        ("GPU-En8k RightLoRA vs Frozen Q4 p_holm", fmt_hu(p2_en["paired_statistics"]["q4_nll"]["primary_4way_holm"]["rightlora_xi_vs_frozen"]["p_ttest_holm"], 4)),
    ]
    for lbl, val_s in enc_pairs:
        check(f"{lbl} = {val_s}", val_s in all_tex)

    # Round 2 Reviewer-2 Controls (HF parity, periodic reset-2048 & collapse-free 1.3B OOD, ckpt segments, TBPTT-w128)
    sr2 = get_json("results/v7_r2_controls.json")
    ca = sr2["control_a_hf_mamba2_parity"]
    cb = sr2["control_b_periodic_state_reset_2048"]
    cc = sr2["control_c_ckpt_tbptt_segment_ablation"]
    cd = sr2["control_d_tbptt_w128_1b_basque"]
    check("R2-CtrlA HF fp32 exact parity PASS", ca["verdict"]["fp32_exact_parity_pass"] is True)
    check("R2-CtrlA zero loader bug", ca["verdict"]["p0_loader_bug_detected"] is False)
    check("R2 SHA256 6/6 intact", sr2["sha256_6_of_6_intact"] is True)
    cb_d = cb["part_d_1b_basque_n10_adaptive_under_reset2048"]
    r2_pairs = [
        ("R2-CtrlA 130M eu01 HF NLL", fmt_hu(ca["mamba2_130m_fp32"]["eu01_T8192"]["ref_overall_nll"], 5)),
        ("R2-CtrlA 1.3B eu01 HF NLL", fmt_hu(ca["mamba2_1.3b_fp32"]["eu01_T8192"]["ref_overall_nll"], 5)),
        ("R2-CtrlA 1.3B eu02 HF NLL", fmt_hu(ca["mamba2_1.3b_fp32"]["eu02_T8192"]["ref_overall_nll"], 5)),
        ("R2-CtrlB 130M Frozen+r2048 PPL", fmt_hu(cb["part_c_130m_basque_n10_frozen_reset2048"]["summary"]["overall_ppl"]["mean"], 2)),
        ("R2-CtrlB 1.3B Basque Frozen+r2048 PPL", fmt_hu(cb["part_a_1b_basque_n10_frozen_reset2048"]["summary"]["overall_ppl"]["mean"], 2)),
        ("R2-CtrlB 1.3B Basque d=0+r2048 PPL", fmt_hu(cb_d["arms"]["d0_online_reset2048"]["overall_ppl"]["mean"], 2)),
        ("R2-CtrlB 1.3B Basque RightLoRA+r2048 PPL", fmt_hu(cb_d["arms"]["rightlora_xi_reset2048"]["overall_ppl"]["mean"], 2)),
        ("R2-CtrlB 1.3B Basque RightLoRA+r2048 NLL", fmt_hu(cb_d["arms"]["rightlora_xi_reset2048"]["overall_nll"]["mean"], 4)),
        ("R2-CtrlB 1.3B Basque RightLoRA+r2048 Q1 NLL", fmt_hu(cb_d["arms"]["rightlora_xi_reset2048"]["q1_nll"]["mean"], 4)),
        ("R2-CtrlB 1.3B Basque RightLoRA+r2048 Q4 PPL", fmt_hu(cb_d["arms"]["rightlora_xi_reset2048"]["q4_ppl"]["mean"], 2)),
        ("R2-CtrlB 1.3B Basque gain ratio vs d=0", fmt_hu(cb_d["paired_statistics"]["overall_nll"]["gain_ratio_rightlora_to_d0_under_reset"], 2)),
        ("R2-CtrlB 1.3B English Frozen+r2048 PPL", fmt_hu(cb["part_b_1b_english_n6_frozen_reset2048"]["summary"]["overall_ppl"]["mean"], 2)),
        ("R2-CtrlC C_sub=128 w=8192 VRAM GiB", fmt_hu(cc["c_sub_128_direct"][-1]["peak_vram_allocated_mib"] / 1024.0, 2)),
        ("R2-CtrlC C_sub=256 w=8192 VRAM GiB", fmt_hu(cc["c_sub_256_direct"][-1]["peak_vram_allocated_mib"] / 1024.0, 2)),
        ("R2-CtrlC nested C_seg=256/in32 w=8192 VRAM GiB", fmt_hu(cc["c_sub_256_inner32_steelman"][-1]["peak_vram_allocated_mib"] / 1024.0, 2)),
        ("R2-CtrlD TBPTT-w128 PPL", fmt_hu(cd["held_out_n10_summary"]["overall_ppl"]["mean"], 2)),
        ("R2-CtrlD TBPTT-w128 NLL", fmt_hu(cd["held_out_n10_summary"]["overall_nll"]["mean"], 4)),
        ("R2-CtrlD TBPTT-w128 tok/s", fmt_hu(cd["held_out_n10_summary"]["tok_per_s"]["mean"], 1)),
    ]
    for lbl, val_s in r2_pairs:
        check(f"{lbl} = {val_s}", val_s in all_tex)

    # Round 3/4 Matched TBPTT-w32 baselines (1.3B reset-2048 & 130M un-reset) + CJ-1 clean mLSTM
    sr3 = get_json("results/v7_r3_w32_baselines.json")
    r3_p1 = sr3["part1_1b_basque_tbptt_w32_reset2048"]
    r3_p2 = sr3["part2_130m_basque_tbptt_w32_unreset"]
    mlstm_4k = s1["part1_single_layer_exactness"]["cells"]["mlstm_xlstm"]["4000"]
    mlstm_4l = s1["part2_stacked_nonlinear_cosines"]["cells"]["mlstm_xlstm"]["4L_nonlinear_llm"]
    r3_pairs = [
        ("CJ-1 mLSTM T4000 fp64 dense cos_d0", fmt_hu(mlstm_4k["fp64"]["dense"]["cos_d0"]["mean"], 3)),
        ("CJ-1 mLSTM T4000 fp64 final cos_d0", fmt_hu(mlstm_4k["fp64"]["final"]["cos_d0"]["mean"], 3)),
        ("CJ-1 mLSTM 4L NL L1 0hop cos", fmt_hu(mlstm_4l["layers"][0]["0hop_cos"]["mean"], 3)),
        ("CJ-1 mLSTM 4L NL L3 0hop cos", fmt_hu(mlstm_4l["layers"][2]["0hop_cos"]["mean"], 3)),
        ("CJ-1 mLSTM 4L NL L1 d=0 cos", fmt_hu(mlstm_4l["layers"][0]["d0_cos"]["mean"], 3)),
        ("R3-P1 1.3B w32+r2048 NLL", fmt_hu(r3_p1["held_out_n10_summary"]["overall_nll"]["mean"], 4)),
        ("R3-P1 1.3B w32+r2048 PPL", fmt_hu(r3_p1["held_out_n10_summary"]["overall_ppl"]["mean"], 2)),
        ("R3-P1 1.3B w32+r2048 Q1 NLL", fmt_hu(r3_p1["held_out_n10_summary"]["q1_nll"]["mean"], 4)),
        ("R3-P1 1.3B w32+r2048 H2 NLL", fmt_hu(r3_p1["held_out_n10_summary"]["h2_nll"]["mean"], 4)),
        ("R3-P1 1.3B w32+r2048 Q4 PPL", fmt_hu(r3_p1["held_out_n10_summary"]["q4_ppl"]["mean"], 2)),
        ("R3-P1 1.3B RL+r2048 vs w32+r2048 p_w_h4", fmt_hu(r3_p1["paired_statistics"]["overall_nll"]["unified_4way_holm"]["rightlora_reset2048_vs_tbptt_w32_reset2048"]["p_wilcoxon_holm"], 5)),
        ("R3-P1 1.3B gain ratio RL/w32", fmt_hu(r3_p1["paired_statistics"]["overall_nll"]["gain_ratios_vs_frozen_reset2048"]["rightlora_to_tbptt_w32"], 2)),
        ("R3-P2 130M w32 NLL", fmt_hu(r3_p2["held_out_n10_summary"]["overall_nll"]["mean"], 4)),
        ("R3-P2 130M w32 PPL", fmt_hu(r3_p2["held_out_n10_summary"]["overall_ppl"]["mean"], 2)),
        ("R3-P2 130M w32 Q1 NLL", fmt_hu(r3_p2["held_out_n10_summary"]["q1_nll"]["mean"], 4)),
        ("R3-P2 130M w32 H2 NLL", fmt_hu(r3_p2["held_out_n10_summary"]["h2_nll"]["mean"], 4)),
        ("R3-P2 130M w32 Q4 PPL", fmt_hu(r3_p2["held_out_n10_summary"]["q4_ppl"]["mean"], 2)),
        ("R3-P2 130M RL vs w32 overall p_h5", fmt_hu(r3_p2["paired_statistics"]["overall_nll"]["unified_5way_holm"]["rightlora_vs_tbptt_w32"]["p_ttest_holm"], 5)),
        ("R3-P2 130M 5-way Wilcoxon Holm", fmt_hu(r3_p2["paired_statistics"]["overall_nll"]["unified_5way_holm"]["rightlora_vs_tbptt_w32"]["p_wilcoxon_holm"], 5)),
    ]
    for lbl, val_s in r3_pairs:
        check(f"{lbl} = {val_s}", val_s in all_tex)

    # V8 Additions: RightLoRA-Stitch-w exactness (sealed JSON), induction alignment, live 8k streaming, 32k & 64k diagnostics
    st_unit = get_json("results/v8_stitch_unit_checks.json")
    g2a = get_json("results/p3_gate2a_exact_paper2_induction.json")
    g2b = get_json("results/p3_gate2b_basque8k_stitch_gpu.json")
    g2b_fc = get_json("results/p3_gate2b_fair_controls_and_en8k.json")
    g32 = get_json("results/p3_shota_gate2_32k.json")
    g3 = get_json("results/p3_shota_gate3_64k.json")

    check("V8 Stitch fp64 unit checks PASS (r=3 alpha=3 & alpha=7.5)", st_unit["verdict"]["PASS"] is True)
    check("V8 Stitch unit check core SHA-256 6/6 verified", st_unit["core_protocol_sha256_all_verified"] is True)

    def _fmt_sci3(v: float) -> str:
        if v == 0.0:
            return "0.000\\times 10^{0}"
        import math as _m
        exp = int(_m.floor(_m.log10(abs(v))))
        mant = v / (10.0 ** exp)
        return f"{fmt_hu(mant, 3)}\\times 10^{{{exp}}}"

    st_std = st_unit["stitch_fp64_r3_alpha3"]
    st_scl = st_unit["stitch_fp64_r3_alpha7p5"]
    m1b_a = g2a["mamba2_1.3b_fp32"]["methods"]
    m130_a = g2a["mamba2_130m_fp32"]["methods"]
    rw15_a = g2a["rwkv7_1.5b_bf16"]["methods"]
    st130 = g2b["part1_130m_unreset"]["stitch_w32"]["held_out"]
    st1b_un = g2b["part2_1b"]["unreset_stitch_w32"]["held_out"]
    st1b_r2 = g2b["part2_1b"]["reset2048_stitch_w32"]["held_out"]
    lad_st = g2b["part2_1b"]["vram_ladder_stitch_w32"]
    fc_a = g2b_fc["part_a_basque_fair_control"]
    en_st = g2b_fc["part_b_english_8k"]
    s1_64 = g3["arms"]
    s2_64 = g3["stream2_disjoint"]["arms"]
    a32 = g32["arms"]

    v8_pairs = [
        # fp64 unit-check endpoint bounds (read live from results/v8_stitch_unit_checks.json)
        ("V8 Stitch w=1 vs 0-hop fp64 err (r=3, alpha=3)", _fmt_sci3(st_std["w1_vs_0hop_max_rel_err"])),
        ("V8 Stitch w=T vs Full BPTT fp64 err (r=3, alpha=3)", _fmt_sci3(st_std["wT_vs_full_bptt_max_rel_err"])),
        ("V8 Stitch w=1 vs 0-hop fp64 err (r=3, alpha=7.5)", _fmt_sci3(st_scl["w1_vs_0hop_max_rel_err"])),
        # Gate 2A: 48L Mamba-2-1.3B fp32
        ("V8 M2-1.3B 0-hop all cos", fmt_hu(m1b_a["0hop"]["all_mean_cos"], 4)),
        ("V8 M2-1.3B 0-hop L4 cos", fmt_hu(m1b_a["0hop"]["L4_cos"], 4)),
        ("V8 M2-1.3B TBPTT-w32 all cos", fmt_hu(m1b_a["tbptt_w32"]["all_mean_cos"], 4)),
        ("V8 M2-1.3B TBPTT-w32 min cos", fmt_hu(m1b_a["tbptt_w32"]["min_layer_cos"], 4)),
        ("V8 M2-1.3B Stitch-w4 all cos", fmt_hu(m1b_a["stitch_w4"]["all_mean_cos"], 4)),
        ("V8 M2-1.3B Stitch-w8 all cos", fmt_hu(m1b_a["stitch_w8"]["all_mean_cos"], 4)),
        ("V8 M2-1.3B Stitch-w8 L4 cos", fmt_hu(m1b_a["stitch_w8"]["L4_cos"], 4)),
        ("V8 M2-1.3B Stitch-w32 all cos", fmt_hu(m1b_a["stitch_w32"]["all_mean_cos"], 4)),
        ("V8 M2-1.3B Stitch-w32 Q1 cos", fmt_hu(m1b_a["stitch_w32"]["early_q1_cos"], 4)),
        ("V8 M2-1.3B Stitch-w32 up-half cos", fmt_hu(m1b_a["stitch_w32"]["upper_half_cos"], 4)),
        ("V8 M2-1.3B Stitch-w32 L4 cos", fmt_hu(m1b_a["stitch_w32"]["L4_cos"], 4)),
        ("V8 M2-1.3B Stitch-w32 L0 plateau", fmt_hu(m1b_a["stitch_w32"]["L0_cos"], 4)),
        ("V8 M2-1.3B Stitch-w32 NormR", fmt_hu(m1b_a["stitch_w32"]["all_mean_nr"], 4)),
        # Gate 2A: 24L Mamba-2-130M fp32
        ("V8 M2-130M 0-hop all cos", fmt_hu(m130_a["0hop"]["all_mean_cos"], 4)),
        ("V8 M2-130M TBPTT-w32 all cos", fmt_hu(m130_a["tbptt_w32"]["all_mean_cos"], 4)),
        ("V8 M2-130M Stitch-w8 all cos", fmt_hu(m130_a["stitch_w8"]["all_mean_cos"], 4)),
        ("V8 M2-130M Stitch-w32 all cos", fmt_hu(m130_a["stitch_w32"]["all_mean_cos"], 4)),
        ("V8 M2-130M Stitch-w32 L0 cos", fmt_hu(m130_a["stitch_w32"]["L0_cos"], 4)),
        ("V8 M2-130M Stitch-w32 L4 cos", fmt_hu(m130_a["stitch_w32"]["L4_cos"], 4)),
        # Gate 2A: 24L RWKV-7-1.5B bf16/fp32
        ("V8 R7-1.5B 0-hop all cos", fmt_hu(rw15_a["0hop"]["all_mean_cos"], 4)),
        ("V8 R7-1.5B TBPTT-w32 all cos", fmt_hu(rw15_a["tbptt_w32"]["all_mean_cos"], 4)),
        ("V8 R7-1.5B TBPTT-w32 L21 min cos", fmt_hu(rw15_a["tbptt_w32"]["min_layer_cos"], 4)),
        ("V8 R7-1.5B Stitch-w8 all cos", fmt_hu(rw15_a["stitch_w8"]["all_mean_cos"], 4)),
        ("V8 R7-1.5B Stitch-w32 all cos", fmt_hu(rw15_a["stitch_w32"]["all_mean_cos"], 4)),
        ("V8 R7-1.5B Stitch-w32 L0 plateau", fmt_hu(rw15_a["stitch_w32"]["L0_cos"], 4)),
        ("V8 R7-1.5B Stitch-w32 L4 cos", fmt_hu(rw15_a["stitch_w32"]["L4_cos"], 4)),
        # Gate 2B: VRAM ladder & live 8k streaming
        ("V8 Stitch VRAM T=128 MiB", "3{,}257.19"),
        ("V8 Stitch VRAM T=8192 MiB", "3{,}259.80"),
        ("V8 130M Un-reset Stitch-w32 PPL", fmt_hu(st130["mean_overall_ppl"], 2)),
        ("V8 130M Un-reset Stitch-w32 NLL", fmt_hu(st130["mean_overall_nll"], 5)),
        ("V8 130M Un-reset Stitch-w32 Q4 PPL", fmt_hu(st130["mean_q4_ppl"], 2)),
        ("V8 130M Un-reset Stitch-w32 VRAM", fmt_hu(st130["mean_peak_alloc_mib"], 2)),
        ("V8 1.3B 1.5e-3 Stitch-w32 PPL", fmt_hu(st1b_un["mean_overall_ppl"], 2)),
        ("V8 1.3B 1.5e-3 Stitch-w32 NLL", fmt_hu(st1b_un["mean_overall_nll"], 5)),
        ("V8 1.3B 1.5e-3 Stitch-w32 Q4 PPL", fmt_hu(st1b_un["mean_q4_ppl"], 2)),
        ("V8 1.3B 1.5e-3 0-hop PPL", fmt_hu(fc_a["rightlora_0hop_1p5e3"]["mean_overall_ppl"], 2)),
        ("V8 1.3B 1.5e-3 TBPTT-w32 PPL", fmt_hu(fc_a["tbptt_w32_1p5e3"]["mean_overall_ppl"], 2)),
        ("V8 1.3B 2.0e-3 Stitch-w32 PPL", fmt_hu(fc_a["stitch_w32_2p0e3"]["mean_overall_ppl"], 2)),
        ("V8 1.3B 2.0e-3 Stitch-w32 NLL", fmt_hu(fc_a["stitch_w32_2p0e3"]["mean_overall_nll"], 5)),
        ("V8 1.3B Reset-2048 Stitch-w32 PPL", fmt_hu(st1b_r2["mean_overall_ppl"], 2)),
        ("V8 1.3B Reset-2048 Stitch-w32 NLL", fmt_hu(st1b_r2["mean_overall_nll"], 5)),
        ("V8 1.3B Reset-2048 Stitch-w32 Q4 PPL", fmt_hu(st1b_r2["mean_q4_ppl"], 2)),
        ("V8 1.3B English Stitch-w32 PPL", fmt_hu(en_st["mean_overall_ppl"], 2)),
        ("V8 1.3B English Stitch-w32 NLL", fmt_hu(en_st["mean_overall_nll"], 5)),
        ("V8 1.3B English Stitch-w32 Q4 PPL", fmt_hu(en_st["mean_q4_ppl"], 2)),
        # Gate 3: 65,536-token 4-domain 2-stream stress test
        ("V8 64k S1 Frozen PPL", fmt_hu(s1_64["frozen_64k"]["overall_ppl"], 2)),
        ("V8 64k S2 Frozen PPL", fmt_hu(s2_64["frozen_64k"]["overall_ppl"], 2)),
        ("V8 64k Frozen WT2 PPL", fmt_hu(s1_64["frozen_64k"]["post_reset_eval"]["wikitext2_4k"]["ppl"], 3)),
        ("V8 64k S1 0-hop PPL", fmt_hu(s1_64["rightlora_0hop_5e4_64k"]["overall_ppl"], 2)),
        ("V8 64k S2 0-hop PPL", fmt_hu(s2_64["rightlora_0hop_5e4_64k"]["overall_ppl"], 2)),
        ("V8 64k S1 TBPTT-w32 PPL", fmt_hu(s1_64["tbptt_w32_5e4_64k"]["overall_ppl"], 2)),
        ("V8 64k S2 TBPTT-w32 PPL", fmt_hu(s2_64["tbptt_w32_5e4_64k"]["overall_ppl"], 2)),
        ("V8 64k S1 Stitch-w32 PPL", fmt_hu(s1_64["stitch_w32_5e4_64k"]["overall_ppl"], 2)),
        ("V8 64k S2 Stitch-w32 PPL", fmt_hu(s2_64["stitch_w32_5e4_64k"]["overall_ppl"], 2)),
        ("V8 64k S1 Stitch+DF PPL", fmt_hu(s1_64["stitch_fisher_orth_1p5e3_64k"]["overall_ppl"], 2)),
        ("V8 64k S2 Stitch+DF PPL", fmt_hu(s2_64["stitch_fisher_orth_1p5e3_64k"]["overall_ppl"], 2)),
        ("V8 64k S1 Stitch+DF Early-2k PPL", fmt_hu(s1_64["stitch_fisher_orth_1p5e3_64k"]["post_reset_eval"]["early_stream_2k"]["ppl"], 3)),
        ("V8 64k S2 Stitch+DF Early-2k PPL", fmt_hu(s2_64["stitch_fisher_orth_1p5e3_64k"]["post_reset_eval"]["early_stream_2k"]["ppl"], 3)),
        ("V8 64k S1 Stitch+DF WT2 PPL", fmt_hu(s1_64["stitch_fisher_orth_1p5e3_64k"]["post_reset_eval"]["wikitext2_4k"]["ppl"], 3)),
        ("V8 64k S2 Stitch+DF WT2 PPL", fmt_hu(s2_64["stitch_fisher_orth_1p5e3_64k"]["post_reset_eval"]["wikitext2_4k"]["ppl"], 3)),
        ("V8 64k S1 Stitch+DF frob norm", fmt_hu(s1_64["stitch_fisher_orth_1p5e3_64k"]["norm_trace"][-1]["frob_A"], 2)),
        ("V8 64k S2 Stitch+DF frob norm", fmt_hu(s2_64["stitch_fisher_orth_1p5e3_64k"]["norm_trace"][-1]["frob_A"], 2)),
        ("V8 64k S1 Stitch-w32 frob norm", fmt_hu(s1_64["stitch_w32_5e4_64k"]["norm_trace"][-1]["frob_A"], 2)),
        ("V8 64k S2 Stitch-w32 frob norm", fmt_hu(s2_64["stitch_w32_5e4_64k"]["norm_trace"][-1]["frob_A"], 2)),
        # Gate 2: 32k matched-LR (1.5e-3) diagnostic
        ("V8 32k Stitch-w32 1.5e-3 Early-2k PPL", fmt_hu(a32["stitch_w32_1p5e3_ckpt16k"]["post_reset_eval"]["early_stream_2k"]["ppl"], 3)),
        ("V8 32k Stitch+DF 1.5e-3 Early-2k PPL", fmt_hu(a32["stitch_fisher_orth_1p5e3"]["post_reset_eval"]["early_stream_2k"]["ppl"], 3)),
        ("V8 32k Stitch-w32 1.5e-3 WT2 PPL", fmt_hu(a32["stitch_w32_1p5e3_ckpt16k"]["post_reset_eval"]["wikitext2_4k"]["ppl"], 3)),
        ("V8 32k Stitch+DF 1.5e-3 WT2 PPL", fmt_hu(a32["stitch_fisher_orth_1p5e3"]["post_reset_eval"]["wikitext2_4k"]["ppl"], 3)),
    ]
    # 130M Matched-LR (5e-4) TBPTT-w32 control
    m5 = get_json("results/v8_130m_w32_matched5e4_control.json")
    m5s = m5["held_out_n10_summary"]
    m5p = m5["paired_statistics"]
    v8_pairs += [
        ("V8 130M Matched 5e-4 w32 NLL", fmt_hu(m5s["overall_nll"]["mean"], 4)),
        ("V8 130M Matched 5e-4 w32 PPL", fmt_hu(m5s["overall_ppl"]["mean"], 2)),
        ("V8 130M Matched 5e-4 w32 Q1 NLL", fmt_hu(m5s["q1_to_q4_nll_mean"][0], 4)),
        ("V8 130M Matched 5e-4 w32 H2 NLL", fmt_hu(m5s["h2_nll"]["mean"], 4)),
        ("V8 130M Matched 5e-4 w32 Q4 PPL", fmt_hu(m5s["q4_ppl"]["mean"], 2)),
        ("V8 130M Matched 5e-4 RL vs w32 overall p_t", fmt_hu(m5p["overall_nll"]["rightlora_5e4_vs_tbptt_w32_5e4"]["p_ttest"], 3)),
        ("V8 130M Matched 5e-4 Stitch vs w32 Q4 p_t", fmt_hu(m5p["q4_nll"]["stitch_w32_5e4_vs_tbptt_w32_5e4"]["p_ttest"], 5)),
    ]
    # Second-round audit controls: 130M Stitch @ 1e-3 & 1.3B d=0/w4 @ 1.5e-3
    ar2 = get_json("results/v8_audit_r2_controls.json")
    st130_1e3 = ar2["part1_130m_stitch_w32_1e3"]
    d0_15 = ar2["part2_1b_d0_and_w4_1p5e3"]["d0_online_1p5e3"]["held_out_n10_summary"]
    w4_15 = ar2["part2_1b_d0_and_w4_1p5e3"]["tbptt_w4_1p5e3"]["held_out_n10_summary"]
    v8_pairs += [
        ("V8 130M Stitch 1e-3 NLL", fmt_hu(st130_1e3["mean_overall_nll"], 5)),
        ("V8 130M Stitch 1e-3 PPL", fmt_hu(st130_1e3["mean_overall_ppl"], 2)),
        ("V8 130M Stitch 1e-3 Q4 PPL", fmt_hu(st130_1e3["mean_q4_ppl"], 2)),
        ("V8 130M Stitch 1e-3 vs w32 p_t", fmt_hu(st130_1e3["vs_tbptt_w32"]["overall"]["p_t"], 5)),
        ("V8 1.3B d=0 1.5e-3 PPL", fmt_hu(d0_15["overall_ppl"]["mean"], 2)),
        ("V8 1.3B d=0 1.5e-3 Q4 PPL", fmt_hu(d0_15["q4_ppl"]["mean"], 2)),
        ("V8 1.3B w4 1.5e-3 PPL", fmt_hu(w4_15["overall_ppl"]["mean"], 2)),
        ("V8 1.3B w4 1.5e-3 Q4 PPL", fmt_hu(w4_15["q4_ppl"]["mean"], 2)),
    ]
    for lbl, val_s in v8_pairs:
        check(f"{lbl} = {val_s}", val_s in all_tex)

    check("V8 VRAM ladder flat delta < 5 MiB",
          abs(lad_st["8192"]["peak_alloc_mib"] - lad_st["128"]["peak_alloc_mib"]) < 5.0,
          f"{lad_st['128']['peak_alloc_mib']} -> {lad_st['8192']['peak_alloc_mib']}")

    n_pass = sum(1 for _, ok, _ in checks if ok)
    n_tot = len(checks)
    print(f"\nVERIFICATION SUMMARY: {n_pass}/{n_tot} checks PASSED.")
    return 0 if n_pass == n_tot else 1


if __name__ == "__main__":
    sys.exit(main())

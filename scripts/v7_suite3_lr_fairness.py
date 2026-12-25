#!/usr/bin/env python3
"""Suite V7-3 Addendum: Per-Arm Dev-Seed LR Fairness & s=51002 Diagnostic.

Strictly imports exact model/step/data routines from `scripts/v7_suite3_pretrained_llm_cpu.py`
without modifying `results/v7_suite3_pretrained_llm_cpu.json` or any frozen `src/rightlora/` file.

Deliverables saved to `results/v7_suite3_lr_fairness.json`:
  1. Test 3B-1 dev seed `35001` LR sweep (`rwkv7_0.1b` & `mamba2_130m`):
     - `d0_online` and `tbptt_w4`: `lr in [5e-4, 1.0e-3, 1.5e-3, 3.0e-3, 5.0e-3]`
     - `ra_lora_xi`: `lr in [1.0e-3, 1.5e-3, 3.0e-3]`
     - Automatically re-evaluates any baseline (`d0_online` or `tbptt_w4`) that beats its `1.5e-3`
       dev score across all 5 held-out seeds `51001..51005` and computes paired Holm-Bonferroni
       statistics against locked `ra_lora_xi` (`lr=1.5e-3`) from `results/v7_suite3_pretrained_llm_cpu.json`.
  2. Test 3B-2 Basque OOD dev article `wiki_eu_ai.txt` LR sweep (`rwkv7_0.1b` & `mamba2_130m`):
     - `d0_online`, `tbptt_w4`, `ra_lora_xi`: `lr in [1e-4, 2e-4, 5e-4, 1e-3]` (+ `frozen`)
     - Automatically evaluates any arm on `mamba2_130m` (and `rwkv7_0.1b` if better than `5e-4`)
       that improves over `5e-4` on `wiki_eu_ai.txt` across the 5 held-out Basque articles.
  3. Exact `s=51002` RWKV-7 per-quarter `Q1..Q4` diagnostic vs the other 4 held-out seeds.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from rightlora import RightActionValueLoRA
import v7_suite3_pretrained_llm_cpu as s3

CACHE_DIR = REPO_ROOT / "data" / "pretrained_v7" / "suite3_lr_fairness_cache"
OUT_PATH = REPO_ROOT / "results" / "v7_suite3_lr_fairness.json"
MAIN_RESULTS = REPO_ROOT / "results" / "v7_suite3_pretrained_llm_cpu.json"

DEV_SEED_3B1 = 35001
DEV_DOC_3B2 = "wiki_eu_ai.txt"
HELD_OUT_SEEDS = s3.HELD_OUT_SEEDS
OOD_TEST_FILES = s3.OOD_TEST_FILES


def _run_3b1_lr(cfg: Tuple[str, str, float, int]) -> Dict[str, Any]:
    """Run one Test 3B-1 stream with custom LR (cached cleanly in suite3_lr_fairness_cache)."""
    model_name, arm, lr, seed = cfg
    lr_tag = f"{lr:.0e}".replace("+", "").replace("-0", "-")
    if lr == 1.5e-3:
        lr_tag = "1p5e-3"
    cache_file = CACHE_DIR / f"f3b1_{model_name}_{arm}_lr{lr_tag}_s{seed}.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    torch.set_num_threads(1)
    sp = s3.MODEL_SPECS[model_name]
    L, M, P, K, D = sp["L"], sp["M"], sp["P"], sp["K"], sp["D"]
    r, alpha = 8, 16.0
    n_docs, span = 96, 64

    with open(s3.DATA_DIR / "datasets" / "wikitext2_test.txt", "r", encoding="utf-8", errors="ignore") as f:
        wt_lines = [ln.strip() for ln in f if len(ln.strip()) > 120 and not ln.strip().startswith("=")]
    tok = s3.load_tokenizer(model_name)
    w = s3.load_weights(model_name, torch.float32)
    docs, dst_ids = s3.build_wikitext_codebook_docs(tok, wt_lines, n_docs=n_docs, span=span, seed=seed)

    use_cpp = (arm == "ra_lora_xi")
    ads = [
        RightActionValueLoRA(D, M, P, K, rank=r, alpha=alpha, seed=seed + 131 * l, use_cpp=use_cpp)
        for l in range(L)
    ]
    if arm in ("ra_lora_xi", "d0_online"):
        for ad in ads:
            ad.A_r.requires_grad_(False)
    opt = torch.optim.Adam([ad.A_r for ad in ads], lr=lr)

    losses: List[float] = []
    hits_vocab: List[int] = []
    hits_4way: List[int] = []
    tot_toks = 0
    t0 = time.perf_counter()

    for toks, q_pos in docs:
        q_dict = dict(q_pos)
        T = len(toks)
        tot_toks += T
        st = s3.init_states(model_name)
        for ad in ads:
            ad.reset_state(1)

        if arm == "tbptt_w4":
            opt.zero_grad()
            q_sorted = sorted(q_dict.keys())
            active_t = set()
            for qp in q_sorted:
                for tt in range(max(0, qp - 3), qp + 1):
                    active_t.add(tt)
            n_q = float(len(q_sorted))
            for t in range(T):
                is_q = (t in q_dict)
                if t not in active_t:
                    with torch.no_grad():
                        if model_name == "rwkv7_0.1b":
                            s3.rwkv7_step_bptt(toks[t], st, w, ads=ads, compute_logits=False)
                        else:
                            s3.mamba2_step_bptt(toks[t], st, w, ads=ads, compute_logits=False)
                else:
                    logits = (
                        s3.rwkv7_step_bptt(toks[t], st, w, ads=ads, compute_logits=is_q)
                        if model_name == "rwkv7_0.1b"
                        else s3.mamba2_step_bptt(toks[t], st, w, ads=ads, compute_logits=is_q)
                    )
                    if is_q:
                        tgt = q_dict[t]
                        lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt]))
                        losses.append(float(lt.item()))
                        hits_vocab.append(int(logits.argmax().item() == tgt))
                        hits_4way.append(int(dst_ids[logits[dst_ids].argmax().item()] == tgt))
                        (lt / n_q).backward()
                        for l in range(L):
                            for sk in st[l]:
                                st[l][sk] = st[l][sk].detach()
            with torch.no_grad():
                tot_sq = sum(ad.A_r.grad.square().sum().item() for ad in ads if ad.A_r.grad is not None)
                sc = min(1.0, 5.0 / (math.sqrt(tot_sq) + 1e-12))
                for ad in ads:
                    if ad.A_r.grad is not None:
                        ad.A_r.grad.mul_(sc)
            opt.step()
            opt.zero_grad()
        else:
            mode_str = "xi" if arm == "ra_lora_xi" else "d0"
            grad_acc = [torch.zeros_like(ad.A_r) for ad in ads]
            n_q = 0
            for t in range(T):
                is_q = (t in q_dict)
                if model_name == "rwkv7_0.1b":
                    logits, ps, pp, qd, bz = s3.rwkv7_step_online(toks[t], st, w, ads, mode=mode_str, need_grad=is_q)
                else:
                    logits, probes, qd = s3.mamba2_step_online(toks[t], st, w, ads, mode=mode_str, need_grad=is_q)
                if is_q:
                    tgt = q_dict[t]
                    lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt]))
                    losses.append(float(lt.item()))
                    hits_vocab.append(int(logits.argmax().item() == tgt))
                    hits_4way.append(int(dst_ids[logits[dst_ids].argmax().item()] == tgt))
                    lt.backward()
                    n_q += 1
                    with torch.no_grad():
                        for l in range(L):
                            if model_name == "rwkv7_0.1b":
                                g = (
                                    ads[l].state.compute_grad(ps[l].grad)
                                    if mode_str == "xi"
                                    else torch.einsum("hp,hr->hpr", ps[l].grad, qd[l])
                                ) + torch.einsum("hp,hr->hpr", pp[l].grad, bz[l])
                            else:
                                g = (
                                    ads[l].state.compute_grad(probes[l].grad)
                                    if mode_str == "xi"
                                    else torch.einsum("hp,hr->hpr", probes[l].grad, qd[l])
                                )
                            grad_acc[l].add_(g)
            if n_q > 0:
                with torch.no_grad():
                    tot_sq = sum((grad_acc[l] / n_q).square().sum().item() for l in range(L))
                    sc = min(1.0, 5.0 / (math.sqrt(tot_sq) + 1e-12))
                    for l in range(L):
                        ads[l].A_r.grad = (grad_acc[l] / n_q) * sc
                opt.step()
                opt.zero_grad()

    wall_s = time.perf_counter() - t0
    q = len(hits_vocab) // 4
    q_acc = [100.0 * sum(hits_vocab[i * q:(i + 1) * q]) / q for i in range(4)]
    q_nll = [sum(losses[i * q:(i + 1) * q]) / q for i in range(4)]
    out = {
        "model_name": model_name,
        "arm": arm,
        "lr": lr,
        "seed": seed,
        "overall_nll": float(sum(losses) / len(losses)),
        "overall_acc": float(100.0 * sum(hits_vocab) / len(hits_vocab)),
        "q_nll": [float(x) for x in q_nll],
        "q_acc": [float(x) for x in q_acc],
        "q4_nll": float(q_nll[3]),
        "q4_acc": float(q_acc[3]),
        "wall_s": round(wall_s, 2),
        "ms_per_tok": round(wall_s * 1000.0 / tot_toks, 2),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def _run_3b2_lr(cfg: Tuple[str, str, float, str, int]) -> Dict[str, Any]:
    """Run one Test 3B-2 Basque OOD stream (2,048 toks, accum=32, alpha=8.0) with custom LR."""
    model_name, arm, lr, fname, seed = cfg
    stem = Path(fname).stem
    lr_tag = "0" if arm == "frozen" else f"{lr:.0e}".replace("+", "").replace("-0", "-")
    cache_file = CACHE_DIR / f"f3b2_{model_name}_{arm}_lr{lr_tag}_{stem}.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    torch.set_num_threads(1)
    sp = s3.MODEL_SPECS[model_name]
    L, M, P, K, D = sp["L"], sp["M"], sp["P"], sp["K"], sp["D"]
    r, alpha, accum, T_len = 8, 8.0, 32, 2048

    tok = s3.load_tokenizer(model_name)
    w = s3.load_weights(model_name, torch.float32)
    with open(s3.DATA_DIR / "datasets" / fname, "r", encoding="utf-8", errors="ignore") as f:
        raw_txt = f.read()
    toks = tok.encode(raw_txt)[:T_len + 1]
    T_actual = len(toks) - 1
    n_bytes = len(tok.decode(toks[1:]).encode("utf-8"))

    use_cpp = (arm == "ra_lora_xi")
    ads = [
        RightActionValueLoRA(D, M, P, K, rank=r, alpha=alpha, seed=seed + 131 * l, use_cpp=use_cpp)
        for l in range(L)
    ]
    if arm in ("ra_lora_xi", "d0_online", "frozen"):
        for ad in ads:
            ad.A_r.requires_grad_(False)
    opt = torch.optim.Adam([ad.A_r for ad in ads], lr=lr) if arm != "frozen" else None

    st = s3.init_states(model_name)
    losses: List[float] = []
    t0 = time.perf_counter()

    if arm == "frozen":
        with torch.no_grad():
            for t in range(T_actual):
                logits = (
                    s3.rwkv7_step_bptt(toks[t], st, w, ads=None)
                    if model_name == "rwkv7_0.1b"
                    else s3.mamba2_step_bptt(toks[t], st, w, ads=None)
                )
                losses.append(float(F.cross_entropy(logits.unsqueeze(0), torch.tensor([toks[t + 1]])).item()))
    elif arm == "tbptt_w4":
        opt.zero_grad()
        chunk_loss = torch.zeros(())
        chunk_len = 0
        tok_in_step = 0
        for t in range(T_actual):
            logits = (
                s3.rwkv7_step_bptt(toks[t], st, w, ads=ads)
                if model_name == "rwkv7_0.1b"
                else s3.mamba2_step_bptt(toks[t], st, w, ads=ads)
            )
            lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([toks[t + 1]]))
            losses.append(float(lt.item()))
            chunk_loss = chunk_loss + lt
            chunk_len += 1
            tok_in_step += 1
            if chunk_len == 4 or t == T_actual - 1:
                (chunk_loss / float(accum)).backward()
                chunk_loss = torch.zeros(())
                chunk_len = 0
                for l in range(L):
                    for sk in st[l]:
                        st[l][sk] = st[l][sk].detach()
            if tok_in_step >= accum or t == T_actual - 1:
                with torch.no_grad():
                    scale_fix = float(accum) / float(tok_in_step)
                    tot_sq = sum(
                        (ad.A_r.grad * scale_fix).square().sum().item()
                        for ad in ads
                        if ad.A_r.grad is not None
                    )
                    sc = min(1.0, 5.0 / (math.sqrt(tot_sq) + 1e-12)) * scale_fix
                    for ad in ads:
                        if ad.A_r.grad is not None:
                            ad.A_r.grad.mul_(sc)
                opt.step()
                opt.zero_grad()
                tok_in_step = 0
    else:
        mode_str = "xi" if arm == "ra_lora_xi" else "d0"
        grad_acc = [torch.zeros_like(ad.A_r) for ad in ads]
        step_c = 0
        for t in range(T_actual):
            if model_name == "rwkv7_0.1b":
                logits, ps, pp, qd, bz = s3.rwkv7_step_online(toks[t], st, w, ads, mode=mode_str, need_grad=True)
            else:
                logits, probes, qd = s3.mamba2_step_online(toks[t], st, w, ads, mode=mode_str, need_grad=True)
            lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([toks[t + 1]]))
            losses.append(float(lt.item()))
            lt.backward()
            step_c += 1
            with torch.no_grad():
                for l in range(L):
                    if model_name == "rwkv7_0.1b":
                        g = (
                            ads[l].state.compute_grad(ps[l].grad)
                            if mode_str == "xi"
                            else torch.einsum("hp,hr->hpr", ps[l].grad, qd[l])
                        ) + torch.einsum("hp,hr->hpr", pp[l].grad, bz[l])
                    else:
                        g = (
                            ads[l].state.compute_grad(probes[l].grad)
                            if mode_str == "xi"
                            else torch.einsum("hp,hr->hpr", probes[l].grad, qd[l])
                        )
                    grad_acc[l].add_(g)
            if step_c >= accum or t == T_actual - 1:
                with torch.no_grad():
                    tot_sq = sum((grad_acc[l] / step_c).square().sum().item() for l in range(L))
                    sc = min(1.0, 5.0 / (math.sqrt(tot_sq) + 1e-12))
                    for l in range(L):
                        ads[l].A_r.grad = (grad_acc[l] / step_c) * sc
                        grad_acc[l].zero_()
                opt.step()
                opt.zero_grad()
                step_c = 0

    wall_s = time.perf_counter() - t0
    q = T_actual // 4
    q_nll = [sum(losses[i * q:(i + 1) * q]) / q for i in range(4)]
    ov_nll = float(sum(losses) / T_actual)
    ov_bpb = float((sum(losses) / math.log(2.0)) / n_bytes)
    out = {
        "model_name": model_name,
        "arm": arm,
        "lr": lr,
        "file": fname,
        "seed": seed,
        "n_tokens": T_actual,
        "overall_nll": ov_nll,
        "overall_ppl": float(math.exp(ov_nll)),
        "overall_bpb": ov_bpb,
        "q_nll": [float(x) for x in q_nll],
        "q4_nll": float(q_nll[3]),
        "q4_ppl": float(math.exp(q_nll[3])),
        "wall_s": round(wall_s, 2),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def extract_s51002_diagnostic(main_data: Dict[str, Any]) -> Dict[str, Any]:
    """Exact Q1..Q4 Acc & NLL breakdown for RWKV-7 s=51002 vs the other 4 held-out seeds."""
    raw = [r for r in main_data["raw_test3b1_runs"] if r["model_name"] == "rwkv7_0.1b"]
    arms = ["frozen", "d0_online", "tbptt_w4", "ra_lora_xi", "full_bptt_lora"]
    diag: Dict[str, Any] = {}
    for arm in arms:
        s51002 = next(r for r in raw if r["arm"] == arm and r["seed"] == 51002)
        others = [r for r in raw if r["arm"] == arm and r["seed"] != 51002]
        diag[arm] = {
            "s51002": {
                "overall_acc": round(s51002["overall_acc"], 4),
                "overall_nll": round(s51002["overall_nll"], 4),
                "q_acc": [round(x, 4) for x in s51002["q_acc"]],
                "q_nll": [round(x, 4) for x in s51002["q_nll"]],
            },
            "other_4_seeds_mean": {
                "overall_acc": round(float(np.mean([r["overall_acc"] for r in others])), 4),
                "overall_nll": round(float(np.mean([r["overall_nll"] for r in others])), 4),
                "q_acc": [round(float(np.mean([r["q_acc"][i] for r in others])), 4) for i in range(4)],
                "q_nll": [round(float(np.mean([r["q_nll"][i] for r in others])), 4) for i in range(4)],
                "per_seed_overall_acc": {str(r["seed"]): round(r["overall_acc"], 4) for r in others},
                "per_seed_q4_acc": {str(r["seed"]): round(r["q4_acc"], 4) for r in others},
            },
        }
    return diag


def main() -> None:
    t_start = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(MAIN_RESULTS, "r", encoding="utf-8") as f:
        main_data = json.load(f)

    # 3. Extract s=51002 diagnostic immediately
    print("=== Part 3: RWKV-7 s=51002 Diagnostic ===", flush=True)
    s51002_diag = extract_s51002_diagnostic(main_data)
    for arm, info in s51002_diag.items():
        s2 = info["s51002"]
        o4 = info["other_4_seeds_mean"]
        print(
            f"  {arm:15s}: s51002 Acc={s2['overall_acc']:5.2f}% Q={s2['q_acc']} NLL={s2['overall_nll']:.3f} | "
            f"other4 Acc={o4['overall_acc']:5.2f}% Q={o4['q_acc']} NLL={o4['overall_nll']:.3f}",
            flush=True,
        )

    # 1. Test 3B-1 dev seed 35001 LR sweep
    print("\n=== Part 1A: Test 3B-1 Dev Seed 35001 LR Sweep (RWKV-7 & Mamba-2) ===", flush=True)
    base_lrs = [5e-4, 1.0e-3, 1.5e-3, 3.0e-3, 5.0e-3]
    xi_lrs = [1.0e-3, 1.5e-3, 3.0e-3]
    jobs_3b1_dev: List[Tuple[str, str, float, int]] = []
    for mn in ("rwkv7_0.1b", "mamba2_130m"):
        for arm in ("d0_online", "tbptt_w4"):
            for lr in base_lrs:
                jobs_3b1_dev.append((mn, arm, lr, DEV_SEED_3B1))
        for lr in xi_lrs:
            jobs_3b1_dev.append((mn, "ra_lora_xi", lr, DEV_SEED_3B1))

    with ProcessPoolExecutor(max_workers=10) as ex:
        res_3b1_dev = list(ex.map(_run_3b1_lr, jobs_3b1_dev))

    dev_3b1_summary: Dict[str, Dict[str, Any]] = {"rwkv7_0.1b": {}, "mamba2_130m": {}}
    heldout_3b1_jobs: List[Tuple[str, str, float, int]] = []
    selected_lrs_3b1: Dict[str, Dict[str, Any]] = {"rwkv7_0.1b": {}, "mamba2_130m": {}}

    for mn in ("rwkv7_0.1b", "mamba2_130m"):
        print(f"\n[{mn}] Dev Seed 35001 Sweep:", flush=True)
        for arm in ("d0_online", "tbptt_w4", "ra_lora_xi"):
            rows = [r for r in res_3b1_dev if r["model_name"] == mn and r["arm"] == arm]
            rows.sort(key=lambda x: x["lr"])
            dev_3b1_summary[mn][arm] = rows
            # Select dev-optimal LR by highest overall_acc (tie-break: lowest overall_nll)
            best_by_acc = max(rows, key=lambda x: (x["overall_acc"], -x["overall_nll"]))
            best_by_nll = min(rows, key=lambda x: x["overall_nll"])
            ref_1p5 = next(r for r in rows if abs(r["lr"] - 1.5e-3) < 1e-9)
            selected_lrs_3b1[mn][arm] = {
                "ref_1p5e3_acc": round(ref_1p5["overall_acc"], 4),
                "ref_1p5e3_nll": round(ref_1p5["overall_nll"], 4),
                "best_lr_by_acc": best_by_acc["lr"],
                "best_acc": round(best_by_acc["overall_acc"], 4),
                "best_acc_q4": round(best_by_acc["q4_acc"], 4),
                "best_lr_by_nll": best_by_nll["lr"],
                "best_nll": round(best_by_nll["overall_nll"], 4),
                "beats_1p5e3_on_acc": bool(best_by_acc["lr"] != 1.5e-3 and best_by_acc["overall_acc"] > ref_1p5["overall_acc"]),
                "beats_1p5e3_on_nll": bool(best_by_nll["lr"] != 1.5e-3 and best_by_nll["overall_nll"] < ref_1p5["overall_nll"]),
            }
            for r in rows:
                print(
                    f"  {arm:10s} lr={r['lr']:.1e}: Acc={r['overall_acc']:5.2f}% (Q4={r['q4_acc']:5.2f}%) | NLL={r['overall_nll']:.4f} (Q4={r['q4_nll']:.4f})",
                    flush=True,
                )
            if arm in ("d0_online", "tbptt_w4"):
                # Queue held-out re-evaluation for any distinct dev-optimal LR (by Acc or NLL) beating 1.5e-3
                lrs_to_eval = set()
                if selected_lrs_3b1[mn][arm]["beats_1p5e3_on_acc"]:
                    lrs_to_eval.add(best_by_acc["lr"])
                if selected_lrs_3b1[mn][arm]["beats_1p5e3_on_nll"]:
                    lrs_to_eval.add(best_by_nll["lr"])
                for best_lr in sorted(lrs_to_eval):
                    for s in HELD_OUT_SEEDS:
                        heldout_3b1_jobs.append((mn, arm, best_lr, s))

    heldout_3b1_results: Dict[str, Any] = {}
    if heldout_3b1_jobs:
        print(f"\n=== Part 1B: Running {len(heldout_3b1_jobs)} Held-Out Re-Evaluations for Dev-Optimal Baseline LRs ===", flush=True)
        with ProcessPoolExecutor(max_workers=10) as ex:
            ho_rows = list(ex.map(_run_3b1_lr, heldout_3b1_jobs))
        # Group by (model_name, arm, lr) and compare against locked ra_lora_xi (1.5e-3) from MAIN_RESULTS
        keys = sorted({(r["model_name"], r["arm"], r["lr"]) for r in ho_rows})
        for mn, arm, lr in keys:
            rows = sorted([r for r in ho_rows if r["model_name"] == mn and r["arm"] == arm and r["lr"] == lr], key=lambda x: x["seed"])
            xi_locked = sorted(
                [r for r in main_data["raw_test3b1_runs"] if r["model_name"] == mn and r["arm"] == "ra_lora_xi"],
                key=lambda x: x["seed"],
            )
            tag = f"{mn}__{arm}__lr_{lr:.1e}"
            pt_acc = s3.paired_tests([x["overall_acc"] for x in xi_locked], [x["overall_acc"] for x in rows])
            pt_q4acc = s3.paired_tests([x["q4_acc"] for x in xi_locked], [x["q4_acc"] for x in rows])
            pt_nll = s3.paired_tests([x["overall_nll"] for x in xi_locked], [x["overall_nll"] for x in rows])
            pt_q4nll = s3.paired_tests([x["q4_nll"] for x in xi_locked], [x["q4_nll"] for x in rows])
            heldout_3b1_results[tag] = {
                "model_name": mn,
                "arm": arm,
                "lr": lr,
                "overall_acc": s3.summarize_array([x["overall_acc"] for x in rows]),
                "q4_acc": s3.summarize_array([x["q4_acc"] for x in rows]),
                "overall_nll": s3.summarize_array([x["overall_nll"] for x in rows]),
                "q4_nll": s3.summarize_array([x["q4_nll"] for x in rows]),
                "q1_to_q4_acc_mean": [round(float(np.mean([x["q_acc"][i] for x in rows])), 4) for i in range(4)],
                "paired_xi_locked_vs_tuned_baseline": {
                    "overall_acc": pt_acc,
                    "q4_acc": pt_q4acc,
                    "overall_nll": pt_nll,
                    "q4_nll": pt_q4nll,
                },
                "xi_wins_seeds_overall_acc": sum(int(a["overall_acc"] > b["overall_acc"]) for a, b in zip(xi_locked, rows)),
                "xi_wins_seeds_overall_nll": sum(int(a["overall_nll"] < b["overall_nll"]) for a, b in zip(xi_locked, rows)),
                "raw": rows,
            }
            oa = heldout_3b1_results[tag]["overall_acc"]
            qa = heldout_3b1_results[tag]["q4_acc"]
            on = heldout_3b1_results[tag]["overall_nll"]
            print(
                f"  [HO] {tag}: Acc={oa['mean']:.2f}% [{oa['ci95_low']:.2f},{oa['ci95_high']:.2f}] | Q4={qa['mean']:.2f}% | "
                f"NLL={on['mean']:.4f} | Xi diff Acc={pt_acc['mean_diff']:+.2f} (p_t={pt_acc['p_ttest']:.4g}), "
                f"NLL={pt_nll['mean_diff']:+.4f} (p_t={pt_nll['p_ttest']:.4g}), wins={heldout_3b1_results[tag]['xi_wins_seeds_overall_acc']}/5",
                flush=True,
            )

        # Also build full per-model Holm-Bonferroni family using each baseline's dev-optimal LR (Acc criterion)
        for mn in ("rwkv7_0.1b", "mamba2_130m"):
            xi_locked = sorted(
                [r for r in main_data["raw_test3b1_runs"] if r["model_name"] == mn and r["arm"] == "ra_lora_xi"],
                key=lambda x: x["seed"],
            )
            fam_acc, fam_q4acc, fam_nll, fam_q4nll = {}, {}, {}, {}
            for arm in ("frozen", "d0_online", "tbptt_w4", "full_bptt_lora"):
                if arm in ("d0_online", "tbptt_w4") and selected_lrs_3b1[mn][arm]["beats_1p5e3_on_acc"]:
                    blr = selected_lrs_3b1[mn][arm]["best_lr_by_acc"]
                    comp_rows = heldout_3b1_results[f"{mn}__{arm}__lr_{blr:.1e}"]["raw"]
                else:
                    comp_rows = sorted(
                        [r for r in main_data["raw_test3b1_runs"] if r["model_name"] == mn and r["arm"] == arm],
                        key=lambda x: x["seed"],
                    )
                fam_acc[f"xi_vs_{arm}"] = s3.paired_tests([x["overall_acc"] for x in xi_locked], [x["overall_acc"] for x in comp_rows])
                fam_q4acc[f"xi_vs_{arm}"] = s3.paired_tests([x["q4_acc"] for x in xi_locked], [x["q4_acc"] for x in comp_rows])
                fam_nll[f"xi_vs_{arm}"] = s3.paired_tests([x["overall_nll"] for x in xi_locked], [x["overall_nll"] for x in comp_rows])
                fam_q4nll[f"xi_vs_{arm}"] = s3.paired_tests([x["q4_nll"] for x in xi_locked], [x["q4_nll"] for x in comp_rows])
            for fam in (fam_acc, fam_q4acc, fam_nll, fam_q4nll):
                s3.apply_holm_bonferroni(fam, "p_ttest")
            heldout_3b1_results[f"{mn}__holm_family_dev_optimal_baselines"] = {
                "overall_acc": fam_acc,
                "q4_acc": fam_q4acc,
                "overall_nll": fam_nll,
                "q4_nll": fam_q4nll,
            }

    # 2. Test 3B-2 Basque OOD dev article wiki_eu_ai.txt LR sweep
    print("\n=== Part 2A: Test 3B-2 Dev Article wiki_eu_ai.txt LR Sweep ===", flush=True)
    ood_lrs = [1e-4, 2e-4, 5e-4, 1e-3]
    jobs_3b2_dev: List[Tuple[str, str, float, str, int]] = []
    for mn in ("rwkv7_0.1b", "mamba2_130m"):
        jobs_3b2_dev.append((mn, "frozen", 0.0, DEV_DOC_3B2, DEV_SEED_3B1))
        for arm in ("d0_online", "tbptt_w4", "ra_lora_xi"):
            for lr in ood_lrs:
                jobs_3b2_dev.append((mn, arm, lr, DEV_DOC_3B2, DEV_SEED_3B1))

    with ProcessPoolExecutor(max_workers=10) as ex:
        res_3b2_dev = list(ex.map(_run_3b2_lr, jobs_3b2_dev))

    dev_3b2_summary: Dict[str, Dict[str, Any]] = {"rwkv7_0.1b": {}, "mamba2_130m": {}}
    selected_lrs_3b2: Dict[str, Dict[str, Any]] = {"rwkv7_0.1b": {}, "mamba2_130m": {}}
    heldout_3b2_jobs: List[Tuple[str, str, float, str, int]] = []

    for mn in ("rwkv7_0.1b", "mamba2_130m"):
        f_row = next(r for r in res_3b2_dev if r["model_name"] == mn and r["arm"] == "frozen")
        dev_3b2_summary[mn]["frozen"] = f_row
        print(f"\n[{mn}] wiki_eu_ai.txt frozen: NLL={f_row['overall_nll']:.4f} (PPL={f_row['overall_ppl']:.2f}, Q4={f_row['q4_nll']:.4f})", flush=True)
        for arm in ("d0_online", "tbptt_w4", "ra_lora_xi"):
            rows = sorted([r for r in res_3b2_dev if r["model_name"] == mn and r["arm"] == arm], key=lambda x: x["lr"])
            dev_3b2_summary[mn][arm] = rows
            best = min(rows, key=lambda x: x["overall_nll"])
            ref_5e4 = next(r for r in rows if abs(r["lr"] - 5e-4) < 1e-9)
            improves = bool(best["lr"] != 5e-4 and best["overall_nll"] < ref_5e4["overall_nll"])
            selected_lrs_3b2[mn][arm] = {
                "ref_5e4_nll": round(ref_5e4["overall_nll"], 4),
                "best_lr_by_nll": best["lr"],
                "best_nll": round(best["overall_nll"], 4),
                "best_ppl": round(best["overall_ppl"], 2),
                "beats_frozen": bool(best["overall_nll"] < f_row["overall_nll"]),
                "improves_over_5e4": improves,
            }
            for r in rows:
                print(
                    f"  {arm:10s} lr={r['lr']:.0e}: NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}, Q4={r['q4_nll']:.4f})",
                    flush=True,
                )
            # Re-evaluate any arm on mamba2_130m that improves over 5e-4 (and on rwkv7_0.1b if best beats frozen or 5e-4)
            if improves and mn == "mamba2_130m":
                for i, fn in enumerate(OOD_TEST_FILES):
                    heldout_3b2_jobs.append((mn, arm, best["lr"], fn, 51001 + i))
            elif improves and mn == "rwkv7_0.1b":
                # Also check rwkv7 at dev-optimal LR (e.g., 1e-4) to see if gentle LR avoids overshoot!
                for i, fn in enumerate(OOD_TEST_FILES):
                    heldout_3b2_jobs.append((mn, arm, best["lr"], fn, 51001 + i))

    heldout_3b2_results: Dict[str, Any] = {}
    if heldout_3b2_jobs:
        print(f"\n=== Part 2B: Running {len(heldout_3b2_jobs)} Held-Out Basque OOD Re-Evaluations ===", flush=True)
        with ProcessPoolExecutor(max_workers=10) as ex:
            ho2_rows = list(ex.map(_run_3b2_lr, heldout_3b2_jobs))
        keys2 = sorted({(r["model_name"], r["arm"], r["lr"]) for r in ho2_rows})
        for mn, arm, lr in keys2:
            rows = [
                next(r for r in ho2_rows if r["model_name"] == mn and r["arm"] == arm and r["lr"] == lr and r["file"] == fn)
                for fn in OOD_TEST_FILES
            ]
            f_rows = [
                next(r for r in main_data["raw_test3b2_runs"] if r["model_name"] == mn and r["arm"] == "frozen" and r["file"] == fn)
                for fn in OOD_TEST_FILES
            ]
            tag = f"{mn}__{arm}__lr_{lr:.0e}"
            pt_f = s3.paired_tests([x["overall_nll"] for x in rows], [x["overall_nll"] for x in f_rows])
            heldout_3b2_results[tag] = {
                "model_name": mn,
                "arm": arm,
                "lr": lr,
                "overall_nll": s3.summarize_array([x["overall_nll"] for x in rows]),
                "overall_ppl": s3.summarize_array([x["overall_ppl"] for x in rows]),
                "q4_nll": s3.summarize_array([x["q4_nll"] for x in rows]),
                "paired_vs_frozen_nll": pt_f,
                "raw": rows,
            }
            on = heldout_3b2_results[tag]["overall_nll"]
            op = heldout_3b2_results[tag]["overall_ppl"]
            print(
                f"  [HO-OOD] {tag}: NLL={on['mean']:.4f} (PPL={op['mean']:.2f}) | vs frozen diff={pt_f['mean_diff']:+.4f} (p_t={pt_f['p_ttest']:.4g})",
                flush=True,
            )

        # Pairwise comparison at dev-optimal LRs for both models
        for mn in ("rwkv7_0.1b", "mamba2_130m"):
            def _get_opt_rows(arm_name: str):
                if arm_name == "frozen":
                    return [
                        next(r for r in main_data["raw_test3b2_runs"] if r["model_name"] == mn and r["arm"] == "frozen" and r["file"] == fn)
                        for fn in OOD_TEST_FILES
                    ]
                blr = selected_lrs_3b2[mn][arm_name]["best_lr_by_nll"]
                t = f"{mn}__{arm_name}__lr_{blr:.0e}"
                if t in heldout_3b2_results:
                    return heldout_3b2_results[t]["raw"]
                return [
                    next(r for r in main_data["raw_test3b2_runs"] if r["model_name"] == mn and r["arm"] == arm_name and r["file"] == fn)
                    for fn in OOD_TEST_FILES
                ]
            xi_r = _get_opt_rows("ra_lora_xi")
            fam_nll = {}
            for other in ("frozen", "d0_online", "tbptt_w4"):
                orows = _get_opt_rows(other)
                fam_nll[f"xi_vs_{other}"] = s3.paired_tests([x["overall_nll"] for x in xi_r], [x["overall_nll"] for x in orows])
            s3.apply_holm_bonferroni(fam_nll, "p_ttest")
            heldout_3b2_results[f"{mn}__holm_family_dev_optimal"] = fam_nll

    payload = {
        "suite": "V7-3-LR-Fairness-Addendum",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "test3b1_dev_sweep_seed35001": dev_3b1_summary,
        "test3b1_dev_selected_lrs": selected_lrs_3b1,
        "test3b1_heldout_reeval_51001_51005": heldout_3b1_results,
        "test3b2_dev_sweep_wiki_eu_ai": dev_3b2_summary,
        "test3b2_dev_selected_lrs": selected_lrs_3b2,
        "test3b2_heldout_reeval_5_basque_docs": heldout_3b2_results,
        "rwkv7_s51002_diagnostic": s51002_diag,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n=== Suite V7-3 LR Fairness Addendum COMPLETE in {payload['total_wall_seconds']:.1f}s -> {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()

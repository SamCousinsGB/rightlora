#!/usr/bin/env python3
"""Paper 3 Gate 2B: Live 8,192-Token Basque Wikipedia Streaming Acid Test on AMD RX 7900 XTX.

Tests P1 (RightLoRA-Stitch-w: boundary-stitched H_init = H_prev.detach() + (A_r - A_r.detach()) @ Xi_prev.detach())
head-to-head against Paper 2's exact locked 0-hop RightLoRA AND TBPTT-w32 baselines on:
  Part 1: 24L Mamba-2-130M Un-Reset 8,192-token Basque Wikipedia (pure fp32 GPU, n=1 dev + n=10 held-out)
          Paper 2 double-dissociation target: 0-hop=93.52 PPL (wins Q1/H1), TBPTT-w32=89.18 PPL (wins H2/Q4).
          Tests: Stitch-w32 AND Stitch-w8 (4x smaller activation window than TBPTT-w32!).
  Part 2: 48L Mamba-2-1.3B Un-Reset AND Reset-2048 8,192-token Basque Wikipedia (bf16/fp32 GPU, n=1 dev + n=10 held-out)
          Paper 2 targets:
            - Un-reset:   0-hop=28.88 PPL, TBPTT-w32=28.47 PPL (tied, p=0.140)
            - Reset-2048: 0-hop+r2048=25.92 PPL, TBPTT-w32+r2048=26.23 PPL
          Tests: Stitch-w32 (un-reset & reset-2048) AND Stitch-w8 (un-reset & reset-2048)!

Strict protocol:
  - Identical n=1 dev article (`dev_wiki_eu_ai`, seed=35001) for independent per-arm LR lock.
  - Identical n=10 unseen held-out Basque articles (`eu_01..eu_10`, seeds 51001..51010, T=8192, accum=32, 256 Adam steps).
  - Exact paired-t and Wilcoxon signed-rank tests vs BOTH locked 0-hop RightLoRA and locked TBPTT-w32!
  - Live peak VRAM (MiB) and throughput (tok/s) recorded per run.

Outputs:
  - results/p3_gate2b_basque8k_stitch_gpu.json
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

from rightlora import RightActionValueLoRA
import v7_gpu_1b_live_adapt as base
import v7_r2_controls as r2
import v7_r3_w32_baselines as r3

DATA_DIR = REPO_ROOT / "data" / "pretrained_v7"
OOD8K_DIR = DATA_DIR / "datasets_ood8k"
MANIFEST_PATH = OOD8K_DIR / "manifest.json"
OUT_JSON = REPO_ROOT / "results" / "p3_gate2b_basque8k_stitch_gpu.json"

PRIOR_130M_EU = REPO_ROOT / "results" / "v7_ood_long_stream.json"
PRIOR_1B_EU = REPO_ROOT / "results" / "v7_gpu_1b_live_adapt.json"
PRIOR_R2 = REPO_ROOT / "results" / "v7_r2_controls.json"
PRIOR_R3 = REPO_ROOT / "results" / "v7_r3_w32_baselines.json"

T_LEN = 8192
RANK = 8
ALPHA = 8.0
ACCUM = 32
GRAD_CLIP = 5.0
DEV_SEED = 35001


def forward_chunk_stitch(
    inp_ids: torch.Tensor,
    model: Dict[str, Any],
    states: List[Dict[str, torch.Tensor]],
    ads: List[RightActionValueLoRA],
    is_1b: bool,
) -> torch.Tensor:
    """Exact differentiable chunkwise Mamba-2 forward WITH boundary-stitched Xi_t!

    At chunk entry: H_init = H_prev.detach() + (A_r - A_r.detach()) @ Xi_prev.detach().
    Advances Xi_t strictly under no_grad using exact chunkwise SSD weights (+12 MiB at 1.3B, +2.25 MiB at 130M).
    """
    spec = r3.SPEC_1B if is_1b else model["spec"]
    d_inner, conv_dim, M, P, K = spec["d_inner"], spec["conv_dim"], spec["M"], spec["P"], spec["K"]
    w_dtype = torch.bfloat16 if is_1b else model["weight_dtype"]
    C = inp_ids.shape[0]
    h = model["embedding"][inp_ids].float()
    res: Optional[torch.Tensor] = None

    for l, lw in enumerate(model["layers"]):
        stl = states[l]
        ad = ads[l]
        res = h if res is None else (res + h)
        x = base.rms_norm_fp32(res, lw["norm_w"])
        zxbcdt = F.linear(x.to(w_dtype), lw["in_proj_w"])
        z = zxbcdt[:, :d_inner]
        xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim].float()
        dt_in = zxbcdt[:, d_inner + conv_dim :].float()

        conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.T], dim=-1)
        stl["conv"] = conv_buf[:, -4:]
        xBC = F.silu(
            F.conv1d(conv_buf.unsqueeze(0), lw["conv_w"], lw["conv_b"], groups=conv_dim).squeeze(0).T
        )
        x_conv = xBC[:, :d_inner].view(C, M, P)
        B_t = xBC[:, d_inner : d_inner + K]
        C_t = xBC[:, d_inner + K :]
        x_write = x_conv + ad(x)
        dt = F.softplus(dt_in + lw["dt_bias"])

        # Boundary stitching: H_init == H_prev numerically, carries exact dH_prev/dA_r = I (x) Xi_prev!
        H_init = stl["H"].detach() + torch.matmul(ad.A_r - ad.A_r.detach(), stl["Xi"].detach())
        y_state, H_new = base.mamba2_ssd_chunk_differentiable(H_init, x_write, dt, B_t, C_t, lw["A"])
        stl["H"] = H_new

        # Advance Xi_t strictly under no_grad (exact chunkwise SSD update)
        with torch.no_grad():
            z_seq = ad.state.project_z(x.detach())  # [C, r]
            log_lam = (dt.detach() * lw["A"].unsqueeze(0)).transpose(0, 1)  # [M, C]
            g = torch.cumsum(log_lam, dim=-1)  # [M, C]
            g_last = g[:, -1:]
            exp_g_last = torch.exp(g_last).unsqueeze(-1)  # [M, 1, 1]
            scale_end = torch.exp(g_last - g)  # [M, C]
            w_z = (dt.detach().transpose(0, 1) * scale_end).unsqueeze(-1) * z_seq.unsqueeze(0)  # [M, C, r]
            stl["Xi"] = exp_g_last * stl["Xi"].detach() + torch.matmul(w_z.transpose(-1, -2), B_t.detach())

        y = y_state + lw["D"].view(1, M, 1) * x_conv
        y_gated = base.rms_norm_fp32(y.reshape(C, d_inner) * F.silu(z.float()), lw["mixer_norm_w"])
        h = F.linear(y_gated.to(w_dtype), lw["out_proj_w"]).float()

    h_f = base.rms_norm_fp32(res + h, model["norm_f"])
    return F.linear(h_f.to(w_dtype), model["lm_head"]).float()


def run_stitch_stream(
    toks: Sequence[int],
    model: Dict[str, Any],
    lr: float,
    seed: int,
    device: torch.device,
    *,
    is_1b: bool,
    window: int = 32,
    reset_every: int = 0,
    accum: int = ACCUM,
    grad_clip: float = GRAD_CLIP,
) -> Dict[str, Any]:
    """Run RightLoRA-Stitch-w (window divides accum=32, 256 Adam steps over T=8192)."""
    T_actual = len(toks) - 1
    assert T_actual % accum == 0 and accum % window == 0
    r3.clear_gpu(device)
    torch.cuda.reset_peak_memory_stats(device)

    toks_t = torch.tensor(toks, dtype=torch.long, device=device)
    spec = r3.SPEC_1B if is_1b else model["spec"]

    if is_1b:
        ads = base.build_adapters(seed=seed, device=device, rank=RANK, alpha=ALPHA, init_A_std=0.0, require_A_grad=True)
        states = base.init_gpu_states(device, include_xi=True, rank=RANK)
    else:
        ads = r3.build_adapters_generic(spec, seed=seed, device=device, rank=RANK, alpha=ALPHA, init_A_std=0.0, require_A_grad=True)
        states = r2.init_states_generic(spec, device)
        for stl in states:
            stl["Xi"] = torch.zeros((spec["M"], RANK, spec["K"]), dtype=torch.float32, device=device)

    opt = torch.optim.Adam([ad.A_r for ad in ads], lr=lr)
    losses_gpu = torch.empty((T_actual,), dtype=torch.float32, device=device)
    n_sub = accum // window

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for s in range(0, T_actual, accum):
        if reset_every > 0 and s > 0 and (s % reset_every == 0):
            with torch.no_grad():
                for stl in states:
                    stl["conv"].zero_()
                    stl["H"].zero_()
                    stl["Xi"].zero_()

        opt.zero_grad(set_to_none=True)
        for sub in range(n_sub):
            ws = s + sub * window
            we = ws + window
            inp_ids = toks_t[ws:we]
            tgt_ids = toks_t[ws + 1 : we + 1]
            logits_w = forward_chunk_stitch(inp_ids, model, states, ads, is_1b=is_1b)
            l_vec_w = F.cross_entropy(logits_w, tgt_ids, reduction="none")
            losses_gpu[ws:we] = l_vec_w.detach()
            (l_vec_w.sum() / float(accum)).backward()
            for stl in states:
                stl["H"] = stl["H"].detach()
                stl["conv"] = stl["conv"].detach()
                stl["Xi"] = stl["Xi"].detach()

        with torch.no_grad():
            tot_sq = torch.zeros((), dtype=torch.float32, device=device)
            for ad in ads:
                if ad.A_r.grad is not None:
                    tot_sq.add_(ad.A_r.grad.square().sum())
            gnorm = math.sqrt(float(tot_sq.item()))
            sc = min(1.0, grad_clip / (gnorm + 1e-12))
            for ad in ads:
                if ad.A_r.grad is not None:
                    ad.A_r.grad.mul_(sc)
        opt.step()
        opt.zero_grad(set_to_none=True)

    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)

    lc = losses_gpu.detach().cpu().numpy().astype(np.float64)
    q = T_actual // 4
    h = T_actual // 2
    overall_nll = float(lc.mean())
    q_nlls = [float(lc[i * q : (i + 1) * q].mean()) for i in range(4)]
    h1_nll = float(lc[:h].mean())
    h2_nll = float(lc[h:].mean())

    del ads, states, opt, toks_t, losses_gpu
    r3.clear_gpu(device)

    return {
        "overall_nll": overall_nll,
        "overall_ppl": math.exp(min(overall_nll, 50.0)),
        "h1_nll": h1_nll,
        "h2_nll": h2_nll,
        "q1_nll": q_nlls[0],
        "q2_nll": q_nlls[1],
        "q3_nll": q_nlls[2],
        "q4_nll": q_nlls[3],
        "q4_ppl": math.exp(min(q_nlls[3], 50.0)),
        "wall_s": round(wall_s, 3),
        "tok_s": round(T_actual / wall_s, 1),
        "peak_alloc_mib": round(peak_alloc_mib, 2),
        "peak_res_mib": round(peak_res_mib, 2),
        "finite": bool(np.isfinite(lc).all()),
    }


def paired_stats(cand: List[float], ref: List[float]) -> Dict[str, Any]:
    diff = np.array(cand) - np.array(ref)
    mean_diff = float(diff.mean())
    wins = int(np.sum(diff < 0.0))  # lower NLL is better
    t_stat, p_t = stats.ttest_rel(cand, ref)
    try:
        _, p_w = stats.wilcoxon(diff, alternative="two-sided", method="exact")
    except Exception:
        p_w = float("nan")
    dz = float(mean_diff / (diff.std(ddof=1) + 1e-12))
    return {
        "mean_diff_nats": round(mean_diff, 5),
        "wins_out_of_10": wins,
        "cohen_dz": round(dz, 3),
        "p_t": float(p_t),
        "p_wilcoxon": float(p_w),
    }


def load_eu_articles() -> Tuple[List[int], List[Dict[str, Any]]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    tok = base.SimpleGPTNeoXTokenizer(base.MAMBA2_TOK)

    def get_toks(rel_path: str) -> List[int]:
        txt = (OOD8K_DIR / rel_path).read_text(encoding="utf-8")
        ids = tok.encode(txt)
        assert len(ids) >= T_LEN + 1
        return ids[: T_LEN + 1]

    dev_toks = get_toks(manifest["dev"]["file"])
    test_articles = []
    for entry in manifest["test"]:
        test_articles.append({
            "slug": entry["slug"],
            "seed": int(entry["seed"]),
            "toks": get_toks(entry["file"]),
        })
    return dev_toks, test_articles


def load_paper2_locked_nlls(test_slugs: List[str]) -> Dict[str, Dict[str, List[float]]]:
    """Load exact locked per-article NLL arrays from Paper 2 sealed JSON logs."""
    d130 = json.loads(PRIOR_130M_EU.read_text(encoding="utf-8"))
    d1b = json.loads(PRIOR_1B_EU.read_text(encoding="utf-8"))
    dr2 = json.loads(PRIOR_R2.read_text(encoding="utf-8"))
    dr3 = json.loads(PRIOR_R3.read_text(encoding="utf-8"))

    def extract(rows_list, arm_filter: Optional[str] = None):
        by_slug = {}
        for row in rows_list:
            if arm_filter is not None and row.get("arm") != arm_filter:
                continue
            sl = row.get("slug") or row.get("article")
            by_slug[sl] = row
        out = {}
        for k in ("overall_nll", "q1_nll", "h1_nll", "h2_nll", "q4_nll"):
            vals = []
            for sl in test_slugs:
                row = by_slug[sl]
                if k in row:
                    vals.append(float(row[k]))
                elif k == "q1_nll":
                    vals.append(float(row["q_nll"][0]))
                elif k == "q4_nll":
                    vals.append(float(row["q_nll"][3]))
            out[k] = vals
        return out

    return {
        "130m_0hop": extract(d130["raw_held_out_runs"], arm_filter="ra_lora_xi"),
        "130m_w32": extract(dr3["part2_130m_basque_tbptt_w32_unreset"]["raw_held_out_runs"]),
        "1b_unreset_0hop": extract(d1b["raw_held_out_runs"], arm_filter="rightlora_xi"),
        "1b_unreset_w32": extract(d1b["raw_held_out_runs"], arm_filter="tbptt_w32"),
        "1b_r2048_0hop": extract(
            dr2["control_b_periodic_state_reset_2048"]["part_d_1b_basque_n10_adaptive_under_reset2048"]["raw_runs"]["rightlora_xi_reset2048"]
        ),
        "1b_r2048_w32": extract(dr3["part1_1b_basque_tbptt_w32_reset2048"]["raw_held_out_runs"]),
    }


def sweep_dev_lr(
    dev_toks: List[int],
    model: Dict[str, Any],
    device: torch.device,
    lr_grid: List[float],
    *,
    is_1b: bool,
    window: int,
    reset_every: int,
    label: str,
) -> Tuple[float, Dict[str, float]]:
    print(f"  [Dev LR Sweep: {label}] grid={lr_grid}")
    scores: Dict[str, float] = {}
    best_lr, best_nll = lr_grid[0], 1e9
    for lr in lr_grid:
        res = run_stitch_stream(
            dev_toks, model, lr=lr, seed=DEV_SEED, device=device,
            is_1b=is_1b, window=window, reset_every=reset_every,
        )
        scores[f"{lr:.1e}"] = round(res["overall_nll"], 5)
        print(f"    lr={lr:.1e} -> dev_nll={res['overall_nll']:.5f} (PPL={res['overall_ppl']:.2f}, {res['peak_alloc_mib']:.1f} MiB, {res['tok_s']:.0f} tok/s)")
        if res["overall_nll"] < best_nll:
            best_nll = res["overall_nll"]
            best_lr = lr
    print(f"    -> Locked dev-optimal lr = {best_lr:.1e} (dev_nll={best_nll:.5f})")
    return best_lr, scores


def eval_held_out_arm(
    test_articles: List[Dict[str, Any]],
    model: Dict[str, Any],
    lr: float,
    device: torch.device,
    *,
    is_1b: bool,
    window: int,
    reset_every: int,
    label: str,
    ref_0hop: Dict[str, List[float]],
    ref_w32: Dict[str, List[float]],
) -> Dict[str, Any]:
    print(f"\n  [Held-Out n=10: {label}, lr={lr:.1e}]")
    rows = []
    for art in test_articles:
        res = run_stitch_stream(
            art["toks"], model, lr=lr, seed=art["seed"], device=device,
            is_1b=is_1b, window=window, reset_every=reset_every,
        )
        res["slug"] = art["slug"]
        rows.append(res)

    def mean_k(k):
        return float(np.mean([r[k] for r in rows]))

    ov_nlls = [r["overall_nll"] for r in rows]
    q1_nlls = [r["q1_nll"] for r in rows]
    h1_nlls = [r["h1_nll"] for r in rows]
    h2_nlls = [r["h2_nll"] for r in rows]
    q4_nlls = [r["q4_nll"] for r in rows]

    st_vs_0hop = {
        "overall": paired_stats(ov_nlls, ref_0hop["overall_nll"]),
        "q1": paired_stats(q1_nlls, ref_0hop["q1_nll"]),
        "h1": paired_stats(h1_nlls, ref_0hop["h1_nll"]),
        "h2": paired_stats(h2_nlls, ref_0hop["h2_nll"]),
        "q4": paired_stats(q4_nlls, ref_0hop["q4_nll"]),
    }
    st_vs_w32 = {
        "overall": paired_stats(ov_nlls, ref_w32["overall_nll"]),
        "q1": paired_stats(q1_nlls, ref_w32["q1_nll"]),
        "h1": paired_stats(h1_nlls, ref_w32["h1_nll"]),
        "h2": paired_stats(h2_nlls, ref_w32["h2_nll"]),
        "q4": paired_stats(q4_nlls, ref_w32["q4_nll"]),
    }

    ref0_ppl = float(np.mean([math.exp(x) for x in ref_0hop["overall_nll"]]))
    refw_ppl = float(np.mean([math.exp(x) for x in ref_w32["overall_nll"]]))
    print(
        f"    MEAN PPL = {mean_k('overall_ppl'):.2f} (NLL={mean_k('overall_nll'):.4f}, Q1={mean_k('q1_nll'):.4f}, "
        f"H2={mean_k('h2_nll'):.4f}, Q4_PPL={mean_k('q4_ppl'):.2f}) | VRAM={mean_k('peak_alloc_mib'):.1f} MiB | {mean_k('tok_s'):.0f} tok/s"
    )
    print(
        f"    vs 0-hop ({ref0_ppl:.2f} PPL): overall diff={st_vs_0hop['overall']['mean_diff_nats']:+.4f} nats "
        f"({st_vs_0hop['overall']['wins_out_of_10']}/10, p_t={st_vs_0hop['overall']['p_t']:.2e}, p_w={st_vs_0hop['overall']['p_wilcoxon']:.4f})"
    )
    print(
        f"    vs TBPTT-w32 ({refw_ppl:.2f} PPL): overall diff={st_vs_w32['overall']['mean_diff_nats']:+.4f} nats "
        f"({st_vs_w32['overall']['wins_out_of_10']}/10, p_t={st_vs_w32['overall']['p_t']:.2e}, p_w={st_vs_w32['overall']['p_wilcoxon']:.4f}) | "
        f"Q1 {st_vs_w32['q1']['wins_out_of_10']}/10 (p={st_vs_w32['q1']['p_t']:.2e}) | H2 {st_vs_w32['h2']['wins_out_of_10']}/10 (p={st_vs_w32['h2']['p_t']:.2e})"
    )

    return {
        "lr": lr,
        "window": window,
        "reset_every": reset_every,
        "mean_overall_nll": round(mean_k("overall_nll"), 5),
        "mean_overall_ppl": round(mean_k("overall_ppl"), 2),
        "mean_q1_nll": round(mean_k("q1_nll"), 5),
        "mean_h1_nll": round(mean_k("h1_nll"), 5),
        "mean_h2_nll": round(mean_k("h2_nll"), 5),
        "mean_q4_nll": round(mean_k("q4_nll"), 5),
        "mean_q4_ppl": round(mean_k("q4_ppl"), 2),
        "mean_peak_alloc_mib": round(mean_k("peak_alloc_mib"), 2),
        "mean_tok_s": round(mean_k("tok_s"), 1),
        "vs_0hop": st_vs_0hop,
        "vs_tbptt_w32": st_vs_w32,
        "articles": rows,
    }


def main():
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.92, device)
    t_all = time.perf_counter()

    dev_toks, test_articles = load_eu_articles()
    test_slugs = [a["slug"] for a in test_articles]
    locked = load_paper2_locked_nlls(test_slugs)

    out: Dict[str, Any] = {"device": torch.cuda.get_device_name(0), "part1_130m_unreset": {}, "part2_1b": {}}

    # =========================================================================
    # Part 1: 24L Mamba-2-130M Un-Reset 8k Basque (fp32 GPU)
    # =========================================================================
    print("=====================================================================")
    print("Gate 2B Part 1: 24L Mamba-2-130M Un-Reset 8k Basque (fp32 GPU)")
    print("=====================================================================")
    model_130m = r2.load_mamba2_custom_gpu(r3.MAMBA2_130M_CKPT, r3.SPEC_130M, device, weight_dtype=torch.float32)

    # 1a. Stitch-w32 (same window as TBPTT-w32, +2.25 MiB trace!)
    lr_130_w32, grid_130_w32 = sweep_dev_lr(
        dev_toks, model_130m, device, [2e-4, 5e-4, 1e-3, 1.5e-3, 2e-3],
        is_1b=False, window=32, reset_every=0, label="130M Stitch-w32 un-reset",
    )
    res_130_w32 = eval_held_out_arm(
        test_articles, model_130m, lr_130_w32, device,
        is_1b=False, window=32, reset_every=0, label="130M Stitch-w32 un-reset",
        ref_0hop=locked["130m_0hop"], ref_w32=locked["130m_w32"],
    )
    out["part1_130m_unreset"]["stitch_w32"] = {"dev_grid": grid_130_w32, "held_out": res_130_w32}

    # 1b. Quick 1-article VRAM probe for Stitch-w8 (avoid slow 10-article sequential w=8 loop)
    vram_130_w8 = run_stitch_stream(
        dev_toks, model_130m, lr=5e-4, seed=DEV_SEED, device=device,
        is_1b=False, window=8, reset_every=0,
    )
    print(f"  [130M Stitch-w8 1-article dev probe]: dev_nll={vram_130_w8['overall_nll']:.5f}, VRAM={vram_130_w8['peak_alloc_mib']:.1f} MiB, {vram_130_w8['tok_s']:.0f} tok/s")
    out["part1_130m_unreset"]["stitch_w8_dev_probe"] = vram_130_w8

    del model_130m
    r3.clear_gpu(device)

    # Save incremental checkpoint after Part 1
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # =========================================================================
    # Part 2: 48L Mamba-2-1.3B Un-Reset AND Reset-2048 8k Basque (bf16/fp32 GPU)
    # =========================================================================
    print("\n=====================================================================")
    print("Gate 2B Part 2: 48L Mamba-2-1.3B Un-Reset & Reset-2048 8k Basque (GPU)")
    print("=====================================================================")
    model_1b = base.load_mamba2_1b_gpu_mixed(device)

    # 2a. 1.3B Un-Reset Stitch-w32
    lr_1b_un, grid_1b_un = sweep_dev_lr(
        dev_toks, model_1b, device, [5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3],
        is_1b=True, window=32, reset_every=0, label="1.3B Stitch-w32 un-reset",
    )
    res_1b_un = eval_held_out_arm(
        test_articles, model_1b, lr_1b_un, device,
        is_1b=True, window=32, reset_every=0, label="1.3B Stitch-w32 un-reset",
        ref_0hop=locked["1b_unreset_0hop"], ref_w32=locked["1b_unreset_w32"],
    )
    out["part2_1b"]["unreset_stitch_w32"] = {"dev_grid": grid_1b_un, "held_out": res_1b_un}

    # 2b. 1.3B Reset-2048 Stitch-w32
    lr_1b_r2, grid_1b_r2 = sweep_dev_lr(
        dev_toks, model_1b, device, [2e-4, 5e-4, 1e-3, 1.5e-3],
        is_1b=True, window=32, reset_every=2048, label="1.3B Stitch-w32 + reset-2048",
    )
    res_1b_r2 = eval_held_out_arm(
        test_articles, model_1b, lr_1b_r2, device,
        is_1b=True, window=32, reset_every=2048, label="1.3B Stitch-w32 + reset-2048",
        ref_0hop=locked["1b_r2048_0hop"], ref_w32=locked["1b_r2048_w32"],
    )
    out["part2_1b"]["reset2048_stitch_w32"] = {"dev_grid": grid_1b_r2, "held_out": res_1b_r2}

    # 2c. Quick 1-article VRAM & T-scaling ladder for 1.3B Stitch-w32 (T=128, 512, 2048, 8192 -> flat O(1)!)
    print("\n  [1.3B Stitch-w32 Live VRAM Scaling Ladder across T = 128 -> 8,192]")
    vram_ladder = {}
    for T_probe in (128, 512, 2048, 8192):
        r_p = run_stitch_stream(
            dev_toks[: T_probe + 1], model_1b, lr=5e-4, seed=DEV_SEED, device=device,
            is_1b=True, window=32, reset_every=0,
        )
        vram_ladder[str(T_probe)] = {"peak_alloc_mib": r_p["peak_alloc_mib"], "peak_res_mib": r_p["peak_res_mib"], "tok_s": r_p["tok_s"]}
        print(f"    T={T_probe:4d}: peak_alloc={r_p['peak_alloc_mib']:.2f} MiB | peak_res={r_p['peak_res_mib']:.2f} MiB | {r_p['tok_s']:.0f} tok/s")
    out["part2_1b"]["vram_ladder_stitch_w32"] = vram_ladder

    out["wall_s"] = round(time.perf_counter() - t_all, 2)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Gate 2B results to {OUT_JSON} in {out['wall_s']}s.")


if __name__ == "__main__":
    main()

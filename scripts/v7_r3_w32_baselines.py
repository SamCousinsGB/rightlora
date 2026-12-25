#!/usr/bin/env python3
"""Matched-Cadence TBPTT-w32 Baselines on AMD Radeon RX 7900 XTX.

Executes the matched-cadence TBPTT-w32 baselines and saves incrementally to
`results/v7_r3_w32_baselines.json`:

  Part 1: `TBPTT-w32 + reset-every-2048` on 48-layer Mamba-2-1.3B Basque (`n=10`,
          mixed bf16 weights + fp32 states/LoRA/Adam):
    - Exact same periodic reset-every-2048 protocol as Control B Part D in
      `results/v7_r2_controls.json` (resets SSM `H` and `conv1d` cache at
      t = 2048, 4096, 6144 while preserving `A_r` and Adam state).
    - Auto-interior dev LR sweep on `dev_wiki_eu_ai` over base grid
      `[2e-4, 5e-4, 1e-3, 1.5e-3, 2e-3]` (extending down to `1e-4`/`5e-5` or up to
      `3e-3`/`5e-3` if boundary hit), locking strictly by lowest dev `overall_nll`.
    - Locked held-out evaluation on all `n=10` unseen 8,192-token Basque Wikipedia
      articles (`seeds 51001..51010`, `C=32`, `accum=32`, `grad_clip=5.0`, 256 steps).
    - Unified 4-way (and 3-way / all-6 pairwise) Holm-Bonferroni paired-t and exact
      Wilcoxon statistics comparing `RightLoRA+r2048` vs `Frozen+r2048`, `d=0+r2048`,
      and `TBPTT-w32+r2048`, plus direct `TBPTT-w32+r2048` vs `RightLoRA+r2048`.

  Part 2: `TBPTT-w32` (un-reset) on 24-layer Mamba-2-130M Basque (`n=10`,
          pure `fp32` GPU matching CPU `fp32` to ~1e-5):
    - 1-article parity check of GPU fp32 130M `Frozen` against `v7_ood_long_stream.json`
      CPU `eu_01` (`abs_diff < 1e-4`), plus 130M `TBPTT-w32` fp32 gradient parity check
      vs sequential token-by-token BPTT on `T=32` (`grad_rel_err < 1e-5`).
    - Auto-interior dev LR sweep on `dev_wiki_eu_ai` over base grid
      `[2e-4, 5e-4, 1e-3, 1.5e-3]` (extending down/up if boundary hit), locking
      strictly by lowest dev `overall_nll`.
    - Locked held-out evaluation on all `n=10` held-out Basque articles
      (`seeds 51001..51010`, `C=32`, `accum=32`, `grad_clip=5.0`, 256 Adam steps).
    - Unified 5-way Holm-Bonferroni paired-t and exact Wilcoxon statistics comparing
      130M `RightLoRA` (from `v7_ood_long_stream.json`) vs `Frozen`, `Frozen+r2048`
      (`v7_r2_controls.json`), `d=0`, `TBPTT-w4`, and `TBPTT-w32`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from rightlora import RightActionValueLoRA
import v7_gpu_1b_live_adapt as base
import v7_r2_controls as r2

DATA_DIR = REPO_ROOT / "data" / "pretrained_v7"
OOD8K_DIR = DATA_DIR / "datasets_ood8k"
MANIFEST_PATH = OOD8K_DIR / "manifest.json"
MAMBA2_130M_CKPT = DATA_DIR / "mamba2_130m" / "pytorch_model.bin"
MAMBA2_1B_CKPT = DATA_DIR / "mamba2_1.3b" / "pytorch_model.bin"
MAMBA2_TOK = DATA_DIR / "mamba2_130m" / "tokenizer.json"

PRIOR_1B_EU_PATH = REPO_ROOT / "results" / "v7_gpu_1b_live_adapt.json"
PRIOR_R2_PATH = REPO_ROOT / "results" / "v7_r2_controls.json"
PRIOR_130M_EU_PATH = REPO_ROOT / "results" / "v7_ood_long_stream.json"
OUT_PATH = REPO_ROOT / "results" / "v7_r3_w32_baselines.json"

T_LEN = 8192
RANK = 8
ALPHA = 8.0
ACCUM = 32
CHUNK_SIZE = 32
GRAD_CLIP = 5.0
DEV_SEED = 35001
VRAM_CAP_GIB = 22.5

SPEC_130M = r2.SPEC_130M
SPEC_1B = base.SPEC


# =============================================================================
# Shared Utilities & Integrity Snapshot
# =============================================================================

def clear_gpu(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


def snapshot_rightlora_hashes() -> Dict[str, Any]:
    """Record SHA-256 of protocol files; strictly enforce adapters/core hashes (tolerates concurrent CJ-1 on cells.py)."""
    with open(base.PROTOCOL_PATH, "r", encoding="utf-8") as f:
        proto = json.load(f)
    checks: Dict[str, Any] = {}
    strict_untouched = [
        "src/rightlora/__init__.py",
        "src/rightlora/adapters.py",
        "src/rightlora/fast_cpp.py",
        "src/rightlora/verify.py",
        "csrc/rightlora_avx2_kernel.cpp",
    ]
    all_ok = True
    strict_ok = True
    for rel, expected in proto["frozen_sha256"].items():
        actual = base.sha256_file(REPO_ROOT / rel)
        ok = actual == expected
        if not ok:
            all_ok = False
            if rel in strict_untouched:
                strict_ok = False
        checks[rel] = {"expected": expected, "actual": actual, "match": ok}
    if not strict_ok:
        raise RuntimeError(f"Frozen non-cells src/rightlora/ SHA-256 mismatch: {checks}")
    return {
        "protocol_id": proto["protocol_id"],
        "all_6_verified": all_ok,
        "non_cells_5_of_5_verified": strict_ok,
        "files": checks,
    }


def load_or_init_payload(env_info: Dict[str, Any], hash_snap: Dict[str, Any]) -> Dict[str, Any]:
    if OUT_PATH.exists():
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {
            "suite": "V7-R3-W32-Baselines",
            "title": "Strongest Missing TBPTT-w32 Baselines: 1.3B Reset-2048 & 130M Un-Reset (AMD RX 7900 XTX)",
            "environment": env_info,
            "protocol_hparams": {
                "T_tokens": T_LEN,
                "rank": RANK,
                "alpha": ALPHA,
                "accum": ACCUM,
                "chunk_size": CHUNK_SIZE,
                "n_adam_steps_per_stream": T_LEN // ACCUM,
                "grad_clip": GRAD_CLIP,
                "include_D_skip": False,
                "dev_seed": DEV_SEED,
                "held_out_seeds": list(range(51001, 51011)),
                "dev_selection_criterion": "lowest_dev_overall_nll",
                "wilcoxon_n10_exact_floor": round(2.0 / (2 ** 10), 6),
            },
            "protocol_hash_snapshot_start": hash_snap,
            "completed_parts": [],
        }
    payload["environment"] = env_info
    payload["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
    return payload


def save_payload_incremental(payload: Dict[str, Any], part_key: str, part_data: Dict[str, Any]) -> None:
    payload[part_key] = part_data
    done = list(payload.get("completed_parts", []))
    if part_key not in done:
        done.append(part_key)
    payload["completed_parts"] = done
    payload["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
    bad = base._check_finite_recursive(part_data, path=part_key)
    assert not bad, f"Non-finite values detected in {part_key}: {bad[:10]}"
    payload["all_payload_values_finite"] = True
    base._atomic_write_json(OUT_PATH, payload)
    print(f"[SAVED INCREMENTAL] {part_key} -> {OUT_PATH}", flush=True)


def extract_rows_by_slug(
    rows: Sequence[Dict[str, Any]],
    expected_slugs: Sequence[str],
    metric_keys: Sequence[str],
) -> Dict[str, List[float]]:
    by_slug = {r["slug"]: r for r in rows}
    out: Dict[str, List[float]] = {}
    for mk in metric_keys:
        vals: List[float] = []
        for slug in expected_slugs:
            row = by_slug[slug]
            if mk in row:
                vals.append(float(row[mk]))
            elif mk == "q1_nll":
                vals.append(float(row["q_nll"][0]))
            elif mk == "q2_nll":
                vals.append(float(row["q_nll"][1]))
            elif mk == "q3_nll":
                vals.append(float(row["q_nll"][2]))
            elif mk == "q4_nll":
                vals.append(float(row["q_nll"][3]))
            elif mk == "q1_ppl":
                vals.append(float(math.exp(min(float(row["q_nll"][0]), 50.0))))
            elif mk == "q4_ppl":
                vals.append(float(math.exp(min(float(row["q_nll"][3]), 50.0))))
            elif mk == "h1_ppl":
                vals.append(float(math.exp(min(float(row["h1_nll"]), 50.0))))
            elif mk == "h2_ppl":
                vals.append(float(math.exp(min(float(row["h2_nll"]), 50.0))))
            else:
                raise KeyError(f"Metric {mk} not found in row for {slug}")
        out[mk] = vals
    return out


# =============================================================================
# Generic Mamba-2 TBPTT-w32 Helpers (Works for 1.3B bf16-mixed & 130M fp32)
# =============================================================================

def build_adapters_generic(
    spec: Dict[str, Any],
    seed: int,
    device: torch.device,
    *,
    rank: int = RANK,
    alpha: float = ALPHA,
    init_A_std: float = 0.0,
    require_A_grad: bool = True,
) -> List[RightActionValueLoRA]:
    L, D, M, P, K = spec["L"], spec["D"], spec["M"], spec["P"], spec["K"]
    ads: List[RightActionValueLoRA] = []
    for l in range(L):
        ad = RightActionValueLoRA(
            in_features=D,
            M=M,
            P=P,
            k=K,
            rank=rank,
            alpha=alpha,
            freeze_B=True,
            init_A_std=init_A_std,
            dtype=torch.float32,
            device=device,
            seed=seed + 131 * l,
            use_cpp=False,
        )
        ad.A_r.requires_grad_(require_A_grad)
        ads.append(ad)
    return ads


def forward_chunk_tbptt_generic(
    inp_ids: torch.Tensor,
    model: Dict[str, Any],
    states: List[Dict[str, torch.Tensor]],
    ads: List[RightActionValueLoRA],
) -> torch.Tensor:
    """Exact differentiable chunkwise Mamba-2 forward for TBPTT-w (any spec, fp32 or bf16 weights)."""
    spec = model["spec"]
    d_inner, conv_dim, M, P, K = spec["d_inner"], spec["conv_dim"], spec["M"], spec["P"], spec["K"]
    w_dtype = model["weight_dtype"]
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

        y_state, H_new = base.mamba2_ssd_chunk_differentiable(stl["H"], x_write, dt, B_t, C_t, lw["A"])
        stl["H"] = H_new
        y = y_state + lw["D"].view(1, M, 1) * x_conv
        y_gated = base.rms_norm_fp32(y.reshape(C, d_inner) * F.silu(z.float()), lw["mixer_norm_w"])
        h = F.linear(y_gated.to(w_dtype), lw["out_proj_w"]).float()

    h_f = base.rms_norm_fp32(res + h, model["norm_f"])
    return F.linear(h_f.to(w_dtype), model["lm_head"]).float()


def verify_130m_tbptt_w32_gradient_parity(
    dev_toks: Sequence[int],
    model_130m: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Verify 24L Mamba-2-130M fp32 chunkwise TBPTT-w32 matches sequential token-by-token BPTT on T=32."""
    spec = SPEC_130M
    L, d_inner, conv_dim, M, P, K = (
        spec["L"], spec["d_inner"], spec["conv_dim"], spec["M"], spec["P"], spec["K"]
    )
    T_chk = 32
    inp = torch.tensor(dev_toks[:T_chk], dtype=torch.long, device=device)
    tgt = torch.tensor(dev_toks[1 : T_chk + 1], dtype=torch.long, device=device)

    # Sequential token-by-token reference
    ads_seq = build_adapters_generic(spec, DEV_SEED, device, init_A_std=0.05, require_A_grad=True)
    st_seq = r2.init_states_generic(spec, device)
    losses_seq: List[float] = []
    acc_loss = torch.zeros((), dtype=torch.float32, device=device)
    for t in range(T_chk):
        h = model_130m["embedding"][inp[t]]
        res: Optional[torch.Tensor] = None
        for l in range(L):
            lw = model_130m["layers"][l]
            stl = st_seq[l]
            res = h if res is None else (res + h)
            x = base.rms_norm_fp32(res, lw["norm_w"])
            zxbcdt = F.linear(x, lw["in_proj_w"])
            z = zxbcdt[:d_inner]
            xBC_in = zxbcdt[d_inner : d_inner + conv_dim]
            dt_in = zxbcdt[d_inner + conv_dim :]
            cs = torch.cat([stl["conv"][:, 1:], xBC_in[:, None]], dim=-1)
            stl["conv"] = cs
            xBC = F.silu((cs * lw["conv_w"].squeeze(1)).sum(dim=-1) + lw["conv_b"])
            x_conv = xBC[:d_inner].view(M, P)
            B_t, C_t = xBC[d_inner : d_inner + K], xBC[d_inner + K :]
            x_write = x_conv + ads_seq[l](x)
            dt = F.softplus(dt_in + lw["dt_bias"])
            dA = torch.exp(dt * lw["A"])
            H_new = stl["H"] * dA[:, None, None] + (dt[:, None] * x_write)[:, :, None] * B_t[None, None, :]
            stl["H"] = H_new
            y = torch.einsum("hpn,n->hp", H_new, C_t) + lw["D"][:, None] * x_conv
            h = F.linear(base.rms_norm_fp32(y.reshape(d_inner) * F.silu(z), lw["mixer_norm_w"]), lw["out_proj_w"])
        logits_t = F.linear(base.rms_norm_fp32(res + h, model_130m["norm_f"]), model_130m["lm_head"])
        lt = F.cross_entropy(logits_t.unsqueeze(0), tgt[t : t + 1])
        losses_seq.append(float(lt.item()))
        acc_loss = acc_loss + lt
    (acc_loss / float(T_chk)).backward()
    g_seq = torch.cat([ad.A_r.grad.detach().reshape(-1) for ad in ads_seq])

    # Chunkwise w=32 candidate
    ads_cw = build_adapters_generic(spec, DEV_SEED, device, init_A_std=0.05, require_A_grad=True)
    st_cw = r2.init_states_generic(spec, device)
    logits_cw = forward_chunk_tbptt_generic(inp, model_130m, st_cw, ads_cw)
    l_vec = F.cross_entropy(logits_cw, tgt, reduction="none")
    losses_cw = l_vec.detach().tolist()
    (l_vec.sum() / float(T_chk)).backward()
    g_cw = torch.cat([ad.A_r.grad.detach().reshape(-1) for ad in ads_cw])

    rel_err = float((g_cw - g_seq).norm().item() / (g_seq.norm().item() + 1e-12))
    cos_sim = float(F.cosine_similarity(g_cw.unsqueeze(0), g_seq.unsqueeze(0)).item())
    max_loss_diff = max(abs(a - b) for a, b in zip(losses_seq, losses_cw))
    passed = bool(rel_err < 1e-5 and cos_sim > 0.999999 and max_loss_diff < 1e-4)

    del ads_seq, st_seq, ads_cw, st_cw, g_seq, g_cw, inp, tgt, logits_cw, l_vec, acc_loss
    clear_gpu(device)

    assert passed, f"130M TBPTT-w32 fp32 parity FAILED: rel={rel_err}, cos={cos_sim}, ldiff={max_loss_diff}"
    return {
        "T": T_chk,
        "init_A_std": 0.05,
        "grad_rel_err_fp32": rel_err,
        "grad_cos_fp32": cos_sim,
        "max_loss_abs_diff": max_loss_diff,
        "pass": passed,
    }


def run_tbptt_w32_stream(
    toks: Sequence[int],
    n_bytes: int,
    model: Dict[str, Any],
    lr: float,
    seed: int,
    device: torch.device,
    *,
    is_1b_base_model: bool,
    reset_every: int = 0,
    accum: int = ACCUM,
    grad_clip: float = GRAD_CLIP,
) -> Dict[str, Any]:
    """Run TBPTT-w32 (`C=32`, `accum=32`, optional periodic `reset_every`) on 1.3B or 130M."""
    T_actual = len(toks) - 1
    assert T_actual > 0 and T_actual % accum == 0
    assert reset_every == 0 or (reset_every % accum == 0)

    clear_gpu(device)
    base_alloc_mib = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
    torch.cuda.reset_peak_memory_stats(device)

    toks_t = torch.tensor(toks, dtype=torch.long, device=device)
    spec = SPEC_1B if is_1b_base_model else model["spec"]

    if is_1b_base_model:
        ads = base.build_adapters(
            seed=seed, device=device, rank=RANK, alpha=ALPHA, init_A_std=0.0, require_A_grad=True
        )
        states = base.init_gpu_states(device, include_xi=False)
    else:
        ads = build_adapters_generic(
            spec, seed=seed, device=device, rank=RANK, alpha=ALPHA, init_A_std=0.0, require_A_grad=True
        )
        states = r2.init_states_generic(spec, device)

    opt = torch.optim.Adam([ad.A_r for ad in ads], lr=lr)
    losses_gpu = torch.empty((T_actual,), dtype=torch.float32, device=device)
    pre_clip_norms: List[float] = []
    clipped_steps = 0
    n_adam_steps = 0
    n_resets = 0
    all_finite = True

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for s in range(0, T_actual, accum):
        if reset_every > 0 and s > 0 and (s % reset_every == 0):
            with torch.no_grad():
                for stl in states:
                    stl["conv"].zero_()
                    stl["H"].zero_()
            n_resets += 1

        e = s + accum
        inp_ids = toks_t[s:e]
        tgt_ids = toks_t[s + 1 : e + 1]

        opt.zero_grad(set_to_none=True)
        if is_1b_base_model:
            logits_w = base.forward_chunk_tbptt(inp_ids, model, states, ads)
        else:
            logits_w = forward_chunk_tbptt_generic(inp_ids, model, states, ads)
        l_vec_w = F.cross_entropy(logits_w, tgt_ids, reduction="none")
        losses_gpu[s:e] = l_vec_w.detach()
        (l_vec_w.sum() / float(accum)).backward()
        base.detach_states(states)

        with torch.no_grad():
            tot_sq = torch.zeros((), dtype=torch.float32, device=device)
            for ad in ads:
                if ad.A_r.grad is not None:
                    tot_sq.add_(ad.A_r.grad.square().sum())
            gnorm = math.sqrt(float(tot_sq.item()))
            if not math.isfinite(gnorm):
                all_finite = False
            pre_clip_norms.append(gnorm)
            if gnorm > grad_clip:
                clipped_steps += 1
            sc = min(1.0, grad_clip / (gnorm + 1e-12))
            for ad in ads:
                if ad.A_r.grad is not None:
                    ad.A_r.grad.mul_(sc)
        opt.step()
        opt.zero_grad(set_to_none=True)
        n_adam_steps += 1

    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)

    losses_cpu = losses_gpu.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(losses_cpu).all():
        all_finite = False

    with torch.no_grad():
        a_all = torch.cat([ad.A_r.detach().reshape(-1) for ad in ads])
        if not bool(torch.isfinite(a_all).all().item()):
            all_finite = False
        final_a_fro = float(a_all.norm().item())
        max_abs_a = float(a_all.abs().max().item())

    del toks_t, states, ads, opt, losses_gpu
    clear_gpu(device)

    metrics = r2.compute_loss_trajectory_metrics(losses_cpu, n_bytes=n_bytes)
    arm_name = f"tbptt_w32_reset{reset_every}" if reset_every > 0 else "tbptt_w32"
    metrics.update(
        {
            "arm": arm_name,
            "base_arm": "tbptt_w32",
            "model_name": spec["name"],
            "reset_every": int(reset_every),
            "n_resets": int(n_resets),
            "w": int(accum),
            "accum": int(accum),
            "lr": float(lr),
            "seed": int(seed),
            "n_adam_steps": int(n_adam_steps),
            "clip_frac": float(clipped_steps) / float(max(1, n_adam_steps)),
            "mean_pre_clip_grad_norm": float(np.mean(pre_clip_norms)) if pre_clip_norms else 0.0,
            "max_pre_clip_grad_norm": float(np.max(pre_clip_norms)) if pre_clip_norms else 0.0,
            "final_A_fro_norm": final_a_fro,
            "max_abs_A": max_abs_a,
            "finite": bool(all_finite and metrics["finite"] and math.isfinite(final_a_fro)),
            "wall_time_s": round(wall_s, 3),
            "ms_per_tok": round(wall_s * 1000.0 / float(T_actual), 3),
            "tok_per_s": round(float(T_actual) / max(wall_s, 1e-9), 2),
            "base_vram_allocated_mib": round(base_alloc_mib, 2),
            "peak_vram_allocated_mib": round(peak_alloc_mib, 2),
            "delta_vram_allocated_mib": round(max(0.0, peak_alloc_mib - base_alloc_mib), 2),
            "peak_vram_reserved_mib": round(peak_res_mib, 2),
        }
    )
    return metrics


def run_auto_interior_dev_sweep(
    eu_dev: Dict[str, Any],
    model: Dict[str, Any],
    device: torch.device,
    *,
    is_1b_base_model: bool,
    reset_every: int,
    base_grid: Sequence[float],
    extend_down: Sequence[float],
    extend_up: Sequence[float],
    ref_frozen_dev_nll: Optional[float],
    label: str,
) -> Tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    tested_lrs: List[float] = []

    def _eval(lr_val: float, tag: str = "") -> Dict[str, Any]:
        r = run_tbptt_w32_stream(
            eu_dev["toks"],
            eu_dev["n_bytes"],
            model,
            lr_val,
            DEV_SEED,
            device,
            is_1b_base_model=is_1b_base_model,
            reset_every=reset_every,
        )
        rows.append(r)
        tested_lrs.append(float(lr_val))
        print(
            f"  [DEV {label}{tag}] lr={lr_val:.1e} | NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) "
            f"H1={r['h1_nll']:.4f} H2={r['h2_nll']:.4f} Q={[round(x, 4) for x in r['q_nll']]} | "
            f"VRAM={r['peak_vram_allocated_mib']:.1f} MiB | {r['wall_time_s']:.2f}s ({r['tok_per_s']:.1f} t/s) "
            f"max|A|={r['max_abs_A']:.3f} fin={r['finite']}",
            flush=True,
        )
        return r

    for lr in base_grid:
        _eval(float(lr))

    for lr_dn in extend_down:
        fin_now = [x for x in rows if x["finite"]]
        assert fin_now, f"All dev LRs diverged for {label}!"
        cur_best = min(fin_now, key=lambda x: (x["overall_nll"], x["q4_nll"]))
        if cur_best["lr"] > min(tested_lrs) + 1e-12:
            break
        _eval(float(lr_dn), tag=" +DN")

    for lr_up in extend_up:
        fin_now = [x for x in rows if x["finite"]]
        assert fin_now, f"All dev LRs diverged for {label}!"
        cur_best = min(fin_now, key=lambda x: (x["overall_nll"], x["q4_nll"]))
        if cur_best["lr"] < max(tested_lrs) - 1e-12:
            break
        _eval(float(lr_up), tag=" +UP")

    rows.sort(key=lambda x: x["lr"])
    fin_rows = [x for x in rows if x["finite"]]
    assert fin_rows, f"All dev LRs diverged for {label}!"
    best = min(fin_rows, key=lambda x: (x["overall_nll"], x["q4_nll"]))
    best_q4 = min(fin_rows, key=lambda x: x["q4_nll"])
    sel_lr = float(best["lr"])
    eval_grid = [float(x["lr"]) for x in rows]
    summary = {
        "selection_criterion": "lowest_dev_overall_nll",
        "base_lr_grid": [float(x) for x in base_grid],
        "evaluated_lr_grid": eval_grid,
        "selected_lr": sel_lr,
        "selected_overall_nll": round(best["overall_nll"], 4),
        "selected_overall_ppl": round(best["overall_ppl"], 4),
        "selected_h1_nll": round(best["h1_nll"], 4),
        "selected_h2_nll": round(best["h2_nll"], 4),
        "selected_q1_nll": round(best["q1_nll"], 4),
        "selected_q4_nll": round(best["q4_nll"], 4),
        "interior_optimum_in_grid": bool(min(eval_grid) < sel_lr < max(eval_grid)),
        "best_lr_by_q4_diagnostic": float(best_q4["lr"]),
        "overall_nll_by_lr": {f"{x['lr']:.1e}": round(x["overall_nll"], 4) for x in rows},
        "q4_nll_by_lr": {f"{x['lr']:.1e}": round(x["q4_nll"], 4) for x in rows},
    }
    if ref_frozen_dev_nll is not None:
        summary["delta_vs_ref_frozen_dev_nll"] = round(best["overall_nll"] - ref_frozen_dev_nll, 4)
    print(
        f"  --> LOCKED {label}: lr={sel_lr:.1e} (dev NLL={best['overall_nll']:.4f}, PPL={best['overall_ppl']:.2f}, "
        f"interior={summary['interior_optimum_in_grid']}, grid={[f'{g:.1e}' for g in eval_grid]})",
        flush=True,
    )
    return sel_lr, summary, rows


# =============================================================================
# Part 1: TBPTT-w32 + reset-every-2048 on 48L Mamba-2-1.3B Basque (n=10)
# =============================================================================

def run_part1_1b_reset2048(
    eu_dev: Dict[str, Any],
    eu_docs: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    print("\n" + "=" * 96, flush=True)
    print("=== PART 1: TBPTT-w32 + reset-every-2048 on 48L Mamba-2-1.3B Basque (n=10, mixed bf16/fp32) ===", flush=True)
    print("=" * 96, flush=True)
    t0_all = time.perf_counter()

    clear_gpu(device)
    model_1b = base.load_mamba2_1b_gpu_mixed(device)
    print(
        f"[Model 1.3B] Loaded mixed bf16/fp32 in {model_1b['load_s']:.2f}s | static VRAM={model_1b['weights_vram_mib']:.1f} MiB",
        flush=True,
    )

    # Load prior Control B (reset-2048) & un-reset 1.3B baselines
    prior_r2 = json.load(open(PRIOR_R2_PATH, "r", encoding="utf-8"))
    cb = prior_r2["control_b_periodic_state_reset_2048"]
    dev_frozen_r2k_nll = float(cb["part_a_1b_basque_n10_frozen_reset2048"]["dev_run"]["overall_nll"])

    # Dev LR sweep
    sel_lr, dev_sel, dev_rows = run_auto_interior_dev_sweep(
        eu_dev=eu_dev,
        model=model_1b,
        device=device,
        is_1b_base_model=True,
        reset_every=2048,
        base_grid=[2e-4, 5e-4, 1e-3, 1.5e-3, 2e-3],
        extend_down=[1e-4, 5e-5],
        extend_up=[3e-3, 5e-3],
        ref_frozen_dev_nll=dev_frozen_r2k_nll,
        label="1.3B tbptt_w32+r2048",
    )

    # Locked n=10 held-out Basque evaluation
    test_rows: List[Dict[str, Any]] = []
    for td in eu_docs:
        r = run_tbptt_w32_stream(
            td["toks"],
            td["n_bytes"],
            model_1b,
            sel_lr,
            int(td["seed"]),
            device,
            is_1b_base_model=True,
            reset_every=2048,
        )
        r["index"] = int(td["index"])
        r["slug"] = td["slug"]
        r["title"] = td["title"]
        r["domain"] = td["domain"]
        test_rows.append(r)
        print(
            f"  [P1 {td['index']:2d}/10] {td['slug']:25s} w32+r2048 lr={sel_lr:.1e} | "
            f"NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) "
            f"H1={r['h1_nll']:.4f} H2={r['h2_nll']:.4f} Q={[round(x, 4) for x in r['q_nll']]} | "
            f"VRAM={r['peak_vram_allocated_mib']:.1f} MiB | {r['wall_time_s']:.2f}s ({r['tok_per_s']:.1f} t/s) "
            f"max|A|={r['max_abs_A']:.3f} fin={r['finite']}",
            flush=True,
        )

    w32_r2k_sum = r2.summarize_stream_runs(test_rows, locked_lr=sel_lr)
    print(
        f"  ==> 1.3B Basque TBPTT-w32+r2048 (n=10, lr={sel_lr:.1e}): "
        f"Overall NLL={w32_r2k_sum['overall_nll']['mean']:.4f} +/- {w32_r2k_sum['overall_nll']['ci95_half']:.4f} "
        f"(PPL={w32_r2k_sum['overall_ppl']['mean']:.2f}) | "
        f"H1={w32_r2k_sum['h1_nll']['mean']:.4f} H2={w32_r2k_sum['h2_nll']['mean']:.4f} | "
        f"Q={w32_r2k_sum['q1_to_q4_nll_mean']} | Q4 PPL={w32_r2k_sum['q4_ppl']['mean']:.2f} | "
        f"VRAM={w32_r2k_sum['peak_vram_allocated_mib']['mean']:.1f} MiB | {w32_r2k_sum['tok_per_s']['mean']:.1f} tok/s",
        flush=True,
    )

    # Clean 1.3B weights off GPU before Part 2
    model_1b_meta = {
        "load_s": model_1b["load_s"],
        "static_weights_vram_mib": model_1b["weights_vram_mib"],
        "tied_embeddings": model_1b["tied_embeddings"],
        "precision": "bf16_weights_gemms_fp32_residuals_norms_conv_ssm_H_lora_adam",
    }
    del model_1b
    clear_gpu(device)

    # Exact paired statistical comparisons vs Control B reset-2048 arms + un-reset 1.3B baselines
    eu_slugs = [d["slug"] for d in eu_docs]
    mkeys = [
        "overall_nll", "overall_ppl", "overall_bpb",
        "q1_nll", "q2_nll", "q3_nll", "q4_nll", "q4_ppl",
        "h1_nll", "h1_ppl", "h2_nll", "h2_ppl",
    ]
    fr_r2k_vals = extract_rows_by_slug(cb["part_a_1b_basque_n10_frozen_reset2048"]["raw_runs"], eu_slugs, mkeys)
    d0_r2k_vals = extract_rows_by_slug(
        cb["part_d_1b_basque_n10_adaptive_under_reset2048"]["raw_runs"]["d0_online_reset2048"], eu_slugs, mkeys
    )
    rl_r2k_vals = extract_rows_by_slug(
        cb["part_d_1b_basque_n10_adaptive_under_reset2048"]["raw_runs"]["rightlora_xi_reset2048"], eu_slugs, mkeys
    )
    w32_r2k_vals = extract_rows_by_slug(test_rows, eu_slugs, mkeys)

    prior_1b_eu = json.load(open(PRIOR_1B_EU_PATH, "r", encoding="utf-8"))
    unreset_1b_vals = r2._extract_prior_metric_lists(
        prior_1b_eu["raw_held_out_runs"],
        ["frozen", "d0_online", "tbptt_w4", "tbptt_w32", "rightlora_xi"],
        eu_slugs,
        mkeys,
    )

    paired_stats: Dict[str, Any] = {}
    for mk in mkeys:
        fr_v = fr_r2k_vals[mk]
        d0_v = d0_r2k_vals[mk]
        rl_v = rl_r2k_vals[mk]
        w32_v = w32_r2k_vals[mk]

        # 3-way Holm: RightLoRA+r2048 vs the 3 other reset arms
        rl_vs_3_holm = {
            "rightlora_reset2048_vs_frozen_reset2048": base.paired_test_exact(rl_v, fr_v, True),
            "rightlora_reset2048_vs_d0_reset2048": base.paired_test_exact(rl_v, d0_v, True),
            "rightlora_reset2048_vs_tbptt_w32_reset2048": base.paired_test_exact(rl_v, w32_v, True),
        }
        base.apply_holm(rl_vs_3_holm, "p_ttest")
        base.apply_holm(rl_vs_3_holm, "p_wilcoxon")

        # Unified 4-way Holm (extending Control B Part D's 3-way {RL vs Fr, RL vs d0, d0 vs Fr} with RL vs w32)
        unified_4way_ext_partd_holm = {
            "rightlora_reset2048_vs_frozen_reset2048": base.paired_test_exact(rl_v, fr_v, True),
            "rightlora_reset2048_vs_d0_reset2048": base.paired_test_exact(rl_v, d0_v, True),
            "rightlora_reset2048_vs_tbptt_w32_reset2048": base.paired_test_exact(rl_v, w32_v, True),
            "d0_reset2048_vs_frozen_reset2048": base.paired_test_exact(d0_v, fr_v, True),
        }
        base.apply_holm(unified_4way_ext_partd_holm, "p_ttest")
        base.apply_holm(unified_4way_ext_partd_holm, "p_wilcoxon")

        # Unified 4-way Holm with TBPTT-w32+r2048 vs Frozen+r2048 as 4th test
        unified_4way_with_w32_vs_frozen_holm = {
            "rightlora_reset2048_vs_frozen_reset2048": base.paired_test_exact(rl_v, fr_v, True),
            "rightlora_reset2048_vs_d0_reset2048": base.paired_test_exact(rl_v, d0_v, True),
            "rightlora_reset2048_vs_tbptt_w32_reset2048": base.paired_test_exact(rl_v, w32_v, True),
            "tbptt_w32_reset2048_vs_frozen_reset2048": base.paired_test_exact(w32_v, fr_v, True),
        }
        base.apply_holm(unified_4way_with_w32_vs_frozen_holm, "p_ttest")
        base.apply_holm(unified_4way_with_w32_vs_frozen_holm, "p_wilcoxon")

        # Complete all-6 pairwise Holm across all 4 reset arms
        all_6_pairwise_holm = {
            "rightlora_reset2048_vs_frozen_reset2048": base.paired_test_exact(rl_v, fr_v, True),
            "rightlora_reset2048_vs_d0_reset2048": base.paired_test_exact(rl_v, d0_v, True),
            "rightlora_reset2048_vs_tbptt_w32_reset2048": base.paired_test_exact(rl_v, w32_v, True),
            "tbptt_w32_reset2048_vs_frozen_reset2048": base.paired_test_exact(w32_v, fr_v, True),
            "tbptt_w32_reset2048_vs_d0_reset2048": base.paired_test_exact(w32_v, d0_v, True),
            "d0_reset2048_vs_frozen_reset2048": base.paired_test_exact(d0_v, fr_v, True),
        }
        base.apply_holm(all_6_pairwise_holm, "p_ttest")
        base.apply_holm(all_6_pairwise_holm, "p_wilcoxon")

        # Direct TBPTT-w32+r2048 vs RightLoRA+r2048 (w32 - RL: negative means w32 lower/better, positive means RL better)
        direct_w32_vs_rl = base.paired_test_exact(w32_v, rl_v, True)

        # Cross comparison vs un-reset 1.3B arms
        cross_vs_unreset_holm = {
            "tbptt_w32_reset2048_vs_tbptt_w32_unreset": base.paired_test_exact(w32_v, unreset_1b_vals["tbptt_w32"][mk], True),
            "tbptt_w32_reset2048_vs_rightlora_unreset": base.paired_test_exact(w32_v, unreset_1b_vals["rightlora_xi"][mk], True),
            "tbptt_w32_reset2048_vs_frozen_unreset": base.paired_test_exact(w32_v, unreset_1b_vals["frozen"][mk], True),
        }
        base.apply_holm(cross_vs_unreset_holm, "p_ttest")
        base.apply_holm(cross_vs_unreset_holm, "p_wilcoxon")

        d_rl = rl_vs_3_holm["rightlora_reset2048_vs_frozen_reset2048"]["mean_diff_exact"]
        d_d0 = all_6_pairwise_holm["d0_reset2048_vs_frozen_reset2048"]["mean_diff_exact"]
        d_w32 = all_6_pairwise_holm["tbptt_w32_reset2048_vs_frozen_reset2048"]["mean_diff_exact"]
        paired_stats[mk] = {
            "primary_3way_rl_vs_baselines_holm": rl_vs_3_holm,
            "unified_4way_holm": unified_4way_with_w32_vs_frozen_holm,
            "unified_4way_ext_partd_holm": unified_4way_ext_partd_holm,
            "all_6_pairwise_reset_holm": all_6_pairwise_holm,
            "direct_tbptt_w32_reset2048_vs_rightlora_reset2048": direct_w32_vs_rl,
            "cross_vs_unreset_holm": cross_vs_unreset_holm,
            "gain_ratios_vs_frozen_reset2048": {
                "rightlora_to_d0": round(d_rl / d_d0, 4) if abs(d_d0) > 1e-9 else None,
                "rightlora_to_tbptt_w32": round(d_rl / d_w32, 4) if abs(d_w32) > 1e-9 else None,
                "tbptt_w32_to_d0": round(d_w32 / d_d0, 4) if abs(d_d0) > 1e-9 else None,
            },
        }

    print("\n--- Part 1 Paired Summary (1.3B Reset-2048, n=10) ---", flush=True)
    for mk in ("overall_nll", "overall_ppl", "q1_nll", "h1_nll", "h2_nll", "q4_nll", "q4_ppl"):
        print(f"  [{mk}]", flush=True)
        for cname, c in paired_stats[mk]["unified_4way_holm"].items():
            print(
                f"    4way {cname:42s}: diff={c['mean_diff']:+.4f} +/- {c['ci95_half']:.4f} "
                f"(dz={c['cohens_dz']:+.4f}, p_t={c['p_ttest']:.4g}, p_t_h4={c['p_ttest_holm']:.4g} | "
                f"p_w={c['p_wilcoxon']:.5g}, p_w_h4={c['p_wilcoxon_holm']:.5g}) wins={c['wins_a_over_b']}/10",
                flush=True,
            )
        dw = paired_stats[mk]["direct_tbptt_w32_reset2048_vs_rightlora_reset2048"]
        print(
            f"    dir  {'tbptt_w32_r2048 - rightlora_r2048':42s}: diff={dw['mean_diff']:+.4f} +/- {dw['ci95_half']:.4f} "
            f"(dz={dw['cohens_dz']:+.4f}, p_t={dw['p_ttest']:.4g}, p_w={dw['p_wilcoxon']:.5g}) w32_wins={dw['wins_a_over_b']}/10",
            flush=True,
        )

    return {
        "model": {**SPEC_1B, **model_1b_meta},
        "reset_interval_tokens": 2048,
        "resets_per_8192_stream": 3,
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "dev_lr_tuning": {
            "dev_slug": eu_dev["slug"],
            "ref_frozen_reset2048_dev_nll": round(dev_frozen_r2k_nll, 4),
            "selection_summary": dev_sel,
            "raw_runs": dev_rows,
        },
        "held_out_n10_summary": w32_r2k_sum,
        "reference_reset2048_arms_from_v7_r2_controls": {
            "frozen_reset2048": cb["part_a_1b_basque_n10_frozen_reset2048"]["summary"],
            "d0_online_reset2048": cb["part_d_1b_basque_n10_adaptive_under_reset2048"]["arms"]["d0_online_reset2048"],
            "rightlora_xi_reset2048": cb["part_d_1b_basque_n10_adaptive_under_reset2048"]["arms"]["rightlora_xi_reset2048"],
        },
        "paired_statistics": paired_stats,
        "raw_held_out_runs": test_rows,
    }


# =============================================================================
# Part 2: TBPTT-w32 (Un-Reset) on 24L Mamba-2-130M Basque (n=10, Pure fp32 GPU)
# =============================================================================

def run_part2_130m_unreset(
    eu_dev: Dict[str, Any],
    eu_docs: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    print("\n" + "=" * 96, flush=True)
    print("=== PART 2: TBPTT-w32 (Un-Reset) on 24L Mamba-2-130M Basque (n=10, Pure fp32 GPU) ===", flush=True)
    print("=" * 96, flush=True)
    t0_all = time.perf_counter()

    clear_gpu(device)
    model_130m = r2.load_mamba2_custom_gpu(MAMBA2_130M_CKPT, SPEC_130M, device, weight_dtype=torch.float32)
    print(
        f"[Model 130M] Loaded pure fp32 on GPU in {model_130m['load_s']:.2f}s | static VRAM={model_130m['weights_vram_mib']:.1f} MiB",
        flush=True,
    )

    # Load prior 130M CPU OOD results + 130M Frozen+r2048 from Control B Part C
    prior_130m = json.load(open(PRIOR_130M_EU_PATH, "r", encoding="utf-8"))
    prior_r2 = json.load(open(PRIOR_R2_PATH, "r", encoding="utf-8"))
    cb_130m_r2k = prior_r2["control_b_periodic_state_reset_2048"]["part_c_130m_basque_n10_frozen_reset2048"]

    eu_slugs = [d["slug"] for d in eu_docs]
    mkeys = [
        "overall_nll", "overall_ppl", "overall_bpb",
        "q1_nll", "q2_nll", "q3_nll", "q4_nll", "q4_ppl",
        "h1_nll", "h1_ppl", "h2_nll", "h2_ppl",
    ]
    prior_130m_vals = r2._extract_prior_metric_lists(
        prior_130m["raw_held_out_runs"],
        ["frozen", "d0_online", "tbptt_w4", "ra_lora_xi"],
        eu_slugs,
        mkeys,
    )
    fr_r2k_130m_vals = extract_rows_by_slug(cb_130m_r2k["raw_runs"], eu_slugs, mkeys)

    # 2a. Strict 1-article parity check of GPU fp32 130M Frozen vs CPU v7_ood_long_stream.json eu_01 (< 1e-4)
    _, eu01_losses, eu01_wall = r2.run_custom_frozen_full_logits(
        eu_docs[0]["toks"], model_130m, device, chunk_size=32, reset_every=0
    )
    gpu_eu01_nll = float(np.mean(eu01_losses))
    cpu_eu01_nll = float(prior_130m_vals["frozen"]["overall_nll"][0])
    gpu_vs_cpu_abs_diff = abs(gpu_eu01_nll - cpu_eu01_nll)
    eu01_q_gpu = [round(float(np.mean(eu01_losses[i * 2048 : (i + 1) * 2048])), 5) for i in range(4)]
    cpu_eu01_q = [
        round(float(prior_130m_vals["frozen"][f"q{i+1}_nll"][0]), 5) for i in range(4)
    ]
    assert gpu_vs_cpu_abs_diff < 1e-4, f"130M GPU vs CPU Frozen parity FAILED: diff={gpu_vs_cpu_abs_diff:.3e}"
    print(
        f"  [PARITY 2a PASS] 130M GPU fp32 Frozen eu_01={gpu_eu01_nll:.6f} vs CPU={cpu_eu01_nll:.6f} "
        f"(abs_diff={gpu_vs_cpu_abs_diff:.3e} < 1e-4, wall={eu01_wall:.2f}s) | Q GPU={eu01_q_gpu} vs CPU={cpu_eu01_q}",
        flush=True,
    )

    # 2b. 130M fp32 TBPTT-w32 gradient parity check vs sequential token-by-token BPTT on T=32
    grad_parity = verify_130m_tbptt_w32_gradient_parity(eu_dev["toks"], model_130m, device)
    print(
        f"  [PARITY 2b PASS] 130M TBPTT-w32 T=32 fp32 grad_rel_err={grad_parity['grad_rel_err_fp32']:.3e} (<1e-5), "
        f"cos={grad_parity['grad_cos_fp32']:.8f}, max_loss_diff={grad_parity['max_loss_abs_diff']:.3e}",
        flush=True,
    )

    # 2c. Auto-interior dev LR sweep on dev_wiki_eu_ai
    dev_frozen_130m_nll = float(prior_130m["dev_lr_tuning_dev_wiki_eu_ai"]["raw_runs"]["frozen"]["overall_nll"])
    sel_lr, dev_sel, dev_rows = run_auto_interior_dev_sweep(
        eu_dev=eu_dev,
        model=model_130m,
        device=device,
        is_1b_base_model=False,
        reset_every=0,
        base_grid=[2e-4, 5e-4, 1e-3, 1.5e-3],
        extend_down=[1e-4, 5e-5],
        extend_up=[2e-3, 3e-3, 5e-3],
        ref_frozen_dev_nll=dev_frozen_130m_nll,
        label="130M tbptt_w32",
    )

    # 2d. Locked held-out evaluation on all n=10 Basque articles
    test_rows: List[Dict[str, Any]] = []
    for td in eu_docs:
        r = run_tbptt_w32_stream(
            td["toks"],
            td["n_bytes"],
            model_130m,
            sel_lr,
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
            f"  [P2 {td['index']:2d}/10] {td['slug']:25s} 130M w32 lr={sel_lr:.1e} | "
            f"NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) "
            f"H1={r['h1_nll']:.4f} H2={r['h2_nll']:.4f} Q={[round(x, 4) for x in r['q_nll']]} | "
            f"VRAM={r['peak_vram_allocated_mib']:.1f} MiB | {r['wall_time_s']:.2f}s ({r['tok_per_s']:.1f} t/s) "
            f"max|A|={r['max_abs_A']:.3f} fin={r['finite']}",
            flush=True,
        )

    w32_130m_sum = r2.summarize_stream_runs(test_rows, locked_lr=sel_lr)
    print(
        f"  ==> 130M Basque TBPTT-w32 (n=10, lr={sel_lr:.1e}): "
        f"Overall NLL={w32_130m_sum['overall_nll']['mean']:.4f} +/- {w32_130m_sum['overall_nll']['ci95_half']:.4f} "
        f"(PPL={w32_130m_sum['overall_ppl']['mean']:.2f}) | "
        f"H1={w32_130m_sum['h1_nll']['mean']:.4f} H2={w32_130m_sum['h2_nll']['mean']:.4f} | "
        f"Q={w32_130m_sum['q1_to_q4_nll_mean']} | Q4 PPL={w32_130m_sum['q4_ppl']['mean']:.2f} | "
        f"VRAM={w32_130m_sum['peak_vram_allocated_mib']['mean']:.1f} MiB | {w32_130m_sum['tok_per_s']['mean']:.1f} tok/s",
        flush=True,
    )

    model_130m_meta = {
        "load_s": model_130m["load_s"],
        "static_weights_vram_mib": model_130m["weights_vram_mib"],
        "tied_embeddings": model_130m["tied_embeddings"],
        "precision": "pure_fp32_gpu",
    }
    del model_130m
    clear_gpu(device)

    # 2e. Unified 5-way Holm-Bonferroni paired-t & exact Wilcoxon stats
    w32_130m_vals = extract_rows_by_slug(test_rows, eu_slugs, mkeys)
    paired_stats: Dict[str, Any] = {}
    for mk in mkeys:
        rl_v = prior_130m_vals["ra_lora_xi"][mk]
        fr_v = prior_130m_vals["frozen"][mk]
        fr_r2k_v = fr_r2k_130m_vals[mk]
        d0_v = prior_130m_vals["d0_online"][mk]
        w4_v = prior_130m_vals["tbptt_w4"][mk]
        w32_v = w32_130m_vals[mk]

        unified_5way_holm = {
            "rightlora_vs_frozen": base.paired_test_exact(rl_v, fr_v, True),
            "rightlora_vs_frozen_reset2048": base.paired_test_exact(rl_v, fr_r2k_v, True),
            "rightlora_vs_d0_online": base.paired_test_exact(rl_v, d0_v, True),
            "rightlora_vs_tbptt_w4": base.paired_test_exact(rl_v, w4_v, True),
            "rightlora_vs_tbptt_w32": base.paired_test_exact(rl_v, w32_v, True),
        }
        base.apply_holm(unified_5way_holm, "p_ttest")
        base.apply_holm(unified_5way_holm, "p_wilcoxon")

        direct_w32_vs_rl = base.paired_test_exact(w32_v, rl_v, True)

        tbptt_w32_vs_others_holm = {
            "tbptt_w32_vs_frozen": base.paired_test_exact(w32_v, fr_v, True),
            "tbptt_w32_vs_frozen_reset2048": base.paired_test_exact(w32_v, fr_r2k_v, True),
            "tbptt_w32_vs_d0_online": base.paired_test_exact(w32_v, d0_v, True),
            "tbptt_w32_vs_tbptt_w4": base.paired_test_exact(w32_v, w4_v, True),
        }
        base.apply_holm(tbptt_w32_vs_others_holm, "p_ttest")
        base.apply_holm(tbptt_w32_vs_others_holm, "p_wilcoxon")

        d_rl = unified_5way_holm["rightlora_vs_frozen"]["mean_diff_exact"]
        d_w32 = tbptt_w32_vs_others_holm["tbptt_w32_vs_frozen"]["mean_diff_exact"]
        d_w4 = float(np.mean(np.asarray(w4_v) - np.asarray(fr_v)))
        d_d0 = float(np.mean(np.asarray(d0_v) - np.asarray(fr_v)))
        paired_stats[mk] = {
            "unified_5way_holm": unified_5way_holm,
            "direct_tbptt_w32_vs_rightlora": direct_w32_vs_rl,
            "tbptt_w32_vs_other_baselines_holm": tbptt_w32_vs_others_holm,
            "gain_ratios_vs_frozen": {
                "rightlora_to_d0": round(d_rl / d_d0, 4) if abs(d_d0) > 1e-9 else None,
                "rightlora_to_tbptt_w4": round(d_rl / d_w4, 4) if abs(d_w4) > 1e-9 else None,
                "rightlora_to_tbptt_w32": round(d_rl / d_w32, 4) if abs(d_w32) > 1e-9 else None,
                "tbptt_w32_to_tbptt_w4": round(d_w32 / d_w4, 4) if abs(d_w4) > 1e-9 else None,
            },
        }

    print("\n--- Part 2 Paired Summary (130M Un-Reset, 5-Way Holm, n=10) ---", flush=True)
    for mk in ("overall_nll", "overall_ppl", "q1_nll", "h2_nll", "q4_nll", "q4_ppl"):
        print(f"  [{mk}]", flush=True)
        for cname, c in paired_stats[mk]["unified_5way_holm"].items():
            print(
                f"    5way {cname:32s}: diff={c['mean_diff']:+.4f} +/- {c['ci95_half']:.4f} "
                f"(dz={c['cohens_dz']:+.4f}, p_t={c['p_ttest']:.4g}, p_t_h5={c['p_ttest_holm']:.4g} | "
                f"p_w={c['p_wilcoxon']:.5g}, p_w_h5={c['p_wilcoxon_holm']:.5g}) wins={c['wins_a_over_b']}/10",
                flush=True,
            )
        dw = paired_stats[mk]["direct_tbptt_w32_vs_rightlora"]
        print(
            f"    dir  {'tbptt_w32 - rightlora':32s}: diff={dw['mean_diff']:+.4f} +/- {dw['ci95_half']:.4f} "
            f"(dz={dw['cohens_dz']:+.4f}, p_t={dw['p_ttest']:.4g}, p_w={dw['p_wilcoxon']:.5g}) w32_wins={dw['wins_a_over_b']}/10",
            flush=True,
        )

    return {
        "model": {**SPEC_130M, **model_130m_meta},
        "reset_interval_tokens": 0,
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "parity_checks": {
            "gpu_fp32_vs_cpu_frozen_eu01": {
                "gpu_fp32_overall_nll": gpu_eu01_nll,
                "cpu_fp32_overall_nll": cpu_eu01_nll,
                "abs_diff": gpu_vs_cpu_abs_diff,
                "threshold": 1e-4,
                "gpu_q_nll": eu01_q_gpu,
                "cpu_q_nll": cpu_eu01_q,
                "pass": bool(gpu_vs_cpu_abs_diff < 1e-4),
            },
            "tbptt_w32_fp32_vs_sequential_bptt_T32": grad_parity,
        },
        "dev_lr_tuning": {
            "dev_slug": eu_dev["slug"],
            "ref_frozen_dev_nll": round(dev_frozen_130m_nll, 4),
            "selection_summary": dev_sel,
            "raw_runs": dev_rows,
        },
        "held_out_n10_summary": w32_130m_sum,
        "reference_130m_arms": {
            "frozen": prior_130m["held_out_n10_summary"]["arms"]["frozen"],
            "frozen_reset2048": cb_130m_r2k["summary"],
            "d0_online": prior_130m["held_out_n10_summary"]["arms"]["d0_online"],
            "tbptt_w4": prior_130m["held_out_n10_summary"]["arms"]["tbptt_w4"],
            "ra_lora_xi": prior_130m["held_out_n10_summary"]["arms"]["ra_lora_xi"],
        },
        "paired_statistics": paired_stats,
        "raw_held_out_runs": test_rows,
    }


# =============================================================================
# Main Orchestrator
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Round 3 Missing Strongest TBPTT-w32 Baselines")
    parser.add_argument(
        "--parts",
        type=str,
        default="1,2",
        help="Comma-separated parts to run (default: 1,2)",
    )
    args = parser.parse_args()
    selected = [p.strip() for p in args.parts.split(",") if p.strip()]

    t_global = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    tot_gib = props.total_memory / (1024.0 ** 3)
    cap_frac = min(0.95, VRAM_CAP_GIB / tot_gib)
    torch.cuda.set_per_process_memory_fraction(cap_frac, device=0)

    hash_start = snapshot_rightlora_hashes()
    print(
        f"[Lock] non_cells_5_of_5={hash_start['non_cells_5_of_5_verified']}, "
        f"all_6={hash_start['all_6_verified']} ({hash_start['protocol_id']})",
        flush=True,
    )
    print(
        f"[GPU ] {torch.cuda.get_device_name(device)} | PyTorch={torch.__version__} | "
        f"VRAM={tot_gib:.2f} GiB | Enforced Cap={cap_frac * tot_gib:.2f} GiB | Parts={selected}",
        flush=True,
    )

    env_info = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_vram_total_gib": round(tot_gib, 2),
        "gpu_vram_enforced_cap_gib": round(cap_frac * tot_gib, 2),
    }
    payload = load_or_init_payload(env_info, hash_start)

    # Load Basque Wikipedia corpus (exact same manifest & tokenizer as v7_gpu_1b_live_adapt & v7_r2_controls)
    tok = base.SimpleGPTNeoXTokenizer(MAMBA2_TOK)
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    def _load_eu(entry: Dict[str, Any]) -> Dict[str, Any]:
        txt = (OOD8K_DIR / f"{entry['slug']}.txt").read_text(encoding="utf-8")
        ids = tok.encode(txt)[: T_LEN + 1]
        assert len(ids) == T_LEN + 1, f"{entry['slug']} had {len(ids)} tokens!"
        n_bytes = len(tok.decode(ids[1:]).encode("utf-8"))
        out_d = dict(entry)
        out_d["toks"] = ids
        out_d["n_bytes"] = n_bytes
        return out_d

    eu_dev = _load_eu(manifest["dev"])
    eu_docs = [_load_eu(td) for td in manifest["test"]]
    assert len(eu_docs) == 10
    print(
        f"[Data] Basque corpus loaded: dev={eu_dev['slug']} ({eu_dev['n_bytes']} B) + n=10 held-out articles "
        f"(seeds {[int(d['seed']) for d in eu_docs]}).",
        flush=True,
    )

    if "1" in selected:
        res_p1 = run_part1_1b_reset2048(eu_dev, eu_docs, device)
        save_payload_incremental(payload, "part1_1b_basque_tbptt_w32_reset2048", res_p1)
        clear_gpu(device)

    if "2" in selected:
        res_p2 = run_part2_130m_unreset(eu_dev, eu_docs, device)
        save_payload_incremental(payload, "part2_130m_basque_tbptt_w32_unreset", res_p2)
        clear_gpu(device)

    hash_end = snapshot_rightlora_hashes()
    payload["protocol_hash_snapshot_end"] = hash_end
    payload["total_wall_seconds"] = round(time.perf_counter() - t_global, 2)
    bad_all = base._check_finite_recursive(payload)
    assert not bad_all, f"Non-finite values in final payload: {bad_all[:10]}"
    payload["all_payload_values_finite"] = True
    base._atomic_write_json(OUT_PATH, payload)
    print(
        f"\n[ALL PARTS {selected} COMPLETE in {payload['total_wall_seconds']:.1f}s] Saved -> {OUT_PATH}",
        flush=True,
    )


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

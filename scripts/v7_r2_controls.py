#!/usr/bin/env python3
"""Parity, Periodic-Reset, and Checkpointed-Segment Controls on 48L Mamba-2-1.3B & 24L Mamba-2-130M (AMD RX 7900 XTX).

Executes 4 focused controls and saves results incrementally after each control
to `results/v7_r2_controls.json`:

  Control A (CRITICAL):
    Official HuggingFace `transformers.Mamba2ForCausalLM` pure-PyTorch parity check vs our
    custom chunkwise Mamba-2 forward pass on:
      - 128-token WikiText-2 (`mamba2-130m` fp32 and `mamba2-1.3b` fp32)
      - Full T=8,192 `eu_01` (`mamba2-130m` fp32)
      - Full T=8,192 `eu_01` & `eu_02` (`mamba2-1.3b` pure fp32 AND bf16/mixed live eval)
    Confirms whether ~3k-token Frozen state collapse (Q4 NLL ~8.9) is 100% genuine pretrained
    Mamba-2-1.3B state-stuffing or any custom-loader discrepancy.

  Control B:
    Free Periodic State-Reset (`reset-every-2048`) Control (zero `H_t` and `conv1d` cache,
    plus `Xi_t` for `RightLoRA`, at t=2048, 4096, 6144; adapter `A_r` & Adam persist):
      (a) `Frozen + reset-2048` on 1.3B Basque n=10 (paired vs un-reset RightLoRA/d=0/w32)
      (b) `Frozen + reset-2048` on 1.3B English n=6 (paired vs un-reset RightLoRA/w32)
      (c) `Frozen + reset-2048` on 130M Basque n=10 (fp32 on GPU; paired vs RightLoRA 93.52)
      (d) `d=0 + reset-2048` & `RightLoRA + reset-2048` on 1.3B Basque n=10 (interior dev LR
          sweep on `eu_dev` over {5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3} + auto-extend) isolating
          pure OOD adaptation completely free of state-collapse confounding.

  Control C:
    Checkpointed TBPTT (`torch.utils.checkpoint`, `use_reentrant=False`) Segment-Size Ablation
    on 48L Mamba-2-1.3B (22.5 GiB cap):
      - `C_sub=128` and `C_sub=256` at `w in {512, 2048, 4096, 8192}`
      - Nested sub-looped `C_seg=256 (c_inner=32)` at `w=8192`
      - Same-session RightLoRA (`C=32`, T=8,192) speed & VRAM reference.

  Control D:
    Uncheckpointed `C_sub=32` `TBPTT-w128` (`w=128`, `accum=128`, 64 Adam steps/stream) on
    48L Mamba-2-1.3B Basque n=10:
      - Interior dev LR sweep on `eu_dev` over {1e-3, 1.5e-3, 2e-3, 3e-3} (+ auto-extend)
      - Locked held-out evaluation on all n=10 Basque articles with paired t/Wilcoxon/Holm
        vs RightLoRA, TBPTT-w32, d=0, TBPTT-w4, Frozen, and Reset-2048 controls.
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
import torch.utils.checkpoint as ckpt_utils

torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import v7_gpu_1b_live_adapt as base
import v7_gpu_1b_en_and_ckpt as en_ckpt

DATA_DIR = REPO_ROOT / "data" / "pretrained_v7"
OOD8K_DIR = DATA_DIR / "datasets_ood8k"
MANIFEST_PATH = OOD8K_DIR / "manifest.json"
DATASETS_DIR = DATA_DIR / "datasets"
MAMBA2_130M_CKPT = DATA_DIR / "mamba2_130m" / "pytorch_model.bin"
MAMBA2_1B_CKPT = DATA_DIR / "mamba2_1.3b" / "pytorch_model.bin"
MAMBA2_TOK = DATA_DIR / "mamba2_130m" / "tokenizer.json"

PRIOR_1B_EU_PATH = REPO_ROOT / "results" / "v7_gpu_1b_live_adapt.json"
PRIOR_1B_EN_PATH = REPO_ROOT / "results" / "v7_gpu_1b_en_and_ckpt.json"
PRIOR_130M_EU_PATH = REPO_ROOT / "results" / "v7_ood_long_stream.json"
OUT_PATH = REPO_ROOT / "results" / "v7_r2_controls.json"

T_LEN = 8192
RANK = 8
ALPHA = 8.0
ACCUM = 32
CHUNK_SIZE = 32
GRAD_CLIP = 5.0
DEV_SEED = 35001
VRAM_CAP_GIB = 22.5

SPEC_130M: Dict[str, Any] = {
    "name": "mamba2_130m",
    "hf_repo": "state-spaces/mamba2-130m",
    "L": 24,
    "D": 768,
    "d_inner": 1536,
    "conv_dim": 1792,
    "M": 24,
    "P": 64,
    "K": 128,
    "V": 50288,
}

SPEC_1B: Dict[str, Any] = base.SPEC


# =============================================================================
# Shared Utilities & Incremental JSON Persistence
# =============================================================================

def clear_gpu(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


def load_or_init_payload(env_info: Dict[str, Any], sha_start: Dict[str, Any]) -> Dict[str, Any]:
    if OUT_PATH.exists():
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {
            "suite": "V7-R2-Reviewer2-Controls",
            "title": "Round 2 Reviewer-2 Controls on Real 48L Mamba-2-1.3B & 24L Mamba-2-130M (AMD RX 7900 XTX)",
            "environment": env_info,
            "protocol_verification_start": sha_start,
            "completed_controls": [],
        }
    payload["environment"] = env_info
    payload["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
    return payload


def save_payload_incremental(payload: Dict[str, Any], control_key: str, control_data: Dict[str, Any]) -> None:
    payload[control_key] = control_data
    done = list(payload.get("completed_controls", []))
    if control_key not in done:
        done.append(control_key)
    payload["completed_controls"] = done
    payload["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
    bad = base._check_finite_recursive(control_data, path=control_key)
    assert not bad, f"Non-finite values detected in {control_key}: {bad[:10]}"
    payload["all_payload_values_finite"] = True
    base._atomic_write_json(OUT_PATH, payload)
    print(f"[SAVED INCREMENTAL] {control_key} -> {OUT_PATH}", flush=True)


def compute_loss_trajectory_metrics(losses_cpu: np.ndarray, n_bytes: Optional[int] = None) -> Dict[str, Any]:
    T_actual = len(losses_cpu)
    q = T_actual // 4
    h_len = T_actual // 2
    o_len = T_actual // 8
    q_nll = [float(np.mean(losses_cpu[i * q : (i + 1) * q])) for i in range(4)]
    q_ppl = [float(math.exp(min(x, 50.0))) for x in q_nll]
    h1_nll = float(np.mean(losses_cpu[:h_len]))
    h2_nll = float(np.mean(losses_cpu[h_len:]))
    o_nll = [float(np.mean(losses_cpu[i * o_len : (i + 1) * o_len])) for i in range(8)]
    ov_nll = float(np.mean(losses_cpu))
    out: Dict[str, Any] = {
        "n_tokens": int(T_actual),
        "overall_nll": ov_nll,
        "overall_ppl": float(math.exp(min(ov_nll, 50.0))),
        "h1_nll": h1_nll,
        "h1_ppl": float(math.exp(min(h1_nll, 50.0))),
        "h2_nll": h2_nll,
        "h2_ppl": float(math.exp(min(h2_nll, 50.0))),
        "q1_nll": q_nll[0],
        "q2_nll": q_nll[1],
        "q3_nll": q_nll[2],
        "q4_nll": q_nll[3],
        "q_nll": q_nll,
        "q_ppl": q_ppl,
        "q1_ppl": q_ppl[0],
        "q2_ppl": q_ppl[1],
        "q3_ppl": q_ppl[2],
        "q4_ppl": q_ppl[3],
        "octile_nll": o_nll,
        "max_token_loss": float(np.max(losses_cpu)),
        "finite": bool(np.isfinite(losses_cpu).all()),
    }
    if n_bytes is not None and n_bytes > 0:
        out["n_bytes"] = int(n_bytes)
        out["overall_bpb"] = float((ov_nll * T_actual / math.log(2.0)) / float(n_bytes))
    return out


def summarize_stream_runs(rows: List[Dict[str, Any]], locked_lr: float) -> Dict[str, Any]:
    q_traj_mean = [round(float(np.mean([r["q_nll"][i] for r in rows])), 4) for i in range(4)]
    q_traj_std = [round(float(np.std([r["q_nll"][i] for r in rows], ddof=1)), 4) for i in range(4)]
    q_ppl_mean = [round(float(np.mean([r["q_ppl"][i] for r in rows])), 4) for i in range(4)]
    o_traj_mean = [round(float(np.mean([r["octile_nll"][i] for r in rows])), 4) for i in range(8)]
    summary: Dict[str, Any] = {
        "locked_dev_lr": float(locked_lr),
        "n_streams": len(rows),
        "overall_nll": base.summarize_exact([r["overall_nll"] for r in rows]),
        "overall_ppl": base.summarize_exact([r["overall_ppl"] for r in rows]),
        "h1_nll": base.summarize_exact([r["h1_nll"] for r in rows]),
        "h1_ppl": base.summarize_exact([r["h1_ppl"] for r in rows]),
        "h2_nll": base.summarize_exact([r["h2_nll"] for r in rows]),
        "h2_ppl": base.summarize_exact([r["h2_ppl"] for r in rows]),
        "q1_nll": base.summarize_exact([r["q1_nll"] for r in rows]),
        "q2_nll": base.summarize_exact([r["q2_nll"] for r in rows]),
        "q3_nll": base.summarize_exact([r["q3_nll"] for r in rows]),
        "q4_nll": base.summarize_exact([r["q4_nll"] for r in rows]),
        "q4_ppl": base.summarize_exact([r["q4_ppl"] for r in rows]),
        "q1_to_q4_nll_mean": q_traj_mean,
        "q1_to_q4_nll_std": q_traj_std,
        "q1_to_q4_ppl_mean": q_ppl_mean,
        "octile_1_to_8_nll_mean": o_traj_mean,
        "wall_time_s": base.summarize_exact([r["wall_time_s"] for r in rows]),
        "tok_per_s": base.summarize_exact([r["tok_per_s"] for r in rows]),
        "peak_vram_allocated_mib": base.summarize_exact([r["peak_vram_allocated_mib"] for r in rows]),
        "peak_vram_reserved_mib": base.summarize_exact([r["peak_vram_reserved_mib"] for r in rows]),
        "all_finite": bool(all(r["finite"] for r in rows)),
        "per_article": [
            {
                "index": r["index"],
                "slug": r["slug"],
                "seed": r["seed"],
                "overall_nll": round(r["overall_nll"], 4),
                "overall_ppl": round(r["overall_ppl"], 4),
                "h1_nll": round(r["h1_nll"], 4),
                "h2_nll": round(r["h2_nll"], 4),
                "q_nll": [round(x, 4) for x in r["q_nll"]],
                "q4_ppl": round(r["q4_ppl"], 4),
                "wall_time_s": r["wall_time_s"],
                "tok_per_s": r["tok_per_s"],
                "peak_vram_allocated_mib": r["peak_vram_allocated_mib"],
                "max_abs_A": round(r.get("max_abs_A", 0.0), 4),
                "finite": r["finite"],
            }
            for r in rows
        ],
    }
    if "overall_bpb" in rows[0]:
        summary["overall_bpb"] = base.summarize_exact([r["overall_bpb"] for r in rows])
    if "max_abs_A" in rows[0]:
        summary["max_abs_A_across_all"] = round(float(max(r["max_abs_A"] for r in rows)), 4)
        summary["mean_clip_frac"] = round(float(np.mean([r.get("clip_frac", 0.0) for r in rows])), 4)
    return summary


# =============================================================================
# Generic Mamba-2 Frozen Forward (Works for BOTH 130M and 1.3B, fp32 or bf16)
# =============================================================================

def load_mamba2_custom_gpu(
    ckpt_path: Path,
    spec: Dict[str, Any],
    device: torch.device,
    *,
    weight_dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    """Load Mamba-2 (130M or 1.3B) into our custom dict layout on GPU."""
    t0 = time.perf_counter()
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    emb_cpu = sd["backbone.embedding.weight"]
    head_cpu = sd["lm_head.weight"]
    tied = (emb_cpu.data_ptr() == head_cpu.data_ptr()) or torch.equal(emb_cpu, head_cpu)
    emb = emb_cpu.to(device=device, dtype=weight_dtype)
    lm_head = emb if tied else head_cpu.to(device=device, dtype=weight_dtype)
    norm_f = sd["backbone.norm_f.weight"].to(device=device, dtype=torch.float32)

    layers: List[Dict[str, torch.Tensor]] = []
    for l in range(spec["L"]):
        p = f"backbone.layers.{l}."
        a_log = sd[p + "mixer.A_log"].to(device=device, dtype=torch.float32)
        conv_w = sd[p + "mixer.conv1d.weight"].to(device=device, dtype=torch.float32)
        layers.append(
            {
                "norm_w": sd[p + "norm.weight"].to(device=device, dtype=torch.float32),
                "in_proj_w": sd[p + "mixer.in_proj.weight"].to(device=device, dtype=weight_dtype),
                "conv_w": conv_w,
                "conv_b": sd[p + "mixer.conv1d.bias"].to(device=device, dtype=torch.float32),
                "dt_bias": sd[p + "mixer.dt_bias"].to(device=device, dtype=torch.float32),
                "A_log": a_log,
                "A": -torch.exp(a_log),
                "D": sd[p + "mixer.D"].to(device=device, dtype=torch.float32),
                "mixer_norm_w": sd[p + "mixer.norm.weight"].to(device=device, dtype=torch.float32),
                "out_proj_w": sd[p + "mixer.out_proj.weight"].to(device=device, dtype=weight_dtype),
            }
        )
    del sd
    clear_gpu(device)
    return {
        "spec": spec,
        "weight_dtype": weight_dtype,
        "embedding": emb,
        "lm_head": lm_head,
        "norm_f": norm_f,
        "layers": layers,
        "tied_embeddings": bool(tied),
        "load_s": round(time.perf_counter() - t0, 2),
        "weights_vram_mib": round(torch.cuda.memory_allocated(device) / (1024.0 ** 2), 2),
    }


def init_states_generic(spec: Dict[str, Any], device: torch.device) -> List[Dict[str, torch.Tensor]]:
    return [
        {
            "conv": torch.zeros((spec["conv_dim"], 4), dtype=torch.float32, device=device),
            "H": torch.zeros((spec["M"], spec["P"], spec["K"]), dtype=torch.float32, device=device),
        }
        for _ in range(spec["L"])
    ]


@torch.no_grad()
def forward_chunk_frozen_generic(
    inp_ids: torch.Tensor,
    model: Dict[str, Any],
    states: List[Dict[str, torch.Tensor]],
) -> torch.Tensor:
    spec = model["spec"]
    d_inner, conv_dim, M, P, K = spec["d_inner"], spec["conv_dim"], spec["M"], spec["P"], spec["K"]
    w_dtype = model["weight_dtype"]
    C = inp_ids.shape[0]
    h = model["embedding"][inp_ids].float()
    res: Optional[torch.Tensor] = None
    for l, lw in enumerate(model["layers"]):
        stl = states[l]
        res = h if res is None else (res + h)
        x = base.rms_norm_fp32(res, lw["norm_w"])
        zxbcdt = F.linear(x.to(w_dtype), lw["in_proj_w"])
        z = zxbcdt[:, :d_inner]
        xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim].float()
        dt_in = zxbcdt[:, d_inner + conv_dim :].float()

        conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.T], dim=-1)
        stl["conv"] = conv_buf[:, -4:].contiguous()
        xBC = F.silu(
            F.conv1d(conv_buf.unsqueeze(0), lw["conv_w"], lw["conv_b"], groups=conv_dim).squeeze(0).T
        )
        x_conv = xBC[:, :d_inner].view(C, M, P)
        B_t = xBC[:, d_inner : d_inner + K]
        C_t = xBC[:, d_inner + K :]
        dt = F.softplus(dt_in + lw["dt_bias"])

        y_state, H_new = base.mamba2_ssd_chunk_differentiable(stl["H"], x_conv, dt, B_t, C_t, lw["A"])
        stl["H"] = H_new
        y = y_state + lw["D"].view(1, M, 1) * x_conv
        y_gated = base.rms_norm_fp32(y.reshape(C, d_inner) * F.silu(z.float()), lw["mixer_norm_w"])
        h = F.linear(y_gated.to(w_dtype), lw["out_proj_w"]).float()

    h_f = base.rms_norm_fp32(res + h, model["norm_f"])
    return F.linear(h_f.to(w_dtype), model["lm_head"]).float()


@torch.no_grad()
def run_custom_frozen_full_logits(
    toks: Sequence[int],
    model: Dict[str, Any],
    device: torch.device,
    *,
    chunk_size: int = 32,
    reset_every: int = 0,
) -> Tuple[torch.Tensor, np.ndarray, float]:
    """Run our custom chunkwise frozen pass; returns (logits_cpu [T, V], losses_cpu [T], wall_s)."""
    T_actual = len(toks) - 1
    toks_t = torch.tensor(toks, dtype=torch.long, device=device)
    states = init_states_generic(model["spec"], device)
    logits_chunks: List[torch.Tensor] = []
    losses_gpu = torch.empty((T_actual,), dtype=torch.float32, device=device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for s in range(0, T_actual, chunk_size):
        if reset_every > 0 and s > 0 and (s % reset_every == 0):
            for stl in states:
                stl["conv"].zero_()
                stl["H"].zero_()
        e = min(T_actual, s + chunk_size)
        lg = forward_chunk_frozen_generic(toks_t[s:e], model, states)
        losses_gpu[s:e] = F.cross_entropy(lg, toks_t[s + 1 : e + 1], reduction="none")
        logits_chunks.append(lg.detach().cpu())
    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    logits_cpu = torch.cat(logits_chunks, dim=0)
    losses_cpu = losses_gpu.detach().cpu().numpy().astype(np.float64)
    del toks_t, states, losses_gpu, logits_chunks
    clear_gpu(device)
    return logits_cpu, losses_cpu, wall_s


# =============================================================================
# Control A: Official HF Mamba2ForCausalLM T=8192 Parity Check
# =============================================================================

def load_hf_mamba2_model(
    ckpt_path: Path,
    spec: Dict[str, Any],
    device: torch.device,
    *,
    dtype: torch.dtype = torch.float32,
):
    """Instantiate official `transformers.Mamba2ForCausalLM` and load state-spaces checkpoint strictly."""
    from transformers import Mamba2Config, Mamba2ForCausalLM

    cfg = Mamba2Config(
        vocab_size=spec["V"],
        hidden_size=spec["D"],
        num_hidden_layers=spec["L"],
        num_heads=spec["M"],
        head_dim=spec["P"],
        state_size=spec["K"],
        n_groups=1,
        expand=2,
        conv_kernel=4,
        chunk_size=256,
        use_bias=False,
        use_conv_bias=True,
        rms_norm=True,
        residual_in_fp32=True,
        layer_norm_epsilon=1e-5,
        tie_word_embeddings=True,
        time_step_limit=(0.0, float("inf")),
    )
    hf_model = Mamba2ForCausalLM(cfg)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # Map mamba_ssm key `backbone.embedding.weight` -> HF `backbone.embeddings.weight`
    if "backbone.embedding.weight" in sd and "backbone.embeddings.weight" not in sd:
        sd["backbone.embeddings.weight"] = sd.pop("backbone.embedding.weight")
    missing, unexpected = hf_model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, f"Strict load failed: missing={missing}, unexpected={unexpected}"
    del sd
    gc.collect()
    hf_model.eval()
    hf_model.to(device=device, dtype=dtype)
    clear_gpu(device)
    return hf_model


@torch.no_grad()
def run_hf_mamba2_full_logits(
    toks: Sequence[int],
    hf_model,
    device: torch.device,
) -> Tuple[torch.Tensor, np.ndarray, float]:
    """Run official HF `Mamba2ForCausalLM` forward (`use_cache=False`, pure PyTorch chunk_size=256)."""
    T_actual = len(toks) - 1
    inp = torch.tensor(toks[:T_actual], dtype=torch.long, device=device).unsqueeze(0)
    tgt = torch.tensor(toks[1 : T_actual + 1], dtype=torch.long, device=device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    out = hf_model(input_ids=inp, use_cache=False)
    logits = out.logits[0].float()  # [T, V]
    losses = F.cross_entropy(logits, tgt, reduction="none")
    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    logits_cpu = logits.detach().cpu()
    losses_cpu = losses.detach().cpu().numpy().astype(np.float64)
    del inp, tgt, out, logits, losses
    clear_gpu(device)
    return logits_cpu, losses_cpu, wall_s


def compare_logit_and_loss_pair(
    logits_ref: torch.Tensor,
    losses_ref: np.ndarray,
    logits_cand: torch.Tensor,
    losses_cand: np.ndarray,
    label_ref: str,
    label_cand: str,
) -> Dict[str, Any]:
    diff_logits = (logits_cand - logits_ref).abs()
    max_logit_diff = float(diff_logits.max().item())
    mean_logit_diff = float(diff_logits.mean().item())
    p99_logit_diff = float(torch.quantile(diff_logits.reshape(-1)[: min(diff_logits.numel(), 4_000_000)], 0.99).item())
    diff_nll = np.abs(losses_cand - losses_ref)
    max_nll_diff = float(np.max(diff_nll))
    mean_nll_diff = float(np.mean(diff_nll))
    T = len(losses_ref)
    q = max(1, T // 4)
    q_ref = [round(float(np.mean(losses_ref[i * q : (i + 1) * q])), 5) for i in range(4)] if T >= 4 else []
    q_cand = [round(float(np.mean(losses_cand[i * q : (i + 1) * q])), 5) for i in range(4)] if T >= 4 else []
    q_max_diff = [
        round(float(np.max(diff_nll[i * q : (i + 1) * q])), 6) for i in range(4)
    ] if T >= 4 else []
    q_mean_diff = [
        round(abs(q_cand[i] - q_ref[i]), 6) for i in range(4)
    ] if T >= 4 else []

    res: Dict[str, Any] = {
        "ref_label": label_ref,
        "cand_label": label_cand,
        "T": int(T),
        "max_abs_logit_diff": max_logit_diff,
        "mean_abs_logit_diff": mean_logit_diff,
        "p99_abs_logit_diff_sample": p99_logit_diff,
        "max_abs_token_nll_diff": max_nll_diff,
        "mean_abs_token_nll_diff": mean_nll_diff,
        "ref_overall_nll": round(float(np.mean(losses_ref)), 5),
        "cand_overall_nll": round(float(np.mean(losses_cand)), 5),
        "overall_nll_abs_diff": round(abs(float(np.mean(losses_cand)) - float(np.mean(losses_ref))), 6),
        "ref_overall_ppl": round(float(math.exp(min(float(np.mean(losses_ref)), 50.0))), 4),
        "cand_overall_ppl": round(float(math.exp(min(float(np.mean(losses_cand)), 50.0))), 4),
        "ref_q1_to_q4_nll": q_ref,
        "cand_q1_to_q4_nll": q_cand,
        "q1_to_q4_mean_nll_abs_diff": q_mean_diff,
        "q1_to_q4_max_tok_nll_abs_diff": q_max_diff,
    }
    if T >= 8:
        o = T // 8
        res["ref_octile_nll"] = [round(float(np.mean(losses_ref[i * o : (i + 1) * o])), 4) for i in range(8)]
        res["cand_octile_nll"] = [round(float(np.mean(losses_cand[i * o : (i + 1) * o])), 4) for i in range(8)]
    return res


def run_control_a(
    tok: base.SimpleGPTNeoXTokenizer,
    eu_docs: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    print("\n" + "=" * 96, flush=True)
    print("=== CONTROL A: Official HF Mamba2ForCausalLM T=8,192 Parity Check (130M & 1.3B) ===", flush=True)
    print("=" * 96, flush=True)
    import transformers

    t0_all = time.perf_counter()
    wt2_txt = (DATASETS_DIR / "wikitext2_test.txt").read_text(encoding="utf-8", errors="replace")
    wt2_128 = tok.encode(wt2_txt[:8000])[:129]
    assert len(wt2_128) == 129

    eu01_toks = eu_docs[0]["toks"]
    eu02_toks = eu_docs[1]["toks"]

    # Load prior recorded frozen NLLs for cross-checking
    prior_1b = json.load(open(PRIOR_1B_EU_PATH, "r", encoding="utf-8"))
    prior_1b_frozen = prior_1b["step2_held_out_evaluation"]["arms"]["frozen"]["per_article"]
    prior_130m = json.load(open(PRIOR_130M_EU_PATH, "r", encoding="utf-8"))
    prior_130m_frozen = prior_130m["held_out_n10_summary"]["arms"]["frozen"]["per_article"]

    out: Dict[str, Any] = {
        "transformers_version": transformers.__version__,
        "hf_mamba2_chunk_size": 256,
        "custom_chunk_size": 32,
        "layer_norm_epsilon": 1e-5,
        "mamba2_130m_fp32": {},
        "mamba2_1.3b_fp32": {},
        "mamba2_1.3b_mixed_bf16_vs_hf": {},
    }

    # --- A1: Mamba-2-130M pure fp32 (WikiText-2 T=128 + eu_01 T=8,192) ---
    print("[A1] Loading Mamba-2-130M (HF Mamba2ForCausalLM fp32 & custom fp32)...", flush=True)
    hf_130m = load_hf_mamba2_model(MAMBA2_130M_CKPT, SPEC_130M, device, dtype=torch.float32)
    hf_wt_lg, hf_wt_l, hf_wt_s = run_hf_mamba2_full_logits(wt2_128, hf_130m, device)
    hf_e1_lg, hf_e1_l, hf_e1_s = run_hf_mamba2_full_logits(eu01_toks, hf_130m, device)
    del hf_130m
    clear_gpu(device)

    cust_130m = load_mamba2_custom_gpu(MAMBA2_130M_CKPT, SPEC_130M, device, weight_dtype=torch.float32)
    cu_wt_lg, cu_wt_l, cu_wt_s = run_custom_frozen_full_logits(wt2_128, cust_130m, device, chunk_size=32)
    cu_e1_lg, cu_e1_l, cu_e1_s = run_custom_frozen_full_logits(eu01_toks, cust_130m, device, chunk_size=32)
    del cust_130m
    clear_gpu(device)

    cmp_130m_wt = compare_logit_and_loss_pair(hf_wt_lg, hf_wt_l, cu_wt_lg, cu_wt_l, "hf_mamba2_130m_fp32", "custom_c32_130m_fp32")
    cmp_130m_e1 = compare_logit_and_loss_pair(hf_e1_lg, hf_e1_l, cu_e1_lg, cu_e1_l, "hf_mamba2_130m_fp32", "custom_c32_130m_fp32")
    cmp_130m_e1["prior_cpu_json_eu01_overall_nll"] = prior_130m_frozen[0]["overall_nll"]
    cmp_130m_e1["prior_cpu_json_eu01_q_nll"] = prior_130m_frozen[0]["q_nll"]
    out["mamba2_130m_fp32"] = {
        "wikitext2_T128": cmp_130m_wt,
        "eu01_T8192": cmp_130m_e1,
    }
    print(
        f"  [130M fp32 WT2 T=128 ] max|dlogit|={cmp_130m_wt['max_abs_logit_diff']:.3e}, "
        f"NLL HF={cmp_130m_wt['ref_overall_nll']:.5f} vs Custom={cmp_130m_wt['cand_overall_nll']:.5f}",
        flush=True,
    )
    print(
        f"  [130M fp32 eu01 T=8192] max|dlogit|={cmp_130m_e1['max_abs_logit_diff']:.3e}, "
        f"HF Q={cmp_130m_e1['ref_q1_to_q4_nll']} vs Custom Q={cmp_130m_e1['cand_q1_to_q4_nll']} "
        f"(prior CPU Q={prior_130m_frozen[0]['q_nll']})",
        flush=True,
    )
    del hf_wt_lg, cu_wt_lg, hf_e1_lg, cu_e1_lg
    gc.collect()

    # --- A2: Mamba-2-1.3B pure fp32 (WikiText-2 T=128 + eu_01 T=8,192 + eu_02 T=8,192) ---
    print("[A2] Loading Mamba-2-1.3B HF Mamba2ForCausalLM (pure fp32)...", flush=True)
    hf_1b_32 = load_hf_mamba2_model(MAMBA2_1B_CKPT, SPEC_1B, device, dtype=torch.float32)
    hf1b_wt_lg, hf1b_wt_l, hf1b_wt_s = run_hf_mamba2_full_logits(wt2_128, hf_1b_32, device)
    hf1b_e1_lg, hf1b_e1_l, hf1b_e1_s = run_hf_mamba2_full_logits(eu01_toks, hf_1b_32, device)
    hf1b_e2_lg, hf1b_e2_l, hf1b_e2_s = run_hf_mamba2_full_logits(eu02_toks, hf_1b_32, device)
    print(
        f"  [HF 1.3B fp32 DONE] WT2={np.mean(hf1b_wt_l):.5f} ({hf1b_wt_s:.2f}s) | "
        f"eu01={np.mean(hf1b_e1_l):.4f} Q={[round(float(np.mean(hf1b_e1_l[i*2048:(i+1)*2048])),4) for i in range(4)]} ({hf1b_e1_s:.2f}s) | "
        f"eu02={np.mean(hf1b_e2_l):.4f} Q={[round(float(np.mean(hf1b_e2_l[i*2048:(i+1)*2048])),4) for i in range(4)]} ({hf1b_e2_s:.2f}s)",
        flush=True,
    )
    del hf_1b_32
    clear_gpu(device)

    print("[A3] Loading Mamba-2-1.3B custom chunkwise (pure fp32)...", flush=True)
    cu_1b_32 = load_mamba2_custom_gpu(MAMBA2_1B_CKPT, SPEC_1B, device, weight_dtype=torch.float32)
    cu1b_wt_lg, cu1b_wt_l, cu1b_wt_s = run_custom_frozen_full_logits(wt2_128, cu_1b_32, device, chunk_size=32)
    cu1b_e1_lg, cu1b_e1_l, cu1b_e1_s = run_custom_frozen_full_logits(eu01_toks, cu_1b_32, device, chunk_size=32)
    cu1b_e2_lg, cu1b_e2_l, cu1b_e2_s = run_custom_frozen_full_logits(eu02_toks, cu_1b_32, device, chunk_size=32)
    del cu_1b_32
    clear_gpu(device)

    cmp_1b_wt_32 = compare_logit_and_loss_pair(hf1b_wt_lg, hf1b_wt_l, cu1b_wt_lg, cu1b_wt_l, "hf_mamba2_1.3b_fp32", "custom_c32_1.3b_fp32")
    cmp_1b_e1_32 = compare_logit_and_loss_pair(hf1b_e1_lg, hf1b_e1_l, cu1b_e1_lg, cu1b_e1_l, "hf_mamba2_1.3b_fp32", "custom_c32_1.3b_fp32")
    cmp_1b_e2_32 = compare_logit_and_loss_pair(hf1b_e2_lg, hf1b_e2_l, cu1b_e2_lg, cu1b_e2_l, "hf_mamba2_1.3b_fp32", "custom_c32_1.3b_fp32")
    out["mamba2_1.3b_fp32"] = {
        "wikitext2_T128": cmp_1b_wt_32,
        "eu01_T8192": cmp_1b_e1_32,
        "eu02_T8192": cmp_1b_e2_32,
    }
    print(
        f"  [1.3B fp32 WT2 T=128 ] max|dlogit|={cmp_1b_wt_32['max_abs_logit_diff']:.3e}, "
        f"NLL HF={cmp_1b_wt_32['ref_overall_nll']:.5f} vs Custom={cmp_1b_wt_32['cand_overall_nll']:.5f}",
        flush=True,
    )
    print(
        f"  [1.3B fp32 eu01 T=8192] max|dlogit|={cmp_1b_e1_32['max_abs_logit_diff']:.3e}, "
        f"max|dNLL|={cmp_1b_e1_32['max_abs_token_nll_diff']:.3e} | "
        f"HF Q={cmp_1b_e1_32['ref_q1_to_q4_nll']} vs Custom Q={cmp_1b_e1_32['cand_q1_to_q4_nll']}",
        flush=True,
    )
    print(
        f"  [1.3B fp32 eu02 T=8192] max|dlogit|={cmp_1b_e2_32['max_abs_logit_diff']:.3e}, "
        f"max|dNLL|={cmp_1b_e2_32['max_abs_token_nll_diff']:.3e} | "
        f"HF Q={cmp_1b_e2_32['ref_q1_to_q4_nll']} vs Custom Q={cmp_1b_e2_32['cand_q1_to_q4_nll']}",
        flush=True,
    )
    del cu1b_wt_lg, cu1b_e1_lg, cu1b_e2_lg
    gc.collect()

    # --- A4: Mamba-2-1.3B mixed precision (HF bf16 + our live bf16-weights/fp32-states) vs HF fp32 ---
    print("[A4] Checking Mamba-2-1.3B HF bf16 & live mixed-precision (bf16 weights + fp32 states)...", flush=True)
    hf_1b_bf16 = load_hf_mamba2_model(MAMBA2_1B_CKPT, SPEC_1B, device, dtype=torch.bfloat16)
    hf1b_bf_e1_lg, hf1b_bf_e1_l, _ = run_hf_mamba2_full_logits(eu01_toks, hf_1b_bf16, device)
    hf1b_bf_e2_lg, hf1b_bf_e2_l, _ = run_hf_mamba2_full_logits(eu02_toks, hf_1b_bf16, device)
    del hf_1b_bf16
    clear_gpu(device)

    cu_1b_mixed = load_mamba2_custom_gpu(MAMBA2_1B_CKPT, SPEC_1B, device, weight_dtype=torch.bfloat16)
    cu1b_mx_e1_lg, cu1b_mx_e1_l, _ = run_custom_frozen_full_logits(eu01_toks, cu_1b_mixed, device, chunk_size=32)
    cu1b_mx_e2_lg, cu1b_mx_e2_l, _ = run_custom_frozen_full_logits(eu02_toks, cu_1b_mixed, device, chunk_size=32)
    del cu_1b_mixed
    clear_gpu(device)

    cmp_mx_vs_hf32_e1 = compare_logit_and_loss_pair(hf1b_e1_lg, hf1b_e1_l, cu1b_mx_e1_lg, cu1b_mx_e1_l, "hf_mamba2_1.3b_fp32", "live_mixed_bf16w_fp32s")
    cmp_mx_vs_hf32_e2 = compare_logit_and_loss_pair(hf1b_e2_lg, hf1b_e2_l, cu1b_mx_e2_lg, cu1b_mx_e2_l, "hf_mamba2_1.3b_fp32", "live_mixed_bf16w_fp32s")
    cmp_hfbf_vs_hf32_e1 = compare_logit_and_loss_pair(hf1b_e1_lg, hf1b_e1_l, hf1b_bf_e1_lg, hf1b_bf_e1_l, "hf_mamba2_1.3b_fp32", "hf_mamba2_1.3b_bf16")
    cmp_hfbf_vs_hf32_e2 = compare_logit_and_loss_pair(hf1b_e2_lg, hf1b_e2_l, hf1b_bf_e2_lg, hf1b_bf_e2_l, "hf_mamba2_1.3b_fp32", "hf_mamba2_1.3b_bf16")

    cmp_mx_vs_hf32_e1["prior_live_json_eu01_overall_nll"] = prior_1b_frozen[0]["overall_nll"]
    cmp_mx_vs_hf32_e1["prior_live_json_eu01_q_nll"] = prior_1b_frozen[0]["q_nll"]
    cmp_mx_vs_hf32_e2["prior_live_json_eu02_overall_nll"] = prior_1b_frozen[1]["overall_nll"]
    cmp_mx_vs_hf32_e2["prior_live_json_eu02_q_nll"] = prior_1b_frozen[1]["q_nll"]

    out["mamba2_1.3b_mixed_bf16_vs_hf"] = {
        "eu01_live_mixed_vs_hf_fp32": cmp_mx_vs_hf32_e1,
        "eu02_live_mixed_vs_hf_fp32": cmp_mx_vs_hf32_e2,
        "eu01_hf_bf16_vs_hf_fp32": cmp_hfbf_vs_hf32_e1,
        "eu02_hf_bf16_vs_hf_fp32": cmp_hfbf_vs_hf32_e2,
    }

    print(
        f"  [1.3B mixed vs HF fp32 eu01] live Q={cmp_mx_vs_hf32_e1['cand_q1_to_q4_nll']} | "
        f"HF bf16 Q={cmp_hfbf_vs_hf32_e1['cand_q1_to_q4_nll']} | "
        f"HF fp32 Q={cmp_mx_vs_hf32_e1['ref_q1_to_q4_nll']} (prior live={prior_1b_frozen[0]['q_nll']})",
        flush=True,
    )
    print(
        f"  [1.3B mixed vs HF fp32 eu02] live Q={cmp_mx_vs_hf32_e2['cand_q1_to_q4_nll']} | "
        f"HF bf16 Q={cmp_hfbf_vs_hf32_e2['cand_q1_to_q4_nll']} | "
        f"HF fp32 Q={cmp_mx_vs_hf32_e2['ref_q1_to_q4_nll']} (prior live={prior_1b_frozen[1]['q_nll']})",
        flush=True,
    )

    # Diagnostic summary verdict (full fp32 NLL parity < 1e-4 across T=128 & T=8,192)
    fp32_parity_ok = bool(
        cmp_130m_wt["overall_nll_abs_diff"] < 1e-4
        and cmp_130m_e1["overall_nll_abs_diff"] < 1e-4
        and cmp_1b_wt_32["overall_nll_abs_diff"] < 1e-4
        and cmp_1b_e1_32["overall_nll_abs_diff"] < 1e-4
        and cmp_1b_e2_32["overall_nll_abs_diff"] < 1e-4
        and max(cmp_1b_e1_32["q1_to_q4_mean_nll_abs_diff"]) < 1e-4
        and max(cmp_1b_e2_32["q1_to_q4_mean_nll_abs_diff"]) < 1e-4
    )
    hf_fp32_collapses = bool(
        cmp_1b_e1_32["ref_q1_to_q4_nll"][3] > 6.5
        and cmp_1b_e2_32["ref_q1_to_q4_nll"][3] > 6.5
    )
    out["verdict"] = {
        "fp32_exact_parity_pass": fp32_parity_ok,
        "p0_loader_bug_detected": not fp32_parity_ok,
        "frozen_collapse_confirmed_genuine_in_official_hf_fp32": hf_fp32_collapses,
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
    }
    print(
        f"  ==> CONTROL A VERDICT: fp32_parity_pass={fp32_parity_ok}, "
        f"p0_bug={not fp32_parity_ok}, hf_fp32_collapses={hf_fp32_collapses} ({out['verdict']['elapsed_s']}s)",
        flush=True,
    )

    del hf1b_wt_lg, hf1b_e1_lg, hf1b_e2_lg, hf1b_bf_e1_lg, hf1b_bf_e2_lg, cu1b_mx_e1_lg, cu1b_mx_e2_lg
    clear_gpu(device)
    return out


# =============================================================================
# Control B: Free Periodic State-Reset (reset-every-2048) Control
# =============================================================================

def run_live_gpu_stream_reset(
    toks: Sequence[int],
    n_bytes: int,
    model: Dict[str, Any],
    arm: str,
    lr: float,
    seed: int,
    device: torch.device,
    *,
    reset_every: int = 2048,
    accum: int = ACCUM,
    grad_clip: float = GRAD_CLIP,
) -> Dict[str, Any]:
    """Run live 48L 1.3B stream with periodic SSM+conv (+Xi) state reset every `reset_every` tokens.

    Adapter weights `A_r` and Adam optimizer moments persist across resets (isolating pure online
    OOD adaptation free of state-stuffing collapse). At each reset boundary (t = 2048, 4096, 6144):
      H_t <- 0, conv_buf <- 0, Xi_t <- 0 (since dH_t/dA_r = 0 identically when H_t is reset to 0).
    """
    assert arm in ("frozen", "d0_online", "rightlora_xi")
    T_actual = len(toks) - 1
    assert T_actual > 0 and T_actual % accum == 0
    assert reset_every == 0 or (reset_every % accum == 0)

    clear_gpu(device)
    base_alloc_mib = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
    torch.cuda.reset_peak_memory_stats(device)

    toks_t = torch.tensor(toks, dtype=torch.long, device=device)
    use_xi = (arm == "rightlora_xi")

    ads = None
    opt = None
    if arm != "frozen":
        ads = base.build_adapters(
            seed=seed,
            device=device,
            rank=RANK,
            alpha=ALPHA,
            init_A_std=0.0,
            require_A_grad=False,
        )
        opt = torch.optim.Adam([ad.A_r for ad in ads], lr=lr)

    states = base.init_gpu_states(device, include_xi=use_xi, rank=RANK)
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
                    if "Xi" in stl:
                        stl["Xi"].zero_()
            n_resets += 1

        e = s + accum
        inp_ids = toks_t[s:e]
        tgt_ids = toks_t[s + 1 : e + 1]

        if arm == "frozen":
            with torch.no_grad():
                logits = base.forward_chunk_frozen(inp_ids, model, states)
                losses_gpu[s:e] = F.cross_entropy(logits, tgt_ids, reduction="none")
        else:
            assert ads is not None and opt is not None
            mode_str = "xi" if use_xi else "d0"
            logits, grad_holders = base.forward_chunk_online(inp_ids, model, states, ads, mode=mode_str)
            l_vec = F.cross_entropy(logits, tgt_ids, reduction="none")
            losses_gpu[s:e] = l_vec.detach()
            (l_vec.sum() / float(accum)).backward()

            with torch.no_grad():
                grads = [gh[0] for gh in grad_holders]
                tot_sq = torch.zeros((), dtype=torch.float32, device=device)
                for g in grads:
                    assert g is not None
                    tot_sq.add_(g.square().sum())
                gnorm = math.sqrt(float(tot_sq.item()))
                if not math.isfinite(gnorm):
                    all_finite = False
                pre_clip_norms.append(gnorm)
                if gnorm > grad_clip:
                    clipped_steps += 1
                sc = min(1.0, grad_clip / (gnorm + 1e-12))
                for ad, g in zip(ads, grads):
                    assert g is not None
                    ad.A_r.grad = g * sc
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

    if ads is not None:
        with torch.no_grad():
            a_all = torch.cat([ad.A_r.detach().reshape(-1) for ad in ads])
            if not bool(torch.isfinite(a_all).all().item()):
                all_finite = False
            final_a_fro = float(a_all.norm().item())
            max_abs_a = float(a_all.abs().max().item())
    else:
        final_a_fro = 0.0
        max_abs_a = 0.0

    del toks_t, states, ads, opt, losses_gpu
    clear_gpu(device)

    metrics = compute_loss_trajectory_metrics(losses_cpu, n_bytes=n_bytes)
    metrics.update(
        {
            "arm": f"{arm}_reset{reset_every}" if reset_every > 0 else arm,
            "base_arm": arm,
            "reset_every": int(reset_every),
            "n_resets": int(n_resets),
            "lr": float(lr),
            "seed": int(seed),
            "n_adam_steps": int(n_adam_steps),
            "clip_frac": float(clipped_steps) / float(max(1, n_adam_steps)) if arm != "frozen" else 0.0,
            "mean_pre_clip_grad_norm": float(np.mean(pre_clip_norms)) if pre_clip_norms else 0.0,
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


def _extract_prior_metric_lists(
    prior_raw_runs: List[Dict[str, Any]],
    arms: Sequence[str],
    expected_slugs: Sequence[str],
    metric_keys: Sequence[str],
) -> Dict[str, Dict[str, List[float]]]:
    """Extract exact full-precision per-article metric vectors aligned to `expected_slugs`."""
    by_arm_slug: Dict[str, Dict[str, Dict[str, Any]]] = {a: {} for a in arms}
    for r in prior_raw_runs:
        a = r["arm"]
        if a in by_arm_slug:
            by_arm_slug[a][r["slug"]] = r
    out: Dict[str, Dict[str, List[float]]] = {}
    for a in arms:
        out[a] = {}
        for mk in metric_keys:
            vals = []
            for slug in expected_slugs:
                row = by_arm_slug[a][slug]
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
                elif mk == "h1_ppl":
                    vals.append(float(math.exp(min(float(row["h1_nll"]), 50.0))))
                else:
                    raise KeyError(f"Metric {mk} not found in prior run for {a}/{slug}")
            out[a][mk] = vals
    return out


def run_control_b(
    tok: base.SimpleGPTNeoXTokenizer,
    eu_dev: Dict[str, Any],
    eu_docs: List[Dict[str, Any]],
    en_dev: Dict[str, Any],
    en_docs: List[Dict[str, Any]],
    model_1b: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    print("\n" + "=" * 96, flush=True)
    print("=== CONTROL B: Free Periodic State-Reset (reset-every-2048) Control ===", flush=True)
    print("=" * 96, flush=True)
    t0_all = time.perf_counter()

    # Load prior un-reset baseline results for exact paired statistical tests
    prior_1b_eu = json.load(open(PRIOR_1B_EU_PATH, "r", encoding="utf-8"))
    prior_1b_en = json.load(open(PRIOR_1B_EN_PATH, "r", encoding="utf-8"))
    prior_130m_eu = json.load(open(PRIOR_130M_EU_PATH, "r", encoding="utf-8"))

    eu_slugs = [d["slug"] for d in eu_docs]
    en_slugs = [d["slug"] for d in en_docs]
    mkeys = ["overall_nll", "overall_ppl", "h1_nll", "h2_nll", "h2_ppl", "q1_nll", "q4_nll", "q4_ppl"]

    prior_1b_eu_vals = _extract_prior_metric_lists(
        prior_1b_eu["raw_held_out_runs"],
        ["frozen", "d0_online", "tbptt_w4", "tbptt_w32", "rightlora_xi"],
        eu_slugs,
        mkeys,
    )
    prior_1b_en_vals = _extract_prior_metric_lists(
        prior_1b_en["part2_english_technical_streaming"]["raw_held_out_runs"],
        ["frozen", "d0_online", "tbptt_w4", "tbptt_w32", "rightlora_xi"],
        en_slugs,
        mkeys,
    )
    prior_130m_eu_vals = _extract_prior_metric_lists(
        prior_130m_eu["raw_held_out_runs"],
        ["frozen", "d0_online", "tbptt_w4", "ra_lora_xi"],
        eu_slugs,
        mkeys,
    )

    # -------------------------------------------------------------------------
    # B(a): 1.3B Basque n=10 Frozen + reset-2048
    # -------------------------------------------------------------------------
    print("\n--- B(a): 1.3B Basque n=10 Frozen + reset-2048 ---", flush=True)
    dev_eu_fr_r2k = run_live_gpu_stream_reset(
        eu_dev["toks"], eu_dev["n_bytes"], model_1b, "frozen", 0.0, DEV_SEED, device, reset_every=2048
    )
    print(
        f"  [DEV eu Frozen+r2048] NLL={dev_eu_fr_r2k['overall_nll']:.4f} (PPL={dev_eu_fr_r2k['overall_ppl']:.2f}) "
        f"Q={[round(x, 4) for x in dev_eu_fr_r2k['q_nll']]} | {dev_eu_fr_r2k['wall_time_s']:.2f}s",
        flush=True,
    )
    eu_fr_r2k_rows: List[Dict[str, Any]] = []
    for td in eu_docs:
        r = run_live_gpu_stream_reset(
            td["toks"], td["n_bytes"], model_1b, "frozen", 0.0, td["seed"], device, reset_every=2048
        )
        r["index"] = td["index"]
        r["slug"] = td["slug"]
        eu_fr_r2k_rows.append(r)
        print(
            f"  [B(a) {td['index']:2d}/10] {td['slug']:25s} NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) "
            f"Q={[round(x, 4) for x in r['q_nll']]} | {r['wall_time_s']:.2f}s",
            flush=True,
        )
    eu_fr_r2k_sum = summarize_stream_runs(eu_fr_r2k_rows, locked_lr=0.0)
    print(
        f"  ==> 1.3B Basque Frozen+reset2048 (n=10): NLL={eu_fr_r2k_sum['overall_nll']['mean']:.4f} +/- "
        f"{eu_fr_r2k_sum['overall_nll']['ci95_half']:.4f} (PPL={eu_fr_r2k_sum['overall_ppl']['mean']:.2f}) | "
        f"Q={eu_fr_r2k_sum['q1_to_q4_nll_mean']} | H1={eu_fr_r2k_sum['h1_nll']['mean']:.4f} H2={eu_fr_r2k_sum['h2_nll']['mean']:.4f}",
        flush=True,
    )

    ba_paired: Dict[str, Any] = {}
    for mk in ("overall_nll", "overall_ppl", "h2_nll", "q4_nll", "q4_ppl"):
        fr_r2k_v = [r[mk] for r in eu_fr_r2k_rows]
        fam = {
            "rightlora_unreset_vs_frozen_reset2048": base.paired_test_exact(prior_1b_eu_vals["rightlora_xi"][mk], fr_r2k_v, True),
            "d0_unreset_vs_frozen_reset2048": base.paired_test_exact(prior_1b_eu_vals["d0_online"][mk], fr_r2k_v, True),
            "tbptt_w32_unreset_vs_frozen_reset2048": base.paired_test_exact(prior_1b_eu_vals["tbptt_w32"][mk], fr_r2k_v, True),
            "frozen_reset2048_vs_frozen_unreset": base.paired_test_exact(fr_r2k_v, prior_1b_eu_vals["frozen"][mk], True),
        }
        base.apply_holm(fam, "p_ttest")
        base.apply_holm(fam, "p_wilcoxon")
        ba_paired[mk] = fam

    # -------------------------------------------------------------------------
    # B(b): 1.3B English n=6 Frozen + reset-2048
    # -------------------------------------------------------------------------
    print("\n--- B(b): 1.3B English n=6 Frozen + reset-2048 ---", flush=True)
    dev_en_fr_r2k = run_live_gpu_stream_reset(
        en_dev["toks"], en_dev["stream_bytes"], model_1b, "frozen", 0.0, int(en_dev["seed"]), device, reset_every=2048
    )
    en_fr_r2k_rows: List[Dict[str, Any]] = []
    for td in en_docs:
        r = run_live_gpu_stream_reset(
            td["toks"], td["stream_bytes"], model_1b, "frozen", 0.0, int(td["seed"]), device, reset_every=2048
        )
        r["index"] = int(td["index"])
        r["slug"] = td["slug"]
        en_fr_r2k_rows.append(r)
        print(
            f"  [B(b) {td['index']}/6] {td['slug']:25s} NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) "
            f"Q={[round(x, 4) for x in r['q_nll']]} | {r['wall_time_s']:.2f}s",
            flush=True,
        )
    en_fr_r2k_sum = summarize_stream_runs(en_fr_r2k_rows, locked_lr=0.0)
    print(
        f"  ==> 1.3B English Frozen+reset2048 (n=6): NLL={en_fr_r2k_sum['overall_nll']['mean']:.4f} +/- "
        f"{en_fr_r2k_sum['overall_nll']['ci95_half']:.4f} (PPL={en_fr_r2k_sum['overall_ppl']['mean']:.2f}) | "
        f"Q={en_fr_r2k_sum['q1_to_q4_nll_mean']}",
        flush=True,
    )

    bb_paired: Dict[str, Any] = {}
    for mk in ("overall_nll", "overall_ppl", "h2_nll", "q4_nll", "q4_ppl"):
        fr_r2k_v = [r[mk] for r in en_fr_r2k_rows]
        fam = {
            "rightlora_unreset_vs_frozen_reset2048": base.paired_test_exact(prior_1b_en_vals["rightlora_xi"][mk], fr_r2k_v, True),
            "tbptt_w32_unreset_vs_frozen_reset2048": base.paired_test_exact(prior_1b_en_vals["tbptt_w32"][mk], fr_r2k_v, True),
            "d0_unreset_vs_frozen_reset2048": base.paired_test_exact(prior_1b_en_vals["d0_online"][mk], fr_r2k_v, True),
            "frozen_reset2048_vs_frozen_unreset": base.paired_test_exact(fr_r2k_v, prior_1b_en_vals["frozen"][mk], True),
        }
        base.apply_holm(fam, "p_ttest")
        base.apply_holm(fam, "p_wilcoxon")
        bb_paired[mk] = fam

    # -------------------------------------------------------------------------
    # B(c): 130M Basque n=10 Frozen + reset-2048 (fp32 on GPU)
    # -------------------------------------------------------------------------
    print("\n--- B(c): 130M Basque n=10 Frozen + reset-2048 (fp32 on GPU) ---", flush=True)
    m130_gpu = load_mamba2_custom_gpu(MAMBA2_130M_CKPT, SPEC_130M, device, weight_dtype=torch.float32)
    # Quick sanity check: eu_01 un-reset GPU fp32 vs prior CPU fp32
    _, l_check, _ = run_custom_frozen_full_logits(eu_docs[0]["toks"], m130_gpu, device, chunk_size=32, reset_every=0)
    gpu_vs_cpu_diff = abs(float(np.mean(l_check)) - prior_130m_eu_vals["frozen"]["overall_nll"][0])
    assert gpu_vs_cpu_diff < 1e-3, f"130M GPU vs CPU parity failed: {gpu_vs_cpu_diff}"
    print(f"  [130M GPU fp32 vs prior CPU fp32 eu01] overall_nll abs diff = {gpu_vs_cpu_diff:.3e} (PASS)", flush=True)

    m130_fr_r2k_rows: List[Dict[str, Any]] = []
    for td in eu_docs:
        clear_gpu(device)
        torch.cuda.reset_peak_memory_stats(device)
        _, losses_cpu, wall_s = run_custom_frozen_full_logits(
            td["toks"], m130_gpu, device, chunk_size=32, reset_every=2048
        )
        pk_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        pk_res = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
        r = compute_loss_trajectory_metrics(losses_cpu, n_bytes=td["n_bytes"])
        r.update(
            {
                "index": td["index"],
                "slug": td["slug"],
                "seed": td["seed"],
                "arm": "frozen_reset2048_130m_fp32",
                "wall_time_s": round(wall_s, 3),
                "tok_per_s": round(float(T_LEN) / max(wall_s, 1e-9), 2),
                "peak_vram_allocated_mib": round(pk_alloc, 2),
                "peak_vram_reserved_mib": round(pk_res, 2),
            }
        )
        m130_fr_r2k_rows.append(r)
        print(
            f"  [B(c) {td['index']:2d}/10] {td['slug']:25s} NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) "
            f"Q={[round(x, 4) for x in r['q_nll']]} | {r['wall_time_s']:.2f}s",
            flush=True,
        )
    del m130_gpu
    clear_gpu(device)
    m130_fr_r2k_sum = summarize_stream_runs(m130_fr_r2k_rows, locked_lr=0.0)
    print(
        f"  ==> 130M Basque Frozen+reset2048 (n=10): NLL={m130_fr_r2k_sum['overall_nll']['mean']:.4f} +/- "
        f"{m130_fr_r2k_sum['overall_nll']['ci95_half']:.4f} (PPL={m130_fr_r2k_sum['overall_ppl']['mean']:.2f}) | "
        f"Q={m130_fr_r2k_sum['q1_to_q4_nll_mean']} (vs RightLoRA un-reset 93.52)",
        flush=True,
    )

    bc_paired: Dict[str, Any] = {}
    for mk in ("overall_nll", "overall_ppl", "h2_nll", "q4_nll", "q4_ppl"):
        fr_r2k_v = [r[mk] for r in m130_fr_r2k_rows]
        fam = {
            "rightlora_unreset_vs_frozen_reset2048": base.paired_test_exact(prior_130m_eu_vals["ra_lora_xi"][mk], fr_r2k_v, True),
            "tbptt_w4_unreset_vs_frozen_reset2048": base.paired_test_exact(prior_130m_eu_vals["tbptt_w4"][mk], fr_r2k_v, True),
            "d0_unreset_vs_frozen_reset2048": base.paired_test_exact(prior_130m_eu_vals["d0_online"][mk], fr_r2k_v, True),
            "frozen_reset2048_vs_frozen_unreset": base.paired_test_exact(fr_r2k_v, prior_130m_eu_vals["frozen"][mk], True),
        }
        base.apply_holm(fam, "p_ttest")
        base.apply_holm(fam, "p_wilcoxon")
        bc_paired[mk] = fam

    # -------------------------------------------------------------------------
    # B(d): d=0 + reset-2048 & RightLoRA + reset-2048 on 1.3B Basque n=10
    # -------------------------------------------------------------------------
    print("\n--- B(d): Pure OOD Adaptation Under Reset (d=0 + reset-2048 & RightLoRA + reset-2048 on 1.3B Basque) ---", flush=True)
    reset_lr_base = [5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3]
    reset_lr_dn = [2e-4, 1e-4]
    reset_lr_up = [5e-3, 1e-2]

    dev_reset_runs: Dict[str, Any] = {"frozen_reset2048": dev_eu_fr_r2k}
    dev_reset_selection: Dict[str, Any] = {}
    selected_reset_lrs: Dict[str, float] = {}

    for arm in ("d0_online", "rightlora_xi"):
        rows: List[Dict[str, Any]] = []
        tested_lrs: List[float] = []

        def _eval_lr(lr_val: float, tag: str = "") -> Dict[str, Any]:
            r = run_live_gpu_stream_reset(
                eu_dev["toks"], eu_dev["n_bytes"], model_1b, arm, lr_val, DEV_SEED, device, reset_every=2048
            )
            rows.append(r)
            tested_lrs.append(float(lr_val))
            print(
                f"  [DEV {arm:12s}+r2048{tag}] lr={lr_val:.1e} | NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) "
                f"Q={[round(x, 4) for x in r['q_nll']]} | max|A|={r['max_abs_A']:.3f} fin={r['finite']} | {r['wall_time_s']:.2f}s",
                flush=True,
            )
            return r

        for lr in reset_lr_base:
            _eval_lr(lr)

        # Ensure true interior optimum
        for lr_dn in reset_lr_dn:
            fin_now = [x for x in rows if x["finite"]]
            cur_best = min(fin_now, key=lambda x: (x["overall_nll"], x["q4_nll"]))
            if cur_best["lr"] > min(tested_lrs) + 1e-12:
                break
            _eval_lr(lr_dn, tag=" +DN")

        for lr_up in reset_lr_up:
            fin_now = [x for x in rows if x["finite"]]
            cur_best = min(fin_now, key=lambda x: (x["overall_nll"], x["q4_nll"]))
            if cur_best["lr"] < max(tested_lrs) - 1e-12:
                break
            _eval_lr(lr_up, tag=" +UP")

        rows.sort(key=lambda x: x["lr"])
        fin_rows = [x for x in rows if x["finite"]]
        assert fin_rows, f"All dev LRs diverged for {arm}+reset2048!"
        best = min(fin_rows, key=lambda x: (x["overall_nll"], x["q4_nll"]))
        selected_reset_lrs[arm] = float(best["lr"])
        arm_grid = [float(x["lr"]) for x in rows]
        dev_reset_runs[f"{arm}_reset2048"] = rows
        dev_reset_selection[f"{arm}_reset2048"] = {
            "selection_criterion": "lowest_dev_overall_nll",
            "base_lr_grid": reset_lr_base,
            "evaluated_lr_grid": arm_grid,
            "selected_lr": float(best["lr"]),
            "selected_overall_nll": round(best["overall_nll"], 4),
            "selected_overall_ppl": round(best["overall_ppl"], 4),
            "selected_q4_nll": round(best["q4_nll"], 4),
            "delta_vs_frozen_reset2048_nll": round(best["overall_nll"] - dev_eu_fr_r2k["overall_nll"], 4),
            "interior_optimum_in_grid": bool(min(arm_grid) < best["lr"] < max(arm_grid)),
            "overall_nll_by_lr": {f"{x['lr']:.1e}": round(x["overall_nll"], 4) for x in rows},
        }
        print(
            f"  --> LOCKED {arm}+r2048: lr={best['lr']:.1e} (dev NLL={best['overall_nll']:.4f}, "
            f"delta vs Frozen+r2048={best['overall_nll'] - dev_eu_fr_r2k['overall_nll']:+.4f}, "
            f"interior={dev_reset_selection[f'{arm}_reset2048']['interior_optimum_in_grid']})",
            flush=True,
        )

    # Locked n=10 held-out Basque evaluation for d0_online+r2048 and rightlora_xi+r2048
    bd_rows: Dict[str, List[Dict[str, Any]]] = {"d0_online_reset2048": [], "rightlora_xi_reset2048": []}
    for td in eu_docs:
        for arm in ("d0_online", "rightlora_xi"):
            lr = selected_reset_lrs[arm]
            r = run_live_gpu_stream_reset(
                td["toks"], td["n_bytes"], model_1b, arm, lr, td["seed"], device, reset_every=2048
            )
            r["index"] = td["index"]
            r["slug"] = td["slug"]
            key = f"{arm}_reset2048"
            bd_rows[key].append(r)
            print(
                f"  [B(d) {td['index']:2d}/10] {td['slug']:25s} {key:22s} lr={lr:.1e} | "
                f"NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) Q={[round(x, 4) for x in r['q_nll']]} | "
                f"max|A|={r['max_abs_A']:.3f} fin={r['finite']} | {r['wall_time_s']:.2f}s",
                flush=True,
            )

    d0_r2k_sum = summarize_stream_runs(bd_rows["d0_online_reset2048"], locked_lr=selected_reset_lrs["d0_online"])
    rl_r2k_sum = summarize_stream_runs(bd_rows["rightlora_xi_reset2048"], locked_lr=selected_reset_lrs["rightlora_xi"])

    print(
        f"  ==> 1.3B Basque d=0+reset2048 (n=10, lr={selected_reset_lrs['d0_online']:.1e}): "
        f"NLL={d0_r2k_sum['overall_nll']['mean']:.4f} (PPL={d0_r2k_sum['overall_ppl']['mean']:.2f}) Q={d0_r2k_sum['q1_to_q4_nll_mean']}",
        flush=True,
    )
    print(
        f"  ==> 1.3B Basque RightLoRA+reset2048 (n=10, lr={selected_reset_lrs['rightlora_xi']:.1e}): "
        f"NLL={rl_r2k_sum['overall_nll']['mean']:.4f} (PPL={rl_r2k_sum['overall_ppl']['mean']:.2f}) Q={rl_r2k_sum['q1_to_q4_nll_mean']}",
        flush=True,
    )

    bd_paired: Dict[str, Any] = {}
    for mk in ("overall_nll", "overall_ppl", "h1_nll", "h2_nll", "q4_nll", "q4_ppl"):
        fr_v = [r[mk] for r in eu_fr_r2k_rows]
        d0_v = [r[mk] for r in bd_rows["d0_online_reset2048"]]
        rl_v = [r[mk] for r in bd_rows["rightlora_xi_reset2048"]]

        primary_reset_3way = {
            "rightlora_reset2048_vs_frozen_reset2048": base.paired_test_exact(rl_v, fr_v, True),
            "rightlora_reset2048_vs_d0_reset2048": base.paired_test_exact(rl_v, d0_v, True),
            "d0_reset2048_vs_frozen_reset2048": base.paired_test_exact(d0_v, fr_v, True),
        }
        base.apply_holm(primary_reset_3way, "p_ttest")
        base.apply_holm(primary_reset_3way, "p_wilcoxon")

        cross_vs_unreset = {
            "rightlora_reset2048_vs_rightlora_unreset": base.paired_test_exact(rl_v, prior_1b_eu_vals["rightlora_xi"][mk], True),
            "rightlora_reset2048_vs_tbptt_w32_unreset": base.paired_test_exact(rl_v, prior_1b_eu_vals["tbptt_w32"][mk], True),
            "d0_reset2048_vs_d0_unreset": base.paired_test_exact(d0_v, prior_1b_eu_vals["d0_online"][mk], True),
        }
        base.apply_holm(cross_vs_unreset, "p_ttest")
        base.apply_holm(cross_vs_unreset, "p_wilcoxon")

        d_rl = primary_reset_3way["rightlora_reset2048_vs_frozen_reset2048"]["mean_diff_exact"]
        d_d0 = primary_reset_3way["d0_reset2048_vs_frozen_reset2048"]["mean_diff_exact"]
        bd_paired[mk] = {
            "primary_3way_reset_holm": primary_reset_3way,
            "cross_vs_unreset_holm": cross_vs_unreset,
            "gain_ratio_rightlora_to_d0_under_reset": round(d_rl / d_d0, 4) if abs(d_d0) > 1e-9 else None,
        }

    return {
        "reset_interval_tokens": 2048,
        "resets_per_8192_stream": 3,
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "part_a_1b_basque_n10_frozen_reset2048": {
            "dev_run": dev_eu_fr_r2k,
            "summary": eu_fr_r2k_sum,
            "paired_vs_unreset_holm": ba_paired,
            "raw_runs": eu_fr_r2k_rows,
        },
        "part_b_1b_english_n6_frozen_reset2048": {
            "dev_run": dev_en_fr_r2k,
            "summary": en_fr_r2k_sum,
            "paired_vs_unreset_holm": bb_paired,
            "raw_runs": en_fr_r2k_rows,
        },
        "part_c_130m_basque_n10_frozen_reset2048": {
            "gpu_vs_prior_cpu_fp32_eu01_abs_diff": gpu_vs_cpu_diff,
            "summary": m130_fr_r2k_sum,
            "paired_vs_unreset_holm": bc_paired,
            "raw_runs": m130_fr_r2k_rows,
        },
        "part_d_1b_basque_n10_adaptive_under_reset2048": {
            "dev_lr_tuning": {
                "dev_slug": eu_dev["slug"],
                "selected_lrs": selected_reset_lrs,
                "selection_summary": dev_reset_selection,
                "raw_runs": dev_reset_runs,
            },
            "arms": {
                "frozen_reset2048": eu_fr_r2k_sum,
                "d0_online_reset2048": d0_r2k_sum,
                "rightlora_xi_reset2048": rl_r2k_sum,
            },
            "paired_statistics": bd_paired,
            "raw_runs": bd_rows,
        },
    }


# =============================================================================
# Control C: Checkpointed TBPTT Segment-Size Ablation (C_sub in {128, 256})
# =============================================================================

def make_checkpointed_sublooped_segment_fn(
    model: Dict[str, Any],
    ads: List[base.RightActionValueLoRA],
    *,
    c_inner: int = 32,
):
    """Bonus steelman: checkpoints every C_seg tokens while executing SSD in c_inner=32 sub-steps
    inside the checkpointed segment to avoid O(C_seg^2) intra-chunk matrix memory."""
    L = SPEC_1B["L"]
    d_inner, conv_dim, M, P, K = (
        SPEC_1B["d_inner"], SPEC_1B["conv_dim"], SPEC_1B["M"], SPEC_1B["P"], SPEC_1B["K"]
    )
    layers = model["layers"]
    emb_w = model["embedding"]
    norm_f_w = model["norm_f"]
    lm_head_w = model["lm_head"]

    def _seg_fn(
        inp_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
        *flat_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        C_seg = inp_ids.shape[0]
        convs = list(flat_states[:L])
        Hs = list(flat_states[L:])
        loss_sum = torch.zeros((), dtype=torch.float32, device=inp_ids.device)
        for off in range(0, C_seg, c_inner):
            sub_inp = inp_ids[off : off + c_inner]
            sub_tgt = tgt_ids[off : off + c_inner]
            C = sub_inp.shape[0]
            h = emb_w[sub_inp].float()
            res: Optional[torch.Tensor] = None
            for l in range(L):
                lw = layers[l]
                ad = ads[l]
                res = h if res is None else (res + h)
                x = base.rms_norm_fp32(res, lw["norm_w"])
                zxbcdt = F.linear(x.to(torch.bfloat16), lw["in_proj_w"])
                z = zxbcdt[:, :d_inner]
                xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim].float()
                dt_in = zxbcdt[:, d_inner + conv_dim :].float()

                conv_buf = torch.cat([convs[l][:, 1:], xBC_in.T], dim=-1)
                convs[l] = conv_buf[:, -4:].clone()
                xBC = F.silu(
                    F.conv1d(conv_buf.unsqueeze(0), lw["conv_w"], lw["conv_b"], groups=conv_dim).squeeze(0).T
                )
                x_conv = xBC[:, :d_inner].view(C, M, P)
                B_t = xBC[:, d_inner : d_inner + K]
                C_t = xBC[:, d_inner + K :]
                x_write = x_conv + ad(x)
                dt = F.softplus(dt_in + lw["dt_bias"])
                y_state, H_new = base.mamba2_ssd_chunk_differentiable(Hs[l], x_write, dt, B_t, C_t, lw["A"])
                Hs[l] = H_new
                y = y_state + lw["D"].view(1, M, 1) * x_conv
                y_gated = base.rms_norm_fp32(y.reshape(C, d_inner) * F.silu(z.float()), lw["mixer_norm_w"])
                h = F.linear(y_gated.to(torch.bfloat16), lw["out_proj_w"]).float()
            h_f = base.rms_norm_fp32(res + h, norm_f_w)
            logits = F.linear(h_f.to(torch.bfloat16), lm_head_w).float()
            loss_sum = loss_sum + F.cross_entropy(logits, sub_tgt, reduction="sum")
        return (loss_sum, *convs, *Hs)

    return _seg_fn


def run_control_c(
    dev_toks: Sequence[int],
    model_1b: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    print("\n" + "=" * 96, flush=True)
    print("=== CONTROL C: Checkpointed TBPTT Segment-Size Ablation (C_sub in {128, 256}, 48L 1.3B) ===", flush=True)
    print("=" * 96, flush=True)
    t0_all = time.perf_counter()
    toks_t = torch.tensor(dev_toks[: T_LEN + 1], dtype=torch.long, device=device)

    # Brief warmup so timings have zero cold-start bias
    ads_w = base.build_adapters(DEV_SEED, device, require_A_grad=False)
    st_w = base.init_gpu_states(device, include_xi=True)
    lg_w, hd_w = base.forward_chunk_online(toks_t[:32], model_1b, st_w, ads_w, mode="xi")
    F.cross_entropy(lg_w, toks_t[1:33]).backward()
    del ads_w, st_w, lg_w, hd_w
    clear_gpu(device)

    # Same-session RightLoRA (C=32, T=8,192) reference
    base_mib = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
    torch.cuda.reset_peak_memory_stats(device)
    ads_rl = base.build_adapters(DEV_SEED, device, require_A_grad=False)
    opt_rl = torch.optim.Adam([ad.A_r for ad in ads_rl], lr=5e-4)
    st_rl = base.init_gpu_states(device, include_xi=True, rank=RANK)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for s in range(0, T_LEN, CHUNK_SIZE):
        e = s + CHUNK_SIZE
        logits, holders = base.forward_chunk_online(toks_t[s:e], model_1b, st_rl, ads_rl, mode="xi")
        loss = F.cross_entropy(logits, toks_t[s + 1 : e + 1])
        loss.backward()
        with torch.no_grad():
            for ad, gh in zip(ads_rl, holders):
                ad.A_r.grad = gh[0]
        opt_rl.step()
        opt_rl.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    dt_rl = time.perf_counter() - t0
    rl_pk_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    rl_pk_res = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
    rl_tps = float(T_LEN) / max(dt_rl, 1e-9)
    del ads_rl, opt_rl, st_rl
    clear_gpu(device)

    rl_ref = {
        "method": "rightlora_xi_c32",
        "T": T_LEN,
        "peak_vram_allocated_mib": round(rl_pk_alloc, 2),
        "delta_vram_allocated_mib": round(max(0.0, rl_pk_alloc - base_mib), 2),
        "peak_vram_reserved_mib": round(rl_pk_res, 2),
        "wall_time_s": round(dt_rl, 4),
        "tok_per_s": round(rl_tps, 2),
        "prior_reported_vram_mib": 3182.77,
        "prior_reported_tok_per_s": 549.13,
    }
    print(
        f"  [Same-Session RightLoRA C=32 T=8192] alloc={rl_pk_alloc:.1f} MiB, res={rl_pk_res:.1f} MiB | "
        f"{rl_tps:.1f} tok/s ({dt_rl:.2f}s)",
        flush=True,
    )

    # Helper to benchmark one checkpointed ladder
    def _bench_ckpt_point(w_win: int, c_sub: int, subloop_c_inner: Optional[int] = None) -> Dict[str, Any]:
        assert w_win % c_sub == 0
        clear_gpu(device)
        b_mib = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
        torch.cuda.reset_peak_memory_stats(device)

        ads = base.build_adapters(DEV_SEED, device, require_A_grad=True)
        opt = torch.optim.Adam([ad.A_r for ad in ads], lr=5e-4)
        st_init = base.init_gpu_states(device, include_xi=False)
        flat_states: Tuple[torch.Tensor, ...] = (
            tuple(st["conv"] for st in st_init) + tuple(st["H"] for st in st_init)
        )
        del st_init
        if subloop_c_inner is None:
            chunk_fn = en_ckpt.make_checkpointed_chunk_fn(model_1b, ads)
            method_name = f"tbptt_checkpointed_c{c_sub}"
        else:
            chunk_fn = make_checkpointed_sublooped_segment_fn(model_1b, ads, c_inner=subloop_c_inner)
            method_name = f"tbptt_checkpointed_c{c_sub}_inner{subloop_c_inner}"

        loss_acc = None
        out_t = None
        try:
            torch.cuda.synchronize(device)
            t_s = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), dtype=torch.float32, device=device)
            for off in range(0, w_win, c_sub):
                s = off
                e = s + c_sub
                out_t = ckpt_utils.checkpoint(
                    chunk_fn,
                    toks_t[s:e],
                    toks_t[s + 1 : e + 1],
                    *flat_states,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
                loss_acc = loss_acc + out_t[0] / float(w_win)
                if off + c_sub < w_win:
                    flat_states = out_t[1:]
                else:
                    flat_states = tuple(t.detach() for t in out_t[1:])
                out_t = None
            loss_acc.backward()
            loss_acc = None
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            dt_s = time.perf_counter() - t_s
            pk_a = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            pk_r = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
            tps = float(w_win) / max(dt_s, 1e-9)
            entry = {
                "method": method_name,
                "w": int(w_win),
                "c_sub": int(c_sub),
                "c_inner": int(subloop_c_inner) if subloop_c_inner is not None else int(c_sub),
                "n_segments": int(w_win // c_sub),
                "use_reentrant": False,
                "oom": False,
                "base_vram_allocated_mib": round(b_mib, 2),
                "peak_vram_allocated_mib": round(pk_a, 2),
                "delta_vram_allocated_mib": round(max(0.0, pk_a - b_mib), 2),
                "peak_vram_reserved_mib": round(pk_r, 2),
                "wall_time_s": round(dt_s, 4),
                "tok_per_s": round(tps, 2),
                "rightlora_speedup_vs_ckpt_x": round(rl_tps / max(tps, 1e-9), 3),
                "ckpt_to_rightlora_vram_ratio_x": round(pk_a / max(rl_pk_alloc, 1e-9), 3),
                "rightlora_speedup_vs_prior549_x": round(549.13 / max(tps, 1e-9), 3),
                "ckpt_to_prior3183_vram_ratio_x": round(pk_a / 3182.77, 3),
            }
            print(
                f"  [{method_name:28s} w={w_win:4d}] alloc={pk_a:8.1f} MiB (delta={entry['delta_vram_allocated_mib']:8.1f} MiB), "
                f"res={pk_r:8.1f} MiB | {tps:6.1f} tok/s ({dt_s:5.2f}s) | "
                f"RL {entry['rightlora_speedup_vs_ckpt_x']:.2f}x faster, {entry['ckpt_to_rightlora_vram_ratio_x']:.2f}x less VRAM",
                flush=True,
            )
            return entry
        except torch.cuda.OutOfMemoryError as e:
            pk_a = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            pk_r = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
            entry = {
                "method": method_name,
                "w": int(w_win),
                "c_sub": int(c_sub),
                "c_inner": int(subloop_c_inner) if subloop_c_inner is not None else int(c_sub),
                "n_segments": int(w_win // c_sub),
                "use_reentrant": False,
                "oom": True,
                "oom_cap_gib": VRAM_CAP_GIB,
                "peak_vram_allocated_before_oom_mib": round(pk_a, 2),
                "peak_vram_reserved_before_oom_mib": round(pk_r, 2),
                "oom_message": str(e)[:280],
            }
            print(
                f"  [{method_name:28s} w={w_win:4d}] OOM (> {VRAM_CAP_GIB:.1f} GiB cap; "
                f"peak_before_oom={pk_a:.1f} MiB alloc / {pk_r:.1f} MiB res)!",
                flush=True,
            )
            return entry
        finally:
            del loss_acc, out_t, ads, opt, flat_states, chunk_fn
            clear_gpu(device)

    w_grid = [512, 2048, 4096, 8192]
    ladders: Dict[str, List[Dict[str, Any]]] = {}
    for c_sub in (128, 256):
        rows_c: List[Dict[str, Any]] = []
        hit_oom = False
        for w_win in w_grid:
            if hit_oom:
                rows_c.append(
                    {
                        "method": f"tbptt_checkpointed_c{c_sub}",
                        "w": int(w_win),
                        "c_sub": int(c_sub),
                        "oom": True,
                        "skipped_after_prior_oom": True,
                        "oom_cap_gib": VRAM_CAP_GIB,
                    }
                )
                continue
            ent = _bench_ckpt_point(w_win, c_sub, subloop_c_inner=None)
            rows_c.append(ent)
            if ent["oom"]:
                hit_oom = True
        ladders[f"c_sub_{c_sub}"] = rows_c

    # Bonus steelman: C_seg=256 with c_inner=32 inside checkpoint at w=8192 (eliminates C^2 SSD overhead!)
    print("  --- Bonus Steelman: C_seg=256 with internal c_inner=32 SSD loop at w in {4096, 8192} ---", flush=True)
    steelman_256_inner32 = [
        _bench_ckpt_point(4096, 256, subloop_c_inner=32),
        _bench_ckpt_point(8192, 256, subloop_c_inner=32),
    ]

    del toks_t
    clear_gpu(device)

    return {
        "vram_cap_gib": VRAM_CAP_GIB,
        "w_grid": w_grid,
        "rightlora_c32_same_session_ref": rl_ref,
        "c_sub_128_direct": ladders["c_sub_128"],
        "c_sub_256_direct": ladders["c_sub_256"],
        "c_sub_256_inner32_steelman": steelman_256_inner32,
        "analytical_boundary_state_mib_per_segment": round(
            (SPEC_1B["L"] * (SPEC_1B["M"] * SPEC_1B["P"] * SPEC_1B["K"] + SPEC_1B["conv_dim"] * 4) * 4) / (1024.0 ** 2),
            2,
        ),
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
    }


# =============================================================================
# Control D: Uncheckpointed TBPTT-w128 (C_sub=32) Accuracy on 1.3B Basque n=10
# =============================================================================

def run_live_gpu_stream_tbptt_w(
    toks: Sequence[int],
    n_bytes: int,
    model: Dict[str, Any],
    w_win: int,
    lr: float,
    seed: int,
    device: torch.device,
    *,
    c_sub: int = CHUNK_SIZE,
    grad_clip: float = GRAD_CLIP,
) -> Dict[str, Any]:
    """Run exact uncheckpointed sub-chunked TBPTT-w (e.g. w=128, C_sub=32, accum=w) on 48L 1.3B."""
    T_actual = len(toks) - 1
    assert T_actual % w_win == 0 and w_win % c_sub == 0

    clear_gpu(device)
    base_alloc_mib = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
    torch.cuda.reset_peak_memory_stats(device)

    toks_t = torch.tensor(toks, dtype=torch.long, device=device)
    ads = base.build_adapters(
        seed=seed, device=device, rank=RANK, alpha=ALPHA, init_A_std=0.0, require_A_grad=True
    )
    opt = torch.optim.Adam([ad.A_r for ad in ads], lr=lr)
    states = base.init_gpu_states(device, include_xi=False)

    losses_gpu = torch.empty((T_actual,), dtype=torch.float32, device=device)
    pre_clip_norms: List[float] = []
    clipped_steps = 0
    n_adam_steps = 0
    all_finite = True

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for w_start in range(0, T_actual, w_win):
        opt.zero_grad(set_to_none=True)
        loss_acc = torch.zeros((), dtype=torch.float32, device=device)
        for off in range(0, w_win, c_sub):
            s = w_start + off
            e = s + c_sub
            logits = base.forward_chunk_tbptt(toks_t[s:e], model, states, ads)
            l_vec = F.cross_entropy(logits, toks_t[s + 1 : e + 1], reduction="none")
            losses_gpu[s:e] = l_vec.detach()
            loss_acc = loss_acc + l_vec.sum() / float(w_win)
        loss_acc.backward()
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

    metrics = compute_loss_trajectory_metrics(losses_cpu, n_bytes=n_bytes)
    metrics.update(
        {
            "arm": f"tbptt_w{w_win}",
            "w": int(w_win),
            "c_sub": int(c_sub),
            "accum": int(w_win),
            "lr": float(lr),
            "seed": int(seed),
            "n_adam_steps": int(n_adam_steps),
            "clip_frac": float(clipped_steps) / float(max(1, n_adam_steps)),
            "mean_pre_clip_grad_norm": float(np.mean(pre_clip_norms)) if pre_clip_norms else 0.0,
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


def run_control_d(
    eu_dev: Dict[str, Any],
    eu_docs: List[Dict[str, Any]],
    model_1b: Dict[str, Any],
    device: torch.device,
    control_b_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    print("\n" + "=" * 96, flush=True)
    print("=== CONTROL D: Uncheckpointed TBPTT-w128 (C_sub=32) Accuracy on 1.3B Basque n=10 ===", flush=True)
    print("=" * 96, flush=True)
    t0_all = time.perf_counter()

    lr_base = [1e-3, 1.5e-3, 2e-3, 3e-3]
    lr_up = [5e-3, 1e-2]
    lr_dn = [5e-4, 2e-4]

    dev_rows: List[Dict[str, Any]] = []
    tested_lrs: List[float] = []

    def _eval_dev(lr_val: float, tag: str = "") -> Dict[str, Any]:
        r = run_live_gpu_stream_tbptt_w(
            eu_dev["toks"], eu_dev["n_bytes"], model_1b, 128, lr_val, DEV_SEED, device, c_sub=CHUNK_SIZE
        )
        dev_rows.append(r)
        tested_lrs.append(float(lr_val))
        print(
            f"  [DEV tbptt_w128{tag}] lr={lr_val:.1e} | NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) "
            f"Q={[round(x, 4) for x in r['q_nll']]} | VRAM={r['peak_vram_allocated_mib']:.1f} MiB | "
            f"{r['wall_time_s']:.2f}s ({r['tok_per_s']:.1f} t/s) max|A|={r['max_abs_A']:.3f} fin={r['finite']}",
            flush=True,
        )
        return r

    for lr in lr_base:
        _eval_dev(lr)
    for lr_u in lr_up:
        fin = [x for x in dev_rows if x["finite"]]
        cur_best = min(fin, key=lambda x: (x["overall_nll"], x["q4_nll"]))
        if cur_best["lr"] < max(tested_lrs) - 1e-12:
            break
        _eval_dev(lr_u, tag=" +UP")
    for lr_d in lr_dn:
        fin = [x for x in dev_rows if x["finite"]]
        cur_best = min(fin, key=lambda x: (x["overall_nll"], x["q4_nll"]))
        if cur_best["lr"] > min(tested_lrs) + 1e-12:
            break
        _eval_dev(lr_d, tag=" +DN")

    dev_rows.sort(key=lambda x: x["lr"])
    fin_rows = [x for x in dev_rows if x["finite"]]
    assert fin_rows, "All TBPTT-w128 dev LRs diverged!"
    best = min(fin_rows, key=lambda x: (x["overall_nll"], x["q4_nll"]))
    sel_lr = float(best["lr"])
    eval_grid = [float(x["lr"]) for x in dev_rows]
    dev_sel = {
        "selection_criterion": "lowest_dev_overall_nll",
        "base_lr_grid": lr_base,
        "evaluated_lr_grid": eval_grid,
        "selected_lr": sel_lr,
        "selected_overall_nll": round(best["overall_nll"], 4),
        "selected_overall_ppl": round(best["overall_ppl"], 4),
        "selected_q4_nll": round(best["q4_nll"], 4),
        "interior_optimum_in_grid": bool(min(eval_grid) < sel_lr < max(eval_grid)),
        "overall_nll_by_lr": {f"{x['lr']:.1e}": round(x["overall_nll"], 4) for x in dev_rows},
    }
    print(
        f"  --> LOCKED tbptt_w128: lr={sel_lr:.1e} (dev NLL={best['overall_nll']:.4f}, "
        f"interior={dev_sel['interior_optimum_in_grid']})",
        flush=True,
    )

    # Locked held-out n=10 Basque evaluation
    test_rows: List[Dict[str, Any]] = []
    for td in eu_docs:
        r = run_live_gpu_stream_tbptt_w(
            td["toks"], td["n_bytes"], model_1b, 128, sel_lr, td["seed"], device, c_sub=CHUNK_SIZE
        )
        r["index"] = td["index"]
        r["slug"] = td["slug"]
        test_rows.append(r)
        print(
            f"  [D {td['index']:2d}/10] {td['slug']:25s} tbptt_w128 lr={sel_lr:.1e} | "
            f"NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) Q={[round(x, 4) for x in r['q_nll']]} | "
            f"VRAM={r['peak_vram_allocated_mib']:.1f} MiB | {r['wall_time_s']:.2f}s ({r['tok_per_s']:.1f} t/s) fin={r['finite']}",
            flush=True,
        )

    w128_sum = summarize_stream_runs(test_rows, locked_lr=sel_lr)
    print(
        f"  ==> 1.3B Basque TBPTT-w128 (n=10, lr={sel_lr:.1e}): "
        f"NLL={w128_sum['overall_nll']['mean']:.4f} +/- {w128_sum['overall_nll']['ci95_half']:.4f} "
        f"(PPL={w128_sum['overall_ppl']['mean']:.2f}) | H2={w128_sum['h2_nll']['mean']:.4f} "
        f"Q4={w128_sum['q4_nll']['mean']:.4f} (PPL={w128_sum['q4_ppl']['mean']:.2f}) | "
        f"VRAM={w128_sum['peak_vram_allocated_mib']['mean']:.1f} MiB | {w128_sum['tok_per_s']['mean']:.1f} tok/s",
        flush=True,
    )

    # Paired stats vs prior RightLoRA, TBPTT-w32, d=0, TBPTT-w4, Frozen (+ Control B reset controls if available)
    prior_1b_eu = json.load(open(PRIOR_1B_EU_PATH, "r", encoding="utf-8"))
    eu_slugs = [d["slug"] for d in eu_docs]
    mkeys = ["overall_nll", "overall_ppl", "h1_nll", "h2_nll", "h2_ppl", "q4_nll", "q4_ppl"]
    prior_vals = _extract_prior_metric_lists(
        prior_1b_eu["raw_held_out_runs"],
        ["frozen", "d0_online", "tbptt_w4", "tbptt_w32", "rightlora_xi"],
        eu_slugs,
        mkeys,
    )

    paired_stats: Dict[str, Any] = {}
    for mk in ("overall_nll", "overall_ppl", "h2_nll", "q4_nll", "q4_ppl"):
        w128_v = [r[mk] for r in test_rows]
        fam = {
            "tbptt_w128_vs_rightlora_xi": base.paired_test_exact(w128_v, prior_vals["rightlora_xi"][mk], True),
            "tbptt_w128_vs_tbptt_w32": base.paired_test_exact(w128_v, prior_vals["tbptt_w32"][mk], True),
            "tbptt_w128_vs_d0_online": base.paired_test_exact(w128_v, prior_vals["d0_online"][mk], True),
            "tbptt_w128_vs_tbptt_w4": base.paired_test_exact(w128_v, prior_vals["tbptt_w4"][mk], True),
            "tbptt_w128_vs_frozen": base.paired_test_exact(w128_v, prior_vals["frozen"][mk], True),
        }
        base.apply_holm(fam, "p_ttest")
        base.apply_holm(fam, "p_wilcoxon")
        entry_mk: Dict[str, Any] = {"primary_5way_holm": fam}

        if control_b_data is not None:
            fr_r2k_rows = control_b_data["part_a_1b_basque_n10_frozen_reset2048"]["raw_runs"]
            rl_r2k_rows = control_b_data["part_d_1b_basque_n10_adaptive_under_reset2048"]["raw_runs"]["rightlora_xi_reset2048"]
            vs_reset = {
                "tbptt_w128_vs_frozen_reset2048": base.paired_test_exact(w128_v, [r[mk] for r in fr_r2k_rows], True),
                "tbptt_w128_vs_rightlora_reset2048": base.paired_test_exact(w128_v, [r[mk] for r in rl_r2k_rows], True),
            }
            base.apply_holm(vs_reset, "p_ttest")
            base.apply_holm(vs_reset, "p_wilcoxon")
            entry_mk["vs_control_b_reset2048_holm"] = vs_reset

        paired_stats[mk] = entry_mk

    return {
        "w": 128,
        "c_sub": CHUNK_SIZE,
        "accum": 128,
        "n_adam_steps_per_stream": T_LEN // 128,
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "dev_lr_tuning": {
            "dev_slug": eu_dev["slug"],
            "selection_summary": dev_sel,
            "raw_runs": dev_rows,
        },
        "held_out_n10_summary": w128_sum,
        "paired_statistics": paired_stats,
        "raw_held_out_runs": test_rows,
    }


# =============================================================================
# Main Orchestrator
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Round 2 Reviewer-2 Control Suite (Controls A-D)")
    parser.add_argument(
        "--controls",
        type=str,
        default="A,B,C,D",
        help="Comma-separated subset of controls to run (default: A,B,C,D)",
    )
    args = parser.parse_args()
    selected = [c.strip().upper() for c in args.controls.split(",") if c.strip()]

    t_global = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    tot_gib = props.total_memory / (1024.0 ** 3)
    cap_frac = min(0.95, VRAM_CAP_GIB / tot_gib)
    torch.cuda.set_per_process_memory_fraction(cap_frac, device=0)

    sha_start = base.verify_protocol_sha256()
    print(f"[Lock] 6/6 frozen src/rightlora/ SHA-256 VERIFIED ({sha_start['protocol_id']})", flush=True)
    print(
        f"[GPU ] {torch.cuda.get_device_name(device)} | PyTorch={torch.__version__} | "
        f"VRAM={tot_gib:.2f} GiB | Enforced Cap={cap_frac * tot_gib:.2f} GiB | Controls={selected}",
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
    payload = load_or_init_payload(env_info, sha_start)

    # Load corpora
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

    en_dev, en_docs, _ = en_ckpt.load_and_verify_english_corpus(tok)
    assert len(en_docs) == 6
    print(f"[Data] Basque (dev + n=10) and English (dev + n=6) loaded & verified.", flush=True)

    # Control A (runs with its own fp32/bf16 loads so GPU memory stays clean!)
    if "A" in selected:
        res_a = run_control_a(tok, eu_docs, device)
        save_payload_incremental(payload, "control_a_hf_mamba2_parity", res_a)

    # Load live mixed-precision 48L Mamba-2-1.3B once for Controls B, C, D
    model_1b = None
    if any(c in selected for c in ("B", "C", "D")):
        clear_gpu(device)
        model_1b = base.load_mamba2_1b_gpu_mixed(device)
        print(
            f"\n[Model] Loaded live Mamba-2-1.3B (bf16 weights + fp32 states) in {model_1b['load_s']:.2f}s "
            f"| static VRAM={model_1b['weights_vram_mib']:.1f} MiB",
            flush=True,
        )

    if "B" in selected:
        assert model_1b is not None
        res_b = run_control_b(tok, eu_dev, eu_docs, en_dev, en_docs, model_1b, device)
        save_payload_incremental(payload, "control_b_periodic_state_reset_2048", res_b)

    if "C" in selected:
        assert model_1b is not None
        res_c = run_control_c(eu_dev["toks"], model_1b, device)
        save_payload_incremental(payload, "control_c_ckpt_tbptt_segment_ablation", res_c)

    if "D" in selected:
        assert model_1b is not None
        res_d = run_control_d(
            eu_dev,
            eu_docs,
            model_1b,
            device,
            control_b_data=payload.get("control_b_periodic_state_reset_2048"),
        )
        save_payload_incremental(payload, "control_d_tbptt_w128_1b_basque", res_d)

    sha_end = base.verify_protocol_sha256()
    assert sha_end["all_verified"]
    payload["protocol_verification_end"] = sha_end
    payload["sha256_6_of_6_intact"] = True
    payload["last_run_wall_seconds"] = round(time.perf_counter() - t_global, 2)
    base._atomic_write_json(OUT_PATH, payload)
    print(f"\n[ALL SELECTED CONTROLS {selected} COMPLETE in {payload['last_run_wall_seconds']:.1f}s] Saved -> {OUT_PATH}", flush=True)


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

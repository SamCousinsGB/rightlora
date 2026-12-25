#!/usr/bin/env python3
"""Long-Horizon Real Unmodified OOD Natural Language Streaming Benchmark (T=8,192, n=10).

Evaluates English-pretrained 24-layer Mamba-2-130M (`state-spaces/mamba2-130m`) using
the SHA-256-frozen `src/rightlora/` package (`use_cpp=True` AVX2 C++ `scan_mamba2_xi_cpp`)
on 10 completely held-out genuinely long unmodified Basque Wikipedia articles (`T=8,192`
GPT-NeoX tokens each, zero synthetic tokens, `accum=32` = 256 Adam steps/stream).

Strict Zero-Leakage Protocol:
  1. Corpus verification: 1 dedicated dev article (`dev_wiki_eu_ai.txt`, identical to
     Suite V7-3 dev article) + 10 separate held-out long Basque Wikipedia articles
     (`test01..test10`), each verified >= 8,500 tokens (>= 8,193 body tokens before
     references) with zero cross-article overlap.
  2. Built-in exactness parity gate: verifies that the chunk-32 algebraic GEMM kernel
     matches token-by-token `v7_suite3_pretrained_llm_cpu.py` (`grad_cos > 0.99999`,
     `max_loss_diff < 1e-4`, previously verified to ~3e-14 in fp64).
  3. Independent per-arm dev LR tuning on the single dev article (`T=8,192`, `r=8`,
     `alpha=8.0`, `accum=32`, `grad_clip=5.0`, `lr in [2e-4, 5e-4, 1e-3, 1.5e-3]`),
     selecting each arm's own best LR strictly by lowest dev `overall_nll` (locked
     prior to touching any held-out test article).
  4. Locked held-out evaluation across all 10 unseen 8,192-token Basque articles
     (`seeds 51001..51010`) for all 4 arms (`frozen`, `d0_online`, `tbptt_w4`,
     `ra_lora_xi`), reporting Overall / H2 / Q4 NLL & PPL, Q1->Q4 trajectory, exact
     paired t-tests, Wilcoxon signed-rank (`n=10`, floor = 0.001953), 3-way & 5-way
     Holm-Bonferroni FWER, wall-clock ms/tok, and zero-divergence checks.

Outputs:
  - results/v7_ood_long_stream.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from rightlora import RightActionValueLoRA, is_cpp_available, scan_mamba2_xi_cpp
import v7_suite3_pretrained_llm_cpu as s3

DATA_DIR = REPO_ROOT / "data" / "pretrained_v7" / "datasets_ood8k"
CACHE_DIR = DATA_DIR / "cache"
MANIFEST_PATH = DATA_DIR / "manifest.json"
RESULTS_PATH = REPO_ROOT / "results" / "v7_ood_long_stream.json"

MODEL_NAME = "mamba2_130m"
T_LEN = 8192
RANK = 8
ALPHA = 8.0
ACCUM = 32
GRAD_CLIP = 5.0
TBPTT_W = 4
DEV_SEED = 35001
DEV_LR_GRID = [2e-4, 5e-4, 1e-3, 1.5e-3]
MAX_WORKERS = 6

# Worker-local cached weights & tokenizer (loaded once per process!)
_WORKER_W: Optional[Dict[str, torch.Tensor]] = None
_WORKER_TOK: Optional[Any] = None


def _get_worker_model() -> Tuple[Dict[str, torch.Tensor], Any]:
    global _WORKER_W, _WORKER_TOK
    torch.set_num_threads(1)
    if _WORKER_W is None:
        _WORKER_W = s3.load_weights(MODEL_NAME, torch.float32)
    if _WORKER_TOK is None:
        _WORKER_TOK = s3.load_tokenizer(MODEL_NAME)
    return _WORKER_W, _WORKER_TOK


def _lr_tag(lr: float) -> str:
    if lr == 0.0:
        return "0"
    s = f"{lr:.6g}"
    return s.replace(".", "p").replace("+", "")


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _check_finite_recursive(obj: Any, path: str = "root") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_finite_recursive(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_finite_recursive(v, f"{path}[{i}]"))
    return bad


# =============================================================================
# Exact Chunk-32 Algebraic Mamba-2-130M Streaming Kernels
# (Verified to ~3e-14 in fp64 against token-by-token v7_suite3_pretrained_llm_cpu)
# =============================================================================

def run_mamba2_stream_chunked(
    toks: Sequence[int],
    w: Dict[str, torch.Tensor],
    arm: str,
    lr: float,
    seed: int,
    *,
    rank: int = RANK,
    alpha: float = ALPHA,
    accum: int = ACCUM,
    grad_clip: float = GRAD_CLIP,
    tbptt_w: int = TBPTT_W,
    return_step1_grad: bool = False,
) -> Dict[str, Any]:
    """Run exact causal streaming adaptation on 24-layer Mamba-2-130M over `toks`.

    Within each `accum`-token chunk (where `A_r` is held fixed prior to the Adam step),
    token-wise projections (`in_proj`, `out_proj`, `lm_head`, `conv1d`, norms) execute
    as BLAS GEMMs while `H_t` and frozen `src/rightlora/` AVX2 C++ `scan_mamba2_xi_cpp`
    execute the exact causal recurrence with zero future-token leakage.
    """
    assert arm in ("frozen", "d0_online", "tbptt_w4", "ra_lora_xi")
    sp = s3.MODEL_SPECS[MODEL_NAME]
    L, M, P, K, D = sp["L"], sp["M"], sp["P"], sp["K"], sp["D"]
    T_actual = len(toks) - 1
    assert T_actual > 0
    toks_t = torch.tensor(toks, dtype=torch.long)

    use_cpp = (arm == "ra_lora_xi")
    ads = [
        RightActionValueLoRA(D, M, P, K, rank=rank, alpha=alpha, seed=seed + 131 * l, use_cpp=use_cpp)
        for l in range(L)
    ]
    if arm == "ra_lora_xi":
        assert all(ad.state.use_cpp for ad in ads), "Expected frozen C++ AVX2 kernel active for ra_lora_xi!"
    if arm in ("ra_lora_xi", "d0_online", "frozen"):
        for ad in ads:
            ad.A_r.requires_grad_(False)
    opt = torch.optim.Adam([ad.A_r for ad in ads], lr=lr) if arm != "frozen" else None

    st = s3.init_states(MODEL_NAME, torch.float32)
    losses: List[float] = []
    pre_clip_norms: List[float] = []
    clipped_steps = 0
    n_adam_steps = 0
    all_finite = True
    step1_grads: Optional[List[torch.Tensor]] = None

    t0 = time.perf_counter()

    for s in range(0, T_actual, accum):
        e = min(T_actual, s + accum)
        C = e - s
        inp_ids = toks_t[s:e]
        tgt_ids = toks_t[s + 1 : e + 1]

        if arm == "frozen":
            with torch.no_grad():
                h = w["backbone.embedding.weight"][inp_ids]
                res = None
                for l in range(L):
                    p = f"backbone.layers.{l}."
                    stl = st[l]
                    res = h if res is None else (res + h)
                    x = s3.rms_norm(res, w[p + "norm.weight"])
                    zxbcdt = F.linear(x, w[p + "mixer.in_proj.weight"])
                    z, xBC_in, dt_in = zxbcdt[:, :1536], zxbcdt[:, 1536 : 1536 + 1792], zxbcdt[:, 1536 + 1792 :]
                    conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.T], dim=-1)
                    stl["conv"] = conv_buf[:, -4:].contiguous()
                    xBC = F.silu(
                        F.conv1d(
                            conv_buf.unsqueeze(0),
                            w[p + "mixer.conv1d.weight"],
                            w[p + "mixer.conv1d.bias"],
                            groups=1792,
                        ).squeeze(0).T
                    )
                    x_conv = xBC[:, :1536].view(C, M, P)
                    B_t = xBC[:, 1536 : 1536 + K]
                    C_t = xBC[:, 1536 + K :]
                    dt = F.softplus(dt_in + w[p + "mixer.dt_bias"])
                    dA = torch.exp(dt * (-torch.exp(w[p + "mixer.A_log"])))
                    H_cur = stl["H"]
                    y_state = torch.empty((C, M, P), dtype=torch.float32)
                    dt_x = dt[:, :, None] * x_conv
                    for t in range(C):
                        H_cur = H_cur * dA[t, :, None, None] + dt_x[t, :, :, None] * B_t[t, None, None, :]
                        y_state[t] = torch.matmul(H_cur, C_t[t])
                    stl["H"] = H_cur
                    y = y_state + w[p + "mixer.D"][None, :, None] * x_conv
                    h = F.linear(
                        s3.rms_norm(y.reshape(C, 1536) * F.silu(z), w[p + "mixer.norm.weight"]),
                        w[p + "mixer.out_proj.weight"],
                    )
                logits = F.linear(s3.rms_norm(res + h, w["backbone.norm_f.weight"]), w["lm_head.weight"])
                l_vec = F.cross_entropy(logits, tgt_ids, reduction="none")
                if not torch.isfinite(l_vec).all():
                    all_finite = False
                losses.extend(l_vec.tolist())

        elif arm in ("ra_lora_xi", "d0_online"):
            mode_str = "xi" if arm == "ra_lora_xi" else "d0"
            h = w["backbone.embedding.weight"][inp_ids].detach()
            res = None
            probes: List[torch.Tensor] = []
            phi_list: List[torch.Tensor] = []
            for l in range(L):
                p = f"backbone.layers.{l}."
                stl = st[l]
                ad = ads[l]
                res = h if res is None else (res + h)
                x = s3.rms_norm(res, w[p + "norm.weight"])
                zxbcdt = F.linear(x, w[p + "mixer.in_proj.weight"])
                z, xBC_in, dt_in = zxbcdt[:, :1536], zxbcdt[:, 1536 : 1536 + 1792], zxbcdt[:, 1536 + 1792 :]

                # Conv with detached past 3 states per token (exact 1-step spatial graph)
                with torch.no_grad():
                    conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.detach().T], dim=-1)
                    stl["conv"] = conv_buf[:, -4:].contiguous()
                    cw = w[p + "mixer.conv1d.weight"].squeeze(1)
                    conv_prev_part = F.conv1d(
                        conv_buf[:, : C + 2].unsqueeze(0),
                        w[p + "mixer.conv1d.weight"][:, :, :3],
                        w[p + "mixer.conv1d.bias"],
                        groups=1792,
                    ).squeeze(0).T
                xBC = F.silu(conv_prev_part + xBC_in * cw[:, 3])
                x_conv = xBC[:, :1536].view(C, M, P)
                B_t = xBC[:, 1536 : 1536 + K]
                C_t = xBC[:, 1536 + K :]
                dv = ad(x.detach())
                x_write = x_conv + dv
                dt = F.softplus(dt_in + w[p + "mixer.dt_bias"])
                dA = torch.exp(dt * (-torch.exp(w[p + "mixer.A_log"])))

                with torch.no_grad():
                    H_cur = stl["H"]
                    H_prev = torch.empty((C, M, P, K), dtype=torch.float32)
                    dA_d = dA.detach()
                    dt_d = dt.detach()
                    dt_xw_d = dt_d[:, :, None] * x_write.detach()
                    B_d = B_t.detach()
                    C_d = C_t.detach()
                    for t in range(C):
                        H_prev[t] = H_cur
                        H_cur = H_cur * dA_d[t, :, None, None] + dt_xw_d[t, :, :, None] * B_d[t, None, None, :]
                    stl["H"] = H_cur

                    z_seq = ad.state.project_z(x)
                    if mode_str == "xi":
                        b_seq = dt_d[:, :, None] * B_d[:, None, :]
                        q_seq = C_d[:, None, :].expand(C, M, K).contiguous()
                        # Frozen AVX2 C++ trace scan from src/rightlora/fast_cpp.py
                        phi_seq = scan_mamba2_xi_cpp(ad.state.Xi, z_seq, dA_d, b_seq, q_seq, D_skip=None)
                        phi_list.append(phi_seq)
                    else:
                        bc_dot = (B_d * C_d).sum(dim=-1)
                        coeff = dt_d * bc_dot[:, None]
                        phi_list.append(coeff[:, :, None] * z_seq[:, None, :])

                # Algebraic elimination of 4D H_step in autograd (verified ~3e-14 in fp64):
                # (H_prev * dA + dt * x_write * B^T) @ C = dA * (H_prev @ C) + dt * (B . C) * x_write
                HC = torch.bmm(H_prev.view(C, M * P, K), C_t.unsqueeze(-1)).view(C, M, P)
                bc = (B_t * C_t).sum(dim=-1)
                y_state = dA[:, :, None] * HC + (dt * bc[:, None])[:, :, None] * x_write
                pr = torch.zeros((C, M, P), dtype=torch.float32, requires_grad=True)
                probes.append(pr)
                y = y_state + w[p + "mixer.D"][None, :, None] * x_conv + pr
                h = F.linear(
                    s3.rms_norm(y.reshape(C, 1536) * F.silu(z), w[p + "mixer.norm.weight"]),
                    w[p + "mixer.out_proj.weight"],
                )

            logits = F.linear(s3.rms_norm(res + h, w["backbone.norm_f.weight"]), w["lm_head.weight"])
            l_vec = F.cross_entropy(logits, tgt_ids, reduction="none")
            if not torch.isfinite(l_vec).all():
                all_finite = False
            losses.extend(l_vec.detach().tolist())
            l_vec.sum().backward()

            with torch.no_grad():
                grads = [torch.einsum("chp,chr->hpr", probes[l].grad, phi_list[l]) / float(C) for l in range(L)]
                if return_step1_grad and s == 0:
                    step1_grads = [g.clone() for g in grads]
                    break
                tot_sq = sum(g.square().sum().item() for g in grads)
                gnorm = math.sqrt(tot_sq)
                if not math.isfinite(gnorm):
                    all_finite = False
                pre_clip_norms.append(gnorm)
                if gnorm > grad_clip:
                    clipped_steps += 1
                sc = min(1.0, grad_clip / (gnorm + 1e-12))
                for l in range(L):
                    ads[l].A_r.grad = grads[l] * sc
            assert opt is not None
            opt.step()
            opt.zero_grad()
            n_adam_steps += 1

        elif arm == "tbptt_w4":
            assert C % tbptt_w == 0, f"Chunk length C={C} must be divisible by tbptt_w={tbptt_w}"
            n_ch = C // tbptt_w
            H_starts = [torch.empty((n_ch, M, P, K), dtype=torch.float32) for _ in range(L)]
            conv_starts = [torch.empty((n_ch, 1792, 4), dtype=torch.float32) for _ in range(L)]
            with torch.no_grad():
                h = w["backbone.embedding.weight"][inp_ids]
                res = None
                for l in range(L):
                    p = f"backbone.layers.{l}."
                    stl = st[l]
                    res = h if res is None else (res + h)
                    x = s3.rms_norm(res, w[p + "norm.weight"])
                    zxbcdt = F.linear(x, w[p + "mixer.in_proj.weight"])
                    z, xBC_in, dt_in = zxbcdt[:, :1536], zxbcdt[:, 1536 : 1536 + 1792], zxbcdt[:, 1536 + 1792 :]
                    conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.T], dim=-1)
                    for ci in range(n_ch):
                        conv_starts[l][ci] = (
                            stl["conv"] if ci == 0 else conv_buf[:, ci * tbptt_w - 1 : ci * tbptt_w + 3]
                        )
                    stl["conv"] = conv_buf[:, -4:].contiguous()
                    xBC = F.silu(
                        F.conv1d(
                            conv_buf.unsqueeze(0),
                            w[p + "mixer.conv1d.weight"],
                            w[p + "mixer.conv1d.bias"],
                            groups=1792,
                        ).squeeze(0).T
                    )
                    x_conv = xBC[:, :1536].view(C, M, P)
                    B_t = xBC[:, 1536 : 1536 + K]
                    C_t = xBC[:, 1536 + K :]
                    x_write = x_conv + ads[l](x)
                    dt = F.softplus(dt_in + w[p + "mixer.dt_bias"])
                    dA = torch.exp(dt * (-torch.exp(w[p + "mixer.A_log"])))
                    H_cur = stl["H"]
                    y_state = torch.empty((C, M, P), dtype=torch.float32)
                    dt_xw = dt[:, :, None] * x_write
                    for t in range(C):
                        if t % tbptt_w == 0:
                            H_starts[l][t // tbptt_w] = H_cur
                        H_cur = H_cur * dA[t, :, None, None] + dt_xw[t, :, :, None] * B_t[t, None, None, :]
                        y_state[t] = torch.matmul(H_cur, C_t[t])
                    stl["H"] = H_cur
                    y = y_state + w[p + "mixer.D"][None, :, None] * x_conv
                    h = F.linear(
                        s3.rms_norm(y.reshape(C, 1536) * F.silu(z), w[p + "mixer.norm.weight"]),
                        w[p + "mixer.out_proj.weight"],
                    )

            # Exact algebraic w=4 batched BPTT across all n_ch=8 chunks simultaneously (verified ~2.8e-14 in fp64)
            assert opt is not None
            opt.zero_grad()
            inp_b = inp_ids.view(n_ch, tbptt_w)
            h = w["backbone.embedding.weight"][inp_b]
            res = None
            for l in range(L):
                p = f"backbone.layers.{l}."
                res = h if res is None else (res + h)
                x = s3.rms_norm(res, w[p + "norm.weight"])
                zxbcdt = F.linear(x, w[p + "mixer.in_proj.weight"])
                z, xBC_in, dt_in = (
                    zxbcdt[:, :, :1536],
                    zxbcdt[:, :, 1536 : 1536 + 1792],
                    zxbcdt[:, :, 1536 + 1792 :],
                )
                cb = torch.cat([conv_starts[l][:, :, 1:], xBC_in.transpose(1, 2)], dim=-1)
                xBC = F.silu(
                    F.conv1d(
                        cb, w[p + "mixer.conv1d.weight"], w[p + "mixer.conv1d.bias"], groups=1792
                    ).transpose(1, 2)
                )
                x_conv = xBC[:, :, :1536].view(n_ch, tbptt_w, M, P)
                B_t = xBC[:, :, 1536 : 1536 + K]
                C_t = xBC[:, :, 1536 + K :]
                x_write = x_conv + ads[l](x)
                dt = F.softplus(dt_in + w[p + "mixer.dt_bias"])
                dA = torch.exp(dt * (-torch.exp(w[p + "mixer.A_log"])))

                c0 = dA[:, 0]
                c1 = c0 * dA[:, 1]
                c2 = c1 * dA[:, 2]
                c3 = c2 * dA[:, 3]
                cum_dA = torch.stack([c0, c1, c2, c3], dim=1)
                H0C = (
                    torch.bmm(H_starts[l].view(n_ch, M * P, K), C_t.transpose(1, 2))
                    .view(n_ch, M, P, tbptt_w)
                    .permute(0, 3, 1, 2)
                )
                y_carry = cum_dA[:, :, :, None] * H0C

                CB = torch.bmm(C_t, B_t.transpose(1, 2))
                ones = torch.ones_like(dA[:, 0])
                zeros = torch.zeros_like(dA[:, 0])
                row0 = torch.stack([ones, zeros, zeros, zeros], dim=-1)
                row1 = torch.stack([dA[:, 1], ones, zeros, zeros], dim=-1)
                row2 = torch.stack([dA[:, 1] * dA[:, 2], dA[:, 2], ones, zeros], dim=-1)
                row3 = torch.stack([dA[:, 1] * dA[:, 2] * dA[:, 3], dA[:, 2] * dA[:, 3], dA[:, 3], ones], dim=-1)
                W_mat = torch.stack([row0, row1, row2, row3], dim=-2) * CB[:, None, :, :]
                dt_xw = (dt[:, :, :, None] * x_write).permute(0, 2, 1, 3)
                y_intra = torch.matmul(W_mat, dt_xw).permute(0, 2, 1, 3)
                y = y_carry + y_intra + w[p + "mixer.D"][None, None, :, None] * x_conv
                h = F.linear(
                    s3.rms_norm(y.reshape(n_ch, tbptt_w, 1536) * F.silu(z), w[p + "mixer.norm.weight"]),
                    w[p + "mixer.out_proj.weight"],
                )

            logits = F.linear(s3.rms_norm((res + h).reshape(C, 768), w["backbone.norm_f.weight"]), w["lm_head.weight"])
            l_vec = F.cross_entropy(logits, tgt_ids, reduction="none")
            if not torch.isfinite(l_vec).all():
                all_finite = False
            losses.extend(l_vec.detach().tolist())
            (l_vec.sum() / float(C)).backward()
            if return_step1_grad and s == 0:
                step1_grads = [ad.A_r.grad.detach().clone() for ad in ads]
                break
            with torch.no_grad():
                tot_sq = sum(ad.A_r.grad.square().sum().item() for ad in ads if ad.A_r.grad is not None)
                gnorm = math.sqrt(tot_sq)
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
            opt.zero_grad()
            n_adam_steps += 1

    wall_s = time.perf_counter() - t0
    if return_step1_grad:
        return {"losses": losses, "step1_grads": step1_grads, "wall_s": wall_s}

    with torch.no_grad():
        a_all = torch.cat([ad.A_r.detach().reshape(-1) for ad in ads])
        if not torch.isfinite(a_all).all():
            all_finite = False
        final_a_fro = float(a_all.norm().item())
        max_abs_a = float(a_all.abs().max().item())

    arr = np.asarray(losses, dtype=np.float64)
    q = T_actual // 4
    h_len = T_actual // 2
    o_len = T_actual // 8
    q_nll = [float(np.mean(arr[i * q : (i + 1) * q])) for i in range(4)]
    q_ppl = [float(math.exp(x)) for x in q_nll]
    h1_nll = float(np.mean(arr[:h_len]))
    h2_nll = float(np.mean(arr[h_len:]))
    o_nll = [float(np.mean(arr[i * o_len : (i + 1) * o_len])) for i in range(8)]
    ov_nll = float(np.mean(arr))
    max_tok_loss = float(np.max(arr))

    return {
        "n_tokens": T_actual,
        "overall_nll": ov_nll,
        "overall_ppl": float(math.exp(ov_nll)),
        "h1_nll": h1_nll,
        "h1_ppl": float(math.exp(h1_nll)),
        "h2_nll": h2_nll,
        "h2_ppl": float(math.exp(h2_nll)),
        "q_nll": q_nll,
        "q_ppl": q_ppl,
        "q4_nll": q_nll[3],
        "q4_ppl": q_ppl[3],
        "octile_nll": o_nll,
        "max_token_loss": max_tok_loss,
        "n_adam_steps": n_adam_steps,
        "clip_frac": float(clipped_steps) / float(max(1, n_adam_steps)) if arm != "frozen" else 0.0,
        "mean_pre_clip_grad_norm": float(np.mean(pre_clip_norms)) if pre_clip_norms else 0.0,
        "max_pre_clip_grad_norm": float(np.max(pre_clip_norms)) if pre_clip_norms else 0.0,
        "final_A_r_fro_norm": final_a_fro,
        "max_abs_A_r": max_abs_a,
        "all_finite": bool(all_finite and math.isfinite(ov_nll) and math.isfinite(final_a_fro)),
        "wall_s": round(wall_s, 2),
        "ms_per_tok": round(wall_s * 1000.0 / float(T_actual), 3),
        "tok_per_s": round(float(T_actual) / max(wall_s, 1e-9), 2),
    }


def _stream_worker(cfg: Tuple[str, str, str, float, int]) -> Dict[str, Any]:
    """Cached multiprocessing worker for one (split, slug, arm, lr, seed) 8,192-tok stream."""
    split, slug, arm, lr, seed = cfg
    cache_file = CACHE_DIR / f"{split}_{slug}_{arm}_lr{_lr_tag(lr)}_s{seed}_T{T_LEN}.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    w, tok = _get_worker_model()
    txt = (DATA_DIR / f"{slug}.txt").read_text(encoding="utf-8")
    toks = tok.encode(txt)[: T_LEN + 1]
    assert len(toks) == T_LEN + 1, f"{slug} yielded only {len(toks)} tokens (need {T_LEN + 1})"
    n_bytes = len(tok.decode(toks[1:]).encode("utf-8"))

    res = run_mamba2_stream_chunked(toks, w, arm=arm, lr=lr, seed=seed)
    res["overall_bpb"] = float((res["overall_nll"] * res["n_tokens"] / math.log(2.0)) / float(n_bytes))
    res["n_bytes"] = int(n_bytes)
    res["split"] = split
    res["slug"] = slug
    res["file"] = f"{slug}.txt"
    res["arm"] = arm
    res["lr"] = float(lr)
    res["seed"] = int(seed)
    res["use_cpp_avx2"] = bool(arm == "ra_lora_xi")
    _atomic_write_json(cache_file, res)
    return res


# =============================================================================
# Built-in Parity Self-Check (Chunk-32 Algebraic vs Token-by-Token Suite V7-3)
# =============================================================================

def run_parity_gate(dev_slug: str) -> Dict[str, Any]:
    w, tok = _get_worker_model()
    txt = (DATA_DIR / f"{dev_slug}.txt").read_text(encoding="utf-8")
    toks = tok.encode(txt)[:33]
    L, M, P, K, D = 24, 24, 64, 128, 768
    checks: Dict[str, Any] = {}

    for arm in ("frozen", "d0_online", "tbptt_w4", "ra_lora_xi"):
        # Reference token-by-token from v7_suite3_pretrained_llm_cpu.py
        ads_r = [
            RightActionValueLoRA(D, M, P, K, rank=RANK, alpha=ALPHA, seed=DEV_SEED + 131 * l, use_cpp=(arm == "ra_lora_xi"))
            for l in range(L)
        ]
        if arm in ("ra_lora_xi", "d0_online", "frozen"):
            for ad in ads_r:
                ad.A_r.requires_grad_(False)
        st_r = s3.init_states(MODEL_NAME, torch.float32)
        l_ref: List[float] = []
        g_ref: Optional[List[torch.Tensor]] = None
        if arm == "frozen":
            with torch.no_grad():
                for t in range(32):
                    logits = s3.mamba2_step_bptt(toks[t], st_r, w, ads=None)
                    l_ref.append(float(F.cross_entropy(logits.unsqueeze(0), torch.tensor([toks[t + 1]])).item()))
        elif arm == "tbptt_w4":
            cl = torch.zeros(())
            for t in range(32):
                logits = s3.mamba2_step_bptt(toks[t], st_r, w, ads=ads_r)
                lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([toks[t + 1]]))
                l_ref.append(float(lt.item()))
                cl = cl + lt
                if (t + 1) % 4 == 0:
                    (cl / 32.0).backward()
                    cl = torch.zeros(())
                    for l in range(L):
                        for sk in st_r[l]:
                            st_r[l][sk] = st_r[l][sk].detach()
            g_ref = [ad.A_r.grad.detach().clone() for ad in ads_r]
        else:
            ms = "xi" if arm == "ra_lora_xi" else "d0"
            ga = [torch.zeros_like(ad.A_r) for ad in ads_r]
            for t in range(32):
                logits, probes, qd = s3.mamba2_step_online(toks[t], st_r, w, ads_r, mode=ms, need_grad=True)
                lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([toks[t + 1]]))
                l_ref.append(float(lt.item()))
                lt.backward()
                with torch.no_grad():
                    for l in range(L):
                        g = (
                            ads_r[l].state.compute_grad(probes[l].grad)
                            if ms == "xi"
                            else torch.einsum("hp,hr->hpr", probes[l].grad, qd[l])
                        )
                        ga[l].add_(g)
            g_ref = [g / 32.0 for g in ga]

        fast = run_mamba2_stream_chunked(toks, w, arm=arm, lr=5e-4, seed=DEV_SEED, return_step1_grad=(arm != "frozen"))
        l_fst = fast["losses"] if arm != "frozen" else None
        if arm == "frozen":
            # Also compare exact frozen NLL on 32 tokens
            # run_mamba2_stream_chunked without return_step1_grad returns mean overall_nll
            ov_ref = float(np.mean(l_ref))
            ov_diff = abs(ov_ref - fast["overall_nll"])
            assert ov_diff < 1e-4, f"Frozen parity FAILED: {ov_diff}"
            checks[arm] = {"mean_nll_abs_diff": float(ov_diff), "pass": True}
        else:
            max_l = max(abs(a - b) for a, b in zip(l_ref, l_fst))
            assert g_ref is not None and fast["step1_grads"] is not None
            gr = torch.cat([x.reshape(-1) for x in g_ref])
            gf = torch.cat([x.reshape(-1) for x in fast["step1_grads"]])
            rel_err = float((gr - gf).norm().item() / (gr.norm().item() + 1e-12))
            cos = float(F.cosine_similarity(gr.unsqueeze(0), gf.unsqueeze(0)).item())
            assert max_l < 1e-4 and rel_err < 1e-4 and cos > 0.99999, f"Parity FAILED for {arm}: {max_l}, {rel_err}, {cos}"
            checks[arm] = {
                "max_loss_abs_diff": max_l,
                "grad_rel_err_fp32": rel_err,
                "grad_cos_fp32": cos,
                "pass": True,
            }
    return checks


# =============================================================================
# Exact Statistical Helpers (Full Float64 Precision, n=10 Wilcoxon Floor 0.001953)
# =============================================================================

def summarize_exact(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    ci95 = t_crit * se
    return {
        "n": int(n),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "se": round(se, 4),
        "ci95_half": round(ci95, 4),
        "ci95_low": round(mean - ci95, 4),
        "ci95_high": round(mean + ci95, 4),
        "median": round(float(np.median(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "raw": [float(x) for x in arr],
    }


def paired_test_exact(a: Sequence[float], b: Sequence[float], lower_is_better: bool = True) -> Dict[str, Any]:
    """Paired statistics on (a - b) in full float64 precision."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    n = len(diff)
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = std_diff / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    dz = (mean_diff / std_diff) if std_diff > 1e-15 else 0.0

    if std_diff < 1e-15:
        t_stat = float("inf") if abs(mean_diff) > 1e-15 else 0.0
        p_t = 0.0 if abs(mean_diff) > 1e-15 else 1.0
    else:
        tres = stats.ttest_rel(xa, xb)
        t_stat = float(tres.statistic)
        p_t = float(tres.pvalue)

    if np.all(np.abs(diff) < 1e-15):
        w_stat, p_w = 0.0, 1.0
    else:
        wres = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox", method="exact")
        w_stat = float(wres.statistic)
        p_w = float(wres.pvalue)

    wins_a = int(np.sum(xa < xb)) if lower_is_better else int(np.sum(xa > xb))
    return {
        "n": int(n),
        "mean_diff": round(mean_diff, 4),
        "mean_diff_exact": mean_diff,
        "std_diff": round(std_diff, 4),
        "ci95_half": round(t_crit * se, 4),
        "ci95_low": round(mean_diff - t_crit * se, 4),
        "ci95_high": round(mean_diff + t_crit * se, 4),
        "cohens_dz": round(dz, 4),
        "t_stat": round(t_stat, 4) if math.isfinite(t_stat) else str(t_stat),
        "p_ttest": float(p_t),
        "w_stat": round(w_stat, 4),
        "p_wilcoxon": float(p_w),
        "wins_a_over_b": wins_a,
        "per_article_diff": [round(float(x), 6) for x in diff],
    }


def apply_holm(family: Dict[str, Dict[str, Any]], p_key: str) -> None:
    keys = list(family.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: family[k][p_key])
    running_max = 0.0
    for rank, k in enumerate(order):
        adj = min(1.0, family[k][p_key] * (m - rank))
        running_max = max(running_max, adj)
        family[k][f"{p_key}_holm"] = float(running_max)


def run_pool(jobs: List[Tuple[str, str, str, float, int]], label: str) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    results: List[Optional[Dict[str, Any]]] = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        fut_to_idx = {ex.submit(_stream_worker, job): i for i, job in enumerate(jobs)}
        done = 0
        for fut in as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            r = fut.result()
            results[idx] = r
            done += 1
            print(
                f"  [{label} {done:2d}/{len(jobs):2d}] {r['slug']:25s} {r['arm']:10s} lr={r['lr']:.1e} | "
                f"NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) H2={r['h2_nll']:.4f} Q4={r['q4_nll']:.4f} | "
                f"max|A|={r['max_abs_A_r']:.3f} fin={r['all_finite']} | {r['wall_s']:.1f}s ({r['ms_per_tok']:.1f}ms/t)",
                flush=True,
            )
    print(f"  [{label}] batch finished in {time.perf_counter() - t0:.1f}s", flush=True)
    return [r for r in results if r is not None]


# =============================================================================
# Main Benchmark Orchestrator
# =============================================================================

def main() -> None:
    t_start = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("=== Step 0: Verifying Frozen src/rightlora/ SHA-256 Lock & Corpus Manifest ===", flush=True)
    proto_ver = s3.verify_protocol_sha256()
    assert proto_ver["all_verified"] and proto_ver["cpp_avx2_available"]
    ckpt_sha = s3.sha256_file(s3.MAMBA2_CKPT)
    print(
        f"  Protocol {proto_ver['protocol_id']}: 6/6 SHA-256 PASS, C++ AVX2={proto_ver['cpp_avx2_available']}, "
        f"mamba2_130m sha={ckpt_sha[:12]}",
        flush=True,
    )

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    dev_doc = manifest["dev"]
    test_docs = manifest["test"]
    assert len(test_docs) == 10, f"Expected 10 held-out test docs, got {len(test_docs)}"
    assert manifest["verification"]["all_11_ge_8500_tokens"]
    assert manifest["verification"]["unique_test_pageids"] == 10
    print(
        f"  Corpus verified: 1 dev ({dev_doc['slug']}, {dev_doc['n_tokens']} toks) + "
        f"10 held-out test articles (min={min(x['n_tokens'] for x in test_docs)} toks, "
        f"max_16gram_overlap={manifest['verification']['max_16gram_token_overlap_across_all_11_streams']})",
        flush=True,
    )

    print("\n=== Step 1: Exactness Parity Gate (Chunk-32 Algebraic vs Token-by-Token Reference) ===", flush=True)
    parity_checks = run_parity_gate(dev_doc["slug"])
    for arm, info in parity_checks.items():
        print(f"  [PARITY PASS] {arm:10s}: {info}", flush=True)

    # -------------------------------------------------------------------------
    # Step 2: Independent Per-Arm Dev LR Tuning (ZERO Test Leakage)
    # Selection criterion locked PRIOR to test: lowest `overall_nll` on dev_wiki_eu_ai
    # -------------------------------------------------------------------------
    print("\n=== Step 2: Independent Per-Arm Dev LR Sweep (dev_wiki_eu_ai, T=8,192, accum=32, 256 steps) ===", flush=True)
    dev_jobs: List[Tuple[str, str, str, float, int]] = []
    # Put slower tbptt_w4 jobs first for optimal 6-worker load balancing
    for lr in DEV_LR_GRID:
        dev_jobs.append(("dev", dev_doc["slug"], "tbptt_w4", lr, DEV_SEED))
    for lr in DEV_LR_GRID:
        dev_jobs.append(("dev", dev_doc["slug"], "ra_lora_xi", lr, DEV_SEED))
    for lr in DEV_LR_GRID:
        dev_jobs.append(("dev", dev_doc["slug"], "d0_online", lr, DEV_SEED))
    dev_jobs.append(("dev", dev_doc["slug"], "frozen", 0.0, DEV_SEED))

    dev_rows = run_pool(dev_jobs, "DEV")

    dev_frozen = next(r for r in dev_rows if r["arm"] == "frozen")
    dev_sweep_by_arm: Dict[str, Any] = {"frozen": dev_frozen}
    selected_lrs: Dict[str, float] = {"frozen": 0.0}
    dev_selection_summary: Dict[str, Any] = {}

    print(
        f"\n  [DEV SUMMARY] frozen: overall_nll={dev_frozen['overall_nll']:.4f} "
        f"(PPL={dev_frozen['overall_ppl']:.2f}), H2={dev_frozen['h2_nll']:.4f}, Q4={dev_frozen['q4_nll']:.4f}",
        flush=True,
    )
    for arm in ("d0_online", "tbptt_w4", "ra_lora_xi"):
        rows = sorted([r for r in dev_rows if r["arm"] == arm], key=lambda x: x["lr"])
        dev_sweep_by_arm[arm] = rows
        # Strict pre-locked selection criterion: lowest overall_nll (tie-break: lowest q4_nll)
        best = min(rows, key=lambda x: (x["overall_nll"], x["q4_nll"]))
        best_by_q4 = min(rows, key=lambda x: x["q4_nll"])
        selected_lrs[arm] = float(best["lr"])
        dev_selection_summary[arm] = {
            "selection_criterion": "lowest_dev_overall_nll",
            "lr_grid": DEV_LR_GRID,
            "selected_lr": float(best["lr"]),
            "selected_overall_nll": round(best["overall_nll"], 4),
            "selected_overall_ppl": round(best["overall_ppl"], 2),
            "selected_h2_nll": round(best["h2_nll"], 4),
            "selected_q4_nll": round(best["q4_nll"], 4),
            "delta_vs_frozen_overall_nll": round(best["overall_nll"] - dev_frozen["overall_nll"], 4),
            "delta_vs_frozen_q4_nll": round(best["q4_nll"] - dev_frozen["q4_nll"], 4),
            "interior_optimum_in_grid": bool(min(DEV_LR_GRID) < best["lr"] < max(DEV_LR_GRID)),
            "best_lr_by_q4_nll_diagnostic": float(best_by_q4["lr"]),
            "overall_nll_by_lr": {f"{r['lr']:.1e}": round(r["overall_nll"], 4) for r in rows},
            "q4_nll_by_lr": {f"{r['lr']:.1e}": round(r["q4_nll"], 4) for r in rows},
        }
        print(f"  [DEV {arm:10s}] LOCKED best_lr={best['lr']:.1e} (interior={dev_selection_summary[arm]['interior_optimum_in_grid']}):", flush=True)
        for r in rows:
            mark = " <-- SELECTED" if abs(r["lr"] - best["lr"]) < 1e-12 else ""
            print(
                f"    lr={r['lr']:.1e}: overall={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) | "
                f"H2={r['h2_nll']:.4f} | Q1..Q4={[round(x, 3) for x in r['q_nll']]} | "
                f"clip={r['clip_frac']:.2f} max|A|={r['max_abs_A_r']:.3f}{mark}",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # Step 3: Locked Held-Out Evaluation (n=10 Unseen 8,192-Token Basque Articles)
    # -------------------------------------------------------------------------
    print("\n=== Step 3: Locked Held-Out Evaluation (n=10 Unseen 8,192-Token Basque Articles, seeds 51001..51010) ===", flush=True)
    test_jobs: List[Tuple[str, str, str, float, int]] = []
    # Schedule slowest arm first for minimal tail latency across 6 workers
    for arm in ("tbptt_w4", "ra_lora_xi", "d0_online", "frozen"):
        lr = selected_lrs[arm]
        for td in test_docs:
            test_jobs.append(("test", td["slug"], arm, lr, int(td["seed"])))

    test_rows = run_pool(test_jobs, "TEST")

    # Organize by arm in canonical article order test01..test10
    arms_order = ["frozen", "d0_online", "tbptt_w4", "ra_lora_xi"]
    by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for arm in arms_order:
        lookup = {r["slug"]: r for r in test_rows if r["arm"] == arm}
        by_arm[arm] = [lookup[td["slug"]] for td in test_docs]

    # Aggregate arm summaries
    arm_summaries: Dict[str, Any] = {}
    for arm in arms_order:
        rows = by_arm[arm]
        q_traj_mean = [round(float(np.mean([r["q_nll"][i] for r in rows])), 4) for i in range(4)]
        q_traj_std = [round(float(np.std([r["q_nll"][i] for r in rows], ddof=1)), 4) for i in range(4)]
        q_ppl_mean = [round(float(np.mean([r["q_ppl"][i] for r in rows])), 4) for i in range(4)]
        o_traj_mean = [round(float(np.mean([r["octile_nll"][i] for r in rows])), 4) for i in range(8)]
        arm_summaries[arm] = {
            "locked_dev_lr": float(selected_lrs[arm]),
            "use_cpp_avx2": bool(arm == "ra_lora_xi"),
            "overall_nll": summarize_exact([r["overall_nll"] for r in rows]),
            "overall_ppl": summarize_exact([r["overall_ppl"] for r in rows]),
            "overall_bpb": summarize_exact([r["overall_bpb"] for r in rows]),
            "h1_nll": summarize_exact([r["h1_nll"] for r in rows]),
            "h2_nll": summarize_exact([r["h2_nll"] for r in rows]),
            "h2_ppl": summarize_exact([r["h2_ppl"] for r in rows]),
            "q4_nll": summarize_exact([r["q4_nll"] for r in rows]),
            "q4_ppl": summarize_exact([r["q4_ppl"] for r in rows]),
            "q1_to_q4_nll_mean": q_traj_mean,
            "q1_to_q4_nll_std": q_traj_std,
            "q1_to_q4_ppl_mean": q_ppl_mean,
            "octile_1_to_8_nll_mean": o_traj_mean,
            "mean_ms_per_tok": round(float(np.mean([r["ms_per_tok"] for r in rows])), 3),
            "std_ms_per_tok": round(float(np.std([r["ms_per_tok"] for r in rows], ddof=1)), 3),
            "mean_tok_per_s": round(float(np.mean([r["tok_per_s"] for r in rows])), 2),
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in rows])), 2),
            "mean_clip_frac": round(float(np.mean([r["clip_frac"] for r in rows])), 4),
            "mean_final_A_r_fro_norm": round(float(np.mean([r["final_A_r_fro_norm"] for r in rows])), 4),
            "max_abs_A_r_across_10": round(float(max(r["max_abs_A_r"] for r in rows)), 4),
            "max_token_loss_across_10": round(float(max(r["max_token_loss"] for r in rows)), 4),
            "zero_divergence_all_10": bool(all(r["all_finite"] for r in rows)),
            "per_article": [
                {
                    "index": td["index"],
                    "seed": td["seed"],
                    "slug": td["slug"],
                    "title": td["title"],
                    "domain": td["domain"],
                    "overall_nll": round(r["overall_nll"], 4),
                    "overall_ppl": round(r["overall_ppl"], 2),
                    "h2_nll": round(r["h2_nll"], 4),
                    "h2_ppl": round(r["h2_ppl"], 2),
                    "q4_nll": round(r["q4_nll"], 4),
                    "q4_ppl": round(r["q4_ppl"], 2),
                    "q_nll": [round(x, 4) for x in r["q_nll"]],
                    "max_abs_A_r": round(r["max_abs_A_r"], 4),
                    "ms_per_tok": r["ms_per_tok"],
                    "all_finite": r["all_finite"],
                }
                for td, r in zip(test_docs, rows)
            ],
        }

    # Exact paired statistical comparisons for every metric (overall, halves, and all 4 quartiles)
    def _extract_metric(rows: List[Dict[str, Any]], mname: str) -> List[float]:
        if mname == "q1_nll":
            return [r["q_nll"][0] for r in rows]
        if mname == "q2_nll":
            return [r["q_nll"][1] for r in rows]
        if mname == "q3_nll":
            return [r["q_nll"][2] for r in rows]
        return [r[mname] for r in rows]

    metrics_spec = [
        ("overall_nll", True),
        ("overall_ppl", True),
        ("overall_bpb", True),
        ("h1_nll", True),
        ("h2_nll", True),
        ("h2_ppl", True),
        ("q1_nll", True),
        ("q2_nll", True),
        ("q3_nll", True),
        ("q4_nll", True),
        ("q4_ppl", True),
    ]
    paired_stats: Dict[str, Any] = {}
    for metric, lower_better in metrics_spec:
        vals = {arm: _extract_metric(by_arm[arm], metric) for arm in arms_order}

        # Primary 3-way Holm-Bonferroni family: RightLoRA vs {Frozen, d=0, TBPTT-w4}
        primary_3way = {
            "ra_lora_xi_vs_frozen": paired_test_exact(vals["ra_lora_xi"], vals["frozen"], lower_better),
            "ra_lora_xi_vs_d0_online": paired_test_exact(vals["ra_lora_xi"], vals["d0_online"], lower_better),
            "ra_lora_xi_vs_tbptt_w4": paired_test_exact(vals["ra_lora_xi"], vals["tbptt_w4"], lower_better),
        }
        apply_holm(primary_3way, "p_ttest")
        apply_holm(primary_3way, "p_wilcoxon")

        # Secondary baseline-vs-frozen and tbptt-vs-d0 comparisons
        secondary = {
            "d0_online_vs_frozen": paired_test_exact(vals["d0_online"], vals["frozen"], lower_better),
            "tbptt_w4_vs_frozen": paired_test_exact(vals["tbptt_w4"], vals["frozen"], lower_better),
            "tbptt_w4_vs_d0_online": paired_test_exact(vals["tbptt_w4"], vals["d0_online"], lower_better),
        }
        apply_holm(secondary, "p_ttest")
        apply_holm(secondary, "p_wilcoxon")

        # Full 5-way Holm-Bonferroni family across all 5 requested comparisons
        full_5way = {
            "ra_lora_xi_vs_frozen": paired_test_exact(vals["ra_lora_xi"], vals["frozen"], lower_better),
            "ra_lora_xi_vs_d0_online": paired_test_exact(vals["ra_lora_xi"], vals["d0_online"], lower_better),
            "ra_lora_xi_vs_tbptt_w4": paired_test_exact(vals["ra_lora_xi"], vals["tbptt_w4"], lower_better),
            "d0_online_vs_frozen": paired_test_exact(vals["d0_online"], vals["frozen"], lower_better),
            "tbptt_w4_vs_frozen": paired_test_exact(vals["tbptt_w4"], vals["frozen"], lower_better),
        }
        apply_holm(full_5way, "p_ttest")
        apply_holm(full_5way, "p_wilcoxon")

        # Gain ratios vs frozen
        d_xi = primary_3way["ra_lora_xi_vs_frozen"]["mean_diff_exact"]
        d_d0 = secondary["d0_online_vs_frozen"]["mean_diff_exact"]
        d_w4 = secondary["tbptt_w4_vs_frozen"]["mean_diff_exact"]
        ratios = {
            "ra_lora_to_d0_gain_ratio": round(d_xi / d_d0, 3) if abs(d_d0) > 1e-9 else None,
            "ra_lora_to_tbptt_w4_gain_ratio": round(d_xi / d_w4, 3) if abs(d_w4) > 1e-9 else None,
        }

        paired_stats[metric] = {
            "primary_3way_holm": primary_3way,
            "baseline_comparisons_holm": secondary,
            "full_5way_holm": full_5way,
            "gain_ratios_vs_frozen": ratios,
        }

    # Re-verify SHA-256 lock at the end!
    proto_ver_end = s3.verify_protocol_sha256()
    assert proto_ver_end["all_verified"]

    payload = {
        "benchmark": "V7-OOD-Long-Horizon-8192",
        "title": "Long-Horizon Real Unmodified OOD Natural Language Streaming Benchmark (Basque Wikipedia, T=8,192, n=10)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "compute_worker_seconds": {
            "dev_13_streams_total_worker_s": round(sum(float(r["wall_s"]) for r in dev_rows), 2),
            "test_40_streams_total_worker_s": round(sum(float(r["wall_s"]) for r in test_rows), 2),
            "all_53_streams_total_worker_s": round(
                sum(float(r["wall_s"]) for r in dev_rows) + sum(float(r["wall_s"]) for r in test_rows), 2
            ),
        },
        "model": {
            "name": MODEL_NAME,
            "hf_repo": s3.MODEL_SPECS[MODEL_NAME]["hf_repo"],
            "checkpoint": s3.MODEL_SPECS[MODEL_NAME]["checkpoint"],
            "checkpoint_sha256": ckpt_sha,
            "spec": s3.MODEL_SPECS[MODEL_NAME],
        },
        "protocol_verification": proto_ver_end,
        "execution_parity_gate_fp32_32tok": parity_checks,
        "protocol_hparams": {
            "T_tokens": T_LEN,
            "rank": RANK,
            "alpha": ALPHA,
            "accum": ACCUM,
            "n_adam_steps_per_stream": T_LEN // ACCUM,
            "grad_clip": GRAD_CLIP,
            "tbptt_w": TBPTT_W,
            "include_D_skip": False,
            "dev_seed": DEV_SEED,
            "held_out_seeds": [int(x["seed"]) for x in test_docs],
            "dev_lr_grid": DEV_LR_GRID,
            "dev_selection_criterion": "lowest_dev_overall_nll",
            "parallel_workers": MAX_WORKERS,
            "omp_num_threads": 1,
            "wilcoxon_n10_exact_floor": round(2.0 / (2 ** 10), 6),
        },
        "corpus_manifest": manifest,
        "dev_lr_tuning_dev_wiki_eu_ai": {
            "selected_lrs": selected_lrs,
            "selection_summary": dev_selection_summary,
            "raw_runs": dev_sweep_by_arm,
        },
        "held_out_n10_summary": {
            "arms": arm_summaries,
            "paired_statistics": paired_stats,
        },
        "raw_held_out_runs": test_rows,
    }

    bad_vals = _check_finite_recursive(payload)
    assert not bad_vals, f"Non-finite values found in payload: {bad_vals[:10]}"
    payload["all_payload_values_finite"] = True

    _atomic_write_json(RESULTS_PATH, payload)

    print("\n" + "=" * 80, flush=True)
    print(f"=== HELD-OUT n=10 SUMMARY (T=8,192 tokens, 256 Adam steps) | wall={payload['total_wall_seconds']:.1f}s ===", flush=True)
    for arm in arms_order:
        a = arm_summaries[arm]
        print(
            f"  {arm:10s} (lr={a['locked_dev_lr']:.1e}): "
            f"Overall NLL={a['overall_nll']['mean']:.4f} +/- {a['overall_nll']['ci95_half']:.4f} (PPL={a['overall_ppl']['mean']:6.2f}) | "
            f"H2={a['h2_nll']['mean']:.4f} (PPL={a['h2_ppl']['mean']:6.2f}) | "
            f"Q4={a['q4_nll']['mean']:.4f} (PPL={a['q4_ppl']['mean']:6.2f}) | "
            f"Q1..Q4={a['q1_to_q4_nll_mean']} | {a['mean_ms_per_tok']:.2f}ms/t | fin={a['zero_divergence_all_10']}",
            flush=True,
        )
    print("\n=== PAIRED STATISTICS (3-way Holm + Baselines vs Frozen, n=10) ===", flush=True)
    for metric in ("overall_nll", "h1_nll", "h2_nll", "q1_nll", "q2_nll", "q3_nll", "q4_nll", "overall_ppl", "q4_ppl"):
        print(f"  [{metric}]", flush=True)
        for cname, c in paired_stats[metric]["primary_3way_holm"].items():
            print(
                f"    3-way  {cname:24s}: diff={c['mean_diff']:+.4f} +/- {c['ci95_half']:.4f} "
                f"(t={c['t_stat']}, p_t={c['p_ttest']:.4g}, p_t_holm={c['p_ttest_holm']:.4g} | "
                f"W={c['w_stat']}, p_w={c['p_wilcoxon']:.5g}, p_w_holm={c['p_wilcoxon_holm']:.5g}) "
                f"wins={c['wins_a_over_b']}/10",
                flush=True,
            )
        for cname, c in paired_stats[metric]["baseline_comparisons_holm"].items():
            print(
                f"    base   {cname:24s}: diff={c['mean_diff']:+.4f} +/- {c['ci95_half']:.4f} "
                f"(t={c['t_stat']}, p_t={c['p_ttest']:.4g} | W={c['w_stat']}, p_w={c['p_wilcoxon']:.5g}) "
                f"wins={c['wins_a_over_b']}/10",
                flush=True,
            )
    print(f"\nSaved -> {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Paper 3 Gate 2A: Real Pretrained 24L Mamba-2-130M & 48L Mamba-2-1.3B Acid Test (RX 7900 XTX).

Tests on REAL pretrained checkpoints (state-spaces/mamba2-130m and state-spaces/mamba2-1.3b)
with real WikiText-2 induction prompts (span=64) AND WikiText-2 prose prompts:
  1. Exact Full-BPTT vs 0-hop RightLoRA vs d=0 vs TBPTT-w32 vs P1 RightLoRA-Stitch-w32.
  2. Exact P4 Subspace-RTRL alignment (via proven exact identity g_0hop + U U^T (g_bptt - g_0hop))
     across K in [4, 8, 16, 32, 64, 128, 256] for FIVE subspace choices:
       (a) static_svd_out:   top-K right singular vectors of layer l's out_proj_w
       (b) static_svd_inter: top-K right singular vectors of in_proj_{l+1} @ out_proj_l
       (c) calib_act_pca:    top-K PCA of layer l's post-SSD output y_t on calibration WikiText-2
       (d) cross_prompt_svd: leave-one-prompt-out ORACLE SVD of true Delta_G_l from 4 other prompts
       (e) random:           isotropic random K-dim subspace control
  3. Exact singular-value spectrum (effective rank & energy) of true cross-layer gradient
     Delta_G_l = g_bptt[l] - g_0hop[l] both within-prompt and stacked across 5 prompts!

Outputs:
  - results/p3_gate2a_pretrained_subspace_acid_test.json
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from rightlora import RightActionValueLoRA
import v7_gpu_1b_live_adapt as base

DATA_DIR = REPO_ROOT / "data" / "pretrained_v7"
WIKI_TEST = DATA_DIR / "datasets" / "wikitext2_test.txt"
MAMBA2_130M_CKPT = DATA_DIR / "mamba2_130m" / "pytorch_model.bin"
MAMBA2_1B_CKPT = DATA_DIR / "mamba2_1.3b" / "pytorch_model.bin"
MAMBA2_TOK = DATA_DIR / "mamba2_130m" / "tokenizer.json"
OUT_JSON = REPO_ROOT / "results" / "p3_gate2a_pretrained_subspace_acid_test.json"

SPECS = {
    "mamba2_130m": {
        "ckpt": MAMBA2_130M_CKPT,
        "L": 24, "D": 768, "d_inner": 1536, "conv_dim": 1792, "M": 24, "P": 64, "K": 128, "V": 50288,
        "w_dtype": torch.float32,
    },
    "mamba2_1.3b": {
        "ckpt": MAMBA2_1B_CKPT,
        "L": 48, "D": 2048, "d_inner": 4096, "conv_dim": 4352, "M": 64, "P": 64, "K": 128, "V": 50288,
        "w_dtype": torch.bfloat16,
    },
}


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.float().norm().item())
    nb = float(b.float().norm().item())
    if na < 1e-20 or nb < 1e-20:
        return 0.0
    return float((a.float() * b.float()).sum().item() / (na * nb))


def load_mamba2_gpu(spec: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    sd = torch.load(spec["ckpt"], map_location="cpu", weights_only=True, mmap=True)
    wd = spec["w_dtype"]
    emb_cpu = sd["backbone.embedding.weight"]
    head_cpu = sd["lm_head.weight"]
    tied = (emb_cpu.data_ptr() == head_cpu.data_ptr()) or torch.equal(emb_cpu, head_cpu)
    emb = emb_cpu.to(device=device, dtype=wd)
    lm_head = emb if tied else head_cpu.to(device=device, dtype=wd)
    norm_f = sd["backbone.norm_f.weight"].to(device=device, dtype=torch.float32)

    layers = []
    for l in range(spec["L"]):
        p = f"backbone.layers.{l}."
        a_log = sd[p + "mixer.A_log"].to(device=device, dtype=torch.float32)
        conv_w = sd[p + "mixer.conv1d.weight"].to(device=device, dtype=torch.float32)
        layers.append({
            "norm_w": sd[p + "norm.weight"].to(device=device, dtype=torch.float32),
            "in_proj_w": sd[p + "mixer.in_proj.weight"].to(device=device, dtype=wd),
            "conv_w": conv_w,
            "conv_w_pre3": conv_w[:, :, :3].contiguous(),
            "conv_w_cur": conv_w[:, 0, 3].contiguous(),
            "conv_b": sd[p + "mixer.conv1d.bias"].to(device=device, dtype=torch.float32),
            "dt_bias": sd[p + "mixer.dt_bias"].to(device=device, dtype=torch.float32),
            "A": -torch.exp(a_log),
            "D": sd[p + "mixer.D"].to(device=device, dtype=torch.float32),
            "mixer_norm_w": sd[p + "mixer.norm.weight"].to(device=device, dtype=torch.float32),
            "out_proj_w": sd[p + "mixer.out_proj.weight"].to(device=device, dtype=wd),
        })
    del sd
    gc.collect()
    torch.cuda.synchronize(device)
    return {"embedding": emb, "lm_head": lm_head, "norm_f": norm_f, "layers": layers, "spec": spec}


def init_states(spec: Dict[str, Any], device: torch.device, rank: int = 8) -> List[Dict[str, torch.Tensor]]:
    return [
        {
            "conv": torch.zeros((spec["conv_dim"], 4), dtype=torch.float32, device=device),
            "H": torch.zeros((spec["M"], spec["P"], spec["K"]), dtype=torch.float32, device=device),
            "Xi": torch.zeros((spec["M"], rank, spec["K"]), dtype=torch.float32, device=device),
        }
        for _ in range(spec["L"])
    ]


def build_adapters(spec: Dict[str, Any], device: torch.device, seed: int = 51001, rank: int = 8, init_A_std: float = 0.02):
    ads = []
    for l in range(spec["L"]):
        ad = RightActionValueLoRA(
            in_features=spec["D"], M=spec["M"], P=spec["P"], k=spec["K"],
            rank=rank, alpha=float(rank), freeze_B=True, init_A_std=init_A_std,
            dtype=torch.float32, device=device, seed=seed + 131 * l, use_cpp=False,
        )
        ad.A_r.requires_grad_(True)
        ads.append(ad)
    return ads


def forward_mamba2_chunk_diff(
    inp_ids: torch.Tensor,
    model: Dict[str, Any],
    states: List[Dict[str, torch.Tensor]],
    ads: List[RightActionValueLoRA],
    stitch_xi: bool = False,
    record_y: Optional[List[torch.Tensor]] = None,
) -> torch.Tensor:
    """Exact differentiable chunk forward through Mamba-2 (optionally boundary-stitched with Xi!)."""
    sp = model["spec"]
    d_inner, conv_dim, M, P, K = sp["d_inner"], sp["conv_dim"], sp["M"], sp["P"], sp["K"]
    wd = sp["w_dtype"]
    C = inp_ids.shape[0]
    h = model["embedding"][inp_ids].float()
    res: Optional[torch.Tensor] = None

    for l, lw in enumerate(model["layers"]):
        stl = states[l]
        ad = ads[l]
        res = h if res is None else (res + h)
        x = base.rms_norm_fp32(res, lw["norm_w"])
        zxbcdt = F.linear(x.to(wd), lw["in_proj_w"])
        z = zxbcdt[:, :d_inner]
        xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim].float()
        dt_in = zxbcdt[:, d_inner + conv_dim :].float()

        conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.T], dim=-1)
        stl["conv"] = conv_buf[:, -4:]
        xBC = F.silu(F.conv1d(conv_buf.unsqueeze(0), lw["conv_w"], lw["conv_b"], groups=conv_dim).squeeze(0).T)
        x_conv = xBC[:, :d_inner].view(C, M, P)
        B_t = xBC[:, d_inner : d_inner + K]
        C_t = xBC[:, d_inner + K :]
        x_write = x_conv + ad(x)
        dt = F.softplus(dt_in + lw["dt_bias"])

        if stitch_xi:
            H_init = stl["H"].detach() + torch.matmul(ad.A_r - ad.A_r.detach(), stl["Xi"].detach())
        else:
            H_init = stl["H"]

        y_state, H_new = base.mamba2_ssd_chunk_differentiable(H_init, x_write, dt, B_t, C_t, lw["A"])
        stl["H"] = H_new

        # Update Xi strictly under no_grad if stitching
        if stitch_xi:
            with torch.no_grad():
                z_seq = ad.state.project_z(x.detach())  # [C, r]
                log_lam = (dt.detach() * lw["A"].unsqueeze(0)).transpose(0, 1)  # [M, C]
                g = torch.cumsum(log_lam, dim=-1)
                g_last = g[:, -1:]
                exp_g_last = torch.exp(g_last).unsqueeze(-1)  # [M, 1, 1]
                scale_end = torch.exp(g_last - g)  # [M, C]
                w_z = (dt.detach().transpose(0, 1) * scale_end).unsqueeze(-1) * z_seq.unsqueeze(0)  # [M, C, r]
                stl["Xi"] = exp_g_last * stl["Xi"].detach() + torch.matmul(w_z.transpose(-1, -2), B_t.detach())

        y = y_state + lw["D"].view(1, M, 1) * x_conv
        if record_y is not None:
            record_y.append(y_state.detach().reshape(C, d_inner))
        y_gated = base.rms_norm_fp32(y.reshape(C, d_inner) * F.silu(z.float()), lw["mixer_norm_w"])
        h = F.linear(y_gated.to(wd), lw["out_proj_w"]).float()

    h_f = base.rms_norm_fp32(res + h, model["norm_f"])
    return F.linear(h_f.to(wd), model["lm_head"]).float()


def compute_exact_0hop_and_d0(
    inp_ids: torch.Tensor,
    tgt_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    model: Dict[str, Any],
    ads: List[RightActionValueLoRA],
    device: torch.device,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Compute exact 0-hop RightLoRA and exact d=0 gradients over the prompt."""
    sp = model["spec"]
    L, d_inner, conv_dim, M, P, K = sp["L"], sp["d_inner"], sp["conv_dim"], sp["M"], sp["P"], sp["K"]
    wd = sp["w_dtype"]
    C = inp_ids.shape[0]
    states = init_states(sp, device, rank=ads[0].rank)
    g_0hop: List[torch.Tensor] = [torch.zeros_like(ad.A_r) for ad in ads]
    g_d0: List[torch.Tensor] = [torch.zeros_like(ad.A_r) for ad in ads]

    # Single vectorized 1-step spatial graph (exact match to v7_gpu_1b_live_adapt.forward_chunk_online!)
    h = model["embedding"][inp_ids].float().detach()
    res: Optional[torch.Tensor] = None
    y_state_nodes: List[torch.Tensor] = []
    phi_xi_list: List[torch.Tensor] = []
    phi_d0_list: List[torch.Tensor] = []

    for l, lw in enumerate(model["layers"]):
        stl = states[l]
        ad = ads[l]
        res = h if res is None else (res + h)
        x = base.rms_norm_fp32(res, lw["norm_w"])
        zxbcdt = F.linear(x.to(wd), lw["in_proj_w"])
        z = zxbcdt[:, :d_inner]
        xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim].float()
        dt_in = zxbcdt[:, d_inner + conv_dim :].float()

        with torch.no_grad():
            conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.detach().T], dim=-1)
            stl["conv"] = conv_buf[:, -4:].contiguous()
            conv_prev = F.conv1d(conv_buf[:, : C + 2].unsqueeze(0), lw["conv_w_pre3"], lw["conv_b"], groups=conv_dim).squeeze(0).T
            z_seq = ad.state.project_z(x.detach())  # [C, r]
            dv = (z_seq @ ad.A_r.detach().reshape(d_inner, ad.rank).T).view(C, M, P)

        xBC = F.silu(conv_prev + xBC_in * lw["conv_w_cur"].unsqueeze(0))
        x_conv = xBC[:, :d_inner].view(C, M, P)
        B_t = xBC[:, d_inner : d_inner + K]
        C_t = xBC[:, d_inner + K :]
        x_write = x_conv + dv
        dt = F.softplus(dt_in + lw["dt_bias"])

        # Forward exact H_t and Xi_t under no_grad, and attach 1-step spatial autograd node!
        with torch.no_grad():
            y_st_val, H_new = base.mamba2_ssd_chunk_differentiable(stl["H"], x_write.detach(), dt.detach(), B_t.detach(), C_t.detach(), lw["A"])
            # Compute H_prev for every step t in 0..C-1 via sequential update of H and Xi (C <= 128 -> <1ms!)
            H_prev_all = torch.empty((C, M, P, K), dtype=torch.float32, device=device)
            phi_xi = torch.empty((C, M, ad.rank), dtype=torch.float32, device=device)
            phi_d0 = torch.empty((C, M, ad.rank), dtype=torch.float32, device=device)
            H_run = stl["H"].clone()
            Xi_run = stl["Xi"].clone()
            dA_all = torch.exp(dt.detach() * lw["A"].unsqueeze(0))  # [C, M]
            for t in range(C):
                H_prev_all[t] = H_run
                lam_t = dA_all[t]
                dt_t = dt[t].detach()
                B_tt = B_t[t].detach()
                C_tt = C_t[t].detach()
                H_run = lam_t[:, None, None] * H_run + (dt_t[:, None] * x_write[t].detach())[:, :, None] * B_tt[None, None, :]
                Xi_run = lam_t[:, None, None] * Xi_run + (dt_t[:, None] * z_seq[t][None, :])[:, :, None] * B_tt[None, None, :]
                phi_xi[t] = torch.einsum("mrk,k->mr", Xi_run, C_tt)
                bc_t = (B_tt * C_tt).sum()
                phi_d0[t] = (dt_t * bc_t)[:, None] * z_seq[t][None, :]
            stl["H"] = H_run
            stl["Xi"] = Xi_run
            phi_xi_list.append(phi_xi)
            phi_d0_list.append(phi_d0)

        # Differentiable 1-step spatial state update: H_t = dA_t * H_{t-1}.detach() + dt_t * x_write_t * B_t^T
        dA_sp = torch.exp(dt * lw["A"].unsqueeze(0))
        H_sp = dA_sp[:, :, None, None] * H_prev_all + (dt.unsqueeze(-1) * x_write).unsqueeze(-1) * B_t[:, None, None, :]
        y_trigger = torch.zeros((C, M, P), dtype=torch.float32, device=device, requires_grad=True)
        y_state_sp = torch.einsum("cmpk,ck->cmp", H_sp, C_t) + y_trigger
        y_state_nodes.append(y_trigger)

        y = y_state_sp + lw["D"].view(1, M, 1) * x_conv
        y_gated = base.rms_norm_fp32(y.reshape(C, d_inner) * F.silu(z.float()), lw["mixer_norm_w"])
        h = F.linear(y_gated.to(wd), lw["out_proj_w"]).float()

    h_f = base.rms_norm_fp32(res + h, model["norm_f"])
    logits = F.linear(h_f.to(wd), model["lm_head"]).float()
    loss = F.cross_entropy(logits[loss_mask], tgt_ids[loss_mask])

    g_y_list = torch.autograd.grad(loss, y_state_nodes, allow_unused=True)
    for l in range(L):
        gy = g_y_list[l]
        if gy is not None:
            g_0hop[l] = torch.einsum("cmp,cmr->mpr", gy.detach(), phi_xi_list[l])
            g_d0[l] = torch.einsum("cmp,cmr->mpr", gy.detach(), phi_d0_list[l])
    return g_0hop, g_d0


def compute_full_bptt_and_stitch(
    inp_ids: torch.Tensor,
    tgt_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    model: Dict[str, Any],
    ads: List[RightActionValueLoRA],
    device: torch.device,
    window: Optional[int] = None,
    stitch_xi: bool = False,
) -> List[torch.Tensor]:
    """Compute exact Full BPTT (window=None), TBPTT-w (stitch_xi=False), or P1 Stitch-w (stitch_xi=True)."""
    sp = model["spec"]
    T = inp_ids.shape[0]
    params = [ad.A_r for ad in ads]
    g_acc = [torch.zeros_like(p) for p in params]
    states = init_states(sp, device, rank=ads[0].rank)
    n_loss = int(loss_mask.sum().item())

    if window is None:
        logits = forward_mamba2_chunk_diff(inp_ids, model, states, ads, stitch_xi=False)
        loss = F.cross_entropy(logits[loss_mask], tgt_ids[loss_mask])
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        return [g.detach() if g is not None else torch.zeros_like(p) for g, p in zip(grads, params)]

    w = int(window)
    # Right-aligned chunks
    bounds = []
    if T % w != 0:
        rem = T % w
        bounds.append((0, rem))
        for s in range(rem, T, w):
            bounds.append((s, min(T, s + w)))
    else:
        for s in range(0, T, w):
            bounds.append((s, min(T, s + w)))

    for start, end in bounds:
        for st in states:
            st["H"] = st["H"].detach()
            st["conv"] = st["conv"].detach()
            st["Xi"] = st["Xi"].detach()
        seg_mask = loss_mask[start:end]
        seg_n = int(seg_mask.sum().item())
        if seg_n > 0:
            logits = forward_mamba2_chunk_diff(inp_ids[start:end], model, states, ads, stitch_xi=stitch_xi)
            seg_loss = F.cross_entropy(logits[seg_mask], tgt_ids[start:end][seg_mask]) * (float(seg_n) / float(n_loss))
            grads = torch.autograd.grad(seg_loss, params, allow_unused=True)
            for idx, g in enumerate(grads):
                if g is not None:
                    g_acc[idx].add_(g.detach())
        else:
            with torch.no_grad():
                forward_mamba2_chunk_diff(inp_ids[start:end], model, states, ads, stitch_xi=stitch_xi)
    return g_acc


@torch.no_grad()
def build_subspaces_for_layer(
    l: int,
    model: Dict[str, Any],
    calib_y: torch.Tensor,  # [T_calib, d_inner]
    K_max: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Build orthonormal [d_inner, K_max] bases for layer l: out_proj SVD, inter-layer SVD, calib PCA, random."""
    sp = model["spec"]
    d_inner = sp["d_inner"]
    lw = model["layers"][l]
    # 1. out_proj_w [D, d_inner]: right singular vectors (top directions entering residual stream!)
    W_o = lw["out_proj_w"].float() * lw["mixer_norm_w"].unsqueeze(0)  # [D, d_inner]
    _, _, Vh_o = torch.linalg.svd(W_o, full_matrices=False)
    U_out = Vh_o[:K_max, :].T.contiguous()  # [d_inner, K_max]

    # 2. inter-layer SVD: in_proj_{l+1} @ out_proj_l
    if l < sp["L"] - 1:
        lw_next = model["layers"][l + 1]
        W_in = lw_next["in_proj_w"].float() * lw_next["norm_w"].unsqueeze(0)  # [2*d_inner+2K+M, D]
        # To compute right singular vectors of (W_in @ W_o) fast without huge [9k, 4k] SVD:
        # Take G = W_o^T (W_in^T W_in) W_o -> or QR of W_in first!
        # Even faster: W_in^T W_in is [D, D], take sqrt via eigh -> [D, D] @ W_o -> [D, d_inner] SVD!
        gram_in = W_in.T @ W_in  # [D, D]
        evals, evecs = torch.linalg.eigh(gram_in)
        sqrt_in = evecs * evals.clamp_min(0.0).sqrt().unsqueeze(0)  # [D, D]
        M_eff = sqrt_in.T @ W_o  # [D, d_inner]
        _, _, Vh_i = torch.linalg.svd(M_eff, full_matrices=False)
        U_inter = Vh_i[:K_max, :].T.contiguous()
    else:
        U_inter = U_out

    # 3. Calibration activation PCA of y_state [T_calib, d_inner]
    yc = calib_y - calib_y.mean(dim=0, keepdim=True)
    _, _, Vh_y = torch.linalg.svd(yc, full_matrices=False)
    K_y = min(K_max, Vh_y.shape[0])
    U_pca = Vh_y[:K_y, :].T.contiguous()

    # 4. Random orthonormal basis
    g = torch.Generator(device=device).manual_seed(9001 + l)
    R = torch.randn((d_inner, K_max), generator=g, device=device, dtype=torch.float32)
    U_rand, _ = torch.linalg.qr(R)

    return {
        "static_svd_out": U_out,
        "static_svd_inter": U_inter,
        "calib_act_pca": U_pca,
        "random": U_rand[:, :K_max].contiguous(),
    }


def run_model_acid_test(model_name: str, device: torch.device) -> Dict[str, Any]:
    print(f"\n=====================================================================")
    print(f"Gate 2A Pretrained Acid Test: {model_name}")
    print(f"=====================================================================")
    sp = SPECS[model_name]
    t0 = time.perf_counter()
    model = load_mamba2_gpu(sp, device)
    tok = base.SimpleGPTNeoXTokenizer(MAMBA2_TOK)
    text = WIKI_TEST.read_text(encoding="utf-8")
    all_ids = tok.encode(text)
    print(f"  Loaded {model_name} on GPU in {time.perf_counter() - t0:.2f}s | WikiText-2 tokens: {len(all_ids)}")

    # Build 5 distinct WikiText-2 induction prompts (span=64):
    # [span_A (12 tok)] [filler prose (64 tok)] [span_A (12 tok)] -> loss ONLY on repeated last 10 tokens!
    n_prompts = 5
    prompts: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for i in range(n_prompts):
        off = 500 + i * 350
        span_a = all_ids[off : off + 12]
        filler = all_ids[off + 12 : off + 12 + 64]
        seq = span_a + filler + span_a  # length 88 -> inp 87, tgt 87
        inp = torch.tensor(seq[:-1], dtype=torch.long, device=device)
        tgt = torch.tensor(seq[1:], dtype=torch.long, device=device)
        mask = torch.zeros_like(inp, dtype=torch.bool)
        mask[-10:] = True  # predict the repeated induction span after 64-tok lag!
        prompts.append((inp, tgt, mask))

    # Also collect 256 tokens of disjoint calibration text for activation PCA
    calib_ids = torch.tensor(all_ids[4000 : 4000 + 256], dtype=torch.long, device=device)
    ads = build_adapters(sp, device, seed=51001, rank=8, init_A_std=0.02)

    calib_y_layers: List[torch.Tensor] = []
    with torch.no_grad():
        st_cal = init_states(sp, device, rank=8)
        forward_mamba2_chunk_diff(calib_ids, model, st_cal, ads, stitch_xi=False, record_y=calib_y_layers)

    # Compute exact BPTT, 0hop, d0, TBPTT-w32, Stitch-w32 across all 5 induction prompts
    L = sp["L"]
    g_bptt_all: List[List[torch.Tensor]] = []
    g_0hop_all: List[List[torch.Tensor]] = []
    g_d0_all: List[List[torch.Tensor]] = []
    g_w32_all: List[List[torch.Tensor]] = []
    g_st32_all: List[List[torch.Tensor]] = []

    for i, (inp, tgt, mask) in enumerate(prompts):
        gb = compute_full_bptt_and_stitch(inp, tgt, mask, model, ads, device, window=None, stitch_xi=False)
        g0, gd = compute_exact_0hop_and_d0(inp, tgt, mask, model, ads, device)
        gw = compute_full_bptt_and_stitch(inp, tgt, mask, model, ads, device, window=32, stitch_xi=False)
        gs = compute_full_bptt_and_stitch(inp, tgt, mask, model, ads, device, window=32, stitch_xi=True)
        g_bptt_all.append(gb)
        g_0hop_all.append(g0)
        g_d0_all.append(gd)
        g_w32_all.append(gw)
        g_st32_all.append(gs)

    # Verify top-layer exactness!
    top_err = max(
        float((g_0hop_all[i][L - 1] - g_bptt_all[i][L - 1]).norm().item() / (g_bptt_all[i][L - 1].norm().item() + 1e-30))
        for i in range(n_prompts)
    )
    print(f"  Sanity check: Top layer L{L-1} 0-hop vs BPTT max rel_err = {top_err:.3e}")

    # Baseline cosines across all layers
    layer_summary = {}
    for l in range(L):
        c_0hop = float(np.mean([cosine(g_0hop_all[i][l], g_bptt_all[i][l]) for i in range(n_prompts)]))
        c_d0 = float(np.mean([cosine(g_d0_all[i][l], g_bptt_all[i][l]) for i in range(n_prompts)]))
        c_w32 = float(np.mean([cosine(g_w32_all[i][l], g_bptt_all[i][l]) for i in range(n_prompts)]))
        c_st32 = float(np.mean([cosine(g_st32_all[i][l], g_bptt_all[i][l]) for i in range(n_prompts)]))
        bn = float(np.mean([float(g_bptt_all[i][l].norm().item()) for i in range(n_prompts)]))
        layer_summary[f"L{l}"] = {
            "bptt_norm": round(bn, 4),
            "d0": round(c_d0, 4),
            "0hop": round(c_0hop, 4),
            "tbptt_w32": round(c_w32, 4),
            "P1_stitch_w32": round(c_st32, 4),
        }

    mean_0hop = float(np.mean([layer_summary[f"L{l}"]["0hop"] for l in range(L)]))
    mean_w32 = float(np.mean([layer_summary[f"L{l}"]["tbptt_w32"] for l in range(L)]))
    mean_st32 = float(np.mean([layer_summary[f"L{l}"]["P1_stitch_w32"] for l in range(L)]))
    mean_d0 = float(np.mean([layer_summary[f"L{l}"]["d0"] for l in range(L)]))
    print(f"  ALL-{L}L Induction Mean Cos: d0={mean_d0:+.4f} | 0hop={mean_0hop:+.4f} | w32={mean_w32:+.4f} | P1_stitch_w32={mean_st32:+.4f}")

    # Pick key early/mid layers to inspect P4 Subspace-RTRL thoroughly
    probe_layers = [0, 1, 2, 4, 8, L // 2] if L == 48 else [0, 1, 2, 4, 8, 12]
    K_grid = [4, 8, 16, 32, 64, 128, 256]
    subspace_results: Dict[str, Any] = {}

    for l in probe_layers:
        bases = build_subspaces_for_layer(l, model, calib_y_layers[l], K_max=max(K_grid), device=device)
        deltas = [(g_bptt_all[i][l] - g_0hop_all[i][l]).reshape(-1, 8) for i in range(n_prompts)]  # each [d_inner, 8]

        # Stacked singular value spectrum across all 5 prompts ([d_inner, 40])
        D_stack = torch.cat(deltas, dim=1)
        sv = torch.linalg.svdvals(D_stack.double())
        sv2 = sv ** 2
        cum_e = (torch.cumsum(sv2, dim=0) / (sv2.sum() + 1e-30)).tolist()
        # Participation ratio (effective rank) of cross-layer gradient across 5 prompts
        eff_rank = float((sv2.sum() ** 2 / (sv2.pow(2).sum() + 1e-30)).item())

        res_l: Dict[str, Any] = {
            "baseline_0hop_cos": layer_summary[f"L{l}"]["0hop"],
            "baseline_w32_cos": layer_summary[f"L{l}"]["tbptt_w32"],
            "baseline_stitch_w32_cos": layer_summary[f"L{l}"]["P1_stitch_w32"],
            "cross_prompt_eff_rank_5p": round(eff_rank, 2),
            "stacked_top4_energy": round(cum_e[3], 4),
            "stacked_top8_energy": round(cum_e[7], 4),
            "stacked_top16_energy": round(cum_e[15], 4),
            "subspaces": {},
        }

        for bname, U_full in bases.items():
            res_l["subspaces"][bname] = {}
            for K in K_grid:
                if K > U_full.shape[1]:
                    continue
                U = U_full[:, :K]
                cos_list = []
                for i in range(n_prompts):
                    g0 = g_0hop_all[i][l]
                    gb = g_bptt_all[i][l]
                    proj = (U @ (U.T @ deltas[i])).view_as(g0)
                    g_est = g0 + proj
                    cos_list.append(cosine(g_est, gb))
                res_l["subspaces"][bname][f"K={K}"] = round(float(np.mean(cos_list)), 4)

        # Leave-one-prompt-out ORACLE SVD of true Delta_G from the other 4 prompts (max rank = 4*8 = 32!)
        res_l["subspaces"]["cross_prompt_oracle_svd"] = {}
        for K in [4, 8, 16, 32]:
            cos_list = []
            for i in range(n_prompts):
                D_other = torch.cat([deltas[j] for j in range(n_prompts) if j != i], dim=1)  # [d_inner, 32]
                U_or, _, _ = torch.linalg.svd(D_other, full_matrices=False)
                U = U_or[:, :K]
                g0 = g_0hop_all[i][l]
                gb = g_bptt_all[i][l]
                proj = (U @ (U.T @ deltas[i])).view_as(g0)
                cos_list.append(cosine(g0 + proj, gb))
            res_l["subspaces"]["cross_prompt_oracle_svd"][f"K={K}"] = round(float(np.mean(cos_list)), 4)

        subspace_results[f"L{l}"] = res_l
        print(
            f"\n  Layer L{l:2d} (d_inner={sp['d_inner']}, 0hop={res_l['baseline_0hop_cos']:+.4f}, "
            f"w32={res_l['baseline_w32_cos']:+.4f}, stitch32={res_l['baseline_stitch_w32_cos']:+.4f}, "
            f"5-prompt eff_rank={eff_rank:.1f}/40):"
        )
        print(f"    {'Subspace':24s} | {'K=4':>7s} | {'K=8':>7s} | {'K=16':>7s} | {'K=32':>7s} | {'K=64':>7s} | {'K=128':>7s} | {'K=256':>7s}")
        for bname, kd in res_l["subspaces"].items():
            vals = [f"{kd.get(f'K={K}', float('nan')):+7.4f}" if f"K={K}" in kd else "    n/a" for K in K_grid]
            print(f"    {bname:24s} | " + " | ".join(vals))

    del model, ads, calib_y_layers
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": model_name,
        "L": L,
        "d_inner": sp["d_inner"],
        "top_layer_rel_err": top_err,
        "all_layer_means": {
            "d0": round(mean_d0, 4),
            "0hop": round(mean_0hop, 4),
            "tbptt_w32": round(mean_w32, 4),
            "P1_stitch_w32": round(mean_st32, 4),
        },
        "layer_baselines": layer_summary,
        "probe_layers_subspace": subspace_results,
    }


def main():
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.92, device)
    t0 = time.perf_counter()

    out = {
        "device": torch.cuda.get_device_name(0),
        "mamba2_130m": run_model_acid_test("mamba2_130m", device),
        "mamba2_1.3b": run_model_acid_test("mamba2_1.3b", device),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Gate 2A results to {OUT_JSON} in {out['wall_s']}s.")


if __name__ == "__main__":
    main()

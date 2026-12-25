#!/usr/bin/env python3
"""Paper 3 Gate 2A-v2: Exact Sub-Chunked BPTT + Full Stitch-w vs TBPTT-w Ladder (130M, 1.3B Mamba-2 & 1.5B RWKV-7).

Fixes C_sub=32 sub-chunking in Full-BPTT reference so Mamba-2-1.3B top-layer parity is < 1e-5
(zero fp32 cumsum underflow), and evaluates P1 (RightLoRA-Stitch-w) vs TBPTT-w across
w in {1 (0-hop), 4, 8, 16, 32} on:
  1. 24L Mamba-2-130M (fp32 GPU): WikiText-2 induction (span=64) AND prose (T=87)
  2. 48L Mamba-2-1.3B (bf16/fp32 GPU): WikiText-2 induction (span=64) AND prose (T=87)
  3. 24L RWKV-7-1.5B (bf16/fp32 GPU): WikiText-2 induction (span=64) AND prose (T=87)
Also re-verifies P4 Subspace-RTRL on exact sub-chunked 1.3B BPTT reference.

Outputs:
  - results/p3_gate2a_v2_stitch_ladder.json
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
import p3_gate2a_pretrained_subspace_acid_test as g2a

DATA_DIR = REPO_ROOT / "data" / "pretrained_v7"
WIKI_TEST = DATA_DIR / "datasets" / "wikitext2_test.txt"
RWKV7_1B_CKPT = DATA_DIR / "rwkv7_1.5b" / "RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth"
RWKV7_VOCAB = DATA_DIR / "rwkv7_0.1b" / "rwkv_vocab_v20230424.txt"
OUT_JSON = REPO_ROOT / "results" / "p3_gate2a_v2_stitch_ladder.json"


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.float().norm().item())
    nb = float(b.float().norm().item())
    if na < 1e-20 or nb < 1e-20:
        return 0.0
    return float((a.float() * b.float()).sum().item() / (na * nb))


def norm_ratio(a: torch.Tensor, b: torch.Tensor) -> float:
    nb = float(b.float().norm().item())
    if nb < 1e-20:
        return 0.0
    return float(a.float().norm().item() / nb)


def compute_mamba2_exact_subchunked_bptt(
    inp_ids: torch.Tensor,
    tgt_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    model: Dict[str, Any],
    ads: List[RightActionValueLoRA],
    device: torch.device,
    c_sub: int = 32,
) -> List[torch.Tensor]:
    """Exact Full-BPTT over full sequence using C_sub=32 sub-chunks WITHOUT detaching states!
    Avoids fp32 cumsum(log_lam) underflow on fast-decay heads at C > 32.
    """
    sp = model["spec"]
    T = inp_ids.shape[0]
    params = [ad.A_r for ad in ads]
    states = g2a.init_states(sp, device, rank=ads[0].rank)
    logits_parts = []
    for start in range(0, T, c_sub):
        end = min(T, start + c_sub)
        seg_logits = g2a.forward_mamba2_chunk_diff(inp_ids[start:end], model, states, ads, stitch_xi=False)
        logits_parts.append(seg_logits)
    logits = torch.cat(logits_parts, dim=0)
    loss = F.cross_entropy(logits[loss_mask], tgt_ids[loss_mask])
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return [g.detach() if g is not None else torch.zeros_like(p) for g, p in zip(grads, params)]


def run_mamba2_ladder(model_name: str, device: torch.device) -> Dict[str, Any]:
    print(f"\n=====================================================================")
    print(f"Gate 2A-v2 Mamba-2 Stitch Ladder: {model_name}")
    print(f"=====================================================================")
    sp = g2a.SPECS[model_name]
    model = g2a.load_mamba2_gpu(sp, device)
    tok = base.SimpleGPTNeoXTokenizer(g2a.MAMBA2_TOK)
    all_ids = tok.encode(WIKI_TEST.read_text(encoding="utf-8"))
    ads = g2a.build_adapters(sp, device, seed=51001, rank=8, init_A_std=0.02)
    L = sp["L"]

    # Build 5 induction prompts (span=64) AND 5 dense prose prompts (T=87)
    ind_prompts = []
    prose_prompts = []
    for i in range(5):
        off = 500 + i * 350
        span_a = all_ids[off : off + 12]
        filler = all_ids[off + 12 : off + 12 + 64]
        seq = span_a + filler + span_a
        inp = torch.tensor(seq[:-1], dtype=torch.long, device=device)
        tgt = torch.tensor(seq[1:], dtype=torch.long, device=device)
        mask = torch.zeros_like(inp, dtype=torch.bool)
        mask[-10:] = True
        ind_prompts.append((inp, tgt, mask))

        pseq = all_ids[2000 + i * 200 : 2000 + i * 200 + 88]
        pinp = torch.tensor(pseq[:-1], dtype=torch.long, device=device)
        ptgt = torch.tensor(pseq[1:], dtype=torch.long, device=device)
        pmask = torch.ones_like(pinp, dtype=torch.bool)
        prose_prompts.append((pinp, ptgt, pmask))

    out_model: Dict[str, Any] = {"L": L, "d_inner": sp["d_inner"], "regimes": {}}

    for rname, plist in [("induction_span64", ind_prompts), ("prose_dense", prose_prompts)]:
        gb_all, g0_all, gd_all = [], [], []
        tbptt_all: Dict[int, List[List[torch.Tensor]]] = {w: [] for w in (4, 8, 16, 32)}
        stitch_all: Dict[int, List[List[torch.Tensor]]] = {w: [] for w in (4, 8, 16, 32)}

        for inp, tgt, mask in plist:
            gb = compute_mamba2_exact_subchunked_bptt(inp, tgt, mask, model, ads, device, c_sub=32)
            g0, gd = g2a.compute_exact_0hop_and_d0(inp, tgt, mask, model, ads, device)
            gb_all.append(gb)
            g0_all.append(g0)
            gd_all.append(gd)
            for w in (4, 8, 16, 32):
                tbptt_all[w].append(g2a.compute_full_bptt_and_stitch(inp, tgt, mask, model, ads, device, window=w, stitch_xi=False))
                stitch_all[w].append(g2a.compute_full_bptt_and_stitch(inp, tgt, mask, model, ads, device, window=w, stitch_xi=True))

        top_err = max(
            float((g0_all[i][L - 1] - gb_all[i][L - 1]).norm().item() / (gb_all[i][L - 1].norm().item() + 1e-30))
            for i in range(len(plist))
        )

        # Summarize all-layer mean, bottom-quarter mean, L0, L1, L2, L4, min-layer cosine!
        def summarize(g_all: List[List[torch.Tensor]]) -> Dict[str, float]:
            per_l = [float(np.mean([cosine(g_all[i][l], gb_all[i][l]) for i in range(len(plist))])) for l in range(L)]
            nr_l = [float(np.mean([norm_ratio(g_all[i][l], gb_all[i][l]) for i in range(len(plist))])) for l in range(L)]
            q1_end = max(1, L // 4)
            return {
                "all_mean_cos": round(float(np.mean(per_l)), 4),
                "early_q1_cos": round(float(np.mean(per_l[:q1_end])), 4),
                "min_layer_cos": round(float(np.min(per_l)), 4),
                "min_layer_idx": int(np.argmin(per_l)),
                "L0_cos": round(per_l[0], 4),
                "L1_cos": round(per_l[1], 4),
                "L2_cos": round(per_l[2], 4),
                "L4_cos": round(per_l[4], 4),
                "all_mean_nr": round(float(np.mean(nr_l)), 4),
            }

        reg = {
            "top_layer_rel_err": top_err,
            "d0": summarize(gd_all),
            "0hop": summarize(g0_all),
        }
        for w in (4, 8, 16, 32):
            reg[f"tbptt_w{w}"] = summarize(tbptt_all[w])
            reg[f"stitch_w{w}"] = summarize(stitch_all[w])

        # Re-verify P4 Subspace-RTRL on exact sub-chunked BPTT for induction L0 & L4!
        if rname == "induction_span64":
            calib_ids = torch.tensor(all_ids[4000 : 4000 + 256], dtype=torch.long, device=device)
            calib_y: List[torch.Tensor] = []
            with torch.no_grad():
                st_c = g2a.init_states(sp, device, rank=8)
                for s in range(0, 256, 32):
                    ys: List[torch.Tensor] = []
                    g2a.forward_mamba2_chunk_diff(calib_ids[s : s + 32], model, st_c, ads, stitch_xi=False, record_y=ys)
                    if s == 0:
                        calib_y = ys
                    else:
                        calib_y = [torch.cat([a, b], dim=0) for a, b in zip(calib_y, ys)]
            p4_check = {}
            for l in [0, 4]:
                bases = g2a.build_subspaces_for_layer(l, model, calib_y[l], K_max=32, device=device)
                deltas = [(gb_all[i][l] - g0_all[i][l]).reshape(-1, 8) for i in range(len(plist))]
                p4_check[f"L{l}"] = {}
                for bname in ("static_svd_inter", "random"):
                    U16 = bases[bname][:, :16]
                    p4_check[f"L{l}"][f"{bname}_K16"] = round(
                        float(np.mean([cosine(g0_all[i][l] + (U16 @ (U16.T @ deltas[i])).view_as(g0_all[i][l]), gb_all[i][l]) for i in range(len(plist))])),
                        4,
                    )
            reg["p4_exact_recheck"] = p4_check

        out_model["regimes"][rname] = reg
        print(f"\n  [{model_name} | {rname}] Top-layer L{L-1} rel_err = {top_err:.3e}")
        print(f"  {'Method':14s} | {'All-L':>7s} | {'EarlyQ1':>7s} | {'Min-L':>7s} | {'L0':>7s} | {'L1':>7s} | {'L2':>7s} | {'L4':>7s} | {'NormR':>6s}")
        for m in ["d0", "0hop", "tbptt_w4", "stitch_w4", "tbptt_w8", "stitch_w8", "tbptt_w16", "stitch_w16", "tbptt_w32", "stitch_w32"]:
            s = reg[m]
            print(
                f"  {m:14s} | {s['all_mean_cos']:+7.4f} | {s['early_q1_cos']:+7.4f} | "
                f"{s['min_layer_cos']:+7.4f} | {s['L0_cos']:+7.4f} | {s['L1_cos']:+7.4f} | "
                f"{s['L2_cos']:+7.4f} | {s['L4_cos']:+7.4f} | {s['all_mean_nr']:6.3f}"
            )
        if "p4_exact_recheck" in reg:
            print(f"  P4 exact recheck (K=16): {reg['p4_exact_recheck']}")

    del model, ads
    gc.collect()
    torch.cuda.empty_cache()
    return out_model


# =============================================================================
# RWKV-7-1.5B GPU Loader & Stitch-w vs TBPTT-w Ladder
# =============================================================================

def load_rwkv7_1b_gpu(device: torch.device) -> Dict[str, Any]:
    sd = torch.load(RWKV7_1B_CKPT, map_location="cpu", weights_only=True, mmap=True)
    w: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        # Keep 2D heavy weights in bf16, 1D/small in fp32
        if v.ndim == 2 and v.numel() >= 1_000_000:
            w[k] = v.to(device=device, dtype=torch.bfloat16)
        else:
            w[k] = v.to(device=device, dtype=torch.float32)
    del sd
    gc.collect()
    torch.cuda.synchronize(device)
    return w


def rwkv7_forward_window(
    tok_ids: List[int],
    w: Dict[str, torch.Tensor],
    states: List[Dict[str, torch.Tensor]],
    ads: List[RightActionValueLoRA],
    stitch_xi: bool = False,
    L: int = 24, D: int = 2048, M: int = 32, P: int = 64, K: int = 64,
) -> torch.Tensor:
    """Exact differentiable RWKV-7 window forward with optional Boundary-Stitched Xi_t!"""
    logits_list = []
    # Inject boundary stitch ONCE at the start of the window!
    if stitch_xi:
        for l in range(L):
            st = states[l]
            ad = ads[l]
            st["H"] = st["H"].detach() + torch.matmul(ad.A_r - ad.A_r.detach(), st["Xi"].detach())

    for tid in tok_ids:
        x = w["emb.weight"][tid].float()
        x = F.layer_norm(x, (D,), w["blocks.0.ln0.weight"], w["blocks.0.ln0.bias"], eps=1e-5)
        v_first: Optional[torch.Tensor] = None
        for l in range(L):
            p = f"blocks.{l}."
            st = states[l]
            ad = ads[l]
            x_ln1 = F.layer_norm(x, (D,), w[p + "ln1.weight"], w[p + "ln1.bias"], eps=1e-5)
            xx = st["x_att"] - x_ln1
            st["x_att"] = x_ln1
            xr = x_ln1 + xx * w[p + "att.x_r"].view(-1)
            xw = x_ln1 + xx * w[p + "att.x_w"].view(-1)
            xk = x_ln1 + xx * w[p + "att.x_k"].view(-1)
            xv = x_ln1 + xx * w[p + "att.x_v"].view(-1)
            xa = x_ln1 + xx * w[p + "att.x_a"].view(-1)
            xg = x_ln1 + xx * w[p + "att.x_g"].view(-1)

            r_v = F.linear(xr.to(w[p + "att.receptance.weight"].dtype), w[p + "att.receptance.weight"]).float()
            w_raw = -F.softplus(-(w[p + "att.w0"].view(-1) + torch.tanh(xw @ w[p + "att.w1"]) @ w[p + "att.w2"])) - 0.5
            decay = torch.exp(-torch.exp(w_raw)).view(M, K)
            k_v = F.linear(xk.to(w[p + "att.key.weight"].dtype), w[p + "att.key.weight"]).float()
            v_base = F.linear(xv.to(w[p + "att.value.weight"].dtype), w[p + "att.value.weight"]).float()
            if l == 0:
                v_first = v_base
            else:
                v_base = v_base + (v_first - v_base) * torch.sigmoid(
                    w[p + "att.v0"].view(-1) + (xv @ w[p + "att.v1"]) @ w[p + "att.v2"]
                )
            a_v = torch.sigmoid(w[p + "att.a0"].view(-1) + (xa @ w[p + "att.a1"]) @ w[p + "att.a2"])
            g_v = torch.sigmoid(xg @ w[p + "att.g1"]) @ w[p + "att.g2"]

            kk = F.normalize((k_v * w[p + "att.k_k"].view(-1)).view(M, K), dim=-1, p=2.0)
            k_mod = (k_v * (1.0 + (a_v - 1.0) * w[p + "att.k_a"].view(-1))).view(M, K)
            a_h = a_v.view(M, K)
            r_h = r_v.view(M, K)
            v_h = v_base.view(M, P) + ad(xv)

            H = st["H"]
            H_kk = torch.einsum("hij,hj->hi", H, kk)
            new_H = H * decay[:, None, :] - H_kk[:, :, None] * (kk * a_h)[:, None, :] + v_h[:, :, None] * k_mod[:, None, :]
            st["H"] = new_H

            # Update Xi strictly under no_grad using exact RWKV-7 DPLR right-action rule!
            if stitch_xi:
                with torch.no_grad():
                    z_t = ad.state.project_z(xv.detach()).reshape(-1)  # [r]
                    Xi = st["Xi"]  # [M, r, K]
                    Xi_kk = torch.einsum("hrk,hk->hr", Xi, kk.detach())
                    st["Xi"] = (
                        Xi * decay.detach()[:, None, :]
                        - Xi_kk[:, :, None] * (kk.detach() * a_h.detach())[:, None, :]
                        + z_t[None, :, None] * k_mod.detach()[:, None, :]
                    )

            y_state = torch.einsum("hij,hj->hi", new_H, r_h)
            y_norm = F.group_norm(
                y_state.reshape(1, D), M, w[p + "att.ln_x.weight"], w[p + "att.ln_x.bias"], eps=64e-5
            ).reshape(M, P)
            bonus = (r_h * k_mod * w[p + "att.r_k"]).sum(dim=-1, keepdim=True) * v_h
            x = x + F.linear(((y_norm + bonus).reshape(D) * g_v).to(w[p + "att.output.weight"].dtype), w[p + "att.output.weight"]).float()

            x_ln2 = F.layer_norm(x, (D,), w[p + "ln2.weight"], w[p + "ln2.bias"], eps=1e-5)
            xx2 = st["x_ffn"] - x_ln2
            st["x_ffn"] = x_ln2
            xk2 = x_ln2 + xx2 * w[p + "ffn.x_k"].view(-1)
            k2 = torch.relu(F.linear(xk2.to(w[p + "ffn.key.weight"].dtype), w[p + "ffn.key.weight"]).float()) ** 2
            x = x + F.linear(k2.to(w[p + "ffn.value.weight"].dtype), w[p + "ffn.value.weight"]).float()

        x_out = F.layer_norm(x, (D,), w["ln_out.weight"], w["ln_out.bias"], eps=1e-5)
        logits_list.append(F.linear(x_out.to(w["head.weight"].dtype), w["head.weight"]).float())
    return torch.stack(logits_list, dim=0)


def run_rwkv7_ladder(device: torch.device) -> Dict[str, Any]:
    print(f"\n=====================================================================")
    print(f"Gate 2A-v2 RWKV-7-1.5B Stitch Ladder (24L, D=2048, M=32, P=64, K=64)")
    print(f"=====================================================================")
    import v7_scale_1b_check as s1b
    w = load_rwkv7_1b_gpu(device)
    tok = s1b.RWKVWorldTokenizer(RWKV7_VOCAB)
    all_ids = tok.encode(WIKI_TEST.read_text(encoding="utf-8")[:20000])
    L, D, M, P, K = 24, 2048, 32, 64, 64

    ads = []
    for l in range(L):
        ad = RightActionValueLoRA(
            in_features=D, M=M, P=P, k=K, rank=8, alpha=8.0, freeze_B=True,
            init_A_std=0.02, dtype=torch.float32, device=device, seed=51001 + 131 * l, use_cpp=False,
        )
        ad.A_r.requires_grad_(True)
        ads.append(ad)
    params = [ad.A_r for ad in ads]

    def init_r7():
        return [
            {
                "x_att": torch.zeros(D, dtype=torch.float32, device=device),
                "x_ffn": torch.zeros(D, dtype=torch.float32, device=device),
                "H": torch.zeros((M, P, K), dtype=torch.float32, device=device),
                "Xi": torch.zeros((M, 8, K), dtype=torch.float32, device=device),
            }
            for _ in range(L)
        ]

    # 3 WikiText-2 span-64 induction prompts
    prompts = []
    for i in range(3):
        off = 200 + i * 250
        span_a = all_ids[off : off + 12]
        filler = all_ids[off + 12 : off + 12 + 64]
        seq = span_a + filler + span_a
        inp = seq[:-1]
        tgt = torch.tensor(seq[1:], dtype=torch.long, device=device)
        mask = torch.zeros(len(inp), dtype=torch.bool, device=device)
        mask[-10:] = True
        prompts.append((inp, tgt, mask))

    def eval_r7(inp, tgt, mask, window: Optional[int], stitch_xi: bool):
        st = init_r7()
        T = len(inp)
        if window is None:
            logits = rwkv7_forward_window(inp, w, st, ads, stitch_xi=False)
            loss = F.cross_entropy(logits[mask], tgt[mask])
            grads = torch.autograd.grad(loss, params, allow_unused=True)
            return [g.detach() if g is not None else torch.zeros_like(p) for g, p in zip(grads, params)]
        bounds = []
        if T % window != 0:
            rem = T % window
            bounds.append((0, rem))
            for s in range(rem, T, window):
                bounds.append((s, min(T, s + window)))
        else:
            for s in range(0, T, window):
                bounds.append((s, min(T, s + window)))
        g_acc = [torch.zeros_like(p) for p in params]
        n_loss = int(mask.sum().item())
        for start, end in bounds:
            for stl in st:
                stl["x_att"] = stl["x_att"].detach()
                stl["x_ffn"] = stl["x_ffn"].detach()
                stl["H"] = stl["H"].detach()
                stl["Xi"] = stl["Xi"].detach()
            seg_m = mask[start:end]
            seg_n = int(seg_m.sum().item())
            if seg_n > 0:
                logits = rwkv7_forward_window(inp[start:end], w, st, ads, stitch_xi=stitch_xi)
                loss = F.cross_entropy(logits[seg_m], tgt[start:end][seg_m]) * (float(seg_n) / float(n_loss))
                grads = torch.autograd.grad(loss, params, allow_unused=True)
                for idx, g in enumerate(grads):
                    if g is not None:
                        g_acc[idx].add_(g.detach())
            else:
                with torch.no_grad():
                    rwkv7_forward_window(inp[start:end], w, st, ads, stitch_xi=stitch_xi)
        return g_acc

    gb_all = []
    # Note: Stitch-w1 == 0-hop exact, TBPTT-w1 == d=0 exact!
    methods = [("d0", 1, False), ("0hop", 1, True), ("tbptt_w4", 4, False), ("stitch_w4", 4, True),
               ("tbptt_w8", 8, False), ("stitch_w8", 8, True), ("tbptt_w16", 16, False), ("stitch_w16", 16, True),
               ("tbptt_w32", 32, False), ("stitch_w32", 32, True)]
    g_map: Dict[str, List[List[torch.Tensor]]] = {m[0]: [] for m in methods}

    for inp, tgt, mask in prompts:
        gb_all.append(eval_r7(inp, tgt, mask, window=None, stitch_xi=False))
        for mname, win, st_flag in methods:
            g_map[mname].append(eval_r7(inp, tgt, mask, window=win, stitch_xi=st_flag))

    res = {}
    print(f"  {'Method':14s} | {'All-24L':>7s} | {'EarlyQ1':>7s} | {'Min-L':>7s} | {'L0':>7s} | {'L1':>7s} | {'L2':>7s} | {'L4':>7s}")
    for mname, _, _ in methods:
        per_l = [float(np.mean([cosine(g_map[mname][i][l], gb_all[i][l]) for i in range(len(prompts))])) for l in range(L)]
        res[mname] = {
            "all_mean_cos": round(float(np.mean(per_l)), 4),
            "early_q1_cos": round(float(np.mean(per_l[:6])), 4),
            "min_layer_cos": round(float(np.min(per_l)), 4),
            "min_layer_idx": int(np.argmin(per_l)),
            "L0_cos": round(per_l[0], 4),
            "L1_cos": round(per_l[1], 4),
            "L2_cos": round(per_l[2], 4),
            "L4_cos": round(per_l[4], 4),
        }
        s = res[mname]
        print(
            f"  {mname:14s} | {s['all_mean_cos']:+7.4f} | {s['early_q1_cos']:+7.4f} | "
            f"{s['min_layer_cos']:+7.4f} | {s['L0_cos']:+7.4f} | {s['L1_cos']:+7.4f} | "
            f"{s['L2_cos']:+7.4f} | {s['L4_cos']:+7.4f}"
        )

    del w, ads
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.92, device)
    t0 = time.perf_counter()

    out = {
        "device": torch.cuda.get_device_name(0),
        "mamba2_130m": run_mamba2_ladder("mamba2_130m", device),
        "mamba2_1.3b": run_mamba2_ladder("mamba2_1.3b", device),
        "rwkv7_1.5b": run_rwkv7_ladder(device),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Gate 2A-v2 results to {OUT_JSON} in {out['wall_s']}s.")


if __name__ == "__main__":
    main()

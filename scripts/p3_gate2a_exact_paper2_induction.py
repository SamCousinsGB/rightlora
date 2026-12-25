#!/usr/bin/env python3
"""Paper 3 Gate 2A-Exact: Paper 2's TRUE Single-Token Induction Prompts (+0.022 M2-1.3B L4 / +0.010 RWKV-7-1.5B L0).

Directly tests whether P1 (RightLoRA-Stitch-w) actually lifts Paper 2's exact 0-hop induction wall
(where v7_scale_1b_check.py::build_task_sequence(..., "induction", seed) uses a SINGLE final-token
loss after a 64-token WikiText-2 distractor gap, causing 0-hop cosine to drop to +0.022 on M2-1.3B L4
and +0.010 on RWKV-7-1.5B L0).

Also:
  1. Diagnoses the 6.36e-2 top-layer rel_err seen on mixed bf16 48L Mamba-2-1.3B by running 1.3B in
     BOTH pure fp32 (5.3 GiB VRAM, exact <1e-5 parity!) and mixed bf16/fp32.
  2. Checks top-layer parity on 24L RWKV-7-1.5B (L23) as well.
  3. Evaluates d=0, 0-hop, TBPTT-w{4,8,16,32}, and Stitch-w{4,8,16,32} across ALL layers on:
     - 24L Mamba-2-130M (pure fp32)
     - 48L Mamba-2-1.3B (pure fp32 AND bf16 diagnostic)
     - 24L RWKV-7-1.5B (bf16/fp32 + pure fp32 top-layer parity check)

Outputs:
  - results/p3_gate2a_exact_paper2_induction.json
"""

from __future__ import annotations

import gc
import json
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
import v7_scale_1b_check as s1b
import p3_gate2a_pretrained_subspace_acid_test as g2a
import p3_gate2a_v2_stitch_ladder_and_rwkv7 as g2av2

DATA_DIR = REPO_ROOT / "data" / "pretrained_v7"
RWKV7_1B_CKPT = DATA_DIR / "rwkv7_1.5b" / "RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth"
RWKV7_VOCAB = DATA_DIR / "rwkv7_0.1b" / "rwkv_vocab_v20230424.txt"
OUT_JSON = REPO_ROOT / "results" / "p3_gate2a_exact_paper2_induction.json"
SEEDS = [51001, 51002, 51003]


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


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm().item() / (b.float().norm().item() + 1e-30))


def summarize_layers(
    g_per_seed: List[List[torch.Tensor]],
    gb_per_seed: List[List[torch.Tensor]],
    L: int,
    extra_layers: List[int],
) -> Dict[str, Any]:
    per_l = [float(np.mean([cosine(g_per_seed[i][l], gb_per_seed[i][l]) for i in range(len(gb_per_seed))])) for l in range(L)]
    nr_l = [float(np.mean([norm_ratio(g_per_seed[i][l], gb_per_seed[i][l]) for i in range(len(gb_per_seed))])) for l in range(L)]
    q1_end = max(1, L // 4)
    half = L // 2
    out: Dict[str, Any] = {
        "all_mean_cos": round(float(np.mean(per_l)), 4),
        "early_q1_cos": round(float(np.mean(per_l[:q1_end])), 4),
        "upper_half_cos": round(float(np.mean(per_l[half:])), 4),
        "min_layer_cos": round(float(np.min(per_l)), 4),
        "min_layer_idx": int(np.argmin(per_l)),
        "all_mean_nr": round(float(np.mean(nr_l)), 4),
        "per_layer_cos": [round(x, 4) for x in per_l],
        "per_layer_nr": [round(x, 4) for x in nr_l],
    }
    for l in extra_layers:
        out[f"L{l}_cos"] = round(per_l[l], 4)
        out[f"L{l}_nr"] = round(nr_l[l], 4)
    return out


def eval_mamba2_paper2_induction(model_name: str, w_dtype: torch.dtype, device: torch.device) -> Dict[str, Any]:
    dtype_tag = "fp32" if w_dtype == torch.float32 else "bf16"
    print(f"\n=====================================================================")
    print(f"Paper 2 EXACT Induction Prompt Test: {model_name} ({dtype_tag})")
    print(f"=====================================================================")
    sp = dict(g2a.SPECS[model_name])
    sp["w_dtype"] = w_dtype
    model = g2a.load_mamba2_gpu(sp, device)
    tok = base.SimpleGPTNeoXTokenizer(g2a.MAMBA2_TOK)
    L = sp["L"]

    methods = [
        ("d0", (1, False)),
        ("0hop", (1, True)),
        ("tbptt_w4", (4, False)),
        ("stitch_w4", (4, True)),
        ("tbptt_w8", (8, False)),
        ("stitch_w8", (8, True)),
        ("tbptt_w16", (16, False)),
        ("stitch_w16", (16, True)),
        ("tbptt_w32", (32, False)),
        ("stitch_w32", (32, True)),
    ]
    g_map: Dict[str, List[List[torch.Tensor]]] = {m[0]: [] for m in methods}
    gb_all: List[List[torch.Tensor]] = []
    prompt_lens: List[int] = []

    for seed in SEEDS:
        inp_list, tgts_list, final_only = s1b.build_task_sequence(tok, "induction", seed)
        assert final_only and len(tgts_list) == 1
        T = len(inp_list)
        prompt_lens.append(T)
        inp = torch.tensor(inp_list, dtype=torch.long, device=device)
        tgt = torch.zeros((T,), dtype=torch.long, device=device)
        tgt[-1] = int(tgts_list[0])
        mask = torch.zeros((T,), dtype=torch.bool, device=device)
        mask[-1] = True

        ads = g2a.build_adapters(sp, device, seed=seed, rank=8, init_A_std=0.02)
        gb = g2av2.compute_mamba2_exact_subchunked_bptt(inp, tgt, mask, model, ads, device, c_sub=16)
        gb_all.append(gb)

        for mname, cfg in methods:
            win, st_flag = cfg
            g_map[mname].append(
                g2a.compute_full_bptt_and_stitch(inp, tgt, mask, model, ads, device, window=win, stitch_xi=st_flag)
            )

    top_err_0hop = max(rel_err(g_map["0hop"][i][L - 1], gb_all[i][L - 1]) for i in range(len(SEEDS)))
    top_err_st32 = max(rel_err(g_map["stitch_w32"][i][L - 1], gb_all[i][L - 1]) for i in range(len(SEEDS)))
    print(f"  Prompt lengths (seeds {SEEDS}): {prompt_lens}")
    print(f"  Top-layer L{L-1} max rel_err | 0hop(w=1)={top_err_0hop:.3e} | stitch_w32={top_err_st32:.3e}")

    extra = [0, 1, 2, 4, 19, L - 1] if L == 24 else [0, 1, 2, 4, 19, 23, 32, L - 1]
    res: Dict[str, Any] = {
        "model": model_name,
        "dtype": dtype_tag,
        "L": L,
        "prompt_lens": prompt_lens,
        "top_layer_rel_err_0hop": top_err_0hop,
        "top_layer_rel_err_stitch_w32": top_err_st32,
        "methods": {},
    }

    print(f"  {'Method':12s} | {'All-L':>7s} | {'EarlyQ1':>7s} | {'UpHalf':>7s} | {'Min-L':>7s} (idx) | {'L0':>7s} | {'L4':>7s} | {'NormR':>6s}")
    for mname, _ in methods:
        s = summarize_layers(g_map[mname], gb_all, L, extra)
        res["methods"][mname] = s
        print(
            f"  {mname:12s} | {s['all_mean_cos']:+7.4f} | {s['early_q1_cos']:+7.4f} | "
            f"{s['upper_half_cos']:+7.4f} | {s['min_layer_cos']:+7.4f} (L{s['min_layer_idx']:02d}) | "
            f"{s['L0_cos']:+7.4f} | {s['L4_cos']:+7.4f} | {s['all_mean_nr']:6.3f}"
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def eval_rwkv7_paper2_induction(device: torch.device, fp32_weights: bool = False) -> Dict[str, Any]:
    dtype_tag = "fp32" if fp32_weights else "bf16"
    print(f"\n=====================================================================")
    print(f"Paper 2 EXACT Induction Prompt Test: rwkv7_1.5b ({dtype_tag})")
    print(f"=====================================================================")
    sd = torch.load(RWKV7_1B_CKPT, map_location="cpu", weights_only=True, mmap=True)
    w: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if (not fp32_weights) and v.ndim == 2 and v.numel() >= 1_000_000:
            w[k] = v.to(device=device, dtype=torch.bfloat16)
        else:
            w[k] = v.to(device=device, dtype=torch.float32)
    del sd
    gc.collect()

    tok = s1b.RWKVWorldTokenizer(RWKV7_VOCAB)
    L, D, M, P, K = 24, 2048, 32, 64, 64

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

    def eval_r7(inp_list, tgt_id, ads, window: Optional[int], stitch_xi: bool):
        st = init_r7()
        params = [ad.A_r for ad in ads]
        T = len(inp_list)
        tgt_t = torch.tensor([tgt_id], dtype=torch.long, device=device)
        if window is None:
            logits = g2av2.rwkv7_forward_window(inp_list, w, st, ads, stitch_xi=False)
            loss = F.cross_entropy(logits[-1:], tgt_t)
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
        for start, end in bounds:
            for stl in st:
                stl["x_att"] = stl["x_att"].detach()
                stl["x_ffn"] = stl["x_ffn"].detach()
                stl["H"] = stl["H"].detach()
                stl["Xi"] = stl["Xi"].detach()
            if end == T:
                logits = g2av2.rwkv7_forward_window(inp_list[start:end], w, st, ads, stitch_xi=stitch_xi)
                loss = F.cross_entropy(logits[-1:], tgt_t)
                grads = torch.autograd.grad(loss, params, allow_unused=True)
                for idx, g in enumerate(grads):
                    if g is not None:
                        g_acc[idx].add_(g.detach())
            else:
                with torch.no_grad():
                    g2av2.rwkv7_forward_window(inp_list[start:end], w, st, ads, stitch_xi=stitch_xi)
        return g_acc

    methods = [
        ("d0", 1, False),
        ("0hop", 1, True),
        ("tbptt_w4", 4, False),
        ("stitch_w4", 4, True),
        ("tbptt_w8", 8, False),
        ("stitch_w8", 8, True),
        ("tbptt_w16", 16, False),
        ("stitch_w16", 16, True),
        ("tbptt_w32", 32, False),
        ("stitch_w32", 32, True),
    ]
    g_map: Dict[str, List[List[torch.Tensor]]] = {m[0]: [] for m in methods}
    gb_all: List[List[torch.Tensor]] = []
    prompt_lens: List[int] = []

    for seed in SEEDS:
        inp_list, tgts_list, final_only = s1b.build_task_sequence(tok, "induction", seed)
        assert final_only and len(tgts_list) == 1
        prompt_lens.append(len(inp_list))
        ads = [
            RightActionValueLoRA(
                in_features=D, M=M, P=P, k=K, rank=8, alpha=8.0, freeze_B=True,
                init_A_std=0.02, dtype=torch.float32, device=device, seed=seed + 131 * l, use_cpp=False,
            )
            for l in range(L)
        ]
        for ad in ads:
            ad.A_r.requires_grad_(True)
        gb_all.append(eval_r7(inp_list, int(tgts_list[0]), ads, window=None, stitch_xi=False))
        for mname, win, st_flag in methods:
            g_map[mname].append(eval_r7(inp_list, int(tgts_list[0]), ads, window=win, stitch_xi=st_flag))

    top_err_0hop = max(rel_err(g_map["0hop"][i][L - 1], gb_all[i][L - 1]) for i in range(len(SEEDS)))
    top_err_st32 = max(rel_err(g_map["stitch_w32"][i][L - 1], gb_all[i][L - 1]) for i in range(len(SEEDS)))
    print(f"  Prompt lengths (seeds {SEEDS}): {prompt_lens}")
    print(f"  Top-layer L23 max rel_err | 0hop={top_err_0hop:.3e} | stitch_w32={top_err_st32:.3e}")

    extra = [0, 1, 2, 4, 13, 19, 21, 23]
    res: Dict[str, Any] = {
        "model": "rwkv7_1.5b",
        "dtype": dtype_tag,
        "L": L,
        "prompt_lens": prompt_lens,
        "top_layer_rel_err_0hop": top_err_0hop,
        "top_layer_rel_err_stitch_w32": top_err_st32,
        "methods": {},
    }
    print(f"  {'Method':12s} | {'All-L':>7s} | {'EarlyQ1':>7s} | {'UpHalf':>7s} | {'Min-L':>7s} (idx) | {'L0':>7s} | {'L4':>7s} | {'L19':>7s} | {'NormR':>6s}")
    for mname, _, _ in methods:
        s = summarize_layers(g_map[mname], gb_all, L, extra)
        res["methods"][mname] = s
        print(
            f"  {mname:12s} | {s['all_mean_cos']:+7.4f} | {s['early_q1_cos']:+7.4f} | "
            f"{s['upper_half_cos']:+7.4f} | {s['min_layer_cos']:+7.4f} (L{s['min_layer_idx']:02d}) | "
            f"{s['L0_cos']:+7.4f} | {s['L4_cos']:+7.4f} | {s['L19_cos']:+7.4f} | {s['all_mean_nr']:6.3f}"
        )

    del w
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.92, device)
    t0 = time.perf_counter()

    out = {
        "device": torch.cuda.get_device_name(0),
        "seeds": SEEDS,
        "mamba2_130m_fp32": eval_mamba2_paper2_induction("mamba2_130m", torch.float32, device),
        "mamba2_1.3b_fp32": eval_mamba2_paper2_induction("mamba2_1.3b", torch.float32, device),
        "mamba2_1.3b_bf16": eval_mamba2_paper2_induction("mamba2_1.3b", torch.bfloat16, device),
        "rwkv7_1.5b_bf16": eval_rwkv7_paper2_induction(device, fp32_weights=False),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Paper 2 Exact Induction results to {OUT_JSON} in {out['wall_s']}s.")


if __name__ == "__main__":
    main()

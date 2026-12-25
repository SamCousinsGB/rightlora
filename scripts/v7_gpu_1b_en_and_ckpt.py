#!/usr/bin/env python3
"""GPU Benchmarks on 48-Layer Mamba-2-1.3B (AMD Radeon RX 7900 XTX):
  Part 1: Gradient-Checkpointed (`torch.utils.checkpoint`) GPU TBPTT Scaling Ladder
  Part 2: 8,192-Token English Technical Document / Codebase Streaming

Reuses the 48-layer Mamba-2-1.3B GPU loaders, tokenizer, SHA-256 integrity checks,
statistical helpers, and parity-checked kernels from `scripts/v7_gpu_1b_live_adapt.py`.
Output: results/v7_gpu_1b_en_and_ckpt.json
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

# Keep CPU threads minimal so sibling CPU processes experience zero contention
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

SPEC = base.SPEC
T_LEN = 8192
RANK = 8
ALPHA = 8.0
ACCUM = 32
CHUNK_SIZE = 32
GRAD_CLIP = 5.0
VRAM_CAP_GIB = 22.5

DATASETS_DIR = REPO_ROOT / "data" / "pretrained_v7" / "datasets"
OUT_PATH = REPO_ROOT / "results" / "v7_gpu_1b_en_and_ckpt.json"

# Dedicated unmodified English technical / codebase corpus (all >= 30,000 Mamba-2 tokens,
# verified max_16gram_overlap = 0 across all 7 evaluated 8,192-token streams):
DEV_DOC_SPEC: Dict[str, Any] = {
    "slug": "dev_arxiv_2501_00663",
    "filename": "arxiv_2501_00663.tex",
    "title": "Titans: Learning to Memorize at Test Time (arXiv:2501.00663, Jan 2025)",
    "domain": "arxiv_2025_latex",
    "seed": 35001,
}

HELD_OUT_DOC_SPECS: List[Dict[str, Any]] = [
    {
        "index": 1,
        "slug": "en01_arxiv_2501_12948",
        "filename": "arxiv_2501_12948.tex",
        "title": "DeepSeek-R1 Technical Report (arXiv:2501.12948, Jan 2025)",
        "domain": "arxiv_2025_latex",
        "seed": 51001,
    },
    {
        "index": 2,
        "slug": "en02_arxiv_2502_01563",
        "filename": "arxiv_2502_01563.tex",
        "title": "Massive Values in Self-Attention Modules (arXiv:2502.01563, Feb 2025)",
        "domain": "arxiv_2025_latex",
        "seed": 51002,
    },
    {
        "index": 3,
        "slug": "en03_arxiv_2503_14451",
        "filename": "arxiv_2503_14451.tex",
        "title": "The Atacama Cosmology Telescope: DR6 Maps (arXiv:2503.14451, Mar 2025)",
        "domain": "arxiv_2025_latex",
        "seed": 51003,
    },
    {
        "index": 4,
        "slug": "en04_cpython_typing",
        "filename": "cpython_typing.py",
        "title": "CPython Standard Library: Lib/typing.py",
        "domain": "codebase_python",
        "seed": 51004,
    },
    {
        "index": 5,
        "slug": "en05_cpython_decimal",
        "filename": "cpython_decimal.py",
        "title": "CPython Standard Library: Lib/_pydecimal.py",
        "domain": "codebase_python",
        "seed": 51005,
    },
    {
        "index": 6,
        "slug": "en06_linux_sched_core",
        "filename": "linux_sched_core.c",
        "title": "Linux Kernel Scheduler: kernel/sched/core.c",
        "domain": "codebase_c",
        "seed": 51006,
    },
]

DEV_LR_BASE_GRID = [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3]
DEV_LR_EXTEND_UP = [5e-3, 1e-2, 2e-2]
DEV_LR_EXTEND_DOWN = [5e-5, 2e-5, 1e-5, 5e-6]


# =============================================================================
# Corpus Loading & Strict Zero-Overlap Verification
# =============================================================================

def load_and_verify_english_corpus(
    tok: base.SimpleGPTNeoXTokenizer,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    """Load unmodified dev + n=6 held-out English technical/code docs and prove 0 16-gram overlap."""
    all_specs = [DEV_DOC_SPEC] + HELD_OUT_DOC_SPECS
    loaded: List[Dict[str, Any]] = []
    ngram_sets: Dict[str, set] = {}

    for sp in all_specs:
        fp = DATASETS_DIR / sp["filename"]
        assert fp.exists(), f"Missing dataset file: {fp}"
        txt = fp.read_text(encoding="utf-8", errors="replace")
        all_ids = tok.encode(txt)
        assert len(all_ids) >= 8500, f"{sp['filename']} has only {len(all_ids)} tokens (< 8,500)!"
        ids_8k = all_ids[: T_LEN + 1]
        assert len(ids_8k) == T_LEN + 1
        n_bytes = len(tok.decode(ids_8k[1:]).encode("utf-8"))
        sha = base.sha256_file(fp)
        ng = {tuple(ids_8k[i : i + 16]) for i in range(len(ids_8k) - 15)}
        ngram_sets[sp["slug"]] = ng
        item = dict(sp)
        item["file_sha256"] = sha
        item["file_chars"] = len(txt)
        item["file_total_tokens"] = len(all_ids)
        item["stream_tokens"] = T_LEN
        item["stream_bytes"] = n_bytes
        item["toks"] = ids_8k
        loaded.append(item)

    max_16gram_overlap = 0
    nonzero_pairs: List[Dict[str, Any]] = []
    for i in range(len(loaded)):
        for j in range(i + 1, len(loaded)):
            sa, sb = loaded[i]["slug"], loaded[j]["slug"]
            ov = len(ngram_sets[sa] & ngram_sets[sb])
            if ov > max_16gram_overlap:
                max_16gram_overlap = ov
            if ov > 0:
                nonzero_pairs.append({"a": sa, "b": sb, "overlap_16grams": ov})

    assert max_16gram_overlap == 0, f"Non-zero 16-gram overlap detected: {nonzero_pairs}"

    corpus_meta = {
        "n_dev": 1,
        "n_held_out": len(HELD_OUT_DOC_SPECS),
        "stream_tokens": T_LEN,
        "min_source_doc_tokens": min(x["file_total_tokens"] for x in loaded),
        "max_16gram_overlap_across_all_7_streams": max_16gram_overlap,
        "n_pairs_checked": len(loaded) * (len(loaded) - 1) // 2,
        "dev_doc": {k: v for k, v in loaded[0].items() if k != "toks"},
        "held_out_docs": [{k: v for k, v in x.items() if k != "toks"} for x in loaded[1:]],
    }
    return loaded[0], loaded[1:], corpus_meta


# =============================================================================
# Part 1: `torch.utils.checkpoint` Gradient-Checkpointed GPU TBPTT Ladder
# =============================================================================

def make_checkpointed_chunk_fn(
    model: Dict[str, Any],
    ads: List[base.RightActionValueLoRA],
    *,
    fp32_weights: bool = False,
):
    """Pure functional C_sub-token Mamba-2-1.3B forward + CE loss for `torch.utils.checkpoint`.

    Saves ONLY the chunk-boundary `(conv_0..47, H_0..47)` states and token IDs across chunks;
    all intra-chunk activations (`x`, `zxbcdt`, `xBC`, `L_C`, `M_intra`, `y_gated`, `logits`)
    are discarded on forward and recomputed during backward.
    """
    L = SPEC["L"]
    d_inner, conv_dim, M, P, K = (
        SPEC["d_inner"], SPEC["conv_dim"], SPEC["M"], SPEC["P"], SPEC["K"]
    )
    layers = model["layers"]
    emb_w = model["embedding"]
    norm_f_w = model["norm_f"]
    lm_head_w = model["lm_head"]

    def _chunk_fn(
        inp_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
        *flat_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        C = inp_ids.shape[0]
        conv_in = flat_states[:L]
        H_in = flat_states[L:]

        h = emb_w[inp_ids].float()
        res: Optional[torch.Tensor] = None
        new_convs: List[torch.Tensor] = []
        new_Hs: List[torch.Tensor] = []

        for l in range(L):
            lw = layers[l]
            ad = ads[l]
            res = h if res is None else (res + h)
            x = base.rms_norm_fp32(res, lw["norm_w"])
            zxbcdt = F.linear(x if fp32_weights else x.to(torch.bfloat16), lw["in_proj_w"])
            z = zxbcdt[:, :d_inner]
            xBC_in = zxbcdt[:, d_inner : d_inner + conv_dim].float()
            dt_in = zxbcdt[:, d_inner + conv_dim :].float()

            conv_buf = torch.cat([conv_in[l][:, 1:], xBC_in.T], dim=-1)
            # Clone the 4-tap boundary slice so the full [conv_dim, 3+C] storage is NOT pinned!
            new_convs.append(conv_buf[:, -4:].clone())
            xBC = F.silu(
                F.conv1d(conv_buf.unsqueeze(0), lw["conv_w"], lw["conv_b"], groups=conv_dim).squeeze(0).T
            )
            x_conv = xBC[:, :d_inner].view(C, M, P)
            B_t = xBC[:, d_inner : d_inner + K]
            C_t = xBC[:, d_inner + K :]
            x_write = x_conv + ad(x)
            dt = F.softplus(dt_in + lw["dt_bias"])

            y_state, H_new = base.mamba2_ssd_chunk_differentiable(H_in[l], x_write, dt, B_t, C_t, lw["A"])
            new_Hs.append(H_new)
            y = y_state + lw["D"].view(1, M, 1) * x_conv
            y_gated = base.rms_norm_fp32(y.reshape(C, d_inner) * F.silu(z.float()), lw["mixer_norm_w"])
            h = F.linear(y_gated if fp32_weights else y_gated.to(torch.bfloat16), lw["out_proj_w"]).float()

        h_f = base.rms_norm_fp32(res + h, norm_f_w)
        logits = F.linear(h_f if fp32_weights else h_f.to(torch.bfloat16), lm_head_w).float()
        loss_sum = F.cross_entropy(logits, tgt_ids, reduction="sum")
        return (loss_sum, *new_convs, *new_Hs)

    return _chunk_fn


def verify_checkpointed_tbptt_parity(
    toks_t: torch.Tensor,
    model: Dict[str, Any],
    device: torch.device,
    *,
    w_parity: int = 64,
    c_sub: int = CHUNK_SIZE,
) -> Dict[str, Any]:
    """Verify exact gradient & loss parity: checkpointed TBPTT vs uncheckpointed TBPTT on w=64.

    Verifies strict fp32 parity (`rel_err < 1e-5`, matching Step 0 of v7_gpu_1b_live_adapt.py)
    and also checks the live bf16-weights/fp32-states kernel against its own repeat-run floor.
    """
    print(f"\n=== Part 1a: Gradient Parity Gate (Checkpointed vs Uncheckpointed TBPTT, w={w_parity}, C_sub={c_sub}) ===", flush=True)
    L = SPEC["L"]
    seed = 35001

    def _run_pair(mdl: Dict[str, Any], fp32_w: bool) -> Dict[str, Any]:
        def _run_one(use_ckpt: bool) -> Tuple[float, torch.Tensor, torch.Tensor]:
            ads = base.build_adapters(seed, device, rank=RANK, alpha=ALPHA, init_A_std=0.05, require_A_grad=True)
            st_init = base.init_gpu_states(device, include_xi=False)
            flat_states: Tuple[torch.Tensor, ...] = (
                tuple(st["conv"] for st in st_init) + tuple(st["H"] for st in st_init)
            )
            del st_init
            chunk_fn = make_checkpointed_chunk_fn(mdl, ads, fp32_weights=fp32_w)
            loss_acc = torch.zeros((), dtype=torch.float32, device=device)
            for s in range(0, w_parity, c_sub):
                e = s + c_sub
                if use_ckpt:
                    out = ckpt_utils.checkpoint(
                        chunk_fn,
                        toks_t[s:e],
                        toks_t[s + 1 : e + 1],
                        *flat_states,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                else:
                    out = chunk_fn(toks_t[s:e], toks_t[s + 1 : e + 1], *flat_states)
                loss_acc = loss_acc + out[0] / float(w_parity)
                flat_states = out[1:]
            H_end = torch.cat([h.detach().reshape(-1) for h in flat_states[L:]])
            flat_states = tuple(t.detach() for t in flat_states)
            loss_acc.backward()
            grad_vec = torch.cat([ad.A_r.grad.detach().clone().reshape(-1) for ad in ads])
            loss_val = float(loss_acc.detach().item())
            del ads, flat_states, loss_acc, chunk_fn
            gc.collect()
            torch.cuda.empty_cache()
            return loss_val, grad_vec, H_end

        l_ref1, g_ref1, H_ref1 = _run_one(use_ckpt=False)
        l_ref2, g_ref2, _ = _run_one(use_ckpt=False)
        l_ck, g_ck, H_ck = _run_one(use_ckpt=True)

        gnorm = float(g_ref1.norm().item())
        rel_err = float((g_ck - g_ref1).norm().item() / (gnorm + 1e-12))
        repeat_floor = float((g_ref2 - g_ref1).norm().item() / (gnorm + 1e-12))
        max_abs = float((g_ck - g_ref1).abs().max().item())
        cos_sim = float(F.cosine_similarity(g_ck.unsqueeze(0), g_ref1.unsqueeze(0)).item())
        loss_diff = abs(l_ck - l_ref1)
        state_rel = float((H_ck - H_ref1).norm().item() / (H_ref1.norm().item() + 1e-12))
        del g_ref1, g_ref2, g_ck, H_ref1, H_ck
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "loss_uncheckpointed": round(l_ref1, 6),
            "loss_checkpointed": round(l_ck, 6),
            "loss_abs_diff": loss_diff,
            "grad_norm_ref": round(gnorm, 6),
            "grad_rel_err": rel_err,
            "uncheckpointed_repeat_run_rel_floor": repeat_floor,
            "grad_max_abs_diff": max_abs,
            "grad_cosine": cos_sim,
            "final_H_state_rel_err": state_rel,
        }

    # 1. Strict fp32 parity gate (`rel_err < 1e-5`)
    model32 = {
        "embedding": model["embedding"].float(),
        "lm_head": model["lm_head"].float(),
        "norm_f": model["norm_f"],
        "layers": [base._fp32_layer_from_bf16(lw) for lw in model["layers"]],
    }
    fp32_res = _run_pair(model32, fp32_w=True)
    del model32
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    fp32_pass = bool(
        fp32_res["grad_rel_err"] < 1e-5
        and fp32_res["grad_cosine"] > 0.999999
        and fp32_res["loss_abs_diff"] < 1e-5
        and fp32_res["final_H_state_rel_err"] < 1e-6
    )
    assert fp32_pass, f"Checkpointed TBPTT fp32 parity FAILED: {fp32_res}"
    print(
        f"  [PARITY PASS fp32] w={w_parity}, C_sub={c_sub}, init_A_std=0.05 (all 48L): "
        f"grad_rel_err={fp32_res['grad_rel_err']:.3e} (<1e-5; repeat_floor={fp32_res['uncheckpointed_repeat_run_rel_floor']:.3e}), "
        f"cos={fp32_res['grad_cosine']:.8f}, loss_diff={fp32_res['loss_abs_diff']:.3e}, H_rel={fp32_res['final_H_state_rel_err']:.3e}",
        flush=True,
    )

    # 2. Live mixed-precision parity diagnostic (verifies forward bit-exactness + matches bf16 atomic repeat floor)
    mixed_res = _run_pair(model, fp32_w=False)
    mixed_pass = bool(
        mixed_res["loss_abs_diff"] < 1e-5
        and mixed_res["final_H_state_rel_err"] < 1e-6
        and mixed_res["grad_cosine"] > 0.9999
    )
    assert mixed_pass, f"Checkpointed TBPTT mixed-precision parity FAILED: {mixed_res}"
    print(
        f"  [PARITY PASS bf16] live mixed-precision: loss_diff={mixed_res['loss_abs_diff']:.3e}, "
        f"H_rel={mixed_res['final_H_state_rel_err']:.3e}, grad_rel_err={mixed_res['grad_rel_err']:.3e} "
        f"(bf16 repeat_floor={mixed_res['uncheckpointed_repeat_run_rel_floor']:.3e}, cos={mixed_res['grad_cosine']:.7f})",
        flush=True,
    )

    return {
        "w": w_parity,
        "c_sub": c_sub,
        "n_chunks": w_parity // c_sub,
        "init_A_std": 0.05,
        "use_reentrant": False,
        "threshold_rel_err_fp32": 1e-5,
        "grad_rel_err": fp32_res["grad_rel_err"],
        "grad_cosine": fp32_res["grad_cosine"],
        "loss_abs_diff": fp32_res["loss_abs_diff"],
        "fp32_parity": fp32_res,
        "bf16_mixed_live_parity": mixed_res,
        "pass": bool(fp32_pass and mixed_pass),
    }


def run_part1_checkpointed_vram_and_speed_ladder(
    dev_toks: Sequence[int],
    model: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Run Part 1:
      1a. Gradient parity check (checkpointed vs uncheckpointed TBPTT, w=64, rel_err < 1e-5)
      1b. Warmup + Same-session RightLoRA (C=32) baseline across T in [128, 512, 2048, 8192]
      1c. Real `torch.utils.checkpoint` (C_sub=32, use_reentrant=False) TBPTT VRAM & tok/s ladder
          across w in [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192] (cap 22.5 GiB, clean OOM)
      1d. Same-session uncheckpointed TBPTT reference points (w in [32, 64, 256, 1024]) for speed/VRAM cross-check
    """
    toks_t = torch.tensor(dev_toks[: T_LEN + 1], dtype=torch.long, device=device)

    # 1a. Strict Parity Gate
    parity = verify_checkpointed_tbptt_parity(toks_t, model, device, w_parity=64, c_sub=CHUNK_SIZE)

    # Brief GPU kernel warmup (1 chunk RightLoRA + 1 chunk Checkpointed TBPTT) so timings have zero cold-compile bias
    print("\n=== Part 1b: Same-Session RightLoRA (C=32) vs Real Checkpointed TBPTT GPU Ladder ===", flush=True)
    for _warm in range(1):
        ads_w = base.build_adapters(35001, device, require_A_grad=False)
        st_w = base.init_gpu_states(device, include_xi=True)
        lg_w, hd_w = base.forward_chunk_online(toks_t[:32], model, st_w, ads_w, mode="xi")
        F.cross_entropy(lg_w, toks_t[1:33]).backward()
        del ads_w, st_w, lg_w, hd_w
        ads_w2 = base.build_adapters(35001, device, require_A_grad=True)
        st_w2 = base.init_gpu_states(device, include_xi=False)
        fs_w2 = tuple(st["conv"] for st in st_w2) + tuple(st["H"] for st in st_w2)
        fn_w2 = make_checkpointed_chunk_fn(model, ads_w2)
        out_w2 = ckpt_utils.checkpoint(fn_w2, toks_t[:32], toks_t[1:33], *fs_w2, use_reentrant=False, preserve_rng_state=False)
        (out_w2[0] / 32.0).backward()
        del ads_w2, st_w2, fs_w2, fn_w2, out_w2
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

    # 1b. Same-session RightLoRA (C=32) across T in [128, 512, 2048, 8192]
    rl_horizons = [128, 512, 2048, 8192]
    rightlora_ladder: List[Dict[str, Any]] = []
    for T_h in rl_horizons:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        base_mib = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
        torch.cuda.reset_peak_memory_stats(device)

        ads = base.build_adapters(35001, device, require_A_grad=False)
        opt = torch.optim.Adam([ad.A_r for ad in ads], lr=5e-4)
        states = base.init_gpu_states(device, include_xi=True, rank=RANK)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for s in range(0, T_h, CHUNK_SIZE):
            e = s + CHUNK_SIZE
            logits, holders = base.forward_chunk_online(toks_t[s:e], model, states, ads, mode="xi")
            loss = F.cross_entropy(logits, toks_t[s + 1 : e + 1])
            loss.backward()
            with torch.no_grad():
                for ad, gh in zip(ads, holders):
                    ad.A_r.grad = gh[0]
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        dt_s = time.perf_counter() - t0
        pk_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        pk_res = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
        entry = {
            "method": "rightlora_xi_c32",
            "T": T_h,
            "credit_horizon": T_h,
            "chunk_size": CHUNK_SIZE,
            "oom": False,
            "base_vram_allocated_mib": round(base_mib, 2),
            "peak_vram_allocated_mib": round(pk_alloc, 2),
            "delta_vram_allocated_mib": round(max(0.0, pk_alloc - base_mib), 2),
            "peak_vram_reserved_mib": round(pk_res, 2),
            "wall_time_s": round(dt_s, 4),
            "tok_per_s": round(float(T_h) / max(dt_s, 1e-9), 2),
        }
        rightlora_ladder.append(entry)
        print(
            f"  [RightLoRA C=32 ] T={T_h:4d}: alloc={pk_alloc:7.1f} MiB (delta={entry['delta_vram_allocated_mib']:6.1f} MiB), "
            f"res={pk_res:7.1f} MiB | {entry['tok_per_s']:7.1f} tok/s ({dt_s:.3f}s)",
            flush=True,
        )
        del ads, opt, states
        gc.collect()
        torch.cuda.empty_cache()

    rl_ref_tok_s = rightlora_ladder[-1]["tok_per_s"]
    rl_ref_vram_mib = rightlora_ladder[-1]["peak_vram_allocated_mib"]

    # 1c. Real Gradient-Checkpointed TBPTT (C_sub=32, use_reentrant=False) across w in [32..8192]
    w_grid = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    ckpt_ladder: List[Dict[str, Any]] = []
    first_oom_w: Optional[int] = None

    for w_win in w_grid:
        if first_oom_w is not None:
            ckpt_ladder.append(
                {
                    "method": "tbptt_checkpointed_c32",
                    "w": w_win,
                    "sub_chunk": CHUNK_SIZE,
                    "use_reentrant": False,
                    "oom": True,
                    "skipped_after_prior_oom": True,
                    "oom_cap_gib": VRAM_CAP_GIB,
                }
            )
            continue

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        base_mib = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
        torch.cuda.reset_peak_memory_stats(device)

        ads = base.build_adapters(35001, device, require_A_grad=True)
        opt = torch.optim.Adam([ad.A_r for ad in ads], lr=5e-4)
        st_init = base.init_gpu_states(device, include_xi=False)
        flat_states: Tuple[torch.Tensor, ...] = tuple(st["conv"] for st in st_init) + tuple(st["H"] for st in st_init)
        del st_init
        chunk_fn = make_checkpointed_chunk_fn(model, ads)

        # Average over >= 512 tokens for low-jitter wall-clock tok/s on smaller windows
        n_windows = max(1, 512 // w_win)
        total_toks_measured = n_windows * w_win
        loss_acc = None
        out = None

        try:
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for wi in range(n_windows):
                w_start = wi * w_win
                opt.zero_grad(set_to_none=True)
                loss_acc = torch.zeros((), dtype=torch.float32, device=device)
                for off in range(0, w_win, CHUNK_SIZE):
                    s = w_start + off
                    e = s + CHUNK_SIZE
                    out = ckpt_utils.checkpoint(
                        chunk_fn,
                        toks_t[s:e],
                        toks_t[s + 1 : e + 1],
                        *flat_states,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                    loss_acc = loss_acc + out[0] / float(w_win)
                    if off + CHUNK_SIZE < w_win:
                        flat_states = out[1:]
                    else:
                        # Detach end-of-window state for next window and release final autograd refs before backward
                        flat_states = tuple(t.detach() for t in out[1:])
                    out = None
                loss_acc.backward()
                loss_acc = None
                opt.step()
                opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            dt_s = time.perf_counter() - t0
            pk_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            pk_res = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
            tok_s = float(total_toks_measured) / max(dt_s, 1e-9)
            entry = {
                "method": "tbptt_checkpointed_c32",
                "w": w_win,
                "sub_chunk": CHUNK_SIZE,
                "n_subchunks_per_window": w_win // CHUNK_SIZE,
                "n_windows_timed": n_windows,
                "tokens_timed": total_toks_measured,
                "use_reentrant": False,
                "oom": False,
                "base_vram_allocated_mib": round(base_mib, 2),
                "peak_vram_allocated_mib": round(pk_alloc, 2),
                "delta_vram_allocated_mib": round(max(0.0, pk_alloc - base_mib), 2),
                "peak_vram_reserved_mib": round(pk_res, 2),
                "wall_time_s": round(dt_s, 4),
                "window_wall_time_s": round(dt_s / float(n_windows), 4),
                "tok_per_s": round(tok_s, 2),
                "rightlora_speedup_vs_ckpt_x": round(rl_ref_tok_s / max(tok_s, 1e-9), 3),
                "ckpt_to_rightlora_vram_ratio_x": round(pk_alloc / max(rl_ref_vram_mib, 1e-9), 3),
            }
            ckpt_ladder.append(entry)
            print(
                f"  [Ckpt-TBPTT w={w_win:4d}] alloc={pk_alloc:8.1f} MiB (delta={entry['delta_vram_allocated_mib']:8.1f} MiB), "
                f"res={pk_res:8.1f} MiB | {tok_s:6.1f} tok/s (RightLoRA {entry['rightlora_speedup_vs_ckpt_x']:.2f}x faster, "
                f"{entry['ckpt_to_rightlora_vram_ratio_x']:.2f}x less VRAM)",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError as e:
            first_oom_w = w_win
            pk_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            pk_res = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
            entry = {
                "method": "tbptt_checkpointed_c32",
                "w": w_win,
                "sub_chunk": CHUNK_SIZE,
                "n_subchunks_per_window": w_win // CHUNK_SIZE,
                "use_reentrant": False,
                "oom": True,
                "skipped_after_prior_oom": False,
                "oom_cap_gib": VRAM_CAP_GIB,
                "peak_vram_allocated_before_oom_mib": round(pk_alloc, 2),
                "peak_vram_reserved_before_oom_mib": round(pk_res, 2),
                "oom_message": str(e)[:280],
            }
            ckpt_ladder.append(entry)
            print(
                f"  [Ckpt-TBPTT w={w_win:4d}] REAL OOM (> {VRAM_CAP_GIB:.1f} GiB cap; "
                f"peak_before_oom={pk_alloc:.1f} MiB alloc / {pk_res:.1f} MiB res)!",
                flush=True,
            )
        finally:
            del loss_acc, out, ads, opt, flat_states, chunk_fn
            gc.collect()
            torch.cuda.empty_cache()

    # 1d. Same-session uncheckpointed TBPTT spot-checks (w in [32, 64, 256, 1024]) for direct speed/VRAM cross-check
    unckpt_ref: List[Dict[str, Any]] = []
    for w_win in [32, 64, 256, 1024]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        base_mib = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
        torch.cuda.reset_peak_memory_stats(device)

        ads = base.build_adapters(35001, device, require_A_grad=True)
        opt = torch.optim.Adam([ad.A_r for ad in ads], lr=5e-4)
        states = base.init_gpu_states(device, include_xi=False)
        n_windows = max(1, 512 // w_win)
        total_toks = n_windows * w_win
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for wi in range(n_windows):
            w_start = wi * w_win
            opt.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), dtype=torch.float32, device=device)
            for off in range(0, w_win, CHUNK_SIZE):
                s = w_start + off
                e = s + CHUNK_SIZE
                logits = base.forward_chunk_tbptt(toks_t[s:e], model, states, ads)
                loss_acc = loss_acc + F.cross_entropy(logits, toks_t[s + 1 : e + 1], reduction="sum") / float(w_win)
            loss_acc.backward()
            base.detach_states(states)
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        dt_s = time.perf_counter() - t0
        pk_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        pk_res = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
        tok_s = float(total_toks) / max(dt_s, 1e-9)
        unckpt_ref.append(
            {
                "method": "tbptt_uncheckpointed_c32",
                "w": w_win,
                "sub_chunk": CHUNK_SIZE,
                "n_windows_timed": n_windows,
                "peak_vram_allocated_mib": round(pk_alloc, 2),
                "delta_vram_allocated_mib": round(max(0.0, pk_alloc - base_mib), 2),
                "peak_vram_reserved_mib": round(pk_res, 2),
                "tok_per_s": round(tok_s, 2),
            }
        )
        print(
            f"  [Unckpt-Ref w={w_win:4d}] alloc={pk_alloc:8.1f} MiB (delta={pk_alloc - base_mib:8.1f} MiB), "
            f"res={pk_res:8.1f} MiB | {tok_s:6.1f} tok/s",
            flush=True,
        )
        del ads, opt, states
        gc.collect()
        torch.cuda.empty_cache()

    # Fit linear boundary-state VRAM slope (MiB/tok and MiB per C=32 chunk) across checkpointed TBPTT points
    fit_pts = [x for x in ckpt_ladder if not x.get("oom") and x["w"] >= 64]
    slope_mib_per_tok = None
    slope_mib_per_chunk32 = None
    proj_w8192_gib = None
    if len(fit_pts) >= 2:
        ws = np.array([x["w"] for x in fit_pts], dtype=np.float64)
        ds = np.array([x["delta_vram_allocated_mib"] for x in fit_pts], dtype=np.float64)
        slope, intercept = np.polyfit(ws, ds, 1)
        slope_mib_per_tok = round(float(slope), 4)
        slope_mib_per_chunk32 = round(float(slope * CHUNK_SIZE), 2)
        base_m = fit_pts[0]["base_vram_allocated_mib"]
        proj_w8192_gib = round((base_m + intercept + slope * 8192.0) / 1024.0, 2)

    del toks_t
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "vram_cap_gib": VRAM_CAP_GIB,
        "chunk_size_c_sub": CHUNK_SIZE,
        "parity_check_w64": parity,
        "rightlora_c32_same_session": rightlora_ladder,
        "tbptt_checkpointed_c32_scaling": ckpt_ladder,
        "tbptt_uncheckpointed_c32_same_session_ref": unckpt_ref,
        "first_checkpointed_oom_w": first_oom_w,
        "checkpointed_linear_slope_mib_per_tok": slope_mib_per_tok,
        "checkpointed_linear_slope_mib_per_chunk32": slope_mib_per_chunk32,
        "checkpointed_projected_w8192_total_vram_gib": proj_w8192_gib,
        "analytical_boundary_state_mib_per_chunk32": round(
            (SPEC["L"] * (SPEC["M"] * SPEC["P"] * SPEC["K"] + SPEC["conv_dim"] * 4) * 4) / (1024.0 ** 2), 2
        ),
    }


# =============================================================================
# Part 2: 8,192-Token English Technical / Codebase Streaming (48L 1.3B)
# =============================================================================

def _augment_stream_metrics(r: Dict[str, Any]) -> Dict[str, Any]:
    r["q1_ppl"] = float(r["q_ppl"][0])
    r["q2_ppl"] = float(r["q_ppl"][1])
    r["q3_ppl"] = float(r["q_ppl"][2])
    return r


def run_part2_english_technical_streaming(
    dev_doc: Dict[str, Any],
    held_out_docs: List[Dict[str, Any]],
    model: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Dev-doc LR tuning + locked n=6 held-out English technical/codebase streaming on 48L 1.3B."""
    print("\n=== Part 2a: Independent Per-Arm Dev LR Sweep (English Tech Doc: arxiv_2501_00663.tex, T=8,192) ===", flush=True)
    dev_toks = dev_doc["toks"]
    dev_bytes = dev_doc["stream_bytes"]
    dev_seed = int(dev_doc["seed"])

    dev_frozen = _augment_stream_metrics(
        base.run_live_gpu_stream(dev_toks, dev_bytes, model, "frozen", 0.0, dev_seed, device)
    )
    print(
        f"  [DEV frozen       ] NLL={dev_frozen['overall_nll']:.4f} (PPL={dev_frozen['overall_ppl']:6.2f}) "
        f"H1={dev_frozen['h1_nll']:.4f} H2={dev_frozen['h2_nll']:.4f} Q1={dev_frozen['q1_nll']:.4f} Q4={dev_frozen['q4_nll']:.4f} | "
        f"{dev_frozen['wall_time_s']:5.2f}s ({dev_frozen['tok_per_s']:6.1f} tok/s) | VRAM={dev_frozen['peak_vram_allocated_mib']:6.1f} MiB",
        flush=True,
    )

    dev_sweep_arms = ["d0_online", "tbptt_w4", "tbptt_w32", "rightlora_xi"]
    dev_runs: Dict[str, Any] = {"frozen": dev_frozen}
    selected_lrs: Dict[str, float] = {"frozen": 0.0}
    dev_selection_summary: Dict[str, Any] = {}

    for arm in dev_sweep_arms:
        rows: List[Dict[str, Any]] = []
        tested_lrs: List[float] = []

        def _eval_dev_lr(lr_val: float, tag: str = "") -> Dict[str, Any]:
            r = _augment_stream_metrics(
                base.run_live_gpu_stream(dev_toks, dev_bytes, model, arm, lr_val, dev_seed, device)
            )
            rows.append(r)
            tested_lrs.append(float(lr_val))
            print(
                f"  [DEV {arm:13s}{tag}] lr={lr_val:.1e} | NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) "
                f"H1={r['h1_nll']:.4f} H2={r['h2_nll']:.4f} Q1={r['q1_nll']:.4f} Q4={r['q4_nll']:.4f} | "
                f"max|A|={r['max_abs_A']:.3f} fin={r['finite']} | {r['wall_time_s']:5.2f}s ({r['tok_per_s']:6.1f} tok/s)",
                flush=True,
            )
            return r

        for lr in DEV_LR_BASE_GRID:
            _eval_dev_lr(lr)

        # Auto-expand upward if best LR hits upper boundary
        for lr_up in DEV_LR_EXTEND_UP:
            finite_now = [x for x in rows if x["finite"]]
            assert finite_now, f"All dev LR runs diverged for {arm}!"
            cur_best = min(finite_now, key=lambda x: (x["overall_nll"], x["q4_nll"]))
            if cur_best["lr"] < max(tested_lrs) - 1e-12:
                break
            _eval_dev_lr(lr_up, tag=" +UP")

        # Auto-expand downward if best LR hits lower boundary
        for lr_dn in DEV_LR_EXTEND_DOWN:
            finite_now = [x for x in rows if x["finite"]]
            assert finite_now, f"All dev LR runs diverged for {arm}!"
            cur_best = min(finite_now, key=lambda x: (x["overall_nll"], x["q4_nll"]))
            if cur_best["lr"] > min(tested_lrs) + 1e-12:
                break
            _eval_dev_lr(lr_dn, tag=" +DN")

        rows.sort(key=lambda x: x["lr"])
        dev_runs[arm] = rows
        finite_rows = [x for x in rows if x["finite"]]
        assert finite_rows, f"All dev LR runs diverged for {arm}!"
        best = min(finite_rows, key=lambda x: (x["overall_nll"], x["q4_nll"]))
        best_q4 = min(finite_rows, key=lambda x: x["q4_nll"])
        selected_lrs[arm] = float(best["lr"])
        arm_grid = [float(x["lr"]) for x in rows]
        dev_selection_summary[arm] = {
            "selection_criterion": "lowest_dev_overall_nll",
            "base_lr_grid": DEV_LR_BASE_GRID,
            "evaluated_lr_grid": arm_grid,
            "selected_lr": float(best["lr"]),
            "selected_overall_nll": round(best["overall_nll"], 4),
            "selected_overall_ppl": round(best["overall_ppl"], 4),
            "selected_h1_nll": round(best["h1_nll"], 4),
            "selected_h2_nll": round(best["h2_nll"], 4),
            "selected_q1_nll": round(best["q1_nll"], 4),
            "selected_q4_nll": round(best["q4_nll"], 4),
            "delta_vs_frozen_overall_nll": round(best["overall_nll"] - dev_frozen["overall_nll"], 4),
            "delta_vs_frozen_q4_nll": round(best["q4_nll"] - dev_frozen["q4_nll"], 4),
            "interior_optimum_in_grid": bool(min(arm_grid) < best["lr"] < max(arm_grid)),
            "best_lr_by_q4_diagnostic": float(best_q4["lr"]),
            "overall_nll_by_lr": {f"{x['lr']:.1e}": round(x["overall_nll"], 4) for x in rows},
            "q4_nll_by_lr": {f"{x['lr']:.1e}": round(x["q4_nll"], 4) for x in rows},
        }
        print(
            f"  --> LOCKED {arm:13s}: best_lr={best['lr']:.1e} "
            f"(dev overall_nll={best['overall_nll']:.4f}, delta={best['overall_nll'] - dev_frozen['overall_nll']:+.4f}, "
            f"interior={dev_selection_summary[arm]['interior_optimum_in_grid']}, grid={[f'{g:.1e}' for g in arm_grid]})",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # Part 2b: Locked Held-Out Evaluation (n=6 English Technical / Codebase Docs, 5 Arms)
    # -------------------------------------------------------------------------
    arms_order = ["frozen", "d0_online", "tbptt_w4", "tbptt_w32", "rightlora_xi"]
    n_test = len(held_out_docs)
    print(f"\n=== Part 2b: Locked Held-Out Evaluation (n={n_test} English Tech/Code 8,192-Token Streams, 5 Arms) ===", flush=True)

    by_arm: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in arms_order}
    raw_held_out_runs: List[Dict[str, Any]] = []
    total_runs = n_test * len(arms_order)
    done_runs = 0

    for td in held_out_docs:
        slug = td["slug"]
        seed = int(td["seed"])
        toks_doc = td["toks"]
        n_bytes_doc = td["stream_bytes"]
        for arm in arms_order:
            lr = selected_lrs[arm]
            r = _augment_stream_metrics(
                base.run_live_gpu_stream(toks_doc, n_bytes_doc, model, arm, lr, seed, device)
            )
            r["index"] = int(td["index"])
            r["slug"] = slug
            r["filename"] = td["filename"]
            r["title"] = td["title"]
            r["domain"] = td["domain"]
            by_arm[arm].append(r)
            raw_held_out_runs.append(r)
            done_runs += 1
            print(
                f"  [TEST {done_runs:2d}/{total_runs:2d}] {slug:22s} {arm:13s} lr={lr:.1e} | "
                f"NLL={r['overall_nll']:.4f} (PPL={r['overall_ppl']:6.2f}) "
                f"H1={r['h1_nll']:.4f} H2={r['h2_nll']:.4f} Q1={r['q1_nll']:.4f} Q4={r['q4_nll']:.4f} | "
                f"VRAM={r['peak_vram_allocated_mib']:6.1f} MiB | {r['wall_time_s']:5.2f}s ({r['tok_per_s']:6.1f} t/s) "
                f"max|A|={r['max_abs_A']:.3f} fin={r['finite']}",
                flush=True,
            )

    # Aggregate arm summaries
    arm_summaries: Dict[str, Any] = {}
    for arm in arms_order:
        rows = by_arm[arm]
        q_traj_mean = [round(float(np.mean([r["q_nll"][i] for r in rows])), 4) for i in range(4)]
        q_traj_std = [round(float(np.std([r["q_nll"][i] for r in rows], ddof=1)), 4) for i in range(4)]
        q_ppl_mean = [round(float(np.mean([r["q_ppl"][i] for r in rows])), 4) for i in range(4)]
        o_traj_mean = [round(float(np.mean([r["octile_nll"][i] for r in rows])), 4) for i in range(8)]

        arxiv_rows = [r for r in rows if r["domain"] == "arxiv_2025_latex"]
        code_rows = [r for r in rows if r["domain"].startswith("codebase_")]

        arm_summaries[arm] = {
            "locked_dev_lr": float(selected_lrs[arm]),
            "overall_nll": base.summarize_exact([r["overall_nll"] for r in rows]),
            "overall_ppl": base.summarize_exact([r["overall_ppl"] for r in rows]),
            "overall_bpb": base.summarize_exact([r["overall_bpb"] for r in rows]),
            "h1_nll": base.summarize_exact([r["h1_nll"] for r in rows]),
            "h1_ppl": base.summarize_exact([r["h1_ppl"] for r in rows]),
            "h2_nll": base.summarize_exact([r["h2_nll"] for r in rows]),
            "h2_ppl": base.summarize_exact([r["h2_ppl"] for r in rows]),
            "q1_nll": base.summarize_exact([r["q1_nll"] for r in rows]),
            "q1_ppl": base.summarize_exact([r["q1_ppl"] for r in rows]),
            "q4_nll": base.summarize_exact([r["q4_nll"] for r in rows]),
            "q4_ppl": base.summarize_exact([r["q4_ppl"] for r in rows]),
            "q1_to_q4_nll_mean": q_traj_mean,
            "q1_to_q4_nll_std": q_traj_std,
            "q1_to_q4_ppl_mean": q_ppl_mean,
            "octile_1_to_8_nll_mean": o_traj_mean,
            "subgroups": {
                "arxiv_2025_latex_n3": {
                    "overall_nll_mean": round(float(np.mean([r["overall_nll"] for r in arxiv_rows])), 4),
                    "overall_ppl_mean": round(float(np.mean([r["overall_ppl"] for r in arxiv_rows])), 4),
                    "h1_nll_mean": round(float(np.mean([r["h1_nll"] for r in arxiv_rows])), 4),
                    "h2_nll_mean": round(float(np.mean([r["h2_nll"] for r in arxiv_rows])), 4),
                    "q1_nll_mean": round(float(np.mean([r["q1_nll"] for r in arxiv_rows])), 4),
                    "q4_nll_mean": round(float(np.mean([r["q4_nll"] for r in arxiv_rows])), 4),
                },
                "codebase_src_n3": {
                    "overall_nll_mean": round(float(np.mean([r["overall_nll"] for r in code_rows])), 4),
                    "overall_ppl_mean": round(float(np.mean([r["overall_ppl"] for r in code_rows])), 4),
                    "h1_nll_mean": round(float(np.mean([r["h1_nll"] for r in code_rows])), 4),
                    "h2_nll_mean": round(float(np.mean([r["h2_nll"] for r in code_rows])), 4),
                    "q1_nll_mean": round(float(np.mean([r["q1_nll"] for r in code_rows])), 4),
                    "q4_nll_mean": round(float(np.mean([r["q4_nll"] for r in code_rows])), 4),
                },
            },
            "wall_time_s": base.summarize_exact([r["wall_time_s"] for r in rows]),
            "tok_per_s": base.summarize_exact([r["tok_per_s"] for r in rows]),
            "peak_vram_allocated_mib": base.summarize_exact([r["peak_vram_allocated_mib"] for r in rows]),
            "delta_vram_allocated_mib": base.summarize_exact([r["delta_vram_allocated_mib"] for r in rows]),
            "peak_vram_reserved_mib": base.summarize_exact([r["peak_vram_reserved_mib"] for r in rows]),
            "mean_clip_frac": round(float(np.mean([r["clip_frac"] for r in rows])), 4),
            "mean_final_A_fro_norm": round(float(np.mean([r["final_A_fro_norm"] for r in rows])), 4),
            "max_abs_A_across_all": round(float(max(r["max_abs_A"] for r in rows)), 4),
            "max_token_loss_across_all": round(float(max(r["max_token_loss"] for r in rows)), 4),
            "all_finite": bool(all(r["finite"] for r in rows)),
            "per_document": [
                {
                    "index": r["index"],
                    "seed": r["seed"],
                    "slug": r["slug"],
                    "filename": r["filename"],
                    "title": r["title"],
                    "domain": r["domain"],
                    "overall_nll": round(r["overall_nll"], 4),
                    "overall_ppl": round(r["overall_ppl"], 4),
                    "h1_nll": round(r["h1_nll"], 4),
                    "h1_ppl": round(r["h1_ppl"], 4),
                    "h2_nll": round(r["h2_nll"], 4),
                    "h2_ppl": round(r["h2_ppl"], 4),
                    "q1_nll": round(r["q1_nll"], 4),
                    "q1_ppl": round(r["q1_ppl"], 4),
                    "q4_nll": round(r["q4_nll"], 4),
                    "q4_ppl": round(r["q4_ppl"], 4),
                    "q_nll": [round(x, 4) for x in r["q_nll"]],
                    "wall_time_s": r["wall_time_s"],
                    "tok_per_s": r["tok_per_s"],
                    "peak_vram_allocated_mib": r["peak_vram_allocated_mib"],
                    "peak_vram_reserved_mib": r["peak_vram_reserved_mib"],
                    "max_abs_A": round(r["max_abs_A"], 4),
                    "finite": r["finite"],
                }
                for r in rows
            ],
        }

    # Exact paired statistical comparisons across all requested metrics
    metrics_spec = [
        ("overall_nll", True),
        ("overall_ppl", True),
        ("overall_bpb", True),
        ("h1_nll", True),
        ("h1_ppl", True),
        ("h2_nll", True),
        ("h2_ppl", True),
        ("q1_nll", True),
        ("q1_ppl", True),
        ("q4_nll", True),
        ("q4_ppl", True),
    ]
    paired_stats: Dict[str, Any] = {}
    for metric, lower_better in metrics_spec:
        vals = {arm: [r[metric] for r in by_arm[arm]] for arm in arms_order}

        primary_4way = {
            "rightlora_xi_vs_frozen": base.paired_test_exact(vals["rightlora_xi"], vals["frozen"], lower_better),
            "rightlora_xi_vs_d0_online": base.paired_test_exact(vals["rightlora_xi"], vals["d0_online"], lower_better),
            "rightlora_xi_vs_tbptt_w4": base.paired_test_exact(vals["rightlora_xi"], vals["tbptt_w4"], lower_better),
            "rightlora_xi_vs_tbptt_w32": base.paired_test_exact(vals["rightlora_xi"], vals["tbptt_w32"], lower_better),
        }
        base.apply_holm(primary_4way, "p_ttest")
        base.apply_holm(primary_4way, "p_wilcoxon")

        secondary_pairwise = {
            "d0_online_vs_frozen": base.paired_test_exact(vals["d0_online"], vals["frozen"], lower_better),
            "tbptt_w4_vs_frozen": base.paired_test_exact(vals["tbptt_w4"], vals["frozen"], lower_better),
            "tbptt_w32_vs_frozen": base.paired_test_exact(vals["tbptt_w32"], vals["frozen"], lower_better),
            "tbptt_w32_vs_tbptt_w4": base.paired_test_exact(vals["tbptt_w32"], vals["tbptt_w4"], lower_better),
            "tbptt_w32_vs_d0_online": base.paired_test_exact(vals["tbptt_w32"], vals["d0_online"], lower_better),
            "tbptt_w4_vs_d0_online": base.paired_test_exact(vals["tbptt_w4"], vals["d0_online"], lower_better),
        }
        base.apply_holm(secondary_pairwise, "p_ttest")
        base.apply_holm(secondary_pairwise, "p_wilcoxon")

        d_xi = primary_4way["rightlora_xi_vs_frozen"]["mean_diff_exact"]
        d_d0 = secondary_pairwise["d0_online_vs_frozen"]["mean_diff_exact"]
        d_w4 = secondary_pairwise["tbptt_w4_vs_frozen"]["mean_diff_exact"]
        d_w32 = secondary_pairwise["tbptt_w32_vs_frozen"]["mean_diff_exact"]
        paired_stats[metric] = {
            "primary_4way_holm": primary_4way,
            "secondary_pairwise_holm": secondary_pairwise,
            "gain_ratios_vs_frozen": {
                "rightlora_to_d0": round(d_xi / d_d0, 4) if abs(d_d0) > 1e-9 else None,
                "rightlora_to_tbptt_w4": round(d_xi / d_w4, 4) if abs(d_w4) > 1e-9 else None,
                "rightlora_to_tbptt_w32": round(d_xi / d_w32, 4) if abs(d_w32) > 1e-9 else None,
            },
        }

    return {
        "dev_lr_tuning": {
            "dev_slug": dev_doc["slug"],
            "dev_filename": dev_doc["filename"],
            "selected_lrs": selected_lrs,
            "selection_summary": dev_selection_summary,
            "raw_runs": dev_runs,
        },
        "held_out_evaluation": {
            "n_documents": n_test,
            "wilcoxon_exact_floor": round(2.0 / (2 ** n_test), 6),
            "arms": arm_summaries,
            "paired_statistics": paired_stats,
        },
        "raw_held_out_runs": raw_held_out_runs,
    }


# =============================================================================
# Main Orchestrator
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="V7 GPU Addendum: Real Checkpointed TBPTT Ladder + 8,192-Token English Tech/Code Streaming on 48L Mamba-2-1.3B"
    )
    parser.add_argument("--only-part1", action="store_true", help="Run only Part 1 (parity + checkpointed TBPTT ladder)")
    args = parser.parse_args()

    t_global = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU is required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    tot_gib = props.total_memory / (1024.0 ** 3)
    cap_frac = min(0.95, VRAM_CAP_GIB / tot_gib)
    torch.cuda.set_per_process_memory_fraction(cap_frac, device=0)

    print("=" * 96, flush=True)
    print(f"V7 GPU ADDENDUM: CHECKPOINTED TBPTT + ENGLISH TECH/CODE 8K STREAMING (48L MAMBA-2-1.3B)", flush=True)
    print(f"GPU={torch.cuda.get_device_name(device)} | PyTorch={torch.__version__} | Cap={cap_frac * tot_gib:.2f} GiB", flush=True)
    print("=" * 96, flush=True)

    # 1. Verify frozen SHA-256 lock
    sha_start = base.verify_protocol_sha256()
    ckpt_sha = base.sha256_file(base.MAMBA2_1B_CKPT)
    print(f"[Lock] 6/6 frozen src/rightlora/ SHA-256 VERIFIED ({sha_start['protocol_id']}), ckpt_sha={ckpt_sha[:12]}", flush=True)

    # 2. Load tokenizer & verify 0-overlap English technical/code corpus
    tok = base.SimpleGPTNeoXTokenizer(base.MAMBA2_TOK)
    dev_doc, held_out_docs, corpus_meta = load_and_verify_english_corpus(tok)
    print(
        f"[Corpus] Verified 1 dev + {len(held_out_docs)} held-out unmodified English tech/code docs "
        f"(min_len={corpus_meta['min_source_doc_tokens']} toks, max_16gram_overlap={corpus_meta['max_16gram_overlap_across_all_7_streams']})",
        flush=True,
    )

    # 3. Load 48-layer Mamba-2-1.3B on GPU
    model = base.load_mamba2_1b_gpu_mixed(device)
    print(
        f"[Model] Loaded Mamba-2-1.3B (bf16 weights + fp32 norms/conv/states, tied={model['tied_embeddings']}) "
        f"in {model['load_s']:.2f}s | static VRAM={model['weights_vram_mib']:.1f} MiB",
        flush=True,
    )

    # 4. Part 1: Checkpointed GPU TBPTT Ladder
    t_p1 = time.perf_counter()
    part1 = run_part1_checkpointed_vram_and_speed_ladder(dev_doc["toks"], model, device)
    part1["part1_wall_seconds"] = round(time.perf_counter() - t_p1, 2)
    print(
        f"\n[Part 1 Complete in {part1['part1_wall_seconds']:.1f}s] "
        f"parity_rel_err={part1['parity_check_w64']['grad_rel_err']:.3e} | "
        f"first_ckpt_oom_w={part1['first_checkpointed_oom_w']} | "
        f"slope={part1['checkpointed_linear_slope_mib_per_tok']} MiB/tok "
        f"({part1['checkpointed_linear_slope_mib_per_chunk32']} MiB/chunk32, proj w=8192: {part1['checkpointed_projected_w8192_total_vram_gib']} GiB)",
        flush=True,
    )

    if args.only_part1:
        sha_end = base.verify_protocol_sha256()
        assert sha_end["all_verified"]
        print("[--only-part1 DONE] Parity + Checkpointed TBPTT ladder verified cleanly!", flush=True)
        return

    # 5. Part 2: 8,192-Token English Technical / Codebase Streaming
    t_p2 = time.perf_counter()
    part2 = run_part2_english_technical_streaming(dev_doc, held_out_docs, model, device)
    part2["part2_wall_seconds"] = round(time.perf_counter() - t_p2, 2)

    # 6. Final SHA-256 lock verification
    sha_end = base.verify_protocol_sha256()
    assert sha_end["all_verified"]

    env_info = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_vram_total_gib": round(tot_gib, 2),
        "gpu_vram_enforced_cap_gib": round(cap_frac * tot_gib, 2),
        "omp_num_threads": 2,
        "precision": "bf16_weights_gemms_fp32_residuals_norms_conv_ssm_H_Xi_lora_adam",
    }

    payload = {
        "benchmark": "V7-GPU-1.3B-En-And-Checkpointed-TBPTT",
        "title": "Real Gradient-Checkpointed GPU TBPTT Ladder & 8,192-Token English Technical/Codebase Streaming on 48-Layer Mamba-2-1.3B (AMD RX 7900 XTX)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": round(time.perf_counter() - t_global, 2),
        "environment": env_info,
        "model": {
            "spec": SPEC,
            "checkpoint_sha256": ckpt_sha,
            "tied_embeddings": model["tied_embeddings"],
            "load_s": model["load_s"],
            "static_weights_vram_mib": model["weights_vram_mib"],
        },
        "protocol_verification_start": sha_start,
        "protocol_verification_end": sha_end,
        "protocol_hparams": {
            "T_tokens": T_LEN,
            "n_held_out_documents": len(held_out_docs),
            "rank": RANK,
            "alpha": ALPHA,
            "accum": ACCUM,
            "chunk_size": CHUNK_SIZE,
            "n_adam_steps_per_stream": T_LEN // ACCUM,
            "grad_clip": GRAD_CLIP,
            "include_D_skip": False,
            "dev_seed": int(dev_doc["seed"]),
            "held_out_seeds": [int(x["seed"]) for x in held_out_docs],
            "dev_lr_base_grid": DEV_LR_BASE_GRID,
            "dev_lr_extend_up": DEV_LR_EXTEND_UP,
            "dev_lr_extend_down": DEV_LR_EXTEND_DOWN,
            "dev_selection_criterion": "lowest_dev_overall_nll",
        },
        "english_corpus_manifest": corpus_meta,
        "part1_checkpointed_tbptt_ladder": part1,
        "part2_english_technical_streaming": part2,
    }

    bad_vals = base._check_finite_recursive(payload)
    assert not bad_vals, f"Non-finite values detected in payload: {bad_vals[:10]}"
    payload["all_payload_values_finite"] = True
    payload["sha256_6_of_6_intact"] = bool(sha_end["all_verified"])

    base._atomic_write_json(OUT_PATH, payload)

    print("\n" + "=" * 96, flush=True)
    print(f"=== PART 2 FINAL HELD-OUT SUMMARY (n=6 English Tech/Code, T=8,192, 48L Mamba-2-1.3B) | total={payload['total_wall_seconds']:.1f}s ===", flush=True)
    arms_out = part2["held_out_evaluation"]["arms"]
    for arm in ["frozen", "d0_online", "tbptt_w4", "tbptt_w32", "rightlora_xi"]:
        a = arms_out[arm]
        print(
            f"  {arm:13s} (lr={a['locked_dev_lr']:.1e}): "
            f"Ov={a['overall_nll']['mean']:.4f} (PPL={a['overall_ppl']['mean']:5.2f}) | "
            f"H1={a['h1_nll']['mean']:.4f} H2={a['h2_nll']['mean']:.4f} (PPL={a['h2_ppl']['mean']:5.2f}) | "
            f"Q1={a['q1_nll']['mean']:.4f} Q4={a['q4_nll']['mean']:.4f} (PPL={a['q4_ppl']['mean']:5.2f}) | "
            f"VRAM={a['peak_vram_allocated_mib']['mean']:6.1f} MiB | {a['tok_per_s']['mean']:6.1f} t/s | fin={a['all_finite']}",
            flush=True,
        )
    print("\n=== PART 2 PAIRED STATISTICS (Primary 4-Way Holm-Bonferroni) ===", flush=True)
    pstats = part2["held_out_evaluation"]["paired_statistics"]
    for metric in ("overall_nll", "overall_ppl", "h1_nll", "h2_nll", "q1_nll", "q4_nll"):
        print(f"  [{metric}]", flush=True)
        for cname, c in pstats[metric]["primary_4way_holm"].items():
            print(
                f"    {cname:28s}: diff={c['mean_diff']:+.4f} +/- {c['ci95_half']:.4f} "
                f"(dz={c['cohens_dz']:+.4f}, p_t={c['p_ttest']:.4g}, p_t_holm={c['p_ttest_holm']:.4g} | "
                f"p_w={c['p_wilcoxon']:.5g}, p_w_holm={c['p_wilcoxon_holm']:.5g}) wins={c['wins_a_over_b']}/6",
                flush=True,
            )
    print(f"\nSaved -> {OUT_PATH}", flush=True)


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

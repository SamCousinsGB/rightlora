#!/usr/bin/env python3
"""Scale Verification: Right-Action Online LoRA (RightLoRA) on Real 1B+ Pretrained HuggingFace LLMs on CPU.

Evaluates BOTH real 1B+ pretrained Right-Action HuggingFace LLM families natively in pure PyTorch
with the SHA-256-frozen `src/rightlora/` package (compiled AVX2 C++ DLL `use_cpp=True`) on CPU:
  1. state-spaces/mamba2-1.3b (`pytorch_model.bin`, 1.344B unique / 1.447B tied params, L=48, D=2048, M=64, P=64, K=128)
  2. BlinkDL/rwkv-7-world 1.5B (`RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth`, 1.527B params, L=24, D=2048, M=32, P=64, K=64)

Runs one model at a time with explicit RAM monitoring, tied-weight deduplication, and `gc.collect()`:
  - Part 0: Checkpoint sanity ("The Eiffel tower is in the city of" -> " Paris", WikiText-2 128-tok frozen PPL, SHA-256).
  - Part 1: Top-layer fp64 exact BPTT equivalence (streamed layer-by-layer fp64 forward + top-layer fp64 BPTT, exact <= 1e-12)
            and fp32 AVX2 exactness + all-layer (48L / 24L) 0-hop cosine alignment vs d=0 across n=3 held-out seeds
            (51001..51003) on BOTH:
              (a) Real WikiText-2 prose (T=64), and
              (b) Long-range WikiText-2 induction recall (span=64, identical protocol to Suite V7-3 Test 3A).
            Uses mathematically bit-identical time-chunked gradient checkpointing (chunk=16) for the reference
            all-layer BPTT pass (verified 0.0 diff vs uncheckpointed BPTT) to keep peak RAM safely < 9 GB.
  - Part 2: Exact live-measured uncheckpointed `saved_tensors_hooks` RAM at w=4, 16, 32, 64 vs O(1) online Xi_t
            trace/total RAM (r=8) and linear slope extrapolation to w=128, T=1024, T=4096.
  - Part 3: Live single-stream CPU speed check (8 threads, frozen vs sparse online Xi_t vs dense online Xi_t + pure Xi overhead).

Outputs:
  - results/v7_scale_1b_check.json
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from rightlora import RightActionValueLoRA, is_cpp_available

DATA_DIR = REPO_ROOT / "data" / "pretrained_v7"
CACHE_DIR = DATA_DIR / "scale_1b_cache"
RESULTS_PATH = REPO_ROOT / "results" / "v7_scale_1b_check.json"
PROTOCOL_PATH = REPO_ROOT / "configs" / "protocol_rightlora.json"

MAMBA2_1B_CKPT = DATA_DIR / "mamba2_1.3b" / "pytorch_model.bin"
MAMBA2_TOK = DATA_DIR / "mamba2_130m" / "tokenizer.json"
RWKV7_1B_CKPT = DATA_DIR / "rwkv7_1.5b" / "RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth"
RWKV7_VOCAB = DATA_DIR / "rwkv7_0.1b" / "rwkv_vocab_v20230424.txt"

HELD_OUT_SEEDS = [51001, 51002, 51003]

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "mamba2_1.3b": {
        "family": "mamba2",
        "hf_repo": "state-spaces/mamba2-1.3b",
        "checkpoint": "pytorch_model.bin",
        "ckpt_path": MAMBA2_1B_CKPT,
        "L": 48,
        "D": 2048,
        "d_inner": 4096,
        "conv_dim": 4352,
        "M": 64,
        "P": 64,
        "K": 128,
        "V": 50288,
        "params_total": 1446747136,
        "params_unique": 1343757312,
    },
    "rwkv7_1.5b": {
        "family": "rwkv7",
        "hf_repo": "BlinkDL/rwkv-7-world",
        "checkpoint": "RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth",
        "ckpt_path": RWKV7_1B_CKPT,
        "L": 24,
        "D": 2048,
        "M": 32,
        "P": 64,
        "K": 64,
        "V": 65536,
        "params_total": 1527404544,
        "params_unique": 1527404544,
    },
}


# =============================================================================
# System RAM Monitoring & Checksum Utilities
# =============================================================================

class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_system_ram_gb() -> Dict[str, float]:
    m = _MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return {
        "total_phys_gb": round(m.ullTotalPhys / 1e9, 2),
        "avail_phys_gb": round(m.ullAvailPhys / 1e9, 2),
        "avail_pagefile_gb": round(m.ullAvailPageFile / 1e9, 2),
        "memory_load_pct": float(m.dwMemoryLoad),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_protocol_sha256() -> Dict[str, Any]:
    with open(PROTOCOL_PATH, "r", encoding="utf-8") as f:
        proto = json.load(f)
    checks = {}
    all_ok = True
    for rel, expected in proto["frozen_sha256"].items():
        actual = sha256_file(REPO_ROOT / rel)
        ok = (actual == expected)
        if not ok:
            all_ok = False
        checks[rel] = {"expected": expected, "actual": actual, "match": ok}
    if not all_ok:
        raise RuntimeError(f"Frozen SHA-256 verification FAILED: {checks}")
    return {
        "protocol_id": proto["protocol_id"],
        "all_verified": all_ok,
        "n_verified": len(checks),
        "files": checks,
        "cpp_avx2_available": bool(is_cpp_available()),
    }


def assert_finite(t: torch.Tensor, label: str) -> None:
    if not torch.isfinite(t).all().item():
        raise RuntimeError(f"Non-finite (NaN/Inf) detected in {label}!")


# =============================================================================
# Tokenizers (Identical to Suite V7-3, Zero External Dependencies)
# =============================================================================

class RWKVWorldTokenizer:
    def __init__(self, vocab_file: Path):
        self.idx2token: Dict[int, bytes] = {}
        with open(vocab_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        sorted_toks: List[bytes] = []
        for l in lines:
            idx = int(l[:l.index(" ")])
            x = eval(l[l.index(" "):l.rindex(" ")])
            x = x.encode("utf-8") if isinstance(x, str) else x
            self.idx2token[idx] = x
            sorted_toks.append(x)
        self.token2idx = {v: k for k, v in self.idx2token.items()}
        self.table: List[List[List[bytes]]] = [[[] for _ in range(256)] for _ in range(256)]
        self.good = [set() for _ in range(256)]
        self.wlen = [0] * 256
        for s in reversed(sorted_toks):
            if len(s) >= 2:
                s0, s1 = s[0], s[1]
                self.table[s0][s1].append(s)
                if len(s) > self.wlen[s0]:
                    self.wlen[s0] = len(s)
                self.good[s0].add(s1)

    def encode(self, text: str) -> List[int]:
        src = text.encode("utf-8")
        n = len(src)
        toks: List[int] = []
        i = 0
        while i < n:
            s = src[i:i + 1]
            if i < n - 1:
                s0, s1 = src[i], src[i + 1]
                if s1 in self.good[s0]:
                    sss = src[i:i + self.wlen[s0]]
                    for cand in self.table[s0][s1]:
                        if sss.startswith(cand):
                            s = cand
                            break
            toks.append(self.token2idx[s])
            i += len(s)
        return toks

    def decode(self, ids: Sequence[int]) -> str:
        return b"".join(self.idx2token[i] for i in ids).decode("utf-8", errors="replace")


class SimpleGPTNeoXTokenizer:
    def __init__(self, path: Path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab: Dict[str, int] = data["model"]["vocab"]
        self.id2tok = {v: k for k, v in self.vocab.items()}
        merges = data["model"]["merges"]
        self.bpe_ranks = {
            (tuple(m.split(" ")) if isinstance(m, str) else tuple(m)): rank
            for rank, m in enumerate(merges)
        }
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.byte_encoder = {b: chr(c) for b, c in zip(bs, cs)}
        self.byte_decoder = {chr(c): b for b, c in zip(bs, cs)}
        self.pat = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
        )
        self.cache: Dict[str, Tuple[str, ...]] = {}

    def bpe(self, token: str) -> Tuple[str, ...]:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        if len(word) <= 1:
            return word
        while True:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**18))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            nw = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    nw.append(first + second)
                    i += 2
                else:
                    nw.append(word[i])
                    i += 1
            word = tuple(nw)
            if len(word) == 1:
                break
        self.cache[token] = word
        return word

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        for tok in self.pat.findall(text):
            enc = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
            for piece in self.bpe(enc):
                ids.append(self.vocab[piece])
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        s = "".join(self.id2tok.get(i, "") for i in ids)
        return bytes([self.byte_decoder[c] for c in s if c in self.byte_decoder]).decode(
            "utf-8", errors="replace"
        )


def load_tokenizer(model_name: str):
    if MODEL_SPECS[model_name]["family"] == "rwkv7":
        return RWKVWorldTokenizer(RWKV7_VOCAB)
    return SimpleGPTNeoXTokenizer(MAMBA2_TOK)


# =============================================================================
# Memory-Safe Weight Loaders & Parameterized Step Primitives
# =============================================================================

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight


def torch_load_mmap(path: Path) -> Dict[str, torch.Tensor]:
    """Load PyTorch checkpoint using mmap=True to avoid committing the raw file into Windows pagefile."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=True)


def load_weights_fp32_inplace(model_name: str) -> Dict[str, torch.Tensor]:
    """Load checkpoint via mmap and convert to fp32 preserving tied embeddings."""
    path = MODEL_SPECS[model_name]["ckpt_path"]
    sd = torch_load_mmap(path)
    keys = list(sd.keys())
    w: Dict[str, torch.Tensor] = {}
    ptr_map: Dict[int, torch.Tensor] = {}
    for k in keys:
        t = sd.pop(k)
        ptr = t.data_ptr()
        if ptr in ptr_map and tuple(t.shape) == tuple(ptr_map[ptr].shape):
            w[k] = ptr_map[ptr]
        else:
            t32 = t.to(dtype=torch.float32)
            w[k] = t32
            ptr_map[ptr] = t32
        del t
    del sd
    gc.collect()
    return w


def init_states(model_name: str, dtype: torch.dtype = torch.float32) -> List[Dict[str, torch.Tensor]]:
    sp = MODEL_SPECS[model_name]
    L, D, M, P, K = sp["L"], sp["D"], sp["M"], sp["P"], sp["K"]
    if sp["family"] == "rwkv7":
        return [
            {
                "x_att": torch.zeros(D, dtype=dtype),
                "x_ffn": torch.zeros(D, dtype=dtype),
                "H": torch.zeros(M, P, K, dtype=dtype),
            }
            for _ in range(L)
        ]
    conv_dim = sp["conv_dim"]
    return [
        {
            "conv": torch.zeros(conv_dim, 4, dtype=dtype),
            "H": torch.zeros(M, P, K, dtype=dtype),
        }
        for _ in range(L)
    ]


# --- RWKV-7 (Parameterized for D=2048, L=24, M=32, P=64, K=64) ---

def rwkv7_layer_step_bptt(
    l: int,
    x: torch.Tensor,
    v_first: Optional[torch.Tensor],
    x_att: torch.Tensor,
    x_ffn: torch.Tensor,
    H: torch.Tensor,
    w: Dict[str, torch.Tensor],
    sp: Dict[str, Any],
    ad: Optional[RightActionValueLoRA] = None,
    detach_ffn_shift: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    D, M, P, K = sp["D"], sp["M"], sp["P"], sp["K"]
    p = f"blocks.{l}."
    x_ln1 = F.layer_norm(x, (D,), w[p + "ln1.weight"], w[p + "ln1.bias"], eps=1e-5)
    xx = x_att - x_ln1
    new_x_att = x_ln1
    xr = x_ln1 + xx * w[p + "att.x_r"].view(-1)
    xw = x_ln1 + xx * w[p + "att.x_w"].view(-1)
    xk = x_ln1 + xx * w[p + "att.x_k"].view(-1)
    xv = x_ln1 + xx * w[p + "att.x_v"].view(-1)
    xa = x_ln1 + xx * w[p + "att.x_a"].view(-1)
    xg = x_ln1 + xx * w[p + "att.x_g"].view(-1)

    r_v = F.linear(xr, w[p + "att.receptance.weight"])
    w_raw = -F.softplus(-(w[p + "att.w0"].view(-1) + torch.tanh(xw @ w[p + "att.w1"]) @ w[p + "att.w2"])) - 0.5
    decay = torch.exp(-torch.exp(w_raw)).view(M, K)
    k_v = F.linear(xk, w[p + "att.key.weight"])
    v_base = F.linear(xv, w[p + "att.value.weight"])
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
    v_h = v_base.view(M, P) + (ad(xv) if ad is not None else 0.0)

    H_kk = torch.einsum("hij,hj->hi", H, kk)
    new_H = H * decay[:, None, :] - H_kk[:, :, None] * (kk * a_h)[:, None, :] + v_h[:, :, None] * k_mod[:, None, :]

    y_state = torch.einsum("hij,hj->hi", new_H, r_h)
    y_norm = F.group_norm(
        y_state.reshape(1, D), M, w[p + "att.ln_x.weight"], w[p + "att.ln_x.bias"], eps=64e-5
    ).reshape(M, P)
    bonus = (r_h * k_mod * w[p + "att.r_k"]).sum(dim=-1, keepdim=True) * v_h
    x = x + F.linear((y_norm + bonus).reshape(D) * g_v, w[p + "att.output.weight"])

    x_ln2 = F.layer_norm(x, (D,), w[p + "ln2.weight"], w[p + "ln2.bias"], eps=1e-5)
    prev_ffn = x_ffn.detach() if detach_ffn_shift else x_ffn
    xx2 = prev_ffn - x_ln2
    new_x_ffn = x_ln2
    kf = torch.relu(F.linear(x_ln2 + xx2 * w[p + "ffn.x_k"].view(-1), w[p + "ffn.key.weight"])) ** 2
    x = x + F.linear(kf, w[p + "ffn.value.weight"])
    return x, v_first, new_x_att, new_x_ffn, new_H


def rwkv7_step_bptt(
    tok_id: int,
    states: List[Dict[str, torch.Tensor]],
    w: Dict[str, torch.Tensor],
    sp: Dict[str, Any],
    ads: Optional[List[RightActionValueLoRA]] = None,
    detach_last_ffn_shift: bool = False,
    compute_logits: bool = True,
) -> Optional[torch.Tensor]:
    L, D = sp["L"], sp["D"]
    x = F.layer_norm(w["emb.weight"][tok_id], (D,), w["blocks.0.ln0.weight"], w["blocks.0.ln0.bias"], eps=1e-5)
    v_first = None
    for l in range(L):
        st = states[l]
        ad = ads[l] if ads is not None else None
        x, v_first, nxa, nxf, nH = rwkv7_layer_step_bptt(
            l, x, v_first, st["x_att"], st["x_ffn"], st["H"], w, sp, ad=ad,
            detach_ffn_shift=(detach_last_ffn_shift and l == L - 1),
        )
        st["x_att"], st["x_ffn"], st["H"] = nxa, nxf, nH
    if not compute_logits:
        return None
    return F.linear(F.layer_norm(x, (D,), w["ln_out.weight"], w["ln_out.bias"], eps=1e-5), w["head.weight"])


def rwkv7_step_online(
    tok_id: int,
    states: List[Dict[str, torch.Tensor]],
    w: Dict[str, torch.Tensor],
    sp: Dict[str, Any],
    ads: List[RightActionValueLoRA],
    mode: str,
    need_grad: bool,
    record_d0_alongside_xi: bool = False,
    return_top_inputs: bool = False,
) -> Tuple[
    Optional[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    Optional[Tuple[torch.Tensor, torch.Tensor]],
]:
    """Single-step online forward for RWKV-7 (mode in {'xi', 'd0', 'frozen'})."""
    L, D, M, P, K = sp["L"], sp["D"], sp["M"], sp["P"], sp["K"]
    dtype = w["emb.weight"].dtype
    top_inp = None

    if not need_grad:
        with torch.no_grad():
            x = F.layer_norm(w["emb.weight"][tok_id], (D,), w["blocks.0.ln0.weight"], w["blocks.0.ln0.bias"], eps=1e-5)
            v_first = None
            for l in range(L):
                if return_top_inputs and l == L - 1:
                    top_inp = (x.clone(), v_first.clone())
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
                r_v = F.linear(xr, w[p + "att.receptance.weight"])
                w_raw = -F.softplus(-(w[p + "att.w0"].view(-1) + torch.tanh(xw @ w[p + "att.w1"]) @ w[p + "att.w2"])) - 0.5
                decay = torch.exp(-torch.exp(w_raw)).view(M, K)
                k_v = F.linear(xk, w[p + "att.key.weight"])
                v_base = F.linear(xv, w[p + "att.value.weight"])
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
                v_h = v_base.view(M, P) + (0.0 if mode == "frozen" else ad(xv))
                H = st["H"]
                H_kk = torch.einsum("hij,hj->hi", H, kk)
                H = H * decay[:, None, :] - H_kk[:, :, None] * (kk * a_h)[:, None, :] + v_h[:, :, None] * k_mod[:, None, :]
                st["H"] = H
                if mode == "xi":
                    z_t = ad.state.project_z(xv)
                    ad.state.update_rwkv7(
                        z_t=z_t,
                        w_t=decay.unsqueeze(0),
                        kap_hat_t=kk.unsqueeze(0),
                        a_t=a_h.unsqueeze(0),
                        k_t=k_mod.unsqueeze(0),
                        q_t=r_h.unsqueeze(0),
                    )
                y_state = torch.einsum("hij,hj->hi", H, r_h)
                y_norm = F.group_norm(
                    y_state.reshape(1, D), M, w[p + "att.ln_x.weight"], w[p + "att.ln_x.bias"], eps=64e-5
                ).reshape(M, P)
                bonus = (r_h * k_mod * w[p + "att.r_k"]).sum(dim=-1, keepdim=True) * v_h
                x = x + F.linear((y_norm + bonus).reshape(D) * g_v, w[p + "att.output.weight"])
                x_ln2 = F.layer_norm(x, (D,), w[p + "ln2.weight"], w[p + "ln2.bias"], eps=1e-5)
                xx2 = st["x_ffn"] - x_ln2
                st["x_ffn"] = x_ln2
                kf = torch.relu(F.linear(x_ln2 + xx2 * w[p + "ffn.x_k"].view(-1), w[p + "ffn.key.weight"])) ** 2
                x = x + F.linear(kf, w[p + "ffn.value.weight"])
            logits = (
                F.linear(F.layer_norm(x, (D,), w["ln_out.weight"], w["ln_out.bias"], eps=1e-5), w["head.weight"])
                if mode == "frozen"
                else None
            )
            return logits, [], [], [], [], top_inp

    # need_grad == True: 1-step autograd graph only
    x = F.layer_norm(w["emb.weight"][tok_id].detach(), (D,), w["blocks.0.ln0.weight"], w["blocks.0.ln0.bias"], eps=1e-5)
    v_first = None
    ps_list: List[torch.Tensor] = []
    pp_list: List[torch.Tensor] = []
    qd_list: List[torch.Tensor] = []
    bz_list: List[torch.Tensor] = []
    for l in range(L):
        if return_top_inputs and l == L - 1:
            top_inp = (x.detach().clone(), v_first.detach().clone())
        p = f"blocks.{l}."
        st = states[l]
        ad = ads[l]
        x_ln1 = F.layer_norm(x, (D,), w[p + "ln1.weight"], w[p + "ln1.bias"], eps=1e-5)
        xx = st["x_att"].detach() - x_ln1
        st["x_att"] = x_ln1.detach()
        xr = x_ln1 + xx * w[p + "att.x_r"].view(-1)
        xw = x_ln1 + xx * w[p + "att.x_w"].view(-1)
        xk = x_ln1 + xx * w[p + "att.x_k"].view(-1)
        xv = x_ln1 + xx * w[p + "att.x_v"].view(-1)
        xa = x_ln1 + xx * w[p + "att.x_a"].view(-1)
        xg = x_ln1 + xx * w[p + "att.x_g"].view(-1)
        r_v = F.linear(xr, w[p + "att.receptance.weight"])
        w_raw = -F.softplus(-(w[p + "att.w0"].view(-1) + torch.tanh(xw @ w[p + "att.w1"]) @ w[p + "att.w2"])) - 0.5
        decay = torch.exp(-torch.exp(w_raw)).view(M, K)
        k_v = F.linear(xk, w[p + "att.key.weight"])
        v_base = F.linear(xv, w[p + "att.value.weight"])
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
        v_h = v_base.view(M, P) + ad(xv.detach())
        H_prev = st["H"].detach()
        H_kk = torch.einsum("hij,hj->hi", H_prev, kk)
        H = H_prev * decay[:, None, :] - H_kk[:, :, None] * (kk * a_h)[:, None, :] + v_h[:, :, None] * k_mod[:, None, :]
        st["H"] = H.detach()
        with torch.no_grad():
            z_t = ad.state.project_z(xv)
            if mode == "xi":
                ad.state.update_rwkv7(
                    z_t=z_t,
                    w_t=decay.unsqueeze(0),
                    kap_hat_t=kk.unsqueeze(0),
                    a_t=a_h.unsqueeze(0),
                    k_t=k_mod.unsqueeze(0),
                    q_t=r_h.unsqueeze(0),
                )
            if mode == "d0" or record_d0_alongside_xi:
                qd_list.append((k_mod.detach() * r_h.detach()).sum(dim=-1)[:, None] * z_t[0][None, :])
            bz_list.append((r_h.detach() * k_mod.detach() * w[p + "att.r_k"]).sum(dim=-1)[:, None] * z_t[0][None, :])
        ps = torch.zeros(M, P, dtype=dtype, requires_grad=True)
        pp = torch.zeros(M, P, dtype=dtype, requires_grad=True)
        ps_list.append(ps)
        pp_list.append(pp)
        y_state = torch.einsum("hij,hj->hi", H, r_h) + ps
        y_norm = F.group_norm(
            y_state.reshape(1, D), M, w[p + "att.ln_x.weight"], w[p + "att.ln_x.bias"], eps=64e-5
        ).reshape(M, P)
        bonus = (r_h * k_mod * w[p + "att.r_k"]).sum(dim=-1, keepdim=True) * v_h
        x = x + F.linear((y_norm + bonus + pp).reshape(D) * g_v, w[p + "att.output.weight"])
        x_ln2 = F.layer_norm(x, (D,), w[p + "ln2.weight"], w[p + "ln2.bias"], eps=1e-5)
        xx2 = st["x_ffn"].detach() - x_ln2
        st["x_ffn"] = x_ln2.detach()
        kf = torch.relu(F.linear(x_ln2 + xx2 * w[p + "ffn.x_k"].view(-1), w[p + "ffn.key.weight"])) ** 2
        x = x + F.linear(kf, w[p + "ffn.value.weight"])

    logits = F.linear(F.layer_norm(x, (D,), w["ln_out.weight"], w["ln_out.bias"], eps=1e-5), w["head.weight"])
    return logits, ps_list, pp_list, qd_list, bz_list, top_inp


# --- Mamba-2 (Parameterized for D=2048, L=48, d_inner=4096, conv_dim=4352, M=64, P=64, K=128) ---

def mamba2_layer_step_bptt(
    l: int,
    res_in: Optional[torch.Tensor],
    h_in: torch.Tensor,
    conv_in: torch.Tensor,
    H_in: torch.Tensor,
    w: Dict[str, torch.Tensor],
    sp: Dict[str, Any],
    ad: Optional[RightActionValueLoRA] = None,
    include_D_skip: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    d_inner, conv_dim, M, P, K = sp["d_inner"], sp["conv_dim"], sp["M"], sp["P"], sp["K"]
    p = f"backbone.layers.{l}."
    res = h_in if res_in is None else (res_in + h_in)
    x = rms_norm(res, w[p + "norm.weight"])
    zxbcdt = F.linear(x, w[p + "mixer.in_proj.weight"])
    z = zxbcdt[:d_inner]
    xBC = zxbcdt[d_inner:d_inner + conv_dim]
    dt_in = zxbcdt[d_inner + conv_dim:]
    cs = torch.cat([conv_in[:, 1:], xBC[:, None]], dim=-1)
    xBC = F.silu((cs * w[p + "mixer.conv1d.weight"].squeeze(1)).sum(dim=-1) + w[p + "mixer.conv1d.bias"])
    x_conv = xBC[:d_inner].view(M, P)
    B_t, C_t = xBC[d_inner:d_inner + K], xBC[d_inner + K:]
    dv = ad(x) if ad is not None else 0.0
    x_write = x_conv + dv
    x_skip = x_write if include_D_skip else x_conv
    dt = F.softplus(dt_in + w[p + "mixer.dt_bias"])
    dA = torch.exp(dt * (-torch.exp(w[p + "mixer.A_log"])))
    H = H_in * dA[:, None, None] + (dt[:, None] * x_write)[:, :, None] * B_t[None, None, :]
    y = torch.einsum("hpn,n->hp", H, C_t) + w[p + "mixer.D"][:, None] * x_skip
    h = F.linear(rms_norm(y.reshape(d_inner) * F.silu(z), w[p + "mixer.norm.weight"]), w[p + "mixer.out_proj.weight"])
    return res, h, cs, H


def mamba2_step_bptt(
    tok_id: int,
    states: List[Dict[str, torch.Tensor]],
    w: Dict[str, torch.Tensor],
    sp: Dict[str, Any],
    ads: Optional[List[RightActionValueLoRA]] = None,
    include_D_skip: bool = False,
    compute_logits: bool = True,
) -> Optional[torch.Tensor]:
    L = sp["L"]
    h = w["backbone.embedding.weight"][tok_id]
    res = None
    for l in range(L):
        st = states[l]
        ad = ads[l] if ads is not None else None
        res, h, ncs, nH = mamba2_layer_step_bptt(
            l, res, h, st["conv"], st["H"], w, sp, ad=ad, include_D_skip=include_D_skip
        )
        st["conv"], st["H"] = ncs, nH
    if not compute_logits:
        return None
    return F.linear(rms_norm(res + h, w["backbone.norm_f.weight"]), w["lm_head.weight"])


def mamba2_step_online(
    tok_id: int,
    states: List[Dict[str, torch.Tensor]],
    w: Dict[str, torch.Tensor],
    sp: Dict[str, Any],
    ads: List[RightActionValueLoRA],
    mode: str,
    need_grad: bool,
    include_D_skip: bool = False,
    record_d0_alongside_xi: bool = False,
) -> Tuple[Optional[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """Single-step online forward for Mamba-2 (mode in {'xi', 'd0', 'frozen'})."""
    L, d_inner, conv_dim, M, P, K = sp["L"], sp["d_inner"], sp["conv_dim"], sp["M"], sp["P"], sp["K"]
    dtype = w["backbone.embedding.weight"].dtype
    if not need_grad:
        with torch.no_grad():
            h = w["backbone.embedding.weight"][tok_id]
            res = None
            for l in range(L):
                p = f"backbone.layers.{l}."
                st = states[l]
                ad = ads[l]
                res = h if res is None else (res + h)
                x = rms_norm(res, w[p + "norm.weight"])
                zxbcdt = F.linear(x, w[p + "mixer.in_proj.weight"])
                z = zxbcdt[:d_inner]
                xBC = zxbcdt[d_inner:d_inner + conv_dim]
                dt_in = zxbcdt[d_inner + conv_dim:]
                cs = torch.cat([st["conv"][:, 1:], xBC[:, None]], dim=-1)
                st["conv"] = cs
                xBC = F.silu((cs * w[p + "mixer.conv1d.weight"].squeeze(1)).sum(dim=-1) + w[p + "mixer.conv1d.bias"])
                x_conv = xBC[:d_inner].view(M, P)
                B_t, C_t = xBC[d_inner:d_inner + K], xBC[d_inner + K:]
                dv = 0.0 if mode == "frozen" else ad(x)
                x_write = x_conv + dv
                x_skip = x_write if include_D_skip else x_conv
                dt = F.softplus(dt_in + w[p + "mixer.dt_bias"])
                dA = torch.exp(dt * (-torch.exp(w[p + "mixer.A_log"])))
                H = st["H"] * dA[:, None, None] + (dt[:, None] * x_write)[:, :, None] * B_t[None, None, :]
                st["H"] = H
                if mode == "xi":
                    d_arg = w[p + "mixer.D"] if include_D_skip else None
                    ad.state.update_mamba2(
                        u_t=x, lam_t=dA, b_t=dt[:, None] * B_t[None, :], q_t=C_t, D_skip=d_arg
                    )
                y = torch.einsum("hpn,n->hp", H, C_t) + w[p + "mixer.D"][:, None] * x_skip
                h = F.linear(
                    rms_norm(y.reshape(d_inner) * F.silu(z), w[p + "mixer.norm.weight"]),
                    w[p + "mixer.out_proj.weight"],
                )
            logits = (
                F.linear(rms_norm(res + h, w["backbone.norm_f.weight"]), w["lm_head.weight"])
                if mode == "frozen"
                else None
            )
            return logits, [], []

    h = w["backbone.embedding.weight"][tok_id].detach()
    res = None
    probes: List[torch.Tensor] = []
    qd_list: List[torch.Tensor] = []
    for l in range(L):
        p = f"backbone.layers.{l}."
        st = states[l]
        ad = ads[l]
        res = h if res is None else (res + h)
        x = rms_norm(res, w[p + "norm.weight"])
        zxbcdt = F.linear(x, w[p + "mixer.in_proj.weight"])
        z = zxbcdt[:d_inner]
        xBC = zxbcdt[d_inner:d_inner + conv_dim]
        dt_in = zxbcdt[d_inner + conv_dim:]
        cs = torch.cat([st["conv"].detach()[:, 1:], xBC[:, None]], dim=-1)
        st["conv"] = cs.detach()
        xBC = F.silu((cs * w[p + "mixer.conv1d.weight"].squeeze(1)).sum(dim=-1) + w[p + "mixer.conv1d.bias"])
        x_conv = xBC[:d_inner].view(M, P)
        B_t, C_t = xBC[d_inner:d_inner + K], xBC[d_inner + K:]
        dv = ad(x.detach())
        x_write = x_conv + dv
        x_skip = x_write if include_D_skip else x_conv
        dt = F.softplus(dt_in + w[p + "mixer.dt_bias"])
        dA = torch.exp(dt * (-torch.exp(w[p + "mixer.A_log"])))
        H = st["H"].detach() * dA[:, None, None] + (dt[:, None] * x_write)[:, :, None] * B_t[None, None, :]
        st["H"] = H.detach()
        with torch.no_grad():
            d_arg = w[p + "mixer.D"] if include_D_skip else None
            if mode == "xi":
                ad.state.update_mamba2(
                    u_t=x, lam_t=dA, b_t=dt[:, None] * B_t[None, :], q_t=C_t, D_skip=d_arg
                )
            if mode == "d0" or record_d0_alongside_xi:
                z_t = ad.state.last_z if mode == "xi" else ad.state.project_z(x)
                coeff = dt.detach() * torch.dot(B_t.detach(), C_t.detach())
                if include_D_skip:
                    coeff = coeff + w[p + "mixer.D"]
                qd_list.append(coeff[:, None] * z_t[0][None, :])
        pr = torch.zeros(M, P, dtype=dtype, requires_grad=True)
        probes.append(pr)
        y = torch.einsum("hpn,n->hp", H, C_t) + w[p + "mixer.D"][:, None] * x_skip + pr
        h = F.linear(
            rms_norm(y.reshape(d_inner) * F.silu(z), w[p + "mixer.norm.weight"]),
            w[p + "mixer.out_proj.weight"],
        )
    logits = F.linear(rms_norm(res + h, w["backbone.norm_f.weight"]), w["lm_head.weight"])
    return logits, probes, qd_list


# =============================================================================
# Mathematically Exact Time-Chunked Checkpointed BPTT (RAM-Safe Ground Truth)
# =============================================================================

def eval_exact_bptt_chunked(
    model_name: str,
    inp: Sequence[int],
    tgts: Sequence[int],
    final_only: bool,
    w: Dict[str, torch.Tensor],
    ads: List[RightActionValueLoRA],
    include_D_skip: bool = False,
    chunk_size: int = 16,
) -> Tuple[float, List[torch.Tensor]]:
    """Compute exact full-sequence BPTT gradients using time-chunked gradient checkpointing.

    Produces mathematically identical fp32 gradients to uncheckpointed BPTT while capping peak
    autograd RAM at `chunk_size` steps (~1.6 GiB on Mamba-2-1.3B vs ~9.0 GiB uncheckpointed).
    """
    sp = MODEL_SPECS[model_name]
    L = sp["L"]
    T_n = len(inp)
    denom = 1.0 if final_only else float(T_n)
    st = init_states(model_name, dtype=torch.float32)
    a_params = [ad.A_r for ad in ads]

    if sp["family"] == "mamba2":
        flat_state: List[torch.Tensor] = []
        for l in range(L):
            flat_state.append(st[l]["conv"])
            flat_state.append(st[l]["H"])

        def run_chunk(t_start: int, t_end: int, *args: torch.Tensor):
            c_states = [{"conv": args[2 * l], "H": args[2 * l + 1]} for l in range(L)]
            chunk_loss = torch.zeros((), dtype=torch.float32)
            for t in range(t_start, t_end):
                need_l = (t == T_n - 1) if final_only else True
                logits = mamba2_step_bptt(
                    inp[t], c_states, w, sp, ads=ads, include_D_skip=include_D_skip, compute_logits=need_l
                )
                if need_l:
                    tgt_id = tgts[0] if final_only else tgts[t]
                    chunk_loss = chunk_loss + F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt_id]))
            out_state = []
            for l in range(L):
                out_state.append(c_states[l]["conv"])
                out_state.append(c_states[l]["H"])
            return (chunk_loss, *out_state)

        total_loss = torch.zeros((), dtype=torch.float32)
        for t0 in range(0, T_n, chunk_size):
            t1 = min(T_n, t0 + chunk_size)
            # Pass a_params explicitly so checkpoint tracks gradient dependence cleanly
            res_tuple = checkpoint(
                lambda *all_args, _t0=t0, _t1=t1: run_chunk(_t0, _t1, *all_args[:2 * L]),
                *flat_state,
                *a_params,
                use_reentrant=False,
            )
            total_loss = total_loss + res_tuple[0]
            flat_state = list(res_tuple[1:])
    else:
        flat_state = []
        for l in range(L):
            flat_state.append(st[l]["x_att"])
            flat_state.append(st[l]["x_ffn"])
            flat_state.append(st[l]["H"])

        def run_chunk_rwkv(t_start: int, t_end: int, *args: torch.Tensor):
            c_states = [
                {"x_att": args[3 * l], "x_ffn": args[3 * l + 1], "H": args[3 * l + 2]}
                for l in range(L)
            ]
            chunk_loss = torch.zeros((), dtype=torch.float32)
            for t in range(t_start, t_end):
                need_l = (t == T_n - 1) if final_only else True
                logits = rwkv7_step_bptt(
                    inp[t], c_states, w, sp, ads=ads, detach_last_ffn_shift=False, compute_logits=need_l
                )
                if need_l:
                    tgt_id = tgts[0] if final_only else tgts[t]
                    chunk_loss = chunk_loss + F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt_id]))
            out_state = []
            for l in range(L):
                out_state.append(c_states[l]["x_att"])
                out_state.append(c_states[l]["x_ffn"])
                out_state.append(c_states[l]["H"])
            return (chunk_loss, *out_state)

        total_loss = torch.zeros((), dtype=torch.float32)
        for t0 in range(0, T_n, chunk_size):
            t1 = min(T_n, t0 + chunk_size)
            res_tuple = checkpoint(
                lambda *all_args, _t0=t0, _t1=t1: run_chunk_rwkv(_t0, _t1, *all_args[:3 * L]),
                *flat_state,
                *a_params,
                use_reentrant=False,
            )
            total_loss = total_loss + res_tuple[0]
            flat_state = list(res_tuple[1:])

    loss = total_loss / denom
    assert_finite(loss, f"{model_name}_bptt_loss")
    loss.backward()
    grads = []
    for l, ad in enumerate(ads):
        g = ad.A_r.grad.detach().clone()
        assert_finite(g, f"{model_name}_bptt_grad_L{l}")
        grads.append(g)
    loss_val = float(loss.item())
    del total_loss, loss, flat_state, st
    gc.collect()
    return loss_val, grads


# =============================================================================
# Exact Streamed Layer-by-Layer FP64 Top-Layer Verification (< 4 GB RAM!)
# =============================================================================

def run_fp64_top_layer_exact_check(
    model_name: str,
    seed: int = 51001,
    T: int = 24,
    rank: int = 8,
    include_D_skip: bool = False,
) -> Dict[str, Any]:
    """Stream layers 0..L-2 in fp64 (no_grad) from native checkpoint, then run top layer L-1 in fp64 BPTT vs Xi_t.

    Bit-for-bit identical to full-model fp64 BPTT for layer L-1 while using < 4 GB RAM!
    """
    sp = MODEL_SPECS[model_name]
    L, D, M, P, K = sp["L"], sp["D"], sp["M"], sp["P"], sp["K"]
    tok = load_tokenizer(model_name)
    with open(DATA_DIR / "datasets" / "wikitext2_test.txt", "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    toks = tok.encode(txt[2000:6000])[:T + 1]
    inp, tgts = toks[:-1], toks[1:]

    sd = torch_load_mmap(sp["ckpt_path"])
    ads_64 = [
        RightActionValueLoRA(D, M, P, K, rank=rank, alpha=8.0, init_A_std=0.02, seed=seed + 131 * l, dtype=torch.float64, use_cpp=False)
        for l in range(L)
    ]

    if sp["family"] == "mamba2":
        d_inner, conv_dim = sp["d_inner"], sp["conv_dim"]
        emb = sd["backbone.embedding.weight"]
        seq_h = [emb[tid].to(torch.float64) for tid in inp]
        seq_res: List[Optional[torch.Tensor]] = [None] * T

        # Stream layers 0..L-2 in fp64 under no_grad
        with torch.no_grad():
            for l in range(L - 1):
                p = f"backbone.layers.{l}."
                wl = {k: sd[k].to(torch.float64) for k in sd if k.startswith(p)}
                conv_st = torch.zeros(conv_dim, 4, dtype=torch.float64)
                H_st = torch.zeros(M, P, K, dtype=torch.float64)
                ad = ads_64[l]
                for t in range(T):
                    res_t, h_t, conv_st, H_st = mamba2_layer_step_bptt(
                        l, seq_res[t], seq_h[t], conv_st, H_st, wl, sp, ad=ad, include_D_skip=include_D_skip
                    )
                    seq_res[t] = res_t
                    seq_h[t] = h_t
                del wl

        # Top layer L-1 + norm_f + lm_head in fp64
        l_top = L - 1
        p_top = f"backbone.layers.{l_top}."
        w_top = {k: sd[k].to(torch.float64) for k in sd if k.startswith(p_top)}
        w_top["backbone.norm_f.weight"] = sd["backbone.norm_f.weight"].to(torch.float64)
        w_top["lm_head.weight"] = sd["lm_head.weight"].to(torch.float64)
        del sd
        gc.collect()

        # 1) Exact fp64 BPTT on top layer L-1
        ad_b = ads_64[l_top]
        ad_b.A_r.grad = None
        conv_st = torch.zeros(conv_dim, 4, dtype=torch.float64)
        H_st = torch.zeros(M, P, K, dtype=torch.float64)
        loss_b = torch.zeros((), dtype=torch.float64)
        for t in range(T):
            res_t, h_t, conv_st, H_st = mamba2_layer_step_bptt(
                l_top, seq_res[t], seq_h[t], conv_st, H_st, w_top, sp, ad=ad_b, include_D_skip=include_D_skip
            )
            logits = F.linear(rms_norm(res_t + h_t, w_top["backbone.norm_f.weight"]), w_top["lm_head.weight"])
            loss_b = loss_b + F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgts[t]]))
        loss_b = loss_b / float(T)
        loss_b.backward()
        g_bptt = ad_b.A_r.grad.detach().clone()

        # 2) Exact fp64 Online Xi_t on top layer L-1
        ad_x = RightActionValueLoRA(
            D, M, P, K, rank=rank, alpha=8.0, init_A_std=0.02, seed=seed + 131 * l_top, dtype=torch.float64, use_cpp=False
        )
        ad_x.A_r.requires_grad_(False)
        conv_st = torch.zeros(conv_dim, 4, dtype=torch.float64)
        H_st = torch.zeros(M, P, K, dtype=torch.float64)
        g_xi = torch.zeros_like(ad_x.A_r)
        loss_x = 0.0
        for t in range(T):
            res_t = seq_res[t] + seq_h[t]
            x = rms_norm(res_t, w_top[p_top + "norm.weight"])
            zxbcdt = F.linear(x, w_top[p_top + "mixer.in_proj.weight"])
            z, xBC, dt_in = zxbcdt[:d_inner], zxbcdt[d_inner:d_inner + conv_dim], zxbcdt[d_inner + conv_dim:]
            conv_st = torch.cat([conv_st[:, 1:], xBC[:, None]], dim=-1).detach()
            xBC = F.silu((conv_st * w_top[p_top + "mixer.conv1d.weight"].squeeze(1)).sum(dim=-1) + w_top[p_top + "mixer.conv1d.bias"])
            x_conv = xBC[:d_inner].view(M, P)
            B_t, C_t = xBC[d_inner:d_inner + K], xBC[d_inner + K:]
            dv = ad_x(x.detach())
            x_write = x_conv + dv
            x_skip = x_write if include_D_skip else x_conv
            dt = F.softplus(dt_in + w_top[p_top + "mixer.dt_bias"])
            dA = torch.exp(dt * (-torch.exp(w_top[p_top + "mixer.A_log"])))
            H_st = (H_st.detach() * dA[:, None, None] + (dt[:, None] * x_write)[:, :, None] * B_t[None, None, :]).detach()
            with torch.no_grad():
                d_arg = w_top[p_top + "mixer.D"] if include_D_skip else None
                ad_x.state.update_mamba2(u_t=x, lam_t=dA, b_t=dt[:, None] * B_t[None, :], q_t=C_t, D_skip=d_arg)
            pr = torch.zeros(M, P, dtype=torch.float64, requires_grad=True)
            y = torch.einsum("hpn,n->hp", H_st, C_t) + w_top[p_top + "mixer.D"][:, None] * x_skip + pr
            h_t = F.linear(
                rms_norm(y.reshape(d_inner) * F.silu(z), w_top[p_top + "mixer.norm.weight"]),
                w_top[p_top + "mixer.out_proj.weight"],
            )
            logits = F.linear(rms_norm(res_t + h_t, w_top["backbone.norm_f.weight"]), w_top["lm_head.weight"])
            lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgts[t]])) / float(T)
            loss_x += float(lt.item())
            lt.backward()
            with torch.no_grad():
                g_xi.add_(ad_x.state.compute_grad(pr.grad))

        assert_finite(g_bptt, "mamba2_fp64_bptt")
        assert_finite(g_xi, "mamba2_fp64_xi")
        rel_err = float((g_xi - g_bptt).norm().item() / (g_bptt.norm().item() + 1e-18))
        cos_val = float(F.cosine_similarity(g_xi.reshape(1, -1), g_bptt.reshape(1, -1)).item())
        del w_top, ads_64, ad_x, seq_h, seq_res
        gc.collect()
        return {
            "seed": seed,
            "T": T,
            "top_layer": l_top,
            "include_D_skip": include_D_skip,
            "loss_bptt": float(loss_b.item()),
            "loss_online": loss_x,
            "rel_err_end_to_end": rel_err,
            "rel_err_exact_wkv7_no_ffn_shift": None,
            "cos_xi_top": cos_val,
        }

    # RWKV-7-1.5B fp64 streamed layer-by-layer
    emb = sd["emb.weight"]
    ln0_w = sd["blocks.0.ln0.weight"].to(torch.float64)
    ln0_b = sd["blocks.0.ln0.bias"].to(torch.float64)
    seq_x = [F.layer_norm(emb[tid].to(torch.float64), (D,), ln0_w, ln0_b, eps=1e-5) for tid in inp]
    seq_v_first: List[Optional[torch.Tensor]] = [None] * T

    with torch.no_grad():
        for l in range(L - 1):
            p = f"blocks.{l}."
            wl = {k: sd[k].to(torch.float64) for k in sd if k.startswith(p)}
            x_att = torch.zeros(D, dtype=torch.float64)
            x_ffn = torch.zeros(D, dtype=torch.float64)
            H_st = torch.zeros(M, P, K, dtype=torch.float64)
            ad = ads_64[l]
            for t in range(T):
                x_out, vf_out, x_att, x_ffn, H_st = rwkv7_layer_step_bptt(
                    l, seq_x[t], seq_v_first[t], x_att, x_ffn, H_st, wl, sp, ad=ad, detach_ffn_shift=False
                )
                seq_x[t] = x_out
                if l == 0:
                    seq_v_first[t] = vf_out
            del wl

    l_top = L - 1
    p_top = f"blocks.{l_top}."
    w_top = {k: sd[k].to(torch.float64) for k in sd if k.startswith(p_top)}
    w_top["ln_out.weight"] = sd["ln_out.weight"].to(torch.float64)
    w_top["ln_out.bias"] = sd["ln_out.bias"].to(torch.float64)
    w_top["head.weight"] = sd["head.weight"].to(torch.float64)
    del sd
    gc.collect()

    def eval_top_rwkv(detach_ffn_shift: bool) -> Tuple[float, torch.Tensor]:
        ad_b = RightActionValueLoRA(
            D, M, P, K, rank=rank, alpha=8.0, init_A_std=0.02, seed=seed + 131 * l_top, dtype=torch.float64, use_cpp=False
        )
        x_att = torch.zeros(D, dtype=torch.float64)
        x_ffn = torch.zeros(D, dtype=torch.float64)
        H_st = torch.zeros(M, P, K, dtype=torch.float64)
        loss_b = torch.zeros((), dtype=torch.float64)
        for t in range(T):
            x_out, _, x_att, x_ffn, H_st = rwkv7_layer_step_bptt(
                l_top, seq_x[t], seq_v_first[t], x_att, x_ffn, H_st, w_top, sp, ad=ad_b, detach_ffn_shift=detach_ffn_shift
            )
            logits = F.linear(F.layer_norm(x_out, (D,), w_top["ln_out.weight"], w_top["ln_out.bias"], eps=1e-5), w_top["head.weight"])
            loss_b = loss_b + F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgts[t]]))
        loss_b = loss_b / float(T)
        loss_b.backward()
        return float(loss_b.item()), ad_b.A_r.grad.detach().clone()

    loss_b, g_bptt_full = eval_top_rwkv(detach_ffn_shift=False)
    _, g_bptt_noshift = eval_top_rwkv(detach_ffn_shift=True)

    # Online Xi_t on top layer L-1 in fp64
    ad_x = RightActionValueLoRA(
        D, M, P, K, rank=rank, alpha=8.0, init_A_std=0.02, seed=seed + 131 * l_top, dtype=torch.float64, use_cpp=False
    )
    ad_x.A_r.requires_grad_(False)
    x_att = torch.zeros(D, dtype=torch.float64)
    x_ffn = torch.zeros(D, dtype=torch.float64)
    H_st = torch.zeros(M, P, K, dtype=torch.float64)
    g_xi = torch.zeros_like(ad_x.A_r)
    loss_x = 0.0
    for t in range(T):
        x = seq_x[t].detach()
        vf = seq_v_first[t].detach()
        x_ln1 = F.layer_norm(x, (D,), w_top[p_top + "ln1.weight"], w_top[p_top + "ln1.bias"], eps=1e-5)
        xx = x_att.detach() - x_ln1
        x_att = x_ln1.detach()
        xr = x_ln1 + xx * w_top[p_top + "att.x_r"].view(-1)
        xw = x_ln1 + xx * w_top[p_top + "att.x_w"].view(-1)
        xk = x_ln1 + xx * w_top[p_top + "att.x_k"].view(-1)
        xv = x_ln1 + xx * w_top[p_top + "att.x_v"].view(-1)
        xa = x_ln1 + xx * w_top[p_top + "att.x_a"].view(-1)
        xg = x_ln1 + xx * w_top[p_top + "att.x_g"].view(-1)
        r_v = F.linear(xr, w_top[p_top + "att.receptance.weight"])
        w_raw = -F.softplus(-(w_top[p_top + "att.w0"].view(-1) + torch.tanh(xw @ w_top[p_top + "att.w1"]) @ w_top[p_top + "att.w2"])) - 0.5
        decay = torch.exp(-torch.exp(w_raw)).view(M, K)
        k_v = F.linear(xk, w_top[p_top + "att.key.weight"])
        v_base = F.linear(xv, w_top[p_top + "att.value.weight"])
        v_base = v_base + (vf - v_base) * torch.sigmoid(
            w_top[p_top + "att.v0"].view(-1) + (xv @ w_top[p_top + "att.v1"]) @ w_top[p_top + "att.v2"]
        )
        a_v = torch.sigmoid(w_top[p_top + "att.a0"].view(-1) + (xa @ w_top[p_top + "att.a1"]) @ w_top[p_top + "att.a2"])
        g_v = torch.sigmoid(xg @ w_top[p_top + "att.g1"]) @ w_top[p_top + "att.g2"]
        kk = F.normalize((k_v * w_top[p_top + "att.k_k"].view(-1)).view(M, K), dim=-1, p=2.0)
        k_mod = (k_v * (1.0 + (a_v - 1.0) * w_top[p_top + "att.k_a"].view(-1))).view(M, K)
        a_h = a_v.view(M, K)
        r_h = r_v.view(M, K)
        v_h = v_base.view(M, P) + ad_x(xv.detach())
        H_prev = H_st.detach()
        H_kk = torch.einsum("hij,hj->hi", H_prev, kk)
        H_st = (H_prev * decay[:, None, :] - H_kk[:, :, None] * (kk * a_h)[:, None, :] + v_h[:, :, None] * k_mod[:, None, :]).detach()
        with torch.no_grad():
            z_t = ad_x.state.project_z(xv)
            ad_x.state.update_rwkv7(
                z_t=z_t, w_t=decay.unsqueeze(0), kap_hat_t=kk.unsqueeze(0),
                a_t=a_h.unsqueeze(0), k_t=k_mod.unsqueeze(0), q_t=r_h.unsqueeze(0),
            )
            bz = (r_h.detach() * k_mod.detach() * w_top[p_top + "att.r_k"]).sum(dim=-1)[:, None] * z_t[0][None, :]
        ps = torch.zeros(M, P, dtype=torch.float64, requires_grad=True)
        pp = torch.zeros(M, P, dtype=torch.float64, requires_grad=True)
        y_state = torch.einsum("hij,hj->hi", H_st, r_h) + ps
        y_norm = F.group_norm(
            y_state.reshape(1, D), M, w_top[p_top + "att.ln_x.weight"], w_top[p_top + "att.ln_x.bias"], eps=64e-5
        ).reshape(M, P)
        bonus = (r_h * k_mod * w_top[p_top + "att.r_k"]).sum(dim=-1, keepdim=True) * v_h
        x = x + F.linear((y_norm + bonus + pp).reshape(D) * g_v, w_top[p_top + "att.output.weight"])
        x_ln2 = F.layer_norm(x, (D,), w_top[p_top + "ln2.weight"], w_top[p_top + "ln2.bias"], eps=1e-5)
        xx2 = x_ffn.detach() - x_ln2
        x_ffn = x_ln2.detach()
        kf = torch.relu(F.linear(x_ln2 + xx2 * w_top[p_top + "ffn.x_k"].view(-1), w_top[p_top + "ffn.key.weight"])) ** 2
        x = x + F.linear(kf, w_top[p_top + "ffn.value.weight"])
        logits = F.linear(F.layer_norm(x, (D,), w_top["ln_out.weight"], w_top["ln_out.bias"], eps=1e-5), w_top["head.weight"])
        lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgts[t]])) / float(T)
        loss_x += float(lt.item())
        lt.backward()
        with torch.no_grad():
            g_xi.add_(ad_x.state.compute_grad(ps.grad) + torch.einsum("hp,hr->hpr", pp.grad, bz))

    assert_finite(g_bptt_full, "rwkv7_fp64_bptt_full")
    assert_finite(g_bptt_noshift, "rwkv7_fp64_bptt_noshift")
    assert_finite(g_xi, "rwkv7_fp64_xi")
    rel_e2e = float((g_xi - g_bptt_full).norm().item() / (g_bptt_full.norm().item() + 1e-18))
    rel_ns = float((g_xi - g_bptt_noshift).norm().item() / (g_bptt_noshift.norm().item() + 1e-18))
    cos_val = float(F.cosine_similarity(g_xi.reshape(1, -1), g_bptt_full.reshape(1, -1)).item())
    del w_top, ads_64, ad_x, seq_x, seq_v_first
    gc.collect()
    return {
        "seed": seed,
        "T": T,
        "top_layer": l_top,
        "include_D_skip": False,
        "loss_bptt": loss_b,
        "loss_online": loss_x,
        "rel_err_end_to_end": rel_e2e,
        "rel_err_exact_wkv7_no_ffn_shift": rel_ns,
        "cos_xi_top": cos_val,
    }


# =============================================================================
# Part 0: Checkpoint Sanity Check
# =============================================================================

def run_sanity_check(model_name: str, w: Dict[str, torch.Tensor], tok) -> Dict[str, Any]:
    sp = MODEL_SPECS[model_name]
    ckpt_path = sp["ckpt_path"]
    prompt = "The Eiffel tower is in the city of"
    ids = tok.encode(prompt)
    st = init_states(model_name, dtype=torch.float32)

    with torch.no_grad():
        for tid in ids:
            logits = (
                rwkv7_step_bptt(tid, st, w, sp)
                if sp["family"] == "rwkv7"
                else mamba2_step_bptt(tid, st, w, sp)
            )
        assert_finite(logits, f"{model_name}_sanity_logits")
        probs = F.softmax(logits, dim=-1)
        vals, idxs = torch.topk(probs, 3)
        top3 = [{"token": tok.decode([i.item()]), "prob": round(v.item(), 4)} for v, i in zip(vals, idxs)]
        gen = []
        nxt = idxs[0].item()
        for _ in range(14):
            gen.append(nxt)
            logits = (
                rwkv7_step_bptt(nxt, st, w, sp)
                if sp["family"] == "rwkv7"
                else mamba2_step_bptt(nxt, st, w, sp)
            )
            nxt = int(logits.argmax().item())

    # WikiText-2 128-tok frozen PPL
    with open(DATA_DIR / "datasets" / "wikitext2_test.txt", "r", encoding="utf-8", errors="ignore") as f:
        wt_txt = f.read()[2000:10000]
    wt_ids = tok.encode(wt_txt)[:129]
    st = init_states(model_name, dtype=torch.float32)
    tot_nll = 0.0
    with torch.no_grad():
        for t in range(128):
            logits = (
                rwkv7_step_bptt(wt_ids[t], st, w, sp)
                if sp["family"] == "rwkv7"
                else mamba2_step_bptt(wt_ids[t], st, w, sp)
            )
            tot_nll += F.cross_entropy(logits.unsqueeze(0), torch.tensor([wt_ids[t + 1]])).item()
    wt_nll = tot_nll / 128.0
    spec_clean = {k: v for k, v in sp.items() if k != "ckpt_path"}
    return {
        "model_name": model_name,
        "hf_repo": sp["hf_repo"],
        "checkpoint": sp["checkpoint"],
        "checkpoint_bytes": int(ckpt_path.stat().st_size),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "spec": spec_clean,
        "prompt": prompt,
        "top3_next_token": top3,
        "greedy_completion": prompt + tok.decode(gen),
        "wikitext2_128tok_frozen_nll": round(wt_nll, 4),
        "wikitext2_128tok_frozen_ppl": round(math.exp(wt_nll), 4),
    }


# =============================================================================
# Part 1: All-Layer Gradient Exactness & Cosine Alignment (Prose + Induction)
# =============================================================================

def build_task_sequence(tok, task_kind: str, seed: int, prose_T: int = 64) -> Tuple[List[int], List[int], bool]:
    with open(DATA_DIR / "datasets" / "wikitext2_test.txt", "r", encoding="utf-8", errors="ignore") as f:
        wt_raw = f.read()
    if task_kind == "prose":
        # Distinct non-overlapping WikiText-2 test passages per seed
        off = 2000 + (seed - 51001) * 10000
        toks = tok.encode(wt_raw[off:off + 5000])[:prose_T + 1]
        return toks[:-1], toks[1:], False

    # Exact same long-range WikiText-2 induction recall protocol as Suite V7-3 Test 3A (span=64)!
    wt_lines = [ln.strip() for ln in wt_raw.splitlines() if len(ln.strip()) > 120 and not ln.strip().startswith("=")]
    rng = random.Random(seed)
    keys = ["Alpha", "Beta", "Gamma", "Delta"]
    src_vals = ["North", "South", "East", "West"]
    dst_vals = ["Red", "Blue", "Green", "Gold"]
    codebook = dict(zip(src_vals, dst_vals))
    svs = [rng.choice(src_vals) for _ in range(4)]
    hdr = "Record: " + " ".join(f"{k} is {v}." for k, v in zip(keys, svs)) + "\n"
    fl = tok.encode(wt_lines[(seed * 7) % len(wt_lines)])[:64]
    qi = rng.choice(range(4))
    q_str = f"\nRecord: {keys[qi]} is"
    inp = tok.encode(hdr) + fl + tok.encode(q_str)
    tgts = [tok.encode(" " + codebook[svs[qi]])[0]]
    return inp, tgts, True


def verify_checkpoint_equivalence(model_name: str, w: Dict[str, torch.Tensor], tok) -> Dict[str, Any]:
    """Quick T=16 check proving time-chunked checkpointed BPTT == uncheckpointed BPTT (rel err ~ 0)."""
    sp = MODEL_SPECS[model_name]
    L, D, M, P, K = sp["L"], sp["D"], sp["M"], sp["P"], sp["K"]
    inp, tgts, _ = build_task_sequence(tok, "prose", 51001, prose_T=16)

    # Uncheckpointed
    ads_u = [RightActionValueLoRA(D, M, P, K, rank=8, alpha=8.0, init_A_std=0.02, seed=51001 + 131 * l, use_cpp=False) for l in range(L)]
    st = init_states(model_name)
    loss_u = torch.zeros(())
    for t in range(16):
        logits = (
            rwkv7_step_bptt(inp[t], st, w, sp, ads=ads_u)
            if sp["family"] == "rwkv7"
            else mamba2_step_bptt(inp[t], st, w, sp, ads=ads_u)
        )
        loss_u = loss_u + F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgts[t]]))
    (loss_u / 16.0).backward()
    gu = [ad.A_r.grad.detach().clone() for ad in ads_u]
    del st, loss_u, ads_u
    gc.collect()

    # Checkpointed (chunk=8)
    ads_c = [RightActionValueLoRA(D, M, P, K, rank=8, alpha=8.0, init_A_std=0.02, seed=51001 + 131 * l, use_cpp=False) for l in range(L)]
    _, gc_list = eval_exact_bptt_chunked(model_name, inp, tgts, False, w, ads_c, include_D_skip=False, chunk_size=8)
    max_rel = max(
        float((gc_list[l].double() - gu[l].double()).norm().item() / (gu[l].double().norm().item() + 1e-18))
        for l in range(L)
    )
    del ads_c, gu, gc_list
    gc.collect()
    return {"T": 16, "chunk_size": 8, "max_layer_rel_err_ckpt_vs_unckpt": max_rel}


def run_one_alignment_seed(
    model_name: str,
    task_kind: str,
    seed: int,
    w: Dict[str, torch.Tensor],
    tok,
    include_D_skip: bool = False,
    prose_T: int = 64,
    rank: int = 8,
) -> Dict[str, Any]:
    cache_file = CACHE_DIR / f"align_{model_name}_{task_kind}_dskip{int(include_D_skip)}_s{seed}.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    t0 = time.perf_counter()
    sp = MODEL_SPECS[model_name]
    L, D, M, P, K = sp["L"], sp["D"], sp["M"], sp["P"], sp["K"]
    inp, tgts, final_only = build_task_sequence(tok, task_kind, seed, prose_T=prose_T)
    T_n = len(inp)
    denom = 1.0 if final_only else float(T_n)

    # 1) Exact Full-Sequence BPTT (time-chunked checkpointing chunk=16 for RAM safety)
    ads_b = [
        RightActionValueLoRA(D, M, P, K, rank=rank, alpha=8.0, init_A_std=0.02, seed=seed + 131 * l, use_cpp=False)
        for l in range(L)
    ]
    loss_bptt, gb_full = eval_exact_bptt_chunked(
        model_name, inp, tgts, final_only, w, ads_b, include_D_skip=include_D_skip, chunk_size=16
    )
    del ads_b
    gc.collect()

    # 2) Single-Pass Online Xi_t (with frozen src/rightlora AVX2 C++!) + Simultaneous Exact d=0
    ads_x = [
        RightActionValueLoRA(D, M, P, K, rank=rank, alpha=8.0, init_A_std=0.02, seed=seed + 131 * l, use_cpp=True)
        for l in range(L)
    ]
    for ad in ads_x:
        ad.A_r.requires_grad_(False)
    st = init_states(model_name, dtype=torch.float32)
    gx_list = [torch.zeros_like(ad.A_r) for ad in ads_x]
    gd_list = [torch.zeros_like(ad.A_r) for ad in ads_x]
    loss_on = 0.0
    rwkv_top_inputs: List[Tuple[torch.Tensor, torch.Tensor]] = []

    for t in range(T_n):
        need_l = (t == T_n - 1) if final_only else True
        if sp["family"] == "rwkv7":
            logits, ps, pp, qd, bz, top_inp = rwkv7_step_online(
                inp[t], st, w, sp, ads_x, mode="xi", need_grad=need_l,
                record_d0_alongside_xi=True, return_top_inputs=True,
            )
            rwkv_top_inputs.append(top_inp)
            if need_l:
                tgt_id = tgts[0] if final_only else tgts[t]
                lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt_id])) / denom
                loss_on += float(lt.item())
                lt.backward()
                with torch.no_grad():
                    for l in range(L):
                        gx_list[l].add_(
                            ads_x[l].state.compute_grad(ps[l].grad) + torch.einsum("hp,hr->hpr", pp[l].grad, bz[l])
                        )
                        gd_list[l].add_(
                            torch.einsum("hp,hr->hpr", ps[l].grad, qd[l]) + torch.einsum("hp,hr->hpr", pp[l].grad, bz[l])
                        )
        else:
            logits, probes, qd = mamba2_step_online(
                inp[t], st, w, sp, ads_x, mode="xi", need_grad=need_l,
                include_D_skip=include_D_skip, record_d0_alongside_xi=True,
            )
            if need_l:
                tgt_id = tgts[0] if final_only else tgts[t]
                lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt_id])) / denom
                loss_on += float(lt.item())
                lt.backward()
                with torch.no_grad():
                    for l in range(L):
                        gx_list[l].add_(ads_x[l].state.compute_grad(probes[l].grad))
                        gd_list[l].add_(torch.einsum("hp,hr->hpr", probes[l].grad, qd[l]))

    # For RWKV-7, compute exact top-layer BPTT with detach_last_ffn_shift=True in 1 layer only (exact!)
    g_top_noshift = None
    if sp["family"] == "rwkv7":
        l_top = L - 1
        ad_top = RightActionValueLoRA(
            D, M, P, K, rank=rank, alpha=8.0, init_A_std=0.02, seed=seed + 131 * l_top, use_cpp=False
        )
        x_att = torch.zeros(D, dtype=torch.float32)
        x_ffn = torch.zeros(D, dtype=torch.float32)
        H_st = torch.zeros(M, P, K, dtype=torch.float32)
        loss_ns = torch.zeros((), dtype=torch.float32)
        for t in range(T_n):
            need_l = (t == T_n - 1) if final_only else True
            x_in, vf_in = rwkv_top_inputs[t]
            x_out, _, x_att, x_ffn, H_st = rwkv7_layer_step_bptt(
                l_top, x_in, vf_in, x_att, x_ffn, H_st, w, sp, ad=ad_top, detach_ffn_shift=True
            )
            if need_l:
                logits = F.linear(F.layer_norm(x_out, (D,), w["ln_out.weight"], w["ln_out.bias"], eps=1e-5), w["head.weight"])
                tgt_id = tgts[0] if final_only else tgts[t]
                loss_ns = loss_ns + F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt_id]))
        (loss_ns / denom).backward()
        g_top_noshift = ad_top.A_r.grad.detach().clone()
        del ad_top, loss_ns

    layers_out = []
    for l in range(L):
        assert_finite(gx_list[l], f"{model_name}_xi_grad_L{l}")
        assert_finite(gd_list[l], f"{model_name}_d0_grad_L{l}")
        b = gb_full[l].reshape(-1).double()
        x_ = gx_list[l].reshape(-1).double()
        d_ = gd_list[l].reshape(-1).double()
        nb = float(b.norm().item())
        nx = float(x_.norm().item())
        nd = float(d_.norm().item())
        rel_x = float((x_ - b).norm().item() / (nb + 1e-18))
        cos_x = float(F.cosine_similarity(x_.unsqueeze(0), b.unsqueeze(0)).item())
        cos_d = float(F.cosine_similarity(d_.unsqueeze(0), b.unsqueeze(0)).item())
        entry: Dict[str, Any] = {
            "layer": l,
            "norm_bptt": nb,
            "norm_xi": nx,
            "norm_d0": nd,
            "norm_ratio_xi": float(nx / (nb + 1e-18)),
            "norm_ratio_d0": float(nd / (nb + 1e-18)),
            "rel_err_xi": rel_x,
            "cos_xi": cos_x,
            "cos_d0": cos_d,
        }
        if l == L - 1 and g_top_noshift is not None:
            bn = g_top_noshift.reshape(-1).double()
            entry["rel_err_xi_exact_wkv7_no_ffn_shift"] = float((x_ - bn).norm().item() / (bn.norm().item() + 1e-18))
        layers_out.append(entry)

    out = {
        "model_name": model_name,
        "task_kind": task_kind,
        "seed": seed,
        "include_D_skip": include_D_skip,
        "use_cpp": bool(ads_x[0].state.use_cpp),
        "T": T_n,
        "wall_s": round(time.perf_counter() - t0, 2),
        "loss_bptt": loss_bptt,
        "loss_online": loss_on,
        "loss_abs_diff": abs(loss_bptt - loss_on),
        "trace_nbytes_total": int(sum(ad.state.trace_nbytes() for ad in ads_x)),
        "layers": layers_out,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    del ads_x, st, gb_full, gx_list, gd_list, rwkv_top_inputs
    gc.collect()
    return out


def aggregate_alignment_runs(model_name: str, runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    L = MODEL_SPECS[model_name]["L"]
    top_rels = [r["layers"][-1]["rel_err_xi"] for r in runs]
    top_rels_ns = [
        r["layers"][-1]["rel_err_xi_exact_wkv7_no_ffn_shift"]
        for r in runs
        if "rel_err_xi_exact_wkv7_no_ffn_shift" in r["layers"][-1]
    ]

    per_layer = []
    layer_mean_cos_xi = []
    layer_mean_cos_d0 = []
    layer_mean_ratio_xi = []
    layer_mean_ratio_d0 = []
    layer_mean_nb = []

    for l in range(L):
        c_xi = [r["layers"][l]["cos_xi"] for r in runs]
        c_d0 = [r["layers"][l]["cos_d0"] for r in runs]
        nb = [r["layers"][l]["norm_bptt"] for r in runs]
        nx = [r["layers"][l]["norm_xi"] for r in runs]
        nd = [r["layers"][l]["norm_d0"] for r in runs]
        rx = [r["layers"][l]["norm_ratio_xi"] for r in runs]
        rd = [r["layers"][l]["norm_ratio_d0"] for r in runs]
        re_xi = [r["layers"][l]["rel_err_xi"] for r in runs]

        m_cxi = float(np.mean(c_xi))
        m_cd0 = float(np.mean(c_d0))
        m_nb = float(np.mean(nb))
        m_rx = float(np.mean(rx))
        m_rd = float(np.mean(rd))
        layer_mean_cos_xi.append(m_cxi)
        layer_mean_cos_d0.append(m_cd0)
        layer_mean_ratio_xi.append(m_rx)
        layer_mean_ratio_d0.append(m_rd)
        layer_mean_nb.append(m_nb)

        per_layer.append({
            "layer": l,
            "mean_norm_bptt": round(m_nb, 4),
            "mean_norm_xi": round(float(np.mean(nx)), 4),
            "mean_norm_d0": round(float(np.mean(nd)), 4),
            "norm_ratio_xi_over_bptt": round(m_rx, 4),
            "norm_ratio_d0_over_bptt": round(m_rd, 4),
            "rel_err_xi_mean": round(float(np.mean(re_xi)), 6),
            "cos_xi_mean": round(m_cxi, 4),
            "cos_xi_std": round(float(np.std(c_xi, ddof=1)), 4) if len(c_xi) > 1 else 0.0,
            "cos_xi_min": round(float(np.min(c_xi)), 4),
            "cos_xi_max": round(float(np.max(c_xi)), 4),
            "cos_d0_mean": round(m_cd0, 4),
            "cos_d0_std": round(float(np.std(c_d0, ddof=1)), 4) if len(c_d0) > 1 else 0.0,
            "cos_d0_min": round(float(np.min(c_d0)), 4),
            "cos_d0_max": round(float(np.max(c_d0)), 4),
        })

    # Norm-weighted mean cosine (weights each layer by its mean BPTT gradient norm)
    w_sum = sum(layer_mean_nb) + 1e-18
    norm_w_cos_xi = sum(layer_mean_nb[l] * layer_mean_cos_xi[l] for l in range(L)) / w_sum
    norm_w_cos_d0 = sum(layer_mean_nb[l] * layer_mean_cos_d0[l] for l in range(L)) / w_sum

    # Top-5 highest-||grad_BPTT|| layers (primary pretrained induction / heavy-gradient layers)
    top5_by_norm = sorted(per_layer, key=lambda x: x["mean_norm_bptt"], reverse=True)[:5]
    # Also check upper half layers (L//2 .. L-1)
    upper_xi = float(np.mean(layer_mean_cos_xi[L // 2:]))
    upper_d0 = float(np.mean(layer_mean_cos_d0[L // 2:]))

    return {
        "n_seeds": len(runs),
        "seeds": [r["seed"] for r in runs],
        "T_per_seed": [r["T"] for r in runs],
        "use_cpp_avx2": bool(runs[0]["use_cpp"]),
        "trace_nbytes_total": int(runs[0]["trace_nbytes_total"]),
        "trace_mib_fp32": round(runs[0]["trace_nbytes_total"] / (1024**2), 4),
        "max_loss_abs_diff": float(max(r["loss_abs_diff"] for r in runs)),
        "top_layer_max_rel_err_end_to_end": float(max(top_rels)),
        "top_layer_mean_rel_err_end_to_end": float(np.mean(top_rels)),
        "top_layer_max_rel_err_exact_wkv7_no_ffn_shift": float(max(top_rels_ns)) if top_rels_ns else None,
        "all_layers_mean_cos_xi": round(float(np.mean(layer_mean_cos_xi)), 4),
        "all_layers_min_cos_xi": round(float(np.min(layer_mean_cos_xi)), 4),
        "all_layers_max_cos_xi": round(float(np.max(layer_mean_cos_xi)), 4),
        "all_layers_mean_cos_d0": round(float(np.mean(layer_mean_cos_d0)), 4),
        "all_layers_min_cos_d0": round(float(np.min(layer_mean_cos_d0)), 4),
        "all_layers_max_cos_d0": round(float(np.max(layer_mean_cos_d0)), 4),
        "upper_half_layers_mean_cos_xi": round(upper_xi, 4),
        "upper_half_layers_mean_cos_d0": round(upper_d0, 4),
        "bptt_norm_weighted_cos_xi": round(float(norm_w_cos_xi), 4),
        "bptt_norm_weighted_cos_d0": round(float(norm_w_cos_d0), 4),
        "all_layers_mean_norm_ratio_xi": round(float(np.mean(layer_mean_ratio_xi)), 4),
        "all_layers_mean_norm_ratio_d0": round(float(np.mean(layer_mean_ratio_d0)), 4),
        "top5_highest_bptt_norm_layers": top5_by_norm,
        "per_layer": per_layer,
    }


# =============================================================================
# Part 2: Exact Live-Measured Autograd RAM & Part 3: CPU Speed Check
# =============================================================================

def measure_live_ram(model_name: str, w: Dict[str, torch.Tensor], tok, rank: int = 8) -> Dict[str, Any]:
    sp = MODEL_SPECS[model_name]
    L, D, M, P, K = sp["L"], sp["D"], sp["M"], sp["P"], sp["K"]
    base_weight_ptrs = {t.data_ptr() for t in w.values()}
    with open(DATA_DIR / "datasets" / "wikitext2_test.txt", "r", encoding="utf-8", errors="ignore") as f:
        toks = tok.encode(f.read()[2000:6000])[:80]

    ram_rows: Dict[str, Any] = {}
    max_measured_w = 1
    for label, mode, W in [
        ("online_xi_O1", "xi", 1),
        ("tbptt_w4", "tbptt", 4),
        ("tbptt_w16", "tbptt", 16),
        ("tbptt_w32", "tbptt", 32),
        ("tbptt_w64", "tbptt", 64),
    ]:
        gc.collect()
        ram_before = get_system_ram_gb()
        print(
            f"  [RAM] {model_name} {label} (W={W}) | avail_phys={ram_before['avail_phys_gb']:.2f}GB, "
            f"avail_page={ram_before['avail_pagefile_gb']:.2f}GB",
            flush=True,
        )
        tracemalloc.start()
        ads = [RightActionValueLoRA(D, M, P, K, rank=rank, seed=51001 + l, use_cpp=(mode == "xi")) for l in range(L)]
        weight_ptrs = set(base_weight_ptrs)
        for ad in ads:
            weight_ptrs.add(ad.B_r.data_ptr())
            weight_ptrs.add(ad.A_r.data_ptr())
            if mode == "xi":
                ad.A_r.requires_grad_(False)
        st = init_states(model_name, dtype=torch.float32)
        saved: Dict[int, int] = {}

        def pack(t: torch.Tensor) -> torch.Tensor:
            ptr = t.data_ptr()
            if ptr not in weight_ptrs and ptr not in saved:
                saved[ptr] = int(t.numel() * t.element_size())
            return t

        def unpack(t: torch.Tensor) -> torch.Tensor:
            return t

        try:
            with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                loss = torch.zeros(())
                for t in range(W):
                    if sp["family"] == "rwkv7":
                        if mode == "xi":
                            logits, _, _, _, _, _ = rwkv7_step_online(toks[t], st, w, sp, ads, mode="xi", need_grad=True)
                        else:
                            logits = rwkv7_step_bptt(toks[t], st, w, sp, ads=ads)
                    else:
                        if mode == "xi":
                            logits, _, _ = mamba2_step_online(toks[t], st, w, sp, ads, mode="xi", need_grad=True)
                        else:
                            logits = mamba2_step_bptt(toks[t], st, w, sp, ads=ads)
                    loss = loss + F.cross_entropy(logits.unsqueeze(0), torch.tensor([toks[t + 1]]))
                loss.backward()
            _, py_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        except RuntimeError as exc:
            tracemalloc.stop()
            print(f"  [RAM WARNING] {model_name} {label} (W={W}) hit OS memory limit: {exc}", flush=True)
            del st, ads, saved
            gc.collect()
            break

        ag_bytes = int(sum(saved.values()))
        xi_bytes = int(sum(ad.state.trace_nbytes() for ad in ads)) if mode == "xi" else 0
        adam_bytes = int(L * M * P * rank * 4 * 3)  # A_r + Adam m + Adam v (fp32)
        tot_bytes = ag_bytes + xi_bytes + adam_bytes
        ram_rows[label] = {
            "window": W,
            "autograd_saved_mib": round(ag_bytes / (1024**2), 4),
            "xi_trace_mib_fp32": round(xi_bytes / (1024**2), 4),
            "xi_trace_mib_fp16": round(xi_bytes / (2 * 1024**2), 4),
            "adapter_and_adam_mib_fp32": round(adam_bytes / (1024**2), 4),
            "total_adapt_mib_fp32": round(tot_bytes / (1024**2), 4),
            "tracemalloc_peak_kib": round(py_peak / 1024.0, 2),
        }
        max_measured_w = W
        del loss, st, ads, saved
        gc.collect()

    slope_16_32 = (ram_rows["tbptt_w32"]["autograd_saved_mib"] - ram_rows["tbptt_w16"]["autograd_saved_mib"]) / 16.0
    if "tbptt_w64" in ram_rows:
        slope_main = (ram_rows["tbptt_w64"]["autograd_saved_mib"] - ram_rows["tbptt_w32"]["autograd_saved_mib"]) / 32.0
        intercept_mib = ram_rows["tbptt_w64"]["autograd_saved_mib"] - slope_main * 64.0
        slope_basis = "w32_to_w64"
    else:
        slope_main = slope_16_32
        intercept_mib = ram_rows["tbptt_w32"]["autograd_saved_mib"] - slope_main * 32.0
        slope_basis = "w16_to_w32"

    xi_tot = ram_rows["online_xi_O1"]["total_adapt_mib_fp32"]
    xi_tr = ram_rows["online_xi_O1"]["xi_trace_mib_fp32"]
    adam_mib = ram_rows["online_xi_O1"]["adapter_and_adam_mib_fp32"]
    w64_ag_val = ram_rows["tbptt_w64"]["autograd_saved_mib"] if "tbptt_w64" in ram_rows else (intercept_mib + slope_main * 64.0)
    w64_tot_val = ram_rows["tbptt_w64"]["total_adapt_mib_fp32"] if "tbptt_w64" in ram_rows else (w64_ag_val + adam_mib)
    w128_ag_est = intercept_mib + slope_main * 128.0
    w128_tot_est = w128_ag_est + adam_mib
    t1024_ag_gib = (intercept_mib + slope_main * 1024.0) / 1024.0
    t4096_ag_gib = (intercept_mib + slope_main * 4096.0) / 1024.0

    ram_extrap = {
        "max_live_measured_window": max_measured_w,
        "slope_basis": slope_basis,
        "bptt_slope_mib_per_tok_fp32": round(slope_main, 4),
        "bptt_slope_16_to_32_mib_per_tok_fp32": round(slope_16_32, 4),
        "bptt_intercept_mib_fp32": round(intercept_mib, 4),
        "bptt_w64_autograd_mib_fp32": round(w64_ag_val, 4),
        "bptt_w64_total_mib_fp32": round(w64_tot_val, 4),
        "bptt_w128_est_autograd_mib_fp32": round(w128_ag_est, 4),
        "bptt_w128_est_total_mib_fp32": round(w128_tot_est, 4),
        "bptt_T1024_est_gib_fp32": round(t1024_ag_gib, 4),
        "bptt_T4096_est_gib_fp32": round(t4096_ag_gib, 4),
        "ratio_w64_over_xi_total": round(w64_tot_val / xi_tot, 4),
        "ratio_w64_over_xi_trace": round(w64_ag_val / xi_tr, 4),
        "ratio_w128_est_over_xi_total": round(w128_tot_est / xi_tot, 4),
        "ratio_T4096_est_over_xi_total": round((t4096_ag_gib * 1024.0) / xi_tot, 4),
        "ratio_T4096_est_over_xi_trace": round((t4096_ag_gib * 1024.0) / xi_tr, 4),
    }
    return {"ram_measured": ram_rows, "ram_extrapolated": ram_extrap}


def measure_cpu_speed(model_name: str, w: Dict[str, torch.Tensor], tok, rank: int = 8) -> Dict[str, Any]:
    """Live single-stream CPU speed check (8 threads, plus 4 threads reference)."""
    sp = MODEL_SPECS[model_name]
    L, D, M, P, K = sp["L"], sp["D"], sp["M"], sp["P"], sp["K"]
    with open(DATA_DIR / "datasets" / "wikitext2_test.txt", "r", encoding="utf-8", errors="ignore") as f:
        toks = tok.encode(f.read()[2000:6000])[:40]

    speed: Dict[str, Any] = {}
    n_warmup = 3
    n_eval = 25  # 25 tokens -> sparse has 1 backward (4% query density, matching Suite V7-3!)

    for nt in [8, 4]:
        torch.set_num_threads(nt)
        ads = [RightActionValueLoRA(D, M, P, K, rank=rank, seed=51001 + l, use_cpp=True) for l in range(L)]
        for ad in ads:
            ad.A_r.requires_grad_(False)

        # 1) Frozen inference
        st = init_states(model_name, dtype=torch.float32)
        with torch.no_grad():
            for t in range(n_warmup):
                if sp["family"] == "rwkv7":
                    rwkv7_step_bptt(toks[t], st, w, sp)
                else:
                    mamba2_step_bptt(toks[t], st, w, sp)
            t0 = time.perf_counter()
            for t in range(n_warmup, n_warmup + n_eval):
                if sp["family"] == "rwkv7":
                    rwkv7_step_bptt(toks[t], st, w, sp)
                else:
                    mamba2_step_bptt(toks[t], st, w, sp)
            dt_inf = (time.perf_counter() - t0) * 1000.0 / float(n_eval)

        # 2) Sparse online Xi_t (forward + AVX2 Xi update every token, 1-step backward on 1/25 tokens = 4%)
        st = init_states(model_name, dtype=torch.float32)
        for ad in ads:
            ad.reset_state(1)
        for t in range(n_warmup):
            if sp["family"] == "rwkv7":
                rwkv7_step_online(toks[t], st, w, sp, ads, mode="xi", need_grad=False)
            else:
                mamba2_step_online(toks[t], st, w, sp, ads, mode="xi", need_grad=False)
        t0 = time.perf_counter()
        for idx in range(n_eval):
            t = n_warmup + idx
            ng = (idx == n_eval - 1)
            if sp["family"] == "rwkv7":
                lg, ps, pp, _, bz, _ = rwkv7_step_online(toks[t], st, w, sp, ads, mode="xi", need_grad=ng)
                if ng:
                    F.cross_entropy(lg.unsqueeze(0), torch.tensor([toks[t + 1]])).backward()
                    for l in range(L):
                        _ = ads[l].state.compute_grad(ps[l].grad) + torch.einsum("hp,hr->hpr", pp[l].grad, bz[l])
            else:
                lg, pr, _ = mamba2_step_online(toks[t], st, w, sp, ads, mode="xi", need_grad=ng)
                if ng:
                    F.cross_entropy(lg.unsqueeze(0), torch.tensor([toks[t + 1]])).backward()
                    for l in range(L):
                        _ = ads[l].state.compute_grad(pr[l].grad)
        dt_sp = (time.perf_counter() - t0) * 1000.0 / float(n_eval)

        # 3) Dense online Xi_t (forward + 1-step backward + AVX2 Xi update + compute_grad EVERY token)
        n_dense = 10
        st = init_states(model_name, dtype=torch.float32)
        for ad in ads:
            ad.reset_state(1)
        for t in range(2):
            if sp["family"] == "rwkv7":
                lg, ps, pp, _, bz, _ = rwkv7_step_online(toks[t], st, w, sp, ads, mode="xi", need_grad=True)
                F.cross_entropy(lg.unsqueeze(0), torch.tensor([toks[t + 1]])).backward()
                for l in range(L):
                    _ = ads[l].state.compute_grad(ps[l].grad) + torch.einsum("hp,hr->hpr", pp[l].grad, bz[l])
            else:
                lg, pr, _ = mamba2_step_online(toks[t], st, w, sp, ads, mode="xi", need_grad=True)
                F.cross_entropy(lg.unsqueeze(0), torch.tensor([toks[t + 1]])).backward()
                for l in range(L):
                    _ = ads[l].state.compute_grad(pr[l].grad)
        t0 = time.perf_counter()
        for t in range(2, 2 + n_dense):
            if sp["family"] == "rwkv7":
                lg, ps, pp, _, bz, _ = rwkv7_step_online(toks[t], st, w, sp, ads, mode="xi", need_grad=True)
                F.cross_entropy(lg.unsqueeze(0), torch.tensor([toks[t + 1]])).backward()
                for l in range(L):
                    _ = ads[l].state.compute_grad(ps[l].grad) + torch.einsum("hp,hr->hpr", pp[l].grad, bz[l])
            else:
                lg, pr, _ = mamba2_step_online(toks[t], st, w, sp, ads, mode="xi", need_grad=True)
                F.cross_entropy(lg.unsqueeze(0), torch.tensor([toks[t + 1]])).backward()
                for l in range(L):
                    _ = ads[l].state.compute_grad(pr[l].grad)
        dt_on = (time.perf_counter() - t0) * 1000.0 / float(n_dense)

        speed[f"threads_{nt}"] = {
            "frozen_ms_per_tok": round(dt_inf, 4),
            "frozen_tok_per_s": round(1000.0 / dt_inf, 4),
            "online_xi_sparse_ms_per_tok": round(dt_sp, 4),
            "online_xi_sparse_tok_per_s": round(1000.0 / dt_sp, 4),
            "online_xi_dense_ms_per_tok": round(dt_on, 4),
            "online_xi_dense_tok_per_s": round(1000.0 / dt_on, 4),
            "sparse_over_frozen_ratio": round(dt_sp / dt_inf, 4),
            "dense_over_frozen_ratio": round(dt_on / dt_inf, 4),
        }
        del ads, st
        gc.collect()

    torch.set_num_threads(4)
    return speed


# =============================================================================
# Model Runner (One 1B+ Model Loaded at a Time, Strict GC Between Models)
# =============================================================================

def run_full_model_suite(model_name: str, sanity_only: bool = False) -> Dict[str, Any]:
    t_m0 = time.perf_counter()
    torch.set_num_threads(4)
    print(f"\n================ {model_name.upper()} ================", flush=True)
    print(f"RAM before {model_name}: {get_system_ram_gb()}", flush=True)

    tok = load_tokenizer(model_name)

    # Step 1: Exact fp64 top-layer verification BEFORE loading full fp32 weights (keeps RAM < 4 GB!)
    fp64_res: Dict[str, Any] = {}
    if not sanity_only:
        fp64_cache = CACHE_DIR / f"fp64_{model_name}.json"
        if fp64_cache.exists():
            with open(fp64_cache, "r", encoding="utf-8") as f:
                fp64_res = json.load(f)
            print(f"  [FP64 cached] {model_name}: {fp64_res}", flush=True)
        else:
            print(f"  [FP64] Running exact streamed layer-by-layer fp64 top-layer check (T=24)...", flush=True)
            t0 = time.perf_counter()
            fp64_main = run_fp64_top_layer_exact_check(model_name, seed=51001, T=24, rank=8, include_D_skip=False)
            fp64_res = {"default": fp64_main}
            if MODEL_SPECS[model_name]["family"] == "mamba2":
                fp64_dskip = run_fp64_top_layer_exact_check(model_name, seed=51001, T=24, rank=8, include_D_skip=True)
                fp64_res["with_D_skip"] = fp64_dskip
            fp64_res["wall_s"] = round(time.perf_counter() - t0, 2)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with open(fp64_cache, "w", encoding="utf-8") as f:
                json.dump(fp64_res, f, indent=2)
            rel_show = fp64_main["rel_err_exact_wkv7_no_ffn_shift"] or fp64_main["rel_err_end_to_end"]
            print(
                f"  [FP64 DONE in {fp64_res['wall_s']}s] top_layer={fp64_main['top_layer']} "
                f"rel_err={rel_show:.3e} cos={fp64_main['cos_xi_top']:.12f}",
                flush=True,
            )

    # Step 2: Load full fp32 weights once for this model
    print(f"  [LOAD] Loading {model_name} fp32 weights...", flush=True)
    t_ld = time.perf_counter()
    w = load_weights_fp32_inplace(model_name)
    print(f"  [LOAD] Done in {time.perf_counter() - t_ld:.1f}s | RAM now: {get_system_ram_gb()}", flush=True)

    # Step 3: Sanity check
    sanity_cache = CACHE_DIR / f"sanity_{model_name}.json"
    if sanity_cache.exists():
        with open(sanity_cache, "r", encoding="utf-8") as f:
            sanity = json.load(f)
    else:
        sanity = run_sanity_check(model_name, w, tok)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(sanity_cache, "w", encoding="utf-8") as f:
            json.dump(sanity, f, indent=2)
    print(
        f"  [SANITY] top1={sanity['top3_next_token'][0]} | "
        f"WT2_128 NLL={sanity['wikitext2_128tok_frozen_nll']} PPL={sanity['wikitext2_128tok_frozen_ppl']} | "
        f"sha={sanity['checkpoint_sha256'][:12]}",
        flush=True,
    )
    print(f"           completion: {sanity['greedy_completion']!r}", flush=True)

    if sanity_only:
        ckpt_eq = verify_checkpoint_equivalence(model_name, w, tok)
        print(f"  [CKPT_EQ] max_rel_err={ckpt_eq['max_layer_rel_err_ckpt_vs_unckpt']:.3e}", flush=True)
        del w
        gc.collect()
        return {"sanity": sanity, "ckpt_equivalence": ckpt_eq}

    # Step 4: Verify checkpointing equivalence (T=16)
    ckpt_eq = verify_checkpoint_equivalence(model_name, w, tok)
    print(f"  [CKPT_EQ] T=16 chunked vs unchunked max_rel_err={ckpt_eq['max_layer_rel_err_ckpt_vs_unckpt']:.3e}", flush=True)

    # Step 5: All-layer fp32 AVX2 exactness + cosine alignment (prose T=64 & induction span=64, n=3 seeds)
    prose_runs = []
    for s in HELD_OUT_SEEDS:
        r = run_one_alignment_seed(model_name, "prose", s, w, tok, include_D_skip=False, prose_T=64)
        prose_runs.append(r)
        top = r["layers"][-1]
        re_show = top.get("rel_err_xi_exact_wkv7_no_ffn_shift", top["rel_err_xi"])
        print(
            f"  [PROSE s={s} T={r['T']}] top_rel={re_show:.3e} | "
            f"mean_cos Xi={np.mean([x['cos_xi'] for x in r['layers']]):+.4f} vs d0={np.mean([x['cos_d0'] for x in r['layers']]):+.4f} | "
            f"{r['wall_s']}s",
            flush=True,
        )

    prose_dskip_runs = []
    if MODEL_SPECS[model_name]["family"] == "mamba2":
        r_ds = run_one_alignment_seed(model_name, "prose", 51001, w, tok, include_D_skip=True, prose_T=64)
        prose_dskip_runs.append(r_ds)
        print(
            f"  [PROSE+D_skip s=51001 T={r_ds['T']}] top_rel={r_ds['layers'][-1]['rel_err_xi']:.3e} | {r_ds['wall_s']}s",
            flush=True,
        )

    ind_runs = []
    for s in HELD_OUT_SEEDS:
        r = run_one_alignment_seed(model_name, "induction", s, w, tok, include_D_skip=False, prose_T=64)
        ind_runs.append(r)
        top = r["layers"][-1]
        re_show = top.get("rel_err_xi_exact_wkv7_no_ffn_shift", top["rel_err_xi"])
        best_l = max(r["layers"], key=lambda x: x["norm_bptt"])
        print(
            f"  [INDUCT s={s} T={r['T']}] top_rel={re_show:.3e} | "
            f"mean_cos Xi={np.mean([x['cos_xi'] for x in r['layers']]):+.4f} vs d0={np.mean([x['cos_d0'] for x in r['layers']]):+.4f} | "
            f"peak_L{best_l['layer']}(norm={best_l['norm_bptt']:.2f}): Xi={best_l['cos_xi']:+.4f} vs d0={best_l['cos_d0']:+.4f} | {r['wall_s']}s",
            flush=True,
        )

    # Step 6: Live-measured uncheckpointed autograd RAM
    ram_cache = CACHE_DIR / f"ram_{model_name}.json"
    if ram_cache.exists():
        with open(ram_cache, "r", encoding="utf-8") as f:
            ram_res = json.load(f)
    else:
        ram_res = measure_live_ram(model_name, w, tok, rank=8)
        with open(ram_cache, "w", encoding="utf-8") as f:
            json.dump(ram_res, f, indent=2)
    rm = ram_res["ram_measured"]
    rext = ram_res["ram_extrapolated"]
    w64_str = f"{rm['tbptt_w64']['total_adapt_mib_fp32']:.2f}" if "tbptt_w64" in rm else f"est({rext['bptt_w64_total_mib_fp32']:.2f})"
    print(
        f"  [RAM] Xi_O1={rm['online_xi_O1']['total_adapt_mib_fp32']:.2f} MiB "
        f"(trace={rm['online_xi_O1']['xi_trace_mib_fp32']:.2f} MiB) vs "
        f"w4={rm['tbptt_w4']['total_adapt_mib_fp32']:.2f} | w16={rm['tbptt_w16']['total_adapt_mib_fp32']:.2f} | "
        f"w32={rm['tbptt_w32']['total_adapt_mib_fp32']:.2f} | w64={w64_str} MiB | "
        f"slope={rext['bptt_slope_mib_per_tok_fp32']:.2f} MiB/tok -> T4096={rext['bptt_T4096_est_gib_fp32']:.2f} GiB",
        flush=True,
    )

    # Step 7: Live single-stream CPU speed check (8 threads & 4 threads)
    speed_cache = CACHE_DIR / f"speed_{model_name}.json"
    if speed_cache.exists():
        with open(speed_cache, "r", encoding="utf-8") as f:
            speed_res = json.load(f)
    else:
        speed_res = measure_cpu_speed(model_name, w, tok, rank=8)
        with open(speed_cache, "w", encoding="utf-8") as f:
            json.dump(speed_res, f, indent=2)
    sp8 = speed_res["threads_8"]
    print(
        f"  [SPEED 8-thr] frozen={sp8['frozen_ms_per_tok']:.2f}ms/t ({sp8['frozen_tok_per_s']:.2f} tok/s) | "
        f"sparse={sp8['online_xi_sparse_ms_per_tok']:.2f}ms/t ({sp8['online_xi_sparse_tok_per_s']:.2f} tok/s) | "
        f"dense={sp8['online_xi_dense_ms_per_tok']:.2f}ms/t ({sp8['online_xi_dense_tok_per_s']:.2f} tok/s)",
        flush=True,
    )

    # Free weights completely before moving to next 1B+ model
    del w
    gc.collect()
    print(f"  [DONE {model_name} in {time.perf_counter() - t_m0:.1f}s] RAM after gc: {get_system_ram_gb()}", flush=True)

    alignment_block: Dict[str, Any] = {
        "fp64_exact_check": fp64_res,
        "checkpoint_equivalence_check": ckpt_eq,
        "fp32_prose_T64": aggregate_alignment_runs(model_name, prose_runs),
        "fp32_induction_span64": aggregate_alignment_runs(model_name, ind_runs),
    }
    if prose_dskip_runs:
        alignment_block["fp32_prose_T64_with_D_skip"] = aggregate_alignment_runs(model_name, prose_dskip_runs)

    out_model = {
        "sanity": sanity,
        "alignment": alignment_block,
        "ram": ram_res,
        "cpu_speed": speed_res,
        "model_wall_seconds": round(time.perf_counter() - t_m0, 2),
    }
    with open(CACHE_DIR / f"model_summary_{model_name}.json", "w", encoding="utf-8") as f:
        json.dump(out_model, f, indent=2)
    return out_model


def check_no_nans_infs_recursive(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise RuntimeError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_no_nans_infs_recursive(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_no_nans_infs_recursive(v, f"{path}[{i}]")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanity-only", action="store_true", help="Only run sanity + T=16 checkpointing equivalence check")
    parser.add_argument("--aggregate-only", action="store_true", help="Aggregate per-model cached summaries into results/v7_scale_1b_check.json")
    parser.add_argument("--models", nargs="+", default=["rwkv7_1.5b", "mamba2_1.3b"], choices=["rwkv7_1.5b", "mamba2_1.3b"])
    args = parser.parse_args()

    t_start = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("=== 1B+ Scaling Suite: Verifying SHA-256 Frozen src/rightlora/ Lock ===", flush=True)
    proto_ver = verify_protocol_sha256()
    print(
        f"Protocol {proto_ver['protocol_id']}: {proto_ver['n_verified']}/6 SHA-256 verified, "
        f"C++ AVX2={proto_ver['cpp_avx2_available']} | RAM={get_system_ram_gb()}",
        flush=True,
    )

    results_by_model: Dict[str, Any] = {}
    if args.aggregate_only:
        for mn in args.models:
            p = CACHE_DIR / f"model_summary_{mn}.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing cached model summary: {p}")
            with open(p, "r", encoding="utf-8") as f:
                results_by_model[mn] = json.load(f)
    else:
        for mn in args.models:
            results_by_model[mn] = run_full_model_suite(mn, sanity_only=args.sanity_only)

    if args.sanity_only:
        print("\n=== SANITY-ONLY PROBE COMPLETE ===", flush=True)
        return

    if not args.aggregate_only and len(args.models) < 2:
        print(f"\n=== Single-model run ({args.models[0]}) cached cleanly; run --aggregate-only after all models complete. ===", flush=True)
        return

    # Final re-verification of frozen SHA-256 lock after full run
    proto_ver_post = verify_protocol_sha256()
    total_wall = round(sum(m.get("model_wall_seconds", 0.0) for m in results_by_model.values()), 2)
    final_payload = {
        "suite": "V7-Scale-1B",
        "title": "Real 1B+ Pretrained HuggingFace Right-Action LLMs (Mamba-2-1.3B & RWKV-7-1.5B) Scaling Verification on CPU",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": total_wall if args.aggregate_only else round(time.perf_counter() - t_start, 2),
        "protocol_verification": proto_ver_post,
        "held_out_test_seeds": HELD_OUT_SEEDS,
        "config": {
            "rank": 8,
            "alpha": 8.0,
            "init_A_std": 0.02,
            "prose_T": 64,
            "induction_span": 64,
            "omp_num_threads_main": 4,
            "cpu_speed_threads": [8, 4],
            "bptt_reference_checkpoint_chunk": 16,
            "live_ram_measurement": "uncheckpointed torch.autograd.graph.saved_tensors_hooks",
        },
        "models": results_by_model,
        "zero_nans_infs_verified": True,
    }
    check_no_nans_infs_recursive(final_payload)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)
    print(f"\n=== 1B+ SCALING SUITE COMPLETE in {final_payload['total_wall_seconds']:.1f}s -> {RESULTS_PATH} ===", flush=True)


if __name__ == "__main__":
    main()

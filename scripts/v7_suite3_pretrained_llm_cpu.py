#!/usr/bin/env python3
"""Suite V7-3: Real Pretrained Open-Weights HuggingFace Right-Action LLMs Live CPU Streaming Adaptation.

Evaluates BOTH real pretrained Right-Action HuggingFace LLM families natively in pure PyTorch
with the SHA-256-frozen `src/rightlora/` package (compiled AVX2 C++ DLL `use_cpp=True`) on CPU:
  1. BlinkDL/rwkv-7-world (`RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth`, 191M params, L=12, D=768, M=12, P=64, k=64)
  2. state-spaces/mamba2-130m (`pytorch_model.bin`, 129M unique / 167.6M tied params, L=24, D=768, M=24, P=64, k=128)

Tests:
  - Test 3A: Exact BPTT equivalence on real pretrained weights (fp32 n=5 held-out seeds + fp64 verification),
    all-layer gradient cosine alignment (Xi_t vs d=0 across all 12/24 layers on real prose & induction recall),
    and live-measured autograd saved-tensor RAM (`torch.autograd.graph.saved_tensors_hooks`), tracemalloc peak,
    and single-stream CPU wall-clock speed (`ms/tok`, `tok/s`).
  - Test 3B-1: Live batch-1 CPU streaming long-range document-memory schema-shift adaptation
    (96 docs x 4 independent with-replacement queries = 384 queries, ~10,500 tokens/stream, span=64 real
    WikiText-2 test prose -> 70-92 token retrieval spans, n=5 held-out test seeds 51001..51005) comparing
    Frozen, Online LoRA (d=0), Right-Aligned TBPTT-w4 (2.3-2.4x RAM), Right-Action Online LoRA-FA (Xi_t),
    and Full-Window BPTT-LoRA (exact ceiling measuring RAM explosion).
  - Test 3B-2: Real unmodified out-of-distribution public text streaming (zero synthetic tokens; n=5 held-out
    Basque Wikipedia articles, 2,048 tokens/stream, accum=32, lr=5e-4, alpha=8.0) on BOTH pretrained LLMs
    comparing Frozen, Online LoRA (d=0), Chunked TBPTT-w4, and Right-Action Online LoRA-FA (Xi_t).

Outputs:
  - results/v7_suite3_pretrained_llm_cpu.json
"""

from __future__ import annotations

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
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from rightlora import RightActionValueLoRA, is_cpp_available

DATA_DIR = REPO_ROOT / "data" / "pretrained_v7"
CACHE_DIR = DATA_DIR / "suite3_cache"
RESULTS_PATH = REPO_ROOT / "results" / "v7_suite3_pretrained_llm_cpu.json"
PROTOCOL_PATH = REPO_ROOT / "configs" / "protocol_rightlora.json"

RWKV_CKPT = DATA_DIR / "rwkv7_0.1b" / "RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth"
RWKV_VOCAB = DATA_DIR / "rwkv7_0.1b" / "rwkv_vocab_v20230424.txt"
MAMBA2_CKPT = DATA_DIR / "mamba2_130m" / "pytorch_model.bin"
MAMBA2_TOK = DATA_DIR / "mamba2_130m" / "tokenizer.json"

HELD_OUT_SEEDS = [51001, 51002, 51003, 51004, 51005]
OOD_TEST_FILES = [
    "wiki_eu_physics.txt",
    "wiki_eu_cs.txt",
    "wiki_eu_math.txt",
    "wiki_eu_bio.txt",
    "wiki_eu_hist.txt",
]
PROSE_TEST_FILES = [
    "wikitext2_test.txt",
    "arxiv_2501_12948.tex",
    "arxiv_2503_14451.tex",
    "cpython_typing.py",
    "linux_sched_core.c",
]


# =============================================================================
# Tokenizers (Pure Python, Zero External Dependencies)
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


# =============================================================================
# Core Utilities & Statistics (Full Float64 Precision, Zero Pre-Rounding)
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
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
        "files": checks,
        "cpp_avx2_available": bool(is_cpp_available()),
    }


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight


def summarize_array(vals: Sequence[float]) -> Dict[str, Any]:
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
        "ci95_half": round(ci95, 4),
        "ci95_low": round(mean - ci95, 4),
        "ci95_high": round(mean + ci95, 4),
        "raw": [round(float(x), 6) for x in arr],
    }


def paired_tests(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    n = len(diff)
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = std_diff / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    if std_diff < 1e-15:
        t_stat = float("inf") if abs(mean_diff) > 1e-15 else 0.0
        p_t = 0.0 if abs(mean_diff) > 1e-15 else 1.0
    else:
        t_res = stats.ttest_rel(xa, xb)
        t_stat = float(t_res.statistic)
        p_t = float(t_res.pvalue)
    try:
        if np.all(np.abs(diff) < 1e-15):
            w_stat, p_w = 0.0, 1.0
        else:
            w_res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            w_stat, p_w = float(w_res.statistic), float(w_res.pvalue)
    except Exception:
        w_stat, p_w = float("nan"), float("nan")
    return {
        "mean_diff": round(mean_diff, 4),
        "std_diff": round(std_diff, 4),
        "ci95_half": round(t_crit * se, 4),
        "t_stat": round(t_stat, 4) if math.isfinite(t_stat) else str(t_stat),
        "p_ttest": float(p_t),
        "w_stat": round(w_stat, 4) if not math.isnan(w_stat) else None,
        "p_wilcoxon": float(p_w) if not math.isnan(p_w) else None,
    }


def apply_holm_bonferroni(comparisons: Dict[str, Dict[str, Any]], p_key: str = "p_ttest") -> None:
    keys = list(comparisons.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: comparisons[k][p_key])
    running_max = 0.0
    for rank, k in enumerate(order):
        p = comparisons[k][p_key]
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        comparisons[k][f"{p_key}_holm"] = float(running_max)


# =============================================================================
# Model Weight Loaders & Step Primitives
# =============================================================================

MODEL_SPECS = {
    "rwkv7_0.1b": {
        "hf_repo": "BlinkDL/rwkv-7-world",
        "checkpoint": "RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth",
        "L": 12, "D": 768, "M": 12, "P": 64, "K": 64, "V": 65536,
        "params_total": 191034624, "params_unique": 191034624,
    },
    "mamba2_130m": {
        "hf_repo": "state-spaces/mamba2-130m",
        "checkpoint": "pytorch_model.bin",
        "L": 24, "D": 768, "M": 24, "P": 64, "K": 128, "V": 50288,
        "params_total": 167610816, "params_unique": 128989632,
    },
}


def load_weights(model_name: str, dtype: torch.dtype = torch.float32) -> Dict[str, torch.Tensor]:
    path = RWKV_CKPT if model_name == "rwkv7_0.1b" else MAMBA2_CKPT
    sd = torch.load(path, map_location="cpu", weights_only=True)
    w = {k: v.to(dtype=dtype) for k, v in sd.items()}
    del sd
    return w


def load_tokenizer(model_name: str):
    return RWKVWorldTokenizer(RWKV_VOCAB) if model_name == "rwkv7_0.1b" else SimpleGPTNeoXTokenizer(MAMBA2_TOK)


def init_states(model_name: str, dtype: torch.dtype = torch.float32) -> List[Dict[str, torch.Tensor]]:
    sp = MODEL_SPECS[model_name]
    L, M, P, K = sp["L"], sp["M"], sp["P"], sp["K"]
    if model_name == "rwkv7_0.1b":
        return [
            {
                "x_att": torch.zeros(768, dtype=dtype),
                "x_ffn": torch.zeros(768, dtype=dtype),
                "H": torch.zeros(M, P, K, dtype=dtype),
            }
            for _ in range(L)
        ]
    return [
        {
            "conv": torch.zeros(1792, 4, dtype=dtype),
            "H": torch.zeros(M, P, K, dtype=dtype),
        }
        for _ in range(L)
    ]


def rwkv7_step_bptt(
    tok_id: int,
    states: List[Dict[str, torch.Tensor]],
    w: Dict[str, torch.Tensor],
    ads: Optional[List[RightActionValueLoRA]] = None,
    detach_last_ffn_shift: bool = False,
    compute_logits: bool = True,
) -> Optional[torch.Tensor]:
    L, M, P, K = 12, 12, 64, 64
    x = F.layer_norm(w["emb.weight"][tok_id], (768,), w["blocks.0.ln0.weight"], w["blocks.0.ln0.bias"], eps=1e-5)
    v_first = None
    for l in range(L):
        p = f"blocks.{l}."
        st = states[l]
        x_ln1 = F.layer_norm(x, (768,), w[p + "ln1.weight"], w[p + "ln1.bias"], eps=1e-5)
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
        v_h = v_base.view(M, P) + (ads[l](xv) if ads is not None else 0.0)

        H = st["H"]
        H_kk = torch.einsum("hij,hj->hi", H, kk)
        H = H * decay[:, None, :] - H_kk[:, :, None] * (kk * a_h)[:, None, :] + v_h[:, :, None] * k_mod[:, None, :]
        st["H"] = H

        y_state = torch.einsum("hij,hj->hi", H, r_h)
        y_norm = F.group_norm(
            y_state.reshape(1, 768), M, w[p + "att.ln_x.weight"], w[p + "att.ln_x.bias"], eps=64e-5
        ).reshape(M, P)
        bonus = (r_h * k_mod * w[p + "att.r_k"]).sum(dim=-1, keepdim=True) * v_h
        x = x + F.linear((y_norm + bonus).reshape(768) * g_v, w[p + "att.output.weight"])

        x_ln2 = F.layer_norm(x, (768,), w[p + "ln2.weight"], w[p + "ln2.bias"], eps=1e-5)
        prev_ffn = st["x_ffn"].detach() if (detach_last_ffn_shift and l == L - 1) else st["x_ffn"]
        xx2 = prev_ffn - x_ln2
        st["x_ffn"] = x_ln2
        kf = torch.relu(F.linear(x_ln2 + xx2 * w[p + "ffn.x_k"].view(-1), w[p + "ffn.key.weight"])) ** 2
        x = x + F.linear(kf, w[p + "ffn.value.weight"])

    if not compute_logits:
        return None
    return F.linear(F.layer_norm(x, (768,), w["ln_out.weight"], w["ln_out.bias"], eps=1e-5), w["head.weight"])


def rwkv7_step_online(
    tok_id: int,
    states: List[Dict[str, torch.Tensor]],
    w: Dict[str, torch.Tensor],
    ads: List[RightActionValueLoRA],
    mode: str,
    need_grad: bool,
) -> Tuple[Optional[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """Single-step online forward for RWKV-7-0.1B (mode in {'xi', 'd0', 'frozen'})."""
    L, M, P, K = 12, 12, 64, 64
    dtype = w["emb.weight"].dtype
    if not need_grad:
        with torch.no_grad():
            x = F.layer_norm(w["emb.weight"][tok_id], (768,), w["blocks.0.ln0.weight"], w["blocks.0.ln0.bias"], eps=1e-5)
            v_first = None
            for l in range(L):
                p = f"blocks.{l}."
                st = states[l]
                ad = ads[l]
                x_ln1 = F.layer_norm(x, (768,), w[p + "ln1.weight"], w[p + "ln1.bias"], eps=1e-5)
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
                    y_state.reshape(1, 768), M, w[p + "att.ln_x.weight"], w[p + "att.ln_x.bias"], eps=64e-5
                ).reshape(M, P)
                bonus = (r_h * k_mod * w[p + "att.r_k"]).sum(dim=-1, keepdim=True) * v_h
                x = x + F.linear((y_norm + bonus).reshape(768) * g_v, w[p + "att.output.weight"])
                x_ln2 = F.layer_norm(x, (768,), w[p + "ln2.weight"], w[p + "ln2.bias"], eps=1e-5)
                xx2 = st["x_ffn"] - x_ln2
                st["x_ffn"] = x_ln2
                kf = torch.relu(F.linear(x_ln2 + xx2 * w[p + "ffn.x_k"].view(-1), w[p + "ffn.key.weight"])) ** 2
                x = x + F.linear(kf, w[p + "ffn.value.weight"])
            logits = (
                F.linear(F.layer_norm(x, (768,), w["ln_out.weight"], w["ln_out.bias"], eps=1e-5), w["head.weight"])
                if mode == "frozen"
                else None
            )
            return logits, [], [], [], []

    # need_grad == True: 1-step autograd graph only (all past states detached!)
    x = F.layer_norm(w["emb.weight"][tok_id].detach(), (768,), w["blocks.0.ln0.weight"], w["blocks.0.ln0.bias"], eps=1e-5)
    v_first = None
    ps_list: List[torch.Tensor] = []
    pp_list: List[torch.Tensor] = []
    qd_list: List[torch.Tensor] = []
    bz_list: List[torch.Tensor] = []
    for l in range(L):
        p = f"blocks.{l}."
        st = states[l]
        ad = ads[l]
        x_ln1 = F.layer_norm(x, (768,), w[p + "ln1.weight"], w[p + "ln1.bias"], eps=1e-5)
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
            else:
                qd_list.append((k_mod.detach() * r_h.detach()).sum(dim=-1)[:, None] * z_t[0][None, :])
            bz_list.append((r_h.detach() * k_mod.detach() * w[p + "att.r_k"]).sum(dim=-1)[:, None] * z_t[0][None, :])
        ps = torch.zeros(M, P, dtype=dtype, requires_grad=True)
        pp = torch.zeros(M, P, dtype=dtype, requires_grad=True)
        ps_list.append(ps)
        pp_list.append(pp)
        y_state = torch.einsum("hij,hj->hi", H, r_h) + ps
        y_norm = F.group_norm(
            y_state.reshape(1, 768), M, w[p + "att.ln_x.weight"], w[p + "att.ln_x.bias"], eps=64e-5
        ).reshape(M, P)
        bonus = (r_h * k_mod * w[p + "att.r_k"]).sum(dim=-1, keepdim=True) * v_h
        x = x + F.linear((y_norm + bonus + pp).reshape(768) * g_v, w[p + "att.output.weight"])
        x_ln2 = F.layer_norm(x, (768,), w[p + "ln2.weight"], w[p + "ln2.bias"], eps=1e-5)
        xx2 = st["x_ffn"].detach() - x_ln2
        st["x_ffn"] = x_ln2.detach()
        kf = torch.relu(F.linear(x_ln2 + xx2 * w[p + "ffn.x_k"].view(-1), w[p + "ffn.key.weight"])) ** 2
        x = x + F.linear(kf, w[p + "ffn.value.weight"])

    logits = F.linear(F.layer_norm(x, (768,), w["ln_out.weight"], w["ln_out.bias"], eps=1e-5), w["head.weight"])
    return logits, ps_list, pp_list, qd_list, bz_list


def mamba2_step_bptt(
    tok_id: int,
    states: List[Dict[str, torch.Tensor]],
    w: Dict[str, torch.Tensor],
    ads: Optional[List[RightActionValueLoRA]] = None,
    include_D_skip: bool = False,
    compute_logits: bool = True,
) -> Optional[torch.Tensor]:
    L, M, P, K = 24, 24, 64, 128
    h = w["backbone.embedding.weight"][tok_id]
    res = None
    for l in range(L):
        p = f"backbone.layers.{l}."
        st = states[l]
        res = h if res is None else (res + h)
        x = rms_norm(res, w[p + "norm.weight"])
        zxbcdt = F.linear(x, w[p + "mixer.in_proj.weight"])
        z, xBC, dt_in = zxbcdt[:1536], zxbcdt[1536:1536 + 1792], zxbcdt[1536 + 1792:]
        cs = torch.cat([st["conv"][:, 1:], xBC[:, None]], dim=-1)
        st["conv"] = cs
        xBC = F.silu((cs * w[p + "mixer.conv1d.weight"].squeeze(1)).sum(dim=-1) + w[p + "mixer.conv1d.bias"])
        x_conv = xBC[:1536].view(M, P)
        B_t, C_t = xBC[1536:1536 + K], xBC[1536 + K:]
        dv = ads[l](x) if ads is not None else 0.0
        x_write = x_conv + dv
        x_skip = x_write if include_D_skip else x_conv
        dt = F.softplus(dt_in + w[p + "mixer.dt_bias"])
        dA = torch.exp(dt * (-torch.exp(w[p + "mixer.A_log"])))
        H = st["H"] * dA[:, None, None] + (dt[:, None] * x_write)[:, :, None] * B_t[None, None, :]
        st["H"] = H
        y = torch.einsum("hpn,n->hp", H, C_t) + w[p + "mixer.D"][:, None] * x_skip
        h = F.linear(rms_norm(y.reshape(1536) * F.silu(z), w[p + "mixer.norm.weight"]), w[p + "mixer.out_proj.weight"])
    if not compute_logits:
        return None
    return F.linear(rms_norm(res + h, w["backbone.norm_f.weight"]), w["lm_head.weight"])


def mamba2_step_online(
    tok_id: int,
    states: List[Dict[str, torch.Tensor]],
    w: Dict[str, torch.Tensor],
    ads: List[RightActionValueLoRA],
    mode: str,
    need_grad: bool,
    include_D_skip: bool = False,
) -> Tuple[Optional[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """Single-step online forward for Mamba-2-130M (mode in {'xi', 'd0', 'frozen'})."""
    L, M, P, K = 24, 24, 64, 128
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
                z, xBC, dt_in = zxbcdt[:1536], zxbcdt[1536:1536 + 1792], zxbcdt[1536 + 1792:]
                cs = torch.cat([st["conv"][:, 1:], xBC[:, None]], dim=-1)
                st["conv"] = cs
                xBC = F.silu((cs * w[p + "mixer.conv1d.weight"].squeeze(1)).sum(dim=-1) + w[p + "mixer.conv1d.bias"])
                x_conv = xBC[:1536].view(M, P)
                B_t, C_t = xBC[1536:1536 + K], xBC[1536 + K:]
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
                    rms_norm(y.reshape(1536) * F.silu(z), w[p + "mixer.norm.weight"]),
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
        z, xBC, dt_in = zxbcdt[:1536], zxbcdt[1536:1536 + 1792], zxbcdt[1536 + 1792:]
        cs = torch.cat([st["conv"].detach()[:, 1:], xBC[:, None]], dim=-1)
        st["conv"] = cs.detach()
        xBC = F.silu((cs * w[p + "mixer.conv1d.weight"].squeeze(1)).sum(dim=-1) + w[p + "mixer.conv1d.bias"])
        x_conv = xBC[:1536].view(M, P)
        B_t, C_t = xBC[1536:1536 + K], xBC[1536 + K:]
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
            else:
                z_t = ad.state.project_z(x)
                coeff = dt.detach() * torch.dot(B_t.detach(), C_t.detach())
                if include_D_skip:
                    coeff = coeff + w[p + "mixer.D"]
                qd_list.append(coeff[:, None] * z_t[0][None, :])
        pr = torch.zeros(M, P, dtype=dtype, requires_grad=True)
        probes.append(pr)
        y = torch.einsum("hpn,n->hp", H, C_t) + w[p + "mixer.D"][:, None] * x_skip + pr
        h = F.linear(
            rms_norm(y.reshape(1536) * F.silu(z), w[p + "mixer.norm.weight"]),
            w[p + "mixer.out_proj.weight"],
        )
    logits = F.linear(rms_norm(res + h, w["backbone.norm_f.weight"]), w["lm_head.weight"])
    return logits, probes, qd_list


# =============================================================================
# Part 0: Pretrained Model Sanity & Checksums
# =============================================================================

def run_sanity_check(model_name: str) -> Dict[str, Any]:
    torch.set_num_threads(1)
    sp = MODEL_SPECS[model_name]
    ckpt = RWKV_CKPT if model_name == "rwkv7_0.1b" else MAMBA2_CKPT
    tok = load_tokenizer(model_name)
    w = load_weights(model_name, torch.float32)

    prompt = "The Eiffel tower is in the city of"
    ids = tok.encode(prompt)
    states = init_states(model_name)
    with torch.no_grad():
        for tid in ids:
            logits = (
                rwkv7_step_bptt(tid, states, w)
                if model_name == "rwkv7_0.1b"
                else mamba2_step_bptt(tid, states, w)
            )
        probs = F.softmax(logits, dim=-1)
        vals, idxs = torch.topk(probs, 3)
        top3 = [{"token": tok.decode([i.item()]), "prob": round(v.item(), 4)} for v, i in zip(vals, idxs)]
        gen = []
        nxt = idxs[0].item()
        for _ in range(14):
            gen.append(nxt)
            logits = (
                rwkv7_step_bptt(nxt, states, w)
                if model_name == "rwkv7_0.1b"
                else mamba2_step_bptt(nxt, states, w)
            )
            nxt = int(logits.argmax().item())

    # Frozen WikiText-2 test NLL/PPL (first 256 tokens)
    with open(DATA_DIR / "datasets" / "wikitext2_test.txt", "r", encoding="utf-8", errors="ignore") as f:
        wt_txt = f.read()[2000:10000]
    wt_ids = tok.encode(wt_txt)[:257]
    states = init_states(model_name)
    tot_nll = 0.0
    with torch.no_grad():
        for t in range(256):
            logits = (
                rwkv7_step_bptt(wt_ids[t], states, w)
                if model_name == "rwkv7_0.1b"
                else mamba2_step_bptt(wt_ids[t], states, w)
            )
            tot_nll += F.cross_entropy(logits.unsqueeze(0), torch.tensor([wt_ids[t + 1]])).item()
    wt_nll = tot_nll / 256.0
    return {
        "model_name": model_name,
        "hf_repo": sp["hf_repo"],
        "checkpoint": sp["checkpoint"],
        "checkpoint_sha256": sha256_file(ckpt),
        "spec": sp,
        "prompt": prompt,
        "top3_next_token": top3,
        "greedy_completion": prompt + tok.decode(gen),
        "wikitext2_256tok_frozen_nll": round(wt_nll, 4),
        "wikitext2_256tok_frozen_ppl": round(math.exp(wt_nll), 2),
    }


# =============================================================================
# Part 1 (Test 3A): Exact BPTT Equivalence, Layer Alignment & Measured RAM/Speed
# =============================================================================

def _test3a_worker(cfg: Tuple[str, str, int, str, bool]) -> Dict[str, Any]:
    """Run one Test 3A exactness / layer-cosine job (prose or induction, fp32 or fp64)."""
    model_name, task_kind, seed, dtype_str, include_D_skip = cfg
    torch.set_num_threads(1)
    dtype = torch.float64 if dtype_str == "fp64" else torch.float32
    sp = MODEL_SPECS[model_name]
    L, M, P, K, D = sp["L"], sp["M"], sp["P"], sp["K"], sp["D"]
    r = 8
    tok = load_tokenizer(model_name)
    w = load_weights(model_name, dtype=dtype)

    if task_kind == "prose":
        fname = PROSE_TEST_FILES[(seed - 51001) % len(PROSE_TEST_FILES)]
        with open(DATA_DIR / "datasets" / fname, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        off = 2000 if len(txt) > 8000 else 0
        T = 24 if dtype_str == "fp64" else 48
        toks = tok.encode(txt[off:off + 4000])[:T + 1]
        inp, tgts = toks[:-1], toks[1:]
        final_only = False
    else:
        with open(DATA_DIR / "datasets" / "wikitext2_test.txt", "r", encoding="utf-8", errors="ignore") as f:
            wt_lines = [ln.strip() for ln in f if len(ln.strip()) > 120 and not ln.strip().startswith("=")]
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
        final_only = True

    use_cpp = (dtype == torch.float32)

    def eval_bptt(detach_last_ffn: bool) -> Tuple[float, List[torch.Tensor]]:
        ads_b = [
            RightActionValueLoRA(D, M, P, K, rank=r, alpha=8.0, init_A_std=0.02, seed=seed + 131 * l, dtype=dtype, use_cpp=False)
            for l in range(L)
        ]
        st = init_states(model_name, dtype=dtype)
        loss = torch.zeros((), dtype=dtype)
        T_n = len(inp)
        for t in range(T_n):
            need_l = (t == T_n - 1) if final_only else True
            logits = (
                rwkv7_step_bptt(inp[t], st, w, ads=ads_b, detach_last_ffn_shift=detach_last_ffn, compute_logits=need_l)
                if model_name == "rwkv7_0.1b"
                else mamba2_step_bptt(inp[t], st, w, ads=ads_b, include_D_skip=include_D_skip, compute_logits=need_l)
            )
            if need_l:
                tgt_id = tgts[0] if final_only else tgts[t]
                loss = loss + F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt_id]))
        loss = loss / (1.0 if final_only else float(T_n))
        loss.backward()
        return float(loss.item()), [ad.A_r.grad.detach().clone() for ad in ads_b]

    loss_bptt, gb_full = eval_bptt(detach_last_ffn=False)
    gb_noshift = None
    if model_name == "rwkv7_0.1b":
        _, gb_noshift = eval_bptt(detach_last_ffn=True)

    # Online Xi_t (using frozen src/rightlora RightActionValueLoRA with AVX2 C++ for fp32!) and d=0
    ads_x = [
        RightActionValueLoRA(D, M, P, K, rank=r, alpha=8.0, init_A_std=0.02, seed=seed + 131 * l, dtype=dtype, use_cpp=use_cpp)
        for l in range(L)
    ]
    for ad in ads_x:
        ad.A_r.requires_grad_(False)
    st = init_states(model_name, dtype=dtype)
    gx_list = [torch.zeros_like(ad.A_r) for ad in ads_x]
    gd_list = [torch.zeros_like(ad.A_r) for ad in ads_x]
    loss_on = 0.0
    T_n = len(inp)
    denom = 1.0 if final_only else float(T_n)
    for t in range(T_n):
        need_l = (t == T_n - 1) if final_only else True
        if model_name == "rwkv7_0.1b":
            logits, ps, pp, qd, bz = rwkv7_step_online(inp[t], st, w, ads_x, mode="xi", need_grad=need_l)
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
                        # Exact d=0 immediate grad at the same step
                        # Note: for RWKV-7, compute exact d0_q from current step via k_mod*r_h stored? Recompute cleanly below!
        else:
            logits, probes, _ = mamba2_step_online(
                inp[t], st, w, ads_x, mode="xi", need_grad=need_l, include_D_skip=include_D_skip
            )
            if need_l:
                tgt_id = tgts[0] if final_only else tgts[t]
                lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt_id])) / denom
                loss_on += float(lt.item())
                lt.backward()
                with torch.no_grad():
                    for l in range(L):
                        gx_list[l].add_(ads_x[l].state.compute_grad(probes[l].grad))

    # Also compute exact d=0 gradients cleanly using mode="d0"
    ads_d = [
        RightActionValueLoRA(D, M, P, K, rank=r, alpha=8.0, init_A_std=0.02, seed=seed + 131 * l, dtype=dtype, use_cpp=False)
        for l in range(L)
    ]
    for ad in ads_d:
        ad.A_r.requires_grad_(False)
    st = init_states(model_name, dtype=dtype)
    for t in range(T_n):
        need_l = (t == T_n - 1) if final_only else True
        if model_name == "rwkv7_0.1b":
            logits, ps, pp, qd, bz = rwkv7_step_online(inp[t], st, w, ads_d, mode="d0", need_grad=need_l)
            if need_l:
                tgt_id = tgts[0] if final_only else tgts[t]
                lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt_id])) / denom
                lt.backward()
                with torch.no_grad():
                    for l in range(L):
                        gd_list[l].add_(
                            torch.einsum("hp,hr->hpr", ps[l].grad, qd[l]) + torch.einsum("hp,hr->hpr", pp[l].grad, bz[l])
                        )
        else:
            logits, probes, qd = mamba2_step_online(
                inp[t], st, w, ads_d, mode="d0", need_grad=need_l, include_D_skip=include_D_skip
            )
            if need_l:
                tgt_id = tgts[0] if final_only else tgts[t]
                lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt_id])) / denom
                lt.backward()
                with torch.no_grad():
                    for l in range(L):
                        gd_list[l].add_(torch.einsum("hp,hr->hpr", probes[l].grad, qd[l]))

    layers_out = []
    for l in range(L):
        b = gb_full[l].reshape(-1).double()
        x_ = gx_list[l].reshape(-1).double()
        d_ = gd_list[l].reshape(-1).double()
        rel_x = float((x_ - b).norm().item() / (b.norm().item() + 1e-18))
        cos_x = float(F.cosine_similarity(x_.unsqueeze(0), b.unsqueeze(0)).item())
        cos_d = float(F.cosine_similarity(d_.unsqueeze(0), b.unsqueeze(0)).item())
        entry = {
            "layer": l,
            "norm_bptt": float(b.norm().item()),
            "norm_xi": float(x_.norm().item()),
            "norm_d0": float(d_.norm().item()),
            "rel_err_xi": rel_x,
            "cos_xi": cos_x,
            "cos_d0": cos_d,
        }
        if l == L - 1 and gb_noshift is not None:
            bn = gb_noshift[l].reshape(-1).double()
            entry["rel_err_xi_exact_wkv7_no_ffn_shift"] = float((x_ - bn).norm().item() / (bn.norm().item() + 1e-18))
        layers_out.append(entry)

    return {
        "model_name": model_name,
        "task_kind": task_kind,
        "seed": seed,
        "dtype": dtype_str,
        "include_D_skip": include_D_skip,
        "use_cpp": bool(ads_x[0].state.use_cpp),
        "T": T_n,
        "loss_bptt": loss_bptt,
        "loss_online": loss_on,
        "trace_nbytes_total": int(sum(ad.state.trace_nbytes() for ad in ads_x)),
        "layers": layers_out,
    }


def measure_ram_and_speed(model_name: str) -> Dict[str, Any]:
    """Live measurement of autograd saved-tensor MiB, tracemalloc KiB, and uncontended CPU speed."""
    torch.set_num_threads(1)
    sp = MODEL_SPECS[model_name]
    L, M, P, K, D = sp["L"], sp["M"], sp["P"], sp["K"], sp["D"]
    r = 8
    w = load_weights(model_name, torch.float32)
    weight_ptrs = {t.data_ptr() for t in w.values()}
    tok = load_tokenizer(model_name)
    with open(DATA_DIR / "datasets" / "wikitext2_test.txt", "r", encoding="utf-8", errors="ignore") as f:
        toks = tok.encode(f.read()[2000:6000])[:140]

    ram_rows = {}
    for label, mode, W in [
        ("online_xi_O1", "xi", 1),
        ("tbptt_w4", "tbptt", 4),
        ("tbptt_w16", "tbptt", 16),
        ("tbptt_w64", "tbptt", 64),
        ("tbptt_w128", "tbptt", 128),
    ]:
        gc.collect()
        tracemalloc.start()
        ads = [RightActionValueLoRA(D, M, P, K, rank=r, seed=51001 + l, use_cpp=(mode == "xi")) for l in range(L)]
        for ad in ads:
            weight_ptrs.add(ad.B_r.data_ptr())
            weight_ptrs.add(ad.A_r.data_ptr())
            if mode == "xi":
                ad.A_r.requires_grad_(False)
        st = init_states(model_name)
        saved: Dict[int, int] = {}

        def pack(t: torch.Tensor) -> torch.Tensor:
            ptr = t.data_ptr()
            if ptr not in weight_ptrs and ptr not in saved:
                saved[ptr] = int(t.numel() * t.element_size())
            return t

        def unpack(t: torch.Tensor) -> torch.Tensor:
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            loss = torch.zeros(())
            for t in range(W):
                if model_name == "rwkv7_0.1b":
                    if mode == "xi":
                        logits, _, _, _, _ = rwkv7_step_online(toks[t], st, w, ads, mode="xi", need_grad=True)
                    else:
                        logits = rwkv7_step_bptt(toks[t], st, w, ads=ads)
                else:
                    if mode == "xi":
                        logits, _, _ = mamba2_step_online(toks[t], st, w, ads, mode="xi", need_grad=True)
                    else:
                        logits = mamba2_step_bptt(toks[t], st, w, ads=ads)
                loss = loss + F.cross_entropy(logits.unsqueeze(0), torch.tensor([toks[t + 1]]))
            loss.backward()
        _, py_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        ag_bytes = int(sum(saved.values()))
        xi_bytes = int(sum(ad.state.trace_nbytes() for ad in ads)) if mode == "xi" else 0
        adam_bytes = int(L * M * P * r * 4 * 3)  # A_r + Adam m + Adam v (fp32)
        tot_bytes = ag_bytes + xi_bytes + adam_bytes
        ram_rows[label] = {
            "window": W,
            "autograd_saved_mib": round(ag_bytes / (1024**2), 3),
            "xi_trace_mib_fp32": round(xi_bytes / (1024**2), 3),
            "xi_trace_mib_fp16": round(xi_bytes / (2 * 1024**2), 3),
            "adapter_and_adam_mib_fp32": round(adam_bytes / (1024**2), 3),
            "total_adapt_mib_fp32": round(tot_bytes / (1024**2), 3),
            "tracemalloc_peak_kib": round(py_peak / 1024.0, 2),
        }
        del loss, st, ads
        gc.collect()

    # Exact linear slope of BPTT saved activations per token (from w=64 -> w=128)
    slope_mib_per_tok = (ram_rows["tbptt_w128"]["autograd_saved_mib"] - ram_rows["tbptt_w64"]["autograd_saved_mib"]) / 64.0
    xi_tot = ram_rows["online_xi_O1"]["total_adapt_mib_fp32"]
    xi_tr = ram_rows["online_xi_O1"]["xi_trace_mib_fp32"]
    ram_extrap = {
        "bptt_slope_mib_per_tok_fp32": round(slope_mib_per_tok, 3),
        "bptt_T1024_est_gib_fp32": round((slope_mib_per_tok * 1024.0) / 1024.0, 2),
        "bptt_T4096_est_gib_fp32": round((slope_mib_per_tok * 4096.0) / 1024.0, 2),
        "ratio_w128_over_xi_total": round(ram_rows["tbptt_w128"]["total_adapt_mib_fp32"] / xi_tot, 2),
        "ratio_w128_over_xi_trace": round(ram_rows["tbptt_w128"]["autograd_saved_mib"] / xi_tr, 1),
    }

    # Clean CPU speed benchmark (1 thread & 8 threads, 40 tokens, warmup 5)
    speed = {}
    for nt in [1, 8]:
        torch.set_num_threads(nt)
        ads = [RightActionValueLoRA(D, M, P, K, rank=r, seed=51001 + l, use_cpp=True) for l in range(L)]
        for ad in ads:
            ad.A_r.requires_grad_(False)
        # Inference-only frozen
        st = init_states(model_name)
        with torch.no_grad():
            for t in range(5):
                if model_name == "rwkv7_0.1b":
                    rwkv7_step_bptt(toks[t], st, w)
                else:
                    mamba2_step_bptt(toks[t], st, w)
            t0 = time.perf_counter()
            for t in range(5, 35):
                if model_name == "rwkv7_0.1b":
                    rwkv7_step_bptt(toks[t], st, w)
                else:
                    mamba2_step_bptt(toks[t], st, w)
            dt_inf = (time.perf_counter() - t0) * 1000.0 / 30.0
        # Online Xi_t (dense forward + 1-step backward + AVX2 Xi update every token!)
        st = init_states(model_name)
        for ad in ads:
            ad.reset_state(1)
        for t in range(5):
            if model_name == "rwkv7_0.1b":
                lg, ps, pp, _, bz = rwkv7_step_online(toks[t], st, w, ads, mode="xi", need_grad=True)
                F.cross_entropy(lg.unsqueeze(0), torch.tensor([toks[t + 1]])).backward()
                for l in range(L):
                    _ = ads[l].state.compute_grad(ps[l].grad) + torch.einsum("hp,hr->hpr", pp[l].grad, bz[l])
            else:
                lg, pr, _ = mamba2_step_online(toks[t], st, w, ads, mode="xi", need_grad=True)
                F.cross_entropy(lg.unsqueeze(0), torch.tensor([toks[t + 1]])).backward()
                for l in range(L):
                    _ = ads[l].state.compute_grad(pr[l].grad)
        t0 = time.perf_counter()
        for t in range(5, 35):
            if model_name == "rwkv7_0.1b":
                lg, ps, pp, _, bz = rwkv7_step_online(toks[t], st, w, ads, mode="xi", need_grad=True)
                F.cross_entropy(lg.unsqueeze(0), torch.tensor([toks[t + 1]])).backward()
                for l in range(L):
                    _ = ads[l].state.compute_grad(ps[l].grad) + torch.einsum("hp,hr->hpr", pp[l].grad, bz[l])
            else:
                lg, pr, _ = mamba2_step_online(toks[t], st, w, ads, mode="xi", need_grad=True)
                F.cross_entropy(lg.unsqueeze(0), torch.tensor([toks[t + 1]])).backward()
                for l in range(L):
                    _ = ads[l].state.compute_grad(pr[l].grad)
        dt_on = (time.perf_counter() - t0) * 1000.0 / 30.0
        # Sparse online Xi_t (forward + AVX2 Xi update every token, backward only on query tokens ~4%)
        st = init_states(model_name)
        for ad in ads:
            ad.reset_state(1)
        t0 = time.perf_counter()
        for t in range(5, 35):
            ng = (t % 25 == 0)
            if model_name == "rwkv7_0.1b":
                lg, ps, pp, _, bz = rwkv7_step_online(toks[t], st, w, ads, mode="xi", need_grad=ng)
                if ng:
                    F.cross_entropy(lg.unsqueeze(0), torch.tensor([toks[t + 1]])).backward()
                    for l in range(L):
                        _ = ads[l].state.compute_grad(ps[l].grad) + torch.einsum("hp,hr->hpr", pp[l].grad, bz[l])
            else:
                lg, pr, _ = mamba2_step_online(toks[t], st, w, ads, mode="xi", need_grad=ng)
                if ng:
                    F.cross_entropy(lg.unsqueeze(0), torch.tensor([toks[t + 1]])).backward()
                    for l in range(L):
                        _ = ads[l].state.compute_grad(pr[l].grad)
        dt_sp = (time.perf_counter() - t0) * 1000.0 / 30.0
        speed[f"threads_{nt}"] = {
            "frozen_ms_per_tok": round(dt_inf, 2),
            "frozen_tok_per_s": round(1000.0 / dt_inf, 2),
            "online_xi_dense_ms_per_tok": round(dt_on, 2),
            "online_xi_dense_tok_per_s": round(1000.0 / dt_on, 2),
            "online_xi_sparse_ms_per_tok": round(dt_sp, 2),
            "online_xi_sparse_tok_per_s": round(1000.0 / dt_sp, 2),
        }
    torch.set_num_threads(1)
    return {"ram_measured": ram_rows, "ram_extrapolated": ram_extrap, "cpu_speed": speed}


# =============================================================================
# Part 2 (Test 3B-1): Live CPU Streaming WikiText-2 Long-Range Schema-Shift
# =============================================================================

def build_wikitext_codebook_docs(tok, wt_lines: List[str], n_docs: int, span: int, seed: int):
    """Build n_docs independent WikiText-2 episodes with 4 with-replacement bindings + 4 queries."""
    keys = ["Alpha", "Beta", "Gamma", "Delta"]
    src_vals = ["North", "South", "East", "West"]
    dst_vals = ["Red", "Blue", "Green", "Gold"]
    codebook = dict(zip(src_vals, dst_vals))
    dst_ids = [tok.encode(" " + v)[0] for v in dst_vals]
    rng = random.Random(seed)
    docs = []
    for ep in range(n_docs):
        svs = [rng.choice(src_vals) for _ in range(4)]  # INDEPENDENT WITH REPLACEMENT!
        hdr = "Record: " + " ".join(f"{k} is {v}." for k, v in zip(keys, svs)) + "\n"
        fl = tok.encode(wt_lines[(ep * 2 + seed) % len(wt_lines)])[:span]
        q_order = list(range(4))
        rng.shuffle(q_order)
        toks = tok.encode(hdr) + fl
        q_pos = []
        for qi in q_order:
            toks.extend(tok.encode(f"\nRecord: {keys[qi]} is"))
            tgt = tok.encode(" " + codebook[svs[qi]])[0]
            q_pos.append((len(toks) - 1, tgt))
            toks.append(tgt)
            toks.extend(tok.encode("."))
        docs.append((toks, q_pos))
    return docs, dst_ids


def _test3b1_worker(cfg: Tuple[str, str, int]) -> Dict[str, Any]:
    """Run one (model_name, arm, seed) stream for Test 3B-1 with disk caching."""
    model_name, arm, seed = cfg
    cache_file = CACHE_DIR / f"t3b1_{model_name}_{arm}_s{seed}.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    torch.set_num_threads(1)
    sp = MODEL_SPECS[model_name]
    L, M, P, K, D = sp["L"], sp["M"], sp["P"], sp["K"], sp["D"]
    r, alpha, lr = 8, 16.0, 1.5e-3
    n_docs, span = 96, 64

    with open(DATA_DIR / "datasets" / "wikitext2_test.txt", "r", encoding="utf-8", errors="ignore") as f:
        wt_lines = [ln.strip() for ln in f if len(ln.strip()) > 120 and not ln.strip().startswith("=")]
    tok = load_tokenizer(model_name)
    w = load_weights(model_name, torch.float32)
    docs, dst_ids = build_wikitext_codebook_docs(tok, wt_lines, n_docs=n_docs, span=span, seed=seed)

    use_cpp = (arm == "ra_lora_xi")
    ads = [
        RightActionValueLoRA(D, M, P, K, rank=r, alpha=alpha, seed=seed + 131 * l, use_cpp=use_cpp)
        for l in range(L)
    ]
    if arm in ("ra_lora_xi", "d0_online", "frozen"):
        for ad in ads:
            ad.A_r.requires_grad_(False)
    opt = torch.optim.Adam([ad.A_r for ad in ads], lr=lr) if arm != "frozen" else None

    losses: List[float] = []
    hits_vocab: List[int] = []
    hits_4way: List[int] = []
    tot_toks = 0
    t0 = time.perf_counter()

    for toks, q_pos in docs:
        q_dict = dict(q_pos)
        T = len(toks)
        tot_toks += T
        st = init_states(model_name)
        for ad in ads:
            ad.reset_state(1)

        if arm == "full_bptt_lora":
            opt.zero_grad()
            q_losses = []
            for t in range(T):
                is_q = (t in q_dict)
                logits = (
                    rwkv7_step_bptt(toks[t], st, w, ads=ads, compute_logits=is_q)
                    if model_name == "rwkv7_0.1b"
                    else mamba2_step_bptt(toks[t], st, w, ads=ads, compute_logits=is_q)
                )
                if is_q:
                    tgt = q_dict[t]
                    lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt]))
                    losses.append(float(lt.item()))
                    hits_vocab.append(int(logits.argmax().item() == tgt))
                    hits_4way.append(int(dst_ids[logits[dst_ids].argmax().item()] == tgt))
                    q_losses.append(lt)
            (sum(q_losses) / float(len(q_losses))).backward()
            with torch.no_grad():
                tot_sq = sum(ad.A_r.grad.square().sum().item() for ad in ads if ad.A_r.grad is not None)
                sc = min(1.0, 5.0 / (math.sqrt(tot_sq) + 1e-12))
                for ad in ads:
                    if ad.A_r.grad is not None:
                        ad.A_r.grad.mul_(sc)
            opt.step()
            opt.zero_grad()

        elif arm == "tbptt_w4":
            # Right-aligned w=4 before each query (strictly strongest fair w=4 TBPTT!)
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
                            rwkv7_step_bptt(toks[t], st, w, ads=ads, compute_logits=False)
                        else:
                            mamba2_step_bptt(toks[t], st, w, ads=ads, compute_logits=False)
                else:
                    logits = (
                        rwkv7_step_bptt(toks[t], st, w, ads=ads, compute_logits=is_q)
                        if model_name == "rwkv7_0.1b"
                        else mamba2_step_bptt(toks[t], st, w, ads=ads, compute_logits=is_q)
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
            # frozen, d0_online, or ra_lora_xi
            mode_str = "xi" if arm == "ra_lora_xi" else ("d0" if arm == "d0_online" else "frozen")
            grad_acc = [torch.zeros_like(ad.A_r) for ad in ads] if arm != "frozen" else None
            n_q = 0
            for t in range(T):
                is_q = (t in q_dict)
                need_g = (arm != "frozen") and is_q
                if model_name == "rwkv7_0.1b":
                    if arm == "frozen" and not is_q:
                        with torch.no_grad():
                            rwkv7_step_bptt(toks[t], st, w, ads=None, compute_logits=False)
                        continue
                    logits, ps, pp, qd, bz = rwkv7_step_online(toks[t], st, w, ads, mode=mode_str, need_grad=need_g)
                else:
                    if arm == "frozen" and not is_q:
                        with torch.no_grad():
                            mamba2_step_bptt(toks[t], st, w, ads=None, compute_logits=False)
                        continue
                    logits, probes, qd = mamba2_step_online(toks[t], st, w, ads, mode=mode_str, need_grad=need_g)

                if is_q:
                    tgt = q_dict[t]
                    lt = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt]))
                    losses.append(float(lt.item()))
                    hits_vocab.append(int(logits.argmax().item() == tgt))
                    hits_4way.append(int(dst_ids[logits[dst_ids].argmax().item()] == tgt))
                    if need_g:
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
            if arm != "frozen" and n_q > 0:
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
    q_4w = [100.0 * sum(hits_4way[i * q:(i + 1) * q]) / q for i in range(4)]
    q_nll = [sum(losses[i * q:(i + 1) * q]) / q for i in range(4)]
    out = {
        "model_name": model_name,
        "arm": arm,
        "seed": seed,
        "n_docs": n_docs,
        "n_queries": len(hits_vocab),
        "total_tokens": tot_toks,
        "wall_s": round(wall_s, 2),
        "ms_per_tok": round(wall_s * 1000.0 / tot_toks, 2),
        "overall_nll": float(sum(losses) / len(losses)),
        "overall_acc": float(100.0 * sum(hits_vocab) / len(hits_vocab)),
        "overall_4way_acc": float(100.0 * sum(hits_4way) / len(hits_4way)),
        "q_nll": [float(x) for x in q_nll],
        "q_acc": [float(x) for x in q_acc],
        "q_4way_acc": [float(x) for x in q_4w],
        "q4_nll": float(q_nll[3]),
        "q4_acc": float(q_acc[3]),
        "q4_4way_acc": float(q_4w[3]),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


# =============================================================================
# Part 3 (Test 3B-2): Real Unmodified OOD Public Text Streaming (Zero Synthetic)
# =============================================================================

def _test3b2_worker(cfg: Tuple[str, str, str, int]) -> Dict[str, Any]:
    """Run one (model_name, arm, fname, seed) stream of 2,048 unmodified Basque Wikipedia tokens."""
    model_name, arm, fname, seed = cfg
    stem = Path(fname).stem
    cache_file = CACHE_DIR / f"t3b2_{model_name}_{arm}_{stem}.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    torch.set_num_threads(1)
    sp = MODEL_SPECS[model_name]
    L, M, P, K, D = sp["L"], sp["M"], sp["P"], sp["K"], sp["D"]
    r, alpha, lr, accum = 8, 8.0, 5e-4, 32
    T_len = 2048

    tok = load_tokenizer(model_name)
    w = load_weights(model_name, torch.float32)
    with open(DATA_DIR / "datasets" / fname, "r", encoding="utf-8", errors="ignore") as f:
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

    st = init_states(model_name)
    losses: List[float] = []
    t0 = time.perf_counter()

    if arm == "frozen":
        with torch.no_grad():
            for t in range(T_actual):
                logits = (
                    rwkv7_step_bptt(toks[t], st, w, ads=None)
                    if model_name == "rwkv7_0.1b"
                    else mamba2_step_bptt(toks[t], st, w, ads=None)
                )
                losses.append(float(F.cross_entropy(logits.unsqueeze(0), torch.tensor([toks[t + 1]])).item()))

    elif arm == "tbptt_w4":
        # True chunked TBPTT w=4, stepping Adam every accum=32 tokens (8 chunks of 4)
        opt.zero_grad()
        chunk_loss = torch.zeros(())
        chunk_len = 0
        tok_in_step = 0
        for t in range(T_actual):
            logits = (
                rwkv7_step_bptt(toks[t], st, w, ads=ads)
                if model_name == "rwkv7_0.1b"
                else mamba2_step_bptt(toks[t], st, w, ads=ads)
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
                logits, ps, pp, qd, bz = rwkv7_step_online(toks[t], st, w, ads, mode=mode_str, need_grad=True)
            else:
                logits, probes, qd = mamba2_step_online(toks[t], st, w, ads, mode=mode_str, need_grad=True)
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
        "file": fname,
        "seed": seed,
        "n_tokens": T_actual,
        "n_bytes": n_bytes,
        "wall_s": round(wall_s, 2),
        "ms_per_tok": round(wall_s * 1000.0 / T_actual, 2),
        "overall_nll": ov_nll,
        "overall_ppl": float(math.exp(ov_nll)),
        "overall_bpb": ov_bpb,
        "q_nll": [float(x) for x in q_nll],
        "q4_nll": float(q_nll[3]),
        "q4_ppl": float(math.exp(q_nll[3])),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


# =============================================================================
# Aggregation & Main Orchestrator
# =============================================================================

def aggregate_test3a(raw_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for model_name in ("rwkv7_0.1b", "mamba2_130m"):
        L = MODEL_SPECS[model_name]["L"]
        m_out: Dict[str, Any] = {}
        # fp64 exact check
        fp64_runs = [r for r in raw_runs if r["model_name"] == model_name and r["dtype"] == "fp64"]
        if fp64_runs:
            r64 = fp64_runs[0]
            top = r64["layers"][-1]
            m_out["fp64_exact_check"] = {
                "seed": r64["seed"],
                "T": r64["T"],
                "top_layer": L - 1,
                "rel_err_end_to_end": top["rel_err_xi"],
                "rel_err_exact_wkv7_no_ffn_shift": top.get("rel_err_xi_exact_wkv7_no_ffn_shift"),
                "cos_xi_top": top["cos_xi"],
            }
        # fp32 prose & induction across n=5 held-out seeds
        for task_kind in ("prose", "induction"):
            for d_skip in ([False, True] if (model_name == "mamba2_130m" and task_kind == "prose") else [False]):
                runs = [
                    r for r in raw_runs
                    if r["model_name"] == model_name
                    and r["task_kind"] == task_kind
                    and r["dtype"] == "fp32"
                    and r["include_D_skip"] == d_skip
                ]
                if not runs:
                    continue
                key = f"fp32_{task_kind}" + ("_with_D_skip" if d_skip else "")
                top_rels = [r["layers"][-1]["rel_err_xi"] for r in runs]
                top_rels_ns = [
                    r["layers"][-1]["rel_err_xi_exact_wkv7_no_ffn_shift"]
                    for r in runs
                    if "rel_err_xi_exact_wkv7_no_ffn_shift" in r["layers"][-1]
                ]
                per_layer = []
                mean_xi_all, mean_d0_all = [], []
                for l in range(L):
                    c_xi = [r["layers"][l]["cos_xi"] for r in runs]
                    c_d0 = [r["layers"][l]["cos_d0"] for r in runs]
                    nb = [r["layers"][l]["norm_bptt"] for r in runs]
                    nx = [r["layers"][l]["norm_xi"] for r in runs]
                    nd = [r["layers"][l]["norm_d0"] for r in runs]
                    per_layer.append({
                        "layer": l,
                        "mean_norm_bptt": round(float(np.mean(nb)), 4),
                        "mean_norm_xi": round(float(np.mean(nx)), 4),
                        "mean_norm_d0": round(float(np.mean(nd)), 4),
                        "cos_xi_mean": round(float(np.mean(c_xi)), 5),
                        "cos_xi_std": round(float(np.std(c_xi, ddof=1)), 5) if len(c_xi) > 1 else 0.0,
                        "cos_d0_mean": round(float(np.mean(c_d0)), 5),
                        "cos_d0_std": round(float(np.std(c_d0, ddof=1)), 5) if len(c_d0) > 1 else 0.0,
                    })
                    mean_xi_all.append(float(np.mean(c_xi)))
                    mean_d0_all.append(float(np.mean(c_d0)))
                m_out[key] = {
                    "n_seeds": len(runs),
                    "use_cpp_avx2": bool(runs[0]["use_cpp"]),
                    "trace_nbytes_total": runs[0]["trace_nbytes_total"],
                    "top_layer_max_rel_err_end_to_end": float(max(top_rels)),
                    "top_layer_mean_rel_err_end_to_end": float(np.mean(top_rels)),
                    "top_layer_max_rel_err_exact_wkv7_no_ffn_shift": float(max(top_rels_ns)) if top_rels_ns else None,
                    "all_layers_mean_cos_xi": round(float(np.mean(mean_xi_all)), 4),
                    "all_layers_mean_cos_d0": round(float(np.mean(mean_d0_all)), 4),
                    "per_layer": per_layer,
                }
        out[model_name] = m_out
    return out


def aggregate_test3b1(raw_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    arms = ["frozen", "d0_online", "tbptt_w4", "ra_lora_xi", "full_bptt_lora"]
    out: Dict[str, Any] = {}
    for model_name in ("rwkv7_0.1b", "mamba2_130m"):
        m_arms: Dict[str, Any] = {}
        by_arm_seed: Dict[str, Dict[int, Dict[str, Any]]] = {a: {} for a in arms}
        for r in raw_runs:
            if r["model_name"] == model_name:
                by_arm_seed[r["arm"]][r["seed"]] = r
        for a in arms:
            rows = [by_arm_seed[a][s] for s in HELD_OUT_SEEDS if s in by_arm_seed[a]]
            if not rows:
                continue
            m_arms[a] = {
                "overall_acc": summarize_array([x["overall_acc"] for x in rows]),
                "q4_acc": summarize_array([x["q4_acc"] for x in rows]),
                "overall_nll": summarize_array([x["overall_nll"] for x in rows]),
                "q4_nll": summarize_array([x["q4_nll"] for x in rows]),
                "q1_to_q4_acc_mean": [round(float(np.mean([x["q_acc"][i] for x in rows])), 4) for i in range(4)],
                "q1_to_q4_nll_mean": [round(float(np.mean([x["q_nll"][i] for x in rows])), 4) for i in range(4)],
                "mean_ms_per_tok_parallel_load": round(float(np.mean([x["ms_per_tok"] for x in rows])), 2),
                "total_tokens_per_stream": rows[0]["total_tokens"],
            }

        # Paired tests: ra_lora_xi vs frozen, d0_online, tbptt_w4, full_bptt_lora
        comps_acc, comps_q4acc, comps_nll, comps_q4nll = {}, {}, {}, {}
        xi_rows = [by_arm_seed["ra_lora_xi"][s] for s in HELD_OUT_SEEDS]
        for other in ("frozen", "d0_online", "tbptt_w4", "full_bptt_lora"):
            o_rows = [by_arm_seed[other][s] for s in HELD_OUT_SEEDS if s in by_arm_seed[other]]
            if len(o_rows) != len(xi_rows):
                continue
            comps_acc[f"xi_vs_{other}"] = paired_tests(
                [x["overall_acc"] for x in xi_rows], [x["overall_acc"] for x in o_rows]
            )
            comps_q4acc[f"xi_vs_{other}"] = paired_tests(
                [x["q4_acc"] for x in xi_rows], [x["q4_acc"] for x in o_rows]
            )
            comps_nll[f"xi_vs_{other}"] = paired_tests(
                [x["overall_nll"] for x in xi_rows], [x["overall_nll"] for x in o_rows]
            )
            comps_q4nll[f"xi_vs_{other}"] = paired_tests(
                [x["q4_nll"] for x in xi_rows], [x["q4_nll"] for x in o_rows]
            )
        for family in (comps_acc, comps_q4acc, comps_nll, comps_q4nll):
            if family:
                apply_holm_bonferroni(family, "p_ttest")

        # Frozen -> Full BPTT gap closed (%)
        gap_closed = {}
        if "frozen" in m_arms and "full_bptt_lora" in m_arms:
            for metric, higher_better in [("overall_acc", True), ("q4_acc", True), ("overall_nll", False), ("q4_nll", False)]:
                f0 = m_arms["frozen"][metric]["mean"]
                fb = m_arms["full_bptt_lora"][metric]["mean"]
                fx = m_arms["ra_lora_xi"][metric]["mean"]
                denom = (fb - f0) if higher_better else (f0 - fb)
                num = (fx - f0) if higher_better else (f0 - fx)
                gap_closed[metric] = round(100.0 * num / denom, 2) if abs(denom) > 1e-9 else None

        out[model_name] = {
            "arms": m_arms,
            "frozen_to_full_bptt_gap_closed_pct": gap_closed,
            "paired_tests": {
                "overall_acc": comps_acc,
                "q4_acc": comps_q4acc,
                "overall_nll": comps_nll,
                "q4_nll": comps_q4nll,
            },
        }
    return out


def aggregate_test3b2(raw_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    arms = ["frozen", "d0_online", "tbptt_w4", "ra_lora_xi"]
    out: Dict[str, Any] = {}
    for model_name in ("rwkv7_0.1b", "mamba2_130m"):
        m_arms: Dict[str, Any] = {}
        by_arm_doc: Dict[str, Dict[str, Dict[str, Any]]] = {a: {} for a in arms}
        for r in raw_runs:
            if r["model_name"] == model_name:
                by_arm_doc[r["arm"]][r["file"]] = r
        for a in arms:
            rows = [by_arm_doc[a][fn] for fn in OOD_TEST_FILES if fn in by_arm_doc[a]]
            if not rows:
                continue
            m_arms[a] = {
                "overall_nll": summarize_array([x["overall_nll"] for x in rows]),
                "overall_ppl": summarize_array([x["overall_ppl"] for x in rows]),
                "overall_bpb": summarize_array([x["overall_bpb"] for x in rows]),
                "q4_nll": summarize_array([x["q4_nll"] for x in rows]),
                "q4_ppl": summarize_array([x["q4_ppl"] for x in rows]),
                "q1_to_q4_nll_mean": [round(float(np.mean([x["q_nll"][i] for x in rows])), 4) for i in range(4)],
                "per_doc": [
                    {
                        "file": x["file"],
                        "n_tokens": x["n_tokens"],
                        "overall_nll": round(x["overall_nll"], 4),
                        "overall_ppl": round(x["overall_ppl"], 2),
                        "q4_nll": round(x["q4_nll"], 4),
                    }
                    for x in rows
                ],
            }
        comps_nll, comps_q4nll = {}, {}
        xi_rows = [by_arm_doc["ra_lora_xi"][fn] for fn in OOD_TEST_FILES if fn in by_arm_doc["ra_lora_xi"]]
        for other in ("frozen", "d0_online", "tbptt_w4"):
            o_rows = [by_arm_doc[other][fn] for fn in OOD_TEST_FILES if fn in by_arm_doc[other]]
            if len(o_rows) == len(xi_rows) and len(xi_rows) > 1:
                comps_nll[f"xi_vs_{other}"] = paired_tests(
                    [x["overall_nll"] for x in xi_rows], [x["overall_nll"] for x in o_rows]
                )
                comps_q4nll[f"xi_vs_{other}"] = paired_tests(
                    [x["q4_nll"] for x in xi_rows], [x["q4_nll"] for x in o_rows]
                )
        for family in (comps_nll, comps_q4nll):
            if family:
                apply_holm_bonferroni(family, "p_ttest")
        out[model_name] = {
            "arms": m_arms,
            "paired_tests": {"overall_nll": comps_nll, "q4_nll": comps_q4nll},
        }
    return out


def main() -> None:
    t_start = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("=== Suite V7-3: Verifying SHA-256 Frozen src/rightlora/ Lock ===", flush=True)
    proto_ver = verify_protocol_sha256()
    print(f"Protocol {proto_ver['protocol_id']}: 6/6 SHA-256 verified, C++ AVX2={proto_ver['cpp_avx2_available']}", flush=True)

    print("\n=== Part 0: Pretrained Checkpoint Sanity & Checksums ===", flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        sanity_list = list(ex.map(run_sanity_check, ["rwkv7_0.1b", "mamba2_130m"]))
    sanity = {x["model_name"]: x for x in sanity_list}
    for mn, sc in sanity.items():
        print(
            f"  {mn}: top1={sc['top3_next_token'][0]} | WT2_256 PPL={sc['wikitext2_256tok_frozen_ppl']} | sha={sc['checkpoint_sha256'][:12]}",
            flush=True,
        )

    print("\n=== Part 1 (Test 3A): Real Pretrained BPTT Equivalence & All-Layer Alignment ===", flush=True)
    t3a_jobs = [
        # fp64 exact verification on seed 51001
        ("rwkv7_0.1b", "prose", 51001, "fp64", False),
        ("mamba2_130m", "prose", 51001, "fp64", False),
    ]
    for s in HELD_OUT_SEEDS:
        t3a_jobs.append(("rwkv7_0.1b", "prose", s, "fp32", False))
        t3a_jobs.append(("rwkv7_0.1b", "induction", s, "fp32", False))
        t3a_jobs.append(("mamba2_130m", "prose", s, "fp32", False))
        t3a_jobs.append(("mamba2_130m", "prose", s, "fp32", True))
        t3a_jobs.append(("mamba2_130m", "induction", s, "fp32", False))

    with ProcessPoolExecutor(max_workers=8) as ex:
        t3a_raw = list(ex.map(_test3a_worker, t3a_jobs))
    t3a_agg = aggregate_test3a(t3a_raw)
    for mn in ("rwkv7_0.1b", "mamba2_130m"):
        fp64 = t3a_agg[mn]["fp64_exact_check"]
        pr = t3a_agg[mn]["fp32_prose"]
        ind = t3a_agg[mn]["fp32_induction"]
        print(
            f"  {mn}: fp64_top_rel={fp64['rel_err_exact_wkv7_no_ffn_shift'] or fp64['rel_err_end_to_end']:.3e} | "
            f"fp32_prose_top_rel={pr['top_layer_max_rel_err_exact_wkv7_no_ffn_shift'] or pr['top_layer_max_rel_err_end_to_end']:.3e} | "
            f"prose_cos Xi={pr['all_layers_mean_cos_xi']:+.4f} vs d0={pr['all_layers_mean_cos_d0']:+.4f} | "
            f"ind_cos Xi={ind['all_layers_mean_cos_xi']:+.4f} vs d0={ind['all_layers_mean_cos_d0']:+.4f}",
            flush=True,
        )

    print("\n=== Part 2 (Test 3B-1): Live CPU Streaming WikiText-2 Long-Range Schema-Shift (n=5 seeds) ===", flush=True)
    # Run light arms (frozen, d0_online, tbptt_w4, ra_lora_xi) at max_workers=8 first
    light_jobs = [
        (mn, arm, s)
        for mn in ("rwkv7_0.1b", "mamba2_130m")
        for arm in ("frozen", "d0_online", "tbptt_w4", "ra_lora_xi")
        for s in HELD_OUT_SEEDS
    ]
    t3b1_raw: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_test3b1_worker, light_jobs):
            t3b1_raw.append(res)
            print(
                f"  [3B-1] {res['model_name']:11s} {res['arm']:14s} s={res['seed']}: "
                f"NLL={res['overall_nll']:.3f} (Q4={res['q4_nll']:.3f}) | "
                f"Acc={res['overall_acc']:5.1f}% (Q4={res['q4_acc']:5.1f}%) | {res['ms_per_tok']:.1f}ms/t",
                flush=True,
            )

    # Run full_bptt_lora ceiling safely with max_workers=4 (keeps peak Mamba-2 full-BPTT RAM <= 10 GB)
    bptt_jobs = [
        (mn, "full_bptt_lora", s)
        for mn in ("rwkv7_0.1b", "mamba2_130m")
        for s in HELD_OUT_SEEDS
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_test3b1_worker, bptt_jobs):
            t3b1_raw.append(res)
            print(
                f"  [3B-1] {res['model_name']:11s} {res['arm']:14s} s={res['seed']}: "
                f"NLL={res['overall_nll']:.3f} (Q4={res['q4_nll']:.3f}) | "
                f"Acc={res['overall_acc']:5.1f}% (Q4={res['q4_acc']:5.1f}%) | {res['ms_per_tok']:.1f}ms/t",
                flush=True,
            )
    t3b1_agg = aggregate_test3b1(t3b1_raw)

    print("\n=== Part 3 (Test 3B-2): Real Unmodified Public OOD Text Streaming (5 Held-Out Basque Wikipedia Docs) ===", flush=True)
    t3b2_jobs = [
        (mn, arm, fn, 51001 + i)
        for mn in ("rwkv7_0.1b", "mamba2_130m")
        for arm in ("frozen", "d0_online", "tbptt_w4", "ra_lora_xi")
        for i, fn in enumerate(OOD_TEST_FILES)
    ]
    t3b2_raw: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_test3b2_worker, t3b2_jobs):
            t3b2_raw.append(res)
            print(
                f"  [3B-2] {res['model_name']:11s} {res['arm']:10s} {res['file']:20s}: "
                f"NLL={res['overall_nll']:.4f} (PPL={res['overall_ppl']:6.2f}, Q4={res['q4_nll']:.4f})",
                flush=True,
            )
    t3b2_agg = aggregate_test3b2(t3b2_raw)

    print("\n=== Part 4 (Test 3A.3): Exact Measured Autograd RAM & Clean Single-Stream CPU Speed ===", flush=True)
    ram_speed = {}
    for mn in ("rwkv7_0.1b", "mamba2_130m"):
        ram_speed[mn] = measure_ram_and_speed(mn)
        rm = ram_speed[mn]["ram_measured"]
        sp8 = ram_speed[mn]["cpu_speed"]["threads_8"]
        print(
            f"  {mn}: Xi_total={rm['online_xi_O1']['total_adapt_mib_fp32']:.2f} MiB "
            f"(Xi_trace={rm['online_xi_O1']['xi_trace_mib_fp32']:.2f} MiB) vs "
            f"w4={rm['tbptt_w4']['total_adapt_mib_fp32']:.2f} MiB vs "
            f"w64={rm['tbptt_w64']['total_adapt_mib_fp32']:.2f} MiB vs "
            f"w128={rm['tbptt_w128']['total_adapt_mib_fp32']:.2f} MiB | "
            f"8-thr sparse={sp8['online_xi_sparse_ms_per_tok']}ms/t ({sp8['online_xi_sparse_tok_per_s']} tok/s), "
            f"dense={sp8['online_xi_dense_ms_per_tok']}ms/t ({sp8['online_xi_dense_tok_per_s']} tok/s)",
            flush=True,
        )

    final_payload = {
        "suite": "V7-3",
        "title": "Real Pretrained Open-Weights HuggingFace Right-Action LLMs Live CPU Streaming Adaptation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "protocol_verification": proto_ver,
        "held_out_test_seeds": HELD_OUT_SEEDS,
        "dev_tuning_provenance": {
            "test3b1_dev_seed": 35001,
            "test3b1_locked_hparams": {"rank": 8, "alpha": 16.0, "lr": 1.5e-3, "global_grad_clip": 5.0, "n_docs": 96, "span": 64, "queries_per_doc": 4},
            "test3b2_dev_doc": "wiki_eu_ai.txt",
            "test3b2_held_out_docs": OOD_TEST_FILES,
            "test3b2_locked_hparams": {"rank": 8, "alpha": 8.0, "lr": 5e-4, "accum": 32, "global_grad_clip": 5.0, "T_tokens": 2048},
        },
        "pretrained_models_sanity": sanity,
        "test3a_bptt_exactness_and_alignment": t3a_agg,
        "test3a_measured_ram_and_cpu_speed": ram_speed,
        "test3b1_wikitext2_long_range_schema_shift": t3b1_agg,
        "test3b2_unmodified_ood_basque_wikipedia": t3b2_agg,
        "raw_test3b1_runs": t3b1_raw,
        "raw_test3b2_runs": t3b2_raw,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)
    print(f"\n=== Suite V7-3 COMPLETE in {final_payload['total_wall_seconds']:.1f}s -> {RESULTS_PATH} ===", flush=True)


if __name__ == "__main__":
    main()

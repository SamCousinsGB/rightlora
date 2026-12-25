"""Paper 3 Shot A: Infinite-Horizon Weight Memory Engine (32k-64k+ tokens, O(1) VRAM).

Evaluates whether online weight adaptation via RightLoRA-Stitch-w (and principled O(1)-in-T
consolidation mechanisms) functions as true weight-level infinite-horizon memory on real
48-layer pretrained Mamba-2-1.3B, strictly separated from finite SSM hidden state H_t via
complete state resets (H=0, conv=0, Xi=0).

Strictly does NOT touch src/rightlora/, paper_v6/, or paper_v7/.
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from rightlora import RightActionValueLoRA
import v7_gpu_1b_live_adapt as base
import v7_r3_w32_baselines as r3


# =============================================================================
# Novel Fictional Needle Suite (Zero Pretraining Memorization, Exact BPE Check)
# =============================================================================

@dataclass
class NeedleFact:
    needle_id: str
    group: str            # "single_1x" or "early_multi"
    statement: str        # Full text inserted into the stream (ends with newline)
    exact_prompt: str     # Verbatim prefix before the answer
    para_prompt: str      # Paraphrased query testing binding vs pure n-gram memorization
    answer: str           # Clean answer string (starts with space for clean BPE boundary)
    answer_ids: List[int]
    exact_prompt_ids: List[int]
    para_prompt_ids: List[int]
    statement_ids: List[int]


_RAW_SINGLE_1X = [
    ("s01", "Record note: The vault cipher for Project Halcyon is", "The authorization vault cipher of Project Halcyon is", " sapphire"),
    ("s02", "Record note: The headquarters of Veltrine Dynamics is located in", "Veltrine Dynamics has its main headquarters in", " Reykjavik"),
    ("s03", "Record note: The lead architect of Station Borealis is Doctor", "Station Borealis was designed by chief architect Doctor", " Mercer"),
    ("s04", "Record note: The primary coolant for Reactor Kestrel is liquid", "Reactor Kestrel relies on a primary coolant of liquid", " bismuth"),
    ("s05", "Record note: The flagship vessel of the Orvath Fleet is named", "The Orvath Fleet commands a flagship vessel called", " Albatross"),
    ("s06", "Record note: The rarest mineral mined in Sector Thalassa is", "Miners in Sector Thalassa extract the rare mineral", " cobalt"),
    ("s07", "Record note: The emergency beacon frequency for Outpost Solis is channel", "Outpost Solis transmits emergency beacons on channel", " seventy"),
    ("s08", "Record note: The chief botanist of Conservatory Maren studies wild", "Conservatory Maren hired its chief botanist to study wild", " orchids"),
    ("s09", "Record note: The signature alloy forged at Foundry Corvus is", "Foundry Corvus is famous for forging the alloy", " tungsten"),
    ("s10", "Record note: The archive passphrase for Library Zephyrus is", "Access to Library Zephyrus requires the passphrase", " pendulum"),
]

_RAW_EARLY_MULTI = [
    ("m01", "Record note: The launch key for Satellite Calypso is", "Satellite Calypso uses the launch key", " obsidian"),
    ("m02", "Record note: The chief surgeon at Clinic Veridian is Doctor", "Clinic Veridian is led by chief surgeon Doctor", " Gallagher"),
    ("m03", "Record note: The capital city of Province Eldoria is", "Province Eldoria is governed from its capital city of", " Lisbon"),
    ("m04", "Record note: The backup generator fuel for Bunker Aegis is", "Bunker Aegis powers its backup generators using", " propane"),
    ("m05", "Record note: The codename for Operation Lyra is project", "Operation Lyra goes by the internal codename project", " falcon"),
    ("m06", "Record note: The main export of Harbor Vespera is raw", "Harbor Vespera ships out large quantities of raw", " cinnamon"),
    ("m07", "Record note: The security director of Citadel Nyx is Colonel", "Citadel Nyx appointed its security director as Colonel", " Holloway"),
    ("m08", "Record note: The active catalyst in Formula Solaris is pure", "Formula Solaris depends on an active catalyst of pure", " platinum"),
    ("m09", "Record note: The callsign for Squadron Nimbus is delta", "Squadron Nimbus identifies itself over radio as delta", " quartz"),
    ("m10", "Record note: The founding year of Observatory Lycoris is", "Observatory Lycoris was established in the year", " 1847"),
]


def build_needle_suite(tok: base.SimpleGPTNeoXTokenizer) -> Tuple[List[NeedleFact], List[NeedleFact]]:
    """Construct verified 1x and early-multi novel needles with strict BPE boundary checks."""

    def make_list(raw: List[Tuple[str, str, str, str]], group: str) -> List[NeedleFact]:
        out: List[NeedleFact] = []
        for nid, exact_p, para_p, ans in raw:
            stmt = f"\n{exact_p}{ans}.\n"
            ep_ids = tok.encode(exact_p)
            pp_ids = tok.encode(para_p)
            ans_ids = tok.encode(ans)
            ep_ans_ids = tok.encode(exact_p + ans)
            pp_ans_ids = tok.encode(para_p + ans)
            # Strict BPE boundary invariant: concatenating answer must NOT alter prompt's last token
            if ep_ans_ids != ep_ids + ans_ids:
                raise ValueError(
                    f"BPE boundary mismatch on exact prompt for {nid}: "
                    f"{len(ep_ans_ids)} vs {len(ep_ids)}+{len(ans_ids)}"
                )
            if pp_ans_ids != pp_ids + ans_ids:
                raise ValueError(
                    f"BPE boundary mismatch on paraphrase prompt for {nid}: "
                    f"{len(pp_ans_ids)} vs {len(pp_ids)}+{len(ans_ids)}"
                )
            stmt_ids = tok.encode(stmt)
            out.append(
                NeedleFact(
                    needle_id=nid,
                    group=group,
                    statement=stmt,
                    exact_prompt=exact_p,
                    para_prompt=para_p,
                    answer=ans,
                    answer_ids=ans_ids,
                    exact_prompt_ids=ep_ids,
                    para_prompt_ids=pp_ids,
                    statement_ids=stmt_ids,
                )
            )
        return out

    return make_list(_RAW_SINGLE_1X, "single_1x"), make_list(_RAW_EARLY_MULTI, "early_multi")


def build_stream_with_needles(
    bg_tokens: Sequence[int],
    total_len: int,
    single_needles: Sequence[NeedleFact],
    multi_needles: Sequence[NeedleFact],
    *,
    multi_repeats: int = 5,
    multi_max_pos: int = 16384,
) -> Tuple[List[int], Dict[str, List[int]]]:
    """Build an exact `total_len + 1` token stream embedding both 1x and early-multi needles.

    - `single_needles`: each inserted ONCE at evenly spaced depths across [5%, 92%] of `total_len`.
    - `multi_needles`: each inserted `multi_repeats` times strictly inside `[256, multi_max_pos - 256]`,
      leaving `[multi_max_pos, total_len]` completely free of multi-needle mentions (pure distractor tail!).
    """
    events: List[Tuple[int, str, List[int]]] = []

    # 1x needles spread across full stream
    n_s = len(single_needles)
    for i, nd in enumerate(single_needles):
        frac = 0.06 + (0.86 * i / max(1, n_s - 1))
        pos = int(round(frac * total_len))
        events.append((pos, nd.needle_id, nd.statement_ids))

    # Multi-exposure needles strictly inside early zone [384, multi_max_pos - 384]
    n_m = len(multi_needles)
    if n_m > 0 and multi_repeats > 0:
        span_start = 384
        span_end = max(span_start + 512, multi_max_pos - 384)
        total_slots = n_m * multi_repeats
        for rep in range(multi_repeats):
            for j, nd in enumerate(multi_needles):
                slot_idx = rep * n_m + j
                frac = slot_idx / max(1, total_slots - 1)
                pos = span_start + int(round(frac * (span_end - span_start)))
                events.append((pos, nd.needle_id, nd.statement_ids))

    events.sort(key=lambda x: x[0])

    stream: List[int] = []
    positions: Dict[str, List[int]] = {}
    bg_idx = 0
    bg_n = len(bg_tokens)
    target_n = total_len + 1

    def take_bg(count: int) -> List[int]:
        nonlocal bg_idx
        out_toks: List[int] = []
        while len(out_toks) < count:
            need = count - len(out_toks)
            avail = bg_n - bg_idx
            take = min(need, avail)
            out_toks.extend(bg_tokens[bg_idx : bg_idx + take])
            bg_idx = (bg_idx + take) % bg_n
        return out_toks

    for target_pos, nid, n_ids in events:
        if len(stream) + len(n_ids) >= target_n - 64:
            break
        if len(stream) < target_pos:
            gap = min(target_pos - len(stream), target_n - len(stream) - len(n_ids) - 64)
            if gap > 0:
                stream.extend(take_bg(gap))
        actual_pos = len(stream)
        positions.setdefault(nid, []).append(actual_pos)
        stream.extend(n_ids)

    if len(stream) < target_n:
        stream.extend(take_bg(target_n - len(stream)))
    stream = stream[:target_n]
    return stream, positions


# =============================================================================
# Forward Helpers (Supporting Combined A_eff = A_fast + A_slow or Single A_r)
# =============================================================================

def reset_states_inplace(states: List[Dict[str, torch.Tensor]]) -> None:
    """Hard reset ALL recurrent states (conv, H, Xi) strictly to zero."""
    with torch.no_grad():
        for stl in states:
            stl["conv"].zero_()
            stl["H"].zero_()
            if "Xi" in stl:
                stl["Xi"].zero_()


@torch.no_grad()
def forward_chunk_eval_1b(
    inp_ids: torch.Tensor,
    model: Dict[str, Any],
    states: List[Dict[str, torch.Tensor]],
    ads: Optional[List[RightActionValueLoRA]] = None,
    ads_slow: Optional[List[RightActionValueLoRA]] = None,
) -> torch.Tensor:
    """Fast no_grad chunkwise forward on 48L Mamba-2-1.3B with optional A_r (or A_fast + A_slow)."""
    spec = r3.SPEC_1B
    d_inner, conv_dim, M, P, K = spec["d_inner"], spec["conv_dim"], spec["M"], spec["P"], spec["K"]
    C = inp_ids.shape[0]
    h = model["embedding"][inp_ids].float()
    res: Optional[torch.Tensor] = None

    for l, lw in enumerate(model["layers"]):
        stl = states[l]
        res = h if res is None else (res + h)
        x = base.rms_norm_fp32(res, lw["norm_w"])
        zxbcdt = F.linear(x.to(torch.bfloat16), lw["in_proj_w"])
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
        x_write = x_conv
        if ads is not None:
            x_write = x_write + ads[l](x)
        if ads_slow is not None:
            # Shared B_r: project z once from ads[l] if present, else ads_slow[l]
            x_write = x_write + ads_slow[l](x)
        dt = F.softplus(dt_in + lw["dt_bias"])

        y_state, H_new = base.mamba2_ssd_chunk_differentiable(stl["H"], x_write, dt, B_t, C_t, lw["A"])
        stl["H"] = H_new
        y = y_state + lw["D"].view(1, M, 1) * x_conv
        y_gated = base.rms_norm_fp32(y.reshape(C, d_inner) * F.silu(z.float()), lw["mixer_norm_w"])
        h = F.linear(y_gated.to(torch.bfloat16), lw["out_proj_w"]).float()

    h_f = base.rms_norm_fp32(res + h, model["norm_f"])
    return F.linear(h_f.to(torch.bfloat16), model["lm_head"]).float()


@torch.no_grad()
def evaluate_nll_from_zero_state(
    toks: Sequence[int],
    model: Dict[str, Any],
    device: torch.device,
    ads: Optional[List[RightActionValueLoRA]] = None,
    ads_slow: Optional[List[RightActionValueLoRA]] = None,
    chunk_size: int = 128,
) -> Dict[str, float]:
    """Evaluate NLL & PPL on a token sequence starting from strictly ZERO state (H=0, conv=0)."""
    states = base.init_gpu_states(device, include_xi=False)
    toks_t = torch.tensor(toks, dtype=torch.long, device=device)
    T = len(toks) - 1
    loss_sum = 0.0
    for s in range(0, T, chunk_size):
        e = min(T, s + chunk_size)
        logits = forward_chunk_eval_1b(toks_t[s:e], model, states, ads=ads, ads_slow=ads_slow)
        loss_sum += float(F.cross_entropy(logits, toks_t[s + 1 : e + 1], reduction="sum").item())
    nll = loss_sum / float(T)
    return {"nll": round(nll, 5), "ppl": round(math.exp(min(nll, 50.0)), 3)}


@torch.no_grad()
def score_needle_from_state(
    needle: NeedleFact,
    prompt_ids: Sequence[int],
    model: Dict[str, Any],
    init_states: List[Dict[str, torch.Tensor]],
    device: torch.device,
    ads: Optional[List[RightActionValueLoRA]] = None,
    ads_slow: Optional[List[RightActionValueLoRA]] = None,
) -> Dict[str, Any]:
    """Score a single needle given an explicit initial state snapshot (cloned, non-mutating)."""
    states = [{"conv": st["conv"].clone(), "H": st["H"].clone()} for st in init_states]
    full_ids = list(prompt_ids) + list(needle.answer_ids)
    inp = torch.tensor(full_ids[:-1], dtype=torch.long, device=device)
    tgt = torch.tensor(full_ids[1:], dtype=torch.long, device=device)

    logits = forward_chunk_eval_1b(inp, model, states, ads=ads, ads_slow=ads_slow)
    ans_len = len(needle.answer_ids)
    ans_logits = logits[-ans_len:]  # [ans_len, V]
    ans_tgt = tgt[-ans_len:]        # [ans_len]

    ans_nll = float(F.cross_entropy(ans_logits, ans_tgt, reduction="mean").item())
    preds = ans_logits.argmax(dim=-1)
    exact_match = bool(torch.equal(preds, ans_tgt))
    first_match = bool(int(preds[0].item()) == int(ans_tgt[0].item()))

    probs0 = F.softmax(ans_logits[0], dim=-1)
    tgt0 = int(ans_tgt[0].item())
    first_prob = float(probs0[tgt0].item())
    first_rank = int((ans_logits[0] > ans_logits[0, tgt0]).sum().item()) + 1

    return {
        "needle_id": needle.needle_id,
        "exact_match": exact_match,
        "first_match": first_match,
        "ans_nll": round(ans_nll, 5),
        "first_prob": round(first_prob, 6),
        "first_rank": first_rank,
        "pred_first_id": int(preds[0].item()),
        "tgt_first_id": tgt0,
    }


@torch.no_grad()
def evaluate_post_reset_full(
    single_needles: Sequence[NeedleFact],
    multi_needles: Sequence[NeedleFact],
    early_stream_toks: Sequence[int],
    wikitext_toks: Sequence[int],
    model: Dict[str, Any],
    device: torch.device,
    ads: Optional[List[RightActionValueLoRA]] = None,
    ads_slow: Optional[List[RightActionValueLoRA]] = None,
) -> Dict[str, Any]:
    """Comprehensive post-reset evaluation starting strictly from ZERO recurrent state (H=0, conv=0)."""
    zero_states = base.init_gpu_states(device, include_xi=False)

    def eval_group(needles: Sequence[NeedleFact]) -> Dict[str, Any]:
        exact_rows = []
        para_rows = []
        for nd in needles:
            exact_rows.append(
                score_needle_from_state(nd, nd.exact_prompt_ids, model, zero_states, device, ads=ads, ads_slow=ads_slow)
            )
            para_rows.append(
                score_needle_from_state(nd, nd.para_prompt_ids, model, zero_states, device, ads=ads, ads_slow=ads_slow)
            )

        def agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            if not rows:
                return {}
            return {
                "n": len(rows),
                "exact_match_pct": round(100.0 * float(np.mean([r["exact_match"] for r in rows])), 1),
                "first_match_pct": round(100.0 * float(np.mean([r["first_match"] for r in rows])), 1),
                "mean_ans_nll": round(float(np.mean([r["ans_nll"] for r in rows])), 4),
                "mean_first_prob": round(float(np.mean([r["first_prob"] for r in rows])), 5),
                "median_first_rank": float(np.median([r["first_rank"] for r in rows])),
                "top5_pct": round(100.0 * float(np.mean([r["first_rank"] <= 5 for r in rows])), 1),
                "per_needle": rows,
            }

        return {"exact_prompt": agg(exact_rows), "para_prompt": agg(para_rows)}

    s_res = eval_group(single_needles)
    m_res = eval_group(multi_needles)
    early_res = evaluate_nll_from_zero_state(early_stream_toks, model, device, ads=ads, ads_slow=ads_slow)
    wiki_res = evaluate_nll_from_zero_state(wikitext_toks, model, device, ads=ads, ads_slow=ads_slow)

    return {
        "single_1x_needles": s_res,
        "early_multi_needles": m_res,
        "early_stream_2k": early_res,
        "wikitext2_4k": wiki_res,
    }


# =============================================================================
# Finite SSM State Ceiling Profiler (In-Context Un-Reset Decay Curve)
# =============================================================================

@torch.no_grad()
def measure_frozen_in_context_decay(
    needles: Sequence[NeedleFact],
    distractor_toks: Sequence[int],
    lags: Sequence[int],
    model: Dict[str, Any],
    device: torch.device,
    *,
    isolated_single_needle: bool = False,
) -> Dict[str, Any]:
    """Measure frozen 48L Mamba-2-1.3B in-context (un-reset) recall vs distractor distance + hard reset."""
    eval_needles = [needles[0]] if isolated_single_needle else list(needles)
    prefix_ids: List[int] = []
    for nd in eval_needles:
        prefix_ids.extend(nd.statement_ids)

    states = base.init_gpu_states(device, include_xi=False)
    # Ingest all needle statements into H_t
    p_t = torch.tensor(prefix_ids, dtype=torch.long, device=device)
    for s in range(0, len(prefix_ids), 128):
        forward_chunk_eval_1b(p_t[s : min(len(prefix_ids), s + 128)], model, states)

    sorted_lags = sorted(set(int(x) for x in lags))
    max_lag = sorted_lags[-1]
    dist_t = torch.tensor(distractor_toks[:max_lag], dtype=torch.long, device=device)

    results: Dict[str, Any] = {}
    cur_lag = 0
    for target_lag in sorted_lags:
        if target_lag > cur_lag:
            seg = dist_t[cur_lag:target_lag]
            for s in range(0, len(seg), 128):
                forward_chunk_eval_1b(seg[s : min(len(seg), s + 128)], model, states)
            cur_lag = target_lag

        ex_rows = [score_needle_from_state(nd, nd.exact_prompt_ids, model, states, device) for nd in eval_needles]
        pa_rows = [score_needle_from_state(nd, nd.para_prompt_ids, model, states, device) for nd in eval_needles]
        results[f"lag_{target_lag}"] = {
            "exact_match_pct": round(100.0 * float(np.mean([r["exact_match"] for r in ex_rows])), 1),
            "exact_nll": round(float(np.mean([r["ans_nll"] for r in ex_rows])), 4),
            "exact_prob": round(float(np.mean([r["first_prob"] for r in ex_rows])), 5),
            "para_match_pct": round(100.0 * float(np.mean([r["exact_match"] for r in pa_rows])), 1),
            "para_nll": round(float(np.mean([r["ans_nll"] for r in pa_rows])), 4),
        }

    # Hard reset state to zero
    zero_states = base.init_gpu_states(device, include_xi=False)
    ex_z = [score_needle_from_state(nd, nd.exact_prompt_ids, model, zero_states, device) for nd in eval_needles]
    pa_z = [score_needle_from_state(nd, nd.para_prompt_ids, model, zero_states, device) for nd in eval_needles]
    results["post_reset_zero"] = {
        "exact_match_pct": round(100.0 * float(np.mean([r["exact_match"] for r in ex_z])), 1),
        "exact_nll": round(float(np.mean([r["ans_nll"] for r in ex_z])), 4),
        "exact_prob": round(float(np.mean([r["first_prob"] for r in ex_z])), 5),
        "para_match_pct": round(100.0 * float(np.mean([r["exact_match"] for r in pa_z])), 1),
        "para_nll": round(float(np.mean([r["ans_nll"] for r in pa_z])), 4),
    }
    return results


# =============================================================================
# Online Diagonal Fisher (EWC Anchor) Computation on Calibration English Text
# =============================================================================

def compute_english_fisher_diagonal_1b(
    calib_toks: Sequence[int],
    model: Dict[str, Any],
    ads_template: List[RightActionValueLoRA],
    device: torch.device,
    *,
    window: int = 32,
    fisher_power: float = 0.5,
    fisher_clip: float = 20.0,
) -> List[torch.Tensor]:
    """Compute tempered diagonal empirical Fisher F_l = E[(dL/dA_r)^2]^p at A_r = 0 on calibration text.

    Strictly O(L * M * P * r) (~24 MiB total at 1.3B, O(1) in T), zero stored replay tokens!
    Uses exact same Stitch-w32 graph so Fisher curvature matches the online gradient geometry.
    Tempering (`fisher_power=0.5`, i.e. RMS gradient sensitivity) + upper clipping prevents
    extreme heavy-tailed outliers (max raw F ~ 5,000x mean) from breaking optimization while
    normalizing mean(F_tilde) = 1.0 across all parameters.
    """
    T_cal = ((len(calib_toks) - 1) // window) * window
    toks_t = torch.tensor(calib_toks[: T_cal + 1], dtype=torch.long, device=device)

    # Clone adapters at A_r = 0 with identical B_r
    ads_cal = base.build_adapters(
        seed=0, device=device, rank=ads_template[0].rank, alpha=ads_template[0].alpha, init_A_std=0.0, require_A_grad=True
    )
    with torch.no_grad():
        for ac, at in zip(ads_cal, ads_template):
            ac.B_r.copy_(at.B_r)
            ac.A_r.zero_()

    states = base.init_gpu_states(device, include_xi=True, rank=ads_template[0].rank)
    fisher = [torch.zeros_like(ad.A_r) for ad in ads_cal]
    n_chunks = max(1, T_cal // window)

    for s in range(0, T_cal, window):
        for ad in ads_cal:
            ad.A_r.grad = None
        inp = toks_t[s : s + window]
        tgt = toks_t[s + 1 : s + window + 1]
        logits = forward_chunk_stitch_unified(inp, model, states, ads_cal, ads_slow=None)
        loss = F.cross_entropy(logits, tgt, reduction="mean")
        loss.backward()
        with torch.no_grad():
            for l, ad in enumerate(ads_cal):
                if ad.A_r.grad is not None:
                    fisher[l].add_(ad.A_r.grad.square())
            for stl in states:
                stl["H"] = stl["H"].detach()
                stl["conv"] = stl["conv"].detach()
                stl["Xi"] = stl["Xi"].detach()

    with torch.no_grad():
        for f in fisher:
            f.div_(float(n_chunks))
            if fisher_power != 1.0:
                f.clamp_min_(0.0).pow_(fisher_power)
        # Normalize so mean across all parameters is 1.0, then optionally clip extreme tail and renormalize
        tot_sum = sum(float(f.sum().item()) for f in fisher)
        tot_n = sum(f.numel() for f in fisher)
        mean_f = max(tot_sum / float(tot_n), 1e-12)
        for f in fisher:
            f.div_(mean_f)
        if fisher_clip > 0.0:
            for f in fisher:
                f.clamp_(min=0.0, max=fisher_clip)
            tot_sum2 = sum(float(f.sum().item()) for f in fisher)
            mean_f2 = max(tot_sum2 / float(tot_n), 1e-12)
            for f in fisher:
                f.div_(mean_f2)

    del ads_cal, states, toks_t
    return fisher


# =============================================================================
# Unified Stitch-w Forward (Supports Single A_r OR Shared-Xi Fast+Slow CLS!)
# =============================================================================

def forward_chunk_stitch_unified(
    inp_ids: torch.Tensor,
    model: Dict[str, Any],
    states: List[Dict[str, torch.Tensor]],
    ads: List[RightActionValueLoRA],
    ads_slow: Optional[List[RightActionValueLoRA]] = None,
) -> torch.Tensor:
    """Exact differentiable chunkwise Mamba-2 forward WITH boundary-stitched Xi_t.

    When `ads_slow` is provided (CLS Fast/Slow mode), BOTH `A_fast = ads[l].A_r` and
    `A_slow = ads_slow[l].A_r` share the EXACT same frozen `B_r` and EXACT same `Xi_t`
    (zero extra trace RAM!), because:
        A_eff = A_fast + A_slow  ==>  H_init = H_prev + (A_eff - A_eff.detach()) @ Xi_prev
    """
    spec = r3.SPEC_1B
    d_inner, conv_dim, M, P, K = spec["d_inner"], spec["conv_dim"], spec["M"], spec["P"], spec["K"]
    C = inp_ids.shape[0]
    h = model["embedding"][inp_ids].float()
    res: Optional[torch.Tensor] = None

    for l, lw in enumerate(model["layers"]):
        stl = states[l]
        ad = ads[l]
        res = h if res is None else (res + h)
        x = base.rms_norm_fp32(res, lw["norm_w"])
        zxbcdt = F.linear(x.to(torch.bfloat16), lw["in_proj_w"])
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

        if ads_slow is not None:
            ad_s = ads_slow[l]
            A_eff = ad.A_r + ad_s.A_r
            z_x = (x @ ad.B_r.T) * (ad.alpha / float(ad.rank))  # [C, r], differentiable in x!
            dv = (z_x @ A_eff.reshape(d_inner, ad.rank).T).view(C, M, P)
            x_write = x_conv + dv
            H_init = stl["H"].detach() + torch.matmul(A_eff - A_eff.detach(), stl["Xi"].detach())
        else:
            x_write = x_conv + ad(x)
            H_init = stl["H"].detach() + torch.matmul(ad.A_r - ad.A_r.detach(), stl["Xi"].detach())

        dt = F.softplus(dt_in + lw["dt_bias"])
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
        h = F.linear(y_gated.to(torch.bfloat16), lw["out_proj_w"]).float()

    h_f = base.rms_norm_fp32(res + h, model["norm_f"])
    return F.linear(h_f.to(torch.bfloat16), model["lm_head"]).float()


# =============================================================================
# Unified Streaming Runner (Baselines + Consolidation Mechanisms)
# =============================================================================

def run_infinite_stream_1b(
    toks: Sequence[int],
    model: Dict[str, Any],
    arm: str,
    lr: float,
    seed: int,
    device: torch.device,
    *,
    rank: int = 8,
    alpha: float = 8.0,
    window: int = 32,
    accum: int = 32,
    grad_clip: float = 5.0,
    weight_decay: float = 0.0,
    # Decoupled Fisher EWC / orthogonal trust region (strictly post-step, NEVER corrupts Adam or grad_clip!)
    ewc_lambda: float = 0.0,           # Proximal Fisher shrinkage rate per step: A <- A / (1 + ewc_lambda * F)
    fisher_gate_gamma: float = 0.0,    # Orthogonal trust-region step gating: dA <- dA / (1 + gamma * F)
    fisher_diag: Optional[List[torch.Tensor]] = None,
    xi_staleness_beta: float = 0.0,
    surprise_power: float = 0.0,
    surprise_thresh: float = 0.0,
    # Fast/Slow CLS hyperparameters
    cls_slow_lr_mult: float = 0.25,
    cls_fast_wd: float = 0.05,
    cls_slow_wd: float = 0.001,
    cls_slow_surprise_thresh: float = 0.0,
    # Optional periodic reset during streaming (0 = un-reset)
    reset_every: int = 0,
    # Optional surprise-triggered active-window consolidation (strictly O(1) rolling ring buffer, zero replay!)
    surprise_cons_steps: int = 0,
    surprise_cons_tau: float = 7.0,
    surprise_cons_lr: float = 3.0e-3,
    surprise_cons_target: str = "slow",      # "slow" (for stitch_cls) or "main" (for stitch_w32)
    surprise_cons_ring_len: int = 64,        # O(1) active rolling window covering chunk-boundary needles
    surprise_cons_hi_weight: float = 3.0,    # Upweight surprised tokens while anchoring all window tokens
    surprise_cons_oracle_spans: Optional[Sequence[Tuple[int, int]]] = None,  # Optional diagnostic upper-bound mask
    # Optional mid-stream evaluation callback: fn(tok_done, ads, ads_slow)
    checkpoint_toks: Optional[Sequence[int]] = None,
    checkpoint_fn: Optional[Any] = None,
    return_adapters: bool = True,
) -> Dict[str, Any]:
    """Run a long 32k-64k+ token online adaptation stream on 48L Mamba-2-1.3B.

    Supported arms:
      - "frozen":         Zero adaptation
      - "d0_online":      Instantaneous spatial-only LoRA
      - "rightlora_0hop": Paper 2 0-hop RightLoRA (persistent Xi_t)
      - "tbptt_w32":      Truncated BPTT window=32 (no Xi_t)
      - "stitch_w32":     RightLoRA-Stitch-w32 (with optional weight_decay, ewc_lambda, xi_staleness_beta, surprise_power)
      - "stitch_cls":     Fast/Slow multi-timescale Stitch-w32 sharing exact same B_r and Xi_t (zero extra trace RAM!)
    """
    T_actual = len(toks) - 1
    assert T_actual % accum == 0 and accum % window == 0
    r3.clear_gpu(device)
    torch.cuda.reset_peak_memory_stats(device)

    toks_t = torch.tensor(toks, dtype=torch.long, device=device)
    losses_gpu = torch.empty((T_actual,), dtype=torch.float32, device=device)

    ads: Optional[List[RightActionValueLoRA]] = None
    ads_slow: Optional[List[RightActionValueLoRA]] = None
    opt: Optional[torch.optim.Optimizer] = None
    opt_slow: Optional[torch.optim.Optimizer] = None

    include_xi = arm in ("rightlora_0hop", "stitch_w32", "stitch_cls")
    states = base.init_gpu_states(device, include_xi=include_xi, rank=rank)

    if arm != "frozen":
        req_grad = arm in ("tbptt_w32", "stitch_w32", "stitch_cls")
        ads = base.build_adapters(
            seed=seed, device=device, rank=rank, alpha=alpha, init_A_std=0.0, require_A_grad=req_grad
        )
        opt = torch.optim.Adam([ad.A_r for ad in ads], lr=lr)

    if arm == "stitch_cls":
        ads_slow = base.build_adapters(
            seed=seed, device=device, rank=rank, alpha=alpha, init_A_std=0.0, require_A_grad=True
        )
        with torch.no_grad():
            for a_f, a_s in zip(ads, ads_slow):
                a_s.B_r.copy_(a_f.B_r)
                a_s.A_r.zero_()
        opt_slow = torch.optim.Adam([ad.A_r for ad in ads_slow], lr=lr * cls_slow_lr_mult)

    n_sub = accum // window
    ema_loss = 3.0  # Running baseline NLL for surprise gating
    norm_trace: List[Dict[str, float]] = []
    ckpt_set = set(int(x) for x in checkpoint_toks) if checkpoint_toks is not None else set()
    checkpoints_out: Dict[str, Any] = {}
    cons_chunks_triggered = 0
    cons_tokens_triggered = 0
    total_chunks = 0

    opt_cons: Optional[torch.optim.Optimizer] = None
    if surprise_cons_steps > 0 and arm in ("stitch_w32", "stitch_cls"):
        cons_ads = ads_slow if (arm == "stitch_cls" and ads_slow is not None and surprise_cons_target == "slow") else ads
        opt_cons = torch.optim.Adam([ad.A_r for ad in cons_ads], lr=surprise_cons_lr)

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for s in range(0, T_actual, accum):
        total_chunks += 1
        if reset_every > 0 and s > 0 and (s % reset_every == 0):
            reset_states_inplace(states)

        if arm == "frozen":
            with torch.no_grad():
                for sub in range(n_sub):
                    ws = s + sub * window
                    we = ws + window
                    logits_w = base.forward_chunk_frozen(toks_t[ws:we], model, states)
                    losses_gpu[ws:we] = F.cross_entropy(logits_w, toks_t[ws + 1 : we + 1], reduction="none")
            continue

        assert ads is not None and opt is not None
        opt.zero_grad(set_to_none=True)
        if opt_slow is not None:
            opt_slow.zero_grad(set_to_none=True)

        chunk_l_det: Optional[torch.Tensor] = None
        if arm in ("rightlora_0hop", "d0_online"):
            mode = "xi" if arm == "rightlora_0hop" else "d0"
            g_acc = [torch.zeros_like(ad.A_r) for ad in ads]
            for sub in range(n_sub):
                ws = s + sub * window
                we = ws + window
                logits_w, holders = base.forward_chunk_online(toks_t[ws:we], model, states, ads, mode=mode)
                l_vec = F.cross_entropy(logits_w, toks_t[ws + 1 : we + 1], reduction="none")
                losses_gpu[ws:we] = l_vec.detach()
                (l_vec.sum() / float(accum)).backward()
                with torch.no_grad():
                    for l, h_list in enumerate(holders):
                        if h_list[0] is not None:
                            g_acc[l].add_(h_list[0])
            with torch.no_grad():
                for l, ad in enumerate(ads):
                    ad.A_r.grad = g_acc[l]
        elif arm == "tbptt_w32":
            for sub in range(n_sub):
                ws = s + sub * window
                we = ws + window
                logits_w = base.forward_chunk_tbptt(toks_t[ws:we], model, states, ads)
                l_vec = F.cross_entropy(logits_w, toks_t[ws + 1 : we + 1], reduction="none")
                losses_gpu[ws:we] = l_vec.detach()
                (l_vec.sum() / float(accum)).backward()
                for stl in states:
                    stl["H"] = stl["H"].detach()
                    stl["conv"] = stl["conv"].detach()
        elif arm in ("stitch_w32", "stitch_cls"):
            chunk_nll_sum = 0.0
            l_det_parts: List[torch.Tensor] = []
            for sub in range(n_sub):
                ws = s + sub * window
                we = ws + window
                logits_w = forward_chunk_stitch_unified(toks_t[ws:we], model, states, ads, ads_slow=ads_slow)
                l_vec = F.cross_entropy(logits_w, toks_t[ws + 1 : we + 1], reduction="none")
                l_det = l_vec.detach()
                losses_gpu[ws:we] = l_det
                l_det_parts.append(l_det)
                chunk_nll_sum += float(l_det.sum().item())

                if surprise_power > 0.0:
                    # Per-token surprise weighting (normalized to mean 1 over high-surprise tokens, capped)
                    ratio = (l_det / max(ema_loss, 0.5)).clamp(min=0.25, max=4.0)
                    weights = ratio.pow(surprise_power)
                    if surprise_thresh > 0.0:
                        weights = torch.where(l_det > surprise_thresh * ema_loss, weights, torch.zeros_like(weights))
                    obj = (l_vec * weights).sum() / float(accum)
                elif surprise_thresh > 0.0:
                    mask_s = (l_det > surprise_thresh * ema_loss).float()
                    obj = (l_vec * mask_s).sum() / float(accum)
                else:
                    obj = l_vec.sum() / float(accum)

                if obj.requires_grad:
                    obj.backward()

                for stl in states:
                    stl["H"] = stl["H"].detach()
                    stl["conv"] = stl["conv"].detach()
                    stl["Xi"] = stl["Xi"].detach()

            chunk_l_det = torch.cat(l_det_parts, dim=0)
            chunk_mean_nll = chunk_nll_sum / float(accum)
            if s == 0:
                ema_loss = chunk_mean_nll
            else:
                ema_loss = 0.98 * ema_loss + 0.02 * chunk_mean_nll
        else:
            raise ValueError(f"Unknown arm: {arm}")

        # In CLS mode, optionally surprise-gate the slow adapter's gradient based on chunk surprise
        if arm == "stitch_cls" and ads_slow is not None and cls_slow_surprise_thresh > 0.0:
            if chunk_mean_nll < cls_slow_surprise_thresh * ema_loss:
                with torch.no_grad():
                    for ad_s in ads_slow:
                        if ad_s.A_r.grad is not None:
                            ad_s.A_r.grad.zero_()

        # Global L2 gradient clip (fair across all arms — strictly on data gradients, NEVER EWC!)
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

            if ads_slow is not None:
                tot_sq_s = torch.zeros((), dtype=torch.float32, device=device)
                for ad_s in ads_slow:
                    if ad_s.A_r.grad is not None:
                        tot_sq_s.add_(ad_s.A_r.grad.square().sum())
                gnorm_s = math.sqrt(float(tot_sq_s.item()))
                sc_s = min(1.0, grad_clip / (gnorm_s + 1e-12))
                for ad_s in ads_slow:
                    if ad_s.A_r.grad is not None:
                        ad_s.A_r.grad.mul_(sc_s)

        # Record pre-step weights when needed for Fisher orthogonal trust-region gating or Xi-staleness damping
        need_prev_main = (xi_staleness_beta > 0.0 and include_xi) or (
            fisher_gate_gamma > 0.0 and fisher_diag is not None and ads_slow is None
        )
        need_prev_slow = ads_slow is not None and (
            (xi_staleness_beta > 0.0 and include_xi)
            or (fisher_gate_gamma > 0.0 and fisher_diag is not None)
        )
        if need_prev_main:
            prev_A = [ad.A_r.detach().clone() for ad in ads]
        if need_prev_slow:
            prev_A_slow = [ad_s.A_r.detach().clone() for ad_s in ads_slow]

        opt.step()
        opt.zero_grad(set_to_none=True)

        if opt_slow is not None and cls_slow_lr_mult > 0.0:
            opt_slow.step()
            opt_slow.zero_grad(set_to_none=True)
        elif opt_slow is not None:
            opt_slow.zero_grad(set_to_none=True)

        # Post-step decoupled regularizers (strictly decoupled from Adam moments and grad_clip!)
        with torch.no_grad():
            # 1. Orthogonal Fisher trust-region step gating: dA <- dA / (1 + gamma * F_tilde)
            if fisher_gate_gamma > 0.0 and fisher_diag is not None:
                if arm == "stitch_cls" and ads_slow is not None:
                    for l, ad_s in enumerate(ads_slow):
                        da = ad_s.A_r - prev_A_slow[l]
                        ad_s.A_r.copy_(prev_A_slow[l] + da / (1.0 + fisher_gate_gamma * fisher_diag[l]))
                else:
                    for l, ad in enumerate(ads):
                        da = ad.A_r - prev_A[l]
                        ad.A_r.copy_(prev_A[l] + da / (1.0 + fisher_gate_gamma * fisher_diag[l]))

            # 2. Decoupled proximal L2 anchor toward 0 (AdamW-style)
            if arm == "stitch_cls" and ads_slow is not None:
                if cls_fast_wd > 0.0:
                    f_decay = max(0.0, 1.0 - cls_fast_wd)
                    for ad in ads:
                        ad.A_r.mul_(f_decay)
                if cls_slow_wd > 0.0:
                    s_decay = max(0.0, 1.0 - cls_slow_wd)
                    for ad_s in ads_slow:
                        ad_s.A_r.mul_(s_decay)
            elif weight_decay > 0.0:
                decay = max(0.0, 1.0 - weight_decay)
                for ad in ads:
                    ad.A_r.mul_(decay)

            # 3. Decoupled proximal Fisher EWC anchor: A <- A / (1 + ewc_lambda * F_tilde)
            #    Strictly contractive in (0, 1], leaves English-orthogonal directions (F ~ 0) undecayed!
            if ewc_lambda > 0.0 and fisher_diag is not None:
                target_ads = ads_slow if (arm == "stitch_cls" and ads_slow is not None) else ads
                for l, ad_t in enumerate(target_ads):
                    ad_t.A_r.div_(1.0 + ewc_lambda * fisher_diag[l])

            # 4. Optional Xi-staleness damping: damp Xi_t proportional to effective step change ||dA_eff||_F
            if xi_staleness_beta > 0.0 and include_xi:
                for l, ad in enumerate(ads):
                    if ads_slow is not None:
                        da_eff = (ad.A_r - prev_A[l]) + (ads_slow[l].A_r - prev_A_slow[l])
                    else:
                        da_eff = ad.A_r - prev_A[l]
                    da_norm = float(da_eff.norm().item())
                    damp = math.exp(-xi_staleness_beta * da_norm)
                    states[l]["Xi"].mul_(damp)

        # Optional active-window local consolidation (strictly O(1) rolling window, zero replay of past stream!)
        if surprise_cons_steps > 0 and opt_cons is not None and chunk_l_det is not None:
            ring_s = max(0, s + accum - max(accum, int(surprise_cons_ring_len)))
            ring_e = s + accum
            ring_len = ring_e - ring_s

            trigger_cons = False
            n_hi = 0
            w_ring = torch.ones((ring_len,), dtype=torch.float32, device=device)

            if surprise_cons_oracle_spans is not None:
                # Diagnostic oracle upper-bound mode: trigger ONCE when a target span's final token is in tgt_c
                for sp_s, sp_e in surprise_cons_oracle_spans:
                    if s < (sp_e - 1) <= s + accum:
                        trigger_cons = True
                        lo = max(0, sp_s - ring_s)
                        hi = min(ring_len, (sp_e - 1) - ring_s)
                        if hi > lo:
                            w_ring[lo:hi] = float(surprise_cons_hi_weight)
                            n_hi += hi - lo
            else:
                # 100% unsupervised trigger: requires BOTH chunk-level surprise spike or extreme token surprise
                hi_mask_chunk = chunk_l_det > surprise_cons_tau
                n_hi = int(hi_mask_chunk.sum().item())
                if n_hi > 0:
                    trigger_cons = True
                    # Anchor ALL tokens in the O(1) rolling window (weight 1.0) + upweight surprised tail tokens
                    # so A_cons learns contextual binding instead of degenerate outlier-only token spamming!
                    w_ring[-accum:] = torch.where(
                        hi_mask_chunk,
                        torch.full((accum,), float(surprise_cons_hi_weight), device=device),
                        torch.ones((accum,), device=device),
                    )

            if trigger_cons:
                cons_chunks_triggered += 1
                cons_tokens_triggered += n_hi
                cons_ads = ads_slow if (arm == "stitch_cls" and ads_slow is not None and surprise_cons_target == "slow") else ads
                inp_c = toks_t[ring_s:ring_e]
                tgt_c = toks_t[ring_s + 1 : ring_e + 1]
                w_norm = w_ring / w_ring.sum().clamp_min(1e-6)
                for _ in range(surprise_cons_steps):
                    opt_cons.zero_grad(set_to_none=True)
                    tmp_states = base.init_gpu_states(device, include_xi=False)
                    # Differentiable forward strictly from H=0, conv=0 on active O(1) rolling window!
                    logits_c = base.forward_chunk_tbptt(inp_c, model, tmp_states, cons_ads)
                    l_vec_c = F.cross_entropy(logits_c, tgt_c, reduction="none")
                    l_c = (l_vec_c * w_norm).sum()
                    l_c.backward()
                    with torch.no_grad():
                        tot_sq_c = torch.zeros((), dtype=torch.float32, device=device)
                        for ad_c in cons_ads:
                            if ad_c.A_r.grad is not None:
                                tot_sq_c.add_(ad_c.A_r.grad.square().sum())
                        gn_c = math.sqrt(float(tot_sq_c.item()))
                        sc_c = min(1.0, grad_clip / (gn_c + 1e-12))
                        for ad_c in cons_ads:
                            if ad_c.A_r.grad is not None:
                                ad_c.A_r.grad.mul_(sc_c)
                        if fisher_gate_gamma > 0.0 and fisher_diag is not None:
                            prev_c = [ad_c.A_r.detach().clone() for ad_c in cons_ads]
                    opt_cons.step()
                    opt_cons.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        if fisher_gate_gamma > 0.0 and fisher_diag is not None:
                            for l, ad_c in enumerate(cons_ads):
                                da_c = ad_c.A_r - prev_c[l]
                                ad_c.A_r.copy_(prev_c[l] + da_c / (1.0 + fisher_gate_gamma * fisher_diag[l]))
                        if ewc_lambda > 0.0 and fisher_diag is not None:
                            for l, ad_c in enumerate(cons_ads):
                                ad_c.A_r.div_(1.0 + ewc_lambda * fisher_diag[l])
                    del tmp_states

        # Log norm snapshot every 4,096 tokens
        tok_done = s + accum
        if tok_done % 4096 == 0 or tok_done == T_actual:
            with torch.no_grad():
                max_a = max(float(ad.A_r.abs().max().item()) for ad in ads)
                frob_a = math.sqrt(sum(float(ad.A_r.square().sum().item()) for ad in ads))
                entry = {"tok": tok_done, "max_abs_A": round(max_a, 5), "frob_A": round(frob_a, 4)}
                if ads_slow is not None:
                    frob_s = math.sqrt(sum(float(ad_s.A_r.square().sum().item()) for ad_s in ads_slow))
                    entry["frob_A_slow"] = round(frob_s, 4)
                norm_trace.append(entry)

        if checkpoint_fn is not None and tok_done in ckpt_set:
            checkpoints_out[str(tok_done)] = checkpoint_fn(tok_done, ads, ads_slow)

    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)

    lc = losses_gpu.detach().cpu().numpy().astype(np.float64)
    q = T_actual // 4
    o = T_actual // 8
    h = T_actual // 2
    overall_nll = float(lc.mean())
    q_nlls = [float(lc[i * q : (i + 1) * q].mean()) for i in range(4)]
    oct_nlls = [round(float(lc[i * o : (i + 1) * o].mean()), 4) for i in range(8)]

    res_dict: Dict[str, Any] = {
        "arm": arm,
        "T": T_actual,
        "lr": lr,
        "overall_nll": round(overall_nll, 5),
        "overall_ppl": round(math.exp(min(overall_nll, 50.0)), 3),
        "h1_nll": round(float(lc[:h].mean()), 5),
        "h2_nll": round(float(lc[h:].mean()), 5),
        "q_nlls": [round(x, 5) for x in q_nlls],
        "q4_ppl": round(math.exp(min(q_nlls[3], 50.0)), 3),
        "octile_nlls": oct_nlls,
        "wall_s": round(wall_s, 2),
        "tok_s": round(T_actual / max(wall_s, 1e-6), 1),
        "peak_alloc_mib": round(peak_alloc_mib, 2),
        "peak_res_mib": round(peak_res_mib, 2),
        "finite": bool(np.isfinite(lc).all()),
        "norm_trace": norm_trace,
        "cons_stats": {
            "chunks_triggered": cons_chunks_triggered,
            "total_chunks": total_chunks,
            "chunk_trigger_pct": round(100.0 * cons_chunks_triggered / max(1, total_chunks), 2),
            "tokens_triggered": cons_tokens_triggered,
            "token_trigger_pct": round(100.0 * cons_tokens_triggered / max(1, T_actual), 2),
        },
        "checkpoints": checkpoints_out,
    }

    del states, opt, opt_slow, opt_cons, toks_t, losses_gpu
    if return_adapters:
        res_dict["_ads"] = ads
        res_dict["_ads_slow"] = ads_slow
    else:
        del ads, ads_slow
        r3.clear_gpu(device)
    return res_dict

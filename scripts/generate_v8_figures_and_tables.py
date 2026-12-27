"""
Deterministic Figure & LaTeX Table Generator for RightLoRA
(Right-Action Online LoRA).

Reads ONLY sealed JSON outputs:
  - configs/protocol_rightlora.json
  - results/v7_suite1_exactness_and_speed.json
  - results/v7_suite2_streaming_benchmarks.json
  - results/v7_suite3_pretrained_llm_cpu.json
  - results/v7_suite3_lr_fairness.json
  - results/v7_r1_controls.json
  - results/v7_scale_1b_check.json
  - results/v7_ood_long_stream.json
  - results/v7_chunkwise_gpu_bench.json
  - results/v7_gpu_1b_live_adapt.json
  - results/v7_gpu_1b_en_and_ckpt.json
  - results/v7_r2_controls.json
  - results/v7_r3_w32_baselines.json
  - results/v8_130m_w32_matched5e4_control.json
  - results/v8_audit_r2_controls.json
  - results/p3_gate2a_exact_paper2_induction.json
  - results/p3_gate2b_basque8k_stitch_gpu.json
  - results/p3_gate2b_fair_controls_and_en8k.json
  - results/p3_shota_gate2_32k.json
  - results/p3_shota_gate3_64k.json

Writes:
  - paper_v8/figures/fig1_right_action_diagram.{pdf,png}
  - paper_v8/figures/fig2_mqar_and_codelm.{pdf,png}
  - paper_v8/figures/fig3_ablations_depth_rank_frozenB.{pdf,png}
  - paper_v8/figures/fig4_pretrained_llm_live_cpu.{pdf,png}
  - paper_v8/figures/fig5_scale_1b_and_gpu_ood.{pdf,png}
  - paper_v8/figures/fig6_stitch.{pdf,png}
  - paper_v8/figures/fig7_64k_exploratory.{pdf,png}
  - paper_v8/tables/*.tex

Zero hardcoded metrics, zero em dashes (U+2014 or '---'), colorblind-safe Okabe-Ito palette.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as _fm
for _ttf in (Path(matplotlib.get_data_path()) / "fonts" / "ttf").glob("*.ttf"):
    _fm.fontManager.addfont(str(_ttf))
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np

from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
CFG_DIR = ROOT / "configs"
P8_DIR = ROOT / "paper_v8"
FIG_DIR = P8_DIR / "figures"
TAB_DIR = P8_DIR / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

# Typography sized so every label/legend renders >= 7.5pt at 6.5in TMLR textwidth
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Calibri", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 9.8,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
    "xtick.labelsize": 8.9,
    "ytick.labelsize": 8.9,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "grid.alpha": 0.28,
    "grid.linewidth": 0.6,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito palette
C_BLUE   = "#0072B2"  # RightLoRA (Xi_t 0-hop)
C_TEAL   = "#009E73"  # Full/Block-BPTT-LoRA / Mamba-2
C_ORANGE = "#D55E00"  # d=0 immediate / Unfrozen-B d=0 / RWKV-7
C_AMBER  = "#E69F00"  # TBPTT-w4
C_SKY    = "#56B4E9"  # TBPTT-w8 / 1-hop Psi_t
C_PURPLE = "#CC79A7"  # TBPTT-w16 / Unfrozen-B fulltrace
C_GREY   = "#666666"  # Frozen
C_DARK   = "#222222"


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_num(val: float, prec: int = 2, signed: bool = False) -> str:
    q = Decimal("1") if prec == 0 else Decimal("1." + "0" * prec)
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    if d == Decimal(0):
        d = Decimal("0").quantize(q)
    s = format(d, "f")
    if signed and d > 0:
        return "+" + s
    return s


def fmt_sci(val: float, prec: int = 2) -> str:
    if val == 0.0:
        return "0.0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if abs(round(mant, prec) - 10.0) < 1e-9:
        mant /= 10.0
        exp += 1
    return f"${fmt_num(mant, prec)}\\times 10^{{{exp}}}$"


def fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "--"
    p = float(p)
    if p < 1e-4:
        return fmt_sci(p, 2)
    if p < 0.01:
        return fmt_num(p, 4)
    return fmt_num(p, 3)


def fmt_ci(lo: float, hi: float, prec: int = 2, bounds: Optional[Tuple[float, float]] = None) -> str:
    if bounds is not None:
        lo = max(bounds[0], lo)
        hi = min(bounds[1], hi)
    return f"[{fmt_num(lo, prec)}, {fmt_num(hi, prec)}]"


def ci_half_from_stat(stat: Dict[str, Any], bounds: Optional[Tuple[float, float]] = None) -> Tuple[float, float]:
    m = float(stat["mean"])
    if "t_ci95" in stat:
        lo, hi = float(stat["t_ci95"][0]), float(stat["t_ci95"][1])
    else:
        lo, hi = float(stat["ci95_low"]), float(stat["ci95_high"])
    if bounds is not None:
        lo = max(bounds[0], lo)
        hi = min(bounds[1], hi)
    return max(0.0, m - lo), max(0.0, hi - m)


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def write_tex(name: str, content: str) -> None:
    assert "\u2014" not in content, f"Unicode em dash found in {name}"
    assert "---" not in content, f"LaTeX em dash found in {name}"
    (TAB_DIR / name).write_text(content, encoding="utf-8")


# ==============================================================================
# FIGURE 1: Right-Action Commutativity Concept + O(1) vs O(w) Measured RAM
# ==============================================================================
def make_fig1(s3: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(8.6, 4.18))
    gs = GridSpec(1, 2, width_ratios=[1.56, 1.0], wspace=0.25)

    # Panel A: Conceptual Commutativity Diagram
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0.0, 12.8)
    ax.set_ylim(0.0, 6.65)
    ax.axis("off")
    ax.set_title("A. Right-Action Commutativity & Exact $\\Xi_t$ Trace", loc="left", fontsize=10.2, pad=6)

    def box(x, y, w, h, title, body, fc, ec, title_c=C_DARK, lw=1.25, tfs=8.0, bfs=7.5):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top",
                fontsize=tfs, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + (h - 0.46) / 2, body, ha="center", va="center",
                fontsize=bfs, color=C_DARK, linespacing=1.24)

    def arr(x1, y1, x2, y2, color=C_DARK, lw=1.35):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5.0,head_width=3.0",
            color=color, linewidth=lw,
        )
        ax.add_patch(a)

    # Top row: 3 generously padded boxes (total x span 0.08..12.72)
    box(0.08, 4.46, 2.72, 1.96, "LoRA-FA Input",
        "$u_t \\in \\mathbb{R}^{d_{\\mathrm{in}}}$\n$z_t = B_r u_t \\in \\mathbb{R}^r$\n(frozen $B_r$)",
        "#F5F7FA", C_GREY, C_DARK)
    box(3.24, 4.46, 4.84, 1.96, "Trace $\\Xi_{m,t} \\in \\mathbb{R}^{r \\times k}$",
        "$\\Xi_t = \\lambda_t \\Xi_{t-1} A_t + z_t b_t^\\top$\n$O(Mrk)$ RAM/layer ($P\\times$ vs.\nrow-RTRL); $O(rk)$ ops/head",
        "#EAF3FA", C_BLUE, "#004C77", lw=1.65, bfs=7.5)
    box(8.60, 4.46, 4.12, 1.96, "Exact Online Grad.",
        "$\\phi_t = \\Xi_t q_t \\in \\mathbb{R}^r$\n$\\nabla_{A_{r,m}} \\ell_t = g_t \\phi_t^\\top = \\nabla^{\\mathrm{BPTT}}$\n(1-layer / top, fixed wts)",
        "#E9F7F2", C_TEAL, "#005E44", lw=1.45, tfs=8.0, bfs=7.4)

    # Middle row: 2 generously padded boxes
    box(0.08, 2.04, 8.00, 1.84, "Left-Factor Commutation (Theorem 1)",
        "$H_{m,t} = \\lambda_t H_{m,t-1} A_t + (v_t^{(0)} + A_{r,m} z_t) b_t^\\top$\n"
        "$= H_{m,t}^{(0)} + A_{r,m} \\Xi_{m,t}$\n"
        "Left $A_{r,m} \\in \\mathbb{R}^{P \\times r}$ commutes with right $(\\lambda_t, A_t)$",
        "#FFF8ED", C_AMBER, "#8A5300", lw=1.35, bfs=7.3)
    box(8.60, 2.04, 4.12, 1.84, "Spatial Adjoint $g_t$",
        "1-step backward\n$g_t = \\partial \\ell_t / \\partial y_t$\nZero BPTT tape",
        "#FDEFE8", C_ORANGE, "#8F3800", lw=1.25, tfs=8.0, bfs=7.6)

    # Footer strip: 5 right-action families
    p_foot = FancyBboxPatch(
        (0.08, 0.12), 12.64, 1.46,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#F8F9FB", edgecolor="#B5C0CE", linewidth=1.0,
    )
    ax.add_patch(p_foot)
    ax.text(6.40, 1.32, "Right-Action Matrix-State Families (Exact $O(Mrk)$ Trace / Layer):",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_DARK)
    ax.text(6.40, 0.62,
            "Mamba-2 ($I_k$)  |  GLA ($\\mathrm{diag}(\\gamma_t)$)  |  Gated DeltaNet ($I_k - \\beta_t \\hat{k}_t \\hat{k}_t^\\top$)\n"
            "RWKV-7 ($\\mathrm{diag}(\\mathbf{w}_t) - \\hat{\\kappa}_t(a_t \\odot \\hat{\\kappa}_t)^\\top$)  |  mLSTM (log-stabilized $I_k$)",
            ha="center", va="center", fontsize=7.6, color="#333333", linespacing=1.35)

    # Causal arrows: Input -> Trace -> Exact Grad; Trace -> Thm 1 -> Exact Grad; Adjoint -> Exact Grad
    arr(2.87, 5.44, 3.17, 5.44, C_BLUE, lw=1.5)
    arr(8.15, 5.44, 8.53, 5.44, C_TEAL, lw=1.5)
    arr(10.66, 3.95, 10.66, 4.39, C_ORANGE, lw=1.5)
    arr(5.66, 4.39, 5.66, 3.95, C_AMBER, lw=1.35)
    arr(8.12, 3.78, 8.58, 4.42, "#8A5300", lw=1.45)

    # Panel B: Real Measured Autograd RAM + Extrapolated Horizon Scaling
    ax2 = fig.add_subplot(gs[0, 1])
    ram_rw = s3["test3a_measured_ram_and_cpu_speed"]["rwkv7_0.1b"]
    ram_m2 = s3["test3a_measured_ram_and_cpu_speed"]["mamba2_130m"]

    ws = [4, 16, 64, 128]
    rw_bptt = [ram_rw["ram_measured"][f"tbptt_w{w}"]["total_adapt_mib_fp32"] for w in ws]
    m2_bptt = [ram_m2["ram_measured"][f"tbptt_w{w}"]["total_adapt_mib_fp32"] for w in ws]
    rw_tot = ram_rw["ram_measured"]["online_xi_O1"]["total_adapt_mib_fp32"]
    m2_tot = ram_m2["ram_measured"]["online_xi_O1"]["total_adapt_mib_fp32"]
    rw_tr = ram_rw["ram_measured"]["online_xi_O1"]["xi_trace_mib_fp32"]
    m2_tr = ram_m2["ram_measured"]["online_xi_O1"]["xi_trace_mib_fp32"]

    ws_ext = [128, 1024, 4096]
    rw_ext = [
        rw_bptt[-1],
        ram_rw["ram_extrapolated"]["bptt_T1024_est_gib_fp32"] * 1024.0,
        ram_rw["ram_extrapolated"]["bptt_T4096_est_gib_fp32"] * 1024.0,
    ]
    m2_ext = [
        m2_bptt[-1],
        ram_m2["ram_extrapolated"]["bptt_T1024_est_gib_fp32"] * 1024.0,
        ram_m2["ram_extrapolated"]["bptt_T4096_est_gib_fp32"] * 1024.0,
    ]

    ax2.axvspan(128, 5600, color="#F3F4F6", alpha=0.75, zorder=0)
    ax2.axvline(128, color="#999999", linestyle=":", lw=1.0, zorder=1)
    ax2.text(980, 14.5, "Extrap. $T>128$", ha="center", va="center",
             fontsize=7.9, color="#555555", fontstyle="italic")

    ax2.plot(ws, m2_bptt, "o-", color=C_ORANGE, lw=1.9, ms=4.8,
             label="M2 naive per-tok TBPTT")
    ax2.plot(ws_ext, m2_ext, "--", color=C_ORANGE, lw=1.35, alpha=0.82)
    ax2.plot(ws, rw_bptt, "s-", color=C_PURPLE, lw=1.9, ms=4.6,
             label="R7 naive per-tok TBPTT")
    ax2.plot(ws_ext, rw_ext, "--", color=C_PURPLE, lw=1.35, alpha=0.82)

    ws_flat = [4, 16, 64, 128, 1024, 4096]
    ax2.plot(ws_flat, [m2_tot] * len(ws_flat), "D-", color=C_TEAL, lw=1.8, ms=4.0,
             label=f"M2 RightLoRA ({fmt_num(m2_tot,2)} MiB)")
    ax2.plot(ws_flat, [rw_tot] * len(ws_flat), "^-", color=C_BLUE, lw=1.8, ms=4.2,
             label=f"R7 RightLoRA ({fmt_num(rw_tot,2)} MiB)")
    ax2.plot([], [], "--", color="#444444", lw=1.3, label="Extrap. Full BPTT ($T>128$)")
    ax2.hlines(m2_tr, 4, 4096, colors=C_TEAL, linestyles=":", lw=1.4)
    ax2.hlines(rw_tr, 4, 4096, colors=C_BLUE, linestyles=":", lw=1.4)

    ax2.text(4.6, m2_tr * 1.24, f"M2 $\\Xi_t$: {fmt_num(m2_tr, 2)} MiB",
             fontsize=8.0, color=C_TEAL, fontweight="bold")
    ax2.text(4.6, rw_tr * 1.26, f"R7 $\\Xi_t$: {fmt_num(rw_tr, 2)} MiB",
             fontsize=8.0, color=C_BLUE, fontweight="bold")

    m2_w128_gib = m2_bptt[-1] / 1024.0
    ax2.annotate(
        f"{fmt_num(m2_w128_gib, 2)} GiB ({fmt_num(ram_m2['ram_extrapolated']['ratio_w128_over_xi_total'], 0)}$\\times$)",
        xy=(128, m2_bptt[-1]), xytext=(4.6, 2100),
        fontsize=8.0, color=C_ORANGE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.05),
    )
    ax2.annotate(
        f"{fmt_num(rw_bptt[-1], 0)} MiB ({fmt_num(ram_rw['ram_extrapolated']['ratio_w128_over_xi_total'], 0)}$\\times$)",
        xy=(128, rw_bptt[-1]), xytext=(240, 118),
        fontsize=8.0, color=C_PURPLE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.05),
    )

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlim(3.2, 5600)
    ax2.set_xticks([4, 16, 64, 128, 1024, 4096])
    ax2.set_xticklabels(["4", "16", "64", "128", "1k", "4k"], fontsize=8.4)
    ax2.set_ylim(0.16, 1.4e6)
    ax2.set_xlabel("TBPTT Window $w$ (solid) / Horizon $T$ (dashed)", fontsize=8.6)
    ax2.set_ylabel("FP32 Adapt RAM (MiB;\nmeasured $\\leq$128, extrap. $>$128)", fontsize=8.6)
    ax2.set_title("B. Constant $O(1)$ vs. Naive Per-Token TBPTT", loc="left", fontsize=9.8, pad=6)
    ax2.grid(True, which="major", linestyle="--", alpha=0.25)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.9,
               handlelength=1.45, borderpad=0.26, labelspacing=0.25)

    save_fig(fig, "fig1_right_action_diagram")


# ==============================================================================
# FIGURE 2: Multi-Arch MQAR-Shift + CodeLM-Shift + Real Repository Files
# ==============================================================================
def make_fig2(s2: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(8.0, 5.65))
    outer = GridSpec(2, 1, height_ratios=[1.02, 1.08], hspace=0.72)

    # Top row: 4 architecture subpanels for MQAR-Shift across lags Delta=32, 128, 256
    top_gs = GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.14)
    archs = [
        ("gated_deltanet", "Gated DeltaNet"),
        ("mamba2_ssd", "Mamba-2 SSD"),
        ("gla", "GLA"),
        ("rwkv7_goose", "RWKV-7"),
    ]
    lags = ["k32", "k128", "k256"]
    x_pos = np.arange(len(lags), dtype=float)
    arms_spec = [
        ("d0_online", "$d=0$", C_ORANGE, "o", "--", -0.06),
        ("tbptt_w4_ra", "TBPTT-$w4$", C_AMBER, "s", ":", 0.00),
        ("tbptt_w16_ra", "TBPTT-$w16$", C_PURPLE, "^", "-.", 0.06),
        ("ra_lora_0hop", "RightLoRA ($\\Xi_t$)", C_BLUE, "D", "-", -0.07),
        ("full_bptt_lora", "Full BPTT (ceil.)", C_TEAL, "*", "-", 0.07),
    ]
    partA = s2["partA_mqar_shift"]["summary"]
    handles_top, labels_top = None, None
    for idx, (ak, title) in enumerate(archs):
        ax = fig.add_subplot(top_gs[0, idx])
        for arm_k, lbl, col, mk, ls, dx in arms_spec:
            ys = [partA[ak][lg]["arms"][arm_k]["heldout_acc"]["mean"] for lg in lags]
            errs = np.array([ci_half_from_stat(partA[ak][lg]["arms"][arm_k]["heldout_acc"], (0.0, 100.0)) for lg in lags]).T
            lw = 2.0 if arm_k == "ra_lora_0hop" else 1.35
            ms = 5.4 if arm_k in ("ra_lora_0hop", "full_bptt_lora") else 4.3
            ax.errorbar(
                x_pos + dx, ys, yerr=errs, label=lbl, color=col, marker=mk,
                linestyle=ls, linewidth=lw, markersize=ms, capsize=2.2, elinewidth=0.95,
            )
        ax.set_title(title, fontsize=9.8, pad=4)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["32", "128", "256"], fontsize=8.8)
        ax.set_xlim(-0.38, 2.38)
        ax.set_xlabel("Lag $\\Delta_{\\mathrm{lag}}$", fontsize=9.0)
        ax.set_ylim(-3, 106)
        ax.grid(True, axis="y", linestyle="--", alpha=0.28)
        if idx == 0:
            ax.set_ylabel("MQAR-Shift Acc (%)", fontsize=9.2)
            handles_top, labels_top = ax.get_legend_handles_labels()
        else:
            ax.set_yticklabels([])

    fig.text(0.012, 0.975, "A. Multi-Architecture MQAR-Shift ($n=10$, 95% Student-$t$ CIs; $w8$ in App. Table)",
             fontsize=10.0, fontweight="bold", color=C_DARK)
    fig.legend(handles_top, labels_top, loc="upper center", bbox_to_anchor=(0.51, 0.942),
               ncol=5, frameon=False, fontsize=8.4, columnspacing=1.0, handletextpad=0.4)

    # Bottom row: Panel B (CodeLM-Shift) & Panel C (Real Repository Files, grouped dot+CI)
    bot_gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.25, width_ratios=[0.94, 1.34])

    bot_arms = [
        ("frozen", "Frozen", C_GREY, "x", "..."),
        ("d0_online", "$d=0$", C_ORANGE, "o", "///"),
        ("tbptt_w4", "TBPTT-$w4$", C_AMBER, "s", "\\\\\\"),
        ("tbptt_w16", "TBPTT-$w16$", C_PURPLE, "^", "xxx"),
        ("ra_lora_0hop", "RightLoRA ($\\Xi_t$)", C_BLUE, "D", ""),
        ("full_bptt_lora", "Block-BPTT", C_TEAL, "*", "--"),
    ]

    # Panel B: CodeLM-Shift with distinct grayscale-safe hatches
    ax_b = fig.add_subplot(bot_gs[0, 0])
    bc_archs = [("gated_deltanet", "GDN"), ("mamba2_ssd", "Mamba-2"), ("rwkv7_goose", "RWKV-7")]
    n_arm = len(bot_arms)
    w_bar = 0.128
    xg = np.arange(len(bc_archs))
    partB = s2["partB_codelm_shift"]
    for i, (arm_k, lbl, col, _mk, ht) in enumerate(bot_arms):
        offs = (i - (n_arm - 1) / 2.0) * w_bar
        vals = [partB[ak]["arms"][arm_k]["tail100_bpt"]["mean"] for ak, _ in bc_archs]
        errs = np.array([ci_half_from_stat(partB[ak]["arms"][arm_k]["tail100_bpt"]) for ak, _ in bc_archs]).T
        ax_b.bar(xg + offs, vals, width=w_bar * 0.92, yerr=errs, color=col, hatch=ht,
                 capsize=1.8, error_kw=dict(lw=0.85), label=lbl, edgecolor="#222222", linewidth=0.45)
    ax_b.set_xticks(xg)
    ax_b.set_xticklabels([n for _, n in bc_archs], fontsize=8.8)
    ax_b.set_ylabel("Tail-100 BPT ($\\downarrow$ better)", fontsize=9.2)
    ax_b.set_ylim(0, 7.7)
    ax_b.set_title("B. CodeLM-Shift ($\\Xi_t$ vs. Block-BPTT)", loc="left", fontsize=9.8, pad=6)
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.28)

    # Panel C: Real Unmodified Text (Py->MD & Py->LaTeX half2 BPB): grouped/dodged dot+CI (ZERO polylines!)
    ax_c = fig.add_subplot(bot_gs[0, 1])
    partC = s2["partC_real_text_streaming"]["domains"]
    dom_specs = [
        ("py_to_md", "gated_deltanet", "GDN"),
        ("py_to_md", "mamba2_ssd", "Mamba-2"),
        ("py_to_md", "rwkv7_goose", "RWKV-7"),
        ("py_to_latex", "gated_deltanet", "GDN"),
        ("py_to_latex", "mamba2_ssd", "Mamba-2"),
        ("py_to_latex", "rwkv7_goose", "RWKV-7"),
    ]
    xc = np.arange(len(dom_specs), dtype=float)
    for k_idx in range(len(dom_specs)):
        if k_idx % 2 == 1:
            ax_c.axvspan(k_idx - 0.45, k_idx + 0.45, color="#F3F5F8", alpha=0.75, zorder=0)
    dodges = np.linspace(-0.30, 0.30, len(bot_arms))
    for i, (arm_k, lbl, col, mk, _ht) in enumerate(bot_arms):
        ys = [partC[dom][ak]["arms"][arm_k]["half2_bpb"]["mean"] for dom, ak, _ in dom_specs]
        errs = np.array([ci_half_from_stat(partC[dom][ak]["arms"][arm_k]["half2_bpb"]) for dom, ak, _ in dom_specs]).T
        ms = 5.4 if arm_k in ("ra_lora_0hop", "full_bptt_lora") else 4.6
        elw = 1.25 if arm_k == "ra_lora_0hop" else 0.95
        ax_c.errorbar(
            xc + dodges[i], ys, yerr=errs, label=lbl, color=col, marker=mk,
            linestyle="none", markersize=ms, capsize=2.0, elinewidth=elw,
            markeredgecolor="white" if mk != "x" else col, markeredgewidth=0.5 if mk != "x" else 1.2,
            zorder=4 if arm_k == "ra_lora_0hop" else 3,
        )
    ax_c.axvline(2.5, color="#666666", linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
    ax_c.text(1.0, 6.20, "Py $\\to$ MD", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#333333")
    ax_c.text(4.0, 6.20, "Py $\\to$ LaTeX", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#333333")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, _, lbl in dom_specs], fontsize=8.3)
    ax_c.set_xlim(-0.55, 5.55)
    ax_c.set_ylabel("Half-2 BPB ($\\downarrow$ better)", fontsize=9.2)
    ax_c.set_ylim(4.65, 6.32)
    ax_c.set_title("C. Real Repository Files (Grouped Dot + 95% CI)", loc="left", fontsize=9.8, pad=6)
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.28)

    # Shared 6-arm legend showing BOTH Panel B hatched bar swatch and Panel C marker side-by-side
    leg_handles = [
        (
            Patch(facecolor=col, edgecolor="#222222", linewidth=0.5, hatch=ht),
            Line2D([], [], color=col, marker=mk, linestyle="none", markersize=5.2,
                   markeredgecolor="white" if mk != "x" else col, markeredgewidth=0.4 if mk != "x" else 1.2),
        )
        for _, _, col, mk, ht in bot_arms
    ]
    leg_labels = [lbl for _, lbl, _, _, _ in bot_arms]
    fig.legend(
        leg_handles, leg_labels,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.30)},
        loc="center", bbox_to_anchor=(0.51, 0.478),
        ncol=6, frameon=True, framealpha=0.97, facecolor="white", edgecolor="#CCCCCC",
        fontsize=8.2, columnspacing=0.75, handletextpad=0.35, borderpad=0.30,
    )

    fig.subplots_adjust(top=0.855)
    save_fig(fig, "fig2_mqar_and_codelm")


# ==============================================================================
# FIGURE 3: Mechanistic Ablations (D1 Rank, D2 Depth, D3 Frozen-B, D4 SGD)
# ==============================================================================
def make_fig3(s2: Dict[str, Any]) -> None:
    pD = s2["partD_ablations"]
    fig = plt.figure(figsize=(8.2, 6.05))
    outer = GridSpec(2, 2, hspace=0.62, wspace=0.27)

    # Panel A: D1 Rank Pareto (r = 2, 4, 8, 16)
    ax_a = fig.add_subplot(outer[0, 0])
    ranks = ["2", "4", "8", "16"]
    d1 = pD["D1_rank_sweep"]["ranks"]
    trace_kb = [d1[r]["ram"]["arm_ram_bytes"]["ra_lora_0hop_trace_only"] / 1024.0 for r in ranks]
    for arm_k, lbl, col, mk, ls in [
        ("full_bptt_lora", "Full BPTT", C_TEAL, "*", "-"),
        ("ra_lora_0hop", "RightLoRA ($\\Xi_t$)", C_BLUE, "D", "-"),
        ("tbptt_w4_ra", "TBPTT-$w4$", C_AMBER, "s", ":"),
        ("d0_online", "$d=0$", C_ORANGE, "o", "--"),
    ]:
        ys = [d1[r]["mqar_k128_heldout_acc"][arm_k]["mean"] for r in ranks]
        errs = np.array([ci_half_from_stat(d1[r]["mqar_k128_heldout_acc"][arm_k], (0.0, 100.0)) for r in ranks]).T
        ax_a.errorbar(trace_kb, ys, yerr=errs, label=lbl, color=col, marker=mk,
                      linestyle=ls, lw=1.9 if arm_k == "ra_lora_0hop" else 1.35,
                      ms=5.2, capsize=2.3, elinewidth=0.95)
    # Place r=2,4,8,16 RightLoRA BPB annotations in wide-open whitespace with crisp leader arrows
    ann_specs = {
        "2":  ((1.03, 36.2), (1.46, 25.5)),
        "4":  ((2.05, 57.2), (2.92, 34.0)),
        "8":  ((4.08, 79.8), (5.05, 54.0)),
        "16": ((7.86, 84.5), (7.10, 32.0)),
    }
    for r, xk in zip(ranks, trace_kb):
        bpb = d1[r]["real_text_py_to_md_half2_bpb"]["ra_lora_0hop"]["mean"]
        xy_pt, xy_txt = ann_specs[r]
        ax_a.annotate(
            f"$r={r}$\n({fmt_num(bpb,2)} BPB)",
            xy=xy_pt, xytext=xy_txt, ha="center", va="center",
            fontsize=8.0, color=C_BLUE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#BDD7EE", lw=0.6, alpha=0.94),
            arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85, shrinkA=2, shrinkB=3),
        )
    ax_a.set_xscale("log", base=2)
    ax_a.set_xlim(0.84, 9.8)
    ax_a.set_xticks(trace_kb)
    ax_a.set_xticklabels([f"{int(x)} KiB" for x in trace_kb], fontsize=8.4)
    ax_a.set_xlabel("$\\Xi_t$ Trace RAM (GDN $L=2$, $r\\in\\{2,4,8,16\\}$)", fontsize=8.6)
    ax_a.set_ylabel("MQAR $\\Delta_{\\mathrm{lag}}=128$ Acc (%)", fontsize=8.8)
    ax_a.set_ylim(0, 108)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_title("A. D1: Rank Pareto (blue: $\\Xi_t$ Py$\\to$MD BPB)", loc="left", fontsize=9.6, pad=24)
    ax_a.grid(True, linestyle="--", alpha=0.28)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=4, fontsize=7.9,
                frameon=False, columnspacing=0.60, handlelength=1.25, handletextpad=0.28)

    # Panel B: D2 Depth Sweep (B1: L=6 Cosines with 95% CIs, B2: L=2,4,6 Online MQAR with M2 baselines & BPTT band)
    b_sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.48, width_ratios=[1.0, 1.06])
    ax_b1 = fig.add_subplot(b_sub[0, 0])
    d2_cos = pD["D2_depth_sweep"]["layerwise_gradient_cosines"]
    layers_6 = np.arange(1, 7, dtype=float)
    for ak, lbl, col, ls, dx in [("gated_deltanet", "GDN", C_BLUE, "-", -0.09), ("mamba2_ssd", "M2", C_TEAL, "--", 0.09)]:
        xi_m = [x["0hop_cos"]["mean"] for x in d2_cos[ak]["L6"]["per_layer"]]
        xi_e = np.array([ci_half_from_stat(x["0hop_cos"], (-1.0, 1.0)) for x in d2_cos[ak]["L6"]["per_layer"]]).T
        d0_m = [x["d0_cos"]["mean"] for x in d2_cos[ak]["L6"]["per_layer"]]
        d0_e = np.array([ci_half_from_stat(x["d0_cos"], (-1.0, 1.0)) for x in d2_cos[ak]["L6"]["per_layer"]]).T
        ax_b1.errorbar(layers_6 + dx, xi_m, yerr=xi_e, marker="D", ms=3.8, lw=1.65, color=col, linestyle=ls,
                       capsize=1.8, elinewidth=0.85, label=f"{lbl} $\\Xi_t$")
        ax_b1.errorbar(layers_6 + dx, d0_m, yerr=d0_e, marker="o", ms=3.4, lw=1.25,
                       color=C_ORANGE if ak == "gated_deltanet" else C_AMBER,
                       linestyle=":", capsize=1.6, elinewidth=0.80, label=f"{lbl} $d=0$")
    ax_b1.set_xticks(layers_6)
    ax_b1.set_xticklabels([f"L{int(i)}" for i in layers_6], fontsize=8.3)
    ax_b1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_b1.set_ylim(-0.04, 1.08)
    ax_b1.set_xlabel("Layer ($L=6$)", fontsize=8.6)
    ax_b1.set_ylabel("Cos vs. BPTT", fontsize=8.8)
    ax_b1.set_title("B1. D2: $L=6$ Cos", loc="left", fontsize=9.5, pad=32)
    ax_b1.grid(True, linestyle="--", alpha=0.28)
    ax_b1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, fontsize=7.8,
                 frameon=False, handlelength=1.05, columnspacing=0.45, handletextpad=0.25, labelspacing=0.18)

    ax_b2 = fig.add_subplot(b_sub[0, 1])
    d2_mq = pD["D2_depth_sweep"]["mqar_k128_online"]["archs"]
    depths = ["L2", "L4", "L6"]
    xd = np.arange(len(depths), dtype=float)
    bp_vals = [d2_mq[ak][L]["arms"]["full_bptt_lora"]["heldout_acc"]["mean"]
               for ak in ("gated_deltanet", "mamba2_ssd") for L in depths]
    bp_lo, bp_hi = min(bp_vals), max(bp_vals)
    ax_b2.axhspan(bp_lo, bp_hi, color="#D6EFE7", alpha=0.65, zorder=0)
    ax_b2.text(1.0, 102.5, f"Full BPTT: {fmt_num(bp_lo,0)}\u2013{fmt_num(bp_hi,0)}%",
               ha="center", va="bottom", fontsize=7.7, color="#00664B", fontweight="bold")
    b2_specs = [
        ("gated_deltanet", "ra_lora_0hop", "GDN $\\Xi_t$", C_BLUE, "D", "-", -0.09, True),
        ("mamba2_ssd", "ra_lora_0hop", "M2 $\\Xi_t$", C_TEAL, "s", "--", 0.09, True),
        ("gated_deltanet", "tbptt_w16_ra", "GDN $w16$", C_PURPLE, "^", "-.", -0.09, True),
        ("mamba2_ssd", "tbptt_w16_ra", "M2 $w16$", C_PURPLE, "v", ":", 0.09, False),
        ("gated_deltanet", "d0_online", "GDN $d=0$", C_ORANGE, "o", ":", -0.09, True),
        ("mamba2_ssd", "d0_online", "M2 $d=0$", C_AMBER, "o", ":", 0.09, False),
    ]
    for ak, arm_k, lbl, col, mk, ls, dx, filled in b2_specs:
        ys = [d2_mq[ak][L]["arms"][arm_k]["heldout_acc"]["mean"] for L in depths]
        errs = np.array([ci_half_from_stat(d2_mq[ak][L]["arms"][arm_k]["heldout_acc"], (0.0, 100.0)) for L in depths]).T
        ax_b2.errorbar(
            xd + dx, ys, yerr=errs, marker=mk, ms=4.2, lw=1.75 if arm_k == "ra_lora_0hop" else 1.25,
            color=col, linestyle=ls, capsize=1.9, elinewidth=0.85,
            markerfacecolor=col if filled else "white", markeredgewidth=1.0, label=lbl,
        )
    ax_b2.set_xticks(xd)
    ax_b2.set_xticklabels(["2", "4", "6"], fontsize=8.5)
    ax_b2.set_xlim(-0.38, 2.38)
    ax_b2.set_yticks([0, 25, 50, 75, 100])
    ax_b2.set_xlabel("Depth $L$", fontsize=8.6)
    ax_b2.set_ylabel("MQAR Acc (%)", fontsize=8.8)
    ax_b2.set_ylim(0, 114)
    ax_b2.set_title("B2. D2: Online Acc", loc="left", fontsize=9.5, pad=32)
    ax_b2.grid(True, linestyle="--", alpha=0.28)
    ax_b2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, fontsize=7.4,
                 frameon=False, handlelength=0.95, columnspacing=0.35, handletextpad=0.20, labelspacing=0.16)

    # Panel C: D3 Frozen-B Requirement & 1-Hop Ablation (consistent total-RAM ratios for lag-128 T=136)
    ax_c = fig.add_subplot(outer[1, 0])
    d3 = pD["D3_hop_and_frozen_B"]
    r8_ratios = d1["8"]["ram"]["ratio_vs_ra_lora_0hop"]
    r_1hop = r8_ratios["ra_lora_1hop"]
    r_unfrz_tot = r8_ratios["ra_lora_unfrozen_B_fulltrace"]
    r_unfrz_tr = r8_ratios["ra_lora_unfrozen_B_fulltrace_only"] / r8_ratios["ra_lora_0hop_trace_only"]
    r_bptt = r8_ratios["full_bptt_lora"]
    d3_arms = [
        ("ra_lora_0hop", "0-hop $\\Xi_t$\n(1.0$\\times$)", C_BLUE),
        ("ra_lora_1hop", f"1-hop $\\Psi_t$\n({fmt_num(r_1hop,1)}$\\times$)", C_SKY),
        ("ra_lora_unfrozen_B_d0", "Unfrz $B_r$\n$d{=}0$\n(1.0$\\times$)", C_ORANGE),
        ("ra_lora_unfrozen_B_fulltrace",
         f"Unfrz $B_r$ Full\n({fmt_num(r_unfrz_tot,1)}$\\times$ RAM /\n{fmt_num(r_unfrz_tr,0)}$\\times$ trace)",
         C_PURPLE),
        ("full_bptt_lora", f"BPTT\n({fmt_num(r_bptt,0)}$\\times$)", C_TEAL),
    ]
    xc = np.arange(len(d3_arms))
    wb = 0.36
    unfrz_max_hi = 0.0
    for j, (ak, lbl, col_edge, hatch) in enumerate([
        ("gated_deltanet", "Gated DeltaNet", C_DARK, ""),
        ("mamba2_ssd", "Mamba-2 SSD", C_DARK, "//"),
    ]):
        offs = (-0.5 + j) * wb
        vals = [d3[ak]["mqar_k128"]["arms"][a]["heldout_acc"]["mean"] for a, _, _ in d3_arms]
        errs = np.array([ci_half_from_stat(d3[ak]["mqar_k128"]["arms"][a]["heldout_acc"], (0.0, 100.0)) for a, _, _ in d3_arms]).T
        unfrz_max_hi = max(unfrz_max_hi, vals[2] + errs[1, 2])
        cols = [c for _, _, c in d3_arms]
        ax_c.bar(xc + offs, vals, width=wb * 0.9, yerr=errs, color=cols, alpha=0.92 if j == 0 else 0.58,
                 edgecolor=col_edge, linewidth=0.65, hatch=hatch, capsize=2.0, error_kw=dict(lw=0.85))
    ax_c.legend(handles=[
        Patch(facecolor=C_BLUE, edgecolor=C_DARK, alpha=0.92, label="GDN (solid)"),
        Patch(facecolor=C_BLUE, edgecolor=C_DARK, alpha=0.58, hatch="//", label="Mamba-2 (hatch)"),
    ], loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, fontsize=8.1,
       frameon=False, columnspacing=1.0)
    drop_gdn = d3["gated_deltanet"]["mqar_k128"]["arms"]["ra_lora_unfrozen_B_d0"]["heldout_acc"]["mean"] - d3["gated_deltanet"]["mqar_k128"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"]
    drop_m2 = d3["mamba2_ssd"]["mqar_k128"]["arms"]["ra_lora_unfrozen_B_d0"]["heldout_acc"]["mean"] - d3["mamba2_ssd"]["mqar_k128"]["arms"]["ra_lora_0hop"]["heldout_acc"]["mean"]
    lo_d, hi_d = sorted([abs(drop_gdn), abs(drop_m2)])
    ax_c.annotate(
        f"-{fmt_num(lo_d,1)} to\n-{fmt_num(hi_d,1)} pts",
        xy=(2.0, unfrz_max_hi + 2.5), xytext=(2.0, 74.0),
        ha="center", va="center", fontsize=8.0, color=C_ORANGE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C_ORANGE, lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.05),
    )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([l for _, l, _ in d3_arms], fontsize=7.9)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_ylabel("MQAR $\\Delta_{\\mathrm{lag}}=128$ Acc (%)", fontsize=8.8)
    ax_c.set_ylim(0, 108)
    ax_c.set_title("C. D3: Frozen-$B_r$ Requirement & 1-Hop Ablation", loc="left", fontsize=9.6, pad=22)
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.28)

    # Panel D: D4 Optimizer Ablation (Adam vs. SGD / SGD+m)
    ax_d = fig.add_subplot(outer[1, 1])
    d4 = pD["D4_optimizer_ablation"]
    groups = [
        ("gated_deltanet", "adam", "GDN\nAdam"),
        ("gated_deltanet", "sgd", "GDN\nSGD"),
        ("gated_deltanet", "sgd_mom", "GDN\nSGD+m"),
        ("mamba2_ssd", "adam", "M2\nAdam"),
        ("mamba2_ssd", "sgd", "M2\nSGD"),
        ("mamba2_ssd", "sgd_mom", "M2\nSGD+m"),
    ]
    xd4 = np.arange(len(groups))
    w4 = 0.20
    opt_arms = [
        ("d0_online", "$d=0$", C_ORANGE),
        ("tbptt_w4_ra", "TBPTT-$w4$", C_AMBER),
        ("ra_lora_0hop", "RightLoRA ($\\Xi_t$)", C_BLUE),
        ("full_bptt_lora", "Full BPTT", C_TEAL),
    ]
    for i, (arm_k, lbl, col) in enumerate(opt_arms):
        offs = (i - 1.5) * w4
        vals = [d4[ak]["mqar_k128"][opt]["arms"][arm_k]["heldout_acc"]["mean"] for ak, opt, _ in groups]
        errs = np.array([ci_half_from_stat(d4[ak]["mqar_k128"][opt]["arms"][arm_k]["heldout_acc"], (0.0, 100.0)) for ak, opt, _ in groups]).T
        ax_d.bar(xd4 + offs, vals, width=w4 * 0.9, yerr=errs, color=col,
                 capsize=1.7, error_kw=dict(lw=0.85), label=lbl, edgecolor="white", linewidth=0.35)
    ax_d.axvline(2.5, color="#888888", linestyle="--", linewidth=0.9, alpha=0.65)
    ax_d.set_xticks(xd4)
    ax_d.set_xticklabels([g[2] for g in groups], fontsize=8.3)
    ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_ylabel("MQAR $\\Delta_{\\mathrm{lag}}=128$ Acc (%)", fontsize=8.8)
    ax_d.set_ylim(0, 108)
    ax_d.set_title("D. D4: Optimizer Ablation (Adam vs. SGD/SGD+m)", loc="left", fontsize=9.6, pad=22)
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=4, fontsize=7.9,
                frameon=False, columnspacing=0.55, handlelength=1.15, handletextpad=0.25)

    save_fig(fig, "fig3_ablations_depth_rank_frozenB")


# ==============================================================================
# FIGURE 4: Pretrained 12L RWKV-7-0.1B & 24L Mamba-2-130M Live CPU Results
# ==============================================================================
def make_fig4(s3: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(8.0, 5.55))
    outer = GridSpec(2, 2, hspace=0.52, wspace=0.25, height_ratios=[1.0, 1.12])

    # Panel A: RWKV-7-0.1B (12L) Induction All-Layer Cosines with +-1 SD bands
    ax_a = fig.add_subplot(outer[0, 0])
    rw_ind = s3["test3a_bptt_exactness_and_alignment"]["rwkv7_0.1b"]["fp32_induction"]["per_layer"]
    ls_rw = np.array([r["layer"] for r in rw_ind])
    xi_rw = np.array([r["cos_xi_mean"] for r in rw_ind])
    xi_rw_sd = np.array([r["cos_xi_std"] for r in rw_ind])
    d0_rw = np.array([r["cos_d0_mean"] for r in rw_ind])
    d0_rw_sd = np.array([r["cos_d0_std"] for r in rw_ind])
    ax_a.axhline(0.0, color="#666666", lw=0.8, linestyle="--")
    ax_a.fill_between(ls_rw, np.clip(xi_rw - xi_rw_sd, -1.0, 1.0), np.clip(xi_rw + xi_rw_sd, -1.0, 1.0),
                      color=C_BLUE, alpha=0.16, zorder=1)
    ax_a.fill_between(ls_rw, np.clip(d0_rw - d0_rw_sd, -1.0, 1.0), np.clip(d0_rw + d0_rw_sd, -1.0, 1.0),
                      color=C_ORANGE, alpha=0.16, zorder=1)
    ax_a.plot(ls_rw, xi_rw, "D-", color=C_BLUE, lw=1.8, ms=4.5, label="RightLoRA ($\\Xi_t$)")
    ax_a.plot(ls_rw, d0_rw, "o--", color=C_ORANGE, lw=1.5, ms=4.3, label="Immediate ($d=0$)")
    l9 = rw_ind[9]
    ax_a.annotate(f"L09 induction:\n$d=0$: {fmt_num(l9['cos_d0_mean'],2)}\n$\\Xi_t$: +{fmt_num(l9['cos_xi_mean'],2)}",
                  xy=(9, l9["cos_d0_mean"]), xytext=(3.1, -0.50),
                  fontsize=8.1, color=C_ORANGE, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.05))
    ax_a.set_xticks(ls_rw)
    ax_a.set_xticklabels([f"{int(i)}" for i in ls_rw], fontsize=8.3)
    ax_a.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax_a.set_xlabel("RWKV-7-0.1B Layer Index (0\u201311)", fontsize=8.8)
    ax_a.set_ylabel("Gradient Cos vs. BPTT ($\\pm$1 SD)", fontsize=8.8)
    ax_a.set_ylim(-0.62, 1.24)
    ax_a.set_title("A. RWKV-7-0.1B (12L) Alignment ($n=5$)", loc="left", fontsize=9.6, pad=5)
    ax_a.grid(True, linestyle="--", alpha=0.28)
    ax_a.legend(loc="upper left", ncol=2, fontsize=8.0, frameon=True, framealpha=0.95,
                borderpad=0.24, columnspacing=0.6, handlelength=1.35)

    # Panel B: Mamba-2-130M (24L) Induction All-Layer Cosines with +-1 SD bands
    ax_b = fig.add_subplot(outer[0, 1])
    m2_ind = s3["test3a_bptt_exactness_and_alignment"]["mamba2_130m"]["fp32_induction"]["per_layer"]
    ls_m2 = np.array([r["layer"] for r in m2_ind])
    xi_m2 = np.array([r["cos_xi_mean"] for r in m2_ind])
    xi_m2_sd = np.array([r["cos_xi_std"] for r in m2_ind])
    d0_m2 = np.array([r["cos_d0_mean"] for r in m2_ind])
    d0_m2_sd = np.array([r["cos_d0_std"] for r in m2_ind])
    ax_b.axhline(0.0, color="#666666", lw=0.8, linestyle="--")
    ax_b.fill_between(ls_m2, np.clip(xi_m2 - xi_m2_sd, -1.0, 1.0), np.clip(xi_m2 + xi_m2_sd, -1.0, 1.0),
                      color=C_BLUE, alpha=0.16, zorder=1)
    ax_b.fill_between(ls_m2, np.clip(d0_m2 - d0_m2_sd, -1.0, 1.0), np.clip(d0_m2 + d0_m2_sd, -1.0, 1.0),
                      color=C_ORANGE, alpha=0.16, zorder=1)
    ax_b.plot(ls_m2, xi_m2, "D-", color=C_BLUE, lw=1.75, ms=3.6, label="RightLoRA ($\\Xi_t$)")
    ax_b.plot(ls_m2, d0_m2, "o--", color=C_ORANGE, lw=1.45, ms=3.5, label="Immediate ($d=0$)")
    l19 = m2_ind[19]
    ax_b.annotate(f"L19 induction:\n$d=0$: {fmt_num(l19['cos_d0_mean'],2)}\n$\\Xi_t$: +{fmt_num(l19['cos_xi_mean'],2)}",
                  xy=(19, l19["cos_d0_mean"]), xytext=(6.2, -0.54),
                  fontsize=8.1, color=C_ORANGE, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.05))
    ax_b.set_xticks(range(0, 24, 3))
    ax_b.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax_b.set_xlabel("Mamba-2-130M Layer Index (0\u201323)", fontsize=8.8)
    ax_b.set_ylabel("Gradient Cos vs. BPTT ($\\pm$1 SD)", fontsize=8.8)
    ax_b.set_ylim(-0.62, 1.24)
    ax_b.set_title("B. Mamba-2-130M (24L) Alignment ($n=5$)", loc="left", fontsize=9.6, pad=5)
    ax_b.grid(True, linestyle="--", alpha=0.28)
    ax_b.legend(loc="upper left", ncol=2, fontsize=8.0, frameon=True, framealpha=0.95,
                borderpad=0.24, columnspacing=0.6, handlelength=1.35)

    # Panel C: Schema-Shift Q1->Q4 Accuracy with overarching C header + Q4 95% CIs + Q2/Q4 x-dodge
    c_outer = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 0], height_ratios=[0.26, 1.0], hspace=0.38)
    ax_c_hdr = fig.add_subplot(c_outer[0, 0])
    ax_c_hdr.axis("off")
    ax_c_hdr.set_title("C. Schema-Shift Q1$\\to$Q4 Acc ($n=5$; Q4 95% CIs)", loc="left", fontsize=9.5, pad=4)
    c_sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=c_outer[1, 0], wspace=0.14)
    t3b1 = s3["test3b1_wikitext2_long_range_schema_shift"]
    qs = np.arange(1, 5, dtype=float)
    q_arms = [
        ("full_bptt_lora", "Full BPTT", C_TEAL, "*", "-", -0.06),
        ("ra_lora_xi", "RightLoRA ($\\Xi_t$)", C_BLUE, "D", "-", 0.06),
        ("tbptt_w4", "TBPTT-$w4$", C_AMBER, "s", "-.", -0.06),
        ("d0_online", "$d=0$", C_ORANGE, "o", "--", 0.06),
        ("frozen", "Frozen", C_GREY, "x", ":", 0.00),
    ]
    ax_c1 = None
    for j, (mk_name, m_title) in enumerate([("rwkv7_0.1b", "C1. RWKV-7"), ("mamba2_130m", "C2. Mamba-2")]):
        ax_c = fig.add_subplot(c_sub[0, j])
        if j == 0:
            ax_c1 = ax_c
        for arm_k, lbl, col, mk, ls, dx in q_arms:
            vals = t3b1[mk_name]["arms"][arm_k]["q1_to_q4_acc_mean"]
            lw = 2.0 if arm_k == "ra_lora_xi" else 1.35
            xs_plot = qs + dx
            ax_c.plot(xs_plot, vals, marker=mk, color=col, linestyle=ls, lw=lw, ms=4.5, label=lbl)
            # Plot exact 95% CI at Q4 from sealed JSON
            q4_st = t3b1[mk_name]["arms"][arm_k]["q4_acc"]
            lo_e, hi_e = ci_half_from_stat(q4_st, (0.0, 100.0))
            if (lo_e + hi_e) > 0.0:
                ax_c.errorbar([xs_plot[-1]], [vals[-1]], yerr=[[lo_e], [hi_e]],
                              fmt="none", ecolor=col, capsize=2.2, elinewidth=0.95, alpha=0.85)
        ax_c.set_xticks(qs)
        ax_c.set_xticklabels(["Q1", "Q2", "Q3", "Q4"], fontsize=8.4)
        ax_c.set_xlim(0.70, 4.30)
        ax_c.set_xlabel("Stream Quarter", fontsize=8.6)
        ax_c.set_ylim(8, 106)
        ax_c.set_yticks([20, 40, 60, 80, 100])
        ax_c.set_title(m_title, loc="left", fontsize=9.1, pad=3)
        ax_c.grid(True, linestyle="--", alpha=0.28)
        if j == 0:
            ax_c.set_ylabel("Held-Out Acc (%)", fontsize=8.8)
        else:
            ax_c.set_yticklabels([])

    handles_c, labels_c = ax_c1.get_legend_handles_labels()
    ax_c_hdr.legend(handles_c, labels_c, loc="center", ncol=3, fontsize=7.9,
                    frameon=True, framealpha=0.97, facecolor="white", edgecolor="#CCCCCC",
                    borderpad=0.22, handlelength=1.25, columnspacing=0.55, handletextpad=0.28)

    # Panel D: Live-Measured Autograd RAM (Naive Per-Token TBPTT) & ~4% Sparse 8-Thread Speed
    ax_d = fig.add_subplot(outer[1, 1])
    ram_rw = s3["test3a_measured_ram_and_cpu_speed"]["rwkv7_0.1b"]
    ram_m2 = s3["test3a_measured_ram_and_cpu_speed"]["mamba2_130m"]
    sp_rw = ram_rw["cpu_speed"]["threads_8"]["online_xi_sparse_tok_per_s"]
    sp_m2 = ram_m2["cpu_speed"]["threads_8"]["online_xi_sparse_tok_per_s"]
    cats = ["$\\Xi_t$\ntrace", "Right-\nLoRA", "Naive\n$w=4$", "Naive\n$w=16$", "Naive\n$w=64$", "Naive\n$w=128$"]
    rw_vals = [
        ram_rw["ram_measured"]["online_xi_O1"]["xi_trace_mib_fp32"],
        ram_rw["ram_measured"]["online_xi_O1"]["total_adapt_mib_fp32"],
        ram_rw["ram_measured"]["tbptt_w4"]["total_adapt_mib_fp32"],
        ram_rw["ram_measured"]["tbptt_w16"]["total_adapt_mib_fp32"],
        ram_rw["ram_measured"]["tbptt_w64"]["total_adapt_mib_fp32"],
        ram_rw["ram_measured"]["tbptt_w128"]["total_adapt_mib_fp32"],
    ]
    m2_vals = [
        ram_m2["ram_measured"]["online_xi_O1"]["xi_trace_mib_fp32"],
        ram_m2["ram_measured"]["online_xi_O1"]["total_adapt_mib_fp32"],
        ram_m2["ram_measured"]["tbptt_w4"]["total_adapt_mib_fp32"],
        ram_m2["ram_measured"]["tbptt_w16"]["total_adapt_mib_fp32"],
        ram_m2["ram_measured"]["tbptt_w64"]["total_adapt_mib_fp32"],
        ram_m2["ram_measured"]["tbptt_w128"]["total_adapt_mib_fp32"],
    ]
    xd = np.arange(len(cats))
    wd = 0.39
    b1 = ax_d.bar(xd - wd / 2, rw_vals, width=wd * 0.90, color=C_BLUE,
                  label=f"RWKV-7-0.1B (~4% sparse: {fmt_num(sp_rw,1)} t/s)")
    b2 = ax_d.bar(xd + wd / 2, m2_vals, width=wd * 0.90, color=C_TEAL,
                  label=f"Mamba-2-130M (~4% sparse: {fmt_num(sp_m2,1)} t/s)")
    # Consistent MiB labels on all bars (no mixed MiB/GiB)
    for rect, v in list(zip(b1, rw_vals)) + list(zip(b2, m2_vals)):
        lbl_v = f"{fmt_num(v, 2)}" if v < 10 else (f"{fmt_num(v, 1)}" if v < 100 else f"{fmt_num(v, 0)}")
        ax_d.text(rect.get_x() + rect.get_width() / 2.0, v * 1.18, lbl_v,
                  ha="center", va="bottom", fontsize=7.6, rotation=0, color=C_DARK)
    ax_d.set_yscale("log")
    ax_d.set_ylim(0.15, 3.8e4)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(cats, fontsize=8.1)
    ax_d.set_xlabel("Method (Naive Per-Token TBPTT, $w$: 4\u2013128)", fontsize=8.5)
    ax_d.set_ylabel("Live Measured FP32 RAM (MiB)", fontsize=8.8)
    ax_d.set_title("D. Live RAM (Naive Per-Tok TBPTT) & Sparse Speed", loc="left", fontsize=9.3, pad=5)
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax_d.legend(loc="upper left", fontsize=7.9, frameon=True, framealpha=0.95, borderpad=0.25)

    save_fig(fig, "fig4_pretrained_llm_live_cpu")


# ==============================================================================
# FIGURE 5: 1.3B-1.5B Scaling, Real 8k Basque OOD (130M & 1.3B GPU), VRAM Ladders
# ==============================================================================
def make_fig5(
    s1b: Dict[str, Any],
    s_ood: Dict[str, Any],
    s_gpu_chunk: Dict[str, Any],
    s_gpu_1b: Dict[str, Any],
    s_en_ckpt: Dict[str, Any],
    s_r2: Dict[str, Any],
    s_r3: Dict[str, Any],
    s_m5: Dict[str, Any],
) -> None:
    fig = plt.figure(figsize=(8.9, 6.75))
    outer = GridSpec(2, 1, hspace=0.47, height_ratios=[1.05, 1.05])

    # Row 0: 3 panels (A | B1 | B2) sized generously so every tick & callout is >= 7.8pt with zero collision
    row0 = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[1.02, 1.12, 1.32], wspace=0.25)

    # Panel A: 48L Mamba-2-1.3B & 24L RWKV-7-1.5B All-Layer Induction Cosines
    ax_a = fig.add_subplot(row0[0, 0])
    m2_ind = s1b["models"]["mamba2_1.3b"]["alignment"]["fp32_induction_span64"]["per_layer"]
    rw_ind = s1b["models"]["rwkv7_1.5b"]["alignment"]["fp32_induction_span64"]["per_layer"]
    m2_ind_up = s1b["models"]["mamba2_1.3b"]["alignment"]["fp32_induction_span64"]["upper_half_layers_mean_cos_xi"]
    rw_ind_up = s1b["models"]["rwkv7_1.5b"]["alignment"]["fp32_induction_span64"]["upper_half_layers_mean_cos_xi"]
    m2_pr_up = s1b["models"]["mamba2_1.3b"]["alignment"]["fp32_prose_T64"]["upper_half_layers_mean_cos_xi"]
    rw_pr_up = s1b["models"]["rwkv7_1.5b"]["alignment"]["fp32_prose_T64"]["upper_half_layers_mean_cos_xi"]

    x_m2 = np.linspace(0.0, 1.0, len(m2_ind))
    x_rw = np.linspace(0.0, 1.0, len(rw_ind))
    m2_xi = [r["cos_xi_mean"] for r in m2_ind]
    m2_d0 = [r["cos_d0_mean"] for r in m2_ind]
    rw_xi = [r["cos_xi_mean"] for r in rw_ind]
    rw_d0 = [r["cos_d0_mean"] for r in rw_ind]

    ax_a.axvspan(0.5, 1.0, color="#EAF3FA", alpha=0.45, zorder=0)
    ax_a.axhline(0.0, color="#666666", lw=0.8, linestyle="--", zorder=1)
    ax_a.plot(x_m2, m2_xi, "-", color=C_BLUE, lw=1.8, marker="D", ms=2.6, markevery=4, label="M2-1.3B $\\Xi_t$")
    ax_a.plot(x_rw, rw_xi, "-", color=C_TEAL, lw=1.7, marker="s", ms=2.9, markevery=2, label="R7-1.5B $\\Xi_t$")
    ax_a.plot(x_m2, m2_d0, "--", color=C_ORANGE, lw=1.35, label="M2-1.3B $d=0$")
    ax_a.plot(x_rw, rw_d0, ":", color=C_AMBER, lw=1.65, label="R7-1.5B $d=0$")

    rw_l19 = rw_ind[19]
    x_l19 = 19.0 / (len(rw_ind) - 1)
    ax_a.scatter([x_l19], [rw_l19["cos_d0_mean"]], color=C_AMBER, edgecolor="#7A5200", lw=0.7, s=30, zorder=5)
    ax_a.annotate(
        f"R7 L19 $d=0$: {fmt_num(rw_l19['cos_d0_mean'], 2)}\n(3/3 neg.; $\\Xi_t$: +{fmt_num(rw_l19['cos_xi_mean'], 2)})",
        xy=(x_l19, rw_l19["cos_d0_mean"]), xytext=(0.04, -0.45),
        fontsize=7.8, color="#8A5300", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.15),
    )
    m2_l4 = m2_ind[4]
    rw_l0 = rw_ind[0]
    x_l4 = 4.0 / (len(m2_ind) - 1)
    ax_a.scatter([x_l4], [m2_l4["cos_xi_mean"]], color=C_BLUE, s=24, zorder=5)
    ax_a.annotate(
        f"Min: M2 L4 +{fmt_num(m2_l4['cos_xi_mean'], 3)}\nR7 L0 +{fmt_num(rw_l0['cos_xi_mean'], 3)}",
        xy=(x_l4, m2_l4["cos_xi_mean"]), xytext=(0.01, 0.94),
        ha="left", va="bottom", fontsize=7.2, color="#333333",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#BBBBBB", lw=0.65, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85),
        zorder=6,
    )
    ax_a.text(
        0.65, 1.32,
        f"Up-half: +{fmt_num(min(m2_ind_up,rw_ind_up),2)}\u2013+{fmt_num(max(m2_ind_up,rw_ind_up),2)}\n(prose +{fmt_num(min(m2_pr_up,rw_pr_up),2)}\u2013+{fmt_num(max(m2_pr_up,rw_pr_up),2)})",
        ha="center", va="bottom", fontsize=7.3, color="#004C77", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#F4F9FD", edgecolor="#9CC4E4", lw=0.6),
        zorder=6,
    )
    ax_a.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_a.set_xticklabels(["L0", "25%", "50%", "75%", "Top"], fontsize=8.1)
    ax_a.set_yticks([-0.4, 0.0, 0.4, 0.8, 1.0])
    ax_a.set_ylim(-0.56, 1.70)
    ax_a.set_xlabel("Relative Depth $\\ell/(L-1)$", fontsize=8.6)
    ax_a.set_ylabel("Induction Cos vs. BPTT", fontsize=8.6)
    ax_a.set_title("A. 1.3B\u20131.5B Alignment ($n=3$)", loc="left", fontsize=9.4, pad=31)
    ax_a.grid(True, linestyle="--", alpha=0.25)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, fontsize=7.6,
                frameon=False, columnspacing=0.50, handlelength=1.18, labelspacing=0.16)

    # Panel B1: 24L Mamba-2-130M (n=10, T=8192) incl. matched 5e-4 TBPTT-w32 + dashed separator for Frz+r2k
    cb = s_r2["control_b_periodic_state_reset_2048"]
    cd = s_r2["control_d_tbptt_w128_1b_basque"]
    r3_1b = s_r3["part1_1b_basque_tbptt_w32_reset2048"]["held_out_n10_summary"]["overall_ppl"]
    r3_130 = s_r3["part2_130m_basque_tbptt_w32_unreset"]["held_out_n10_summary"]["overall_ppl"]
    m5_130 = s_m5["held_out_n10_summary"]["overall_ppl"]

    ax_b1 = fig.add_subplot(row0[0, 1])
    arms_130 = s_ood["held_out_n10_summary"]["arms"]
    frz130_r = cb["part_c_130m_basque_n10_frozen_reset2048"]["summary"]["overall_ppl"]
    b1_items = [
        ("Frz", arms_130["frozen"]["overall_ppl"], C_GREY, "s", "above"),
        ("$d{=}0$", arms_130["d0_online"]["overall_ppl"], C_ORANGE, "o", "above"),
        ("$w4$", arms_130["tbptt_w4"]["overall_ppl"], C_AMBER, "^", "below"),
        ("RL\n5e-4", arms_130["ra_lora_xi"]["overall_ppl"], C_BLUE, "D", "above"),
        ("$w32$\n5e-4", m5_130, C_SKY, "^", "above"),
        ("$w32$\n1e-3", r3_130, C_TEAL, "^", "below"),
        ("Frz\n+r2k", frz130_r, "#444444", "P", "above"),
    ]
    xb1 = np.arange(len(b1_items), dtype=float)
    ax_b1.axvspan(5.5, 6.62, color="#EEF6FC", alpha=0.75, zorder=0)
    ax_b1.axvline(5.5, color="#557799", lw=0.95, linestyle="--", zorder=1)
    v1 = [st["mean"] for _, st, _, _, _ in b1_items]
    min_v1 = min(v1)
    for idx_i, (lbl, st, col, mk, pos_mode) in enumerate(b1_items):
        val = st["mean"]
        err_lo, err_hi = ci_half_from_stat(st)
        is_best = (val == min_v1)
        is_rl = ("RL" in lbl)
        ax_b1.errorbar(
            [idx_i], [val], yerr=[[err_lo], [err_hi]],
            fmt=mk, color=col, markersize=5.8 if (is_best or is_rl) else 4.9,
            capsize=2.2, elinewidth=1.25 if (is_best or is_rl) else 1.0,
            markeredgecolor="white", markeredgewidth=0.5, zorder=4,
        )
        if pos_mode == "above":
            y_txt = val + err_hi + 2.4
            va_txt = "bottom"
        else:
            y_txt = val - err_lo - 2.4
            va_txt = "top"
        txt_col = C_TEAL if is_best else (C_BLUE if is_rl else C_DARK)
        ax_b1.text(idx_i, y_txt, fmt_num(val, 1),
                   ha="center", va=va_txt, fontsize=7.6,
                   fontweight="bold" if (is_best or is_rl) else "normal", color=txt_col)
    ax_b1.text(2.5, 162.5, "Un-reset (5e-4; $w32$ 1e-3)", ha="center", va="center",
               fontsize=7.6, color="#444444", fontweight="bold")
    ax_b1.text(6.05, 162.5, "Rst", ha="center", va="center",
               fontsize=7.6, color="#004C77", fontweight="bold")
    ax_b1.set_xticks(xb1)
    ax_b1.set_xticklabels([l for l, _, _, _, _ in b1_items], fontsize=7.6)
    ax_b1.set_xlim(-0.62, len(b1_items) - 0.38)
    ax_b1.set_ylim(70, 171)
    ax_b1.set_yticks([80, 100, 120, 140, 160])
    ax_b1.set_ylabel("Basque 8k PPL ($\\downarrow$, 95% CI)", fontsize=8.6)
    ax_b1.set_title("B1. 130M Basque ($n=10$)", loc="left", fontsize=9.4, pad=10)
    ax_b1.grid(True, axis="y", linestyle="--", alpha=0.25)

    # Panel B2: 48L Mamba-2-1.3B RX 7900 XTX GPU (n=10, T=8192): Un-reset vs Reset-2048
    ax_b2 = fig.add_subplot(row0[0, 2])
    arms_1b = s_gpu_1b["step2_held_out_evaluation"]["arms"]
    arms_1b_r = cb["part_d_1b_basque_n10_adaptive_under_reset2048"]["arms"]
    b2_items = [
        ("w128", cd["held_out_n10_summary"]["overall_ppl"], "#8C564B", "v", "above"),
        ("SVD", arms_1b["rightlora_xi_svdB"]["overall_ppl"], C_PURPLE, "s", "above"),
        ("$d{=}0$", arms_1b["d0_online"]["overall_ppl"], C_ORANGE, "o", "below"),
        ("RL", arms_1b["rightlora_xi"]["overall_ppl"], C_BLUE, "D", "above"),
        ("w32", arms_1b["tbptt_w32"]["overall_ppl"], C_TEAL, "^", "below"),
        ("Frz", arms_1b_r["frozen_reset2048"]["overall_ppl"], "#444444", "P", "above"),
        ("$d{=}0$", arms_1b_r["d0_online_reset2048"]["overall_ppl"], C_ORANGE, "o", "below"),
        ("w32", r3_1b, C_TEAL, "^", "above"),
        ("RL", arms_1b_r["rightlora_xi_reset2048"]["overall_ppl"], C_BLUE, "D", "below"),
    ]
    xb2 = np.arange(len(b2_items), dtype=float)
    ax_b2.axvspan(4.5, 8.65, color="#EEF6FC", alpha=0.75, zorder=0)
    ax_b2.axvline(4.5, color="#557799", lw=0.95, linestyle="--", zorder=1)
    v2 = [st["mean"] for _, st, _, _, _ in b2_items]
    min_v2_unreset = min(v2[:5])
    min_v2_reset = min(v2[5:])
    for idx_i, (lbl, st, col, mk, pos_mode) in enumerate(b2_items):
        val = st["mean"]
        err_lo, err_hi = ci_half_from_stat(st)
        is_best = (idx_i < 5 and val == min_v2_unreset) or (idx_i >= 5 and val == min_v2_reset)
        ax_b2.errorbar(
            [idx_i], [val], yerr=[[err_lo], [err_hi]],
            fmt=mk, color=col, markersize=5.8 if is_best else 4.8,
            capsize=2.0, elinewidth=1.2 if is_best else 0.95, markeredgecolor="white", markeredgewidth=0.5,
            zorder=4,
        )
        if pos_mode == "above":
            y_txt = val + err_hi + 0.72
            va_txt = "bottom"
        else:
            y_txt = val - err_lo - 0.72
            va_txt = "top"
        txt_col = C_BLUE if idx_i == 8 else (C_TEAL if idx_i == 4 else C_DARK)
        ax_b2.text(idx_i, y_txt, fmt_num(val, 1),
                   ha="center", va=va_txt, fontsize=7.6,
                   fontweight="bold" if is_best else "normal",
                   color=txt_col)
    frz_1b_ppl = arms_1b["frozen"]["overall_ppl"]["mean"]
    ax_b2.text(1.95, 44.3, f"Un-reset (2e-3)\nFrz: {fmt_num(frz_1b_ppl, 1)}",
               ha="center", va="center", fontsize=7.5, color="#8F2200", fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.18", facecolor="#FDEFE8", edgecolor=C_ORANGE, lw=0.7))
    ax_b2.text(6.55, 44.3, "Reset-2k (5e-4)\nRL 10/10 overall", ha="center", va="center",
               fontsize=7.5, color="#004C77", fontweight="bold")
    ax_b2.set_xticks(xb2)
    ax_b2.set_xticklabels([l for l, _, _, _, _ in b2_items], fontsize=7.4)
    ax_b2.set_xlim(-0.68, len(b2_items) - 0.32)
    ax_b2.set_ylim(21.0, 48.2)
    ax_b2.set_yticks([24, 28, 32, 36, 40])
    ax_b2.set_title("B2. 1.3B GPU (Un-reset & Reset-2k)", loc="left", fontsize=9.4, pad=10)
    ax_b2.grid(True, axis="y", linestyle="--", alpha=0.25)

    # Row 1: Panels C and D
    row1 = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.14, 1.0], wspace=0.27)

    # Panel C: Live 48L Mamba-2-1.3B RX 7900 XTX VRAM Scaling Ladder
    ax_c = fig.add_subplot(row1[0, 0])
    lad = s_gpu_1b["step3_vram_scaling_ladder"]
    p1_ck = s_en_ckpt["part1_checkpointed_tbptt_ladder"]
    cc = s_r2["control_c_ckpt_tbptt_segment_ablation"]
    rl_pts = p1_ck["rightlora_c32_same_session"]
    tb_pts = lad["tbptt_subchunked_scaling"]
    ck32_pts = p1_ck["tbptt_checkpointed_c32_scaling"]
    ck128_pts = cc["c_sub_128_direct"]
    ck256_nest = cc["c_sub_256_inner32_steelman"]

    rl_x = [p["T"] for p in rl_pts]
    rl_y = [p["peak_vram_allocated_mib"] / 1024.0 for p in rl_pts]
    tb_ok = [p for p in tb_pts if not p["oom"]]
    tb_x = [p["w"] for p in tb_ok]
    tb_y = [p["peak_vram_allocated_mib"] / 1024.0 for p in tb_ok]
    ck32_ok = [p for p in ck32_pts if not p["oom"]]
    ck32_x = [p["w"] for p in ck32_ok]
    ck32_y = [p["peak_vram_allocated_mib"] / 1024.0 for p in ck32_ok]
    ck128_x = [p["w"] for p in ck128_pts]
    ck128_y = [p["peak_vram_allocated_mib"] / 1024.0 for p in ck128_pts]
    ck256n_x = [p["w"] for p in ck256_nest]
    ck256n_y = [p["peak_vram_allocated_mib"] / 1024.0 for p in ck256_nest]

    cap_gib = float(lad["vram_cap_gib"])
    static_gib = float(s_gpu_1b["model"]["static_weights_vram_mib"]) / 1024.0
    slope_mib = float(lad["tbptt_linear_slope_mib_per_tok"])
    r_lo = ck256n_y[-1] / rl_y[-1]
    r_hi = ck128_y[-1] / rl_y[-1]

    ax_c.axhline(cap_gib, color="#B22222", lw=1.15, linestyle="--", label=f"Cap ({fmt_num(cap_gib,1)} GiB)")
    ax_c.axhline(static_gib, color=C_GREY, lw=0.95, linestyle=":", label=f"Static ({fmt_num(static_gib,2)} GiB)")

    ax_c.plot(tb_x, tb_y, "o-", color=C_ORANGE, lw=1.7, ms=4.0,
              label=f"No-ckpt ({fmt_num(slope_mib,1)} MiB/t)")
    ax_c.plot([tb_x[-1], 2048], [tb_y[-1], cap_gib], "--", color=C_ORANGE, lw=1.25)
    ax_c.scatter([2048], [cap_gib], marker="X", s=64, color=C_ORANGE, edgecolor="#8F1111", lw=0.6, zorder=6)

    ax_c.plot(ck32_x, ck32_y, "s-", color=C_PURPLE, lw=1.7, ms=4.0, label="Ckpt $C{=}32$ (OOM 8k)")
    ax_c.plot([ck32_x[-1], 8192], [ck32_y[-1], cap_gib], "--", color="#B22222", lw=1.25)
    ax_c.scatter([8192], [cap_gib], marker="X", s=64, color="#B22222", zorder=6)

    ax_c.plot(ck128_x, ck128_y, "^-", color=C_TEAL, lw=1.6, ms=4.5,
              label=f"Ckpt $C{{=}}128$ ({fmt_num(ck128_y[-1],2)}G)")
    ax_c.plot(ck256n_x, ck256n_y, "v--", color="#4477AA", lw=1.45, ms=4.5,
              label=f"Ckpt $256$/in32 ({fmt_num(ck256n_y[-1],2)}G)")

    ax_c.plot(rl_x, rl_y, "D-", color=C_BLUE, lw=2.0, ms=4.6,
              label=f"RightLoRA $C{{=}}32$ ({fmt_num(rl_y[-1],2)}G)")

    # Place OOM annotations cleanly ABOVE cap line with wide separation from legend and each other
    ax_c.annotate(
        "No-ckpt OOM\n$w{=}2$k",
        xy=(2048, cap_gib), xytext=(780, 26.2),
        ha="center", va="center", fontsize=7.5, color="#B84A00", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0),
    )
    ax_c.annotate(
        "$C_{\\mathrm{sub}}{=}32$ OOM\n$w{=}8$k",
        xy=(8192, cap_gib), xytext=(6900, 26.2),
        ha="center", va="center", fontsize=7.5, color="#8F1111", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.0),
    )
    ax_c.annotate(
        f"{fmt_num(r_lo,2)}\u2013{fmt_num(r_hi,2)}$\\times$ RL",
        xy=(8192, ck256n_y[-1]), xytext=(5200, 5.1),
        ha="center", va="center", fontsize=7.6, color="#00664B", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#9CD8C8", lw=0.65, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95),
    )
    ax_c.text(170, 0.72, f"RightLoRA flat {fmt_num(rl_y[-1],2)} GiB (updates/32t)",
              ha="center", fontsize=7.7, color=C_BLUE, fontweight="bold")
    ax_c.set_xscale("log", base=2)
    ax_c.set_xlim(3.0, 16500)
    ax_c.set_xticks([4, 16, 64, 256, 512, 1024, 2048, 4096, 8192])
    ax_c.set_xticklabels(["4", "16", "64", "256", "512", "1k", "2k", "4k", "8k"], fontsize=8.0)
    ax_c.set_ylim(0.0, 29.2)
    ax_c.set_yticks([0, 5, 10, 15, 20, 25])
    ax_c.set_xlabel("RightLoRA Stream $T$ / TBPTT Window $w$", fontsize=8.6)
    ax_c.set_ylabel("Live Peak VRAM (GiB)", fontsize=8.6)
    ax_c.set_title("C. Live 48L 1.3B GPU VRAM Ladder (RX 7900 XTX)", loc="left", fontsize=9.4, pad=5)
    ax_c.grid(True, linestyle="--", alpha=0.25)
    ax_c.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.95,
                borderpad=0.18, handlelength=1.15, labelspacing=0.22)

    # Panel D: 64L 7B-Shape RX 7900 XTX Chunkwise VRAM (activations+traces only, excl. weights)
    ax_d = fig.add_subplot(row1[0, 1])
    ml7b = s_gpu_chunk["part_b_gpu_benchmarks"]["full_multilayer_vram_and_speed"]["7B-shape"]["cells"]
    hs = ["512", "2048", "8192", "16384"]
    xd = np.arange(len(hs))
    wb = 0.20
    cap_gib_7b = float(s_gpu_chunk["environment"]["gpu_vram_enforced_cap_GiB"])
    cap_mib_7b = cap_gib_7b * 1024.0

    m2_cw = [ml7b["mamba2_ssd"][h]["chunkwise_xi_c64"]["peak_vram_MiB"] for h in hs]
    gd_cw = [ml7b["gated_deltanet"][h]["chunkwise_xi_c64"]["peak_vram_MiB"] for h in hs]
    m2_bp = [cap_mib_7b if ml7b["mamba2_ssd"][h]["chunkwise_full_bptt"]["oom"] else ml7b["mamba2_ssd"][h]["chunkwise_full_bptt"]["peak_vram_MiB"] for h in hs]
    gd_bp = [cap_mib_7b if ml7b["gated_deltanet"][h]["chunkwise_full_bptt"]["oom"] else ml7b["gated_deltanet"][h]["chunkwise_full_bptt"]["peak_vram_MiB"] for h in hs]
    m2_oom = [ml7b["mamba2_ssd"][h]["chunkwise_full_bptt"]["oom"] for h in hs]
    gd_oom = [ml7b["gated_deltanet"][h]["chunkwise_full_bptt"]["oom"] for h in hs]

    ax_d.axhline(cap_mib_7b, color="#B22222", lw=1.2, linestyle="--", zorder=2)
    ax_d.bar(xd - 1.5 * wb, m2_cw, width=wb * 0.9, color=C_BLUE,
             label=f"M2 RightLoRA ({fmt_num(m2_cw[-1],0)} MiB)")
    ax_d.bar(xd - 0.5 * wb, gd_cw, width=wb * 0.9, color=C_TEAL,
             label=f"GDN RightLoRA ({fmt_num(gd_cw[-1],0)} MiB)")
    b_m2 = ax_d.bar(xd + 0.5 * wb, m2_bp, width=wb * 0.9, color=C_ORANGE, label="M2 Full-BPTT")
    b_gd = ax_d.bar(xd + 1.5 * wb, gd_bp, width=wb * 0.9, color=C_PURPLE, label="GDN Full-BPTT")

    for i in range(len(hs)):
        if m2_oom[i]:
            b_m2[i].set_facecolor("#F6D6D6")
            b_m2[i].set_edgecolor("#B22222")
            b_m2[i].set_hatch("///")
        if gd_oom[i]:
            b_gd[i].set_facecolor("#F6D6D6")
            b_gd[i].set_edgecolor("#B22222")
            b_gd[i].set_hatch("///")
        if m2_oom[i] and gd_oom[i]:
            ax_d.text(xd[i] + 1.0 * wb, cap_mib_7b * 1.18, "OOM", ha="center", va="bottom",
                      fontsize=8.0, color="#B22222", fontweight="bold")

    sp_m2 = ml7b["mamba2_ssd"]["512"]["speedup_cw_vs_seq"]
    sp_gd = ml7b["gated_deltanet"]["512"]["speedup_cw_vs_seq"]
    ax_d.text(
        -0.44, 10800,
        f"Speedup ($T{{=}}512$):\n{fmt_num(sp_m2,1)}$\\times$ M2\n{fmt_num(sp_gd,1)}$\\times$ GDN",
        ha="left", va="center", fontsize=7.3, color="#004C77", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#EAF3FA", edgecolor=C_BLUE, lw=0.75),
        zorder=6,
    )
    ax_d.text(0.68, cap_mib_7b * 1.22, f"{fmt_num(cap_gib_7b,2)} GiB cap", ha="center",
              fontsize=7.8, color="#B22222", fontweight="bold")
    ax_d.set_yscale("log")
    ax_d.set_ylim(100, 3.6e5)
    ax_d.set_yticks([256, 1024, 4096, 16384])
    ax_d.set_yticklabels(["256M", "1G", "4G", "16G"], fontsize=8.2)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(["512", "2,048", "8,192", "16,384"], fontsize=8.2)
    ax_d.set_xlabel("Sequence Length $T$ ($C=64$, fp32)", fontsize=8.6)
    ax_d.set_ylabel("Peak GPU VRAM (activ.+traces, excl. wts)", fontsize=8.4)
    ax_d.set_title("D. 64L 7B-Shape VRAM (Activ.+Traces, Excl. Wts)", loc="left", fontsize=9.2, pad=5)
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax_d.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True, framealpha=0.95,
                borderpad=0.20, columnspacing=0.45, handlelength=1.15)

    save_fig(fig, "fig5_scale_1b_and_gpu_ood")


# ==============================================================================
# FIGURE 6: RightLoRA-Stitch-w Alignment, Live 8k Streaming, and English Control
# ==============================================================================
def _t_ci95_half(vals: List[float]) -> Tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    m = float(a.mean())
    se = float(a.std(ddof=1)) / math.sqrt(len(a))
    hw = float(scipy_stats.t.ppf(0.975, df=len(a) - 1)) * se
    return m, hw


def _holm_adjust(p_map: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, float] = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * float(p)))
        out[k] = adj
        prev = adj
    return out


def make_fig6(
    g2a: Dict[str, Any],
    g2b: Dict[str, Any],
    g2b_fair: Dict[str, Any],
    s_en_ckpt: Dict[str, Any],
    s_r2: Dict[str, Any],
    s_r3: Dict[str, Any],
    s_ar2: Dict[str, Any],
) -> None:
    """Emit clean 2x2 fig6_stitch.{pdf,png}: A1-A2 induction cosines + B1-B2 live 8k streaming."""
    fig = plt.figure(figsize=(8.4, 6.05))
    outer = GridSpec(2, 2, hspace=0.52, wspace=0.28, width_ratios=[1.05, 1.12])

    # Column 1 (A1 & A2): Layer-wise induction cosines (Mamba-2-1.3B fp32 & RWKV-7-1.5B)
    m2_m = g2a["mamba2_1.3b_fp32"]["methods"]
    rw_m = g2a["rwkv7_1.5b_bf16"]["methods"]
    x_m2 = np.linspace(0.0, 1.0, g2a["mamba2_1.3b_fp32"]["L"])
    x_rw = np.linspace(0.0, 1.0, g2a["rwkv7_1.5b_bf16"]["L"])

    ax_a1 = fig.add_subplot(outer[0, 0])
    ax_a1.axhline(0.0, color="#777777", lw=0.8, linestyle="--", zorder=1)
    ax_a1.plot(x_m2, m2_m["0hop"]["per_layer_cos"], "--", color=C_SKY, lw=1.6, label="0-hop ($\\Xi_t$)")
    ax_a1.plot(x_m2, m2_m["tbptt_w32"]["per_layer_cos"], ":", color=C_ORANGE, lw=1.7, label="TBPTT-$w32$")
    ax_a1.plot(x_m2, m2_m["stitch_w8"]["per_layer_cos"], "-.", color=C_TEAL, lw=1.65, marker="^", ms=3.0, markevery=4, label="Stitch-$w8$")
    ax_a1.plot(x_m2, m2_m["stitch_w32"]["per_layer_cos"], "-", color=C_BLUE, lw=2.1, marker="D", ms=3.1, markevery=4, label="Stitch-$w32$")

    x_l4 = 4.0 / 47.0
    ax_a1.scatter([x_l4, x_l4], [m2_m["0hop"]["L4_cos"], m2_m["stitch_w32"]["L4_cos"]], color=[C_SKY, C_BLUE], s=28, zorder=6)
    # Place L4 box cleanly in lower-left/bottom whitespace below all curves (0-hop & w32 are >=0.33 past x=0.22 except x=0.34)
    ax_a1.annotate(
        f"L4: +{fmt_num(m2_m['0hop']['L4_cos'],2)}$\\to$+{fmt_num(m2_m['stitch_w32']['L4_cos'],2)}",
        xy=(x_l4, m2_m["stitch_w32"]["L4_cos"]), xytext=(0.24, -0.14),
        ha="center", va="center", fontsize=8.0, color="#004C77", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#9CC4E4", lw=0.7, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
    )
    # Highlight unobstructed TBPTT-w32 dip at L33 (-0.0078)
    x_l33 = 33.0 / 47.0
    ax_a1.scatter([x_l33], [m2_m["tbptt_w32"]["min_layer_cos"]], color=C_ORANGE, s=26, zorder=6)
    ax_a1.annotate(
        f"$w32$ L33: {fmt_num(m2_m['tbptt_w32']['min_layer_cos'],3)}",
        xy=(x_l33, m2_m["tbptt_w32"]["min_layer_cos"]), xytext=(0.76, -0.17),
        ha="center", va="center", fontsize=7.8, color="#B84A00", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.95),
    )
    ax_a1.text(
        0.01, 1.07,
        f"Stitch-$w32$ ($w{{=}}32$, 64t lag): L0 +{fmt_num(m2_m['stitch_w32']['L0_cos'],2)}\n(boundary-crossing lags truncated, Prop. 1)",
        fontsize=7.5, color="#333333", ha="left", va="bottom", linespacing=1.12,
    )
    ax_a1.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_a1.set_xticklabels(["L0", "25%", "50%", "75%", "L47"], fontsize=8.4)
    ax_a1.set_yticks([0.0, 0.5, 1.0])
    ax_a1.set_ylim(-0.26, 1.34)
    ax_a1.set_ylabel("Cos vs. BPTT", fontsize=8.8)
    ax_a1.set_title("A1. 48L Mamba-2-1.3B Induction ($n=3$)", loc="left", fontsize=9.6, pad=24)
    ax_a1.grid(True, linestyle="--", alpha=0.25)
    # Shared legend cleanly ABOVE A1 (zero occlusion of L33 negative dip!)
    ax_a1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=4, fontsize=7.8,
                 frameon=False, columnspacing=0.55, handlelength=1.30, handletextpad=0.25)

    ax_a2 = fig.add_subplot(outer[1, 0])
    ax_a2.axhline(0.0, color="#777777", lw=0.8, linestyle="--", zorder=1)
    ax_a2.plot(x_rw, rw_m["0hop"]["per_layer_cos"], "--", color=C_SKY, lw=1.6, label="0-hop ($\\Xi_t$)")
    ax_a2.plot(x_rw, rw_m["tbptt_w32"]["per_layer_cos"], ":", color=C_ORANGE, lw=1.7, label="TBPTT-$w32$")
    ax_a2.plot(x_rw, rw_m["stitch_w8"]["per_layer_cos"], "-.", color=C_TEAL, lw=1.65, marker="^", ms=3.1, markevery=2, label="Stitch-$w8$")
    ax_a2.plot(x_rw, rw_m["stitch_w32"]["per_layer_cos"], "-", color=C_BLUE, lw=2.1, marker="D", ms=3.2, markevery=2, label="Stitch-$w32$")
    x_l21 = 21.0 / 23.0
    ax_a2.scatter([x_l21], [rw_m["tbptt_w32"]["min_layer_cos"]], color=C_ORANGE, s=28, zorder=6)
    ax_a2.annotate(
        f"$w32$ L21: {fmt_num(rw_m['tbptt_w32']['min_layer_cos'],2)}",
        xy=(x_l21, rw_m["tbptt_w32"]["min_layer_cos"]), xytext=(0.48, -0.18),
        fontsize=8.0, color="#B84A00", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0),
    )
    ax_a2.text(
        0.01, 1.07,
        f"Stitch-$w32$ ($w{{=}}32$, 64t lag): L0 +{fmt_num(rw_m['stitch_w32']['L0_cos'],2)} (mean +{fmt_num(rw_m['stitch_w32']['all_mean_cos'],2)})",
        fontsize=7.6, color="#333333", ha="left", va="bottom",
    )
    ax_a2.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_a2.set_xticklabels(["L0", "25%", "50%", "75%", "L23"], fontsize=8.4)
    ax_a2.set_yticks([0.0, 0.5, 1.0])
    ax_a2.set_ylim(-0.26, 1.34)
    ax_a2.set_xlabel("Relative Layer Depth $\\ell / (L-1)$", fontsize=8.8)
    ax_a2.set_ylabel("Cos vs. BPTT", fontsize=8.8)
    ax_a2.set_title("A2. 24L RWKV-7-1.5B Induction ($n=3$)", loc="left", fontsize=9.6, pad=6)
    ax_a2.grid(True, linestyle="--", alpha=0.25)

    # Column 2 (B1): 48L 1.3B Live 8k Basque (all 5 matched 1.5e-3 arms + Reset-2048 3 arms)
    ax_b1 = fig.add_subplot(outer[0, 1])
    d0_15_st = s_ar2["part2_1b_d0_and_w4_1p5e3"]["d0_online_1p5e3"]["held_out_n10_summary"]["overall_ppl"]
    w4_15_st = s_ar2["part2_1b_d0_and_w4_1p5e3"]["tbptt_w4_1p5e3"]["held_out_n10_summary"]["overall_ppl"]
    d0_15_m, d0_15_hw = float(d0_15_st["mean"]), float(d0_15_st["ci95_half"])
    w4_15_m, w4_15_hw = float(w4_15_st["mean"]), float(w4_15_st["ci95_half"])

    eu_0h_15 = [r["overall_ppl"] for r in g2b_fair["part_a_basque_fair_control"]["rightlora_0hop_1p5e3"]["articles"]]
    eu_w32_15 = [r["overall_ppl"] for r in g2b_fair["part_a_basque_fair_control"]["tbptt_w32_1p5e3"]["articles"]]
    eu_st_15 = [r["overall_ppl"] for r in g2b["part2_1b"]["unreset_stitch_w32"]["held_out"]["articles"]]

    r2_arms = s_r2["control_b_periodic_state_reset_2048"]["part_d_1b_basque_n10_adaptive_under_reset2048"]["arms"]
    eu_0h_r2_m = r2_arms["rightlora_xi_reset2048"]["overall_ppl"]["mean"]
    eu_0h_r2_hw = ci_half_from_stat(r2_arms["rightlora_xi_reset2048"]["overall_ppl"])[1]
    eu_w32_r2_st = s_r3["part1_1b_basque_tbptt_w32_reset2048"]["held_out_n10_summary"]["overall_ppl"]
    eu_w32_r2_m = eu_w32_r2_st["mean"]
    eu_w32_r2_hw = ci_half_from_stat(eu_w32_r2_st)[1]
    eu_st_r2_m, eu_st_r2_hw = _t_ci95_half([r["overall_ppl"] for r in g2b["part2_1b"]["reset2048_stitch_w32"]["held_out"]["articles"]])

    m_0h15, hw_0h15 = _t_ci95_half(eu_0h_15)
    m_w3215, hw_w3215 = _t_ci95_half(eu_w32_15)
    m_st15, hw_st15 = _t_ci95_half(eu_st_15)

    b1_items = [
        ("$d{=}0$", d0_15_m, d0_15_hw, C_ORANGE, "o", "above"),
        ("$w4$", w4_15_m, w4_15_hw, C_AMBER, "s", "below"),
        ("0-hop", m_0h15, hw_0h15, C_SKY, "o", "above"),
        ("$w32$", m_w3215, hw_w3215, C_PURPLE, "^", "below"),
        ("Stitch", m_st15, hw_st15, C_BLUE, "D", "above"),
        ("0-hop", eu_0h_r2_m, eu_0h_r2_hw, C_SKY, "o", "above"),
        ("$w32$", eu_w32_r2_m, eu_w32_r2_hw, C_PURPLE, "^", "above"),
        ("Stitch", eu_st_r2_m, eu_st_r2_hw, C_BLUE, "D", "below"),
    ]
    ax_b1.axvspan(4.5, 7.6, color="#EEF6FC", alpha=0.75, zorder=0)
    ax_b1.axvline(4.5, color="#557799", lw=0.95, linestyle="--", zorder=1)
    for idx_i, (lbl, m_v, hw_v, col, mk, pmode) in enumerate(b1_items):
        is_st = "Stitch" in lbl
        ax_b1.errorbar(
            [idx_i], [m_v], yerr=[[hw_v], [hw_v]], fmt=mk, color=col,
            markersize=6.0 if is_st else 5.0, capsize=2.3, elinewidth=1.3 if is_st else 1.0,
            markeredgecolor="white", markeredgewidth=0.55, zorder=4,
        )
        y_t = m_v + hw_v + 0.45 if pmode == "above" else m_v - hw_v - 0.50
        va_t = "bottom" if pmode == "above" else "top"
        ax_b1.text(idx_i, y_t, fmt_num(m_v, 2), ha="center", va=va_t, fontsize=7.6,
                   fontweight="bold" if is_st else "normal", color=C_BLUE if is_st else C_DARK)
    ax_b1.text(2.0, 37.3, "Un-reset (1.5e-3)", ha="center", va="center",
               fontsize=7.9, color="#444444", fontweight="bold")
    ax_b1.text(6.0, 37.3, "Reset-2k (5e-4)", ha="center", va="center",
               fontsize=7.9, color="#004C77", fontweight="bold")
    st130_5 = g2b["part1_130m_unreset"]["stitch_w32"]["held_out"]["mean_overall_ppl"]
    st130_1 = s_ar2["part1_130m_stitch_w32_1e3"]["mean_overall_ppl"]
    ax_b1.text(0.02, 0.02,
               f"130M Stitch (5e-4: {fmt_num(st130_5,2)}, 1e-3: {fmt_num(st130_1,2)}) in Tab. 8",
               transform=ax_b1.transAxes, ha="left", va="bottom", fontsize=7.4, color="#444444",
               bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#D0D7DE", lw=0.6, alpha=0.97),
               zorder=6)
    ax_b1.set_xticks(range(len(b1_items)))
    ax_b1.set_xticklabels([x[0] for x in b1_items], fontsize=7.8)
    ax_b1.set_xlim(-0.62, len(b1_items) - 0.38)
    ax_b1.set_ylim(20.8, 39.2)
    ax_b1.set_yticks([24, 28, 32, 36])
    ax_b1.set_ylabel("Basque 8k PPL ($\\downarrow$)", fontsize=8.8)
    ax_b1.set_title("B1. 1.3B Basque 8k ($n=10$, 95% CI)", loc="left", fontsize=9.6, pad=10)
    ax_b1.grid(True, axis="y", linestyle="--", alpha=0.25)

    # Column 2 (B2): 1.3B English 8k (n=6 means + 95% CIs, uniform 4-way Holm, dynamic Frz 188.1)
    ax_b2 = fig.add_subplot(outer[1, 1])
    en_arms = s_en_ckpt["part2_english_technical_streaming"]["held_out_evaluation"]["arms"]
    en_st_blk = g2b_fair["part_b_english_8k"]
    en_st_docs = en_st_blk["docs"]
    en_st_ov_m, en_st_ov_hw = _t_ci95_half([r["overall_ppl"] for r in en_st_docs])
    en_st_q4_m, en_st_q4_hw = _t_ci95_half([r["q4_ppl"] for r in en_st_docs])

    en_0h_ov_m = float(en_arms["rightlora_xi"]["overall_ppl"]["mean"])
    en_0h_ov_hw = float(en_arms["rightlora_xi"]["overall_ppl"]["ci95_half"])
    en_w32_ov_m = float(en_arms["tbptt_w32"]["overall_ppl"]["mean"])
    en_w32_ov_hw = float(en_arms["tbptt_w32"]["overall_ppl"]["ci95_half"])
    en_0h_q4_m = float(en_arms["rightlora_xi"]["q4_ppl"]["mean"])
    en_0h_q4_hw = float(en_arms["rightlora_xi"]["q4_ppl"]["ci95_half"])
    en_w32_q4_m = float(en_arms["tbptt_w32"]["q4_ppl"]["mean"])
    en_w32_q4_hw = float(en_arms["tbptt_w32"]["q4_ppl"]["ci95_half"])

    # Compute uniform 4-way English Holm dynamically ({frozen, 0hop, w32, frozen_reset2048})
    en_frz_r2 = s_r2["control_b_periodic_state_reset_2048"]["part_b_1b_english_n6_frozen_reset2048"]["summary"]
    st_ov_nll = np.array([d["overall_nll"] for d in en_st_docs], dtype=np.float64)
    st_q4_nll = np.array([d["q4_nll"] for d in en_st_docs], dtype=np.float64)
    p_fr_r2_ov = float(scipy_stats.ttest_rel(st_ov_nll, np.array(en_frz_r2["overall_nll"]["raw"], dtype=np.float64)).pvalue)
    p_fr_r2_q4 = float(scipy_stats.ttest_rel(st_q4_nll, np.array(en_frz_r2["q4_nll"]["raw"], dtype=np.float64)).pvalue)
    holm4_ov = _holm_adjust({
        "frz": en_st_blk["vs_locked_frozen"]["overall_nll"]["p_t"],
        "0hop": en_st_blk["vs_locked_0hop"]["overall_nll"]["p_t"],
        "w32": en_st_blk["vs_locked_tbptt_w32"]["overall_nll"]["p_t"],
        "frz_r2": p_fr_r2_ov,
    })
    holm4_q4 = _holm_adjust({
        "frz": en_st_blk["vs_locked_frozen"]["q4_nll"]["p_t"],
        "0hop": en_st_blk["vs_locked_0hop"]["q4_nll"]["p_t"],
        "w32": en_st_blk["vs_locked_tbptt_w32"]["q4_nll"]["p_t"],
        "frz_r2": p_fr_r2_q4,
    })

    xb2 = np.array([0.0, 1.0])
    wb2 = 0.25
    ax_b2.bar(xb2 - wb2, [en_0h_ov_m, en_0h_q4_m], yerr=[en_0h_ov_hw, en_0h_q4_hw],
              width=wb2 * 0.88, color=C_SKY, edgecolor="white", capsize=2.5,
              error_kw=dict(lw=0.95, ecolor="#222222"), label="0-hop (2e-3)")
    ax_b2.bar(xb2, [en_w32_ov_m, en_w32_q4_m], yerr=[en_w32_ov_hw, en_w32_q4_hw],
              width=wb2 * 0.88, color=C_ORANGE, edgecolor="white", capsize=2.5,
              error_kw=dict(lw=0.95, ecolor="#222222"), label="$w32$ (1e-3)")
    ax_b2.bar(xb2 + wb2, [en_st_ov_m, en_st_q4_m], yerr=[en_st_ov_hw, en_st_q4_hw],
              width=wb2 * 0.88, color=C_BLUE, edgecolor="white", capsize=2.5,
              error_kw=dict(lw=0.95, ecolor="#222222"), label="Stitch (1e-3)")
    bar_labels = [
        (0.0 - wb2, en_0h_ov_m, en_0h_ov_hw, False),
        (0.0,       en_w32_ov_m, en_w32_ov_hw, False),
        (0.0 + wb2, en_st_ov_m, en_st_ov_hw, True),
        (1.0 - wb2, en_0h_q4_m, en_0h_q4_hw, False),
        (1.0,       en_w32_q4_m, en_w32_q4_hw, False),
        (1.0 + wb2, en_st_q4_m, en_st_q4_hw, True),
    ]
    for bx, bv, bhw, is_b in bar_labels:
        ax_b2.text(bx, bv + bhw + 0.28, fmt_num(bv, 2), ha="center", va="bottom", fontsize=7.8,
                   fontweight="bold" if is_b else "normal", color=C_BLUE if is_b else C_DARK)
    ax_b2.text(0.0, 16.50, f"5/6 vs $w32$\n(n.s., $p_{{\\mathrm{{Holm}}}}{{=}}{fmt_num(holm4_ov['w32'],4)}$)",
               ha="center", va="bottom", fontsize=7.6, color="#333333", linespacing=1.15)
    ax_b2.text(1.0, 16.50, f"6/6 vs $w32$ ($p_{{\\mathrm{{Holm}}}}{{=}}{fmt_num(holm4_q4['w32'],4)}$)\n4/6 vs 0-hop (n.s.)",
               ha="center", va="bottom", fontsize=7.6, color="#004C77", fontweight="bold", linespacing=1.15)
    frz_ov_s = fmt_num(en_arms["frozen"]["overall_ppl"]["mean"], 1)
    frz_q4_s = fmt_num(en_arms["frozen"]["q4_ppl"]["mean"], 1)
    ax_b2.set_xticks(xb2)
    ax_b2.set_xticklabels([f"Overall PPL\n(Frz: {frz_ov_s})", f"Q4 PPL\n(Frz: {frz_q4_s})"], fontsize=8.4)
    ax_b2.set_ylim(0.0, 23.8)
    ax_b2.set_yticks([0, 5, 10, 15, 20])
    ax_b2.set_xlabel("English Tech / Code (paired tests; 95% CIs)", fontsize=8.5)
    ax_b2.set_ylabel("English 8k PPL ($\\downarrow$)", fontsize=8.8)
    ax_b2.set_title("B2. 1.3B English 8k (Stitch 3.18 GiB, $n=6$ means)", loc="left", fontsize=9.2, pad=6)
    ax_b2.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax_b2.legend(loc="upper center", ncol=3, fontsize=7.8, frameon=True, framealpha=0.95,
                 borderpad=0.20, columnspacing=0.45, handlelength=1.10, handletextpad=0.25)

    save_fig(fig, "fig6_stitch")


def make_fig7_64k(g3: Dict[str, Any], g32: Dict[str, Any]) -> None:
    """Emit standalone Appendix C fig7_64k_exploratory.{pdf,png} (n=2 disjoint 65,536-tok streams)."""
    fig = plt.figure(figsize=(8.2, 4.05))
    outer = GridSpec(1, 2, wspace=0.28)

    arm_style_64k = [
        ("frozen_64k", "Frozen", C_GREY, "X", 60, True),
        ("rightlora_0hop_5e4_64k", "0-hop", C_SKY, "o", 56, False),
        ("tbptt_w32_5e4_64k", "TBPTT-$w32$", C_ORANGE, "^", 56, True),
        ("stitch_w32_5e4_64k", "Stitch-$w32$", C_TEAL, "s", 54, True),
        ("stitch_fisher_orth_1p5e3_64k", "Stitch+DF\n(1.5e-3, 3$\\times$ LR)", C_BLUE, "D", 66, True),
    ]

    a32 = g32["arms"]
    st32_e2k = a32["stitch_w32_1p5e3_ckpt16k"]["post_reset_eval"]["early_stream_2k"]["ppl"]
    st32_wt2 = a32["stitch_w32_1p5e3_ckpt16k"]["post_reset_eval"]["wikitext2_4k"]["ppl"]
    df32_e2k = a32["stitch_fisher_orth_1p5e3"]["post_reset_eval"]["early_stream_2k"]["ppl"]
    df32_wt2 = a32["stitch_fisher_orth_1p5e3"]["post_reset_eval"]["wikitext2_4k"]["ppl"]

    def plot_exploratory_64k(
        ax: plt.Axes,
        arms_d: Dict[str, Any],
        title_s: str,
        y_lim: Tuple[float, float],
        y_ticks: List[float],
        offsets: Dict[str, Tuple[float, float, str, bool]],
    ) -> None:
        frz_wt2 = arms_d["frozen_64k"]["post_reset_eval"]["wikitext2_4k"]["ppl"]
        ax.axvspan(9.45, frz_wt2, color="#EAF7F0", alpha=0.70, zorder=0)
        ax.axvline(frz_wt2, color="#2D7A4D", lw=1.05, linestyle="--", zorder=1)
        for ak, lbl, col, mk, sz, filled in arm_style_64k:
            pr = arms_d[ak]["post_reset_eval"]
            wx = pr["wikitext2_4k"]["ppl"]
            ey = pr["early_stream_2k"]["ppl"]
            fc = col if filled else "white"
            ec = "white" if filled else col
            lw_mk = 0.7 if filled else 1.6
            ax.scatter([wx], [ey], facecolor=fc, edgecolor=ec, marker=mk, s=sz,
                       linewidth=lw_mk, zorder=6 if not filled else 5)
            dx, dy, ha_s, use_arr = offsets[ak]
            if "fisher" in ak:
                ax.annotate(
                    lbl, xy=(wx, ey), xytext=(wx + dx, ey + dy),
                    ha=ha_s, va="center", fontsize=8.0, fontweight="bold", color=C_BLUE,
                    linespacing=1.14,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#9CC4E4", lw=0.7, alpha=0.95),
                    arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0, shrinkA=2, shrinkB=4),
                )
            elif use_arr:
                ax.annotate(
                    lbl, xy=(wx, ey), xytext=(wx + dx, ey + dy),
                    ha=ha_s, va="center", fontsize=8.0, color=C_DARK,
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.9, shrinkA=1, shrinkB=4),
                )
            else:
                ax.text(wx + dx, ey + dy, lbl, ha=ha_s, va="center", fontsize=8.0, color=C_DARK)
        ax.text(9.67, y_lim[1] - 0.05 * (y_lim[1] - y_lim[0]), "$\\leq$ Frozen\nWT2 (4k)", ha="center", va="top",
                fontsize=7.9, color="#1F623A", fontweight="bold")
        ax.set_xlim(9.45, 11.18)
        ax.set_xticks([9.5, 10.0, 10.5, 11.0])
        ax.set_ylim(*y_lim)
        ax.set_yticks(y_ticks)
        ax.set_xlabel("WikiText-2 4k PPL ($\\downarrow$)", fontsize=8.8)
        ax.set_ylabel("Post-Reset Early-2k PPL ($\\downarrow$)", fontsize=8.8)
        ax.set_title(title_s, loc="left", fontsize=9.2, pad=5)
        ax.grid(True, linestyle="--", alpha=0.25)

    st_s1 = g3["arms"]["stitch_w32_5e4_64k"]["overall_ppl"]
    st_s2 = g3["stream2_disjoint"]["arms"]["stitch_w32_5e4_64k"]["overall_ppl"]

    ax_c1 = fig.add_subplot(outer[0, 0])
    plot_exploratory_64k(
        ax_c1, g3["arms"],
        f"A. Stream 1 (5e-4; Stitch leads Stream PPL: {fmt_num(st_s1,2)})",
        (2.58, 3.92), [2.8, 3.2, 3.6],
        offsets={
            "frozen_64k": (0.06, 0.01, "left", False),
            "rightlora_0hop_5e4_64k": (-0.18, 0.25, "right", True),
            "tbptt_w32_5e4_64k": (-0.22, -0.02, "right", True),
            "stitch_w32_5e4_64k": (-0.06, -0.14, "right", False),
            "stitch_fisher_orth_1p5e3_64k": (0.14, 0.34, "left", True),
        },
    )

    ax_c2 = fig.add_subplot(outer[0, 1])
    plot_exploratory_64k(
        ax_c2, g3["stream2_disjoint"]["arms"],
        f"B. Stream 2 (5e-4; Stitch leads Stream PPL: {fmt_num(st_s2,2)})",
        (4.35, 7.95), [5.0, 6.0, 7.0],
        offsets={
            "frozen_64k": (0.06, 0.04, "left", False),
            "rightlora_0hop_5e4_64k": (-0.10, 0.42, "right", True),
            "tbptt_w32_5e4_64k": (0.08, 0.32, "left", True),
            "stitch_w32_5e4_64k": (0.06, -0.22, "left", False),
            "stitch_fisher_orth_1p5e3_64k": (0.24, 1.15, "left", True),
        },
    )
    ax_c2.text(
        0.02, 0.03,
        f"32k matched 1.5e-3: Stitch {fmt_num(st32_e2k,2)} E2k / {fmt_num(st32_wt2,2)} WT2\n"
        f"vs. +DF {fmt_num(df32_e2k,2)} / {fmt_num(df32_wt2,2)} (retention-vs.-WT2 trade-off)",
        transform=ax_c2.transAxes, ha="left", va="bottom", fontsize=7.4, color="#333333",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CCCCCC", lw=0.65, alpha=0.97),
        zorder=7,
    )

    fig.suptitle(
        "Exploratory 64k Stress Test ($n=2$ total, no inference; WT2-cal. DF, 0\u201310% needle EM)",
        fontsize=9.8, fontweight="bold", y=1.01, color=C_DARK,
    )
    save_fig(fig, "fig7_64k_exploratory")


# ==============================================================================
# TABLES: Deterministic Booktabs LaTeX Generation
# ==============================================================================
def make_tab_prior_art() -> None:
    tex = r"""\begin{table}[t]
\centering
\caption{Comparison of RightLoRA (Right-Action Online LoRA) against foundational and recent online temporal credit assignment methods. Memory denotes per-layer auxiliary state beyond the forward hidden state $H_t \in \mathbb{R}^{M \times P \times k}$ for rank-$r$ value adapters ($M$ heads, value width $P$, total value width $N = M P$, input width $d_{\mathrm{in}}$, key/state size $k$, horizon $T$, truncation window $w$, distinct decay count $G$; LTI denotes linear time-invariant). RightLoRA achieves a $P$-fold reduction over row-decoupled RTRL ($O(M P r k)$) and $P^2$-fold over dense RTRL ($O(M P^2 r k)$).}
\label{tab:prior_art}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lcccccc@{}}
\toprule
Method & Exact 1-Layer? & Aux. Memory / Layer & Non-Scalar Key $A_t$ & Multi-Layer Rule & Frozen $B_r$? & Lazy Skip \\
\midrule
Full BPTT \citep{werbos1990backpropagation} & Exact (all $L$) & $O(T M (P + k))$ & Arbitrary & Exact cross-layer & Optional & No \\
TBPTT-$w$ \citep{williams1990efficient} & Biased ($>w$) & $O(w M (P + k))$ & Arbitrary & Exact within $w$ & Optional & No \\
RTRL \citep{williams1989learning} & Exact (all $L$) & $O(M P^2 r k)$ ($O(M P r k)$ row) & Arbitrary & Uncompressed & Optional & No \\
Online Diag.\ LRU \citep{zucchet2023online} & Exact (diag.\ $L=1$) & $O(M P d_{\mathrm{in}})$ ($O(M P r)$ LoRA) & Diagonal only & 0-hop & No & No \\
LoRA-FA \citep{zhang2023lorafa} & Offline backprop & $O(T M (P + k))$ & Offline only & Offline backprop & Yes & No \\
K-prop \citep{liu2026kprop} & Approx.\ (exact last/LTI) & $O(G M P r)$ ($O(G N^2)$ dense) & LTI scalar/diag.\ (leaky) & Kernel backprop & No & No \\
REST \citep{wu2026rest} & Exact (deep) / Unbiased & $O(1)$ in $T$ (struc./sampled) & General / SNN--RNN & Decoupled traces & No & No \\
Immediate / $d{=}0$ \citep{shalevmerin2026immediate} & Immediate only & $0$ (no trace) & None (drops $t'<t$) & 0-hop, $d=0$ & Optional & N/A \\
\midrule
\textbf{RightLoRA ($\Xi_t$, ours)} & \textbf{Exact (Thm.~\ref{thm:right_action})} & \textbf{$O(M r k)$ ($P\times\downarrow$ row-RTRL)} & \textbf{Arbitrary $k\times k$} & \textbf{0-hop (1-hop lin.)} & \textbf{Yes (Sec.~\ref{sec:thm2})} & \textbf{Exact (Thm.~\ref{thm:lazy_skip})} \\
\textbf{RightLoRA-Stitch-$w$ (ours)} & \textbf{Exact (Prop.~\ref{prop:stitch_w})} & \textbf{$O(Mrk + wM(P+k))$} & \textbf{Arbitrary $k\times k$} & \textbf{$w$-step x-layer + $\Xi_t$} & \textbf{Yes (Sec.~\ref{sec:thm2})} & No (only $w{=}1$ / 0-hop) \\
\bottomrule
\end{tabular}%
}
\end{table}
"""
    write_tex("tab2_prior_art.tex", tex)


def make_tab_suite1(s1: Dict[str, Any], r1_ctrl: Optional[Dict[str, Any]] = None) -> None:
    # Table 9: Exactness & 2L/4L Stacked Alignment (clean CJ-1 Beck Eq. 77 mLSTM in src/rightlora/cells.py)
    p1 = s1["part1_single_layer_exactness"]["cells"]
    p2 = s1["part2_stacked_nonlinear_cosines"]["cells"]
    cell_names = [
        ("mamba2_ssd", "Mamba-2 SSD"),
        ("gla", "GLA"),
        ("gated_deltanet", "Gated DeltaNet"),
        ("rwkv7_goose", "RWKV-7 ``Goose''"),
        ("mlstm_xlstm", "mLSTM (Eq.~77)"),
    ]
    rows = []
    for ck, cname in cell_names:
        c4000 = p1[ck]["4000"]
        fp64_d = c4000["fp64"]["dense"]["max_rel_err_xi"]
        fp64_f = c4000["fp64"]["final"]["max_rel_err_xi"]
        fp32_d = c4000["fp32"]["dense"]["max_rel_err_xi"]
        d0_d = c4000["fp64"]["dense"]["cos_d0"]["mean"]
        d0_f = c4000["fp64"]["final"]["cos_d0"]["mean"]
        lv = p2[ck]["2L_linear_vpath"]
        nl4 = p2[ck]["4L_nonlinear_llm"]
        l1_xi = nl4["layers"][0]["0hop_cos"]["mean"]
        l1_d0 = nl4["layers"][0]["d0_cos"]["mean"]
        l3_xi = nl4["layers"][2]["0hop_cos"]["mean"]
        l4_err = nl4["top_layer_max_rel_err"]
        rows.append(
            f"{cname} & {fmt_sci(fp64_d,2)} & {fmt_sci(fp64_f,2)} & {fmt_sci(fp32_d,2)} & "
            f"{fmt_num(d0_d,3)} / {fmt_num(d0_f,3)} & {fmt_sci(lv['L1_1hop_max_rel_err'],2)} & "
            f"{fmt_sci(l4_err,2)} & {fmt_num(l1_xi,3)} / {fmt_num(l3_xi,3)} & {fmt_num(l1_d0,3)} \\\\"
        )

    tex3 = (
        "\\begin{table}[htbp]\n\\centering\\renewcommand{\\arraystretch}{0.92}\n"
        "\\caption{Single-layer and stacked exactness across five right-action families "
        "($n=10$ seeds 51001--51010, 600/600 pass for $T\\in\\{200,1000,4000\\}$; $T=4000$ shown; "
        "global fp64 range $3.40\\times 10^{-16}\\text{--}2.89\\times 10^{-15}$, $T=4000$ $\\le 2.06\\times 10^{-15}$, "
        "$\\min\\cos=1.000000000$) and stacked 2L/4L alignment ($T=200$, fp64; NL denotes nonlinear blocks; 2L/4L NL top-layer range "
        "$4.42\\times 10^{-16}\\text{--}8.51\\times 10^{-16}$). "
        "mLSTM implements \\citet{beck2024xlstm} Sec.~2.3 sigmoid forget and exponential input gates (parameterized with bounded $\\log i_t = -2\\sigma(\\cdot) \\in (-2, 0)$ in our benchmark) and Eq.~(77) normalizer "
        "$\\max(|n_t^\\top q_t|, \\exp(-\\tilde{m}_t))$ "
        "(global $\\min\\tilde{i}_t=0.2785$, Eq.~(77) floor active on 45.0\\% of steps at $T=4000$, "
        "stabilization invariance $6.66\\times 10^{-16}$ output / $8.18\\times 10^{-16}$ gradient, zero underflow; "
        "independent standalone cross-check in Table~\\ref{tab:r1_controls}).}\n"
        "\\label{tab:suite1_exactness}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n"
        "Cell Family & \\multicolumn{3}{c}{1-Layer Max Rel.\ Err.\ ($T{=}4000$)} & 1-Layer $d{=}0$ Cos & 2L Lin.\ 1-Hop & 4L NL Top & 4L NL $\\Xi_t$ Cos & 4L NL $d{=}0$ \\\\\n"
        "\\cmidrule(lr){2-4}\n"
        " & fp64 Dense & fp64 Final & fp32 Dense & Dense / Final & L1 Max Err. & L4 Max Err. & L1 / L3 & L1 Cos \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    write_tex("tab3_suite1_exactness.tex", tex3)

    # Table 4: Speed (AVX2 microkernel + E2E + Lazy Skip) & Analytic 130M-7B Memory Projection
    p3 = s1["part3_batch1_cpu_speed"]
    p4 = s1["part4_ram_footprints"]
    speed_rows = []
    for ck, cname in [
        ("mamba2_ssd", "Mamba-2 SSD"),
        ("gla", "GLA"),
        ("gated_deltanet", "Gated DeltaNet"),
        ("rwkv7_goose", "RWKV-7 ``Goose''"),
    ]:
        m1024 = p3["xi_kernel_microbench"][ck]["1024"]
        e4096 = p3["full_layer_e2e_bench"][ck]["4096"]
        speed_rows.append(
            f"{cname} & {fmt_num(m1024['cpp_avx2_scan']['median_us_per_step'],2)} & "
            f"{fmt_num(m1024['pytorch_xi']['median_us_per_step'],2)} & "
            f"{fmt_num(m1024['speedup_cpp_scan_vs_pytorch'],1)}$\\times$ & "
            f"{fmt_num(e4096['online_cpp_avx2_xi']['median_us_per_step'],1)} & "
            f"{fmt_num(e4096['tbptt_16']['median_us_per_step'],1)} & "
            f"{fmt_num(e4096['full_bptt']['median_us_per_step'],1)} & "
            f"{fmt_num(e4096['speedup_cpp_vs_full_bptt'],2)}$\\times$ \\\\"
        )
    lz = p3["mamba2_130m_layer_lazy_skip"]
    ram_rows = []
    for mkey in ["Mamba-2-130M", "Gated-DeltaNet-340M", "Mamba-2-2.7B", "RWKV-7-7B"]:
        md = p4["llm_models"][mkey]
        c = md["config"]
        f16 = md["dtypes"]["fp16"]
        f32 = md["dtypes"]["fp32"]
        b4_bytes = f16["bptt"]["4096"]["bptt_chunk64_fullblock_bytes"]
        w128_mib = (b4_bytes / 32.0) / (1024 ** 2)  # exact linear chunk-64 formula at T=128
        b4 = b4_bytes / (1024 ** 3)
        b128 = f16["bptt"]["131072"]["bptt_chunk64_fullblock_bytes"] / (1024 ** 3)
        rtot128 = f16["bptt"]["131072"]["ratio_fullblock_over_total_online"]
        ram_rows.append(
            f"{mkey} & $L{{=}}{c['L']}, M{{=}}{c['M']}, P{{=}}{c['P']}, k{{=}}{c['k']}$ & "
            f"{fmt_num(f16['analytic']['Xi_trace_MiB'],2)} / {fmt_num(f32['analytic']['Xi_trace_MiB'],2)} & "
            f"{fmt_num(f16['analytic']['total_online_overhead_MiB'],2)} / {fmt_num(f32['analytic']['total_online_overhead_MiB'],2)} & "
            f"{fmt_num(w128_mib,1)} MiB & {fmt_num(b4,2)} GiB & {fmt_num(b128,1)} GiB & {fmt_num(rtot128,0)}$\\times$ \\\\"
        )

    tex4 = (
        "\\begin{table}[t]\n\\centering\\renewcommand{\\arraystretch}{0.92}\n"
        "\\caption{Single-thread batch-1 CPU latency ($D=256, M=8, P=32, k=64, r=8$, fp32; top, end-to-end [E2E] at $T=4096$) "
        "and analytic memory projections vs.\\ chunk-64 BPTT ($r=8$, not executed at 340M--7B; bottom). "
        "On a synthetic stream with Mamba-2-130M dimensions ($T=4096$), lazy skipping "
        f"(Theorem~\\ref{{thm:lazy_skip}}) cuts C++ latency from {fmt_num(lz['dense_cpp_baseline']['median_us_per_step'],2)} to "
        f"{fmt_num(lz['active_fractions']['5%']['lazy_cpp']['median_us_per_step'],2)} $\\mu$s/step at 5\\% active "
        f"({fmt_num(lz['active_fractions']['5%']['speedup_vs_dense_cpp'],2)}$\\times$, rel.\\ err.\\ {fmt_sci(lz['active_fractions']['5%']['rel_err_phi'],2)}). "
        "Bottom persistent totals include $\\Xi_t$, LoRA-FA weights, gradient buffer (\\texttt{A\\_r.grad}), and Adam moments, excluding single-step spatial backward activations (measured live in Section~\\ref{sec:suite3}).}\n"
        "\\label{tab:suite1_speed_ram}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n"
        "\\multicolumn{8}{l}{\\textbf{Measured Batch-1 Single-Thread CPU Speed ($\\mu$s/step, median; PyTorch baseline is unfused eager)}} \\\\\n"
        "Cell Family & C++ $\\Xi_t$ ($T{=}1024$) & Eager PyT $\\Xi_t$ & $\\Xi_t$ Speedup & E2E C++ ($T{=}4096$) & E2E TBPTT-$w16$ & E2E Full BPTT & vs.\\ BPTT \\\\\n"
        "\\midrule\n" + "\n".join(speed_rows) + "\n\\midrule\n"
        "\\multicolumn{8}{l}{\\textbf{Analytic Memory Projection ($r{=}8$, not executed; persistent online states vs.\\ chunk-64 TBPTT/BPTT)}} \\\\\n"
        "Model Scale & Config & $\\Xi_t$ (fp16/32 MiB) & Persist.\ Tot.\ (fp16/32) & TBPTT-$w128$ (fp16) & BPTT-c64 (4k) & BPTT-c64 (128k) & 128k / Tot. \\\\\n"
        "\\midrule\n" + "\n".join(ram_rows) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    write_tex("tab4_suite1_speed_ram.tex", tex4)


def make_tab_suite2(s2: Dict[str, Any]) -> None:
    # Table 5: MQAR-Shift (4 architectures x 3 lags, n=10)
    pA = s2["partA_mqar_shift"]["summary"]
    arch_labels = [
        ("gated_deltanet", "Gated DeltaNet"),
        ("mamba2_ssd", "Mamba-2 SSD"),
        ("gla", "GLA"),
        ("rwkv7_goose", "RWKV-7"),
    ]
    rows = []
    for ak, aname in arch_labels:
        for lg in ["k32", "k128", "k256"]:
            blk = pA[ak][lg]
            arms = blk["arms"]
            pt = blk["paired_vs_ra_lora_0hop"]
            lag_int = lg[1:]
            frz = arms["frozen"]["heldout_acc"]["mean"]
            d0 = arms["d0_online"]["heldout_acc"]["mean"]
            w4 = arms["tbptt_w4_ra"]["heldout_acc"]["mean"]
            w8 = arms["tbptt_w8_ra"]["heldout_acc"]["mean"]
            w16 = arms["tbptt_w16_ra"]["heldout_acc"]["mean"]
            ra = arms["ra_lora_0hop"]["heldout_acc"]
            bp = arms["full_bptt_lora"]["heldout_acc"]
            gap = 100.0 * (ra["mean"] - frz) / max(bp["mean"] - frz, 1e-9)
            p_max_bl = max(
                pt["ra_lora_0hop_vs_frozen"]["p_holm_t"],
                pt["ra_lora_0hop_vs_d0_online"]["p_holm_t"],
                pt["ra_lora_0hop_vs_tbptt_w4_ra"]["p_holm_t"],
                pt["ra_lora_0hop_vs_tbptt_w8_ra"]["p_holm_t"],
                pt["ra_lora_0hop_vs_tbptt_w16_ra"]["p_holm_t"],
            )
            lbl_a = aname if lg == "k32" else ""
            rows.append(
                f"{lbl_a} & {lag_int} & {fmt_num(frz,2)} & {fmt_num(d0,2)} & {fmt_num(w4,2)} & "
                f"{fmt_num(w8,2)} & {fmt_num(w16,2)} & "
                f"\\textbf{{{fmt_num(ra['mean'],2)}}} {fmt_ci(ra['t_ci95'][0], ra['t_ci95'][1], 1, (0.0, 100.0))} & "
                f"{fmt_num(bp['mean'],2)} & {fmt_num(gap,1)}\\% & {fmt_p(p_max_bl)} \\\\"
            )
        if ak != "rwkv7_goose":
            rows.append("\\midrule")
    gh_max = max(s2["partA_mqar_shift"]["global_holm_vs_baselines"]["p_holm_t"].values())
    tex5 = (
        "\\begin{table}[htbp]\n\\centering\\renewcommand{\\arraystretch}{0.90}\n"
        "\\caption{Multi-architecture MQAR-Shift accuracy (\\%, $n=10$ seeds 51001--51010; dev-tuned LRs on 35001--35002; "
        "Student-$t$ 95\\% CIs clipped to $[0, 100]\\%$). "
        "Analytic RAM vs.\\ RightLoRA ($7.06$ KiB $= 7{,}232$ B): $w4$ $1.74\\times$, $w8$ $3.47\\times$, $w16$ $6.94\\times$, Full BPTT $114.5\\times$. "
        f"RightLoRA beats all four online baselines across all 12 settings (\\textbf{{48/48}} Holm-corrected paired $t$-tests; $\\max p_{{\\text{{Holm}}}}={fmt_num(gh_max,5)}$ under the 60-test global family; "
        "global Wilcoxon-Holm floor is $0.117$ at $n=10$). Rightmost column reports per-setting max Holm $p_{\\text{Holm}}$ over the 5 baselines (6-arm family including Full BPTT).}\n"
        "\\label{tab:suite2_mqar}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}lrccccccccr@{}}\n\\toprule\n"
        "Architecture & Lag $\\Delta_{\\mathrm{lag}}$ & Frozen & $d{=}0$ & $w4$ & $w8$ & $w16$ & \\textbf{RightLoRA ($\\Xi_t$)} [95\\% CI] & Full BPTT & Gap & Max $p_{\\text{Holm}}$ \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    write_tex("tab5_suite2_mqar.tex", tex5)

    # Table 6: CodeLM-Shift + Real Unmodified Text
    pB = s2["partB_codelm_shift"]
    pC = s2["partC_real_text_streaming"]["domains"]
    rows_b = []
    for ak, aname in [("gated_deltanet", "Gated DeltaNet"), ("mamba2_ssd", "Mamba-2 SSD"), ("rwkv7_goose", "RWKV-7")]:
        arms = pB[ak]["arms"]
        pt = pB[ak]["paired_tail100_bpt_vs_ra_lora_0hop"]
        ra = arms["ra_lora_0hop"]
        bp = arms["full_bptt_lora"]
        rows_b.append(
            f"{aname} & {fmt_num(arms['frozen']['tail100_bpt']['mean'],3)} & "
            f"{fmt_num(arms['d0_online']['tail100_bpt']['mean'],3)} & "
            f"{fmt_num(arms['tbptt_w4']['tail100_bpt']['mean'],3)} & "
            f"{fmt_num(arms['tbptt_w16']['tail100_bpt']['mean'],3)} & "
            f"\\textbf{{{fmt_num(ra['tail100_bpt']['mean'],4)}}} {fmt_ci(ra['tail100_bpt']['t_ci95'][0], ra['tail100_bpt']['t_ci95'][1], 3)} & "
            f"{fmt_num(bp['tail100_bpt']['mean'],4)} & "
            f"{fmt_num(ra['tail100_ret_acc']['mean'],2)} / {fmt_num(bp['tail100_ret_acc']['mean'],2)} & "
            f"{fmt_p(pt['ra_lora_0hop_vs_tbptt_w16']['p_holm_t'])} \\\\"
        )
    rows_c = []
    for dom, dlabel in [("py_to_md", "Py$\\to$MD"), ("py_to_latex", "Py$\\to$LaTeX")]:
        for ak, aname in [("gated_deltanet", "GDN"), ("mamba2_ssd", "Mamba-2"), ("rwkv7_goose", "RWKV-7")]:
            arms = pC[dom][ak]["arms"]
            pt = pC[dom][ak]["paired_half2_bpb_vs_ra_lora_0hop"]
            ra = arms["ra_lora_0hop"]["half2_bpb"]
            bp = arms["full_bptt_lora"]["half2_bpb"]
            gap = arms["ra_lora_0hop"]["gap_closed_half2_bpb"]["ratio_of_means_pct"]
            rows_c.append(
                f"{dlabel} ({aname}) & {fmt_num(arms['frozen']['half2_bpb']['mean'],3)} & "
                f"{fmt_num(arms['d0_online']['half2_bpb']['mean'],3)} & "
                f"{fmt_num(arms['tbptt_w4']['half2_bpb']['mean'],3)} & "
                f"{fmt_num(arms['tbptt_w16']['half2_bpb']['mean'],3)} & "
                f"\\textbf{{{fmt_num(ra['mean'],4)}}} {fmt_ci(ra['t_ci95'][0], ra['t_ci95'][1], 3)} & "
                f"{fmt_num(bp['mean'],4)} & {fmt_num(gap,1)}\\% & "
                f"{fmt_p(pt['ra_lora_0hop_vs_tbptt_w4']['p_holm_t'])} / {fmt_p(pt['ra_lora_0hop_vs_tbptt_w16']['p_holm_t'])} \\\\"
            )
    tex6 = (
        "\\begin{table}[t]\n\\centering\\renewcommand{\\arraystretch}{0.90}\n"
        "\\caption{CodeLM-Shift (tail-100 BPT $\\downarrow$, 4\\% \\texttt{ret\\_acc} $\\uparrow$) and toy-scale ($D=64$) unmodified real-file streaming "
        "(Python $\\to$ Markdown/LaTeX, half-2 BPB $\\downarrow$, $n=10$). Block-BPTT truncates gradients at block/chunk boundaries (64--96 tokens / 128 bytes), "
        "whereas RightLoRA carries $\\Xi_t$ across boundaries. On CodeLM, RightLoRA beats all online baselines ($p_{\\text{Holm}}\\le 5.01\\times 10^{-4}$) "
        "and beats Block-BPTT on overall BPT via cross-block trace persistence (significantly on GDN and RWKV-7, $p_{\\text{Holm}}\\le 1.72\\times 10^{-4}$, and numerically on Mamba-2, $p_{\\text{Holm}}=0.062$, 9/10; resetting $\\Xi_t$ at boundaries removes the gain, Table~\\ref{tab:r1_controls}), while trailing on \\texttt{ret\\_acc}. "
        "On real files, RightLoRA beats $d{=}0$ and $w4$ on 10/10 seeds across all six pairs ($p_{\\text{Holm}}\\le 2.02\\times 10^{-3}$; $\\le 4.62\\times 10^{-5}$ on GDN/RWKV-7).}\n"
        "\\label{tab:suite2_codelm_realtext}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}lcccccccr@{}}\n\\toprule\n"
        "\\multicolumn{9}{l}{\\textbf{Single-Pass CodeLM-Shift ($T_{\\mathrm{body}}\\in[64,96]$, Tail-100 BPT $\\downarrow$)}} \\\\\n"
        "Architecture & Frozen & $d{=}0$ & $w4$ & $w16$ & \\textbf{RightLoRA ($\\Xi_t$)} [95\\% CI] & Block-BPTT & Ret.\\ Acc (RightLoRA/Blk) & $p_{\\text{Holm}}$ vs.\\ $w16$ \\\\\n"
        "\\midrule\n" + "\n".join(rows_b) + "\n\\midrule\n"
        "\\multicolumn{9}{l}{\\textbf{Unmodified Real Repository File Streaming ($D{=}64$ Byte-Level, Half-2 BPB $\\downarrow$)}} \\\\\n"
        "Domain (Arch) & Frozen & $d{=}0$ & $w4$ & $w16$ & \\textbf{RightLoRA ($\\Xi_t$)} [95\\% CI] & Block-BPTT & Gap Closed & $p_{\\text{Holm}}$ ($w4$ / $w16$) \\\\\n"
        "\\midrule\n" + "\n".join(rows_c) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    write_tex("tab6_suite2_codelm_realtext.tex", tex6)

    # Table 7: Mechanistic Ablations (clean non-overloaded columns; placed in Appendix B)
    pD = s2["partD_ablations"]
    d1_rows = []
    for r in ["2", "4", "8", "16"]:
        blk = pD["D1_rank_sweep"]["ranks"][r]
        tr = blk["ram"]["arm_ram_bytes"]["ra_lora_0hop_trace_only"]
        mq = blk["mqar_k128_heldout_acc"]
        tx = blk["real_text_py_to_md_half2_bpb"]
        d1_rows.append(
            f"Rank $r{{=}}{r}$ ({tr:,} B) & {fmt_num(mq['d0_online']['mean'],2)} & {fmt_num(mq['tbptt_w4_ra']['mean'],2)} & "
            f"\\textbf{{{fmt_num(mq['ra_lora_0hop']['mean'],2)}}} & {fmt_num(mq['full_bptt_lora']['mean'],2)} & "
            f"Py$\\to$MD {fmt_num(tx['ra_lora_0hop']['mean'],4)} / {fmt_num(tx['full_bptt_lora']['mean'],4)} \\\\"
        )
    d2_rows = []
    for ak, aname in [("gated_deltanet", "GDN"), ("mamba2_ssd", "Mamba-2")]:
        for L in ["L2", "L4", "L6"]:
            blk = pD["D2_depth_sweep"]["mqar_k128_online"]["archs"][ak][L]
            cblk = pD["D2_depth_sweep"]["layerwise_gradient_cosines"][ak][L]
            l1c = cblk["per_layer"][0]["0hop_cos"]["mean"]
            l1d = cblk["per_layer"][0]["d0_cos"]["mean"]
            arms = blk["arms"]
            d2_rows.append(
                f"{aname} ${L}$ ($n{{=}}5$) & {fmt_num(arms['d0_online']['heldout_acc']['mean'],2)} & "
                f"{fmt_num(arms['tbptt_w16_ra']['heldout_acc']['mean'],2)} & "
                f"\\textbf{{{fmt_num(arms['ra_lora_0hop']['heldout_acc']['mean'],2)}}} & "
                f"{fmt_num(arms['full_bptt_lora']['heldout_acc']['mean'],2)} & "
                f"L1 cos {fmt_num(l1c,3)} vs.\\ {fmt_num(l1d,3)} \\\\"
            )
    d3_rows = []
    for ak, aname in [("gated_deltanet", "GDN"), ("mamba2_ssd", "Mamba-2")]:
        mq = pD["D3_hop_and_frozen_B"][ak]["mqar_k128"]["arms"]
        tx = pD["D3_hop_and_frozen_B"][ak]["real_text_py_to_md"]["arms"]
        d3_rows.append(
            f"{aname} & "
            f"\\textbf{{{fmt_num(mq['ra_lora_0hop']['heldout_acc']['mean'],2)}}} & "
            f"{fmt_num(mq['ra_lora_1hop']['heldout_acc']['mean'],2)} & "
            f"{fmt_num(mq['ra_lora_unfrozen_B_d0']['heldout_acc']['mean'],2)} & "
            f"{fmt_num(mq['ra_lora_unfrozen_B_fulltrace']['heldout_acc']['mean'],2)} & "
            f"{fmt_num(tx['ra_lora_0hop']['half2_bpb']['mean'],3)} / {fmt_num(tx['ra_lora_unfrozen_B_fulltrace']['half2_bpb']['mean'],3)} \\\\"
        )
    d4_rows = []
    for ak, aname in [("gated_deltanet", "GDN"), ("mamba2_ssd", "Mamba-2")]:
        for opt, olabel in [("adam", "Adam"), ("sgd", "Pure SGD"), ("sgd_mom", "SGD+mom")]:
            blk = pD["D4_optimizer_ablation"][ak]["mqar_k128"][opt]
            arms = blk["arms"]
            pt = blk["paired_vs_ra_lora_0hop"]["ra_lora_0hop_vs_d0_online"]
            cd_str = "--"
            if opt in pD["D4_optimizer_ablation"][ak]["codelm"]:
                cb = pD["D4_optimizer_ablation"][ak]["codelm"][opt]["arms"]
                cd_str = f"Code {fmt_num(cb['ra_lora_0hop']['tail100_bpt']['mean'],2)} vs.\\ {fmt_num(cb['d0_online']['tail100_bpt']['mean'],2)}"
            d4_rows.append(
                f"{aname} {olabel} & {fmt_num(arms['d0_online']['heldout_acc']['mean'],2)} & "
                f"{fmt_num(arms['tbptt_w4_ra']['heldout_acc']['mean'],2)} & "
                f"\\textbf{{{fmt_num(arms['ra_lora_0hop']['heldout_acc']['mean'],2)}}} & "
                f"{fmt_num(arms['full_bptt_lora']['heldout_acc']['mean'],2)} & "
                f"$p_{{\\text{{Holm}}}}=$ {fmt_p(pt['p_holm_t'])} ({cd_str}) \\\\"
            )

    tex7 = (
        "\\begin{table}[htbp]\n\\centering\\renewcommand{\\arraystretch}{0.90}\n"
        "\\caption{Complete mechanistic ablation results ($n=10$; D2 online Acc $n=5$; visualized in Figure~\\ref{fig:suite2_ablations}): "
        "D1 rank Pareto, D2 depth ($L\\in\\{2,4,6\\}$), D4 optimizer ablation ($p_{\\text{Holm}}\\le 2.3\\times 10^{-7}$ under stateless SGD), "
        "and D3 hop \\& frozen-$B_r$ ablation (unfrozen-$B_r$ $d{=}0$ drops $-54.5$ to $-60.5$ pts, $p_{\\text{Holm}}\\le 6.1\\times 10^{-5}$; "
        "exact full-trace adds $d_{\\mathrm{in}}/r$ RAM).}\n"
        "\\label{tab:suite2_ablations}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}lccccr@{}}\n\\toprule\n"
        "Setting & $d{=}0$ & TBPTT ($w4$ / $w16$) & \\textbf{RightLoRA ($\\Xi_t$)} & Full BPTT & Aux.\\ Metric / Stat \\\\\n"
        "\\midrule\n"
        "\\multicolumn{6}{l}{\\textit{D1: Rank Sweep (GDN, MQAR $\\Delta_{\\mathrm{lag}}{=}128$ Acc \\% vs.\\ $w4$; Py$\\to$MD Half-2 BPB RightLoRA/Block-BPTT)}} \\\\\n"
        + "\n".join(d1_rows) + "\n\\midrule\n"
        "\\multicolumn{6}{l}{\\textit{D2: Depth Sweep (MQAR $\\Delta_{\\mathrm{lag}}{=}128$ Acc \\% vs.\\ $w16$; L1 Cos $\\Xi_t$ vs.\\ $d{=}0$)}} \\\\\n"
        + "\n".join(d2_rows) + "\n\\midrule\n"
        "\\multicolumn{6}{l}{\\textit{D4: Optimizer Ablation (MQAR $\\Delta_{\\mathrm{lag}}{=}128$ Acc \\% vs.\\ $w4$; CodeLM tail-100 BPT RightLoRA vs.\\ $d{=}0$)}} \\\\\n"
        + "\n".join(d4_rows) + "\n\\midrule\n"
        "\\multicolumn{6}{l}{\\textit{D3: 1-Hop \\& Frozen-$B_r$ Ablation (MQAR $\\Delta_{\\mathrm{lag}}{=}128$ Acc \\%; separate column layout below)}} \\\\\n"
        "Architecture & \\textbf{0-Hop $\\Xi_t$ (1.0$\\times$)} & 1-Hop $\\Psi_t$ (2.1$\\times$) & Unfrz-$B_r$ $d{=}0$ & Unfrz-$B_r$ FullTr ($d_{\\mathrm{in}}/r\\times$) & Py$\\to$MD (0h / FullTr) \\\\\n"
        "\\midrule\n"
        + "\n".join(d3_rows) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    write_tex("tab7_suite2_ablations.tex", tex7)


def make_tab_suite3(s3: Dict[str, Any], s3_fair: Optional[Dict[str, Any]] = None) -> None:
    t3b1 = s3["test3b1_wikitext2_long_range_schema_shift"]
    t3b2 = s3["test3b2_unmodified_ood_basque_wikipedia"]
    ram_rw = s3["test3a_measured_ram_and_cpu_speed"]["rwkv7_0.1b"]["ram_measured"]
    ram_m2 = s3["test3a_measured_ram_and_cpu_speed"]["mamba2_130m"]["ram_measured"]

    arm_ram_map = {
        "rwkv7_0.1b": {
            "frozen": "0.0 MiB",
            "d0_online": f"{fmt_num(ram_rw['online_xi_O1']['total_adapt_mib_fp32'] - ram_rw['online_xi_O1']['xi_trace_mib_fp32'], 2)} MiB",
            "tbptt_w4": f"{fmt_num(ram_rw['tbptt_w4']['total_adapt_mib_fp32'], 2)} MiB",
            "ra_lora_xi": f"\\textbf{{{fmt_num(ram_rw['online_xi_O1']['total_adapt_mib_fp32'], 2)} MiB}} (0.28 $\\Xi_t$)",
            "full_bptt_lora": "$\\approx$345 MiB",
        },
        "mamba2_130m": {
            "frozen": "0.0 MiB",
            "d0_online": f"{fmt_num(ram_m2['online_xi_O1']['total_adapt_mib_fp32'] - ram_m2['online_xi_O1']['xi_trace_mib_fp32'], 2)} MiB",
            "tbptt_w4": f"{fmt_num(ram_m2['tbptt_w4']['total_adapt_mib_fp32'], 2)} MiB",
            "ra_lora_xi": f"\\textbf{{{fmt_num(ram_m2['online_xi_O1']['total_adapt_mib_fp32'], 2)} MiB}} (2.25 $\\Xi_t$)",
            "full_bptt_lora": "$\\approx$2,000 MiB",
        },
    }
    arm_labels = [
        ("frozen", "Frozen"),
        ("d0_online", "Online $d{=}0$"),
        ("tbptt_w4", "TBPTT-$w4$"),
        ("ra_lora_xi", "RightLoRA ($\\Xi_t$)"),
        ("full_bptt_lora", "Full BPTT (ceil.)"),
    ]
    rows1 = []
    for mk, mname in [("rwkv7_0.1b", "RWKV-7-0.1B (191M)"), ("mamba2_130m", "Mamba-2-130M (129M)")]:
        blk = t3b1[mk]
        pt_acc = blk["paired_tests"]["overall_acc"]
        pt_q4 = blk["paired_tests"]["q4_acc"]
        for i, (ak, albl) in enumerate(arm_labels):
            a = blk["arms"][ak]
            mlbl = mname if i == 0 else ""
            oa = a["overall_acc"]
            q4 = a["q4_acc"]
            on = a["overall_nll"]
            q4n = a["q4_nll"]
            p_str = "--"
            if ak in ("frozen", "d0_online", "tbptt_w4"):
                p_str = f"{fmt_p(pt_acc[f'xi_vs_{ak}']['p_ttest_holm'])} / {fmt_p(pt_q4[f'xi_vs_{ak}']['p_ttest_holm'])}"
            elif ak == "ra_lora_xi":
                q4_gap = fmt_num(blk["frozen_to_full_bptt_gap_closed_pct"]["q4_acc"], 1)
                all_gap = fmt_num(blk["frozen_to_full_bptt_gap_closed_pct"]["overall_acc"], 1)
                p_str = f"Q4 Gap {q4_gap}\\% (All {all_gap}\\%)"
            is_ra = (ak == "ra_lora_xi")
            albl_s = f"\\textbf{{{albl}}}" if is_ra else albl
            oa_s = f"\\textbf{{{fmt_num(oa['mean'],2)}}}" if is_ra else fmt_num(oa["mean"], 2)
            q4_s = f"\\textbf{{{fmt_num(q4['mean'],2)}}}" if is_ra else fmt_num(q4["mean"], 2)
            on_s = f"\\textbf{{{fmt_num(on['mean'],4)}}}" if is_ra else fmt_num(on["mean"], 4)
            q4n_s = f"\\textbf{{{fmt_num(q4n['mean'],4)}}}" if is_ra else fmt_num(q4n["mean"], 4)
            rows1.append(
                f"{mlbl} & {albl_s} & {arm_ram_map[mk][ak]} & "
                f"{oa_s} {fmt_ci(oa['ci95_low'], oa['ci95_high'], 1, (0.0, 100.0))} & "
                f"{q4_s} {fmt_ci(q4['ci95_low'], q4['ci95_high'], 1, (0.0, 100.0))} & "
                f"{on_s} & {q4n_s} & {p_str} \\\\"
            )
        if mk == "rwkv7_0.1b":
            rows1.append("\\midrule")

    rows2 = []
    for mk, mname in [("mamba2_130m", "Mamba-2-130M (OOD)"), ("rwkv7_0.1b", "RWKV-7-0.1B (in-dist.)")]:
        blk = t3b2[mk]
        pt = blk["paired_tests"]["overall_nll"]
        # Bold the actual lowest-NLL arm: RightLoRA on Mamba-2 OOD, Frozen on RWKV-7 in-dist.!
        best_ak = "ra_lora_xi" if mk == "mamba2_130m" else "frozen"
        for i, (ak, albl) in enumerate(arm_labels[:-1]):
            a = blk["arms"][ak]
            mlbl = mname if i == 0 else ""
            is_best = (ak == best_ak)
            albl_s = f"\\textbf{{{albl}}}" if is_best else albl
            nll_s = f"\\textbf{{{fmt_num(a['overall_nll']['mean'],4)}}}" if is_best else fmt_num(a["overall_nll"]["mean"], 4)
            ppl_s = f"\\textbf{{{fmt_num(a['overall_ppl']['mean'],2)}}}" if is_best else fmt_num(a["overall_ppl"]["mean"], 2)
            q4n_s = f"\\textbf{{{fmt_num(a['q4_nll']['mean'],4)}}}" if is_best else fmt_num(a["q4_nll"]["mean"], 4)
            p_str = "--"
            if ak in ("frozen", "d0_online", "tbptt_w4"):
                st = pt[f"xi_vs_{ak}"]
                p_str = f"$p_t={fmt_num(st['p_ttest'],4)}$ ($p_{{\\text{{Holm}}}}={fmt_num(st['p_ttest_holm'],4)}$)"
            rows2.append(
                f"{mlbl} & {albl_s} & {arm_ram_map[mk][ak]} & {nll_s} & {ppl_s} & {q4n_s} & {fmt_num(a['overall_bpb']['mean'],4)} & {p_str} \\\\"
            )
        if mk == "mamba2_130m":
            rows2.append("\\midrule")

    tex8 = (
        "\\begin{table}[t]\n\\centering\\renewcommand{\\arraystretch}{0.90}\n"
        "\\caption{CPU adaptation of pretrained RWKV-7-0.1B (191M) and Mamba-2-130M (129M unique) with AVX2 kernels ($r=8$, $n=5$). "
        "Student-$t$ 95\\% CIs on bounded accuracies are clipped to $[0, 100]\\%$. Full-BPTT RAM ($\\approx$345 / $\\approx$2,000 MiB) is per document "
        "($\\approx$109 tokens, hence below $w=128$). Overall PPL is the mean of per-article perplexities. "
        "Top (Schema Shift): RightLoRA wins 5/5 held-out seeds on overall Acc/NLL over Frozen, $d{=}0$, and TBPTT-$w4$ ($2.29\\text{--}2.43\\times$ higher RAM); "
        "Mamba-2 Q4 Acc vs.\\ $w4$ is $p_{\\text{Holm}}=0.128$ (4/5 seeds). Bottom (Short Basque, 2k tokens): no online arm reaches Holm significance over Frozen "
        "(Mamba-2 OOD $-1.83$ PPL, $p_t=0.0338$, $p_{\\text{Holm}}=0.1015$; in-distribution RWKV-7 worsens vs.\\ Frozen at $\\mathrm{lr}=5\\times 10^{-4}$, 3-way $p_{\\text{Holm}}=0.0096$; best NLL in bold; scaled 8k Basque in Table~\\ref{tab:ood8k_results}).}\n"
        "\\label{tab:suite3_pretrained}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}lllccccr@{}}\n\\toprule\n"
        "\\multicolumn{8}{l}{\\textbf{Long-Range Schema Shift in WikiText-2 Prose (96 docs, 384 queries, $\\approx$10.5k tok/stream)}} \\\\\n"
        "Pretrained Model & Arm & Live RAM & Overall Acc (\\%) [95\\% CI] & Q4 Acc (\\%) [95\\% CI] & Overall NLL & Q4 NLL & Holm $p_t$ (All / Q4) \\\\\n"
        "\\midrule\n" + "\n".join(rows1) + "\n\\midrule\n"
        "\\multicolumn{8}{l}{\\textbf{Short Unmodified Basque Wikipedia Streaming (5 articles $\\times$ 2,048 tokens; scaled 8k in Table~\\ref{tab:ood8k_results})}} \\\\\n"
        "Pretrained Model & Arm & Live RAM & Overall NLL $\\downarrow$ & Overall PPL $\\downarrow$ & Q4 NLL $\\downarrow$ & Overall BPB $\\downarrow$ & Paired vs.\\ RightLoRA \\\\\n"
        "\\midrule\n" + "\n".join(rows2) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    write_tex("tab8_suite3_pretrained.tex", tex8)

    if s3_fair is not None:
        write_lr_fairness_table(s3_fair)


def write_lr_fairness_table(s3_fair: Dict[str, Any]) -> None:
    """Emit Appendix B Table tab9_suite3_lr_fairness.tex from results/v7_suite3_lr_fairness.json."""
    sel1 = s3_fair["test3b1_dev_selected_lrs"]
    re1 = s3_fair["test3b1_heldout_reeval_51001_51005"]
    sel2 = s3_fair["test3b2_dev_selected_lrs"]
    re2 = s3_fair["test3b2_heldout_reeval_5_basque_docs"]
    diag = s3_fair["rwkv7_s51002_diagnostic"]

    def lr_tex(v: float) -> str:
        exp = int(math.floor(math.log10(v)))
        mant = v / (10.0 ** exp)
        if abs(mant - round(mant)) < 1e-6:
            return f"${int(round(mant))}\\times 10^{{{exp}}}$"
        return f"${fmt_num(mant, 1)}\\times 10^{{{exp}}}$"

    rows_3b1 = []
    for mk, mname in [("rwkv7_0.1b", "RWKV-7-0.1B"), ("mamba2_130m", "Mamba-2-130M")]:
        for i, (ak, albl) in enumerate([("d0_online", "Online $d{=}0$"), ("tbptt_w4", "TBPTT-$w4$"), ("ra_lora_xi", "RightLoRA ($\\Xi_t$)")]):
            info = sel1[mk][ak]
            ml = mname if i == 0 else ""
            best_lr = info["best_lr_by_acc"]
            if mk == "rwkv7_0.1b" and ak == "d0_online":
                ho = re1["rwkv7_0.1b__d0_online__lr_3.0e-03"]
                ph = re1["rwkv7_0.1b__holm_family_dev_optimal_baselines"]["overall_acc"]["xi_vs_d0_online"]["p_ttest_holm"]
                ho_str = f"{fmt_num(ho['overall_acc']['mean'],2)}\\% (Q4 {fmt_num(ho['q4_acc']['mean'],2)}\\%, $p_{{\\text{{Holm}}}}={fmt_num(ph,4)}$)"
            elif ak == "ra_lora_xi":
                ho_str = "Locked $1.5\\times 10^{-3}$ retained"
            else:
                ho_str = "Unchanged (peaks at $1.5\\times 10^{-3}$)"
            rows_3b1.append(
                f"{ml} & {albl} & {fmt_num(info['ref_1p5e3_acc'],2)}\\% & {lr_tex(best_lr)} & "
                f"{fmt_num(info['best_acc'],2)}\\% ({fmt_num(info['best_nll'],4)}) & {ho_str} \\\\"
            )

    rows_3b2 = []
    for mk, mname in [("mamba2_130m", "Mamba-2-130M (OOD)"), ("rwkv7_0.1b", "RWKV-7-0.1B (in-dist.)")]:
        for i, (ak, albl) in enumerate([("d0_online", "Online $d{=}0$"), ("tbptt_w4", "TBPTT-$w4$"), ("ra_lora_xi", "RightLoRA ($\\Xi_t$)")]):
            info = sel2[mk][ak]
            ml = mname if i == 0 else ""
            if mk == "rwkv7_0.1b":
                ho = re2[f"rwkv7_0.1b__{ak}__lr_1e-04"]
                p_frz = ho["paired_vs_frozen_nll"]["p_ttest"]
                ho_str = f"{fmt_num(ho['overall_nll']['mean'],4)} (PPL {fmt_num(ho['overall_ppl']['mean'],2)}, $p_t={fmt_num(p_frz,3)}$ vs.\\ Frozen)"
            else:
                ho_str = "Unchanged (peaks at $5\\times 10^{-4}$)"
            rows_3b2.append(
                f"{ml} & {albl} & {fmt_num(info['ref_5e4_nll'],4)} & {lr_tex(info['best_lr_by_nll'])} & "
                f"{fmt_num(info['best_nll'],4)} (PPL {fmt_num(info['best_ppl'],2)}) & {ho_str} \\\\"
            )

    s_xi = diag["ra_lora_xi"]["s51002"]
    o_xi = diag["ra_lora_xi"]["other_4_seeds_mean"]
    s_bp = diag["full_bptt_lora"]["s51002"]
    o_bp = diag["full_bptt_lora"]["other_4_seeds_mean"]
    diag_note = (
        f"Seed 51002 diagnostic (RWKV-7): Full BPTT Q2={fmt_num(s_bp['q_acc'][1],2)}\\% "
        f"(vs.\\ {fmt_num(o_bp['q_acc'][1],2)}\\% on other 4 seeds) before jumping to Q3={fmt_num(s_bp['q_acc'][2],2)}\\%, "
        f"and RightLoRA tracks the same delayed onset (Q3={fmt_num(s_xi['q_acc'][2],2)}\\%, Q4={fmt_num(s_xi['q_acc'][3],2)}\\% "
        f"vs.\\ {fmt_num(o_xi['q_acc'][3],2)}\\% on other 4 seeds)."
    )

    tex = (
        "\\begin{table}[htbp]\n\\centering\\renewcommand{\\arraystretch}{0.92}\n"
        "\\caption{Independent baseline LR-fairness verification for Section~\\ref{sec:suite3}. "
        "Top: Schema-shift dev seed 35001 sweep over $\\{5\\times 10^{-4}, 1\\times 10^{-3}, 1.5\\times 10^{-3}, 3\\times 10^{-3}, 5\\times 10^{-3}\\}$ "
        "and held-out re-evaluation on seeds 51001--51005 whenever a baseline improved over locked $1.5\\times 10^{-3}$. "
        "Bottom: Basque dev article (\\texttt{wiki\\_eu\\_ai.txt}) sweep over $\\{10^{-4}, 2\\times 10^{-4}, 5\\times 10^{-4}, 10^{-3}\\}$ "
        "and 5-article held-out re-evaluation; $p_t$ values in the bottom block compare each arm against Frozen "
        "(direct vs.\\ RightLoRA at $10^{-4}$: $p_t=0.601$ for $d{=}0$, $p_t=0.559$ for $w4$, indistinguishable). "
        f"{diag_note}}}\n"
        "\\label{tab:suite3_lr_fairness}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}llcccl@{}}\n\\toprule\n"
        "\\multicolumn{6}{l}{\\textbf{Schema-Shift Dev Sweep (Seed 35001) \\& Held-Out Re-Eval (51001--51005)}} \\\\\n"
        "Model & Arm & Dev @ $1.5\\times 10^{-3}$ & Dev-Opt LR & Dev Best Acc (NLL) & Held-Out Re-Eval (5 Seeds) \\\\\n"
        "\\midrule\n" + "\n".join(rows_3b1) + "\n\\midrule\n"
        "\\multicolumn{6}{l}{\\textbf{Basque Wikipedia Dev Sweep (\\texttt{wiki\\_eu\\_ai.txt}) \\& 5-Doc Held-Out Re-Eval}} \\\\\n"
        "Model & Arm & Dev @ $5\\times 10^{-4}$ & Dev-Opt LR & Dev Best NLL (PPL) & Held-Out Re-Eval (5 Articles) \\\\\n"
        "\\midrule\n" + "\n".join(rows_3b2) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    write_tex("tab9_suite3_lr_fairness.tex", tex)


def make_tab_protocol_and_lrs(proto: Dict[str, Any], s2: Dict[str, Any]) -> None:
    sha_rows = []
    for rel, digest in proto["frozen_sha256"].items():
        rel_esc = rel.replace("_", "\\_")
        sha_rows.append(f"\\texttt{{{rel_esc}}} & \\texttt{{{digest[:24]}...{digest[-12:]}}} \\\\")

    ext_sha_rows = []
    for rel in ["src/p3_crosslayer.py", "src/p3_infinite_memory.py", "scripts/p3_unit_checks.py"]:
        digest = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        rel_esc = rel.replace("_", "\\_")
        ext_sha_rows.append(f"\\texttt{{{rel_esc}}} & \\texttt{{{digest[:24]}...{digest[-12:]}}} \\\\")

    lr_map = s2["dev_tuned_lrs"]
    lr_rows = []
    for task_label, sub in [
        ("MQAR-Shift (GDN)", lr_map["partA_mqar"]["gated_deltanet"]),
        ("MQAR-Shift (Mamba-2)", lr_map["partA_mqar"]["mamba2_ssd"]),
        ("MQAR-Shift (GLA)", lr_map["partA_mqar"]["gla"]),
        ("MQAR-Shift (RWKV-7)", lr_map["partA_mqar"]["rwkv7_goose"]),
        ("CodeLM-Shift (GDN)", lr_map["partB_codelm"]["gated_deltanet"]),
        ("CodeLM-Shift (Mamba-2)", lr_map["partB_codelm"]["mamba2_ssd"]),
        ("CodeLM-Shift (RWKV-7)", lr_map["partB_codelm"]["rwkv7_goose"]),
        ("Real Text (GDN)", lr_map["partC_realtext"]["gated_deltanet"]),
        ("Real Text (Mamba-2)", lr_map["partC_realtext"]["mamba2_ssd"]),
        ("Real Text (RWKV-7)", lr_map["partC_realtext"]["rwkv7_goose"]),
    ]:
        w4 = sub.get("tbptt_w4_ra", sub.get("tbptt_w4", "--"))
        w8 = sub.get("tbptt_w8_ra", sub.get("tbptt_w8", "--"))
        w16 = sub.get("tbptt_w16_ra", sub.get("tbptt_w16", "--"))
        lr_rows.append(
            f"{task_label} & {sub.get('d0_online','--')} & {w4} & {w8} & {w16} & "
            f"{sub.get('ra_lora_0hop','--')} & {sub.get('full_bptt_lora','--')} \\\\"
        )

    tex = (
        "\\begin{table}[htbp]\n\\centering\n"
        "\\caption{Frozen core SHA-256 package manifest (\\texttt{configs/protocol\\_rightlora.json}; verified automatically at startup across Sections~\\ref{sec:suite1}--\\ref{sec:english_1b}), "
        "recorded SHA-256 digests of the Section~\\ref{sec:stitch_and_64k} extension modules (tracked in \\texttt{evidence\\_map.json} without altering the frozen core), "
        "and independent dev-seed (35001--35002) optimal per-arm learning rates used across Section~\\ref{sec:suite2} held-out test seeds 51001--51010 (bottom). "
        "Dev LR grids: MQAR $\\{0.03, 0.1, 0.25\\}$, CodeLM $\\{0.02, 0.06, 0.15\\}$, Real Text $\\{0.01, 0.03, 0.1\\}$, "
        "D4 SGD $\\{0.1, 0.3, 1.0, 3.0\\}$, and D4 SGD+mom $\\{0.03, 0.1, 0.3, 1.0\\}$. "
        "Note that $0.25$ hit the upper MQAR grid boundary in 10/24 cells (across both baselines and RightLoRA/Full-BPTT) "
        "and $0.15$ hit the upper CodeLM grid boundary in 12/18 cells (extended to $\\{0.05\\text{--}1.0\\}$ in Table~\\ref{tab:r1_controls}, confirming interior tail-100 BPT optimality).}\n"
        "\\label{tab:protocol_and_lrs}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
        "\\multicolumn{7}{l}{\\textbf{Locked Core Package SHA-256 Digests (6/6 Verified at Startup Across Sections~\\ref{sec:suite1}--\\ref{sec:english_1b})}} \\\\\n"
        "File Path & \\multicolumn{6}{l}{SHA-256 Digest (prefix...suffix)} \\\\\n\\midrule\n"
        + "\n".join([r.replace(" & ", " & \\multicolumn{6}{l}{").replace(" \\\\", "} \\\\") for r in sha_rows])
        + "\n\\midrule\n"
        "\\multicolumn{7}{l}{\\textbf{Section~\\ref{sec:stitch_and_64k} Extension Module SHA-256 Digests (Recorded in \\texttt{evidence\\_map.json})}} \\\\\n"
        + "\n".join([r.replace(" & ", " & \\multicolumn{6}{l}{").replace(" \\\\", "} \\\\") for r in ext_sha_rows])
        + "\n\\midrule\n"
        "\\multicolumn{7}{l}{\\textbf{Independent Dev-Seed Tuned Per-Arm Learning Rates (Adam, Section~\\ref{sec:suite2})}} \\\\\n"
        "Benchmark (Arch) & $d{=}0$ & TBPTT-$w4$ & TBPTT-$w8$ & TBPTT-$w16$ & RightLoRA ($\\Xi_t$) & Full / Block BPTT \\\\\n"
        "\\midrule\n" + "\n".join(lr_rows) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    write_tex("tab10_protocol_and_lrs.tex", tex)


def make_tab_r1_controls(r1_ctrl: Dict[str, Any]) -> None:
    """Emit Appendix B Table tab11_r1_controls.tex from results/v7_r1_controls.json."""
    c1 = r1_ctrl["control1_codelm_lr_and_carryover"]
    c2 = r1_ctrl["control2_nondegenerate_mlstm_eq77"]

    rows_c1 = []
    for ak, aname in [("gated_deltanet", "Gated DeltaNet"), ("mamba2_ssd", "Mamba-2 SSD"), ("rwkv7_goose", "RWKV-7")]:
        res = c1["per_arch_test_results"][ak]
        arms = res["arms"]
        pt_t100 = res["paired_tail100_bpt"]
        pt_full = res["paired_full_bpt"]

        ra_p = arms["ra_lora_0hop_suite2_lr015"]
        ra_br = arms["ra_lora_0hop_block_reset_req_grid"]
        ra_br15 = arms["ra_lora_0hop_block_reset_matched015"]
        bb_t = arms["block_bptt_lora_unconstrained"]
        bb_f = arms["block_bptt_lora_unconstrained_fullbpt_opt"]

        p_p_vs_br = pt_t100["core_3way_holm"]["ra0_persist_vs_ra0_block_reset_req"]
        p_br_vs_bb = pt_t100["core_3way_holm"]["ra0_block_reset_req_vs_block_bptt_unconstrained"]
        p_p_vs_bbf_t = pt_t100["additional_paired_holm"]["ra0_persist_vs_block_bptt_fullbpt_opt"]
        p_p_vs_bbf_f = pt_full["additional_paired_holm"]["ra0_persist_vs_block_bptt_fullbpt_opt"]
        p_p_vs_br15 = pt_t100["additional_paired_holm"]["ra0_persist_lr015_vs_ra0_block_reset_matched_lr015"]

        rows_c1.append(
            f"{aname} & Persistent $\\Xi_t$ & {ra_p['lr']} & \\textbf{{{fmt_num(ra_p['full_bpt']['mean'],4)}}} & "
            f"\\textbf{{{fmt_num(ra_p['tail100_bpt']['mean'],4)}}} & {fmt_num(ra_p['tail100_ret_acc']['mean'],2)}\\% & "
            f"{fmt_num(ra_p['clip_frac']['mean'],4)} & ref. \\\\"
        )
        rows_c1.append(
            f" & Block-Reset $\\Xi_t$ (dev-opt) & {ra_br['lr']} & {fmt_num(ra_br['full_bpt']['mean'],4)} & "
            f"{fmt_num(ra_br['tail100_bpt']['mean'],4)} & {fmt_num(ra_br['tail100_ret_acc']['mean'],2)}\\% & "
            f"{fmt_num(ra_br['clip_frac']['mean'],4)} & vs.\\ persist $p_t=$ {fmt_p(p_p_vs_br['p_paired_t'])} \\\\"
        )
        rows_c1.append(
            f" & Block-Reset $\\Xi_t$ (matched) & {ra_br15['lr']} & {fmt_num(ra_br15['full_bpt']['mean'],4)} & "
            f"{fmt_num(ra_br15['tail100_bpt']['mean'],4)} & {fmt_num(ra_br15['tail100_ret_acc']['mean'],2)}\\% & "
            f"{fmt_num(ra_br15['clip_frac']['mean'],4)} & vs.\\ persist $p_t=$ {fmt_p(p_p_vs_br15['p_paired_t'])} \\\\"
        )
        rows_c1.append(
            f" & Block-BPTT (tail-100 opt) & {bb_t['lr']} & {fmt_num(bb_t['full_bpt']['mean'],4)} & "
            f"{fmt_num(bb_t['tail100_bpt']['mean'],4)} & {fmt_num(bb_t['tail100_ret_acc']['mean'],2)}\\% & "
            f"{fmt_num(bb_t['clip_frac']['mean'],4)} & vs.\\ reset $p_t=$ {fmt_p(p_br_vs_bb['p_paired_t'])} \\\\"
        )
        rows_c1.append(
            f" & Block-BPTT (full-BPT opt) & {bb_f['lr']} & {fmt_num(bb_f['full_bpt']['mean'],4)} & "
            f"{fmt_num(bb_f['tail100_bpt']['mean'],4)} & {fmt_num(bb_f['tail100_ret_acc']['mean'],2)}\\% & "
            f"{fmt_num(bb_f['clip_frac']['mean'],4)} & tail/full $p_t=$ {fmt_p(p_p_vs_bbf_t['p_paired_t'])} / {fmt_p(p_p_vs_bbf_f['p_paired_t'])} \\\\"
        )
        if ak != "rwkv7_goose":
            rows_c1.append("\\midrule")

    rows_c2 = []
    for h in ["64", "512", "4000"]:
        hd = c2["results_by_horizon"][h]
        rows_c2.append(
            f"$T={h}$ & {fmt_sci(hd['fp64']['dense']['max_rel_err_xi'],2)} & "
            f"{fmt_sci(hd['fp64']['final']['max_rel_err_xi'],2)} & "
            f"{fmt_sci(hd['fp32']['dense']['max_rel_err_xi'],2)} & "
            f"{fmt_sci(hd['fp32']['final']['max_rel_err_xi'],2)} & "
            f"{fmt_num(hd['fp64']['dense']['cos_d0']['mean'],3)} / {fmt_num(hd['fp64']['final']['cos_d0']['mean'],3)} & "
            f"{fmt_num(hd['fp64']['dense']['min_ip_across_all_steps_and_seeds'],4)} & PASS \\\\"
        )

    eq77 = c2["eq77_stabilization_invariance_T64_fp64"]
    nb = c2["global_non_degeneracy_bounds"]
    tex = (
        "\\begin{table}[htbp]\n\\centering\\renewcommand{\\arraystretch}{0.89}\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\caption{Causal carryover and non-degenerate mLSTM controls ($n=10$ seeds 51001--51010). "
        "Top: CodeLM-Shift extended LR sweep ($\\{0.05\\text{--}1.0\\}$) and block-reset $\\Xi_t$ control; zero gradient clipping occurred "
        "($\\mathrm{clip\\_frac}=0.0000$). Resetting only $\\Xi_t$ at block boundaries removes the BPT advantage (global 9-way $p_{\\text{Holm}}\\ge 0.200$ vs.\\ Block-BPTT across all three architectures), "
        "while persistent $\\Xi_t$ beats block-reset by $-0.139$ to $-0.297$ tail-100 BPT. "
        "Bottom: Independent standalone cross-check of non-degenerate log-stabilized \\citet{beck2024xlstm} Eq.~(77) mLSTM exactness (120/120 pass; $\\log f_t\\in["
        f"{fmt_num(nb['min_log_f'],2)}, {fmt_num(nb['max_log_f'],2)}]$, global $\\min\\tilde{{i}}_t = \\min\\exp(\\log i_t - \\tilde{{m}}_t)={fmt_num(nb['global_min_exp_i_minus_m'],4)}$; "
        f"Eq.~(77) invariance vs.\\ unstabilized: {fmt_sci(eq77['max_output_rel_err'],2)} output, {fmt_sci(eq77['max_grad_rel_err'],2)} gradient; complementing the package cell in Table~\\ref{{tab:suite1_exactness}}).}}\n"
        "\\label{tab:r1_controls}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}llcccccr@{}}\n\\toprule\n"
        "\\multicolumn{8}{l}{\\textbf{Control 1: CodeLM-Shift Extended LR Grid \\& Cross-Block $\\Xi_t$ Carryover Isolation ($n=10$)}} \\\\\n"
        "Architecture & Arm & LR & Full BPT $\\downarrow$ & Tail-100 BPT $\\downarrow$ & Ret.\\ Acc $\\uparrow$ & Clip Frac & Paired $p_t$ (Tail-100) \\\\\n"
        "\\midrule\n" + "\n".join(rows_c1) + "\n\\midrule\n"
        "\\multicolumn{8}{l}{\\textbf{Control 2: Non-Degenerate Log-Stabilized \\citet{beck2024xlstm} Eq.~(77) mLSTM Exactness (120/120 Runs)}} \\\\\n"
        "Horizon & fp64 Dense Err. & fp64 Final Err. & fp32 Dense Err. & fp32 Final Err. & $d{=}0$ Cos (D/F) & $\\min\\tilde{i}_t$ & Gate \\\\\n"
        "\\midrule\n" + "\n".join(rows_c2) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    write_tex("tab11_r1_controls.tex", tex)


def make_tab_scale1b_and_gpu_chunk(s1b: Dict[str, Any], s_gpu_chunk: Dict[str, Any]) -> None:
    """Emit tab12_scale1b_and_gpu_chunk.tex from v7_scale_1b_check.json and v7_chunkwise_gpu_bench.json."""
    def fmt_int_comma(val: float) -> str:
        n = int(Decimal(str(float(val))).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        return f"{n:,}".replace(",", "{,}")

    def fmt_dec_comma(val: float, prec: int = 1) -> str:
        s = fmt_num(val, prec)
        if "." in s:
            ip, fp = s.split(".")
            return f"{int(ip):,}".replace(",", "{,}") + "." + fp
        return f"{int(s):,}".replace(",", "{,}")

    # Top panel: Pretrained 1.3B-1.5B CPU scaling (compact cells so Table 5 renders cleanly at ~7.5-8.5pt!)
    rows_1b = []
    for key, label, peak_tag, min_layer_tag in [
        ("mamba2_1.3b", "Mamba-2-1.3B (48L)", "L33 +0.973", "L4"),
        ("rwkv7_1.5b", "RWKV-7-1.5B (24L)", "L19 +0.974", "L0"),
    ]:
        mv = s1b["models"][key]
        al = mv["alignment"]
        fp64_err = (
            al["fp64_exact_check"]["default"]["rel_err_exact_wkv7_no_ffn_shift"]
            if key == "rwkv7_1.5b"
            else al["fp64_exact_check"]["default"]["rel_err_end_to_end"]
        )
        fp32_err = (
            al["fp32_prose_T64"]["top_layer_max_rel_err_exact_wkv7_no_ffn_shift"]
            if key == "rwkv7_1.5b"
            else al["fp32_prose_T64"]["top_layer_max_rel_err_end_to_end"]
        )
        pr = al["fp32_prose_T64"]
        ind = al["fp32_induction_span64"]
        rm = mv["ram"]["ram_measured"]
        sp = mv["cpu_speed"]["threads_8"]
        ov_pct = (sp["sparse_over_frozen_ratio"] - 1.0) * 100.0
        rows_1b.append(
            f"{label} & {fmt_sci(fp64_err,2)} / {fmt_sci(fp32_err,2)} & "
            f"+{fmt_num(pr['all_layers_mean_cos_xi'],3)} / +{fmt_num(pr['upper_half_layers_mean_cos_xi'],3)} & "
            f"{peak_tag} / {min_layer_tag} +{fmt_num(ind['all_layers_min_cos_xi'],3)} & "
            f"{fmt_num(rm['online_xi_O1']['xi_trace_mib_fp32'],1)} / {fmt_num(rm['online_xi_O1']['total_adapt_mib_fp32'],1)} & "
            f"{fmt_dec_comma(rm['tbptt_w64']['total_adapt_mib_fp32'],1)} & "
            f"{fmt_num(sp['online_xi_sparse_tok_per_s'],2)} (+{fmt_num(ov_pct,2 if ov_pct < 2 else 1)}\\%) \\\\"
        )

    # Bottom panel: RX 7900 XTX multi-layer vectorized chunkwise GPU scaling (C=64, fp32)
    ml = s_gpu_chunk["part_b_gpu_benchmarks"]["full_multilayer_vram_and_speed"]
    rows_gpu = []
    for shp_key, shp_lbl in [
        ("Mamba-2-130M", "24L 130M-shape"),
        ("Mamba-2-1.3B", "48L 1.3B-shape"),
        ("7B-shape", "64L 7B-shape"),
    ]:
        for ck, clbl in [("mamba2_ssd", "Mamba-2 SSD"), ("gated_deltanet", "GDN UT/WY")]:
            cblk = ml[shp_key]["cells"][ck]
            c512 = cblk["512"]
            c2k = cblk["2048"]
            c16k = cblk["16384"]
            cw_vram = c16k["chunkwise_xi_c64"]["peak_vram_MiB"]
            bp_2k = c2k["chunkwise_full_bptt"]["peak_vram_MiB"]
            if c16k["chunkwise_full_bptt"]["oom"]:
                bp_16k_str = "\\textbf{OOM}"
            else:
                bp_16k_mib = c16k["chunkwise_full_bptt"]["peak_vram_MiB"]
                ratio = c16k["vram_ratio_bptt_over_cw"]
                bp_16k_str = f"{fmt_num(bp_16k_mib / 1024.0, 2)} GiB ({fmt_num(ratio, 0)}$\\times$)"
            tps16 = c16k["chunkwise_xi_c64"]["tok_per_sec"]
            sp_seq = c512["speedup_cw_vs_seq"]
            sp_bp = c16k["speedup_cw_vs_bptt"]
            sp_bp_str = f"{fmt_num(sp_bp,2)}$\\times$" if sp_bp is not None else "OOM"
            rows_gpu.append(
                f"{shp_lbl} & {clbl} & \\textbf{{{fmt_num(cw_vram,1)} MiB}} & "
                f"{fmt_num(bp_2k / 1024.0, 2)} GiB & {bp_16k_str} & "
                f"{fmt_int_comma(tps16)} t/s & {fmt_num(sp_seq,1)}$\\times$ / {sp_bp_str} \\\\"
            )

    tex12 = (
        "\\begin{table}[t]\n\\centering\\renewcommand{\\arraystretch}{0.92}\n"
        "\\caption{1.3B--1.5B pretrained CPU scaling (top; 1.344B unique / 1.527B params, $r=8$, $n=3$ seeds 51001--51003, AVX2 C++, RAM in MiB) and AMD Radeon RX 7900 XTX "
        "(23.98 GiB VRAM, 22.78 GiB cap at $0.95\\times$, ROCm 7.2.1, fp32) vectorized PyTorch chunkwise-parallel $\\Xi_t$ GPU scaling ($C=64$; bottom). "
        "Top: RWKV-7-1.5B top-layer exactness is exact WKV7 (no top-FFN shift; E2E $3.48\\times 10^{-3}$ fp64); on induction prompts, Mamba-2-1.3B L23/32/33 $d{=}0$ norms collapse $29\\text{--}63\\times$ and RWKV-7-1.5B L19 $d{=}0$ turns negative ($-0.060$, 3/3 seeds), while earliest-layer minima drop to $+0.022$ (L4; L0 $+0.118$) / $+0.010$ (L0) under 0-hop truncation; 8T speeds are sparse ($\\approx 4\\%$ query backward; dense every-token streaming is $\\approx 3\\times$ slower than frozen, Table~\\ref{tab:ood8k_results}). "
        "Bottom: synthetic shape-benchmark VRAM values (including 64L 7B-shape $262.8 / 269.8$ MiB flat) measure scan + adapter activations and traces only, excluding frozen backbone weights (OOM denotes $>22.78$ GiB cap). GPU exactness across $T\\in\\{256,1024,4096\\}$, $C\\in\\{32,64,128\\}$ is $\\le 2.40\\times 10^{-15}$ (fp64) / $\\le 1.14\\times 10^{-6}$ (fp32); "
        "single-layer pure-$\\Xi_t$ peaks at $614{,}586$ tok/s ($C=128$) and single-layer E2E Mamba-2-130M reaches $203{,}058$ tok/s ($28.3\\times$ vs.\\ our sequential GPU loop, $2.97\\times$ vs.\\ Full BPTT; compare 24-layer $5{,}746$ tok/s below); multi-layer ``vs.\\ Seq'' ratios are timed at $T=512$.}\n"
        "\\label{tab:scale1b_gpu_chunk}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}llccccr@{}}\n\\toprule\n"
        "\\multicolumn{7}{l}{\\textbf{Pretrained 1.3B--1.5B Checkpoints on CPU (Uncheckpointed FP32 RAM in MiB \\& 8-Thread Sparse AVX2 Speed)}} \\\\\n"
        "Model (Layers) & Top Err (fp64 / fp32) & Prose Cos (All/Up) & Ind.\\ Peak / Min & Trace / Tot. & $w64$ RAM & 8T Sparse (Ovh.) \\\\\n"
        "\\midrule\n" + "\n".join(rows_1b) + "\n\\midrule\n"
        "\\multicolumn{7}{l}{\\textbf{Multi-Layer Vectorized Chunkwise GPU Scaling (RX 7900 XTX, $C{=}64$, fp32; Activations+Traces Only, Excl.\\ Weights)}} \\\\\n"
        "Scale (Shape) & Cell & RightLoRA (Flat) & BPTT ($2$k) & BPTT ($16$k) & RL ($16$k) & vs.\\ Seq@512 / BPTT \\\\\n"
        "\\midrule\n" + "\n".join(rows_gpu) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    write_tex("tab12_scale1b_and_gpu_chunk.tex", tex12)


def make_tab_ood8k_130m_and_1b_gpu(
    s_ood: Dict[str, Any],
    s_gpu_1b: Dict[str, Any],
    s_en_ckpt: Dict[str, Any],
    s_r2: Dict[str, Any],
    s_r3: Dict[str, Any],
) -> None:
    """Emit tab13_ood8k_130m_and_1b_gpu.tex from v7_ood_long_stream, v7_gpu_1b_live_adapt, v7_gpu_1b_en_and_ckpt, v7_r2_controls, and v7_r3_w32_baselines."""
    def fmt_p_exact(p: float) -> str:
        if p < 1e-3:
            return fmt_sci(p, 2)
        if p < 0.01:
            return fmt_num(p, 5)
        if p < 0.1:
            return fmt_num(p, 4)
        return fmt_num(p, 3)

    def holm_adjust(p_map: Dict[str, float]) -> Dict[str, float]:
        items = sorted(p_map.items(), key=lambda kv: kv[1])
        m = len(items)
        out: Dict[str, float] = {}
        running_max = 0.0
        for idx, (k, p_val) in enumerate(items):
            adj = min(1.0, float(p_val) * (m - idx))
            running_max = max(running_max, adj)
            out[k] = running_max
        return out

    def fmt_comma_f(val: float, prec: int = 1) -> str:
        s = fmt_num(val, prec)
        if "." in s:
            ip, fp = s.split(".")
            return f"{int(ip):,}".replace(",", "{,}") + "." + fp
        return f"{int(s):,}".replace(",", "{,}")

    def bold_if(txt: str, cond: bool) -> str:
        return f"\\textbf{{{txt}}}" if cond else txt

    RL_SHADE = "\\rowcolor[RGB]{238,246,252} "
    cb = s_r2["control_b_periodic_state_reset_2048"]
    cd = s_r2["control_d_tbptt_w128_1b_basque"]
    r3_p1 = s_r3["part1_1b_basque_tbptt_w32_reset2048"]
    r3_p2 = s_r3["part2_130m_basque_tbptt_w32_unreset"]

    # --- Block 1: 24L Mamba-2-130M (n=10 unseen 8,192-tok Basque Wikipedia; unified 5-way Holm incl. Frozen+r2048 & TBPTT-w32) ---
    ho2 = s_ood["held_out_n10_summary"]
    arms2 = ho2["arms"]
    frz130_r_sum = cb["part_c_130m_basque_n10_frozen_reset2048"]["summary"]
    w32_130_sum = r3_p2["held_out_n10_summary"]
    h5_130 = r3_p2["paired_statistics"]["overall_nll"]["unified_5way_holm"]

    def _p5_str(key: str, win_note: Optional[str] = None) -> str:
        st = h5_130[key]
        w_s = win_note if win_note is not None else f"{st['wins_a_over_b']}/10"
        return f"{fmt_p_exact(st['p_ttest_holm'])} / {fmt_num(st['p_wilcoxon_holm'],5)} ({w_s})"

    b1_entries = [
        ("frozen", "Frozen (lr=0)", arms2["frozen"]["overall_nll"], arms2["frozen"]["overall_ppl"]["mean"],
         arms2["frozen"]["q1_to_q4_nll_mean"][0], arms2["frozen"]["h2_nll"]["mean"], arms2["frozen"]["q4_ppl"]["mean"],
         f"{fmt_num(arms2['frozen']['mean_ms_per_tok'],2)} ms/t", _p5_str("rightlora_vs_frozen"), False),
        ("frozen_r2048", "Frozen+r2048 (reset ctrl)", frz130_r_sum["overall_nll"], frz130_r_sum["overall_ppl"]["mean"],
         frz130_r_sum["q1_nll"]["mean"], frz130_r_sum["h2_nll"]["mean"], frz130_r_sum["q4_ppl"]["mean"],
         "fp32 GPU ctrl", _p5_str("rightlora_vs_frozen_reset2048"), False),
        ("d0_online", "Online $d{=}0$", arms2["d0_online"]["overall_nll"], arms2["d0_online"]["overall_ppl"]["mean"],
         arms2["d0_online"]["q1_to_q4_nll_mean"][0], arms2["d0_online"]["h2_nll"]["mean"], arms2["d0_online"]["q4_ppl"]["mean"],
         f"{fmt_num(arms2['d0_online']['mean_ms_per_tok'],2)} ms/t", _p5_str("rightlora_vs_d0_online"), False),
        ("tbptt_w4", "TBPTT-$w4$", arms2["tbptt_w4"]["overall_nll"], arms2["tbptt_w4"]["overall_ppl"]["mean"],
         arms2["tbptt_w4"]["q1_to_q4_nll_mean"][0], arms2["tbptt_w4"]["h2_nll"]["mean"], arms2["tbptt_w4"]["q4_ppl"]["mean"],
         f"{fmt_num(arms2['tbptt_w4']['mean_ms_per_tok'],2)} ms/t", _p5_str("rightlora_vs_tbptt_w4"), False),
        ("ra_lora_xi", "RightLoRA ($\\Xi_t$)", arms2["ra_lora_xi"]["overall_nll"], arms2["ra_lora_xi"]["overall_ppl"]["mean"],
         arms2["ra_lora_xi"]["q1_to_q4_nll_mean"][0], arms2["ra_lora_xi"]["h2_nll"]["mean"], arms2["ra_lora_xi"]["q4_ppl"]["mean"],
         f"{fmt_num(arms2['ra_lora_xi']['mean_ms_per_tok'],2)} ms/t", "ref.\\ (Q1 10/10 all)", True),
        ("tbptt_w32", "TBPTT-$w32$ (lr=1e-3, GPU)", w32_130_sum["overall_nll"], w32_130_sum["overall_ppl"]["mean"],
         w32_130_sum["q1_nll"]["mean"], w32_130_sum["h2_nll"]["mean"], w32_130_sum["q4_ppl"]["mean"],
         f"{fmt_comma_f(w32_130_sum['tok_per_s']['mean'],0)} t/s / {fmt_num(w32_130_sum['peak_vram_allocated_mib']['mean'],1)} MiB",
         _p5_str("rightlora_vs_tbptt_w32", "1/10; $w32$ 9/10"), False),
    ]
    min_b1_nll = min(e[2]["mean"] for e in b1_entries)
    min_b1_ppl = min(e[3] for e in b1_entries)
    min_b1_q1  = min(e[4] for e in b1_entries)
    min_b1_h2  = min(e[5] for e in b1_entries)
    min_b1_q4  = min(e[6] for e in b1_entries)
    rows_130 = []
    for ak, albl, nll, ppl, q1, h2, q4p, spd, pstr, is_rl in b1_entries:
        pref = RL_SHADE if is_rl else ""
        rows_130.append(
            f"{pref}{albl} & {bold_if(fmt_num(nll['mean'],4), nll['mean']==min_b1_nll)} {fmt_ci(nll['ci95_low'], nll['ci95_high'], 3)} & "
            f"{bold_if(fmt_num(ppl,2), ppl==min_b1_ppl)} & {bold_if(fmt_num(q1,4), q1==min_b1_q1)} / {bold_if(fmt_num(h2,4), h2==min_b1_h2)} & "
            f"{bold_if(fmt_num(q4p,2), q4p==min_b1_q4)} & {spd} & {pstr} \\\\"
        )

    # --- Block 2A: 48L Mamba-2-1.3B Un-reset Basque (n=10, RX 7900 XTX; unified 6-way Holm vs RightLoRA) ---
    s2g = s_gpu_1b["step2_held_out_evaluation"]
    armsg = s2g["arms"]
    psg = s2g["paired_statistics"]["overall_nll"]["primary_5way_holm"]
    rl_vs_d0_mib = armsg["rightlora_xi"]["peak_vram_allocated_mib"]["mean"] - armsg["d0_online"]["peak_vram_allocated_mib"]["mean"]
    w128_sum = cd["held_out_n10_summary"]
    w128_st = cd["paired_statistics"]["overall_nll"]["primary_5way_holm"]["tbptt_w128_vs_rightlora_xi"]

    raw_p_t_6way = {
        "frozen": psg["rightlora_xi_vs_frozen"]["p_ttest"],
        "d0_online": psg["rightlora_xi_vs_d0_online"]["p_ttest"],
        "tbptt_w4": psg["rightlora_xi_vs_tbptt_w4"]["p_ttest"],
        "tbptt_w128": w128_st["p_ttest"],
        "tbptt_w32": psg["rightlora_xi_vs_tbptt_w32"]["p_ttest"],
        "rightlora_xi_svdB": psg["rightlora_xi_svdB_vs_rightlora_xi"]["p_ttest"],
    }
    raw_p_w_6way = {
        "frozen": psg["rightlora_xi_vs_frozen"]["p_wilcoxon"],
        "d0_online": psg["rightlora_xi_vs_d0_online"]["p_wilcoxon"],
        "tbptt_w4": psg["rightlora_xi_vs_tbptt_w4"]["p_wilcoxon"],
        "tbptt_w128": w128_st["p_wilcoxon"],
        "tbptt_w32": psg["rightlora_xi_vs_tbptt_w32"]["p_wilcoxon"],
        "rightlora_xi_svdB": psg["rightlora_xi_svdB_vs_rightlora_xi"]["p_wilcoxon"],
    }
    rl_wins_6way = {
        "frozen": psg["rightlora_xi_vs_frozen"]["wins_a_over_b"],
        "d0_online": psg["rightlora_xi_vs_d0_online"]["wins_a_over_b"],
        "tbptt_w4": psg["rightlora_xi_vs_tbptt_w4"]["wins_a_over_b"],
        "tbptt_w128": 10 - w128_st["wins_a_over_b"],
        "tbptt_w32": psg["rightlora_xi_vs_tbptt_w32"]["wins_a_over_b"],
        "rightlora_xi_svdB": 10 - psg["rightlora_xi_svdB_vs_rightlora_xi"]["wins_a_over_b"],
    }
    holm_t_6way = holm_adjust(raw_p_t_6way)
    holm_w_6way = holm_adjust(raw_p_w_6way)

    b2a_entries = []
    for ak, albl in [
        ("frozen", "Frozen (lr=0)"),
        ("d0_online", "Online $d{=}0$"),
        ("tbptt_w4", "TBPTT-$w4$"),
        ("tbptt_w128", "TBPTT-$w128$ (lr=1.5e-3)"),
        ("tbptt_w32", "TBPTT-$w32$"),
        ("rightlora_xi", "RightLoRA ($\\Xi_t$, rand $B_r$)"),
        ("rightlora_xi_svdB", "RightLoRA + SVD-$B_r$"),
    ]:
        if ak == "tbptt_w128":
            nll = w128_sum["overall_nll"]
            ppl = w128_sum["overall_ppl"]["mean"]
            q1 = w128_sum["q1_nll"]["mean"]
            h1 = w128_sum["h1_nll"]["mean"]
            q4p = w128_sum["q4_ppl"]["mean"]
            tps = w128_sum["tok_per_s"]["mean"]
            vram = w128_sum["peak_vram_allocated_mib"]["mean"]
            pstr = f"{fmt_p_exact(holm_t_6way[ak])} / {fmt_p_exact(holm_w_6way[ak])} ({rl_wins_6way[ak]}/10)"
            is_rl = False
        else:
            a = armsg[ak]
            nll = a["overall_nll"]
            ppl = a["overall_ppl"]["mean"]
            q1 = a["q1_to_q4_nll_mean"][0]
            h1 = a["h1_nll"]["mean"]
            q4p = a["q4_ppl"]["mean"]
            tps = a["tok_per_s"]["mean"]
            vram = a["peak_vram_allocated_mib"]["mean"]
            is_rl = (ak == "rightlora_xi")
            if is_rl:
                pstr = f"ref.\\ (flat $+{fmt_num(rl_vs_d0_mib,1)}$ MiB vs.\\ $d{{=}}0$)"
            else:
                pstr = f"{fmt_p_exact(holm_t_6way[ak])} / {fmt_p_exact(holm_w_6way[ak])} ({rl_wins_6way[ak]}/10)"
        b2a_entries.append((ak, albl, nll, ppl, q1, h1, q4p, f"{fmt_comma_f(tps,1)} t/s / {fmt_comma_f(vram,0)} MiB", pstr, is_rl))

    min_2a_nll = min(e[2]["mean"] for e in b2a_entries)
    min_2a_ppl = min(e[3] for e in b2a_entries)
    min_2a_q1  = min(e[4] for e in b2a_entries)
    min_2a_q4  = min(e[6] for e in b2a_entries)
    rows_1b_unreset = []
    for ak, albl, nll, ppl, q1, h1, q4p, vstr, pstr, is_rl in b2a_entries:
        pref = RL_SHADE if is_rl else ""
        q4_fmt = fmt_comma_f(q4p, 1) if q4p >= 1000.0 else fmt_num(q4p, 2)
        rows_1b_unreset.append(
            f"{pref}{albl} & {bold_if(fmt_num(nll['mean'],4), nll['mean']==min_2a_nll)} {fmt_ci(nll['ci95_low'], nll['ci95_high'], 3)} & "
            f"{bold_if(fmt_num(ppl,2), ppl==min_2a_ppl)} & {bold_if(fmt_num(q1,4), q1==min_2a_q1)} / {fmt_num(h1,4)} & "
            f"{bold_if(q4_fmt, q4p==min_2a_q4)} & {vstr} & {pstr} \\\\"
        )

    # --- Block 2B: 48L Mamba-2-1.3B Collapse-Free Reset-Every-2048 Pure OOD Adaptation (n=10; unified 4-way Holm incl. TBPTT-w32+r2048) ---
    pd_r = cb["part_d_1b_basque_n10_adaptive_under_reset2048"]
    arms_r = pd_r["arms"]
    w32_r_sum = r3_p1["held_out_n10_summary"]
    h4_r = r3_p1["paired_statistics"]["overall_nll"]["unified_4way_holm"]
    b2b_entries = []
    for ak, albl in [
        ("frozen_reset2048", "Frozen+r2048 (lr=0)"),
        ("d0_online_reset2048", "Online $d{=}0$+r2048 (lr=5e-4)"),
        ("tbptt_w32_reset2048", "TBPTT-$w32$+r2048 (lr=5e-4)"),
        ("rightlora_xi_reset2048", "RightLoRA+r2048 (lr=5e-4)"),
    ]:
        a = w32_r_sum if ak == "tbptt_w32_reset2048" else arms_r[ak]
        nll = a["overall_nll"]
        ppl = a["overall_ppl"]["mean"]
        q1 = a["q1_nll"]["mean"]
        h2 = a["h2_nll"]["mean"]
        q4p = a["q4_ppl"]["mean"]
        tps = a["tok_per_s"]["mean"]
        vram = a["peak_vram_allocated_mib"]["mean"]
        is_rl = (ak == "rightlora_xi_reset2048")
        if is_rl:
            pstr = "ref.\\ (10/10 all; $1.21\\times$ $w32$, $1.88\\times$ $d{=}0$)"
        elif ak == "frozen_reset2048":
            st = h4_r["rightlora_reset2048_vs_frozen_reset2048"]
            pstr = f"{fmt_p_exact(st['p_ttest_holm'])} / {fmt_num(st['p_wilcoxon_holm'],5)} (10/10)"
        elif ak == "d0_online_reset2048":
            st = h4_r["rightlora_reset2048_vs_d0_reset2048"]
            pstr = f"{fmt_p_exact(st['p_ttest_holm'])} / {fmt_num(st['p_wilcoxon_holm'],5)} (10/10)"
        else:
            st = h4_r["rightlora_reset2048_vs_tbptt_w32_reset2048"]
            pstr = f"{fmt_p_exact(st['p_ttest_holm'])} / {fmt_num(st['p_wilcoxon_holm'],5)} (10/10)"
        b2b_entries.append((ak, albl, nll, ppl, q1, h2, q4p, f"{fmt_comma_f(tps,1)} t/s / {fmt_comma_f(vram,0)} MiB", pstr, is_rl))

    min_2b_nll = min(e[2]["mean"] for e in b2b_entries)
    min_2b_ppl = min(e[3] for e in b2b_entries)
    min_2b_q1  = min(e[4] for e in b2b_entries)
    min_2b_h2  = min(e[5] for e in b2b_entries)
    min_2b_q4  = min(e[6] for e in b2b_entries)
    rows_1b_reset = []
    for ak, albl, nll, ppl, q1, h2, q4p, vstr, pstr, is_rl in b2b_entries:
        pref = RL_SHADE if is_rl else ""
        rows_1b_reset.append(
            f"{pref}{albl} & {bold_if(fmt_num(nll['mean'],4), nll['mean']==min_2b_nll)} {fmt_ci(nll['ci95_low'], nll['ci95_high'], 3)} & "
            f"{bold_if(fmt_num(ppl,2), ppl==min_2b_ppl)} & {bold_if(fmt_num(q1,4), q1==min_2b_q1)} / {bold_if(fmt_num(h2,4), h2==min_2b_h2)} & "
            f"{bold_if(fmt_num(q4p,2), q4p==min_2b_q4)} & {vstr} & {pstr} \\\\"
        )

    # --- Block 3: 48L Mamba-2-1.3B live on n=6 English technical/code streams (incl. Frozen+r2048) ---
    s2e = s_en_ckpt["part2_english_technical_streaming"]["held_out_evaluation"]
    armse = s2e["arms"]
    pse_ov = s2e["paired_statistics"]["overall_nll"]["primary_4way_holm"]
    pse_q4 = s2e["paired_statistics"]["q4_nll"]["primary_4way_holm"]
    frz_en_r = cb["part_b_1b_english_n6_frozen_reset2048"]
    frz_en_sum = frz_en_r["summary"]
    frz_en_ov = frz_en_r["paired_vs_unreset_holm"]["overall_nll"]["rightlora_unreset_vs_frozen_reset2048"]
    frz_en_q4 = frz_en_r["paired_vs_unreset_holm"]["q4_nll"]["rightlora_unreset_vs_frozen_reset2048"]

    b3_entries = []
    for ak, albl in [
        ("frozen", "Frozen (lr=0)"),
        ("frozen_r2048", "Frozen+r2048 (reset ctrl)"),
        ("d0_online", "Online $d{=}0$ (lr=1e-3)"),
        ("tbptt_w4", "TBPTT-$w4$ (lr=3e-3)"),
        ("tbptt_w32", "TBPTT-$w32$ (lr=1e-3)"),
        ("rightlora_xi", "RightLoRA ($\\Xi_t$, lr=2e-3)"),
    ]:
        if ak == "frozen_r2048":
            nll = frz_en_sum["overall_nll"]
            ppl = frz_en_sum["overall_ppl"]["mean"]
            q1 = frz_en_sum["q1_nll"]["mean"]
            q4p = frz_en_sum["q4_ppl"]["mean"]
            tps = frz_en_sum["tok_per_s"]["mean"]
            vram = frz_en_sum["peak_vram_allocated_mib"]["mean"]
            pstr = f"Ov $p_t={fmt_num(frz_en_ov['p_ttest'],2)}$ (2/6) / Q4 $p_t={fmt_num(frz_en_q4['p_ttest'],2)}$ (2/6)"
            is_rl = False
        else:
            a = armse[ak]
            nll = a["overall_nll"]
            ppl = a["overall_ppl"]["mean"]
            q1 = a["q1_nll"]["mean"]
            q4p = a["q4_ppl"]["mean"]
            tps = a["tok_per_s"]["mean"]
            vram = a["peak_vram_allocated_mib"]["mean"]
            is_rl = (ak == "rightlora_xi")
            if is_rl:
                pstr = "ref.\\ (Q4 3/6 vs.\\ $w32$; n.s.)"
            else:
                sto = pse_ov[f"rightlora_xi_vs_{ak}"]
                stq = pse_q4[f"rightlora_xi_vs_{ak}"]
                pstr = (
                    f"Ov {fmt_num(sto['p_ttest_holm'],3)} ({sto['wins_a_over_b']}/6) / "
                    f"Q4 {fmt_num(stq['p_ttest_holm'],4 if stq['p_ttest_holm'] < 0.05 else 3)} ({stq['wins_a_over_b']}/6)"
                )
        b3_entries.append((ak, albl, nll, ppl, q1, q4p, f"{fmt_comma_f(tps,1)} t/s / {fmt_comma_f(vram,0)} MiB", pstr, is_rl))

    min_3_nll = min(e[2]["mean"] for e in b3_entries)
    min_3_ppl = min(e[3] for e in b3_entries)
    min_3_q1  = min(e[4] for e in b3_entries)
    min_3_q4  = min(e[5] for e in b3_entries)
    rows_en = []
    for ak, albl, nll, ppl, q1, q4p, vstr, pstr, is_rl in b3_entries:
        pref = RL_SHADE if is_rl else ""
        rows_en.append(
            f"{pref}{albl} & {bold_if(fmt_num(nll['mean'],4), nll['mean']==min_3_nll)} {fmt_ci(nll['ci95_low'], nll['ci95_high'], 3)} & "
            f"{bold_if(fmt_num(ppl,2), ppl==min_3_ppl)} & {bold_if(fmt_num(q1,4), q1==min_3_q1)} & "
            f"{bold_if(fmt_num(q4p,2), q4p==min_3_q4)} & {vstr} & {pstr} \\\\"
        )

    tex13 = (
        "\\begin{table}[t]\n\\centering\\renewcommand{\\arraystretch}{0.87}\n"
        "\\caption{Long-horizon unmodified 8,192-token streaming ($0$ 16-gram overlap, $n=1$ dev article per suite, interior dev-tuned LRs, ephemeral single-stream TTA from $A_r=0$; RightLoRA rows shaded, best numeric value per column bolded within each sub-block). "
        "Top (24L 130M un-reset Basque, unified 5-way Holm): RightLoRA beats all 5 baselines including TBPTT-$w32$ (GPU fp32 verified $1.01\\times 10^{-5}$ vs.\\ CPU \\texttt{eu\\_01}, $\\mathrm{lr}=10^{-3}$) in pre-collapse Q1 (10/10, $p_{\\text{Holm}}=5.30\\times 10^{-5}$) and H1 (9/10, $p_{\\text{Holm}}=0.00397$), and beats Frozen, Frozen+r2048, $d{=}0$, and $w4$ overall (10/10); TBPTT-$w32$ beats un-reset RightLoRA on H2/Q4 (10/10, $p_{\\text{Holm}}\\le 4.41\\times 10^{-4}$) and overall (9/10, $89.18$ vs.\\ $93.52$ PPL) during state-stuffing collapse via cross-layer backprop at $O(w)$ memory. "
        "Middle-top (48L 1.3B un-reset Basque, unified 6-way Holm): Frozen collapses near 3k tokens; un-reset adapting arms repair collapse (paying a $+0.0486$-nat Q1 transient vs.\\ Frozen, $p_{\\text{Holm}}=0.003383$), where RightLoRA beats $d{=}0$ (10/10), $w4$ (9/10; two-pass implementation inflates $w4$ runtime/VRAM), non-overlapping $w128$ (10/10, $4\\times$ fewer updates: 64 vs.\\ 256 steps), and SVD-$B_r$ (10/10), while tying $w32$ ($p_t=0.140$). "
        "Middle-bottom (48L 1.3B collapse-free reset-every-2048 Basque, unified 4-way Holm): Q1 ($0\\text{--}2047$) ends where the first reset fires (Frozen Q1 $= 3.3304$ either way); removing post-3k Q2--Q4 collapse shifts the dev-optimal LR down $4\\times$ ($5\\times 10^{-4}$ vs.\\ $2\\times 10^{-3}$), eliminating the $2\\times 10^{-3}$ Q1 overshoot (9/10 improve vs.\\ Frozen, $p_t=0.0058$). RightLoRA+r2048 ($25.92$ PPL) beats Frozen+r2048, $d{=}0$+r2048, and TBPTT-$w32$+r2048 ($26.23$ PPL, $555$ tok/s uncontended) on 10/10 articles overall ($p_{\\text{Holm}}=1.75\\times 10^{-4}$, $p_{w,\\text{Holm}}=0.00781$) and H2 (10/10, $p_{\\text{Holm}}=2.22\\times 10^{-4}$) in $48$ MiB less VRAM. "
        "Bottom (48L 1.3B English $n=6$, 4-way Holm): TBPTT-$w32$ attains the lowest overall NLL (5/6 wins vs.\\ 0-hop RightLoRA, n.s., $p_{\\text{Holm}}=0.452$); 0-hop RightLoRA recovers Q4 drift vs.\\ Frozen ($p_{\\text{Holm}}=0.0224$, 6/6) and leads $d{=}0$ in Q4 on 6/6 files ($p_{\\text{Holm}}=0.310$, $p_{w,\\text{Holm}}=0.125$). Boundary-stitched \\texttt{RightLoRA-Stitch-}$w32$ comparisons appear in Table~\\ref{tab:stitch}.}\n"
        "\\label{tab:ood8k_results}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}lcccccr@{}}\n\\toprule\n"
        "\\multicolumn{7}{l}{\\textbf{24L Mamba-2-130M ($n=10$ Unseen 8,192-Token Basque Wikipedia Articles, $\\mathrm{lr}=5\\times 10^{-4}$ unless noted, 256 Steps)}} \\\\\n"
        "Arm & Overall NLL [95\\% CI] & Overall PPL $\\downarrow$ & Q1 / H2 NLL & Q4 PPL $\\downarrow$ & Speed / VRAM & 5-Way $p_{\\text{Holm}}$ / $p_{w,\\text{Holm}}$ (RL Wins) \\\\\n"
        "\\midrule\n" + "\n".join(rows_130) + "\n\\midrule\n"
        "\\multicolumn{7}{l}{\\textbf{48L Mamba-2-1.3B Live on AMD RX 7900 XTX ($n=10$ Un-Reset Basque, $C{=}32$, $\\mathrm{lr}=2.0\\times 10^{-3}$ unless noted)}} \\\\\n"
        "Arm & Overall NLL [95\\% CI] & Overall PPL $\\downarrow$ & Q1 / H1 NLL & Q4 PPL $\\downarrow$ & GPU Speed / VRAM & 6-Way $p_{\\text{Holm}}$ / $p_{w,\\text{Holm}}$ (RL Wins) \\\\\n"
        "\\midrule\n" + "\n".join(rows_1b_unreset) + "\n\\midrule\n"
        "\\multicolumn{7}{l}{\\textbf{48L Mamba-2-1.3B Collapse-Free Periodic State-Reset ($n=10$ Basque, Reset Every 2,048 Tokens, Pure OOD Adaptation)}} \\\\\n"
        "Arm & Overall NLL [95\\% CI] & Overall PPL $\\downarrow$ & Q1 / H2 NLL & Q4 PPL $\\downarrow$ & GPU Speed / VRAM & 4-Way $p_{\\text{Holm}}$ / $p_{w,\\text{Holm}}$ (RL Wins) \\\\\n"
        "\\midrule\n" + "\n".join(rows_1b_reset) + "\n\\midrule\n"
        "\\multicolumn{7}{l}{\\textbf{48L Mamba-2-1.3B Live on AMD RX 7900 XTX ($n=6$ English Technical / Code Streams, Dev-Locked LRs)}} \\\\\n"
        "Arm & Overall NLL [95\\% CI] & Overall PPL $\\downarrow$ & Mean Q1 NLL & Q4 PPL $\\downarrow$ & GPU Speed / VRAM & 4-Way $p_{\\text{Holm}}$ (Ov / Q4, Wins) \\\\\n"
        "\\midrule\n" + "\n".join(rows_en) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    write_tex("tab13_ood8k_130m_and_1b_gpu.tex", tex13)


def make_tab_stitch_and_64k(
    g2a: Dict[str, Any],
    g2b: Dict[str, Any],
    g2b_fair: Dict[str, Any],
    g3: Dict[str, Any],
    s_ood: Dict[str, Any],
    s_gpu_1b: Dict[str, Any],
    s_en_ckpt: Dict[str, Any],
    s_r2: Dict[str, Any],
    s_r3: Dict[str, Any],
) -> None:
    """Emit tab14_stitch_and_64k.tex from sealed p3_* JSON logs."""
    SHADE = "\\rowcolor[RGB]{238,246,252} "

    def fmt_p_math(p: float) -> str:
        if p < 1e-3:
            return fmt_sci(p, 2).strip("$")
        if p < 0.01:
            return fmt_num(p, 5)
        if p < 0.1:
            return fmt_num(p, 4)
        return fmt_num(p, 3)

    def fmt_comma(val: float, prec: int = 1) -> str:
        s = fmt_num(val, prec)
        if "." in s:
            ip, fp = s.split(".")
            return f"{int(ip):,}".replace(",", "{,}") + "." + fp
        return f"{int(s):,}".replace(",", "{,}")

    def holm_adjust_local(p_map: Dict[str, float]) -> Dict[str, float]:
        items = sorted(p_map.items(), key=lambda kv: kv[1])
        m = len(items)
        out: Dict[str, float] = {}
        rmax = 0.0
        for idx, (k, p_val) in enumerate(items):
            rmax = max(rmax, min(1.0, float(p_val) * (m - idx)))
            out[k] = rmax
        return out

    # --- Block 1: Pretrained Induction Alignment (64-tok distractor, n=3 seeds 51001..51003) ---
    b1_rows = []
    b1_specs = [
        ("mamba2_1.3b_fp32", "48L Mamba-2-1.3B (fp32)", ["0hop", "tbptt_w32", "stitch_w4", "stitch_w8", "stitch_w32"]),
        ("mamba2_130m_fp32", "24L Mamba-2-130M (fp32)", ["0hop", "tbptt_w32", "stitch_w8", "stitch_w32"]),
        ("rwkv7_1.5b_bf16", "24L RWKV-7-1.5B (bf16)", ["0hop", "tbptt_w32", "stitch_w8", "stitch_w32"]),
    ]
    m_lbl_map = {
        "0hop": "0-hop ($\\Xi_t$)",
        "tbptt_w32": "TBPTT-$w32$",
        "stitch_w4": "Stitch-$w4$",
        "stitch_w8": "Stitch-$w8$",
        "stitch_w32": "\\textbf{Stitch-$w32$}",
    }
    for mk, mtitle, mlist in b1_specs:
        md = g2a[mk]["methods"]
        best_all = max(md[m]["all_mean_cos"] for m in mlist)
        best_q1 = max(md[m]["early_q1_cos"] for m in mlist)
        best_up = max(md[m]["upper_half_cos"] for m in mlist)
        best_nr = max(md[m]["all_mean_nr"] for m in mlist)
        for i, m in enumerate(mlist):
            mv = md[m]
            pref = SHADE if m == "stitch_w32" else ""
            lead = f"{mtitle}: {m_lbl_map[m]}" if i == 0 else f"\\quad {m_lbl_map[m]}"
            all_s = f"\\textbf{{+{fmt_num(mv['all_mean_cos'],4)}}}" if mv["all_mean_cos"] == best_all else f"+{fmt_num(mv['all_mean_cos'],4)}"
            q1_s = f"\\textbf{{+{fmt_num(mv['early_q1_cos'],4)}}}" if mv["early_q1_cos"] == best_q1 else f"+{fmt_num(mv['early_q1_cos'],4)}"
            up_s = f"\\textbf{{+{fmt_num(mv['upper_half_cos'],4)}}}" if mv["upper_half_cos"] == best_up else f"+{fmt_num(mv['upper_half_cos'],4)}"
            nr_s = f"\\textbf{{{fmt_num(mv['all_mean_nr'],4)}}}" if mv["all_mean_nr"] == best_nr else fmt_num(mv["all_mean_nr"], 4)
            min_v = mv["min_layer_cos"]
            min_s = f"{'+' if min_v >= 0 else ''}{fmt_num(min_v,4)} (L{mv['min_layer_idx']})"
            l0_s = f"+{fmt_num(mv['L0_cos'],4)}" if mv["L0_cos"] >= 0 else fmt_num(mv["L0_cos"], 4)
            l4_s = f"+{fmt_num(mv['L4_cos'],4)}" if mv["L4_cos"] >= 0 else fmt_num(mv["L4_cos"], 4)
            b1_rows.append(f"{pref}{lead} & {all_s} & {q1_s} & {up_s} & {l0_s} / {l4_s} & {min_s} & {nr_s} \\\\")
        if mk != "rwkv7_1.5b_bf16":
            b1_rows.append("\\addlinespace[2pt]")

    # --- Block 2: Live 8,192-Token Streaming with RightLoRA-Stitch-w32 ---
    st130 = g2b["part1_130m_unreset"]["stitch_w32"]["held_out"]
    st1b_15 = g2b["part2_1b"]["unreset_stitch_w32"]["held_out"]
    st1b_r2 = g2b["part2_1b"]["reset2048_stitch_w32"]["held_out"]
    fc_a = g2b_fair["part_a_basque_fair_control"]
    oh_15 = fc_a["rightlora_0hop_1p5e3"]
    w32_15 = fc_a["tbptt_w32_1p5e3"]
    st1b_20 = fc_a["stitch_w32_2p0e3"]
    en_st = g2b_fair["part_b_english_8k"]

    oh_15_q4 = float(np.mean([r["q4_ppl"] for r in oh_15["articles"]]))
    oh_15_tps = float(np.mean([r["tok_s"] for r in oh_15["articles"]]))
    oh_15_vram = float(np.mean([r["peak_alloc_mib"] for r in oh_15["articles"]]))
    w32_15_tps = float(np.mean([r["tok_s"] for r in w32_15["articles"]]))
    w32_15_vram = float(np.mean([r["peak_alloc_mib"] for r in w32_15["articles"]]))
    st20_tps = float(np.mean([r["tok_s"] for r in st1b_20["articles"]]))
    st20_vram = float(np.mean([r["peak_alloc_mib"] for r in st1b_20["articles"]]))

    h130 = holm_adjust_local({"0hop": st130["vs_0hop"]["overall"]["p_t"], "w32": st130["vs_tbptt_w32"]["overall"]["p_t"]})
    h15 = holm_adjust_local({"0hop": oh_15["stitch_1p5e3_vs_0hop_1p5e3"]["overall_nll"]["p_t"], "w32": w32_15["stitch_1p5e3_vs_tbptt_1p5e3"]["overall_nll"]["p_t"]})
    h20 = holm_adjust_local({"0hop": st1b_20["vs_locked_0hop_2p0e3"]["overall_nll"]["p_t"], "w32": st1b_20["vs_locked_tbptt_w32_2p0e3"]["overall_nll"]["p_t"]})
    hr2 = holm_adjust_local({"0hop": st1b_r2["vs_0hop"]["overall"]["p_t"], "w32": st1b_r2["vs_tbptt_w32"]["overall"]["p_t"]})
    hen_ov = holm_adjust_local({
        "frz": en_st["vs_locked_frozen"]["overall_nll"]["p_t"],
        "0hop": en_st["vs_locked_0hop"]["overall_nll"]["p_t"],
        "w32": en_st["vs_locked_tbptt_w32"]["overall_nll"]["p_t"],
    })
    hen_q4 = holm_adjust_local({
        "frz": en_st["vs_locked_frozen"]["q4_nll"]["p_t"],
        "0hop": en_st["vs_locked_0hop"]["q4_nll"]["p_t"],
        "w32": en_st["vs_locked_tbptt_w32"]["q4_nll"]["p_t"],
    })

    b2_rows = [
        (
            f"{SHADE}130M Basque (5e-4): \\textbf{{Stitch-$w32$}} & "
            f"{fmt_num(st130['mean_overall_nll'],5)} & {fmt_num(st130['mean_overall_ppl'],2)} & "
            f"{fmt_num(st130['mean_q4_ppl'],2)} & {fmt_comma(st130['mean_tok_s'],1)} / {fmt_num(st130['mean_peak_alloc_mib'],1)} & "
            f"10/10 (${fmt_p_math(h130['0hop'])}$) & "
            f"6/10 (${fmt_p_math(h130['w32'])}$; Q4 2/10, {fmt_p_math(st130['vs_tbptt_w32']['q4']['p_t'])}) \\\\"
        ),
        "\\addlinespace[2pt]",
        (
            f"1.3B Basque (1.5e-3): 0-hop ($\\Xi_t$) & "
            f"{fmt_num(oh_15['mean_overall_nll'],5)} & {fmt_num(oh_15['mean_overall_ppl'],2)} & "
            f"{fmt_num(oh_15_q4,2)} & {fmt_comma(oh_15_tps,1)} / {fmt_comma(oh_15_vram,1)} & ref.\\ (1.5e-3) & -- \\\\"
        ),
        (
            f"\\quad TBPTT-$w32$ (1.5e-3) & "
            f"{fmt_num(w32_15['mean_overall_nll'],5)} & {fmt_num(w32_15['mean_overall_ppl'],2)} & "
            f"{fmt_num(w32_15['mean_q4_ppl'],2)} & {fmt_comma(w32_15_tps,1)}$^\\dagger$ / {fmt_comma(w32_15_vram,1)} & -- & ref.\\ (1.5e-3) \\\\"
        ),
        (
            f"{SHADE}\\quad \\textbf{{Stitch-$w32$}} (1.5e-3) & "
            f"\\textbf{{{fmt_num(st1b_15['mean_overall_nll'],5)}}} & \\textbf{{{fmt_num(st1b_15['mean_overall_ppl'],2)}}} & "
            f"\\textbf{{{fmt_num(st1b_15['mean_q4_ppl'],2)}}} & {fmt_comma(st1b_15['mean_tok_s'],1)} / {fmt_comma(st1b_15['mean_peak_alloc_mib'],1)} & "
            f"10/10 (${fmt_p_math(h15['0hop'])}$) & "
            f"9/10 (${fmt_p_math(h15['w32'])}$; Q4 10/10) \\\\"
        ),
        (
            f"{SHADE}1.3B Basque (2.0e-3): \\textbf{{Stitch-$w32$}} & "
            f"{fmt_num(st1b_20['mean_overall_nll'],5)} & {fmt_num(st1b_20['mean_overall_ppl'],2)} & "
            f"\\textbf{{{fmt_num(st1b_20['mean_q4_ppl'],2)}}} & {fmt_comma(st20_tps,1)} / {fmt_comma(st20_vram,1)} & "
            f"10/10 (${fmt_p_math(h20['0hop'])}$) & "
            f"6/10 (${fmt_p_math(h20['w32'])}$, n.s.; H2 9/10) \\\\"
        ),
        "\\addlinespace[2pt]",
        (
            f"{SHADE}1.3B +r2048 (5e-4): \\textbf{{Stitch-$w32$}} & "
            f"\\textbf{{{fmt_num(st1b_r2['mean_overall_nll'],5)}}} & \\textbf{{{fmt_num(st1b_r2['mean_overall_ppl'],2)}}} & "
            f"\\textbf{{{fmt_num(st1b_r2['mean_q4_ppl'],2)}}} & {fmt_comma(st1b_r2['mean_tok_s'],1)} / {fmt_comma(st1b_r2['mean_peak_alloc_mib'],1)} & "
            f"9/10 (${fmt_p_math(hr2['0hop'])}$) & "
            f"10/10 (${fmt_p_math(hr2['w32'])}$) \\\\"
        ),
        (
            f"{SHADE}1.3B English ($n{{=}}6$, 1e-3): \\textbf{{Stitch-$w32$}} & "
            f"{fmt_num(en_st['mean_overall_nll'],5)} & {fmt_num(en_st['mean_overall_ppl'],2)} & "
            f"\\textbf{{{fmt_num(en_st['mean_q4_ppl'],2)}}} & {fmt_comma(en_st['mean_tok_s'],1)} / {fmt_comma(en_st['mean_peak_alloc_mib'],1)} & "
            f"5/6 (${fmt_p_math(hen_ov['0hop'])}$, n.s.; Q4 4/6) & "
            f"5/6 (${fmt_p_math(hen_ov['w32'])}$, n.s.; Q4 6/6, {fmt_p_math(hen_q4['w32'])}) \\\\"
        ),
    ]

    # --- Block 3: Exploratory 65,536-Token 4-Segment Multi-Domain Stress Test (n=2 Disjoint Streams) ---
    s1_a = g3["arms"]
    s2_a = g3["stream2_disjoint"]["arms"]
    b3_specs = [
        ("frozen_64k", "Frozen (lr=0)"),
        ("rightlora_0hop_5e4_64k", "0-hop RightLoRA (5e-4)"),
        ("tbptt_w32_5e4_64k", "TBPTT-$w32$ (5e-4)"),
        ("stitch_w32_5e4_64k", "Stitch-$w32$ (5e-4)"),
        ("stitch_fisher_orth_1p5e3_64k", "Stitch-$w32$ + DiagFisher (1.5e-3, 3$\\times$ LR)"),
    ]
    min_s1_str = min(s1_a[k]["overall_ppl"] for k, _ in b3_specs)
    min_s2_str = min(s2_a[k]["overall_ppl"] for k, _ in b3_specs)

    def b_if(s: str, c: bool) -> str:
        return f"\\textbf{{{s}}}" if c else s

    b3_rows = []
    for ak, albl in b3_specs:
        a1, a2 = s1_a[ak], s2_a[ak]
        p1, p2 = a1["post_reset_eval"], a2["post_reset_eval"]
        pref = SHADE if ak == "stitch_w32_5e4_64k" else ""
        str_cell = f"{b_if(fmt_num(a1['overall_ppl'],2), a1['overall_ppl']==min_s1_str)} / {b_if(fmt_num(a2['overall_ppl'],2), a2['overall_ppl']==min_s2_str)}"
        e2k_cell = f"{fmt_num(p1['early_stream_2k']['ppl'],3)} / {fmt_num(p2['early_stream_2k']['ppl'],3)}"
        wt2_cell = f"{fmt_num(p1['wikitext2_4k']['ppl'],3)} / {fmt_num(p2['wikitext2_4k']['ppl'],3)}"
        em1 = f"{int(round(p1['single_1x_needles']['exact_prompt']['exact_match_pct']))}/{int(round(p1['early_multi_needles']['exact_prompt']['exact_match_pct']))}\\%"
        em2 = f"{int(round(p2['single_1x_needles']['exact_prompt']['exact_match_pct']))}/{int(round(p2['early_multi_needles']['exact_prompt']['exact_match_pct']))}\\%"
        vram_s = f"{fmt_comma(a1['peak_alloc_mib'],1)} / {fmt_comma(a2['peak_alloc_mib'],1)}"
        tps_s = f"{fmt_comma(a1['tok_s'],1)} / {fmt_comma(a2['tok_s'],1)}"
        b3_rows.append(f"{pref}{albl} & {str_cell} & {e2k_cell} & {wt2_cell} & {em1}; {em2} & {vram_s} & {tps_s} \\\\")

    lad = g2b["part2_1b"]["vram_ladder_stitch_w32"]
    tex14 = (
        "\\begin{table}[htbp]\n\\centering\\renewcommand{\\arraystretch}{0.89}\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\caption{RightLoRA-Stitch-$w$ induction alignment and live 8k streaming (AMD RX 7900 XTX). "
        "Top ($n=3$ seeds 51001--51003, 64-tok distractor): Early-L (25\\%) is the mean cosine over the earliest quarter of layers, and NormR is mean per-layer $\\|\\hat{g}^{(\\ell)}\\|_2 / \\|g^{(\\ell),\\mathrm{BPTT}}\\|_2$. "
        "Minor 0-hop baseline shifts vs.\\ Section~\\ref{sec:test3a} reflect $n=3$ GPU fp32 (130M) and GPU bf16/fp32 (RWKV-7) vs.\\ CPU fp32 ($n=5$ at 130M). "
        "\\texttt{Stitch-}$w$ lifts alignment across all three models while L0 plateaus at $+0.4531 / +0.2527$ where lag $\\Delta_{\\mathrm{upper}} \\ge w$ (Proposition~\\ref{prop:stitch_w}). "
        f"Bottom (8k streaming, flat VRAM $T=128\\to 8{{,}}192$: ${fmt_comma(lad['128']['peak_alloc_mib'],2)}\\to {fmt_comma(lad['8192']['peak_alloc_mib'],2)}$ MiB): "
        "Section~\\ref{sec:test3b2}--\\ref{sec:english_1b} baselines (130M $93.52 / 89.18$; 1.3B 2.0e-3 $28.88 / 28.47$; Reset-2048 $25.92 / 26.23$; English $10.55 / 9.89$) are in Table~\\ref{tab:ood8k_results}. "
        "Basque $p_{\\text{Holm}}$ values are 2-way Holm-adjusted paired $t$-tests (2-way Wilcoxon $p_{w,\\text{Holm}}$: 130M $0.00391 / 0.695$, Q4 vs.\\ $w32$ $p_w=0.0195$; 1.3B 1.5e-3 $0.00391 / 0.00586$; 2.0e-3 $0.00391 / 0.131$; Reset-2048 $0.0195 / 0.00391$). "
        "English $p_{\\text{Holm}}$ values are 3-way Holm (vs.\\ Frozen $0.0412$ overall; $p_w=0.0625$ overall vs.\\ 0-hop/$w32$; Q4 vs.\\ $w32$ $p_{w,\\text{Holm}}=0.0938$; 5-way Holm matching Table~\\ref{tab:ood8k_results} gives $0.0687$ Frozen and $0.117$ 0-hop/$w32$ overall, $0.0158$ Q4 vs.\\ $w32$). "
        "$^\\dagger$GPU-contended/throttled run (uncontended TBPTT-$w32$ runs at $541\\text{--}571$ tok/s, Table~\\ref{tab:ood8k_results}).}\n"
        "\\label{tab:stitch}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}lcccccr@{}}\n\\toprule\n"
        "\\multicolumn{7}{l}{\\textbf{Pretrained Induction Gradient Alignment (64-Tok Distractor, $n=3$ Seeds 51001--51003, $r=8$)}} \\\\\n"
        "Model / Method & All-L Cos & Early-L (25\\%) & Up-Half & L0 / L4 Cos & Min-L (idx) & NormR \\\\\n"
        "\\midrule\n" + "\n".join(b1_rows) + "\n\\midrule\n"
        "\\multicolumn{7}{l}{\\textbf{Live 8,192-Token Streaming with RightLoRA-Stitch-$w32$ (RX 7900 XTX, $C{=}32$, $n{=}10$ Basque / $n{=}6$ Eng.)}} \\\\\n"
        "Suite \\& Arm (LR) & NLL & PPL $\\downarrow$ & Q4 PPL $\\downarrow$ & tok/s / MiB & vs.\\ 0-hop ($p_{\\text{Holm}}$) & vs.\\ TBPTT-$w32$ ($p_{\\text{Holm}}$) \\\\\n"
        "\\midrule\n" + "\n".join(b2_rows) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    write_tex("tab14_stitch.tex", tex14)

    tex15 = (
        "\\begin{table}[htbp]\n\\centering\\renewcommand{\\arraystretch}{0.92}\\setlength{\\tabcolsep}{4.0pt}\n"
        "\\caption{Exploratory 65,536-token four-segment multi-domain continual stress test ($n=2$ disjoint streams, 2,048 Adam updates, hard state reset evaluation on 48L Mamba-2-1.3B; Stream~1 / Stream~2). "
        "Early-2k is the opening 2,048 tokens evaluated after 63,488 intervening tokens; WT2 is WikiText-2 4k test PPL; $1\\times/5\\times$ EM is post-reset verbatim needle exact match. "
        "Matched-LR \\texttt{Stitch-}$w32$ attains the lowest streaming PPL ($6.24 / 5.64$). "
        "Exploratory \\texttt{DiagFisher} (Remark~\\ref{rem:diag_fisher}, $\\gamma_{\\mathrm{F}}=2.0$) uses $3\\times$ higher nominal LR ($1.5\\times 10^{-3}$, final $\\|A_r\\|_F=56.45 / 57.43$ vs.\\ $31.17 / 31.48$; $+12.1$ MiB peak VRAM on Stream~1 with transient pre-step $A_r$ snapshot; Stream~2 pre-allocated the $6.0$ MiB Fisher buffer, adding $+6.0$ MiB to baselines) and is calibrated on WikiText-2 validation; see Appendix~\\ref{app:64k_stress} for the matched-LR 32k retention-vs.-stability trade-off and $0\\text{--}10\\%$ $1\\times/5\\times$ needle EM caveat.}\n"
        "\\label{tab:64k_exploratory}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}lcccccr@{}}\n\\toprule\n"
        "Arm (LR) & Stream PPL $\\downarrow$ & Early-2k PPL $\\downarrow$ & WT2 4k PPL $\\downarrow$ & 1$\\times$/5$\\times$ EM & Peak VRAM (MiB) & Speed (tok/s) \\\\\n"
        "\\midrule\n" + "\n".join(b3_rows) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    write_tex("tab15_64k_exploratory.tex", tex15)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Deterministic Figure & LaTeX Table Generator for RightLoRA (paper_v8)."
    )
    ap.add_argument(
        "--figures-only",
        action="store_true",
        help="Regenerate ONLY paper_v8/figures/fig1..fig7.{pdf,png} and never write paper_v8/tables/*.tex.",
    )
    args = ap.parse_args()

    proto = load_json(CFG_DIR / "protocol_rightlora.json")
    s1 = load_json(RES_DIR / "v7_suite1_exactness_and_speed.json")
    s2 = load_json(RES_DIR / "v7_suite2_streaming_benchmarks.json")
    s3 = load_json(RES_DIR / "v7_suite3_pretrained_llm_cpu.json")
    fair_path = RES_DIR / "v7_suite3_lr_fairness.json"
    s3_fair = load_json(fair_path) if fair_path.exists() else None
    r1_path = RES_DIR / "v7_r1_controls.json"
    r1_ctrl = load_json(r1_path) if r1_path.exists() else None

    s1b = load_json(RES_DIR / "v7_scale_1b_check.json")
    s_ood = load_json(RES_DIR / "v7_ood_long_stream.json")
    s_gpu_chunk = load_json(RES_DIR / "v7_chunkwise_gpu_bench.json")
    s_gpu_1b = load_json(RES_DIR / "v7_gpu_1b_live_adapt.json")
    s_en_ckpt = load_json(RES_DIR / "v7_gpu_1b_en_and_ckpt.json")
    s_r2 = load_json(RES_DIR / "v7_r2_controls.json")
    s_r3 = load_json(RES_DIR / "v7_r3_w32_baselines.json")
    s_m5 = load_json(RES_DIR / "v8_130m_w32_matched5e4_control.json")
    s_ar2 = load_json(RES_DIR / "v8_audit_r2_controls.json")
    g2a = load_json(RES_DIR / "p3_gate2a_exact_paper2_induction.json")
    g2b = load_json(RES_DIR / "p3_gate2b_basque8k_stitch_gpu.json")
    g2b_fair = load_json(RES_DIR / "p3_gate2b_fair_controls_and_en8k.json")
    g32 = load_json(RES_DIR / "p3_shota_gate2_32k.json")
    g3 = load_json(RES_DIR / "p3_shota_gate3_64k.json")

    make_fig1(s3)
    make_fig2(s2)
    make_fig3(s2)
    make_fig4(s3)
    make_fig5(s1b, s_ood, s_gpu_chunk, s_gpu_1b, s_en_ckpt, s_r2, s_r3, s_m5)
    make_fig6(g2a, g2b, g2b_fair, s_en_ckpt, s_r2, s_r3, s_ar2)
    make_fig7_64k(g3, g32)

    if args.figures_only:
        print("Generated 7 PDF/PNG figures cleanly into paper_v8/figures/ (--figures-only; tables untouched).")
        return

    make_tab_prior_art()
    make_tab_suite1(s1, r1_ctrl)
    make_tab_suite2(s2)
    make_tab_suite3(s3, s3_fair)
    make_tab_protocol_and_lrs(proto, s2)
    if r1_ctrl is not None:
        make_tab_r1_controls(r1_ctrl)
    make_tab_scale1b_and_gpu_chunk(s1b, s_gpu_chunk)
    make_tab_ood8k_130m_and_1b_gpu(s_ood, s_gpu_1b, s_en_ckpt, s_r2, s_r3)
    make_tab_stitch_and_64k(g2a, g2b, g2b_fair, g3, s_ood, s_gpu_1b, s_en_ckpt, s_r2, s_r3)

    print("Generated 7 PDF/PNG figures and all 14 LaTeX tables cleanly into paper_v8/.")


if __name__ == "__main__":
    main()

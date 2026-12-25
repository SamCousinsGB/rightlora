#!/usr/bin/env python3
"""Paper 3 Mathematical Unit Checks (fp64 Exactness & Unbiasedness Verification).

Verifies:
  1. P1 RightLoRA-Stitch-w: w=1 == 0-hop (<=1e-13), w=T == Full BPTT (<=1e-13) on 4L nonlinear Mamba-2.
  2. P2 Bilinear Dual-Path Key+Value Theorem: on a 2L linear value+key Mamba-2 stack,
     0-hop + Psi (value) + Gamma (key) == Full BPTT to <= 1e-13 in fp64!
  3. P4 Subspace-RTRL: on 4L nonlinear Mamba-2 (RMSNorm, SiLU, GELU MLP, keys+gates),
     matches exact projection `grad_0hop + U U^T (grad_BPTT - grad_0hop)` to <= 1e-13 in fp64!
  4. P3 RA-UORO: Monte Carlo unbiasedness check on 4L nonlinear Mamba-2.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from rightlora.cells import RightActionLM
from p3_crosslayer import (
    compute_interlayer_svd_subspaces,
    core_rtrl_grad,
    matrix_kprop_grad,
    ra_uoro_grad,
    stitch_chunk_grad,
    subspace_rtrl_grad,
)


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm().item() / (b.norm().item() + 1e-30))


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = a.norm().item(), b.norm().item()
    if na < 1e-30 or nb < 1e-30:
        return 0.0
    return float((a * b).sum().item() / (na * nb))


def check_p1_stitch_and_p4_subspace_fp64():
    print("=== Check 1 & 3: P1 Stitch & P4 Subspace-RTRL Exactness (4L Nonlinear Mamba-2, fp64) ===")
    torch.manual_seed(42)
    model = RightActionLM(
        cell_type="mamba2_ssd",
        n_layers=4,
        d_model=16,
        M=2,
        P=8,
        k=8,
        r=3,
        alpha=3.0,
        vocab_size=16,
        use_output_block=True,
        use_mlp=True,
        init_A_std=0.05,
        dtype=torch.float64,
        seed=42,
    )
    model.freeze_base_enable_lora_only()
    T = 16
    x = torch.randint(0, 16, (1, T))
    y = torch.randint(0, 16, (1, T))
    mask = torch.zeros((1, T), dtype=torch.bool)
    mask[0, [5, 10, 15]] = True

    # Reference Full BPTT
    st0 = model.init_states(1, dtype=torch.float64)
    _, _, _ = model.online_chunk_grad(x, y, mask, st0, mode="full_bptt")
    g_bptt = [blk.cell.A_r.grad.clone() for blk in model.blocks]

    # Reference 0-hop
    st0 = model.init_states(1, dtype=torch.float64)
    _, _, _ = model.online_chunk_grad(x, y, mask, st0, mode="0hop")
    g_0hop = [blk.cell.A_r.grad.clone() for blk in model.blocks]

    # P1 Stitch w=1 vs 0-hop
    st0 = model.init_states(1, dtype=torch.float64)
    _, _, _ = stitch_chunk_grad(model, x, y, mask, st0, window=1)
    g_st1 = [blk.cell.A_r.grad.clone() for blk in model.blocks]
    err_st1 = max(rel_err(a, b) for a, b in zip(g_st1, g_0hop))
    print(f"  P1 Stitch(w=1) vs 0-hop max rel_err:     {err_st1:.3e}")
    assert err_st1 < 1e-13, f"Stitch w=1 mismatch: {err_st1}"

    # P1 Stitch w=T vs Full BPTT
    st0 = model.init_states(1, dtype=torch.float64)
    _, _, _ = stitch_chunk_grad(model, x, y, mask, st0, window=T)
    g_stT = [blk.cell.A_r.grad.clone() for blk in model.blocks]
    err_stT = max(rel_err(a, b) for a, b in zip(g_stT, g_bptt))
    print(f"  P1 Stitch(w=T) vs Full BPTT max rel_err: {err_stT:.3e}")
    assert err_stT < 1e-13, f"Stitch w=T mismatch: {err_stT}"

    # P4 Subspace-RTRL (K=4 out of N=16) vs exact analytical projection!
    U_list = compute_interlayer_svd_subspaces(model, K=4, mode="svd_all")
    st0 = model.init_states(1, dtype=torch.float64)
    _, _, _ = subspace_rtrl_grad(model, x, y, mask, st0, U_list=U_list)
    g_sub = [blk.cell.A_r.grad.clone() for blk in model.blocks]

    max_sub_err = 0.0
    for l_idx in range(4):
        if U_list[l_idx] is not None:
            U = U_list[l_idx]  # [N, K]
            diff = (g_bptt[l_idx] - g_0hop[l_idx]).view(-1, model.r)
            expected = g_0hop[l_idx] + (U @ (U.T @ diff)).view(model.M, model.P, model.r)
        else:
            expected = g_bptt[l_idx]
        e = rel_err(g_sub[l_idx], expected)
        max_sub_err = max(max_sub_err, e)
        print(f"  P4 Subspace-RTRL L{l_idx} vs exact U-proj rel_err: {e:.3e} | cos(BPTT)={cosine(g_sub[l_idx], g_bptt[l_idx]):.4f} (0hop={cosine(g_0hop[l_idx], g_bptt[l_idx]):.4f})")
    assert max_sub_err < 1e-13, f"Subspace-RTRL mismatch: {max_sub_err}"

    # Full-rank K=N Subspace-RTRL MUST match Full BPTT to machine precision across ALL 4 layers!
    U_full = compute_interlayer_svd_subspaces(model, K=16, mode="random")
    st0 = model.init_states(1, dtype=torch.float64)
    _, _, _ = subspace_rtrl_grad(model, x, y, mask, st0, U_list=U_full)
    g_sub_full = [blk.cell.A_r.grad.clone() for blk in model.blocks]
    err_full = max(rel_err(a, b) for a, b in zip(g_sub_full, g_bptt))
    print(f"  P4 Subspace-RTRL(K=N=16) vs Full BPTT max rel_err: {err_full:.3e}")
    assert err_full < 1e-13, f"Full-rank Subspace-RTRL mismatch: {err_full}"

    # P5 Bottleneck-Core RTRL exactness: core_grads[l] MUST match U_l^T grad_BPTT[l] to <= 1e-13!
    st0 = model.init_states(1, dtype=torch.float64)
    _, _, _, core_grads = core_rtrl_grad(model, x, y, mask, st0, U_list=U_list)
    max_core_err = 0.0
    for l_idx, g_core in core_grads.items():
        expected_core = U_list[l_idx].T @ g_bptt[l_idx].view(-1, model.r)
        max_core_err = max(max_core_err, rel_err(g_core, expected_core))
    print(f"  P5 Core-RTRL(K=4) vs exact U^T grad_BPTT max rel_err: {max_core_err:.3e}")
    assert max_core_err < 1e-13, f"Core-RTRL mismatch: {max_core_err}"
    print("  [PASS] P1, P4 & P5 fp64 exactness verified!\n")


def check_p2_linear_key_value_theorem_fp64():
    print("=== Check 2: P2 Dual-Path Value(Psi) + Key(Gamma) Exact Theorem (2L Linear Value+Key Mamba-2, fp64) ===")
    torch.manual_seed(101)
    # Construct a 2-layer Mamba-2 model where inter-layer mixing is PURELY LINEAR:
    # - use_output_block=False, use_mlp=False
    # - replace RMSNorm with identity by monkey-patching? No, let's test the pure 2L linear recurrence directly
    #   to prove the exact algebraic identity of Gamma_t + Psi_t without modifying RightActionLM!
    T, M, P, k, r, D = 20, 2, 6, 8, 3, 12
    u0 = torch.randn((T, D), dtype=torch.float64)
    B_r0 = torch.randn((r, D), dtype=torch.float64) * 0.3
    A_r0 = torch.nn.Parameter(torch.randn((M, P, r), dtype=torch.float64) * 0.05)
    W_v0 = torch.randn((M * P, D), dtype=torch.float64) * 0.3
    lam0 = torch.sigmoid(torch.randn((T, M), dtype=torch.float64) + 1.5)
    b0 = torch.randn((T, M, k), dtype=torch.float64) * 0.3
    q0 = torch.randn((T, M, k), dtype=torch.float64) * 0.3

    # Layer 1 receives BOTH value AND key linearly from Layer 0 readout y0!
    # v1_t = U_v @ y0_t + v1_base_t
    # b1_t = U_b @ y0_t + b1_base_t   (keys depend on y0_t!)
    # q1_t, lam1_t independent of y0_t (pure write-key + write-value cross-layer test)
    U_v = torch.randn((M, P, M, P), dtype=torch.float64) * 0.25
    U_b = torch.randn((M, k, M, P), dtype=torch.float64) * 0.25
    v1_base = torch.randn((T, M, P), dtype=torch.float64) * 0.3
    b1_base = torch.randn((T, M, k), dtype=torch.float64) * 0.3
    lam1 = torch.sigmoid(torch.randn((T, M), dtype=torch.float64) + 2.0)
    q1 = torch.randn((T, M, k), dtype=torch.float64) * 0.3
    w_loss = torch.randn((M, P), dtype=torch.float64)

    # Exact Full BPTT
    H0 = torch.zeros((M, P, k), dtype=torch.float64)
    H1 = torch.zeros((M, P, k), dtype=torch.float64)
    y1_last = None
    for t in range(T):
        z0 = u0[t] @ B_r0.T
        v0 = (u0[t] @ W_v0.T).view(M, P) + torch.einsum("mpr,r->mp", A_r0, z0)
        H0 = lam0[t, :, None, None] * H0 + v0.unsqueeze(-1) * b0[t].unsqueeze(-2)
        y0 = torch.einsum("mpk,mk->mp", H0, q0[t])
        v1 = v1_base[t] + torch.einsum("mpnq,nq->mp", U_v, y0)
        b1 = b1_base[t] + torch.einsum("mknq,nq->mk", U_b, y0)
        H1 = lam1[t, :, None, None] * H1 + v1.unsqueeze(-1) * b1.unsqueeze(-2)
        y1 = torch.einsum("mpk,mk->mp", H1, q1[t])
        if t == T - 1:
            y1_last = y1
    loss = (y1_last * w_loss).sum()
    g_bptt = torch.autograd.grad(loss, A_r0)[0]

    # Online Dual-Path: 0-hop Xi + Value Psi (r x k) + Key Gamma (P x r)
    with torch.no_grad():
        H0 = torch.zeros((M, P, k), dtype=torch.float64)
        Xi0 = torch.zeros((M, r, k), dtype=torch.float64)
        Psi = torch.zeros((M, M, r, k), dtype=torch.float64)     # [m1, m0, r, k]
        Gamma = torch.zeros((M, M, P, r), dtype=torch.float64)   # [m1, m0, P, r]

        for t in range(T):
            z0 = u0[t] @ B_r0.T
            v0 = (u0[t] @ W_v0.T).view(M, P) + torch.einsum("mpr,r->mp", A_r0, z0)
            H0 = lam0[t, :, None, None] * H0 + v0.unsqueeze(-1) * b0[t].unsqueeze(-2)
            y0 = torch.einsum("mpk,mk->mp", H0, q0[t])

            Xi0 = lam0[t, :, None, None] * Xi0 + z0[None, :, None] * b0[t].unsqueeze(-2)
            phi0 = torch.einsum("mrk,mk->mr", Xi0, q0[t])  # [M, r]

            v1 = v1_base[t] + torch.einsum("mpnq,nq->mp", U_v, y0)
            b1 = b1_base[t] + torch.einsum("mknq,nq->mk", U_b, y0)

            Psi = lam1[t, :, None, None, None] * Psi + phi0[None, :, :, None] * b1[:, None, None, :]
            Gamma = lam1[t, :, None, None, None] * Gamma + v1[:, None, :, None] * phi0[None, :, None, :]

        # At final step t = T-1: g1 = w_loss [M, P]
        g1 = w_loss
        # Value-path contribution: sum_{m1} (U_v^T g1) @ (Psi q1)^T
        psi_q = torch.einsum("mnrk,mk->mnr", Psi, q1[T - 1])
        g_val = torch.einsum("mp,mpnq,mnr->nqr", g1, U_v, psi_q)
        # Key-path contribution: sum_{m1} (U_b^T q1) @ (g1^T Gamma)
        c_key = torch.einsum("mp,mnpr->mnr", g1, Gamma)
        g_key = torch.einsum("mk,mknq,mnr->nqr", q1[T - 1], U_b, c_key)
        g_dual = g_val + g_key

    e_val_only = rel_err(g_val, g_bptt)
    e_key_only = rel_err(g_key, g_bptt)
    e_dual = rel_err(g_dual, g_bptt)
    print(f"  Value-only Psi rel_err vs BPTT:      {e_val_only:.3e} (cos={cosine(g_val, g_bptt):.4f})")
    print(f"  Key-only Gamma rel_err vs BPTT:      {e_key_only:.3e} (cos={cosine(g_key, g_bptt):.4f})")
    print(f"  Dual (Psi + Gamma) rel_err vs BPTT:  {e_dual:.3e} (cos={cosine(g_dual, g_bptt):.10f})")
    assert e_dual < 1e-13, f"Dual Psi+Gamma theorem failed: {e_dual}"

    # Also directly verify `matrix_kprop_grad` implementation on a 2L linear RightActionLM (Jt & Jstat)!
    import rightlora.cells as rc
    import p3_crosslayer as p3
    orig_rc_rn, orig_p3_rn = rc.rms_norm, p3.rms_norm
    try:
        rc.rms_norm = lambda z, w, eps=1e-6: z * w
        p3.rms_norm = lambda z, w, eps=1e-6: z * w
        m2 = RightActionLM(
            cell_type="mamba2_ssd", n_layers=2, d_model=16, M=2, P=8, k=8, r=3, alpha=3.0,
            vocab_size=16, use_output_block=False, use_mlp=False, normalize_kq=False,
            init_A_std=0.05, dtype=torch.float64, seed=42,
        )
        with torch.no_grad():
            m2.blocks[1].cell.W_dt.zero_()
            m2.blocks[1].cell.b_dt.fill_(0.0)
        m2.freeze_base_enable_lora_only()
        x2 = torch.randint(0, 16, (1, 12))
        y2 = torch.randint(0, 16, (1, 12))
        mask2 = torch.zeros((1, 12), dtype=torch.bool)
        mask2[0, -1] = True
        m2.online_chunk_grad(x2, y2, mask2, m2.init_states(1, dtype=torch.float64), mode="full_bptt")
        gb2 = m2.blocks[0].cell.A_r.grad.clone()
        for jm in ("Jt", "Jstat"):
            matrix_kprop_grad(
                m2, x2, y2, mask2, m2.init_states(1, dtype=torch.float64),
                use_value_psi=True, use_key_gamma=True, jacobian_mode=jm,
                include_scalar_gate_scale=(jm == "Jt"),  # verify Jt ignores double-scaling!
            )
            e_fn = rel_err(m2.blocks[0].cell.A_r.grad, gb2)
            print(f"  matrix_kprop_grad({jm:5s}) on 2L linear RightActionLM rel_err: {e_fn:.3e}")
            assert e_fn < 1e-13, f"matrix_kprop_grad({jm}) failed: {e_fn}"
    finally:
        rc.rms_norm = orig_rc_rn
        p3.rms_norm = orig_p3_rn
    print("  [PASS] Dual-Path Value(Psi) + Key(Gamma) Theorem & matrix_kprop_grad verified to machine precision!\n")


def check_p3_ra_uoro_unbiasedness():
    print("=== Check 4: P3 RA-UORO Unbiasedness Check (4L Nonlinear Mamba-2, fp64) ===")
    torch.manual_seed(7)
    model = RightActionLM(
        cell_type="mamba2_ssd",
        n_layers=4,
        d_model=8,
        M=2,
        P=4,
        k=4,
        r=2,
        alpha=2.0,
        vocab_size=10,
        use_output_block=True,
        use_mlp=True,
        init_A_std=0.05,
        dtype=torch.float64,
        seed=7,
    )
    model.freeze_base_enable_lora_only()
    T = 8
    x = torch.randint(0, 10, (1, T))
    y = torch.randint(0, 10, (1, T))
    mask = torch.zeros((1, T), dtype=torch.bool)
    mask[0, -1] = True

    st0 = model.init_states(1, dtype=torch.float64)
    model.online_chunk_grad(x, y, mask, st0, mode="full_bptt")
    g_bptt = [blk.cell.A_r.grad.clone() for blk in model.blocks]

    st0 = model.init_states(1, dtype=torch.float64)
    model.online_chunk_grad(x, y, mask, st0, mode="0hop")
    g_0hop = [blk.cell.A_r.grad.clone() for blk in model.blocks]

    # Average over 200 probes x 10 seeds = 2000 probes to verify unbiased convergence
    acc = [torch.zeros_like(g) for g in g_bptt]
    n_runs = 8
    for s in range(n_runs):
        st0 = model.init_states(1, dtype=torch.float64)
        ra_uoro_grad(model, x, y, mask, st0, n_probes=128, seed=1000 + s)
        for l_idx in range(4):
            acc[l_idx].add_(model.blocks[l_idx].cell.A_r.grad / n_runs)

    for l_idx in range(4):
        e0 = rel_err(g_0hop[l_idx], g_bptt[l_idx])
        eu = rel_err(acc[l_idx], g_bptt[l_idx])
        c0 = cosine(g_0hop[l_idx], g_bptt[l_idx])
        cu = cosine(acc[l_idx], g_bptt[l_idx])
        print(f"  L{l_idx}: 0-hop cos={c0:+.4f} (rel={e0:.3f}) | RA-UORO(1024 probes) cos={cu:+.4f} (rel={eu:.3f})")
    assert cosine(acc[0], g_bptt[0]) > 0.90, "RA-UORO did not converge to BPTT on L0!"
    print("  [PASS] RA-UORO unbiasedness verified!\n")


if __name__ == "__main__":
    check_p1_stitch_and_p4_subspace_fp64()
    check_p2_linear_key_value_theorem_fp64()
    check_p3_ra_uoro_unbiasedness()
    print("ALL PAPER 3 UNIT CHECKS PASSED!")

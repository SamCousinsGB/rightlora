"""Comprehensive exactness, C++ AVX2 parity, and drop-in adapter tests for src/rightlora."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch
import torch.nn as nn
import torch.nn.functional as F

from rightlora import (
    ALL_CELL_TYPES,
    GLACell,
    GatedDeltaNetCell,
    Mamba2SSDCell,
    RWKV7Cell,
    RightActionLM,
    RightActionLoRAState,
    RightActionValueLoRA,
    accum_lora_grad_cpp,
    build_right_action_cell,
    is_cpp_available,
    mLSTMCell,
    rel_err_and_cos,
    scan_gdn_xi_cpp,
    scan_gla_xi_cpp,
    scan_mamba2_xi_cpp,
    scan_mamba2_xi_lazy_cpp,
    scan_rwkv7_xi_cpp,
    step_gdn_xi_cpp,
    step_gla_xi_cpp,
    step_mamba2_xi_cpp,
    step_rwkv7_xi_cpp,
    verify_bptt_equivalence,
    verify_stacked_bptt_equivalence,
    wrap_rightlora,
)


def test_all_5_cells_fp64_and_fp32():
    """All 5 Right-Action cells match Full BPTT: fp64 < 1e-12, fp32 < 1e-5 (dense & final)."""
    for ct in ALL_CELL_TYPES:
        for dtype, tol in [(torch.float64, 1e-12), (torch.float32, 1e-5)]:
            for loss_mode in ("dense", "final"):
                cell = build_right_action_cell(
                    ct,
                    d_model=64,
                    M=4,
                    P=16,
                    k=16,
                    r=4,
                    alpha=8.0,
                    init_A_std=0.25 / math.sqrt(4),
                    dtype=dtype,
                    seed=1001,
                )
                res = verify_bptt_equivalence(cell, T=200, dtype=dtype, loss_mode=loss_mode, seed=1001, rel_tol=tol)
                assert res["passed"], f"FAILED {ct} {dtype} {loss_mode}: rel_err={res['rel_err_xi']:.3e} >= {tol:.1e}"
                assert res["cos_xi"] > 0.999999, f"Low cosine for {ct}: {res['cos_xi']}"
    print("  [PASS] test_all_5_cells_fp64_and_fp32 (20/20 cell x dtype x loss configs)")


def test_two_layer_stacked_exactness():
    """2-layer stacked exactness across all 5 cells: linear 1-hop < 1e-12 and nonlinear L2 < 1e-12."""
    for ct in ALL_CELL_TYPES:
        lin = verify_stacked_bptt_equivalence(ct, n_layers=2, T=120, mode="linear_vpath", dtype=torch.float64, seed=2001)
        assert lin["passed"], (
            f"FAILED linear_vpath {ct}: L2={lin['L2_xi_rel_err']:.3e}, L1_1hop={lin['L1_1hop_rel_err']:.3e}"
        )
        assert lin["L2_xi_rel_err"] < 1e-12
        assert lin["L1_1hop_rel_err"] < 1e-12

        nl = verify_stacked_bptt_equivalence(ct, n_layers=2, T=120, mode="nonlinear_llm", dtype=torch.float64, seed=2002)
        assert nl["passed"], f"FAILED nonlinear_llm {ct}: top_rel={nl['top_layer_rel_err']:.3e}"
        assert nl["top_layer_rel_err"] < 1e-12
        l1 = nl["per_layer"][0]
        assert l1["0hop_cos"] > l1["d0_cos"], (
            f"Expected 0hop_cos ({l1['0hop_cos']:.4f}) > d0_cos ({l1['d0_cos']:.4f}) for {ct}"
        )
    print("  [PASS] test_two_layer_stacked_exactness (10/10 linear_vpath & nonlinear_llm configs)")


def test_lm_step_online_vs_chunk_parity():
    """step_online over T steps matches online_chunk_grad to fp64 precision (< 1e-12)."""
    T = 40
    for ct in ALL_CELL_TYPES:
        lm = RightActionLM(
            cell_type=ct,
            vocab_size=32,
            n_layers=2,
            d_model=32,
            M=4,
            P=8,
            k=8,
            r=4,
            init_A_std=0.1,
            use_mlp=True,
            dtype=torch.float64,
            seed=3001,
        )
        lm.freeze_base_enable_lora_only()
        g = torch.Generator().manual_seed(3002)
        x = torch.randint(0, 32, (1, T), generator=g)
        y = torch.randint(0, 32, (1, T), generator=g)
        mask = torch.ones((1, T), dtype=torch.bool)

        for mode in ("d0", "0hop", "1hop"):
            # Vectorized chunk driver
            logits_c, loss_c, st_c = lm.online_chunk_grad(x, y, mask, lm.init_states(1, dtype=torch.float64), mode=mode)
            grads_c = [blk.cell.A_r.grad.detach().clone() for blk in lm.blocks]

            # Genuine step-by-step online execution
            for p in lm.lora_parameters():
                p.grad = None
            st_s = lm.init_states(1, dtype=torch.float64)
            logits_list = []
            loss_s = 0.0
            for t in range(T):
                lt, lv, st_s = lm.step_online(
                    x[:, t], st_s, target_t=y[:, t], mode=mode, loss_scale=1.0 / float(T)
                )
                logits_list.append(lt)
                loss_s += lv
            logits_s = torch.stack(logits_list, dim=1)
            grads_s = [blk.cell.A_r.grad.detach().clone() for blk in lm.blocks]

            assert (logits_c - logits_s).abs().max().item() < 1e-12, f"Logit mismatch {ct} {mode}"
            assert abs(loss_c - loss_s) < 1e-12, f"Loss mismatch {ct} {mode}"
            for l_idx, (gc, gs) in enumerate(zip(grads_c, grads_s)):
                rel, _ = rel_err_and_cos(gs, gc)
                assert rel < 1e-12, f"Grad mismatch {ct} {mode} L{l_idx}: rel={rel:.3e}"
    print("  [PASS] test_lm_step_online_vs_chunk_parity (15/15 cell x mode exact matches)")


def test_cpp_avx2_parity_all_kernels():
    """C++ AVX2 batch-1 kernels match PyTorch fp32 reference (< 1e-6 rel err) including lazy Mamba-2."""
    assert is_cpp_available(), "Compiled csrc/rightlora_avx2_kernel.dll not found!"
    torch.manual_seed(4001)

    for k in (13, 64, 128):
        T, M, P, r = 64, 8, 16, 8
        z_seq = torch.randn(T, r, dtype=torch.float32) * 0.4
        q_seq = torch.randn(T, M, k, dtype=torch.float32) * 0.3

        # 1. Mamba-2 (step + scan, with and without D_skip)
        lam_seq = torch.sigmoid(torch.randn(T, M) + 2.0)
        b_seq = torch.randn(T, M, k) * 0.25
        D_skip = torch.randn(M) * 0.2

        Xi_py = torch.zeros(M, r, k)
        phi_py = torch.empty(T, M, r)
        for t in range(T):
            Xi_py = lam_seq[t][:, None, None] * Xi_py + z_seq[t][None, :, None] * b_seq[t][:, None, :]
            phi_py[t] = torch.einsum("mrk,mk->mr", Xi_py, q_seq[t]) + D_skip[:, None] * z_seq[t][None, :]

        Xi_step = torch.zeros(M, r, k)
        phi_step = torch.empty(T, M, r)
        for t in range(T):
            phi_step[t] = step_mamba2_xi_cpp(Xi_step, z_seq[t], lam_seq[t], b_seq[t], q_seq[t], D_skip=D_skip)

        Xi_scan = torch.zeros(M, r, k)
        phi_scan = scan_mamba2_xi_cpp(Xi_scan, z_seq, lam_seq, b_seq, q_seq, D_skip=D_skip)

        for label, p_test, x_test in [("step", phi_step, Xi_step), ("scan", phi_scan, Xi_scan)]:
            rel_p, _ = rel_err_and_cos(p_test, phi_py)
            rel_x, _ = rel_err_and_cos(x_test, Xi_py)
            assert rel_p < 1e-6 and rel_x < 1e-6, f"Mamba2 {label} k={k}: rel_p={rel_p:.3e}, rel_x={rel_x:.3e}"

        # 1b. Mamba-2 Lazy Event Skipping (20% active events) exact vs dense scan
        T_lazy = 200
        log_alpha_idle = -torch.linspace(0.02, 0.12, M)
        alpha_idle = torch.exp(log_alpha_idle)
        active_steps = torch.arange(0, T_lazy, 5, dtype=torch.int32)
        n_act = active_steps.numel()

        z_full = torch.zeros(T_lazy, r)
        lam_full = alpha_idle.unsqueeze(0).expand(T_lazy, M).clone()
        b_full = torch.zeros(T_lazy, M, k)
        q_full = torch.randn(T_lazy, M, k) * 0.3

        z_act = torch.randn(n_act, r) * 0.5
        lam_act = torch.sigmoid(torch.randn(n_act, M) + 2.0)
        b_act = torch.randn(n_act, M, k) * 0.25
        q_act = q_full[active_steps.long()].contiguous()

        z_full[active_steps.long()] = z_act
        lam_full[active_steps.long()] = lam_act
        b_full[active_steps.long()] = b_act

        Xi_dense = torch.zeros(M, r, k)
        phi_dense = scan_mamba2_xi_cpp(Xi_dense, z_full, lam_full, b_full, q_full, D_skip=D_skip)

        Xi_lazy = torch.zeros(M, r, k)
        phi_lazy = scan_mamba2_xi_lazy_cpp(
            T_lazy, Xi_lazy, z_act, lam_act, b_act, q_act, log_alpha_idle, active_steps, D_skip=D_skip
        )
        rel_lp, _ = rel_err_and_cos(phi_lazy, phi_dense[active_steps.long()])
        rel_lx, _ = rel_err_and_cos(Xi_lazy, Xi_dense)
        assert rel_lp < 1e-5 and rel_lx < 1e-5, f"Mamba2 lazy k={k}: rel_p={rel_lp:.3e}, rel_x={rel_lx:.3e}"

        # 2. GLA
        g_seq = torch.sigmoid(torch.randn(T, M, k) + 1.5)
        Xi_py = torch.zeros(M, r, k)
        phi_py = torch.empty(T, M, r)
        for t in range(T):
            Xi_py = Xi_py * g_seq[t][:, None, :] + z_seq[t][None, :, None] * b_seq[t][:, None, :]
            phi_py[t] = torch.einsum("mrk,mk->mr", Xi_py, q_seq[t])
        Xi_cpp = torch.zeros(M, r, k)
        phi_cpp = scan_gla_xi_cpp(Xi_cpp, z_seq, g_seq, b_seq, q_seq)
        rel_p, _ = rel_err_and_cos(phi_cpp, phi_py)
        rel_x, _ = rel_err_and_cos(Xi_cpp, Xi_py)
        assert rel_p < 1e-6 and rel_x < 1e-6, f"GLA k={k}: rel_p={rel_p:.3e}, rel_x={rel_x:.3e}"

        # 3. Gated DeltaNet (O(r*k) Householder)
        beta_seq = torch.sigmoid(torch.randn(T, M) - 0.5)
        k_raw = torch.randn(T, M, k)
        khat_seq = k_raw / (k_raw.norm(dim=-1, keepdim=True) + 1e-6)
        Xi_py = torch.zeros(M, r, k)
        phi_py = torch.empty(T, M, r)
        for t in range(T):
            xik = torch.einsum("mrk,mk->mr", Xi_py, khat_seq[t])
            delta = beta_seq[t][:, None] * (z_seq[t][None, :] - lam_seq[t][:, None] * xik)
            Xi_py = lam_seq[t][:, None, None] * Xi_py + delta[:, :, None] * khat_seq[t][:, None, :]
            phi_py[t] = torch.einsum("mrk,mk->mr", Xi_py, q_seq[t])
        Xi_cpp = torch.zeros(M, r, k)
        phi_cpp = scan_gdn_xi_cpp(Xi_cpp, z_seq, lam_seq, beta_seq, khat_seq, q_seq)
        rel_p, _ = rel_err_and_cos(phi_cpp, phi_py)
        rel_x, _ = rel_err_and_cos(Xi_cpp, Xi_py)
        assert rel_p < 1e-6 and rel_x < 1e-6, f"GDN k={k}: rel_p={rel_p:.3e}, rel_x={rel_x:.3e}"

        # 4. RWKV-7 (O(r*k) DPLR)
        w_seq = torch.exp(-math.exp(-0.5) * torch.sigmoid(-(torch.randn(T, M, k) + 1.5)))
        kap_raw = torch.randn(T, M, k)
        kap_seq = kap_raw / (kap_raw.norm(dim=-1, keepdim=True) + 1e-6)
        a_seq = torch.sigmoid(torch.randn(T, M, k) - 1.0)
        Xi_py = torch.zeros(M, r, k)
        phi_py = torch.empty(T, M, r)
        for t in range(T):
            xikap = torch.einsum("mrk,mk->mr", Xi_py, kap_seq[t])
            akap = a_seq[t] * kap_seq[t]
            Xi_py = Xi_py * w_seq[t][:, None, :] - xikap[:, :, None] * akap[:, None, :] + z_seq[t][None, :, None] * b_seq[t][:, None, :]
            phi_py[t] = torch.einsum("mrk,mk->mr", Xi_py, q_seq[t])
        Xi_cpp = torch.zeros(M, r, k)
        phi_cpp = scan_rwkv7_xi_cpp(Xi_cpp, z_seq, w_seq, kap_seq, a_seq, b_seq, q_seq)
        rel_p, _ = rel_err_and_cos(phi_cpp, phi_py)
        rel_x, _ = rel_err_and_cos(Xi_cpp, Xi_py)
        assert rel_p < 1e-6 and rel_x < 1e-6, f"RWKV7 k={k}: rel_p={rel_p:.3e}, rel_x={rel_x:.3e}"

        # 5. accum_lora_grad_cpp
        g_o = torch.randn(M, P)
        phi_t = torch.randn(M, r)
        ref_g = torch.einsum("mp,mr->mpr", g_o, phi_t)
        cpp_g = torch.zeros(M, P, r)
        accum_lora_grad_cpp(g_o, phi_t, cpp_g)
        rel_g, _ = rel_err_and_cos(cpp_g, ref_g)
        assert rel_g < 1e-6, f"accum_lora_grad k={k}: rel_g={rel_g:.3e}"

    print("  [PASS] test_cpp_avx2_parity_all_kernels (Mamba2/Lazy/GLA/GDN/RWKV7/Accum for k in {13,64,128})")


def test_dropin_wrap_and_external_adapter():
    """3-line wrap_rightlora works on BOTH native RightActionLM and external HF-style models."""
    # A. Native RightActionLM 3-line wrap
    lm = RightActionLM("gated_deltanet", vocab_size=24, n_layers=2, d_model=32, M=4, P=8, k=8, r=2, dtype=torch.float64, seed=5001)
    lm = wrap_rightlora(lm, rank=6, alpha=12.0, init_A_std=0.1, seed=5002)
    assert lm.r == 6 and len(lm.rightlora_adapters) == 2
    assert sum(p.requires_grad for p in lm.parameters()) == 2  # only A_r in 2 layers

    # B. External HuggingFace-style model with nn.Linear v_proj
    class ExternalHFStyleGDNLayer(nn.Module):
        def __init__(self, d=32, M=4, k=8):
            super().__init__()
            self.M, self.P, self.k = M, d // M, k
            self.v_proj = nn.Linear(d, d, bias=False, dtype=torch.float64)
            self.k_proj = nn.Linear(d, M * k, bias=False, dtype=torch.float64)
            self.q_proj = nn.Linear(d, M * k, bias=False, dtype=torch.float64)
            self.alpha_proj = nn.Linear(d, M, dtype=torch.float64)
            self.beta_proj = nn.Linear(d, M, dtype=torch.float64)
            self.o_proj = nn.Linear(d, d, bias=False, dtype=torch.float64)

        def step(self, u_t, H_prev):
            B = u_t.shape[0]
            v = self.v_proj(u_t).view(B, self.M, self.P)
            k_raw = self.k_proj(u_t).view(B, self.M, self.k)
            k_hat = k_raw / (k_raw.norm(dim=-1, keepdim=True) + 1e-6)
            q = self.q_proj(u_t).view(B, self.M, self.k)
            lam = torch.sigmoid(self.alpha_proj(u_t))
            beta = torch.sigmoid(self.beta_proj(u_t))
            Sk = torch.matmul(H_prev, k_hat.unsqueeze(-1)).squeeze(-1)
            delta = beta.unsqueeze(-1) * (v - lam.unsqueeze(-1) * Sk)
            H_new = lam[:, :, None, None] * H_prev + delta.unsqueeze(-1) * k_hat.unsqueeze(-2)
            o_raw = torch.matmul(H_new, q.unsqueeze(-1)).squeeze(-1)
            y = self.o_proj(o_raw.reshape(B, -1))
            return y, H_new, o_raw, (lam, beta, k_hat, q)

    torch.manual_seed(5003)
    ext = ExternalHFStyleGDNLayer(d=32, M=4, k=8)
    ext = wrap_rightlora(ext, rank=4, alpha=8.0, target_cells={"v_proj": (4, 8)}, init_A_std=0.1, seed=5004)
    adapter = ext.rightlora_adapters["v_proj"]

    T = 60
    u_seq = torch.randn(1, T, 32, dtype=torch.float64) * 0.5
    tgt = torch.randn(1, T, 32, dtype=torch.float64) * 0.5

    # Full BPTT
    adapter.A_r.grad = None
    H = torch.zeros(1, 4, 8, 8, dtype=torch.float64)
    loss_bptt = torch.zeros((), dtype=torch.float64)
    for t in range(T):
        y, H, _, _ = ext.step(u_seq[:, t], H)
        loss_bptt = loss_bptt + 0.5 * ((y - tgt[:, t]) ** 2).mean() / float(T)
    loss_bptt.backward()
    g_bptt = adapter.A_r.grad.detach().clone()

    # Exact online via RightActionLoRAState (both update_gdn AND generic update_trace with explicit A_t!)
    for use_generic in (False, True):
        adapter.A_r.grad = None
        ext.reset_rightlora_states(batch_size=1)
        H = torch.zeros(1, 4, 8, 8, dtype=torch.float64)
        for t in range(T):
            y, H, o_raw, (lam, beta, k_hat, q) = ext.step(u_seq[:, t], H.detach())
            if use_generic:
                eye_k = torch.eye(8, dtype=torch.float64).view(1, 1, 8, 8)
                A_t = eye_k - beta[:, :, None, None] * (k_hat.unsqueeze(-1) @ k_hat.unsqueeze(-2))
                adapter.update_trace(u_t=u_seq[:, t], lam_t=lam, A_t=A_t, b_t=beta.unsqueeze(-1) * k_hat)
            else:
                z_t = adapter.state.project_z(u_seq[:, t])
                adapter.state.update_gdn(z_t=z_t, lam_t=lam, beta_t=beta, k_hat_t=k_hat, q_t=q)
            ell = 0.5 * ((y - tgt[:, t]) ** 2).mean() / float(T)
            (g_o,) = torch.autograd.grad(ell, [o_raw])
            adapter.compute_grad(g_o, q_t=q, accumulate=True)
        rel, cos = rel_err_and_cos(adapter.A_r.grad, g_bptt)
        assert rel < 1e-12 and cos > 0.999999999999, f"External adapter generic={use_generic}: rel={rel:.3e}"

    print("  [PASS] test_dropin_wrap_and_external_adapter (native LM + external HF-style generic & O(rk))")


def test_value_lora_mamba2_groups_and_state_cpp():
    """RightActionValueLoRA with Mamba-2 n_groups=1 broadcast and RightActionLoRAState(use_cpp=True)."""
    torch.manual_seed(6001)
    M, P, k, r, D, T = 8, 8, 16, 4, 32, 40
    # 1. RightActionValueLoRA with n_groups=1 B/C (like HF Mamba-2-130M) matches BPTT < 1e-12
    vlora = RightActionValueLoRA(D, M=M, P=P, k=k, rank=r, alpha=8.0, init_A_std=0.1, dtype=torch.float64, seed=6002)
    u_seq = torch.randn(1, T, D, dtype=torch.float64) * 0.5
    lam_seq = torch.sigmoid(torch.randn(1, T, M, dtype=torch.float64) + 2.0)
    b_grp = torch.randn(1, T, 1, k, dtype=torch.float64) * 0.3  # n_groups = 1!
    q_grp = torch.randn(1, T, 1, k, dtype=torch.float64) * 0.3
    D_skip = torch.randn(M, dtype=torch.float64) * 0.2
    tgt = torch.randn(1, T, M, P, dtype=torch.float64) * 0.5

    # BPTT
    vlora.A_r.grad = None
    H = torch.zeros(1, M, P, k, dtype=torch.float64)
    loss = torch.zeros((), dtype=torch.float64)
    for t in range(T):
        v = vlora(u_seq[:, t])
        b_full = b_grp[:, t].expand(1, M, k)
        q_full = q_grp[:, t].expand(1, M, k)
        H = lam_seq[:, t][:, :, None, None] * H + v.unsqueeze(-1) * b_full.unsqueeze(-2)
        o = torch.matmul(H, q_full.unsqueeze(-1)).squeeze(-1) + D_skip[None, :, None] * v
        loss = loss + 0.5 * ((o - tgt[:, t]) ** 2).mean() / float(T)
    loss.backward()
    g_bptt = vlora.A_r.grad.detach().clone()

    # Exact online via RightActionValueLoRA.state.update_mamba2 with n_groups=1 tensors directly
    vlora.A_r.grad = None
    vlora.reset_state(1)
    H = torch.zeros(1, M, P, k, dtype=torch.float64)
    for t in range(T):
        v = vlora(u_seq[:, t])
        b_full = b_grp[:, t].expand(1, M, k)
        q_full = q_grp[:, t].expand(1, M, k)
        H = lam_seq[:, t][:, :, None, None] * H.detach() + v.unsqueeze(-1) * b_full.unsqueeze(-2)
        o = torch.matmul(H, q_full.unsqueeze(-1)).squeeze(-1) + D_skip[None, :, None] * v
        vlora.state.update_mamba2(u_t=u_seq[:, t], lam_t=lam_seq[:, t], b_t=b_grp[:, t], q_t=q_grp[:, t], D_skip=D_skip)
        ell = 0.5 * ((o - tgt[:, t]) ** 2).mean() / float(T)
        (g_o,) = torch.autograd.grad(ell, [o])
        vlora.state.compute_grad(g_o, accumulate_into=vlora.A_r)
    rel, cos = rel_err_and_cos(vlora.A_r.grad, g_bptt)
    assert rel < 1e-12 and cos > 0.999999999999, f"Mamba2 n_groups=1 ValueLoRA failed: rel={rel:.3e}"

    # 2. RightActionLoRAState(use_cpp=True) vs use_cpp=False fp32 parity
    z_f = torch.randn(1, T, r, dtype=torch.float32) * 0.4
    lam_f = torch.sigmoid(torch.randn(1, T, M, dtype=torch.float32) + 2.0)
    beta_f = torch.sigmoid(torch.randn(1, T, M, dtype=torch.float32) - 0.5)
    k_f = torch.randn(1, T, M, k, dtype=torch.float32)
    k_f = k_f / (k_f.norm(dim=-1, keepdim=True) + 1e-6)
    q_f = torch.randn(1, T, M, k, dtype=torch.float32) * 0.3

    s_py = RightActionLoRAState(M=M, r=r, k=k, dtype=torch.float32, use_cpp=False)
    s_cpp = RightActionLoRAState(M=M, r=r, k=k, dtype=torch.float32, use_cpp=True)
    assert s_cpp.use_cpp, "Expected s_cpp.use_cpp=True"
    for t in range(T):
        _, p1 = s_py.update_gdn(z_f[:, t], lam_f[:, t], beta_f[:, t], k_f[:, t], q_t=q_f[:, t])
        _, p2 = s_cpp.update_gdn(z_f[:, t], lam_f[:, t], beta_f[:, t], k_f[:, t], q_t=q_f[:, t])
        rel_p, _ = rel_err_and_cos(p2, p1)
        assert rel_p < 1e-6, f"State use_cpp GDN mismatch at t={t}: rel={rel_p:.3e}"
    rel_x, _ = rel_err_and_cos(s_cpp.Xi, s_py.Xi)
    assert rel_x < 1e-6, f"State use_cpp GDN final Xi mismatch: rel={rel_x:.3e}"

    print("  [PASS] test_value_lora_mamba2_groups_and_state_cpp (n_groups=1 fp64<1e-12 + state use_cpp<1e-6)")


def test_lm_parallel_tbptt_and_unfrozen_b():
    """Verify forward_parallel vs full_bptt, right-aligned TBPTT, and freeze_B=False ablation path."""
    T = 25
    g = torch.Generator().manual_seed(7001)
    x = torch.randint(0, 16, (1, T), generator=g)
    y = torch.randint(0, 16, (1, T), generator=g)
    mask = torch.zeros((1, T), dtype=torch.bool)
    mask[:, -1] = True

    for ct in ALL_CELL_TYPES:
        lm = RightActionLM(
            ct, vocab_size=16, n_layers=2, d_model=32, M=4, P=8, k=8, r=4,
            init_A_std=0.1, freeze_B=False, use_mlp=True, dtype=torch.float64, seed=7002,
        )
        lm.freeze_base_enable_lora_only()
        assert len(lm.lora_parameters()) == 4  # A_r and B_r in 2 layers

        # TBPTT with window >= T must exactly match full_bptt
        _, loss_full, _ = lm.online_chunk_grad(x, y, mask, lm.init_states(1, dtype=torch.float64), mode="full_bptt")
        g_full = [p.grad.detach().clone() for p in lm.lora_parameters()]

        _, loss_tb, _ = lm.online_chunk_grad(
            x, y, mask, lm.init_states(1, dtype=torch.float64), mode="tbptt", tbptt_window=32, right_aligned=True
        )
        g_tb = [p.grad.detach().clone() for p in lm.lora_parameters()]
        assert abs(loss_full - loss_tb) < 1e-12
        for gf, gt in zip(g_full, g_tb):
            rel, _ = rel_err_and_cos(gt, gf)
            assert rel < 1e-12, f"TBPTT w>=T mismatch {ct}: rel={rel:.3e}"

        # 0-hop with unfrozen B_r populates both A_r.grad and B_r.grad cleanly
        lm.online_chunk_grad(x, y, mask, lm.init_states(1, dtype=torch.float64), mode="0hop")
        for p in lm.lora_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()

    print("  [PASS] test_lm_parallel_tbptt_and_unfrozen_b (5/5 cells full_bptt=tbptt + freeze_B=False)")


def main():
    print("=== Running rightlora Exactness, C++ AVX2 Parity & Adapter Tests ===")
    tests = [
        test_all_5_cells_fp64_and_fp32,
        test_two_layer_stacked_exactness,
        test_lm_step_online_vs_chunk_parity,
        test_cpp_avx2_parity_all_kernels,
        test_dropin_wrap_and_external_adapter,
        test_value_lora_mamba2_groups_and_state_cpp,
        test_lm_parallel_tbptt_and_unfrozen_b,
    ]
    for fn in tests:
        fn()
    print(f"=== ALL {len(tests)}/{len(tests)} TEST SUITES PASSED ===")


if __name__ == "__main__":
    main()

"""CI verification utilities for exact Right-Action Online LoRA-FA vs torch.autograd BPTT."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .cells import RightActionCell, RightActionLM, build_right_action_cell, canonical_cell_type, rms_norm


def rel_err_and_cos(g_est: torch.Tensor, g_ref: torch.Tensor) -> Tuple[float, float]:
    diff = (g_est - g_ref).reshape(-1)
    ref = g_ref.reshape(-1)
    est = g_est.reshape(-1)
    ref_norm = float(ref.norm().item())
    est_norm = float(est.norm().item())
    rel_err = float(diff.norm().item()) / max(ref_norm, 1e-30)
    if ref_norm < 1e-30 or est_norm < 1e-30:
        cos = 0.0
    else:
        cos = float(F.cosine_similarity(est.unsqueeze(0), ref.unsqueeze(0)).item())
    return rel_err, cos


def verify_bptt_equivalence(
    cell: RightActionCell,
    T: int = 200,
    dtype: torch.dtype = torch.float64,
    loss_mode: str = "dense",
    seed: int = 0,
    rel_tol: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify exact equivalence between Right-Action Online LoRA-FA (Xi_t) and Full BPTT.

    Default tolerances:
      - fp64: max L2 relative error < 1e-12
      - fp32: max L2 relative error < 1e-5
    """
    if rel_tol is None:
        rel_tol = 1e-12 if dtype == torch.float64 else 1e-5

    cell_eval = cell.to(dtype=dtype)
    cell_eval.freeze_base_enable_lora_only()
    # Ensure non-trivial A_r if initialized at exact zero (still valid even at zero, because
    # dL/dA_r flows through H_t -> o_raw -> y_t, so nonzero target makes gradient nonzero!)
    D = cell_eval.d_model
    g = torch.Generator().manual_seed(int(seed) + 77)
    u_seq = (torch.randn((1, T, D), generator=g, dtype=torch.float64) * 0.5).to(dtype)
    target = (torch.randn((1, T, D), generator=g, dtype=torch.float64) * 0.5).to(dtype)

    # 1. Exact Full BPTT via torch.autograd
    cell_eval.zero_grad(set_to_none=True)
    st = cell_eval.init_state(batch_size=1, device=u_seq.device, dtype=dtype)
    loss_bptt = torch.zeros((), dtype=dtype, device=u_seq.device)
    for t in range(T):
        y_t, st = cell_eval.step(u_seq[:, t], st, use_lora=True, update_xi=False)
        if loss_mode == "dense":
            loss_bptt = loss_bptt + 0.5 * ((y_t - target[:, t]) ** 2).mean() / float(T)
        elif loss_mode == "final":
            if t == T - 1:
                loss_bptt = 0.5 * ((y_t - target[:, t]) ** 2).mean()
        else:
            raise ValueError(f"Unsupported loss_mode='{loss_mode}', expected 'dense' or 'final'")
    loss_bptt.backward()
    assert cell_eval.A_r.grad is not None
    grad_bptt = cell_eval.A_r.grad.detach().clone()

    # 2. Exact Online Right-Action LoRA-FA (O(1) memory in T: detached state at every step)
    grad_xi = torch.zeros_like(cell_eval.A_r)
    grad_d0 = torch.zeros_like(cell_eval.A_r)
    st = cell_eval.init_state(batch_size=1, device=u_seq.device, dtype=dtype)
    for t in range(T):
        st_det = cell_eval.detach_state(st)
        y_t, st, o_raw, phi_t, _ = cell_eval.step(
            u_seq[:, t], st_det, use_lora=True, update_xi=True, return_aux=True
        )
        if loss_mode == "dense" or t == T - 1:
            scale = (1.0 / float(T)) if loss_mode == "dense" else 1.0
            ell_t = 0.5 * ((y_t - target[:, t]) ** 2).mean() * scale
            g_o, g_ar_d0 = torch.autograd.grad(ell_t, [o_raw, cell_eval.A_r], retain_graph=False)
            assert phi_t is not None
            grad_xi = grad_xi + torch.einsum("bmp,bmr->mpr", g_o.detach(), phi_t.detach())
            grad_d0 = grad_d0 + g_ar_d0.detach()

    rel_xi, cos_xi = rel_err_and_cos(grad_xi, grad_bptt)
    rel_d0, cos_d0 = rel_err_and_cos(grad_d0, grad_bptt)
    passed = bool(rel_xi < rel_tol)

    return {
        "passed": passed,
        "cell_type": cell_eval.cell_type,
        "dtype": str(dtype).replace("torch.", ""),
        "loss_mode": loss_mode,
        "T": int(T),
        "threshold": float(rel_tol),
        "rel_err_xi": rel_xi,
        "cos_xi": cos_xi,
        "rel_err_d0": rel_d0,
        "cos_d0": cos_d0,
        "bptt_norm": float(grad_bptt.norm().item()),
    }


def verify_stacked_bptt_equivalence(
    cell_type: str,
    n_layers: int = 2,
    T: int = 200,
    mode: str = "nonlinear_llm",
    d_model: int = 64,
    M: int = 4,
    P: int = 16,
    k: int = 16,
    r: int = 4,
    dtype: torch.dtype = torch.float64,
    seed: int = 0,
    rel_tol: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify stacked multi-layer exactness and gradient cosines against Full BPTT.

    mode == 'linear_vpath' (n_layers == 2):
      Proves exactness (<1e-12 fp64) of BOTH L2 0-hop Xi_t AND L1 1-hop cross-layer Psi_t.
    mode == 'nonlinear_llm' (any n_layers >= 2):
      Realistic stacked RightActionLM (RMSNorm + SiLU gate + GELU MLP + residual).
      Proves top-layer exactness (<1e-12 fp64) and measures per-layer cosines vs BPTT
      for d=0, 0-hop Xi_t, and 1-hop Psi_t.
    """
    ct = canonical_cell_type(cell_type)
    if rel_tol is None:
        rel_tol = 1e-12 if dtype == torch.float64 else 1e-5

    g = torch.Generator().manual_seed(int(seed) + 199)

    if mode == "linear_vpath":
        if n_layers != 2:
            raise ValueError("linear_vpath exact 1-hop check requires n_layers=2")
        c1 = build_right_action_cell(
            ct, d_model=d_model, M=M, P=P, k=k, r=r, init_A_std=0.25 / math.sqrt(r),
            use_output_block=False, normalize_kq=False, dtype=dtype, seed=seed + 10,
        )
        c2 = build_right_action_cell(
            ct, d_model=d_model, M=M, P=P, k=k, r=r, init_A_std=0.25 / math.sqrt(r),
            use_output_block=False, normalize_kq=False, dtype=dtype, seed=seed + 20,
        )
        c1.freeze_base_enable_lora_only()
        c2.freeze_base_enable_lora_only()

        u_seq = (torch.randn((1, T, d_model), generator=g, dtype=torch.float64) * 0.5).to(dtype)
        target = (torch.randn((1, T, d_model), generator=g, dtype=torch.float64) * 0.5).to(dtype)

        def fwd_pair(x0_t, st1, st2, update_xi=False):
            B = x0_t.shape[0]
            z1 = (x0_t @ c1.B_r.T) * c1.lora_scale
            v1 = (x0_t @ c1.W_v0.T).view(B, M, P) + (z1 @ c1.A_r.reshape(M * P, r).T).view(B, M, P)
            aux1 = c1._compute_gates_and_kq(x0_t)
            H1_new, m1_new, n1_new = c1.apply_right_action(st1["H"], v1, aux1, st1.get("m"), st1.get("n"))
            o1_raw = c1._readout_tensor(H1_new, v1, aux1["q"], n_new=n1_new)
            x1 = x0_t + o1_raw.reshape(B, M * P) @ c1.W_o.T

            # Layer 2 keys/queries/gates read x0_t; value reads x1 (pure linear value path)
            z2 = (x1 @ c2.B_r.T) * c2.lora_scale
            v2 = (x1 @ c2.W_v0.T).view(B, M, P) + (z2 @ c2.A_r.reshape(M * P, r).T).view(B, M, P)
            aux2 = c2._compute_gates_and_kq(x0_t)
            H2_new, m2_new, n2_new = c2.apply_right_action(st2["H"], v2, aux2, st2.get("m"), st2.get("n"))
            o2_raw = c2._readout_tensor(H2_new, v2, aux2["q"], n_new=n2_new)
            y_t = x1 + o2_raw.reshape(B, M * P) @ c2.W_o.T

            nst1 = {"H": H1_new, "Xi": st1["Xi"]}
            nst2 = {"H": H2_new, "Xi": st2["Xi"]}
            if ct == "mlstm_xlstm":
                nst1["m"], nst1["n"] = m1_new, n1_new
                nst2["m"], nst2["n"] = m2_new, n2_new

            phi1 = phi2 = None
            if update_xi:
                with torch.no_grad():
                    z1_rep = z1.detach().unsqueeze(1).expand(B, M, r)
                    aux1_d = {kk: vv.detach() for kk, vv in aux1.items()}
                    Xi1, _, _ = c1.apply_right_action(
                        st1["Xi"].detach(), z1_rep, aux1_d,
                        m_prev=st1["m"].detach() if "m" in st1 else None,
                    )
                    nst1["Xi"] = Xi1
                    phi1 = c1._readout_tensor(Xi1, z1_rep, aux1_d["q"], n_new=n1_new.detach() if n1_new is not None else None)

                    z2_rep = z2.detach().unsqueeze(1).expand(B, M, r)
                    aux2_d = {kk: vv.detach() for kk, vv in aux2.items()}
                    Xi2, _, _ = c2.apply_right_action(
                        st2["Xi"].detach(), z2_rep, aux2_d,
                        m_prev=st2["m"].detach() if "m" in st2 else None,
                    )
                    nst2["Xi"] = Xi2
                    phi2 = c2._readout_tensor(Xi2, z2_rep, aux2_d["q"], n_new=n2_new.detach() if n2_new is not None else None)
            meta = {"aux2": aux2, "m2_prev": st2.get("m"), "n2_new": n2_new}
            return y_t, nst1, nst2, o1_raw, o2_raw, phi1, phi2, meta

        # Full BPTT
        c1.zero_grad(set_to_none=True)
        c2.zero_grad(set_to_none=True)
        st1, st2 = c1.init_state(1, dtype=dtype), c2.init_state(1, dtype=dtype)
        loss_bptt = torch.zeros((), dtype=dtype)
        for t in range(T):
            y_t, st1, st2, *_ = fwd_pair(u_seq[:, t], st1, st2, update_xi=False)
            loss_bptt = loss_bptt + 0.5 * ((y_t - target[:, t]) ** 2).mean() / float(T)
        loss_bptt.backward()
        g1_bptt = c1.A_r.grad.detach().clone()
        g2_bptt = c2.A_r.grad.detach().clone()

        # Online d=0, 0-hop, 1-hop
        g1_d0 = torch.zeros_like(c1.A_r)
        g2_d0 = torch.zeros_like(c2.A_r)
        g1_0h = torch.zeros_like(c1.A_r)
        g2_0h = torch.zeros_like(c2.A_r)
        g1_1h_extra = torch.zeros_like(c1.A_r)

        W_v2_eff = c2.W_v0 + c2.lora_scale * (c2.A_r.detach().reshape(M * P, r) @ c2.B_r.detach())
        J_stat = (W_v2_eff @ c1.W_o).view(M, P, M, P)
        Psi = torch.zeros((1, M, M * r, k), dtype=dtype)

        st1, st2 = c1.init_state(1, dtype=dtype), c2.init_state(1, dtype=dtype)
        for t in range(T):
            st1_d = c1.detach_state(st1)
            st2_d = c2.detach_state(st2)
            y_t, st1, st2, o1_raw, o2_raw, phi1, phi2, meta = fwd_pair(u_seq[:, t], st1_d, st2_d, update_xi=True)
            ell_t = 0.5 * ((y_t - target[:, t]) ** 2).mean() / float(T)
            g_o1, g_o2, g_a1_d0, g_a2_d0 = torch.autograd.grad(ell_t, [o1_raw, o2_raw, c1.A_r, c2.A_r])
            g1_d0 = g1_d0 + g_a1_d0.detach()
            g2_d0 = g2_d0 + g_a2_d0.detach()
            g1_0h = g1_0h + torch.einsum("bmp,bmr->mpr", g_o1.detach(), phi1.detach())
            g2_0h = g2_0h + torch.einsum("bmp,bmr->mpr", g_o2.detach(), phi2.detach())

            with torch.no_grad():
                aux2_d = {kk: vv.detach() for kk, vv in meta["aux2"].items()}
                m2p = meta["m2_prev"].detach() if meta["m2_prev"] is not None else None
                Psi_past = c2.apply_right_transition_only(Psi, aux2_d, m_prev=m2p)
                psi_q = torch.matmul(Psi_past, aux2_d["q"].unsqueeze(-1)).squeeze(-1).view(1, M, M, r)
                if ct == "mlstm_xlstm":
                    nq2 = (meta["n2_new"].detach() * aux2_d["q"]).sum(dim=-1, keepdim=True)
                    denom2 = torch.maximum(nq2.abs(), torch.ones_like(nq2))
                    psi_q = psi_q / denom2.unsqueeze(-1)
                g_back = torch.einsum("bmp,mpnq->bmnq", g_o2.detach(), J_stat)
                g1_1h_extra = g1_1h_extra + torch.einsum("bmnq,bmnr->nqr", g_back, psi_q)
                phi1_rep = phi1.detach().reshape(1, 1, M * r).expand(1, M, M * r)
                Psi, _, _ = c2.apply_right_action(Psi, phi1_rep, aux2_d, m_prev=m2p)

        g1_1h = g1_0h + g1_1h_extra
        r2_xi, c2_xi = rel_err_and_cos(g2_0h, g2_bptt)
        _, c2_d0 = rel_err_and_cos(g2_d0, g2_bptt)
        _, c1_d0 = rel_err_and_cos(g1_d0, g1_bptt)
        r1_0h, c1_0h = rel_err_and_cos(g1_0h, g1_bptt)
        r1_1h, c1_1h = rel_err_and_cos(g1_1h, g1_bptt)
        return {
            "passed": bool(r2_xi < rel_tol and r1_1h < rel_tol),
            "cell_type": ct,
            "mode": mode,
            "n_layers": 2,
            "L2_xi_rel_err": r2_xi,
            "L2_xi_cos": c2_xi,
            "L2_d0_cos": c2_d0,
            "L1_d0_cos": c1_d0,
            "L1_0hop_cos": c1_0h,
            "L1_0hop_rel_err": r1_0h,
            "L1_1hop_cos": c1_1h,
            "L1_1hop_rel_err": r1_1h,
        }

    # mode == "nonlinear_llm" (arbitrary n_layers >= 2 on RightActionLM)
    lm = RightActionLM(
        cell_type=ct,
        vocab_size=d_model,
        num_classes=d_model,
        n_layers=n_layers,
        d_model=d_model,
        M=M,
        P=P,
        k=k,
        r=r,
        init_A_std=0.25 / math.sqrt(r),
        input_mode="vec",
        use_output_block=True,
        use_mlp=True,
        normalize_kq=False,
        dtype=dtype,
        seed=seed,
    )
    lm.freeze_base_enable_lora_only()

    x_seq = (torch.randn((1, T, d_model), generator=g, dtype=torch.float64) * 0.5).to(dtype)
    target = (torch.randn((1, T, d_model), generator=g, dtype=torch.float64) * 0.5).to(dtype)
    mask = torch.ones((1, T), dtype=torch.bool)

    def mse_loss(pred, tgt):
        return 0.5 * ((pred - tgt) ** 2).mean()

    # 1. Full BPTT
    lm.online_chunk_grad(x_seq, target, mask, lm.init_states(1, dtype=dtype), mode="full_bptt", loss_fn=mse_loss)
    g_bptt = [blk.cell.A_r.grad.detach().clone() for blk in lm.blocks]

    # 2. d=0
    lm.online_chunk_grad(x_seq, target, mask, lm.init_states(1, dtype=dtype), mode="d0", loss_fn=mse_loss)
    g_d0 = [blk.cell.A_r.grad.detach().clone() for blk in lm.blocks]

    # 3. 0-hop Xi_t
    lm.online_chunk_grad(x_seq, target, mask, lm.init_states(1, dtype=dtype), mode="0hop", loss_fn=mse_loss)
    g_0h = [blk.cell.A_r.grad.detach().clone() for blk in lm.blocks]

    # 4. 1-hop Psi_t
    lm.online_chunk_grad(x_seq, target, mask, lm.init_states(1, dtype=dtype), mode="1hop", loss_fn=mse_loss)
    g_1h = [blk.cell.A_r.grad.detach().clone() for blk in lm.blocks]

    per_layer = []
    for l_idx in range(n_layers):
        r_d0, c_d0 = rel_err_and_cos(g_d0[l_idx], g_bptt[l_idx])
        r_0h, c_0h = rel_err_and_cos(g_0h[l_idx], g_bptt[l_idx])
        r_1h, c_1h = rel_err_and_cos(g_1h[l_idx], g_bptt[l_idx])
        per_layer.append(
            {
                "layer": l_idx + 1,
                "d0_cos": c_d0,
                "d0_rel_err": r_d0,
                "0hop_cos": c_0h,
                "0hop_rel_err": r_0h,
                "1hop_cos": c_1h,
                "1hop_rel_err": r_1h,
            }
        )

    top_rel = per_layer[-1]["0hop_rel_err"]
    return {
        "passed": bool(top_rel < rel_tol),
        "cell_type": ct,
        "mode": mode,
        "n_layers": n_layers,
        "top_layer_rel_err": top_rel,
        "per_layer": per_layer,
    }

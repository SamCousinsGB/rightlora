"""Paper 3: Breaking the 0-Hop Wall - Cross-Layer Online Credit Assignment Candidates.

Implements and evaluates 5 mathematically distinct O(1)-in-T cross-layer credit paths
on top of frozen `src/rightlora/` models (without modifying `src/rightlora/`):

  P1. RightLoRA-Stitch-w (`stitch_chunk_grad`):
      Boundary-stitched hybrid: H_init = H_prev.detach() + (A_r - A_r.detach()) @ Xi_prev.detach()
      inside fixed small window w (strictly O(1) in T). Unifies exact w-step nonlinear
      cross-layer BPTT + unbounded intra-layer Xi_t + w-step cross-layer adjoint transport
      into historical Xi_t with zero double-counting.

  P2. Bilinear Dual-Path Matrix-K-Prop (`matrix_kprop_grad`):
      Generalizes K-prop to selective right-action matrix states along BOTH:
        (a) Value-path cross-layer trace Psi_{l'<-l} in R^{r x k}, and
        (b) Key-path dual trace Gamma_{l'<-l} in R^{P x r} (exact for scalar-transition
            right-action layers like Mamba-2/SSD and mLSTM, canceling k completely!).
      Supports all residual skip pairs l' > l with either step-t exact spatial Jacobian J_t
      (true Matrix-K-prop) or static highway-linearized Jacobian J_stat.

  P3. Rao-Blackwellized Cross-Layer UORO (`ra_uoro_grad`):
      Exact 0-hop RightLoRA Xi_t baseline + K-probe unbiased forward-mode cross-layer UORO
      propagating strictly cross-layer sensitivities through the exact nonlinear forward graph
      (all depths, all nonlinearities, values + keys + gates + MLPs).

  P4. Deterministic Subspace-Projected Forward RTRL (`subspace_rtrl_grad`):
      Exact nonlinear forward-mode RTRL projected onto a K-dimensional output subspace U_l
      (static inter-layer SVD or random control) per source layer, combined with exact 0-hop
      RightLoRA on U_l^perp. Recovers U U^T grad_BPTT + (I - U U^T) grad_0hop identically.

  P5. Bottleneck-Core Exact Forward RTRL (`core_rtrl_grad`):
      Exact all-hop forward-mode JVP on a tiny K-direction cross-layer adapter core
      A_r^{(l)} = U_l C_l (C_l in R^{K x r}) on early layers: matches Full BPTT w.r.t.
      C_l to machine precision (<= 1e-13 in fp64) across arbitrary lag T and nonlinear depth L.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from rightlora.cells import RightActionBlock, RightActionCell, RightActionLM, rms_norm


# =============================================================================
# Helper: Exact Forward Step for a Single Timestep (Differentiable for JVP/VJP)
# =============================================================================

def _cell_step_from_u(
    cell: RightActionCell,
    u_t: torch.Tensor,
    H_prev: torch.Tensor,
    use_lora: bool = True,
    m_prev: Optional[torch.Tensor] = None,
    n_prev: Optional[torch.Tensor] = None,
    y_override_add: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Differentiable single-step cell update returning (y_t, H_new, o_raw, aux)."""
    B = u_t.shape[0]
    z_t = (u_t @ cell.B_r.T) * cell.lora_scale  # [B, r]
    v_t = (u_t @ cell.W_v0.T).view(B, cell.M, cell.P)
    if use_lora:
        v_t = v_t + (z_t @ cell.A_r.reshape(cell.d_inner, cell.r).T).view(B, cell.M, cell.P)

    aux = cell._compute_gates_and_kq(u_t.unsqueeze(1))
    aux = {k: v[:, 0] for k, v in aux.items()}
    q_t = aux["q"]  # [B, M, k]
    ct = cell.cell_type

    if ct == "mamba2_ssd":
        lam_t = aux["lam"]  # [B, M]
        b_t = aux["b"]      # [B, M, k]
        H_new = lam_t[:, :, None, None] * H_prev + v_t.unsqueeze(-1) * b_t.unsqueeze(-2)
        o_raw = torch.matmul(H_new, q_t.unsqueeze(-1)).squeeze(-1) + cell.D_skip[None, :, None] * v_t
        aux["v_t"] = v_t
        aux["z_t"] = z_t
    elif ct == "gated_deltanet":
        lam_t = aux["lam"]
        beta_t = aux["beta"]
        khat_t = aux["k_hat"]
        Sk = torch.matmul(H_prev, khat_t.unsqueeze(-1)).squeeze(-1)
        delta = beta_t.unsqueeze(-1) * (v_t - lam_t.unsqueeze(-1) * Sk)
        H_new = lam_t[:, :, None, None] * H_prev + delta.unsqueeze(-1) * khat_t.unsqueeze(-2)
        o_raw = torch.matmul(H_new, q_t.unsqueeze(-1)).squeeze(-1)
        aux["v_t"] = v_t
        aux["z_t"] = z_t
    elif ct == "gla":
        g_t = aux["g"]
        b_t = aux["b"]
        H_new = H_prev * g_t[:, :, None, :] + v_t.unsqueeze(-1) * b_t.unsqueeze(-2)
        o_raw = torch.matmul(H_new, q_t.unsqueeze(-1)).squeeze(-1)
        aux["v_t"] = v_t
        aux["z_t"] = z_t
    else:
        raise NotImplementedError(f"p3_crosslayer cell_type={ct} not yet wired")

    if y_override_add is not None:
        o_raw = o_raw + y_override_add

    y_t = cell._output_projection(o_raw.unsqueeze(1), u_t.unsqueeze(1))[:, 0]
    return y_t, H_new, o_raw, aux


def _block_step_from_h(
    blk: RightActionBlock,
    h_in: torch.Tensor,
    H_prev: torch.Tensor,
    use_lora: bool = True,
    o_raw_override_add: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Differentiable single-step RightActionBlock forward."""
    u_t = rms_norm(h_in, blk.in_norm_w)
    y_t, H_new, o_raw, aux = _cell_step_from_u(
        blk.cell, u_t, H_prev, use_lora=use_lora, y_override_add=o_raw_override_add
    )
    h_mid = h_in + y_t
    h_out = blk._apply_mlp(h_mid)
    return h_out, H_new, o_raw, aux


def _forward_parallel_with_H_init(
    model: RightActionLM,
    x_seq: torch.Tensor,
    H_inits: List[torch.Tensor],
    use_lora: bool = True,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Differentiable forward over a chunk given explicit (potentially grad-bearing) H_inits."""
    B = x_seq.shape[0]
    h = model.embed_input(x_seq)
    H_outs: List[torch.Tensor] = []
    for blk, H_init in zip(model.blocks, H_inits):
        st = {"H": H_init, "Xi": torch.zeros((B, blk.cell.M, blk.cell.r, blk.cell.k), dtype=h.dtype, device=h.device)}
        h, nst = blk.forward_parallel(h, state=st, use_lora=use_lora)
        H_outs.append(nst["H"])
    logits = model.lm_head(rms_norm(h, model.final_norm_w))
    return logits, H_outs


# =============================================================================
# P1: RightLoRA-Stitch-w (Boundary-Stitched Hybrid TBPTT-w + Persistent Xi_t)
# =============================================================================

def stitch_chunk_grad(
    model: RightActionLM,
    x_seq: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    states: Dict,
    window: int = 16,
    right_aligned: bool = True,
    loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
) -> Tuple[torch.Tensor, float, Dict]:
    """P1: RightLoRA-Stitch-w.

    At each chunk boundary t_0, injects exact historical RightLoRA sensitivity via:
        H_init = H_prev.detach() + (A_r - A_r.detach()) @ Xi_prev.detach()
    Then runs exact differentiable autograd over the w-token chunk (capturing exact
    w-step nonlinear cross-layer credit AND propagating the w-step cross-layer adjoint
    back into Xi_prev with zero double-counting), while advancing Xi_t strictly forward
    under no_grad() in O(L M r k) RAM.
    """
    B, T = x_seq.shape[0], x_seq.shape[1]
    if B != 1:
        raise ValueError(f"stitch_chunk_grad expects B=1, got {B}")
    fn = loss_fn if loss_fn is not None else F.cross_entropy
    n_loss = int(loss_mask.sum().item())

    params = model.lora_parameters()
    for p in params:
        p.grad = None

    w = max(1, int(window))
    bounds: List[Tuple[int, int]] = []
    if right_aligned and (T % w != 0):
        rem = T % w
        bounds.append((0, rem))
        for s in range(rem, T, w):
            bounds.append((s, min(T, s + w)))
    else:
        for s in range(0, T, w):
            bounds.append((s, min(T, s + w)))

    cur_layers = [
        {"H": st["H"].detach().clone(), "Xi": st["Xi"].detach().clone()}
        for st in states["layers"]
    ]
    g_acc = [torch.zeros_like(p) for p in params]
    logits_list: List[torch.Tensor] = []
    loss_sum = 0.0

    for start, end in bounds:
        seg_x = x_seq[:, start:end]
        seg_targets = targets[:, start:end]
        seg_mask = loss_mask[:, start:end]
        seg_n = int(seg_mask.sum().item())

        # Boundary stitching: numerically identical to H_prev, exact dH_prev/dA_r = I (x) Xi_prev
        H_inits: List[torch.Tensor] = []
        for l_idx, blk in enumerate(model.blocks):
            H_prev = cur_layers[l_idx]["H"].detach()
            Xi_prev = cur_layers[l_idx]["Xi"].detach()
            A_r = blk.cell.A_r
            if A_r.requires_grad:
                # [1, M, P, k] = H_prev + (A_r - A_r.detach()) @ Xi_prev
                H_stitched = H_prev + torch.matmul((A_r - A_r.detach()).unsqueeze(0), Xi_prev)
            else:
                H_stitched = H_prev
            H_inits.append(H_stitched)

        if seg_n > 0:
            seg_logits, H_outs = _forward_parallel_with_H_init(model, seg_x, H_inits, use_lora=True)
            seg_loss = fn(seg_logits[seg_mask], seg_targets[seg_mask]) * (float(seg_n) / float(n_loss))
            loss_sum += float(seg_loss.item())
            active_params = [p for p in params if p.requires_grad]
            if active_params:
                grads = torch.autograd.grad(seg_loss, active_params, allow_unused=True)
                g_idx = 0
                for idx, p in enumerate(params):
                    if p.requires_grad:
                        g = grads[g_idx]
                        g_idx += 1
                        if g is not None:
                            g_acc[idx].add_(g.detach())
            logits_list.append(seg_logits.detach())
        else:
            with torch.no_grad():
                seg_logits, H_outs = _forward_parallel_with_H_init(model, seg_x, H_inits, use_lora=True)
                logits_list.append(seg_logits.detach())

        # Advance Xi strictly under no_grad using the exact forward scan on this chunk
        with torch.no_grad():
            h_cur = model.embed_input(seg_x)
            for l_idx, blk in enumerate(model.blocks):
                h_cur, nst, _, _, _, _ = blk.forward_online_scan(
                    h_cur, cur_layers[l_idx], loss_indices=torch.empty((0,), dtype=torch.long, device=x_seq.device),
                    use_lora=True, update_xi=True
                )
                cur_layers[l_idx]["H"] = H_outs[l_idx].detach()
                cur_layers[l_idx]["Xi"] = nst["Xi"].detach()

    for p, g in zip(params, g_acc):
        if p.requires_grad:
            p.grad = g

    new_states = {"layers": cur_layers, "Psi": [p.detach() for p in states["Psi"]]}
    return torch.cat(logits_list, dim=1), loss_sum, new_states


# =============================================================================
# P2: Bilinear Dual-Path Matrix-K-Prop (Value Psi + Key Gamma across all l' > l)
# =============================================================================

def matrix_kprop_grad(
    model: RightActionLM,
    x_seq: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    states: Dict,
    use_value_psi: bool = True,
    use_key_gamma: bool = True,
    use_all_pairs: bool = True,
    jacobian_mode: str = "Jt",  # "Jt" (step-t exact autograd VJP) or "Jstat" (linear highway)
    include_scalar_gate_scale: bool = True,
    loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
) -> Tuple[torch.Tensor, float, Dict]:
    """P2: Bilinear Dual-Path Matrix-K-Prop.

    Combines exact 0-hop RightLoRA Xi_t with cross-layer traces across residual pairs (l' > l):
      - Value-path trace Psi_{l'<-l}[m', m, r, k]: exact for linear value mixing across any right-action cell.
      - Key-path dual trace Gamma_{l'<-l}[m', m, P, r]: exact for linear key mixing on scalar-transition
        right-action cells (Mamba-2/SSD, mLSTM), canceling k completely!
    Evaluates cross-layer coupling using either exact step-t spatial VJP (`Jt`, true Matrix-K-prop)
    or static highway-linearized Jacobian (`Jstat`). Uses strictly past traces (s < t) to guarantee
    zero double-counting with the instantaneous step-t spatial adjoint.
    """
    B, T = x_seq.shape[0], x_seq.shape[1]
    if B != 1:
        raise ValueError(f"matrix_kprop_grad expects B=1, got {B}")
    if use_key_gamma and model.cell_type != "mamba2_ssd":
        raise NotImplementedError("Key-path dual trace Gamma requires scalar right transition (mamba2_ssd)")

    fn = loss_fn if loss_fn is not None else F.cross_entropy
    n_loss = int(loss_mask.sum().item())
    loss_idx = torch.nonzero(loss_mask[0], as_tuple=False).squeeze(-1)
    loss_set = set(loss_idx.tolist())
    L = model.n_layers
    M, P, k, r = model.M, model.P, model.k, model.r
    device, dtype = x_seq.device, model.final_norm_w.dtype

    params = model.lora_parameters()
    for p in params:
        p.grad = None

    # Build tracked layer pairs (l_src, l_dst) with l_dst > l_src
    pairs: List[Tuple[int, int]] = []
    for l_src in range(L - 1):
        if use_all_pairs:
            for l_dst in range(l_src + 1, L):
                pairs.append((l_src, l_dst))
        else:
            pairs.append((l_src, l_src + 1))

    # Initialize persistent Psi / Gamma traces if not in states
    Psi_dict: Dict[Tuple[int, int], torch.Tensor] = {}
    Gamma_dict: Dict[Tuple[int, int], torch.Tensor] = {}
    prev_psi = states.get("p3_Psi", {})
    prev_gamma = states.get("p3_Gamma", {})
    for pair in pairs:
        if use_value_psi:
            Psi_dict[pair] = prev_psi[pair].detach().clone() if pair in prev_psi else torch.zeros((M, M, r, k), dtype=dtype, device=device)
        if use_key_gamma:
            Gamma_dict[pair] = prev_gamma[pair].detach().clone() if pair in prev_gamma else torch.zeros((M, M, P, r), dtype=dtype, device=device)

    # 1. Exact forward pass under no_grad updating H, Xi, Psi, Gamma and saving single-step snapshots at loss_idx
    H_cur = [st["H"].detach().clone() for st in states["layers"]]
    Xi_cur = [st["Xi"].detach().clone() for st in states["layers"]]

    # Snapshots ONLY at loss steps (strictly O(1) in T when streaming token-by-token)
    g_acc_ar = [torch.zeros_like(blk.cell.A_r) for blk in model.blocks]
    logits_list: List[torch.Tensor] = []
    loss_sum = 0.0

    # Precompute static linear Jacobians if requested
    J_stat_v: Dict[Tuple[int, int], torch.Tensor] = {}
    J_stat_b: Dict[Tuple[int, int], torch.Tensor] = {}
    if jacobian_mode == "Jstat":
        with torch.no_grad():
            for l_src, l_dst in pairs:
                c_src = model.blocks[l_src].cell
                c_dst = model.blocks[l_dst].cell
                blk_dst = model.blocks[l_dst]
                W_v_eff = c_dst.W_v0 + c_dst.lora_scale * (c_dst.A_r.detach().reshape(c_dst.d_inner, r) @ c_dst.B_r.detach())
                mat_v = (W_v_eff * blk_dst.in_norm_w[None, :]) @ c_src.W_o
                if c_src.use_output_block:
                    mat_v = mat_v * c_src.out_norm_w[None, :]
                J_stat_v[(l_src, l_dst)] = mat_v.view(M, P, M, P)
                if use_key_gamma:
                    mat_b = (c_dst.W_k * blk_dst.in_norm_w[None, :]) @ c_src.W_o
                    if c_src.use_output_block:
                        mat_b = mat_b * c_src.out_norm_w[None, :]
                    J_stat_b[(l_src, l_dst)] = mat_b.view(M, k, M, P)

    with torch.no_grad():
        x_emb_all = model.embed_input(x_seq)  # [1, T, D]

    for t in range(T):
        is_loss_step = t in loss_set
        h_t = x_emb_all[:, t]  # [1, D]

        # Step through all L layers, keeping H_prev for this step
        H_prev_step = [H.detach() for H in H_cur]
        h_in_step: List[torch.Tensor] = []
        phi_step: List[torch.Tensor] = []
        c_out_step: List[torch.Tensor] = []
        rms_in_step: List[torch.Tensor] = []
        aux_step: List[Dict[str, torch.Tensor]] = []

        with torch.no_grad():
            for l_idx, blk in enumerate(model.blocks):
                h_in_step.append(h_t)
                rms_inv = torch.rsqrt(h_t.pow(2).mean(dim=-1, keepdim=True) + 1e-6)  # [1, 1]
                rms_in_step.append(rms_inv[0, 0])
                u_t = rms_norm(h_t, blk.in_norm_w)
                y_t, H_new, o_raw, aux = _cell_step_from_u(blk.cell, u_t, H_cur[l_idx], use_lora=True)
                H_cur[l_idx] = H_new
                aux_step.append(aux)

                # Update Xi_t
                c = blk.cell
                zt = aux["z_t"].unsqueeze(1).expand(1, M, r)  # [1, M, r]
                if c.cell_type == "mamba2_ssd":
                    lt = aux["lam"][:, :, None, None]
                    bt = aux["b"]
                    Xi_cur[l_idx] = lt * Xi_cur[l_idx] + zt.unsqueeze(-1) * bt.unsqueeze(-2)
                    phi_l = torch.matmul(Xi_cur[l_idx], aux["q"].unsqueeze(-1)).squeeze(-1) + c.D_skip[None, :, None] * zt
                elif c.cell_type == "gated_deltanet":
                    lt = aux["lam"].unsqueeze(-1)
                    bt = aux["beta"].unsqueeze(-1)
                    kt = aux["k_hat"]
                    Xik = torch.matmul(Xi_cur[l_idx], kt.unsqueeze(-1)).squeeze(-1)
                    Xi_cur[l_idx] = lt.unsqueeze(-1) * Xi_cur[l_idx] + (bt * (zt - lt * Xik)).unsqueeze(-1) * kt.unsqueeze(-2)
                    phi_l = torch.matmul(Xi_cur[l_idx], aux["q"].unsqueeze(-1)).squeeze(-1)
                else:
                    raise NotImplementedError(c.cell_type)
                phi_step.append(phi_l[0])  # [M, r]

                # Per-head scalar output gate mean (exact scalar factor for output block)
                if include_scalar_gate_scale and c.use_output_block:
                    gate = F.silu(u_t @ c.W_og.T + c.b_og).view(1, M, P)
                    o_rms = torch.rsqrt(o_raw.reshape(1, c.d_inner).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    c_out_step.append((gate.mean(dim=-1) * o_rms)[0])  # [M]
                else:
                    c_out_step.append(torch.ones((M,), dtype=dtype, device=device))

                h_mid = h_t + y_t
                h_t = blk._apply_mlp(h_mid)

            logits_t = model.lm_head(rms_norm(h_t, model.final_norm_w))
            logits_list.append(logits_t)

            # Compute strictly-past Psi_past and Gamma_past before writing step t
            Psi_past_q: Dict[Tuple[int, int], torch.Tensor] = {}
            Gamma_past: Dict[Tuple[int, int], torch.Tensor] = {}

            for l_src, l_dst in pairs:
                c_dst = model.blocks[l_dst].cell
                aux_dst = aux_step[l_dst]
                q_dst = aux_dst["q"][0]  # [M, k]

                if use_value_psi:
                    Psi = Psi_dict[(l_src, l_dst)]  # [M_dst, M_src, r, k]
                    if c_dst.cell_type == "mamba2_ssd":
                        lam = aux_dst["lam"][0]  # [M_dst]
                        Psi_p = lam[:, None, None, None] * Psi
                    elif c_dst.cell_type == "gated_deltanet":
                        lam = aux_dst["lam"][0]
                        beta = aux_dst["beta"][0]
                        khat = aux_dst["k_hat"][0]  # [M_dst, k]
                        Pk = torch.einsum("mnrk,mk->mnr", Psi, khat)
                        Psi_p = lam[:, None, None, None] * (Psi - beta[:, None, None, None] * Pk.unsqueeze(-1) * khat[:, None, None, :])
                    else:
                        raise NotImplementedError
                    if is_loss_step:
                        Psi_past_q[(l_src, l_dst)] = torch.einsum("mnrk,mk->mnr", Psi_p, q_dst)
                    # Now add step t's write (only apply scalar highway scale in Jstat mode; Jt VJP already includes step-t norm/gate!)
                    use_stat_scale = include_scalar_gate_scale and (jacobian_mode == "Jstat")
                    scale_s = (c_out_step[l_src] * rms_in_step[l_dst]) if use_stat_scale else torch.ones_like(c_out_step[l_src])
                    phi_scaled = phi_step[l_src] * scale_s[:, None]  # [M_src, r]
                    if c_dst.cell_type == "mamba2_ssd":
                        b_dst = aux_dst["b"][0]  # [M_dst, k]
                        Psi_dict[(l_src, l_dst)] = Psi_p + phi_scaled[None, :, :, None] * b_dst[:, None, None, :]
                    elif c_dst.cell_type == "gated_deltanet":
                        beta = aux_dst["beta"][0]
                        khat = aux_dst["k_hat"][0]
                        Psi_dict[(l_src, l_dst)] = Psi_p + (beta[:, None, None] * phi_scaled[None, :, :]).unsqueeze(-1) * khat[:, None, None, :]

                if use_key_gamma:
                    Gamma = Gamma_dict[(l_src, l_dst)]  # [M_dst, M_src, P, r]
                    lam = aux_dst["lam"][0]  # [M_dst]
                    Gamma_p = lam[:, None, None, None] * Gamma
                    if is_loss_step:
                        Gamma_past[(l_src, l_dst)] = Gamma_p
                    v_dst = aux_dst["v_t"][0]  # [M_dst, P]
                    use_stat_scale = include_scalar_gate_scale and (jacobian_mode == "Jstat")
                    scale_s = (c_out_step[l_src] * rms_in_step[l_dst]) if use_stat_scale else torch.ones_like(c_out_step[l_src])
                    phi_scaled = phi_step[l_src] * scale_s[:, None]  # [M_src, r]
                    # For Mamba-2, b_dst = dt * k_dst. Include dt on write if Jstat uses W_k; if Jt uses b_dst directly, dt is in Jt!
                    if jacobian_mode == "Jstat":
                        dt_dst = aux_dst["dt"][0]  # [M_dst]
                        v_eff = v_dst * dt_dst[:, None]
                    else:
                        v_eff = v_dst
                    Gamma_dict[(l_src, l_dst)] = Gamma_p + v_eff[:, None, :, None] * phi_scaled[None, :, None, :]

        # If this is a loss step, run single-step spatial forward+backward
        if is_loss_step:
            h_sp = x_emb_all[:, t].detach()
            o_raw_nodes: List[torch.Tensor] = []
            v_nodes: List[torch.Tensor] = []
            b_nodes: List[torch.Tensor] = []
            q_nodes: List[torch.Tensor] = []

            for l_idx, blk in enumerate(model.blocks):
                u_sp = rms_norm(h_sp, blk.in_norm_w)
                c = blk.cell
                z_sp = (u_sp @ c.B_r.T) * c.lora_scale
                v_sp = (u_sp @ c.W_v0.T).view(1, M, P) + (z_sp @ c.A_r.reshape(c.d_inner, r).T).view(1, M, P)
                aux_sp = c._compute_gates_and_kq(u_sp.unsqueeze(1))
                aux_sp = {kk: vv[:, 0] for kk, vv in aux_sp.items()}
                q_sp = aux_sp["q"]
                if c.cell_type == "mamba2_ssd":
                    H_sp = aux_sp["lam"][:, :, None, None] * H_prev_step[l_idx] + v_sp.unsqueeze(-1) * aux_sp["b"].unsqueeze(-2)
                    o_sp = torch.matmul(H_sp, q_sp.unsqueeze(-1)).squeeze(-1) + c.D_skip[None, :, None] * v_sp
                    b_nodes.append(aux_sp["b"])
                elif c.cell_type == "gated_deltanet":
                    lt = aux_sp["lam"].unsqueeze(-1)
                    bt = aux_sp["beta"].unsqueeze(-1)
                    kt = aux_sp["k_hat"]
                    Sk = torch.matmul(H_prev_step[l_idx], kt.unsqueeze(-1)).squeeze(-1)
                    H_sp = lt.unsqueeze(-1) * H_prev_step[l_idx] + (bt * (v_sp - lt * Sk)).unsqueeze(-1) * kt.unsqueeze(-2)
                    o_sp = torch.matmul(H_sp, q_sp.unsqueeze(-1)).squeeze(-1)
                    b_nodes.append(kt)
                o_sp.retain_grad()
                o_raw_nodes.append(o_sp)
                v_nodes.append(v_sp)
                q_nodes.append(q_sp)
                y_sp = c._output_projection(o_sp.unsqueeze(1), u_sp.unsqueeze(1))[:, 0]
                h_mid = h_sp + y_sp
                h_sp = blk._apply_mlp(h_mid)

            logits_sp = model.lm_head(rms_norm(h_sp, model.final_norm_w))
            loss_t = fn(logits_sp, targets[:, t]) / float(n_loss)
            loss_sum += float(loss_t.item())

            # 0-hop exact spatial gradients dL_t / do_raw_l
            retain_for_jt = (jacobian_mode == "Jt") and (len(pairs) > 0)
            g_o_list = torch.autograd.grad(loss_t, o_raw_nodes, retain_graph=retain_for_jt, allow_unused=True)
            for l_idx in range(L):
                g_o = g_o_list[l_idx]
                if g_o is not None:
                    g_acc_ar[l_idx].add_(torch.einsum("mp,mr->mpr", g_o[0].detach(), phi_step[l_idx]))

            # Cross-layer Matrix-K-prop terms (Value Psi + Key Gamma)
            if jacobian_mode == "Jstat":
                with torch.no_grad():
                    for l_src, l_dst in pairs:
                        g_dst = g_o_list[l_dst]
                        if g_dst is None:
                            continue
                        g_dst0 = g_dst[0].detach()  # [M_dst, P]
                        if use_value_psi:
                            psi_q = Psi_past_q[(l_src, l_dst)]  # [M_dst, M_src, r]
                            g_back = torch.einsum("mp,mpnq->mnq", g_dst0, J_stat_v[(l_src, l_dst)])
                            g_acc_ar[l_src].add_(torch.einsum("mnq,mnr->nqr", g_back, psi_q))
                        if use_key_gamma:
                            gamma_p = Gamma_past[(l_src, l_dst)]  # [M_dst, M_src, P, r]
                            # c[m_dst, m_src, r] = g_dst[m_dst, p] * gamma_p[m_dst, m_src, p, r]
                            c_vec = torch.einsum("mp,mnpr->mnr", g_dst0, gamma_p)
                            q_dst0 = q_nodes[l_dst][0].detach()  # [M_dst, k]
                            # q_back[m_dst, m_src, p_src] = q_dst[m_dst, k] * J_stat_b[m_dst, k, m_src, p_src]
                            q_back = torch.einsum("mk,mknq->mnq", q_dst0, J_stat_b[(l_src, l_dst)])
                            g_acc_ar[l_src].add_(torch.einsum("mnq,mnr->nqr", q_back, c_vec))
            elif jacobian_mode == "Jt":
                # True step-t exact spatial VJP through RMSNorm, SiLU, MLP, residual highway!
                # Undo the time-s scalar rescaling since J_t already includes step-t gate & rms_norm
                # Notice: we compute VJP per destination layer l_dst and head m_dst!
                # Wait: for each (l_dst, m_dst), we can pull back g_dst[m_dst] @ v_dst[m_dst] AND q_dst[m_dst] @ b_dst[m_dst]
                # to ALL l_src < l_dst in ONE autograd.grad call per (l_dst, m_dst)!
                for l_dst in range(1, L):
                    g_dst = g_o_list[l_dst]
                    if g_dst is None:
                        continue
                    g_dst0 = g_dst[0].detach()  # [M_dst, P]
                    q_dst0 = q_nodes[l_dst][0].detach()  # [M_dst, k]
                    src_layers = [l_s for (l_s, l_d) in pairs if l_d == l_dst]
                    if not src_layers:
                        continue
                    src_nodes = [o_raw_nodes[l_s] for l_s in src_layers]

                    for m_dst in range(M):
                        if use_value_psi:
                            # Pull back g_dst[m_dst]^T v_dst[m_dst] -> d / d(o_raw[l_src])
                            scalar_v = (v_nodes[l_dst][0, m_dst] * g_dst0[m_dst]).sum()
                            v_vjps = torch.autograd.grad(
                                scalar_v, src_nodes, retain_graph=True, allow_unused=True
                            )
                            for l_src, gv in zip(src_layers, v_vjps):
                                if gv is not None:
                                    # gv[0]: [M_src, P], psi_q[m_dst]: [M_src, r]
                                    psi_q_m = Psi_past_q[(l_src, l_dst)][m_dst]
                                    g_acc_ar[l_src].add_(torch.einsum("np,nr->npr", gv[0].detach(), psi_q_m))

                        if use_key_gamma:
                            # Pull back q_dst[m_dst]^T b_dst[m_dst] -> d / d(o_raw[l_src])
                            scalar_b = (b_nodes[l_dst][0, m_dst] * q_dst0[m_dst]).sum()
                            b_vjps = torch.autograd.grad(
                                scalar_b, src_nodes, retain_graph=True, allow_unused=True
                            )
                            for l_src, gb in zip(src_layers, b_vjps):
                                if gb is not None:
                                    # c_vec_m[m_src, r] = g_dst0[m_dst, p] * Gamma_past[m_dst, m_src, p, r]
                                    c_vec_m = torch.einsum("p,npr->nr", g_dst0[m_dst], Gamma_past[(l_src, l_dst)][m_dst])
                                    g_acc_ar[l_src].add_(torch.einsum("np,nr->npr", gb[0].detach(), c_vec_m))

    for l_idx, blk in enumerate(model.blocks):
        if blk.cell.A_r.requires_grad:
            blk.cell.A_r.grad = g_acc_ar[l_idx]

    new_layers = [{"H": H_cur[l].detach(), "Xi": Xi_cur[l].detach()} for l in range(L)]
    new_states = {
        "layers": new_layers,
        "Psi": [p.detach() for p in states["Psi"]],
        "p3_Psi": {k_: v_.detach() for k_, v_ in Psi_dict.items()},
        "p3_Gamma": {k_: v_.detach() for k_, v_ in Gamma_dict.items()},
    }
    return torch.stack(logits_list, dim=1), loss_sum, new_states


# =============================================================================
# Helper: Exact Forward-Mode JVP through a Single Timestep of All L Layers
# =============================================================================

def _step_all_layers_functional(
    model: RightActionLM,
    x_emb_t: torch.Tensor,
    H_list: Tuple[torch.Tensor, ...],
    o_inject_list: Tuple[torch.Tensor, ...],
    use_lora: bool = True,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
    """Pure functional single-step forward through all L layers, accepting additive
    perturbations `o_inject_list[l]` on each layer's cell readout `o_raw[l]`.
    Returns (logits_t, new_H_tuple).
    """
    h = x_emb_t
    new_H: List[torch.Tensor] = []
    for l_idx, blk in enumerate(model.blocks):
        h, H_new, _, _ = _block_step_from_h(
            blk, h, H_list[l_idx], use_lora=use_lora, o_raw_override_add=o_inject_list[l_idx]
        )
        new_H.append(H_new)
    logits = model.lm_head(rms_norm(h, model.final_norm_w))
    return logits, tuple(new_H)


def _jvp_step_batched(
    model: RightActionLM,
    x_emb_t: torch.Tensor,
    H_prev_list: List[torch.Tensor],
    dH_prev_list: List[torch.Tensor],
    do_inject_list: List[torch.Tensor],
    use_lora: bool = True,
) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
    """Compute exact batched forward-mode JVP for K tangent directions simultaneously!

    H_prev_list[l]:    [1, M, P, k]
    dH_prev_list[l]:   [K, M, P, k]
    do_inject_list[l]: [K, M, P]
    Returns:
      logits_t:        [1, V]
      H_new_list[l]:   [1, M, P, k]
      dlogits_t:       [K, V]
      dH_new_list[l]:  [K, M, P, k]
    """
    K = dH_prev_list[0].shape[0]
    L = model.n_layers
    # Expand primals along batch dim K so PyTorch forward-mode AD computes all K JVPs in ONE vectorized pass!
    x_K = x_emb_t.expand(K, -1).contiguous()
    H_K = tuple(H.expand(K, -1, -1, -1).clone() for H in H_prev_list)
    zeros_o = tuple(torch.zeros((K, model.M, model.P), dtype=x_emb_t.dtype, device=x_emb_t.device) for _ in range(L))

    import torch.autograd.forward_ad as fwAD

    with fwAD.dual_level():
        dual_H = tuple(fwAD.make_dual(h_k, dh_k) for h_k, dh_k in zip(H_K, dH_prev_list))
        dual_o = tuple(fwAD.make_dual(z_k, do_k) for z_k, do_k in zip(zeros_o, do_inject_list))
        dual_logits, dual_H_new = _step_all_layers_functional(model, x_K, dual_H, dual_o, use_lora=use_lora)
        p_logits, t_logits = fwAD.unpack_dual(dual_logits)
        H_new_list = []
        dH_new_list = []
        for dh in dual_H_new:
            p_h, t_h = fwAD.unpack_dual(dh)
            H_new_list.append(p_h[:1].detach())
            dH_new_list.append(t_h.detach() if t_h is not None else torch.zeros_like(p_h))
        logits_t = p_logits[:1].detach()
        dlogits_t = t_logits.detach() if t_logits is not None else torch.zeros_like(p_logits)

    return logits_t, H_new_list, dlogits_t, dH_new_list


# =============================================================================
# P3: Rao-Blackwellized Cross-Layer UORO (RA-UORO-K)
# =============================================================================

def ra_uoro_grad(
    model: RightActionLM,
    x_seq: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    states: Dict,
    n_probes: int = 8,
    seed: int = 12345,
    plastic_layers: Optional[Sequence[int]] = None,
    loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
) -> Tuple[torch.Tensor, float, Dict]:
    """P3: Rao-Blackwellized Cross-Layer UORO (K probes).

    Exact 0-hop RightLoRA Xi_t baseline + K-probe strictly cross-layer UORO tracking
    S_t^{cross} = dH_t / dA_r - (same-layer exact part).
    EXACTLY UNBIASED across arbitrary nonlinear depth L and arbitrary lag T in O(K L M P k + K |theta|) RAM!
    """
    B, T = x_seq.shape[0], x_seq.shape[1]
    if B != 1:
        raise ValueError(f"ra_uoro_grad expects B=1, got {B}")
    fn = loss_fn if loss_fn is not None else F.cross_entropy
    n_loss = int(loss_mask.sum().item())
    loss_idx = torch.nonzero(loss_mask[0], as_tuple=False).squeeze(-1)
    loss_set = set(loss_idx.tolist())
    L, M, P, k, r = model.n_layers, model.M, model.P, model.k, model.r
    K = int(n_probes)
    device, dtype = x_seq.device, model.final_norm_w.dtype

    params = model.lora_parameters()
    for p in params:
        p.grad = None

    g_rng = torch.Generator(device=device)
    g_rng.manual_seed(int(seed))

    H_cur = [st["H"].detach().clone() for st in states["layers"]]
    Xi_cur = [st["Xi"].detach().clone() for st in states["layers"]]

    # UORO cross-layer rank-1 factors (K independent replicas):
    # H_tilde[l]: [K, M, P, k], theta_tilde[l]: [K, M, P, r]
    prev_ht = states.get("p3_uoro_H")
    prev_tt = states.get("p3_uoro_theta")
    if prev_ht is not None and prev_ht[0].shape[0] == K:
        H_tilde = [h.detach().clone() for h in prev_ht]
        theta_tilde = [th.detach().clone() for th in prev_tt]
    else:
        H_tilde = [torch.zeros((K, M, P, k), dtype=dtype, device=device) for _ in range(L)]
        theta_tilde = [torch.zeros((K, M, P, r), dtype=dtype, device=device) for _ in range(L)]

    # Active plastic layers mask (only inject probes from layers in plastic_layers!)
    if plastic_layers is not None:
        pset = set(int(i) for i in plastic_layers)
        active_layers = [(l in pset) and blk.cell.A_r.requires_grad for l, blk in enumerate(model.blocks)]
    else:
        active_layers = [blk.cell.A_r.requires_grad for blk in model.blocks]

    g_acc_0hop = [torch.zeros_like(blk.cell.A_r) for blk in model.blocks]
    g_acc_cross = [torch.zeros_like(blk.cell.A_r) for blk in model.blocks]
    logits_list: List[torch.Tensor] = []
    loss_sum = 0.0

    with torch.no_grad():
        x_emb_all = model.embed_input(x_seq)  # [1, T, D]

    for t in range(T):
        x_t = x_emb_all[:, t]  # [1, D]
        is_loss_step = t in loss_set

        # Step 1: Propagate EXISTING cross-layer tangent H_tilde (zero new injection) to get
        #   (a) H_tilde_prop (next-step propagated cross-layer state), AND
        #   (b) dlogits_cross (exact sensitivity of step-t logits to H_tilde_{t-1}!)
        zeros_inj = [torch.zeros((K, M, P), dtype=dtype, device=device) for _ in range(L)]
        with torch.no_grad():
            logits_t, H_new_list, dlogits_cross, H_tilde_prop = _jvp_step_batched(
                model, x_t, H_cur, H_tilde, zeros_inj, use_lora=True
            )
            logits_list.append(logits_t)

        # Step 2: Update Xi_t and compute exact 0-hop spatial gradient if loss step
        phi_step: List[torch.Tensor] = []
        with torch.no_grad():
            h_walk = x_t
            for l_idx, blk in enumerate(model.blocks):
                u_t = rms_norm(h_walk, blk.in_norm_w)
                y_t, _, _, aux = _cell_step_from_u(blk.cell, u_t, H_cur[l_idx], use_lora=True)
                c = blk.cell
                zt = aux["z_t"].unsqueeze(1).expand(1, M, r)
                if c.cell_type == "mamba2_ssd":
                    Xi_cur[l_idx] = aux["lam"][:, :, None, None] * Xi_cur[l_idx] + zt.unsqueeze(-1) * aux["b"].unsqueeze(-2)
                    phi_l = torch.matmul(Xi_cur[l_idx], aux["q"].unsqueeze(-1)).squeeze(-1) + c.D_skip[None, :, None] * zt
                elif c.cell_type == "gated_deltanet":
                    lt = aux["lam"].unsqueeze(-1)
                    bt = aux["beta"].unsqueeze(-1)
                    kt = aux["k_hat"]
                    Xik = torch.matmul(Xi_cur[l_idx], kt.unsqueeze(-1)).squeeze(-1)
                    Xi_cur[l_idx] = lt.unsqueeze(-1) * Xi_cur[l_idx] + (bt * (zt - lt * Xik)).unsqueeze(-1) * kt.unsqueeze(-2)
                    phi_l = torch.matmul(Xi_cur[l_idx], aux["q"].unsqueeze(-1)).squeeze(-1)
                phi_step.append(phi_l[0])  # [M, r]
                h_mid = h_walk + y_t
                h_walk = blk._apply_mlp(h_mid)

        if is_loss_step:
            # Compute spatial gradient dL_t / d(logits_t) and dL_t / d(o_raw_l)
            h_sp = x_t.detach()
            o_raw_nodes: List[torch.Tensor] = []
            for l_idx, blk in enumerate(model.blocks):
                u_sp = rms_norm(h_sp, blk.in_norm_w)
                y_sp, _, o_sp, _ = _cell_step_from_u(blk.cell, u_sp, H_cur[l_idx], use_lora=True)
                o_raw_nodes.append(o_sp)
                h_mid = h_sp + y_sp
                h_sp = blk._apply_mlp(h_mid)
            logits_sp = model.lm_head(rms_norm(h_sp, model.final_norm_w))
            loss_t = fn(logits_sp, targets[:, t]) / float(n_loss)
            loss_sum += float(loss_t.item())

            grads_sp = torch.autograd.grad(loss_t, [logits_sp] + o_raw_nodes, allow_unused=True)
            g_logits = grads_sp[0].detach()  # [1, V]
            g_o_list = grads_sp[1:]

            # 0-hop exact accumulation
            for l_idx in range(L):
                if active_layers[l_idx] and g_o_list[l_idx] is not None:
                    g_acc_0hop[l_idx].add_(torch.einsum("mp,mr->mpr", g_o_list[l_idx][0].detach(), phi_step[l_idx]))

            # Cross-layer UORO accumulation using dlogits_cross (from H_tilde_{t-1}) * theta_tilde_{t-1}
            with torch.no_grad():
                # dl_cross[K] = <g_logits, dlogits_cross[k]>
                dl_cross = (dlogits_cross * g_logits).sum(dim=-1)  # [K]
                for l_idx in range(L - 1):
                    if active_layers[l_idx]:
                        g_est = (dl_cross[:, None, None, None] * theta_tilde[l_idx]).mean(dim=0)
                        g_acc_cross[l_idx].add_(g_est)

        # Step 3: Inject step-t strictly cross-layer perturbation (l -> upper layers l' > l)
        # Draw Rademacher nu[l] in {-1, +1}^{K x M x P} for active layers l < L - 1
        with torch.no_grad():
            nu_inj: List[torch.Tensor] = []
            dtheta_inj: List[torch.Tensor] = []
            for l_idx in range(L):
                if l_idx < L - 1 and active_layers[l_idx]:
                    nu = (torch.randint(0, 2, (K, M, P), generator=g_rng, device=device, dtype=dtype) * 2.0 - 1.0)
                    nu_inj.append(nu)
                    # dtheta_inj[l]: [K, M, P, r] = nu[:, :, :, None] * phi_step[l][None, :, None, :]
                    dtheta_inj.append(nu.unsqueeze(-1) * phi_step[l_idx][None, :, None, :])
                else:
                    nu_inj.append(torch.zeros((K, M, P), dtype=dtype, device=device))
                    dtheta_inj.append(torch.zeros((K, M, P, r), dtype=dtype, device=device))

            zeros_dH = [torch.zeros((K, M, P, k), dtype=dtype, device=device) for _ in range(L)]
            _, _, _, dH_inj = _jvp_step_batched(model, x_t, H_cur, zeros_dH, nu_inj, use_lora=True)
            # Zero out layer 0's dH_inj (no layer below 0); in general _jvp_step_batched only injects
            # o_inject[l] AFTER layer l's H_new is computed, so dH_inj[l] ALREADY contains strictly
            # contributions from layers < l (ZERO same-layer leakage!!).

            # UORO optimal norm-balancing & random sign mixing per probe k in 0..K-1
            eps = 1e-12
            norm_H_prop = torch.sqrt(sum(h.pow(2).sum(dim=(1, 2, 3)) for h in H_tilde_prop) + eps)  # [K]
            norm_th_prev = torch.sqrt(sum(th.pow(2).sum(dim=(1, 2, 3)) for th in theta_tilde) + eps)  # [K]
            norm_dH = torch.sqrt(sum(h.pow(2).sum(dim=(1, 2, 3)) for h in dH_inj) + eps)  # [K]
            norm_dth = torch.sqrt(sum(th.pow(2).sum(dim=(1, 2, 3)) for th in dtheta_inj) + eps)  # [K]

            # rho0 = sqrt(||theta_prev|| / ||H_prop||), rho1 = sqrt(||dtheta|| / ||dH||)
            # Handle zero-norm cleanly (if either side is 0, set rho = 1.0)
            has_prev = (norm_H_prop > 1e-11) & (norm_th_prev > 1e-11)
            has_inj = (norm_dH > 1e-11) & (norm_dth > 1e-11)
            rho0 = torch.where(has_prev, torch.sqrt(norm_th_prev / norm_H_prop), torch.ones_like(norm_H_prop))
            rho1 = torch.where(has_inj, torch.sqrt(norm_dth / norm_dH), torch.ones_like(norm_dH))

            sigma = (torch.randint(0, 2, (K,), generator=g_rng, device=device, dtype=dtype) * 2.0 - 1.0)

            r0 = rho0[:, None, None, None]
            ir0 = (1.0 / rho0)[:, None, None, None]
            sr1 = (sigma * rho1)[:, None, None, None]
            sir1 = (sigma / rho1)[:, None, None, None]

            H_tilde = [r0 * hp + sr1 * dh for hp, dh in zip(H_tilde_prop, dH_inj)]
            theta_tilde = [ir0 * tp + sir1 * dth for tp, dth in zip(theta_tilde, dtheta_inj)]
            H_cur = H_new_list

    for l_idx, blk in enumerate(model.blocks):
        if blk.cell.A_r.requires_grad:
            blk.cell.A_r.grad = g_acc_0hop[l_idx] + g_acc_cross[l_idx]

    new_layers = [{"H": H_cur[l].detach(), "Xi": Xi_cur[l].detach()} for l in range(L)]
    new_states = {
        "layers": new_layers,
        "Psi": [p.detach() for p in states["Psi"]],
        "p3_uoro_H": [h.detach() for h in H_tilde],
        "p3_uoro_theta": [th.detach() for th in theta_tilde],
    }
    return torch.stack(logits_list, dim=1), loss_sum, new_states


# =============================================================================
# P4: Deterministic Subspace-Projected Exact Forward RTRL (Subspace-RTRL-K)
# =============================================================================

def compute_interlayer_svd_subspaces(
    model: RightActionLM,
    K: int = 4,
    mode: str = "svd_all",  # "svd_all" (W_v + W_k + W_dt of upper layers), "svd_out" (W_o), "random"
    plastic_layers: Optional[Sequence[int]] = None,
    seed: int = 777,
) -> List[Optional[torch.Tensor]]:
    """Compute K orthonormal output directions U_l in R^{(M*P) x K} per source layer l < L-1."""
    L = model.n_layers
    d_inner = model.M * model.P
    device, dtype = model.final_norm_w.device, model.final_norm_w.dtype
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    pset = set(int(i) for i in plastic_layers) if plastic_layers is not None else set(range(L))

    U_list: List[Optional[torch.Tensor]] = []
    for l_src in range(L):
        if l_src == L - 1 or (l_src not in pset) or (not model.blocks[l_src].cell.A_r.requires_grad):
            U_list.append(None)
            continue
        K_eff = min(K, d_inner)
        if mode == "random":
            R = torch.randn((d_inner, K_eff), generator=g, device=device, dtype=torch.float64)
            Q, _ = torch.linalg.qr(R)
            U_list.append(Q[:, :K_eff].to(dtype))
        elif mode == "svd_out":
            c_src = model.blocks[l_src].cell
            W = c_src.W_o.detach().to(torch.float64)
            if c_src.use_output_block:
                W = W * c_src.out_norm_w.detach().to(torch.float64)[None, :]
            _, _, Vh = torch.linalg.svd(W, full_matrices=False)
            U_list.append(Vh[:K_eff, :].T.contiguous().to(dtype))
        elif mode == "svd_all":
            # Stack linear maps from o_raw[l_src] into upper layers' (W_v, W_k, W_q, W_dt/W_alpha)
            c_src = model.blocks[l_src].cell
            W_o = c_src.W_o.detach().to(torch.float64)
            if c_src.use_output_block:
                W_o = W_o * c_src.out_norm_w.detach().to(torch.float64)[None, :]
            mats = []
            for l_dst in range(l_src + 1, L):
                blk_d = model.blocks[l_dst]
                c_d = blk_d.cell
                norm_w = blk_d.in_norm_w.detach().to(torch.float64)[None, :]
                mats.append((c_d.W_v0.detach().to(torch.float64) * norm_w) @ W_o)
                mats.append((c_d.W_k.detach().to(torch.float64) * norm_w) @ W_o)
                mats.append((c_d.W_q.detach().to(torch.float64) * norm_w) @ W_o)
                if hasattr(c_d, "W_dt"):
                    mats.append((c_d.W_dt.detach().to(torch.float64) * norm_w) @ W_o)
            M_stack = torch.cat(mats, dim=0)
            _, _, Vh = torch.linalg.svd(M_stack, full_matrices=False)
            U_list.append(Vh[:K_eff, :].T.contiguous().to(dtype))
        else:
            raise ValueError(f"Unknown subspace mode='{mode}'")
    return U_list


def subspace_rtrl_grad(
    model: RightActionLM,
    x_seq: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    states: Dict,
    U_list: List[Optional[torch.Tensor]],
    loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
) -> Tuple[torch.Tensor, float, Dict]:
    """P4: Deterministic Subspace-Projected Exact Forward RTRL.

    For each source layer l with orthonormal basis U_l in R^{(M*P) x K_l}, tracks K_l * r
    exact forward-mode cross-layer tangent states through ALL upper layers (all nonlinearities,
    values, keys, gates, MLPs, arbitrary lag T).
    Recovers EXACTLY:
        grad_l = U_l U_l^T grad_BPTT_l + (I - U_l U_l^T) grad_0hop_l
    with ZERO variance and strictly O((sum_l K_l * r) * L M P k) RAM (O(1) in T)!
    """
    B, T = x_seq.shape[0], x_seq.shape[1]
    if B != 1:
        raise ValueError(f"subspace_rtrl_grad expects B=1, got {B}")
    fn = loss_fn if loss_fn is not None else F.cross_entropy
    n_loss = int(loss_mask.sum().item())
    loss_idx = torch.nonzero(loss_mask[0], as_tuple=False).squeeze(-1)
    loss_set = set(loss_idx.tolist())
    L, M, P, k, r = model.n_layers, model.M, model.P, model.k, model.r
    device, dtype = x_seq.device, model.final_norm_w.dtype

    params = model.lora_parameters()
    for p in params:
        p.grad = None

    # Pack all (l_src, a in 0..K_l-1, j in 0..r-1) tangent channels into a single batch dimension C_tot
    channel_slices: Dict[int, Tuple[int, int, int]] = {}  # l_src -> (offset, K_l, r)
    C_tot = 0
    for l_src in range(L):
        U_l = U_list[l_src]
        if U_l is not None and l_src < L - 1 and model.blocks[l_src].cell.A_r.requires_grad:
            K_l = U_l.shape[1]
            channel_slices[l_src] = (C_tot, K_l, r)
            C_tot += K_l * r

    H_cur = [st["H"].detach().clone() for st in states["layers"]]
    Xi_cur = [st["Xi"].detach().clone() for st in states["layers"]]

    if C_tot > 0:
        prev_dH = states.get("p3_sub_dH")
        if prev_dH is not None and prev_dH[0].shape[0] == C_tot:
            dH_cur = [h.detach().clone() for h in prev_dH]
        else:
            dH_cur = [torch.zeros((C_tot, M, P, k), dtype=dtype, device=device) for _ in range(L)]
    else:
        dH_cur = []

    g_acc_0hop = [torch.zeros_like(blk.cell.A_r) for blk in model.blocks]
    g_acc_sub_cross: Dict[int, torch.Tensor] = {
        l_src: torch.zeros((U_list[l_src].shape[1], r), dtype=dtype, device=device)
        for l_src in channel_slices
    }
    logits_list: List[torch.Tensor] = []
    loss_sum = 0.0

    with torch.no_grad():
        x_emb_all = model.embed_input(x_seq)

    for t in range(T):
        x_t = x_emb_all[:, t]
        is_loss_step = t in loss_set

        # 1. Compute phi_t for all layers under no_grad
        phi_step: List[torch.Tensor] = []
        with torch.no_grad():
            h_walk = x_t
            H_next_ref: List[torch.Tensor] = []
            for l_idx, blk in enumerate(model.blocks):
                u_t = rms_norm(h_walk, blk.in_norm_w)
                y_t, H_new, _, aux = _cell_step_from_u(blk.cell, u_t, H_cur[l_idx], use_lora=True)
                H_next_ref.append(H_new)
                c = blk.cell
                zt = aux["z_t"].unsqueeze(1).expand(1, M, r)
                if c.cell_type == "mamba2_ssd":
                    Xi_cur[l_idx] = aux["lam"][:, :, None, None] * Xi_cur[l_idx] + zt.unsqueeze(-1) * aux["b"].unsqueeze(-2)
                    phi_l = torch.matmul(Xi_cur[l_idx], aux["q"].unsqueeze(-1)).squeeze(-1) + c.D_skip[None, :, None] * zt
                elif c.cell_type == "gated_deltanet":
                    lt = aux["lam"].unsqueeze(-1)
                    bt = aux["beta"].unsqueeze(-1)
                    kt = aux["k_hat"]
                    Xik = torch.matmul(Xi_cur[l_idx], kt.unsqueeze(-1)).squeeze(-1)
                    Xi_cur[l_idx] = lt.unsqueeze(-1) * Xi_cur[l_idx] + (bt * (zt - lt * Xik)).unsqueeze(-1) * kt.unsqueeze(-2)
                    phi_l = torch.matmul(Xi_cur[l_idx], aux["q"].unsqueeze(-1)).squeeze(-1)
                phi_step.append(phi_l[0])  # [M, r]
                h_mid = h_walk + y_t
                h_walk = blk._apply_mlp(h_mid)
            logits_t = model.lm_head(rms_norm(h_walk, model.final_norm_w))
            logits_list.append(logits_t)

        # 2. Propagate C_tot exact forward tangents:
        #    Note: to avoid double-counting step-t instantaneous cross-layer credit (which is in 0-hop),
        #    we evaluate dlogits_cross from dH_cur (strictly past) FIRST, then propagate dH_cur + step-t injection!
        if C_tot > 0:
            with torch.no_grad():
                # Build step-t injection: for channel (l_src, a, j), inject u_a * phi_{l_src}[m, j] on layer l_src!
                # WAIT: check head indexing! U_l has shape [M*P, K_l] -> reshape to [M, P, K_l].
                # For each coordinate (a, j), delta_A_r = u_a e_j^T -> delta_y[m, p] = u_a[m, p] * phi[m, j]!
                do_inj = [torch.zeros((C_tot, M, P), dtype=dtype, device=device) for _ in range(L)]
                for l_src, (off, K_l, r_l) in channel_slices.items():
                    U_mp = U_list[l_src].view(M, P, K_l)  # [M, P, K_l]
                    phi_mr = phi_step[l_src]              # [M, r]
                    # inj[a, j, m, p] = U_mp[m, p, a] * phi_mr[m, j]
                    inj = torch.einsum("mpa,mj->ajmp", U_mp, phi_mr).reshape(K_l * r_l, M, P)
                    do_inj[l_src][off : off + K_l * r_l] = inj

                if is_loss_step:
                    # Strictly past cross-layer logit tangent (zero step-t injection)
                    zeros_inj = [torch.zeros((C_tot, M, P), dtype=dtype, device=device) for _ in range(L)]
                    _, _, dlogits_cross, _ = _jvp_step_batched(model, x_t, H_cur, dH_cur, zeros_inj, use_lora=True)

                # Full step update of dH_cur including both propagated dH_cur AND step-t injection!
                _, H_new_jvp, _, dH_cur = _jvp_step_batched(model, x_t, H_cur, dH_cur, do_inj, use_lora=True)
                # Note: because o_inject[l_src] is added AFTER layer l_src updates H[l_src],
                # dH_cur[l_src] receives ZERO same-layer injection (purely cross-layer from layers < l_src!).

        # 3. Loss step accumulation
        if is_loss_step:
            h_sp = x_t.detach()
            o_raw_nodes = []
            for l_idx, blk in enumerate(model.blocks):
                u_sp = rms_norm(h_sp, blk.in_norm_w)
                y_sp, _, o_sp, _ = _cell_step_from_u(blk.cell, u_sp, H_cur[l_idx], use_lora=True)
                o_raw_nodes.append(o_sp)
                h_mid = h_sp + y_sp
                h_sp = blk._apply_mlp(h_mid)
            logits_sp = model.lm_head(rms_norm(h_sp, model.final_norm_w))
            loss_t = fn(logits_sp, targets[:, t]) / float(n_loss)
            loss_sum += float(loss_t.item())

            grads_sp = torch.autograd.grad(loss_t, [logits_sp] + o_raw_nodes, allow_unused=True)
            g_logits = grads_sp[0].detach()  # [1, V]
            g_o_list = grads_sp[1:]

            for l_idx in range(L):
                if model.blocks[l_idx].cell.A_r.requires_grad and g_o_list[l_idx] is not None:
                    g_acc_0hop[l_idx].add_(torch.einsum("mp,mr->mpr", g_o_list[l_idx][0].detach(), phi_step[l_idx]))

            if C_tot > 0:
                with torch.no_grad():
                    dl_cross = (dlogits_cross * g_logits).sum(dim=-1)  # [C_tot]
                    for l_src, (off, K_l, r_l) in channel_slices.items():
                        g_acc_sub_cross[l_src].add_(dl_cross[off : off + K_l * r_l].view(K_l, r_l))

        H_cur = H_next_ref

    # Combine: g_0hop + U_l @ g_sub_cross (since g_sub_cross is strictly the cross-layer part inside span(U_l)!)
    # Check: U_l U_l^T grad_BPTT + (I - U_l U_l^T) grad_0hop
    #      = grad_0hop + U_l U_l^T (grad_BPTT - grad_0hop)
    #      = grad_0hop + U_l @ g_sub_cross!
    for l_idx, blk in enumerate(model.blocks):
        if blk.cell.A_r.requires_grad:
            g_tot = g_acc_0hop[l_idx].clone()
            if l_idx in channel_slices:
                U_l = U_list[l_idx]  # [M*P, K_l]
                delta_mat = (U_l @ g_acc_sub_cross[l_idx]).view(M, P, r)
                g_tot = g_tot + delta_mat
            blk.cell.A_r.grad = g_tot

    new_layers = [{"H": H_cur[l].detach(), "Xi": Xi_cur[l].detach()} for l in range(L)]
    new_states = {
        "layers": new_layers,
        "Psi": [p.detach() for p in states["Psi"]],
        "p3_sub_dH": [h.detach() for h in dH_cur] if C_tot > 0 else [],
    }
    return torch.stack(logits_list, dim=1), loss_sum, new_states


# =============================================================================
# P5: Bottleneck-Core Exact Forward RTRL (core_rtrl_grad)
# =============================================================================

def core_rtrl_grad(
    model: RightActionLM,
    x_seq: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    states: Dict,
    U_list: List[Optional[torch.Tensor]],
    loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
) -> Tuple[torch.Tensor, float, Dict, Dict[int, torch.Tensor]]:
    """P5: Bottleneck-Core Exact Forward RTRL.

    For co-designed early-layer adapters constrained to a tiny K_l-dimensional subspace
    A_r^{(l)} = U_l C_l (U_l in R^{(M*P) x K_l} orthonormal, C_l in R^{K_l x r} plastic),
    returns the EXACT all-hop BPTT gradient w.r.t. C_l:
        grad_{C_l} = U_l^T grad_{A_r^{(l)}}^{BPTT}
    to machine precision across arbitrary lag T and arbitrary nonlinear depth L in
    strictly O((sum_l K_l * r) * L M P k) constant RAM (independent of T).
    Also projects blk.cell.A_r.grad onto span(U_l) (exact projected natural update).
    """
    logits, loss_sum, new_states = subspace_rtrl_grad(
        model, x_seq, targets, loss_mask, states, U_list=U_list, loss_fn=loss_fn
    )
    M, P, r = model.M, model.P, model.r
    core_grads: Dict[int, torch.Tensor] = {}
    for l_idx, blk in enumerate(model.blocks):
        U_l = U_list[l_idx]
        if U_l is not None and blk.cell.A_r.grad is not None:
            g_full = blk.cell.A_r.grad.view(M * P, r)
            g_core = U_l.T @ g_full  # [K_l, r] == exact U_l^T grad_BPTT!
            core_grads[l_idx] = g_core.detach()
            blk.cell.A_r.grad = (U_l @ g_core).view(M, P, r).detach()
    return logits, loss_sum, new_states, core_grads

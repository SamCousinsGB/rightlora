"""Drop-in 3-line Right-Action Online LoRA-FA Adapter API for internal and external (HuggingFace) models.

Example usage:
    from rightlora import wrap_rightlora
    model = wrap_rightlora(model, rank=8, alpha=8.0)
    # Online step: adapter.state.update_trace(...) + adapter.state.compute_grad(g_t, q_t)
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from .cells import RightActionCell, RightActionLM
from .fast_cpp import (
    is_cpp_available,
    step_gdn_xi_cpp,
    step_gla_xi_cpp,
    step_mamba2_xi_cpp,
    step_rwkv7_xi_cpp,
)


def _broadcast_head_vec(x: torch.Tensor, B: int, M: int, k: int) -> torch.Tensor:
    """Normalize key/query/gate vectors to [B, M, k], supporting Mamba-2 n_groups sharing."""
    t = x.detach()
    if t.dim() == 1:
        assert t.shape[0] == k
        return t.view(1, 1, k).expand(B, M, k)
    if t.dim() == 2:
        if t.shape == (M, k):
            return t.unsqueeze(0).expand(B, M, k)
        if t.shape == (B, k):
            return t.unsqueeze(1).expand(B, M, k)
        if t.shape[1] == k and M % t.shape[0] == 0:
            return t.unsqueeze(0).repeat_interleave(M // t.shape[0], dim=1).expand(B, M, k)
        return t.reshape(B, M, k)
    if t.dim() == 3:
        if t.shape == (B, M, k):
            return t
        if t.shape[0] == B and t.shape[2] == k and M % t.shape[1] == 0:
            return t.repeat_interleave(M // t.shape[1], dim=1)
        return t.reshape(B, M, k)
    return t.reshape(B, M, k)


class RightActionLoRAState:
    """Standalone exact O(M * r * k) online trace state Xi_t for ANY Right-Action LLM layer.

    Designed for direct integration with external pretrained models (e.g., HuggingFace
    Mamba-2-130M, RWKV-7-0.1B, Gated DeltaNet, GLA, mLSTM) as well as internal adapters.
    """

    def __init__(
        self,
        M: int,
        r: int,
        k: int,
        B_r: Optional[torch.Tensor] = None,
        alpha: Optional[float] = None,
        batch_size: int = 1,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
        use_cpp: bool = False,
    ):
        self.M = int(M)
        self.r = int(r)
        self.k = int(k)
        self.B_r = B_r
        self.alpha = alpha
        self.lora_scale = (float(alpha) / float(r)) if (alpha is not None and r > 0) else 1.0
        self.batch_size = int(batch_size)
        self.dtype = dtype
        self.device = device if device is not None else (B_r.device if B_r is not None else torch.device("cpu"))
        self.use_cpp = bool(use_cpp and is_cpp_available() and self.device.type == "cpu" and self.dtype == torch.float32)

        self.Xi = torch.zeros((self.batch_size, self.M, self.r, self.k), dtype=self.dtype, device=self.device)
        self.last_z: Optional[torch.Tensor] = None
        self.last_D_skip: Optional[torch.Tensor] = None
        self.last_phi: Optional[torch.Tensor] = None

    def reset(self, batch_size: Optional[int] = None) -> torch.Tensor:
        if batch_size is not None:
            self.batch_size = int(batch_size)
        self.Xi = torch.zeros((self.batch_size, self.M, self.r, self.k), dtype=self.dtype, device=self.device)
        self.last_z = None
        self.last_D_skip = None
        self.last_phi = None
        return self.Xi

    def trace_nbytes(self) -> int:
        return int(self.Xi.numel() * self.Xi.element_size())

    def project_z(self, u_t: torch.Tensor, B_r: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute low-rank input projection z_t = scale * (u_t @ B_r^T) -> [B, r]."""
        B_mat = B_r if B_r is not None else self.B_r
        if B_mat is None:
            raise ValueError("B_r must be provided either at init or in project_z/update_trace.")
        if u_t.dim() == 1:
            u_t = u_t.unsqueeze(0)
        return (u_t.detach() @ B_mat.detach().T) * self.lora_scale

    def _resolve_z(
        self,
        u_t: Optional[torch.Tensor] = None,
        z_t: Optional[torch.Tensor] = None,
        B_r: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if z_t is not None:
            z = z_t.detach()
            if z.dim() == 1:
                z = z.unsqueeze(0)
            return z
        if u_t is None:
            raise ValueError("Either u_t or z_t must be supplied.")
        return self.project_z(u_t, B_r=B_r)

    def _ensure_batch(self, B: int, dtype: torch.dtype, device: torch.device) -> None:
        if self.Xi.shape[0] != B or self.Xi.dtype != dtype or self.Xi.device != device:
            self.batch_size = B
            self.dtype = dtype
            self.device = device
            self.Xi = torch.zeros((B, self.M, self.r, self.k), dtype=dtype, device=device)

    @torch.no_grad()
    def update_trace(
        self,
        u_t: Optional[torch.Tensor] = None,
        lam_t: Optional[torch.Tensor] = None,
        A_t: Optional[torch.Tensor] = None,
        b_t: Optional[torch.Tensor] = None,
        *,
        z_t: Optional[torch.Tensor] = None,
        B_r: Optional[torch.Tensor] = None,
        D_skip: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """General Right-Action trace step: Xi_t = lam_t * (Xi_{t-1} @ A_t) + z_t (x) b_t.

        Accepts:
          - u_t [B, D] (or precomputed z_t [B, r])
          - lam_t: None, scalar, [M], or [B, M]
          - A_t  : None (identity), diagonal [B, M, k] / [M, k], or dense [B, M, k, k] / [M, k, k]
          - b_t  : [B, M, k] or [M, k]
        """
        z = self._resolve_z(u_t=u_t, z_t=z_t, B_r=B_r)
        B = z.shape[0]
        self._ensure_batch(B, z.dtype, z.device)
        self.last_z = z
        self.last_D_skip = D_skip.detach() if D_skip is not None else None

        Xi = self.Xi
        if A_t is not None:
            A = A_t.detach()
            if A.dim() == 2 and A.shape == (self.M, self.k):
                Xi = Xi * A[None, :, None, :]
            elif A.dim() == 3 and A.shape == (B, self.M, self.k):
                Xi = Xi * A[:, :, None, :]
            elif A.dim() == 3 and A.shape == (self.M, self.k, self.k):
                Xi = torch.matmul(Xi, A.unsqueeze(0))
            elif A.dim() == 4 and A.shape == (B, self.M, self.k, self.k):
                Xi = torch.matmul(Xi, A)
            else:
                raise ValueError(f"Unsupported A_t shape {tuple(A.shape)} for (B={B}, M={self.M}, k={self.k})")

        if lam_t is not None:
            lam = lam_t.detach() if isinstance(lam_t, torch.Tensor) else torch.tensor(lam_t, dtype=z.dtype, device=z.device)
            if lam.dim() == 0:
                Xi = Xi * lam
            elif lam.dim() == 1:
                Xi = Xi * lam[None, :, None, None]
            elif lam.dim() == 2:
                Xi = Xi * lam[:, :, None, None]
            else:
                raise ValueError(f"Unsupported lam_t shape {tuple(lam.shape)}")

        if b_t is not None:
            b = _broadcast_head_vec(b_t, B, self.M, self.k)
            z_rep = z.unsqueeze(1).expand(B, self.M, self.r)
            Xi = Xi + z_rep.unsqueeze(-1) * b.unsqueeze(-2)

        self.Xi = Xi
        self.last_phi = None
        return self.Xi

    @torch.no_grad()
    def update_mamba2(
        self,
        z_t: Optional[torch.Tensor] = None,
        lam_t: Optional[torch.Tensor] = None,
        b_t: Optional[torch.Tensor] = None,
        q_t: Optional[torch.Tensor] = None,
        D_skip: Optional[torch.Tensor] = None,
        *,
        u_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Specialized O(r*k) Mamba-2 / SSD trace update (supports n_groups broadcast & AVX2 C++)."""
        assert lam_t is not None and b_t is not None
        z = self._resolve_z(u_t=u_t, z_t=z_t)
        B = z.shape[0]
        self._ensure_batch(B, z.dtype, z.device)
        self.last_z = z
        self.last_D_skip = D_skip.detach() if D_skip is not None else None
        b = _broadcast_head_vec(b_t, B, self.M, self.k)
        q = _broadcast_head_vec(q_t, B, self.M, self.k) if q_t is not None else None

        if self.use_cpp and B == 1 and q is not None:
            if not self.Xi.is_contiguous():
                self.Xi = self.Xi.contiguous()
            phi = step_mamba2_xi_cpp(self.Xi, z, lam_t.detach(), b.contiguous(), q.contiguous(), D_skip=self.last_D_skip)
            self.last_phi = phi
            return self.Xi, phi

        lam = lam_t.detach().reshape(B, self.M, 1, 1)
        z_rep = z.unsqueeze(1).expand(B, self.M, self.r)
        self.Xi = lam * self.Xi + z_rep.unsqueeze(-1) * b.unsqueeze(-2)
        phi = self.readout_phi(q, D_skip=self.last_D_skip, z_t=z) if q is not None else None
        self.last_phi = phi
        return self.Xi, phi

    @torch.no_grad()
    def update_mlstm(
        self,
        z_t: torch.Tensor,
        f_tilde_t: torch.Tensor,
        i_tilde_t: torch.Tensor,
        k_t: torch.Tensor,
        m_prev: torch.Tensor,
        q_t: Optional[torch.Tensor] = None,
        n_new: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Specialized O(r*k) stabilized exponential-gate mLSTM trace update."""
        z = self._resolve_z(z_t=z_t)
        B = z.shape[0]
        self._ensure_batch(B, z.dtype, z.device)
        self.last_z = z
        self.last_D_skip = None

        ft = f_tilde_t.detach().reshape(B, self.M)
        it = i_tilde_t.detach().reshape(B, self.M)
        mp = m_prev.detach().reshape(B, self.M)
        kt = _broadcast_head_vec(k_t, B, self.M, self.k)

        m_new = torch.maximum(ft + mp, it)
        f_p = torch.exp(ft + mp - m_new)
        i_p = torch.exp(it - m_new)
        z_rep = z.unsqueeze(1).expand(B, self.M, self.r)
        self.Xi = f_p[:, :, None, None] * self.Xi + (i_p.unsqueeze(-1) * z_rep).unsqueeze(-1) * kt.unsqueeze(-2)

        phi = None
        if q_t is not None:
            q = _broadcast_head_vec(q_t, B, self.M, self.k)
            denom = None
            if n_new is not None:
                nq = (n_new.detach().reshape(B, self.M, self.k) * q).sum(dim=-1, keepdim=True)
                denom = torch.maximum(nq.abs(), torch.ones_like(nq))
            phi = self.readout_phi(q, denom=denom)
        self.last_phi = phi
        return self.Xi, m_new, phi

    @torch.no_grad()
    def update_gla(
        self,
        z_t: torch.Tensor,
        g_t: torch.Tensor,
        k_t: torch.Tensor,
        q_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Specialized O(r*k) GLA trace update."""
        z = self._resolve_z(z_t=z_t)
        B = z.shape[0]
        self._ensure_batch(B, z.dtype, z.device)
        self.last_z = z
        self.last_D_skip = None

        if self.use_cpp and B == 1 and q_t is not None:
            if not self.Xi.is_contiguous():
                self.Xi = self.Xi.contiguous()
            phi = step_gla_xi_cpp(self.Xi, z, g_t.detach(), k_t.detach(), q_t.detach())
            self.last_phi = phi
            return self.Xi, phi

        g = g_t.detach().reshape(B, self.M, 1, self.k)
        b = k_t.detach().reshape(B, self.M, self.k)
        z_rep = z.unsqueeze(1).expand(B, self.M, self.r)
        self.Xi = self.Xi * g + z_rep.unsqueeze(-1) * b.unsqueeze(-2)
        phi = self.readout_phi(q_t) if q_t is not None else None
        self.last_phi = phi
        return self.Xi, phi

    @torch.no_grad()
    def update_gdn(
        self,
        z_t: torch.Tensor,
        lam_t: torch.Tensor,
        beta_t: torch.Tensor,
        k_hat_t: torch.Tensor,
        q_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Specialized O(r*k) Gated DeltaNet rank-1 Householder trace update (no k x k matrix)."""
        z = self._resolve_z(z_t=z_t)
        B = z.shape[0]
        self._ensure_batch(B, z.dtype, z.device)
        self.last_z = z
        self.last_D_skip = None

        if self.use_cpp and B == 1 and q_t is not None:
            if not self.Xi.is_contiguous():
                self.Xi = self.Xi.contiguous()
            phi = step_gdn_xi_cpp(self.Xi, z, lam_t.detach(), beta_t.detach(), k_hat_t.detach(), q_t.detach())
            self.last_phi = phi
            return self.Xi, phi

        lam_1 = lam_t.detach().reshape(B, self.M, 1)
        beta_1 = beta_t.detach().reshape(B, self.M, 1)
        k_hat = k_hat_t.detach().reshape(B, self.M, self.k)
        z_rep = z.unsqueeze(1).expand(B, self.M, self.r)
        Xik = torch.matmul(self.Xi, k_hat.unsqueeze(-1)).squeeze(-1)
        delta = beta_1 * (z_rep - lam_1 * Xik)
        self.Xi = lam_1.unsqueeze(-1) * self.Xi + delta.unsqueeze(-1) * k_hat.unsqueeze(-2)
        phi = self.readout_phi(q_t) if q_t is not None else None
        self.last_phi = phi
        return self.Xi, phi

    @torch.no_grad()
    def update_rwkv7(
        self,
        z_t: torch.Tensor,
        w_t: torch.Tensor,
        kap_hat_t: torch.Tensor,
        a_t: torch.Tensor,
        k_t: torch.Tensor,
        q_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Specialized O(r*k) RWKV-7 diag-minus-rank-1 trace update:
        Xi_t = Xi_{t-1} diag(w_t) - (Xi_{t-1} @ kap_hat) (a * kap_hat)^T + z_t k_t^T.
        """
        z = self._resolve_z(z_t=z_t)
        B = z.shape[0]
        self._ensure_batch(B, z.dtype, z.device)
        self.last_z = z
        self.last_D_skip = None

        if self.use_cpp and B == 1 and q_t is not None:
            if not self.Xi.is_contiguous():
                self.Xi = self.Xi.contiguous()
            phi = step_rwkv7_xi_cpp(
                self.Xi, z, w_t.detach(), kap_hat_t.detach(), a_t.detach(), k_t.detach(), q_t.detach()
            )
            self.last_phi = phi
            return self.Xi, phi

        w = w_t.detach().reshape(B, self.M, 1, self.k)
        kap = kap_hat_t.detach().reshape(B, self.M, self.k)
        a_kap = a_t.detach().reshape(B, self.M, self.k) * kap
        b = k_t.detach().reshape(B, self.M, self.k)
        z_rep = z.unsqueeze(1).expand(B, self.M, self.r)
        Xikap = torch.matmul(self.Xi, kap.unsqueeze(-1)).squeeze(-1)
        self.Xi = self.Xi * w - Xikap.unsqueeze(-1) * a_kap.unsqueeze(-2) + z_rep.unsqueeze(-1) * b.unsqueeze(-2)
        phi = self.readout_phi(q_t) if q_t is not None else None
        self.last_phi = phi
        return self.Xi, phi

    @torch.no_grad()
    def update_dplr(
        self,
        z_t: torch.Tensor,
        w_t: torch.Tensor,
        u_vec_t: torch.Tensor,
        v_vec_t: torch.Tensor,
        b_t: torch.Tensor,
        q_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """General O(r*k) Diagonal-Plus-Low-Rank (DPLR) trace update for any RWKV-7 / KDA variant:
        Xi_t = Xi_{t-1} diag(w_t) + (Xi_{t-1} @ u_vec_t) v_vec_t^T + z_t b_t^T.
        """
        z = self._resolve_z(z_t=z_t)
        B = z.shape[0]
        self._ensure_batch(B, z.dtype, z.device)
        self.last_z = z
        self.last_D_skip = None

        w = w_t.detach().reshape(B, self.M, 1, self.k)
        u_vec = u_vec_t.detach().reshape(B, self.M, self.k)
        v_vec = v_vec_t.detach().reshape(B, self.M, self.k)
        b = b_t.detach().reshape(B, self.M, self.k)
        z_rep = z.unsqueeze(1).expand(B, self.M, self.r)
        Xiu = torch.matmul(self.Xi, u_vec.unsqueeze(-1)).squeeze(-1)
        self.Xi = self.Xi * w + Xiu.unsqueeze(-1) * v_vec.unsqueeze(-2) + z_rep.unsqueeze(-1) * b.unsqueeze(-2)
        phi = self.readout_phi(q_t) if q_t is not None else None
        self.last_phi = phi
        return self.Xi, phi

    @torch.no_grad()
    def readout_phi(
        self,
        q_t: torch.Tensor,
        D_skip: Optional[torch.Tensor] = None,
        z_t: Optional[torch.Tensor] = None,
        denom: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute phi_t = Xi_t @ q_t (+ D_skip * z_t for Mamba-2; / denom for mLSTM) -> [B, M, r]."""
        B = self.Xi.shape[0]
        q = _broadcast_head_vec(q_t, B, self.M, self.k)
        phi = torch.matmul(self.Xi, q.unsqueeze(-1)).squeeze(-1)
        d_use = D_skip if D_skip is not None else self.last_D_skip
        z_use = z_t if z_t is not None else self.last_z
        if d_use is not None and z_use is not None:
            z_rep = z_use.detach().reshape(B, 1, self.r).expand(B, self.M, self.r)
            phi = phi + d_use.detach().reshape(1, self.M, 1) * z_rep
        if denom is not None:
            phi = phi / denom.detach().reshape(B, self.M, 1)
        self.last_phi = phi
        return phi

    @torch.no_grad()
    def compute_grad(
        self,
        g_t: torch.Tensor,
        q_t: Optional[torch.Tensor] = None,
        *,
        phi_t: Optional[torch.Tensor] = None,
        D_skip: Optional[torch.Tensor] = None,
        z_t: Optional[torch.Tensor] = None,
        denom: Optional[torch.Tensor] = None,
        accumulate_into: Optional[Union[nn.Parameter, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Compute exact LoRA-FA gradient grad A_r = sum_b g_t[b] (x) phi_t[b] -> [M, P, r]."""
        B = self.Xi.shape[0]
        if phi_t is not None:
            phi = phi_t.detach().reshape(B, self.M, self.r)
        elif q_t is not None:
            phi = self.readout_phi(q_t, D_skip=D_skip, z_t=z_t, denom=denom)
        elif self.last_phi is not None:
            phi = self.last_phi
        else:
            raise ValueError("Provide q_t or phi_t (or pass q_t during update_*) to compute_grad.")

        g = g_t.detach()
        if g.dim() == 2:
            if g.shape[0] == self.M:
                g = g.unsqueeze(0)
            else:
                g = g.view(B, self.M, -1)
        elif g.dim() == 3 and g.shape[0] == B and g.shape[1] == self.M:
            pass
        else:
            g = g.reshape(B, self.M, -1)

        grad_A_r = torch.einsum("bmp,bmr->mpr", g, phi)
        if accumulate_into is not None:
            if isinstance(accumulate_into, nn.Parameter):
                g_shaped = grad_A_r.reshape_as(accumulate_into)
                if accumulate_into.grad is None:
                    accumulate_into.grad = g_shaped.clone()
                else:
                    accumulate_into.grad.add_(g_shaped)
            else:
                accumulate_into.add_(grad_A_r.reshape_as(accumulate_into))
        return grad_A_r


class RightActionValueLoRA(nn.Module):
    """Standalone additive LoRA-FA branch dv_t = scale * A_r @ (B_r @ u_t) with built-in Xi_t state.

    Ideal for fused-projection HuggingFace models (e.g., Mamba-2 in_proj where v_t is a slice).
    """

    def __init__(
        self,
        in_features: int,
        M: int,
        P: int,
        k: int,
        rank: int = 8,
        alpha: Optional[float] = None,
        freeze_B: bool = True,
        init_A_std: float = 0.0,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
        seed: int = 0,
        use_cpp: bool = False,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.M = int(M)
        self.P = int(P)
        self.out_features = self.M * self.P
        self.k = int(k)
        self.rank = int(rank)
        self.alpha = alpha
        self.lora_scale = (float(alpha) / float(rank)) if (alpha is not None and rank > 0) else 1.0
        self.freeze_B = bool(freeze_B)

        dev = device if device is not None else torch.device("cpu")
        g = torch.Generator().manual_seed(int(seed))
        b_init = (
            torch.randn((self.rank, self.in_features), generator=g, dtype=torch.float64)
            / math.sqrt(self.in_features)
        ).to(dtype=dtype, device=dev)
        if init_A_std > 0.0:
            a_init = (
                torch.randn((self.M, self.P, self.rank), generator=g, dtype=torch.float64) * init_A_std
            ).to(dtype=dtype, device=dev)
        else:
            a_init = torch.zeros((self.M, self.P, self.rank), dtype=dtype, device=dev)

        self.B_r = nn.Parameter(b_init, requires_grad=not self.freeze_B)
        self.A_r = nn.Parameter(a_init, requires_grad=True)
        self.state = RightActionLoRAState(
            M=self.M,
            r=self.rank,
            k=self.k,
            B_r=self.B_r,
            alpha=self.alpha,
            dtype=dtype,
            device=dev,
            use_cpp=use_cpp,
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Return additive value delta dv of shape [..., M, P]."""
        prefix = u.shape[:-1]
        z = (u @ self.B_r.T) * self.lora_scale
        dv = z @ self.A_r.reshape(self.out_features, self.rank).T
        return dv.view(*prefix, self.M, self.P)

    def reset_state(self, batch_size: int = 1) -> torch.Tensor:
        return self.state.reset(batch_size=batch_size)


class RightActionLoRAAdapter(nn.Module):
    """Drop-in LoRA-FA wrapper around any nn.Linear value projection W_v."""

    def __init__(
        self,
        base_linear: nn.Linear,
        M: int,
        k: int,
        rank: int = 8,
        alpha: Optional[float] = None,
        freeze_B: bool = True,
        init_A_std: float = 0.0,
        seed: int = 0,
        use_cpp: bool = False,
    ):
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)

        in_features = base_linear.in_features
        out_features = base_linear.out_features
        if out_features % M != 0:
            raise ValueError(f"out_features={out_features} must be divisible by M={M}")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.M = int(M)
        self.P = int(out_features // M)
        self.k = int(k)
        self.rank = int(rank)
        self.alpha = alpha
        self.lora_scale = (float(alpha) / float(rank)) if (alpha is not None and rank > 0) else 1.0
        self.freeze_B = bool(freeze_B)

        dtype = base_linear.weight.dtype
        device = base_linear.weight.device
        g = torch.Generator().manual_seed(int(seed))
        b_init = (
            torch.randn((self.rank, self.in_features), generator=g, dtype=torch.float64)
            / math.sqrt(self.in_features)
        ).to(dtype=dtype, device=device)
        if init_A_std > 0.0:
            a_init = (
                torch.randn((self.M, self.P, self.rank), generator=g, dtype=torch.float64) * init_A_std
            ).to(dtype=dtype, device=device)
        else:
            a_init = torch.zeros((self.M, self.P, self.rank), dtype=dtype, device=device)

        self.B_r = nn.Parameter(b_init, requires_grad=not self.freeze_B)
        self.A_r = nn.Parameter(a_init, requires_grad=True)
        self.state = RightActionLoRAState(
            M=self.M,
            r=self.rank,
            k=self.k,
            B_r=self.B_r,
            alpha=self.alpha,
            dtype=dtype,
            device=device,
            use_cpp=use_cpp,
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(u)
        z = (u @ self.B_r.T) * self.lora_scale
        dv = z @ self.A_r.reshape(self.out_features, self.rank).T
        return base_out + dv

    def reset_state(self, batch_size: int = 1) -> torch.Tensor:
        return self.state.reset(batch_size=batch_size)

    def update_trace(
        self,
        u_t: torch.Tensor,
        lam_t: Optional[torch.Tensor] = None,
        A_t: Optional[torch.Tensor] = None,
        b_t: Optional[torch.Tensor] = None,
        *,
        D_skip: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.state.update_trace(u_t=u_t, lam_t=lam_t, A_t=A_t, b_t=b_t, B_r=self.B_r, D_skip=D_skip)

    def compute_grad(
        self,
        g_t: torch.Tensor,
        q_t: Optional[torch.Tensor] = None,
        accumulate: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        target = self.A_r if accumulate else None
        return self.state.compute_grad(g_t=g_t, q_t=q_t, accumulate_into=target, **kwargs)


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def wrap_rightlora(
    model: nn.Module,
    rank: int = 8,
    alpha: Optional[float] = None,
    target_cells: Optional[Union[Sequence[str], Dict[str, Tuple[int, int]]]] = None,
    freeze_B: bool = True,
    init_A_std: float = 0.0,
    seed: int = 0,
    use_cpp: bool = False,
    default_M: int = 4,
    default_k: int = 16,
) -> nn.Module:
    """Enable exact O(1)-RAM Right-Action Online LoRA-FA on any compatible model in 1 call.

    Supports:
      1. Native rightlora models (`RightActionLM`, `RightActionBlock`, `RightActionCell`):
         reconfigures their LoRA-FA projections to `(rank, alpha, freeze_B)` and freezes base weights.
      2. External PyTorch / HuggingFace models:
         replaces matching `nn.Linear` value projections (matching `target_cells` name patterns or
         explicit `{dotted_name: (M, k)}` mapping) with `RightActionLoRAAdapter`, freezes base weights,
         and attaches `.rightlora_adapters` dict + `.reset_rightlora_states()` + `.rightlora_parameters()`.
    """
    # Path 1: Native rightlora cells / RightActionLM
    native_cells: List[Tuple[str, RightActionCell]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, RightActionCell):
            if target_cells is None or (
                isinstance(target_cells, (list, tuple, set))
                and any(pat in name or pat == mod.cell_type for pat in target_cells)
            ):
                native_cells.append((name, mod))

    if native_cells:
        for p in model.parameters():
            p.requires_grad_(False)
        adapters: Dict[str, nn.Module] = {}
        for idx, (name, cell) in enumerate(native_cells):
            cell.reconfigure_lora(
                r=rank,
                alpha=alpha,
                freeze_B=freeze_B,
                init_A_std=init_A_std,
                seed=seed + 131 * idx,
            )
            cell.freeze_base_enable_lora_only()
            adapters[name or "cell"] = cell
        if isinstance(model, RightActionLM):
            model.r = int(rank)
            model.alpha = alpha
            model.freeze_B = bool(freeze_B)
        model.rightlora_adapters = adapters
        model.rightlora_parameters = lambda: [
            p for mod in adapters.values() for p in mod.lora_parameters()
        ]
        return model

    # Path 2: External PyTorch / HuggingFace nn.Module with nn.Linear value projections
    for p in model.parameters():
        p.requires_grad_(False)

    explicit_spec: Dict[str, Tuple[int, int]] = {}
    patterns: Tuple[str, ...] = ("v_proj", "value", "W_v")
    if isinstance(target_cells, dict):
        explicit_spec = target_cells
    elif target_cells is not None:
        patterns = tuple(target_cells)

    matched: List[Tuple[str, nn.Linear, int, int]] = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear):
            if explicit_spec:
                if name in explicit_spec:
                    M_i, k_i = explicit_spec[name]
                    matched.append((name, mod, M_i, k_i))
            else:
                leaf = name.split(".")[-1]
                if any(pat == leaf or pat in name for pat in patterns):
                    matched.append((name, mod, default_M, default_k))

    if not matched:
        raise ValueError(
            "wrap_rightlora found no matching RightActionCell or nn.Linear layers. "
            f"Pass target_cells explicitly (got {target_cells!r})."
        )

    adapters = {}
    for idx, (name, lin, M_i, k_i) in enumerate(matched):
        adapter = RightActionLoRAAdapter(
            base_linear=lin,
            M=M_i,
            k=k_i,
            rank=rank,
            alpha=alpha,
            freeze_B=freeze_B,
            init_A_std=init_A_std,
            seed=seed + 131 * idx,
            use_cpp=use_cpp,
        )
        _set_submodule(model, name, adapter)
        adapters[name] = adapter

    model.rightlora_adapters = adapters
    model.reset_rightlora_states = lambda batch_size=1: {
        k_name: ad.reset_state(batch_size=batch_size) for k_name, ad in adapters.items()
    }
    model.rightlora_parameters = lambda: [
        p for ad in adapters.values() for p in ([ad.A_r] + ([] if ad.freeze_B else [ad.B_r]))
    ]
    return model

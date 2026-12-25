"""Unified Right-Action Matrix-State Cells and Multi-Layer Language Model.

Implements all 5 modern Right-Action matrix-state recurrences:
  1. Mamba2SSDCell      : H_t = lam_t H_{t-1} + v_t b_t^T, o_t = H_t q_t + D * v_t
  2. GLACell            : H_t = H_{t-1} diag(g_t) + v_t k_t^T, o_t = H_t q_t
  3. GatedDeltaNetCell  : H_t = lam_t H_{t-1} (I - beta_t k_hat k_hat^T) + beta_t v_t k_hat^T
  4. RWKV7Cell          : H_t = H_{t-1} (diag(w_t) - kap_hat (a_t * kap_hat)^T) + v_t k_t^T
  5. mLSTMCell          : C_t = f'_t C_{t-1} + i'_t v_t k_t^T, n_t = f'_t n_{t-1} + i'_t k_t,
                          o_t = (C_t q_t) / max(|n_t^T q_t|, exp(-m_t))

All 5 obey the Right-Action form H_t = lam_t H_{t-1} A_t + v_t b_t^T, admitting
exact O(M * r * k) constant-RAM online LoRA-FA gradients via:
    Xi_t = lam_t Xi_{t-1} A_t + (scale * B_r u_t) b_t^T,
    grad A_r = sum_t g_t (x) phi_t,  phi_t = readout(Xi_t, q_t).
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


CELL_ALIASES: Dict[str, str] = {
    "mamba2": "mamba2_ssd",
    "mamba2_ssd": "mamba2_ssd",
    "gla": "gla",
    "gdn": "gated_deltanet",
    "gated_deltanet": "gated_deltanet",
    "rwkv7": "rwkv7_goose",
    "rwkv7_goose": "rwkv7_goose",
    "mlstm": "mlstm_xlstm",
    "mlstm_xlstm": "mlstm_xlstm",
}

ALL_CELL_TYPES: Tuple[str, ...] = (
    "mamba2_ssd",
    "gla",
    "gated_deltanet",
    "rwkv7_goose",
    "mlstm_xlstm",
)


def canonical_cell_type(name: str) -> str:
    key = name.lower().strip()
    if key not in CELL_ALIASES:
        raise ValueError(f"Unknown Right-Action cell type '{name}'. Valid: {sorted(CELL_ALIASES)}")
    return CELL_ALIASES[key]


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * rms * weight


class RightActionCell(nn.Module):
    """Unified base class for Right-Action matrix-state cells with exact Online LoRA-FA."""

    cell_type: str = "mamba2_ssd"

    def __init__(
        self,
        cell_type: str,
        d_model: int = 64,
        M: int = 4,
        P: Optional[int] = None,
        k: int = 16,
        r: int = 8,
        alpha: Optional[float] = None,
        freeze_B: bool = True,
        init_A_std: float = 0.0,
        use_output_block: bool = True,
        normalize_kq: bool = False,
        dtype: torch.dtype = torch.float32,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.cell_type = canonical_cell_type(cell_type)
        if P is None:
            if d_model % M != 0:
                raise ValueError(f"d_model={d_model} must be divisible by M={M} when P is None")
            P = d_model // M
        self.d_model = int(d_model)
        self.M = int(M)
        self.P = int(P)
        self.d_inner = self.M * self.P
        self.k = int(k)
        self.r = int(r)
        self.alpha = alpha
        self.lora_scale = (float(alpha) / float(r)) if (alpha is not None and r > 0) else 1.0
        self.freeze_B = bool(freeze_B)
        self.use_output_block = bool(use_output_block)
        self.normalize_kq = bool(normalize_kq)

        g = torch.Generator()
        if seed is not None:
            g.manual_seed(int(seed))
        else:
            g.seed()

        def randn(shape, scale=None):
            if scale is None:
                scale = 1.0 / math.sqrt(shape[-1])
            return (torch.randn(shape, generator=g, dtype=torch.float64) * scale).to(dtype)

        # Base value, key, query projections
        self.W_v0 = nn.Parameter(randn((self.d_inner, self.d_model)))
        self.W_k = nn.Parameter(randn((self.M * self.k, self.d_model)))
        self.W_q = nn.Parameter(randn((self.M * self.k, self.d_model)))

        # LoRA-FA parameters on W_v: v_t = W_v0 u_t + lora_scale * A_r (B_r u_t)
        self.B_r = nn.Parameter(randn((self.r, self.d_model)), requires_grad=not self.freeze_B)
        if init_A_std > 0.0:
            a_init = randn((self.M, self.P, self.r), scale=init_A_std)
        else:
            a_init = torch.zeros((self.M, self.P, self.r), dtype=dtype)
        self.A_r = nn.Parameter(a_init, requires_grad=True)

        # Cell-specific gate projections
        if self.cell_type == "mamba2_ssd":
            self.W_dt = nn.Parameter(randn((self.M, self.d_model)))
            self.b_dt = nn.Parameter(torch.full((self.M,), -1.5, dtype=dtype))
            self.A_log = nn.Parameter(torch.linspace(-4.5, -0.8, self.M, dtype=dtype))
            self.D_skip = nn.Parameter(randn((self.M,), scale=0.2))
        elif self.cell_type == "gla":
            self.W_g = nn.Parameter(randn((self.M * self.k, self.d_model)))
            # Multi-timescale log-odds init across heads for long-range recall stability
            head_bias = torch.linspace(1.2, 4.5, self.M, dtype=dtype).unsqueeze(-1).expand(self.M, self.k).clone()
            self.b_g = nn.Parameter(head_bias)
        elif self.cell_type == "gated_deltanet":
            self.W_alpha = nn.Parameter(randn((self.M, self.d_model)))
            self.b_alpha = nn.Parameter(torch.linspace(1.5, 5.5, self.M, dtype=dtype))
            self.W_beta = nn.Parameter(randn((self.M, self.d_model)))
            self.b_beta = nn.Parameter(torch.full((self.M,), -0.5, dtype=dtype))
        elif self.cell_type == "rwkv7_goose":
            self.W_w = nn.Parameter(randn((self.M * self.k, self.d_model)))
            head_w = torch.linspace(1.2, 4.5, self.M, dtype=dtype).unsqueeze(-1).expand(self.M, self.k).clone()
            self.b_w = nn.Parameter(head_w)
            self.W_kap = nn.Parameter(randn((self.M * self.k, self.d_model)))
            self.W_a = nn.Parameter(randn((self.M * self.k, self.d_model)))
            self.b_a = nn.Parameter(torch.full((self.M, self.k), -1.0, dtype=dtype))
        elif self.cell_type == "mlstm_xlstm":
            self.W_f = nn.Parameter(randn((self.M, self.d_model)))
            self.b_f = nn.Parameter(torch.linspace(1.5, 4.5, self.M, dtype=dtype))
            self.W_i = nn.Parameter(randn((self.M, self.d_model)))
            self.b_i = nn.Parameter(torch.full((self.M,), -1.0, dtype=dtype))
        else:
            raise ValueError(self.cell_type)

        # Output block: SiLU output gate + RMSNorm + W_o
        self.W_og = nn.Parameter(randn((self.d_inner, self.d_model)))
        self.b_og = nn.Parameter(torch.ones((self.d_inner,), dtype=dtype))
        self.out_norm_w = nn.Parameter(torch.ones((self.d_inner,), dtype=dtype))
        self.W_o = nn.Parameter(randn((self.d_model, self.d_inner), scale=0.5 / math.sqrt(self.d_inner)))

    def reconfigure_lora(
        self,
        r: int,
        alpha: Optional[float] = None,
        freeze_B: bool = True,
        init_A_std: float = 0.0,
        seed: int = 0,
    ) -> None:
        """Replace LoRA-FA factors (B_r, A_r) in-place with a new rank/config."""
        dtype = self.W_v0.dtype
        device = self.W_v0.device
        self.r = int(r)
        self.alpha = alpha
        self.lora_scale = (float(alpha) / float(r)) if (alpha is not None and r > 0) else 1.0
        self.freeze_B = bool(freeze_B)

        g = torch.Generator().manual_seed(int(seed))
        b_init = (torch.randn((self.r, self.d_model), generator=g, dtype=torch.float64) / math.sqrt(self.d_model)).to(
            dtype=dtype, device=device
        )
        if init_A_std > 0.0:
            a_init = (torch.randn((self.M, self.P, self.r), generator=g, dtype=torch.float64) * init_A_std).to(
                dtype=dtype, device=device
            )
        else:
            a_init = torch.zeros((self.M, self.P, self.r), dtype=dtype, device=device)

        self.B_r = nn.Parameter(b_init, requires_grad=not self.freeze_B)
        self.A_r = nn.Parameter(a_init, requires_grad=True)

    def freeze_base_enable_lora_only(self) -> None:
        for name, p in self.named_parameters():
            if name == "A_r":
                p.requires_grad_(True)
            elif name == "B_r":
                p.requires_grad_(not self.freeze_B)
            else:
                p.requires_grad_(False)

    def lora_parameters(self) -> List[nn.Parameter]:
        params = [self.A_r]
        if not self.freeze_B and self.B_r.requires_grad:
            params.append(self.B_r)
        return params

    def reset_lora(self, init_A_std: float = 0.0, seed: Optional[int] = None) -> None:
        with torch.no_grad():
            if init_A_std > 0.0:
                g = torch.Generator()
                if seed is not None:
                    g.manual_seed(int(seed))
                self.A_r.copy_(
                    (torch.randn(self.A_r.shape, generator=g, dtype=torch.float64) * init_A_std).to(
                        dtype=self.A_r.dtype, device=self.A_r.device
                    )
                )
            else:
                self.A_r.zero_()

    def init_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, torch.Tensor]:
        if device is None:
            device = self.W_v0.device
        if dtype is None:
            dtype = self.W_v0.dtype
        st: Dict[str, torch.Tensor] = {
            "H": torch.zeros((batch_size, self.M, self.P, self.k), dtype=dtype, device=device),
            "Xi": torch.zeros((batch_size, self.M, self.r, self.k), dtype=dtype, device=device),
        }
        if self.cell_type == "mlstm_xlstm":
            st["n"] = torch.zeros((batch_size, self.M, self.k), dtype=dtype, device=device)
            st["m"] = torch.zeros((batch_size, self.M), dtype=dtype, device=device)
        return st

    def detach_state(self, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.detach() for k, v in state.items()}

    def _compute_gates_and_kq(self, u: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute key, query, and cell-specific gate tensors for u of shape [..., d_model]."""
        prefix = u.shape[:-1]
        M, k = self.M, self.k
        k_raw = (u @ self.W_k.T).view(*prefix, M, k)
        q_raw = (u @ self.W_q.T).view(*prefix, M, k)

        if self.normalize_kq:
            k_t = k_raw / (k_raw.norm(dim=-1, keepdim=True) + 1e-6)
            q_t = q_raw / (q_raw.norm(dim=-1, keepdim=True) + 1e-6)
        else:
            k_t = k_raw
            q_t = q_raw

        aux: Dict[str, torch.Tensor] = {"q": q_t}
        if self.cell_type == "mamba2_ssd":
            dt = F.softplus(u @ self.W_dt.T + self.b_dt)  # [..., M]
            lam = torch.exp(-dt * torch.exp(self.A_log.clamp(-7.0, 2.0)))
            b_vec = dt.unsqueeze(-1) * k_t
            aux.update({"lam": lam, "b": b_vec, "dt": dt})
        elif self.cell_type == "gla":
            g = torch.sigmoid((u @ self.W_g.T).view(*prefix, M, k) + self.b_g)
            aux.update({"g": g, "b": k_t})
        elif self.cell_type == "gated_deltanet":
            lam = torch.sigmoid(u @ self.W_alpha.T + self.b_alpha)
            beta = torch.sigmoid(u @ self.W_beta.T + self.b_beta)
            k_hat = k_raw / (k_raw.norm(dim=-1, keepdim=True) + 1e-6)
            aux.update({"lam": lam, "beta": beta, "k_hat": k_hat, "b": beta.unsqueeze(-1) * k_hat})
        elif self.cell_type == "rwkv7_goose":
            w_raw = (u @ self.W_w.T).view(*prefix, M, k) + self.b_w
            w = torch.exp(-math.exp(-0.5) * torch.sigmoid(-w_raw))
            kap = (u @ self.W_kap.T).view(*prefix, M, k)
            kap_hat = kap / (kap.norm(dim=-1, keepdim=True) + 1e-6)
            a = torch.sigmoid((u @ self.W_a.T).view(*prefix, M, k) + self.b_a)
            aux.update({"w": w, "kap_hat": kap_hat, "a": a, "b": k_t})
        elif self.cell_type == "mlstm_xlstm":
            # Beck et al. (2024) Sec. 2.2 sigmoid forget gate log f_t = logsigmoid(.) < 0
            # and bounded log input gate log i_t in (-2, 0), guaranteeing m_t in (-2, 0)
            # and exp(log i_t - m_t) > exp(-2) ~ 0.1353 with zero underflow at all T.
            f_tilde = F.logsigmoid(u @ self.W_f.T + self.b_f)
            i_tilde = -2.0 * torch.sigmoid(u @ self.W_i.T + self.b_i)
            aux.update({"f_tilde": f_tilde, "i_tilde": i_tilde, "k": k_t})
        return aux

    def apply_right_action(
        self,
        S_prev: torch.Tensor,
        write_left: torch.Tensor,
        aux: Dict[str, torch.Tensor],
        m_prev: Optional[torch.Tensor] = None,
        n_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Exact right-action update for any left-factored state S_prev [B, M, C, k].

        Works identically for H_prev (C=P), Xi_prev (C=r), and 1-hop Psi_prev (C=M*r).
        write_left has shape [B, M, C].
        """
        ct = self.cell_type
        if ct == "mamba2_ssd":
            lam = aux["lam"][:, :, None, None]
            b = aux["b"]
            S_new = lam * S_prev + write_left.unsqueeze(-1) * b.unsqueeze(-2)
            return S_new, None, None
        elif ct == "gla":
            g = aux["g"][:, :, None, :]
            b = aux["b"]
            S_new = S_prev * g + write_left.unsqueeze(-1) * b.unsqueeze(-2)
            return S_new, None, None
        elif ct == "gated_deltanet":
            lam_1 = aux["lam"].unsqueeze(-1)  # [B, M, 1]
            beta = aux["beta"].unsqueeze(-1)  # [B, M, 1]
            k_hat = aux["k_hat"]              # [B, M, k]
            Sk = torch.matmul(S_prev, k_hat.unsqueeze(-1)).squeeze(-1)  # [B, M, C]
            delta = beta * (write_left - lam_1 * Sk)
            S_new = lam_1.unsqueeze(-1) * S_prev + delta.unsqueeze(-1) * k_hat.unsqueeze(-2)
            return S_new, None, None
        elif ct == "rwkv7_goose":
            w = aux["w"][:, :, None, :]
            kap = aux["kap_hat"]
            a_kap = aux["a"] * kap
            b = aux["b"]
            Skap = torch.matmul(S_prev, kap.unsqueeze(-1)).squeeze(-1)
            S_new = (
                S_prev * w
                - Skap.unsqueeze(-1) * a_kap.unsqueeze(-2)
                + write_left.unsqueeze(-1) * b.unsqueeze(-2)
            )
            return S_new, None, None
        elif ct == "mlstm_xlstm":
            assert m_prev is not None
            f_tilde = aux["f_tilde"]
            i_tilde = aux["i_tilde"]
            k_t = aux["k"]
            m_new = torch.maximum(f_tilde + m_prev, i_tilde)
            f_p = torch.exp(f_tilde + m_prev - m_new)
            i_p = torch.exp(i_tilde - m_new)
            S_new = f_p[:, :, None, None] * S_prev + (i_p.unsqueeze(-1) * write_left).unsqueeze(-1) * k_t.unsqueeze(-2)
            n_new = None
            if n_prev is not None:
                n_new = f_p.unsqueeze(-1) * n_prev + i_p.unsqueeze(-1) * k_t
            return S_new, m_new, n_new
        raise ValueError(ct)

    def apply_right_transition_only(
        self,
        S_prev: torch.Tensor,
        aux: Dict[str, torch.Tensor],
        m_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply ONLY the homogeneous right transition lam_t * S_{t-1} @ A_t (for 1-hop Psi)."""
        ct = self.cell_type
        if ct == "mamba2_ssd":
            return aux["lam"][:, :, None, None] * S_prev
        elif ct == "gla":
            return S_prev * aux["g"][:, :, None, :]
        elif ct == "gated_deltanet":
            lam_1 = aux["lam"].unsqueeze(-1)
            beta = aux["beta"].unsqueeze(-1)
            k_hat = aux["k_hat"]
            Sk = torch.matmul(S_prev, k_hat.unsqueeze(-1)).squeeze(-1)
            return lam_1.unsqueeze(-1) * S_prev - ((lam_1 * beta) * Sk).unsqueeze(-1) * k_hat.unsqueeze(-2)
        elif ct == "rwkv7_goose":
            w = aux["w"][:, :, None, :]
            kap = aux["kap_hat"]
            a_kap = aux["a"] * kap
            Skap = torch.matmul(S_prev, kap.unsqueeze(-1)).squeeze(-1)
            return S_prev * w - Skap.unsqueeze(-1) * a_kap.unsqueeze(-2)
        elif ct == "mlstm_xlstm":
            assert m_prev is not None
            m_new = torch.maximum(aux["f_tilde"] + m_prev, aux["i_tilde"])
            f_p = torch.exp(aux["f_tilde"] + m_prev - m_new)
            return f_p[:, :, None, None] * S_prev
        raise ValueError(ct)

    def _readout_tensor(
        self,
        S_new: torch.Tensor,
        write_left: torch.Tensor,
        q_t: torch.Tensor,
        n_new: Optional[torch.Tensor] = None,
        m_new: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Linear readout S_new @ q_t (+ D_skip * write_left for Mamba-2; / denom for mLSTM)."""
        o_num = torch.matmul(S_new, q_t.unsqueeze(-1)).squeeze(-1)
        if self.cell_type == "mamba2_ssd":
            return o_num + self.D_skip[None, :, None] * write_left
        elif self.cell_type == "mlstm_xlstm":
            assert n_new is not None
            nq = (n_new * q_t).sum(dim=-1, keepdim=True)
            floor = torch.exp(-m_new).unsqueeze(-1) if m_new is not None else torch.ones_like(nq)
            denom = torch.maximum(nq.abs(), floor)
            return o_num / denom
        return o_num

    def _output_projection(self, o_raw: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        prefix = u.shape[:-1]
        o_flat = o_raw.reshape(*prefix, self.d_inner)
        if self.use_output_block:
            og = F.silu(u @ self.W_og.T + self.b_og)
            y_flat = rms_norm(o_flat * og, self.out_norm_w)
            return y_flat @ self.W_o.T
        return o_flat @ self.W_o.T

    def step(
        self,
        u_t: torch.Tensor,
        state: Dict[str, torch.Tensor],
        use_lora: bool = True,
        update_xi: bool = False,
        return_aux: bool = False,
    ):
        """Single-timestep forward supporting both BPTT autograd and exact online Xi_t."""
        B = u_t.shape[0]
        z_t = (u_t @ self.B_r.T) * self.lora_scale  # [B, r]
        v0 = (u_t @ self.W_v0.T).view(B, self.M, self.P)
        if use_lora:
            dv = (z_t @ self.A_r.reshape(self.d_inner, self.r).T).view(B, self.M, self.P)
            v_t = v0 + dv
        else:
            v_t = v0

        aux = self._compute_gates_and_kq(u_t)
        m_prev = state.get("m")
        n_prev = state.get("n")
        H_new, m_new, n_new = self.apply_right_action(state["H"], v_t, aux, m_prev=m_prev, n_prev=n_prev)
        o_raw = self._readout_tensor(H_new, v_t, aux["q"], n_new=n_new, m_new=m_new)
        y_t = self._output_projection(o_raw, u_t)

        new_state: Dict[str, torch.Tensor] = {"H": H_new}
        if self.cell_type == "mlstm_xlstm":
            assert m_new is not None and n_new is not None
            new_state["m"] = m_new
            new_state["n"] = n_new

        phi_t = None
        if update_xi:
            with torch.no_grad():
                z_rep = z_t.detach().unsqueeze(1).expand(B, self.M, self.r)
                aux_d = {kk: vv.detach() for kk, vv in aux.items()}
                m_prev_d = m_prev.detach() if m_prev is not None else None
                Xi_new, _, _ = self.apply_right_action(state["Xi"].detach(), z_rep, aux_d, m_prev=m_prev_d)
                new_state["Xi"] = Xi_new
                phi_t = self._readout_tensor(
                    Xi_new,
                    z_rep,
                    aux_d["q"],
                    n_new=n_new.detach() if n_new is not None else None,
                    m_new=m_new.detach() if m_new is not None else None,
                )
        else:
            new_state["Xi"] = state["Xi"]

        if return_aux:
            return y_t, new_state, o_raw, phi_t, aux
        return y_t, new_state

    def forward_parallel(
        self,
        u_seq: torch.Tensor,
        state: Optional[Dict[str, torch.Tensor]] = None,
        use_lora: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Vectorized-projection sequence forward [B, T, d_model] (differentiable for BPTT/TBPTT)."""
        B, T, _ = u_seq.shape
        if state is None:
            state = self.init_state(B, device=u_seq.device, dtype=u_seq.dtype)

        z_seq = (u_seq @ self.B_r.T) * self.lora_scale  # [B, T, r]
        v_seq = (u_seq @ self.W_v0.T).view(B, T, self.M, self.P)
        if use_lora:
            v_seq = v_seq + (z_seq @ self.A_r.reshape(self.d_inner, self.r).T).view(B, T, self.M, self.P)

        aux_seq = self._compute_gates_and_kq(u_seq)
        q_seq = aux_seq["q"]
        H = state["H"]
        m_cur = state.get("m")
        n_cur = state.get("n")
        o_list: List[torch.Tensor] = []
        ct = self.cell_type

        if ct == "mamba2_ssd":
            lam_seq = aux_seq["lam"]
            b_seq = aux_seq["b"]
            D_skip = self.D_skip[None, :, None]
            for t in range(T):
                vt = v_seq[:, t]
                H = lam_seq[:, t][:, :, None, None] * H + vt.unsqueeze(-1) * b_seq[:, t].unsqueeze(-2)
                o_list.append(torch.matmul(H, q_seq[:, t].unsqueeze(-1)).squeeze(-1) + D_skip * vt)
        elif ct == "gla":
            g_seq = aux_seq["g"]
            b_seq = aux_seq["b"]
            for t in range(T):
                vt = v_seq[:, t]
                H = H * g_seq[:, t][:, :, None, :] + vt.unsqueeze(-1) * b_seq[:, t].unsqueeze(-2)
                o_list.append(torch.matmul(H, q_seq[:, t].unsqueeze(-1)).squeeze(-1))
        elif ct == "gated_deltanet":
            lam_seq = aux_seq["lam"]
            beta_seq = aux_seq["beta"]
            khat_seq = aux_seq["k_hat"]
            for t in range(T):
                lt = lam_seq[:, t].unsqueeze(-1)
                bt = beta_seq[:, t].unsqueeze(-1)
                kt = khat_seq[:, t]
                vt = v_seq[:, t]
                Sk = torch.matmul(H, kt.unsqueeze(-1)).squeeze(-1)
                delta = bt * (vt - lt * Sk)
                H = lt.unsqueeze(-1) * H + delta.unsqueeze(-1) * kt.unsqueeze(-2)
                o_list.append(torch.matmul(H, q_seq[:, t].unsqueeze(-1)).squeeze(-1))
        elif ct == "rwkv7_goose":
            w_seq = aux_seq["w"]
            kap_seq = aux_seq["kap_hat"]
            akap_seq = aux_seq["a"] * kap_seq
            b_seq = aux_seq["b"]
            for t in range(T):
                vt = v_seq[:, t]
                kt = kap_seq[:, t]
                Skap = torch.matmul(H, kt.unsqueeze(-1)).squeeze(-1)
                H = (
                    H * w_seq[:, t][:, :, None, :]
                    - Skap.unsqueeze(-1) * akap_seq[:, t].unsqueeze(-2)
                    + vt.unsqueeze(-1) * b_seq[:, t].unsqueeze(-2)
                )
                o_list.append(torch.matmul(H, q_seq[:, t].unsqueeze(-1)).squeeze(-1))
        elif ct == "mlstm_xlstm":
            assert m_cur is not None and n_cur is not None
            f_seq = aux_seq["f_tilde"]
            i_seq = aux_seq["i_tilde"]
            k_seq = aux_seq["k"]
            for t in range(T):
                ft = f_seq[:, t]
                it = i_seq[:, t]
                kt = k_seq[:, t]
                qt = q_seq[:, t]
                vt = v_seq[:, t]
                m_new = torch.maximum(ft + m_cur, it)
                fp = torch.exp(ft + m_cur - m_new)
                ip = torch.exp(it - m_new)
                H = fp[:, :, None, None] * H + (ip.unsqueeze(-1) * vt).unsqueeze(-1) * kt.unsqueeze(-2)
                n_cur = fp.unsqueeze(-1) * n_cur + ip.unsqueeze(-1) * kt
                m_cur = m_new
                nq = (n_cur * qt).sum(dim=-1, keepdim=True)
                denom = torch.maximum(nq.abs(), torch.exp(-m_cur).unsqueeze(-1))
                o_list.append(torch.matmul(H, qt.unsqueeze(-1)).squeeze(-1) / denom)
        else:
            raise ValueError(ct)

        o_seq = torch.stack(o_list, dim=1)  # [B, T, M, P]
        y_seq = self._output_projection(o_seq, u_seq)

        new_state: Dict[str, torch.Tensor] = {"H": H, "Xi": state["Xi"]}
        if ct == "mlstm_xlstm":
            assert m_cur is not None and n_cur is not None
            new_state["m"] = m_cur
            new_state["n"] = n_cur
        return y_seq, new_state

    @torch.no_grad()
    def forward_online_scan(
        self,
        u_seq: torch.Tensor,
        state: Dict[str, torch.Tensor],
        loss_indices: Optional[torch.Tensor] = None,
        use_lora: bool = True,
        update_xi: bool = True,
    ):
        """Pure no_grad O(1)-RAM scan updating H and Xi, caching H_prev only at loss_indices."""
        B, T, _ = u_seq.shape
        if B != 1:
            raise ValueError(f"forward_online_scan expects batch_size=1, got {B}")

        z_seq = (u_seq @ self.B_r.T) * self.lora_scale  # [1, T, r]
        v_seq = (u_seq @ self.W_v0.T).view(1, T, self.M, self.P)
        if use_lora:
            v_seq = v_seq + (z_seq @ self.A_r.reshape(self.d_inner, self.r).T).view(1, T, self.M, self.P)

        aux_seq = self._compute_gates_and_kq(u_seq)
        q_seq = aux_seq["q"]
        H = state["H"].clone()
        Xi = state["Xi"].clone()
        m_cur = state["m"].clone() if "m" in state else None
        n_cur = state["n"].clone() if "n" in state else None

        o_all = torch.empty((1, T, self.M, self.P), dtype=u_seq.dtype, device=u_seq.device)
        phi_all = torch.empty((1, T, self.M, self.r), dtype=u_seq.dtype, device=u_seq.device) if update_xi else None

        if loss_indices is None:
            loss_list = list(range(T))
        else:
            loss_list = loss_indices.tolist()
        loss_set = set(loss_list)

        H_prev_saved: Dict[int, torch.Tensor] = {}
        m_prev_saved: Dict[int, torch.Tensor] = {}
        n_prev_saved: Dict[int, torch.Tensor] = {}
        ct = self.cell_type

        if ct == "mamba2_ssd":
            lam_seq = aux_seq["lam"]
            b_seq = aux_seq["b"]
            D_skip = self.D_skip[None, :, None]
            for t in range(T):
                if t in loss_set:
                    H_prev_saved[t] = H.clone()
                lt = lam_seq[:, t][:, :, None, None]
                bt = b_seq[:, t]
                qt = q_seq[:, t].unsqueeze(-1)
                vt = v_seq[:, t]
                H = lt * H + vt.unsqueeze(-1) * bt.unsqueeze(-2)
                o_all[:, t] = torch.matmul(H, qt).squeeze(-1) + D_skip * vt
                if update_xi:
                    zt = z_seq[:, t].unsqueeze(1).expand(1, self.M, self.r)
                    Xi = lt * Xi + zt.unsqueeze(-1) * bt.unsqueeze(-2)
                    assert phi_all is not None
                    phi_all[:, t] = torch.matmul(Xi, qt).squeeze(-1) + D_skip * zt
        elif ct == "gla":
            g_seq = aux_seq["g"]
            b_seq = aux_seq["b"]
            for t in range(T):
                if t in loss_set:
                    H_prev_saved[t] = H.clone()
                gt = g_seq[:, t][:, :, None, :]
                bt = b_seq[:, t]
                qt = q_seq[:, t].unsqueeze(-1)
                vt = v_seq[:, t]
                H = H * gt + vt.unsqueeze(-1) * bt.unsqueeze(-2)
                o_all[:, t] = torch.matmul(H, qt).squeeze(-1)
                if update_xi:
                    zt = z_seq[:, t].unsqueeze(1).expand(1, self.M, self.r)
                    Xi = Xi * gt + zt.unsqueeze(-1) * bt.unsqueeze(-2)
                    assert phi_all is not None
                    phi_all[:, t] = torch.matmul(Xi, qt).squeeze(-1)
        elif ct == "gated_deltanet":
            lam_seq = aux_seq["lam"]
            beta_seq = aux_seq["beta"]
            khat_seq = aux_seq["k_hat"]
            for t in range(T):
                if t in loss_set:
                    H_prev_saved[t] = H.clone()
                lt = lam_seq[:, t].unsqueeze(-1)
                bt = beta_seq[:, t].unsqueeze(-1)
                kt = khat_seq[:, t]
                qt = q_seq[:, t].unsqueeze(-1)
                vt = v_seq[:, t]
                Sk = torch.matmul(H, kt.unsqueeze(-1)).squeeze(-1)
                delta = bt * (vt - lt * Sk)
                H = lt.unsqueeze(-1) * H + delta.unsqueeze(-1) * kt.unsqueeze(-2)
                o_all[:, t] = torch.matmul(H, qt).squeeze(-1)
                if update_xi:
                    zt = z_seq[:, t].unsqueeze(1).expand(1, self.M, self.r)
                    Xik = torch.matmul(Xi, kt.unsqueeze(-1)).squeeze(-1)
                    dxi = bt * (zt - lt * Xik)
                    Xi = lt.unsqueeze(-1) * Xi + dxi.unsqueeze(-1) * kt.unsqueeze(-2)
                    assert phi_all is not None
                    phi_all[:, t] = torch.matmul(Xi, qt).squeeze(-1)
        elif ct == "rwkv7_goose":
            w_seq = aux_seq["w"]
            kap_seq = aux_seq["kap_hat"]
            akap_seq = aux_seq["a"] * kap_seq
            b_seq = aux_seq["b"]
            for t in range(T):
                if t in loss_set:
                    H_prev_saved[t] = H.clone()
                wt = w_seq[:, t][:, :, None, :]
                kt = kap_seq[:, t]
                akt = akap_seq[:, t]
                bt = b_seq[:, t]
                qt = q_seq[:, t].unsqueeze(-1)
                vt = v_seq[:, t]
                Skap = torch.matmul(H, kt.unsqueeze(-1)).squeeze(-1)
                H = H * wt - Skap.unsqueeze(-1) * akt.unsqueeze(-2) + vt.unsqueeze(-1) * bt.unsqueeze(-2)
                o_all[:, t] = torch.matmul(H, qt).squeeze(-1)
                if update_xi:
                    zt = z_seq[:, t].unsqueeze(1).expand(1, self.M, self.r)
                    Xikap = torch.matmul(Xi, kt.unsqueeze(-1)).squeeze(-1)
                    Xi = Xi * wt - Xikap.unsqueeze(-1) * akt.unsqueeze(-2) + zt.unsqueeze(-1) * bt.unsqueeze(-2)
                    assert phi_all is not None
                    phi_all[:, t] = torch.matmul(Xi, qt).squeeze(-1)
        elif ct == "mlstm_xlstm":
            assert m_cur is not None and n_cur is not None
            f_seq = aux_seq["f_tilde"]
            i_seq = aux_seq["i_tilde"]
            k_seq = aux_seq["k"]
            for t in range(T):
                if t in loss_set:
                    H_prev_saved[t] = H.clone()
                    m_prev_saved[t] = m_cur.clone()
                    n_prev_saved[t] = n_cur.clone()
                ft = f_seq[:, t]
                it = i_seq[:, t]
                kt = k_seq[:, t]
                qt = q_seq[:, t]
                vt = v_seq[:, t]
                m_new = torch.maximum(ft + m_cur, it)
                fp = torch.exp(ft + m_cur - m_new)
                ip = torch.exp(it - m_new)
                H = fp[:, :, None, None] * H + (ip.unsqueeze(-1) * vt).unsqueeze(-1) * kt.unsqueeze(-2)
                n_cur = fp.unsqueeze(-1) * n_cur + ip.unsqueeze(-1) * kt
                m_cur = m_new
                nq = (n_cur * qt).sum(dim=-1, keepdim=True)
                denom = torch.maximum(nq.abs(), torch.exp(-m_cur).unsqueeze(-1))
                o_all[:, t] = torch.matmul(H, qt.unsqueeze(-1)).squeeze(-1) / denom
                if update_xi:
                    zt = z_seq[:, t].unsqueeze(1).expand(1, self.M, self.r)
                    Xi = fp[:, :, None, None] * Xi + (ip.unsqueeze(-1) * zt).unsqueeze(-1) * kt.unsqueeze(-2)
                    assert phi_all is not None
                    phi_all[:, t] = torch.matmul(Xi, qt.unsqueeze(-1)).squeeze(-1) / denom
        else:
            raise ValueError(ct)

        y_all = self._output_projection(o_all, u_seq)

        # Mean-field per-head scalar gain for optional 1-hop cross-layer Psi_t
        if self.use_output_block:
            og = F.silu(u_seq @ self.W_og.T + self.b_og)  # [1, T, d_inner]
            gated = o_all.reshape(1, T, self.d_inner) * og
            og_h = og.view(1, T, self.M, self.P).mean(dim=-1)
            rms_out = torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            c_out = og_h * rms_out  # [1, T, M]
        else:
            c_out = torch.ones((1, T, self.M), dtype=u_seq.dtype, device=u_seq.device)

        new_state: Dict[str, torch.Tensor] = {"H": H, "Xi": Xi}
        if ct == "mlstm_xlstm":
            assert m_cur is not None and n_cur is not None
            new_state["m"] = m_cur
            new_state["n"] = n_cur

        if len(loss_list) > 0:
            prev_batch: Dict[str, torch.Tensor] = {
                "H": torch.cat([H_prev_saved[t] for t in loss_list], dim=0),
            }
            if ct == "mlstm_xlstm":
                prev_batch["m"] = torch.cat([m_prev_saved[t] for t in loss_list], dim=0)
                prev_batch["n"] = torch.cat([n_prev_saved[t] for t in loss_list], dim=0)
        else:
            prev_batch = {"H": torch.empty((0, self.M, self.P, self.k), dtype=u_seq.dtype, device=u_seq.device)}
            if ct == "mlstm_xlstm":
                prev_batch["m"] = torch.empty((0, self.M), dtype=u_seq.dtype, device=u_seq.device)
                prev_batch["n"] = torch.empty((0, self.M, self.k), dtype=u_seq.dtype, device=u_seq.device)

        return y_all, new_state, phi_all, prev_batch, aux_seq, c_out

    def single_step_spatial(
        self,
        u_batch: torch.Tensor,
        state_prev_batch: Dict[str, torch.Tensor],
        use_lora: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable single-step spatial forward across N independent detached steps [N, d_model]."""
        N = u_batch.shape[0]
        z = (u_batch @ self.B_r.T) * self.lora_scale
        v = (u_batch @ self.W_v0.T).view(N, self.M, self.P)
        if use_lora:
            v = v + (z @ self.A_r.reshape(self.d_inner, self.r).T).view(N, self.M, self.P)

        aux = self._compute_gates_and_kq(u_batch)
        H_new, m_new, n_new = self.apply_right_action(
            state_prev_batch["H"],
            v,
            aux,
            m_prev=state_prev_batch.get("m"),
            n_prev=state_prev_batch.get("n"),
        )
        o_raw = self._readout_tensor(H_new, v, aux["q"], n_new=n_new, m_new=m_new)
        y = self._output_projection(o_raw, u_batch)
        return y, o_raw


class Mamba2SSDCell(RightActionCell):
    def __init__(self, **kwargs):
        kwargs.pop("cell_type", None)
        super().__init__(cell_type="mamba2_ssd", **kwargs)


class GLACell(RightActionCell):
    def __init__(self, **kwargs):
        kwargs.pop("cell_type", None)
        super().__init__(cell_type="gla", **kwargs)


class GatedDeltaNetCell(RightActionCell):
    def __init__(self, **kwargs):
        kwargs.pop("cell_type", None)
        super().__init__(cell_type="gated_deltanet", **kwargs)


class RWKV7Cell(RightActionCell):
    def __init__(self, **kwargs):
        kwargs.pop("cell_type", None)
        super().__init__(cell_type="rwkv7_goose", **kwargs)


class mLSTMCell(RightActionCell):
    def __init__(self, **kwargs):
        kwargs.pop("cell_type", None)
        super().__init__(cell_type="mlstm_xlstm", **kwargs)


_CELL_CLASS_MAP = {
    "mamba2_ssd": Mamba2SSDCell,
    "gla": GLACell,
    "gated_deltanet": GatedDeltaNetCell,
    "rwkv7_goose": RWKV7Cell,
    "mlstm_xlstm": mLSTMCell,
}


def build_right_action_cell(cell_type: str, **kwargs) -> RightActionCell:
    ct = canonical_cell_type(cell_type)
    return _CELL_CLASS_MAP[ct](**kwargs)


class RightActionBlock(nn.Module):
    """Pre-RMSNorm Right-Action block with SiLU output gate and optional GELU MLP + residual."""

    def __init__(
        self,
        cell_type: str,
        d_model: int = 64,
        M: int = 4,
        P: Optional[int] = None,
        k: int = 16,
        r: int = 8,
        alpha: Optional[float] = None,
        freeze_B: bool = True,
        init_A_std: float = 0.0,
        use_output_block: bool = True,
        use_mlp: bool = True,
        mlp_mult: float = 2.0,
        normalize_kq: bool = True,
        dtype: torch.dtype = torch.float32,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.use_mlp = bool(use_mlp)
        self.in_norm_w = nn.Parameter(torch.ones((self.d_model,), dtype=dtype))
        self.cell = build_right_action_cell(
            cell_type=cell_type,
            d_model=d_model,
            M=M,
            P=P,
            k=k,
            r=r,
            alpha=alpha,
            freeze_B=freeze_B,
            init_A_std=init_A_std,
            use_output_block=use_output_block,
            normalize_kq=normalize_kq,
            dtype=dtype,
            seed=seed,
        )

        if self.use_mlp:
            d_ff = max(1, int(round(self.d_model * mlp_mult)))
            g = torch.Generator()
            if seed is not None:
                g.manual_seed(int(seed) + 7919)
            self.mlp_norm_w = nn.Parameter(torch.ones((self.d_model,), dtype=dtype))
            w1 = (torch.randn((d_ff, self.d_model), generator=g, dtype=torch.float64) / math.sqrt(self.d_model)).to(dtype)
            w2 = (torch.randn((self.d_model, d_ff), generator=g, dtype=torch.float64) / math.sqrt(d_ff)).to(dtype)
            self.W_mlp1 = nn.Parameter(w1)
            self.W_mlp2 = nn.Parameter(w2)

    def _apply_mlp(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_mlp:
            return x
        h = rms_norm(x, self.mlp_norm_w)
        return x + (F.gelu(h @ self.W_mlp1.T) @ self.W_mlp2.T)

    def init_state(self, batch_size: int = 1, device=None, dtype=None) -> Dict[str, torch.Tensor]:
        return self.cell.init_state(batch_size=batch_size, device=device, dtype=dtype)

    def detach_state(self, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self.cell.detach_state(state)

    def forward_parallel(
        self,
        x_seq: torch.Tensor,
        state: Optional[Dict[str, torch.Tensor]] = None,
        use_lora: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        u_seq = rms_norm(x_seq, self.in_norm_w)
        y_seq, new_state = self.cell.forward_parallel(u_seq, state=state, use_lora=use_lora)
        x_mid = x_seq + y_seq
        return self._apply_mlp(x_mid), new_state

    def step(
        self,
        x_t: torch.Tensor,
        state: Dict[str, torch.Tensor],
        use_lora: bool = True,
        update_xi: bool = False,
        return_aux: bool = False,
    ):
        u_t = rms_norm(x_t, self.in_norm_w)
        if return_aux:
            y_t, new_state, o_raw, phi_t, aux = self.cell.step(
                u_t, state, use_lora=use_lora, update_xi=update_xi, return_aux=True
            )
            x_out = self._apply_mlp(x_t + y_t)
            return x_out, new_state, o_raw, phi_t, aux, u_t
        y_t, new_state = self.cell.step(u_t, state, use_lora=use_lora, update_xi=update_xi, return_aux=False)
        return self._apply_mlp(x_t + y_t), new_state

    @torch.no_grad()
    def forward_online_scan(
        self,
        x_seq: torch.Tensor,
        state: Dict[str, torch.Tensor],
        loss_indices: Optional[torch.Tensor] = None,
        use_lora: bool = True,
        update_xi: bool = True,
    ):
        u_seq = rms_norm(x_seq, self.in_norm_w)
        y_all, new_state, phi_all, prev_batch, aux_seq, c_out = self.cell.forward_online_scan(
            u_seq, state, loss_indices=loss_indices, use_lora=use_lora, update_xi=update_xi
        )
        x_out = self._apply_mlp(x_seq + y_all)
        return x_out, new_state, phi_all, prev_batch, aux_seq, c_out

    def single_step_spatial(
        self,
        x_batch: torch.Tensor,
        state_prev_batch: Dict[str, torch.Tensor],
        use_lora: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        u_batch = rms_norm(x_batch, self.in_norm_w)
        y, o_raw = self.cell.single_step_spatial(u_batch, state_prev_batch, use_lora=use_lora)
        return self._apply_mlp(x_batch + y), o_raw


class RightActionLM(nn.Module):
    """Multi-layer Right-Action language/sequence model supporting BPTT, TBPTT, d=0, 0-hop Xi, and 1-hop Psi."""

    def __init__(
        self,
        cell_type: str,
        vocab_size: int = 256,
        num_classes: Optional[int] = None,
        n_layers: int = 2,
        d_model: int = 64,
        M: int = 4,
        P: Optional[int] = None,
        k: int = 16,
        r: int = 8,
        alpha: Optional[float] = None,
        freeze_B: bool = True,
        init_A_std: float = 0.0,
        input_mode: str = "token",
        use_output_block: bool = True,
        use_mlp: bool = True,
        mlp_mult: float = 2.0,
        normalize_kq: bool = True,
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
    ):
        super().__init__()
        self.cell_type = canonical_cell_type(cell_type)
        self.n_layers = int(n_layers)
        self.d_model = int(d_model)
        self.M = int(M)
        self.P = int(P) if P is not None else (self.d_model // self.M)
        self.k = int(k)
        self.r = int(r)
        self.alpha = alpha
        self.freeze_B = bool(freeze_B)
        self.input_mode = input_mode
        self.use_mlp = bool(use_mlp)
        self.vocab_size = int(vocab_size)
        self.num_classes = int(num_classes) if num_classes is not None else int(vocab_size)

        g = torch.Generator().manual_seed(int(seed))
        if input_mode == "token":
            self.embed = nn.Embedding(self.vocab_size, self.d_model)
            with torch.no_grad():
                w = (torch.randn((self.vocab_size, self.d_model), generator=g, dtype=torch.float64) * 0.5).to(dtype)
                self.embed.weight.data = w
        elif input_mode == "vec":
            self.in_proj = nn.Linear(self.vocab_size, self.d_model, dtype=dtype)
            with torch.no_grad():
                w = (
                    torch.randn((self.d_model, self.vocab_size), generator=g, dtype=torch.float64)
                    / math.sqrt(self.vocab_size)
                ).to(dtype)
                self.in_proj.weight.copy_(w)
                self.in_proj.bias.zero_()
        else:
            raise ValueError(f"Unsupported input_mode='{input_mode}', expected 'token' or 'vec'")

        self.blocks = nn.ModuleList(
            [
                RightActionBlock(
                    cell_type=self.cell_type,
                    d_model=self.d_model,
                    M=self.M,
                    P=self.P,
                    k=self.k,
                    r=self.r,
                    alpha=self.alpha,
                    freeze_B=self.freeze_B,
                    init_A_std=init_A_std,
                    use_output_block=use_output_block,
                    use_mlp=use_mlp,
                    mlp_mult=mlp_mult,
                    normalize_kq=normalize_kq,
                    dtype=dtype,
                    seed=int(seed) + 101 * (l_idx + 1),
                )
                for l_idx in range(self.n_layers)
            ]
        )

        self.final_norm_w = nn.Parameter(torch.ones((self.d_model,), dtype=dtype))
        self.lm_head = nn.Linear(self.d_model, self.num_classes, dtype=dtype)
        with torch.no_grad():
            w_head = (
                torch.randn((self.num_classes, self.d_model), generator=g, dtype=torch.float64)
                / math.sqrt(self.d_model)
            ).to(dtype)
            self.lm_head.weight.copy_(w_head)
            self.lm_head.bias.zero_()

    def embed_input(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(x) if self.input_mode == "token" else self.in_proj(x)

    def init_states(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict:
        if device is None:
            device = self.final_norm_w.device
        if dtype is None:
            dtype = self.final_norm_w.dtype
        layers = [blk.init_state(batch_size=batch_size, device=device, dtype=dtype) for blk in self.blocks]
        psi_list = [
            torch.zeros((batch_size, self.M, self.M * self.r, self.k), dtype=dtype, device=device)
            for _ in range(max(0, self.n_layers - 1))
        ]
        return {"layers": layers, "Psi": psi_list}

    def detach_states(self, states: Dict) -> Dict:
        return {
            "layers": [blk.detach_state(st) for blk, st in zip(self.blocks, states["layers"])],
            "Psi": [p.detach() for p in states["Psi"]],
        }

    def freeze_base_enable_lora_only(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)
        for blk in self.blocks:
            blk.cell.freeze_base_enable_lora_only()

    def lora_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for blk in self.blocks:
            params.extend(blk.cell.lora_parameters())
        return params

    def reset_lora(self, init_A_std: float = 0.0, seed: Optional[int] = None) -> None:
        for idx, blk in enumerate(self.blocks):
            s = None if seed is None else int(seed) + 37 * idx
            blk.cell.reset_lora(init_A_std=init_A_std, seed=s)

    def forward_parallel(
        self,
        x: torch.Tensor,
        states: Optional[Dict] = None,
        use_lora: bool = True,
    ) -> Tuple[torch.Tensor, Dict]:
        """Full-sequence forward [B, T, ...] -> (logits [B, T, C], new_states)."""
        B = x.shape[0]
        if states is None:
            states = self.init_states(B, device=self.final_norm_w.device, dtype=self.final_norm_w.dtype)
        h = self.embed_input(x)
        new_layers = []
        for blk, st in zip(self.blocks, states["layers"]):
            h, nst = blk.forward_parallel(h, state=st, use_lora=use_lora)
            new_layers.append(nst)
        logits = self.lm_head(rms_norm(h, self.final_norm_w))
        return logits, {"layers": new_layers, "Psi": states["Psi"]}

    def _compute_j_stat(self, layer_idx: int) -> torch.Tensor:
        """Static cross-layer linear value coupling J_stat[m2, p2, m1, p1] from layer l to l+1."""
        blk1 = self.blocks[layer_idx]
        blk2 = self.blocks[layer_idx + 1]
        c1, c2 = blk1.cell, blk2.cell
        W_v2_eff = c2.W_v0 + c2.lora_scale * (c2.A_r.detach().reshape(c2.d_inner, c2.r) @ c2.B_r.detach())
        M, P = self.M, self.P
        mat = (W_v2_eff * blk2.in_norm_w[None, :]) @ c1.W_o
        if c1.use_output_block:
            mat = mat * c1.out_norm_w[None, :]
        return mat.view(M, P, M, P)

    def step_online(
        self,
        x_t: torch.Tensor,
        states: Dict,
        target_t: Optional[torch.Tensor] = None,
        loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        mode: str = "0hop",
        immediate_only: bool = False,
        use_lora: bool = True,
        accumulate_grad: bool = True,
        loss_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, Optional[float], Dict]:
        """Genuine single-timestep O(1)-RAM online step with optional exact gradient accumulation.

        Modes:
          - "0hop"   : exact within-layer Right-Action LoRA-FA trace Xi_t (default)
          - "1hop"   : 0-hop Xi_t plus 1-hop cross-layer Psi_t between adjacent layers
          - "d0"     : immediate single-step gradient only (or set immediate_only=True)
          - "frozen" : inference only (use_lora=False, no gradients)
        """
        if immediate_only:
            mode = "d0"
        if mode == "frozen":
            with torch.no_grad():
                h = self.embed_input(x_t)
                new_layers = []
                for blk, st in zip(self.blocks, states["layers"]):
                    h, nst = blk.step(h, st, use_lora=False, update_xi=False)
                    new_layers.append(nst)
                logits = self.lm_head(rms_norm(h, self.final_norm_w))
                loss_val = None
                if target_t is not None:
                    fn = loss_fn if loss_fn is not None else F.cross_entropy
                    loss_val = float((fn(logits, target_t) * loss_scale).item())
                return logits, loss_val, self.detach_states({"layers": new_layers, "Psi": states["Psi"]})

        update_xi = mode in ("0hop", "1hop")
        use_1hop = mode == "1hop"

        # Detach recurrent states at every step => O(1) memory in T
        det_states = self.detach_states(states)
        h = self.embed_input(x_t).detach()
        new_layers = []
        o_raws: List[torch.Tensor] = []
        phis: List[Optional[torch.Tensor]] = []
        aux_list: List[Dict[str, torch.Tensor]] = []
        h_inputs: List[torch.Tensor] = []
        u_inputs: List[torch.Tensor] = []

        for l_idx, (blk, st) in enumerate(zip(self.blocks, det_states["layers"])):
            h_inputs.append(h)
            h, nst, o_raw, phi_t, aux, u_t = blk.step(
                h, st, use_lora=use_lora, update_xi=update_xi, return_aux=True
            )
            new_layers.append(nst)
            o_raws.append(o_raw)
            phis.append(phi_t)
            aux_list.append(aux)
            u_inputs.append(u_t)

        logits = self.lm_head(rms_norm(h, self.final_norm_w))

        # Update 1-hop Psi_t (strictly-past readout BEFORE step-t write to avoid double-counting)
        new_psi_list = list(det_states["Psi"])
        psi_q_list: List[Optional[torch.Tensor]] = [None] * max(0, self.n_layers - 1)
        if use_1hop and self.n_layers >= 2:
            with torch.no_grad():
                B = logits.shape[0]
                for l_idx in range(self.n_layers - 1):
                    c1 = self.blocks[l_idx].cell
                    c2 = self.blocks[l_idx + 1].cell
                    aux2_d = {kk: vv.detach() for kk, vv in aux_list[l_idx + 1].items()}
                    m2_prev = det_states["layers"][l_idx + 1].get("m")
                    Psi_past = c2.apply_right_transition_only(det_states["Psi"][l_idx], aux2_d, m_prev=m2_prev)
                    psi_q = torch.matmul(Psi_past, aux2_d["q"].unsqueeze(-1)).squeeze(-1).view(B, self.M, self.M, self.r)
                    if self.cell_type == "mlstm_xlstm":
                        n2_new = new_layers[l_idx + 1]["n"].detach()
                        m2_new = new_layers[l_idx + 1]["m"].detach()
                        nq2 = (n2_new * aux2_d["q"]).sum(dim=-1, keepdim=True)
                        denom2 = torch.maximum(nq2.abs(), torch.exp(-m2_new).unsqueeze(-1))
                        psi_q = psi_q / denom2.unsqueeze(-1)
                    psi_q_list[l_idx] = psi_q

                    # Mean-field scalar scale c_scale from layer l to layer l+1
                    if c1.use_output_block:
                        og1 = F.silu(u_inputs[l_idx].detach() @ c1.W_og.T + c1.b_og)
                        gated1 = o_raws[l_idx].detach().reshape(B, c1.d_inner) * og1
                        rms1 = torch.rsqrt(gated1.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                        c_out1 = og1.view(B, self.M, self.P).mean(dim=-1) * rms1
                    else:
                        c_out1 = torch.ones((B, self.M), dtype=logits.dtype, device=logits.device)
                    rms2 = torch.rsqrt(h_inputs[l_idx + 1].detach().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    c_scale = c_out1 * rms2  # [B, M]
                    phi1_d = phis[l_idx]
                    assert phi1_d is not None
                    phi1_sc = (c_scale.unsqueeze(-1) * phi1_d.detach()).reshape(B, 1, self.M * self.r).expand(
                        B, self.M, self.M * self.r
                    )
                    Psi_new, _, _ = c2.apply_right_action(det_states["Psi"][l_idx], phi1_sc, aux2_d, m_prev=m2_prev)
                    new_psi_list[l_idx] = Psi_new

        loss_val = None
        if target_t is not None:
            fn = loss_fn if loss_fn is not None else F.cross_entropy
            loss = fn(logits, target_t) * loss_scale
            loss_val = float(loss.item())

            if accumulate_grad:
                if mode == "d0":
                    params = self.lora_parameters()
                    grads = torch.autograd.grad(loss, params, allow_unused=True)
                    for p, g in zip(params, grads):
                        if g is not None:
                            if p.grad is None:
                                p.grad = g.detach().clone()
                            else:
                                p.grad.add_(g.detach())
                else:
                    # Single-step spatial gradient dL_t / do_raw_l
                    b_params = [blk.cell.B_r for blk in self.blocks if not blk.cell.freeze_B and blk.cell.B_r.requires_grad]
                    targets_grad = list(o_raws) + b_params
                    grads = torch.autograd.grad(loss, targets_grad, allow_unused=True)
                    g_o_list = grads[: self.n_layers]
                    g_b_list = grads[self.n_layers :]

                    for l_idx, blk in enumerate(self.blocks):
                        g_o = g_o_list[l_idx]
                        phi_l = phis[l_idx]
                        if g_o is not None and phi_l is not None:
                            g_ar = torch.einsum("bmp,bmr->mpr", g_o.detach(), phi_l.detach())
                            if blk.cell.A_r.grad is None:
                                blk.cell.A_r.grad = g_ar.clone()
                            else:
                                blk.cell.A_r.grad.add_(g_ar)

                    if use_1hop and self.n_layers >= 2:
                        with torch.no_grad():
                            for l_idx in range(self.n_layers - 1):
                                g_o2 = g_o_list[l_idx + 1]
                                psi_q = psi_q_list[l_idx]
                                if g_o2 is not None and psi_q is not None:
                                    J_stat = self._compute_j_stat(l_idx)
                                    g_back = torch.einsum("bmp,mpnq->bmnq", g_o2.detach(), J_stat)
                                    g_extra = torch.einsum("bmnq,bmnr->nqr", g_back, psi_q)
                                    a1 = self.blocks[l_idx].cell.A_r
                                    if a1.grad is None:
                                        a1.grad = g_extra.clone()
                                    else:
                                        a1.grad.add_(g_extra)

                    for bp, gb in zip(b_params, g_b_list):
                        if gb is not None:
                            if bp.grad is None:
                                bp.grad = gb.detach().clone()
                            else:
                                bp.grad.add_(gb.detach())

        return logits.detach(), loss_val, self.detach_states({"layers": new_layers, "Psi": new_psi_list})

    def online_chunk_grad(
        self,
        x_seq: torch.Tensor,
        targets: torch.Tensor,
        loss_mask: torch.Tensor,
        states: Dict,
        mode: str = "0hop",
        tbptt_window: int = 16,
        right_aligned: bool = True,
        loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, float, Dict]:
        """Fast sequence driver for all adaptation modes (exact parity with step_online).

        Modes: "frozen", "d0", "0hop", "1hop", "tbptt", "full_bptt".
        """
        B, T = x_seq.shape[0], x_seq.shape[1]
        if B != 1:
            raise ValueError(f"online_chunk_grad expects batch_size=1, got {B}")
        fn = loss_fn if loss_fn is not None else F.cross_entropy
        n_loss = int(loss_mask.sum().item())

        for p in self.lora_parameters():
            p.grad = None

        if mode == "frozen":
            with torch.no_grad():
                logits, new_states = self.forward_parallel(x_seq, states=self.detach_states(states), use_lora=False)
                loss_val = float(fn(logits[loss_mask], targets[loss_mask]).item()) if n_loss > 0 else 0.0
            return logits.detach(), loss_val, self.detach_states(new_states)

        if mode == "full_bptt":
            logits, new_states = self.forward_parallel(x_seq, states=self.detach_states(states), use_lora=True)
            if n_loss > 0:
                loss = fn(logits[loss_mask], targets[loss_mask])
                loss.backward()
                loss_val = float(loss.item())
            else:
                loss_val = 0.0
            return logits.detach(), loss_val, self.detach_states(new_states)

        if mode == "tbptt":
            w = max(1, int(tbptt_window))
            cur_states = self.detach_states(states)
            logits_list: List[torch.Tensor] = []
            loss_sum = 0.0
            params = self.lora_parameters()
            g_acc = [torch.zeros_like(p) for p in params]

            # Build chunk boundaries (right-aligned avoids trailing T % w truncation artifact)
            bounds: List[Tuple[int, int]] = []
            if right_aligned and (T % w != 0):
                rem = T % w
                bounds.append((0, rem))
                for s in range(rem, T, w):
                    bounds.append((s, min(T, s + w)))
            else:
                for s in range(0, T, w):
                    bounds.append((s, min(T, s + w)))

            for start, end in bounds:
                cur_states = self.detach_states(cur_states)
                seg_logits, cur_states = self.forward_parallel(x_seq[:, start:end], states=cur_states, use_lora=True)
                logits_list.append(seg_logits.detach())
                seg_mask = loss_mask[:, start:end]
                seg_n = int(seg_mask.sum().item())
                if seg_n > 0:
                    seg_loss = fn(seg_logits[seg_mask], targets[:, start:end][seg_mask]) * (float(seg_n) / float(n_loss))
                    loss_sum += float(seg_loss.item())
                    grads = torch.autograd.grad(seg_loss, params, allow_unused=True)
                    for idx, g in enumerate(grads):
                        if g is not None:
                            g_acc[idx].add_(g.detach())

            for p, g in zip(params, g_acc):
                p.grad = g
            return torch.cat(logits_list, dim=1), loss_sum, self.detach_states(cur_states)

        if mode in ("d0", "0hop", "1hop"):
            use_xi = mode in ("0hop", "1hop")
            use_1hop = mode == "1hop"
            loss_idx = torch.nonzero(loss_mask[0], as_tuple=False).squeeze(-1)

            with torch.no_grad():
                h_cur = self.embed_input(x_seq)  # [1, T, D]
                h_in_layers: List[torch.Tensor] = []
                new_layers: List[Dict[str, torch.Tensor]] = []
                phi_layers: List[Optional[torch.Tensor]] = []
                prev_batches: List[Dict[str, torch.Tensor]] = []
                aux_layers: List[Dict[str, torch.Tensor]] = []
                c_out_layers: List[torch.Tensor] = []

                for blk, st in zip(self.blocks, states["layers"]):
                    h_in_layers.append(h_cur)
                    h_cur, nst, phi_all, prev_b, aux_s, c_out = blk.forward_online_scan(
                        h_cur, st, loss_indices=loss_idx, use_lora=True, update_xi=use_xi
                    )
                    new_layers.append(nst)
                    phi_layers.append(phi_all)
                    prev_batches.append(prev_b)
                    aux_layers.append(aux_s)
                    c_out_layers.append(c_out)

                logits_all = self.lm_head(rms_norm(h_cur, self.final_norm_w))

            new_psi_list = [p.detach() for p in states["Psi"]]
            psi_q_loss_list: List[Optional[torch.Tensor]] = [None] * max(0, self.n_layers - 1)
            if use_1hop and self.n_layers >= 2:
                with torch.no_grad():
                    loss_list = loss_idx.tolist()
                    loss_set = set(loss_list)
                    for l_idx in range(self.n_layers - 1):
                        c2 = self.blocks[l_idx + 1].cell
                        Psi = new_psi_list[l_idx].clone()
                        rms2_inv = torch.rsqrt(h_in_layers[l_idx + 1].pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                        c_scale = c_out_layers[l_idx] * rms2_inv  # [1, T, M]
                        phi1_all = phi_layers[l_idx]
                        assert phi1_all is not None
                        phi1_sc = (c_scale.unsqueeze(-1) * phi1_all).reshape(1, T, self.M * self.r)
                        aux2_seq = aux_layers[l_idx + 1]
                        m2_cur = states["layers"][l_idx + 1].get("m")
                        n2_cur = states["layers"][l_idx + 1].get("n")
                        psi_saved: Dict[int, torch.Tensor] = {}

                        for t in range(T):
                            aux2_t = {kk: vv[:, t] for kk, vv in aux2_seq.items()}
                            Psi_past = c2.apply_right_transition_only(Psi, aux2_t, m_prev=m2_cur)
                            m2_next = m2_cur
                            n2_next = n2_cur
                            if self.cell_type == "mlstm_xlstm":
                                assert m2_cur is not None and n2_cur is not None
                                m2_next = torch.maximum(aux2_t["f_tilde"] + m2_cur, aux2_t["i_tilde"])
                                fp = torch.exp(aux2_t["f_tilde"] + m2_cur - m2_next)
                                ip = torch.exp(aux2_t["i_tilde"] - m2_next)
                                n2_next = fp.unsqueeze(-1) * n2_cur + ip.unsqueeze(-1) * aux2_t["k"]
                            if t in loss_set:
                                pq = torch.matmul(Psi_past, aux2_t["q"].unsqueeze(-1)).squeeze(-1).view(
                                    1, self.M, self.M, self.r
                                )
                                if self.cell_type == "mlstm_xlstm":
                                    assert n2_next is not None and m2_next is not None
                                    nq2 = (n2_next * aux2_t["q"]).sum(dim=-1, keepdim=True)
                                    denom2 = torch.maximum(nq2.abs(), torch.exp(-m2_next).unsqueeze(-1))
                                    pq = pq / denom2.unsqueeze(-1)
                                psi_saved[t] = pq
                            w_in = phi1_sc[:, t].unsqueeze(1).expand(1, self.M, self.M * self.r)
                            Psi, _, _ = c2.apply_right_action(Psi, w_in, aux2_t, m_prev=m2_cur)
                            m2_cur = m2_next
                            n2_cur = n2_next

                        new_psi_list[l_idx] = Psi
                        if n_loss > 0:
                            psi_q_loss_list[l_idx] = torch.cat([psi_saved[t] for t in loss_list], dim=0)

            if n_loss == 0:
                for p in self.lora_parameters():
                    p.grad = torch.zeros_like(p)
                return logits_all, 0.0, self.detach_states({"layers": new_layers, "Psi": new_psi_list})

            # One vectorized single-step spatial forward+backward across all N_loss detached steps
            h_b = h_in_layers[0][0, loss_idx].detach()
            y_b = targets[0, loss_idx]
            o_raw_b_list: List[torch.Tensor] = []
            for blk, prev_b in zip(self.blocks, prev_batches):
                h_b, o_b = blk.single_step_spatial(h_b, prev_b, use_lora=True)
                o_raw_b_list.append(o_b)
            logits_b = self.lm_head(rms_norm(h_b, self.final_norm_w))
            loss = fn(logits_b, y_b)
            loss_val = float(loss.item())

            if mode == "d0":
                params = self.lora_parameters()
                grads = torch.autograd.grad(loss, params, allow_unused=True)
                for p, g in zip(params, grads):
                    p.grad = g.detach().clone() if g is not None else torch.zeros_like(p)
            else:
                b_params = [blk.cell.B_r for blk in self.blocks if not blk.cell.freeze_B and blk.cell.B_r.requires_grad]
                grads = torch.autograd.grad(loss, o_raw_b_list + b_params, allow_unused=True)
                g_o_list = grads[: self.n_layers]
                g_b_list = grads[self.n_layers :]

                g_ar_list: List[torch.Tensor] = []
                for l_idx, blk in enumerate(self.blocks):
                    g_o = g_o_list[l_idx]
                    phi_all = phi_layers[l_idx]
                    if g_o is not None and phi_all is not None:
                        phi_b = phi_all[0, loss_idx]
                        g_ar = torch.einsum("nmp,nmr->mpr", g_o.detach(), phi_b)
                    else:
                        g_ar = torch.zeros_like(blk.cell.A_r)
                    g_ar_list.append(g_ar)

                if use_1hop and self.n_layers >= 2:
                    with torch.no_grad():
                        for l_idx in range(self.n_layers - 1):
                            g_o2 = g_o_list[l_idx + 1]
                            psi_q = psi_q_loss_list[l_idx]
                            if g_o2 is not None and psi_q is not None:
                                J_stat = self._compute_j_stat(l_idx)
                                g_back = torch.einsum("nmp,mpkq->nmkq", g_o2.detach(), J_stat)
                                g_ar_list[l_idx] = g_ar_list[l_idx] + torch.einsum("nmkq,nmkr->kqr", g_back, psi_q)

                for blk, g_ar in zip(self.blocks, g_ar_list):
                    blk.cell.A_r.grad = g_ar
                for bp, gb in zip(b_params, g_b_list):
                    bp.grad = gb.detach().clone() if gb is not None else torch.zeros_like(bp)

            return logits_all, loss_val, self.detach_states({"layers": new_layers, "Psi": new_psi_list})

        raise ValueError(f"Unsupported mode='{mode}'")

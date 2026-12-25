"""Python ctypes bindings for the C++17 AVX2 Right-Action Online LoRA-FA trace kernel."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Optional

import torch

_CSRC_DIR = Path(__file__).resolve().parents[2] / "csrc"
_LIB = None


def _resolve_lib_path(stem: str = "rightlora_avx2_kernel") -> Path:
    exts = (".dll", ".so", ".dylib") if sys.platform == "win32" else (".so", ".dylib", ".dll")
    for ext in exts:
        p = _CSRC_DIR / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Compiled C++ kernel '{stem}' not found in {_CSRC_DIR} (checked {exts})."
    )


def is_cpp_available() -> bool:
    """Return True if the compiled rightlora_avx2_kernel shared library is available."""
    try:
        _resolve_lib_path()
        return True
    except FileNotFoundError:
        return False


def _get_lib():
    global _LIB
    if _LIB is None:
        lib_path = _resolve_lib_path("rightlora_avx2_kernel")
        _LIB = (
            ctypes.CDLL(str(lib_path), winmode=0)
            if sys.platform == "win32"
            else ctypes.CDLL(str(lib_path))
        )

        # step_mamba2_xi(M, r, k, Xi, z, lam, b, q, D_skip, phi_out)
        _LIB.step_mamba2_xi.restype = None
        _LIB.step_mamba2_xi.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 7

        # scan_mamba2_xi(T, M, r, k, Xi, z_seq, lam_seq, b_seq, q_seq, D_skip, phi_seq_out)
        _LIB.scan_mamba2_xi.restype = None
        _LIB.scan_mamba2_xi.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 7

        # scan_mamba2_xi_lazy(T, M, r, k, Xi, z_act, lam_act, b_act, q_act, D_skip, log_a_idle, active_steps, n_active, phi_act_out)
        _LIB.scan_mamba2_xi_lazy.restype = None
        _LIB.scan_mamba2_xi_lazy.argtypes = (
            [ctypes.c_int] * 4
            + [ctypes.c_void_p] * 8
            + [ctypes.c_int, ctypes.c_void_p]
        )

        # step_gla_xi(M, r, k, Xi, z, g, b, q, phi_out)
        _LIB.step_gla_xi.restype = None
        _LIB.step_gla_xi.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6

        # scan_gla_xi(T, M, r, k, Xi, z_seq, g_seq, b_seq, q_seq, phi_seq_out)
        _LIB.scan_gla_xi.restype = None
        _LIB.scan_gla_xi.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 6

        # step_gdn_xi(M, r, k, Xi, z, lam, beta, k_hat, q, phi_out)
        _LIB.step_gdn_xi.restype = None
        _LIB.step_gdn_xi.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 7

        # scan_gdn_xi(T, M, r, k, Xi, z_seq, lam_seq, beta_seq, khat_seq, q_seq, phi_seq_out)
        _LIB.scan_gdn_xi.restype = None
        _LIB.scan_gdn_xi.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 7

        # step_rwkv7_xi(M, r, k, Xi, z, w, kap_hat, a, b, q, phi_out)
        _LIB.step_rwkv7_xi.restype = None
        _LIB.step_rwkv7_xi.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 8

        # scan_rwkv7_xi(T, M, r, k, Xi, z_seq, w_seq, kap_seq, a_seq, b_seq, q_seq, phi_seq_out)
        _LIB.scan_rwkv7_xi.restype = None
        _LIB.scan_rwkv7_xi.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 8

        # accum_lora_grad(M, P, r, g_o, phi, grad_A_r)
        _LIB.accum_lora_grad.restype = None
        _LIB.accum_lora_grad.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3

    return _LIB


def _check_f32_cpu(t: torch.Tensor, name: str) -> torch.Tensor:
    if t.device.type != "cpu":
        raise ValueError(f"{name} must be on CPU for C++ AVX2 kernel, got {t.device}")
    if t.dtype != torch.float32:
        t = t.to(torch.float32)
    if not t.is_contiguous():
        t = t.contiguous()
    return t


def step_mamba2_xi_cpp(
    Xi: torch.Tensor,
    z: torch.Tensor,
    lam: torch.Tensor,
    b: torch.Tensor,
    q: torch.Tensor,
    D_skip: Optional[torch.Tensor] = None,
    phi_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-place batch-1 Mamba-2 Xi_t update + phi_t readout via AVX2 kernel.

    Xi: [M, r, k] (or [1, M, r, k]), float32 CPU contiguous (modified in-place).
    """
    lib = _get_lib()
    unbatched = Xi.dim() == 3
    Xi_v = Xi if unbatched else Xi.squeeze(0)
    assert Xi_v.dtype == torch.float32 and Xi_v.is_contiguous() and Xi_v.device.type == "cpu"
    M, r, k = Xi_v.shape

    z_c = _check_f32_cpu(z.reshape(r), "z")
    lam_c = _check_f32_cpu(lam.reshape(M), "lam")
    b_c = _check_f32_cpu(b.reshape(M, k), "b")
    q_c = _check_f32_cpu(q.reshape(M, k), "q")
    d_ptr = _check_f32_cpu(D_skip.reshape(M), "D_skip").data_ptr() if D_skip is not None else 0

    if phi_out is None:
        phi_buf = torch.empty((M, r), dtype=torch.float32)
    else:
        phi_buf = phi_out if phi_out.dim() == 2 else phi_out.squeeze(0)
        assert phi_buf.dtype == torch.float32 and phi_buf.is_contiguous()

    lib.step_mamba2_xi(
        M, r, k,
        Xi_v.data_ptr(), z_c.data_ptr(), lam_c.data_ptr(),
        b_c.data_ptr(), q_c.data_ptr(), d_ptr, phi_buf.data_ptr(),
    )
    return phi_buf if unbatched else phi_buf.unsqueeze(0)


def scan_mamba2_xi_cpp(
    Xi: torch.Tensor,
    z_seq: torch.Tensor,
    lam_seq: torch.Tensor,
    b_seq: torch.Tensor,
    q_seq: torch.Tensor,
    D_skip: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-place T-step batch-1 Mamba-2 Xi_t scan via AVX2 kernel. Returns phi_seq [T, M, r]."""
    lib = _get_lib()
    Xi_v = Xi if Xi.dim() == 3 else Xi.squeeze(0)
    assert Xi_v.dtype == torch.float32 and Xi_v.is_contiguous() and Xi_v.device.type == "cpu"
    M, r, k = Xi_v.shape
    T = int(z_seq.shape[0])

    z_c = _check_f32_cpu(z_seq.reshape(T, r), "z_seq")
    lam_c = _check_f32_cpu(lam_seq.reshape(T, M), "lam_seq")
    b_c = _check_f32_cpu(b_seq.reshape(T, M, k), "b_seq")
    q_c = _check_f32_cpu(q_seq.reshape(T, M, k), "q_seq")
    d_ptr = _check_f32_cpu(D_skip.reshape(M), "D_skip").data_ptr() if D_skip is not None else 0
    phi_seq = torch.empty((T, M, r), dtype=torch.float32)

    lib.scan_mamba2_xi(
        T, M, r, k,
        Xi_v.data_ptr(), z_c.data_ptr(), lam_c.data_ptr(),
        b_c.data_ptr(), q_c.data_ptr(), d_ptr, phi_seq.data_ptr(),
    )
    return phi_seq


def scan_mamba2_xi_lazy_cpp(
    T: int,
    Xi: torch.Tensor,
    z_active: torch.Tensor,
    lam_active: torch.Tensor,
    b_active: torch.Tensor,
    q_active: torch.Tensor,
    log_alpha_idle: torch.Tensor,
    active_steps: torch.Tensor,
    D_skip: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact closed-form lazy event-skipping Mamba-2 Xi_t scan via AVX2 kernel.

    Returns phi_active [n_active, M, r] and updates Xi in-place to exact state at t = T - 1.
    """
    lib = _get_lib()
    Xi_v = Xi if Xi.dim() == 3 else Xi.squeeze(0)
    assert Xi_v.dtype == torch.float32 and Xi_v.is_contiguous() and Xi_v.device.type == "cpu"
    M, r, k = Xi_v.shape
    n_active = int(active_steps.numel())

    z_c = _check_f32_cpu(z_active.reshape(n_active, r), "z_active")
    lam_c = _check_f32_cpu(lam_active.reshape(n_active, M), "lam_active")
    b_c = _check_f32_cpu(b_active.reshape(n_active, M, k), "b_active")
    q_c = _check_f32_cpu(q_active.reshape(n_active, M, k), "q_active")
    log_a_c = _check_f32_cpu(log_alpha_idle.reshape(M), "log_alpha_idle")
    steps_c = active_steps.to(dtype=torch.int32, device="cpu").contiguous()
    d_ptr = _check_f32_cpu(D_skip.reshape(M), "D_skip").data_ptr() if D_skip is not None else 0
    phi_act = torch.empty((n_active, M, r), dtype=torch.float32)

    lib.scan_mamba2_xi_lazy(
        int(T), M, r, k,
        Xi_v.data_ptr(), z_c.data_ptr(), lam_c.data_ptr(),
        b_c.data_ptr(), q_c.data_ptr(), d_ptr, log_a_c.data_ptr(),
        steps_c.data_ptr(), n_active, phi_act.data_ptr(),
    )
    return phi_act


def step_gla_xi_cpp(
    Xi: torch.Tensor,
    z: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    q: torch.Tensor,
    phi_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-place batch-1 GLA Xi_t update + phi_t readout via AVX2 kernel."""
    lib = _get_lib()
    unbatched = Xi.dim() == 3
    Xi_v = Xi if unbatched else Xi.squeeze(0)
    assert Xi_v.dtype == torch.float32 and Xi_v.is_contiguous() and Xi_v.device.type == "cpu"
    M, r, k = Xi_v.shape

    z_c = _check_f32_cpu(z.reshape(r), "z")
    g_c = _check_f32_cpu(g.reshape(M, k), "g")
    b_c = _check_f32_cpu(b.reshape(M, k), "b")
    q_c = _check_f32_cpu(q.reshape(M, k), "q")

    if phi_out is None:
        phi_buf = torch.empty((M, r), dtype=torch.float32)
    else:
        phi_buf = phi_out if phi_out.dim() == 2 else phi_out.squeeze(0)
        assert phi_buf.dtype == torch.float32 and phi_buf.is_contiguous()

    lib.step_gla_xi(
        M, r, k,
        Xi_v.data_ptr(), z_c.data_ptr(), g_c.data_ptr(),
        b_c.data_ptr(), q_c.data_ptr(), phi_buf.data_ptr(),
    )
    return phi_buf if unbatched else phi_buf.unsqueeze(0)


def scan_gla_xi_cpp(
    Xi: torch.Tensor,
    z_seq: torch.Tensor,
    g_seq: torch.Tensor,
    b_seq: torch.Tensor,
    q_seq: torch.Tensor,
) -> torch.Tensor:
    """In-place T-step batch-1 GLA Xi_t scan via AVX2 kernel. Returns phi_seq [T, M, r]."""
    lib = _get_lib()
    Xi_v = Xi if Xi.dim() == 3 else Xi.squeeze(0)
    assert Xi_v.dtype == torch.float32 and Xi_v.is_contiguous() and Xi_v.device.type == "cpu"
    M, r, k = Xi_v.shape
    T = int(z_seq.shape[0])

    z_c = _check_f32_cpu(z_seq.reshape(T, r), "z_seq")
    g_c = _check_f32_cpu(g_seq.reshape(T, M, k), "g_seq")
    b_c = _check_f32_cpu(b_seq.reshape(T, M, k), "b_seq")
    q_c = _check_f32_cpu(q_seq.reshape(T, M, k), "q_seq")
    phi_seq = torch.empty((T, M, r), dtype=torch.float32)

    lib.scan_gla_xi(
        T, M, r, k,
        Xi_v.data_ptr(), z_c.data_ptr(), g_c.data_ptr(),
        b_c.data_ptr(), q_c.data_ptr(), phi_seq.data_ptr(),
    )
    return phi_seq


def step_gdn_xi_cpp(
    Xi: torch.Tensor,
    z: torch.Tensor,
    lam: torch.Tensor,
    beta: torch.Tensor,
    k_hat: torch.Tensor,
    q: torch.Tensor,
    phi_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-place batch-1 Gated DeltaNet O(r*k) rank-1 Householder Xi_t update + phi_t readout."""
    lib = _get_lib()
    unbatched = Xi.dim() == 3
    Xi_v = Xi if unbatched else Xi.squeeze(0)
    assert Xi_v.dtype == torch.float32 and Xi_v.is_contiguous() and Xi_v.device.type == "cpu"
    M, r, k = Xi_v.shape

    z_c = _check_f32_cpu(z.reshape(r), "z")
    lam_c = _check_f32_cpu(lam.reshape(M), "lam")
    beta_c = _check_f32_cpu(beta.reshape(M), "beta")
    khat_c = _check_f32_cpu(k_hat.reshape(M, k), "k_hat")
    q_c = _check_f32_cpu(q.reshape(M, k), "q")

    if phi_out is None:
        phi_buf = torch.empty((M, r), dtype=torch.float32)
    else:
        phi_buf = phi_out if phi_out.dim() == 2 else phi_out.squeeze(0)
        assert phi_buf.dtype == torch.float32 and phi_buf.is_contiguous()

    lib.step_gdn_xi(
        M, r, k,
        Xi_v.data_ptr(), z_c.data_ptr(), lam_c.data_ptr(),
        beta_c.data_ptr(), khat_c.data_ptr(), q_c.data_ptr(), phi_buf.data_ptr(),
    )
    return phi_buf if unbatched else phi_buf.unsqueeze(0)


def scan_gdn_xi_cpp(
    Xi: torch.Tensor,
    z_seq: torch.Tensor,
    lam_seq: torch.Tensor,
    beta_seq: torch.Tensor,
    khat_seq: torch.Tensor,
    q_seq: torch.Tensor,
) -> torch.Tensor:
    """In-place T-step batch-1 Gated DeltaNet Xi_t scan via AVX2 kernel. Returns phi_seq [T, M, r]."""
    lib = _get_lib()
    Xi_v = Xi if Xi.dim() == 3 else Xi.squeeze(0)
    assert Xi_v.dtype == torch.float32 and Xi_v.is_contiguous() and Xi_v.device.type == "cpu"
    M, r, k = Xi_v.shape
    T = int(z_seq.shape[0])

    z_c = _check_f32_cpu(z_seq.reshape(T, r), "z_seq")
    lam_c = _check_f32_cpu(lam_seq.reshape(T, M), "lam_seq")
    beta_c = _check_f32_cpu(beta_seq.reshape(T, M), "beta_seq")
    khat_c = _check_f32_cpu(khat_seq.reshape(T, M, k), "khat_seq")
    q_c = _check_f32_cpu(q_seq.reshape(T, M, k), "q_seq")
    phi_seq = torch.empty((T, M, r), dtype=torch.float32)

    lib.scan_gdn_xi(
        T, M, r, k,
        Xi_v.data_ptr(), z_c.data_ptr(), lam_c.data_ptr(),
        beta_c.data_ptr(), khat_c.data_ptr(), q_c.data_ptr(), phi_seq.data_ptr(),
    )
    return phi_seq


def step_rwkv7_xi_cpp(
    Xi: torch.Tensor,
    z: torch.Tensor,
    w: torch.Tensor,
    kap_hat: torch.Tensor,
    a: Optional[torch.Tensor],
    b: torch.Tensor,
    q: torch.Tensor,
    phi_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-place batch-1 RWKV-7 O(r*k) diag-minus-rank-1 Xi_t update + phi_t readout."""
    lib = _get_lib()
    unbatched = Xi.dim() == 3
    Xi_v = Xi if unbatched else Xi.squeeze(0)
    assert Xi_v.dtype == torch.float32 and Xi_v.is_contiguous() and Xi_v.device.type == "cpu"
    M, r, k = Xi_v.shape

    z_c = _check_f32_cpu(z.reshape(r), "z")
    w_c = _check_f32_cpu(w.reshape(M, k), "w")
    kap_c = _check_f32_cpu(kap_hat.reshape(M, k), "kap_hat")
    a_ptr = _check_f32_cpu(a.reshape(M, k), "a").data_ptr() if a is not None else 0
    b_c = _check_f32_cpu(b.reshape(M, k), "b")
    q_c = _check_f32_cpu(q.reshape(M, k), "q")

    if phi_out is None:
        phi_buf = torch.empty((M, r), dtype=torch.float32)
    else:
        phi_buf = phi_out if phi_out.dim() == 2 else phi_out.squeeze(0)
        assert phi_buf.dtype == torch.float32 and phi_buf.is_contiguous()

    lib.step_rwkv7_xi(
        M, r, k,
        Xi_v.data_ptr(), z_c.data_ptr(), w_c.data_ptr(),
        kap_c.data_ptr(), a_ptr, b_c.data_ptr(), q_c.data_ptr(), phi_buf.data_ptr(),
    )
    return phi_buf if unbatched else phi_buf.unsqueeze(0)


def scan_rwkv7_xi_cpp(
    Xi: torch.Tensor,
    z_seq: torch.Tensor,
    w_seq: torch.Tensor,
    kap_seq: torch.Tensor,
    a_seq: torch.Tensor,
    b_seq: torch.Tensor,
    q_seq: torch.Tensor,
) -> torch.Tensor:
    """In-place T-step batch-1 RWKV-7 Xi_t scan via AVX2 kernel. Returns phi_seq [T, M, r]."""
    lib = _get_lib()
    Xi_v = Xi if Xi.dim() == 3 else Xi.squeeze(0)
    assert Xi_v.dtype == torch.float32 and Xi_v.is_contiguous() and Xi_v.device.type == "cpu"
    M, r, k = Xi_v.shape
    T = int(z_seq.shape[0])

    z_c = _check_f32_cpu(z_seq.reshape(T, r), "z_seq")
    w_c = _check_f32_cpu(w_seq.reshape(T, M, k), "w_seq")
    kap_c = _check_f32_cpu(kap_seq.reshape(T, M, k), "kap_seq")
    a_c = _check_f32_cpu(a_seq.reshape(T, M, k), "a_seq")
    b_c = _check_f32_cpu(b_seq.reshape(T, M, k), "b_seq")
    q_c = _check_f32_cpu(q_seq.reshape(T, M, k), "q_seq")
    phi_seq = torch.empty((T, M, r), dtype=torch.float32)

    lib.scan_rwkv7_xi(
        T, M, r, k,
        Xi_v.data_ptr(), z_c.data_ptr(), w_c.data_ptr(),
        kap_c.data_ptr(), a_c.data_ptr(), b_c.data_ptr(), q_c.data_ptr(),
        phi_seq.data_ptr(),
    )
    return phi_seq


def accum_lora_grad_cpp(
    g_o: torch.Tensor,
    phi: torch.Tensor,
    grad_A_r: torch.Tensor,
) -> torch.Tensor:
    """In-place outer-product accumulation grad_A_r[m,p,j] += g_o[m,p] * phi[m,j]."""
    lib = _get_lib()
    assert grad_A_r.dtype == torch.float32 and grad_A_r.is_contiguous() and grad_A_r.device.type == "cpu"
    M, P, r = grad_A_r.shape
    g_c = _check_f32_cpu(g_o.reshape(M, P), "g_o")
    phi_c = _check_f32_cpu(phi.reshape(M, r), "phi")
    lib.accum_lora_grad(M, P, r, g_c.data_ptr(), phi_c.data_ptr(), grad_A_r.data_ptr())
    return grad_A_r

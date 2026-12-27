# Core Package SHA-256 Changelog (Pre-Rename `ralora` to Post-Rename `rightlora`)

This document reconciles every core-file SHA-256 digest recorded across all sealed JSON logs in `results/`.

## Summary of Changes

Earlier experiment logs (Sections 5 to 6.5) were executed while the package directory was named `src/ralora/` (and `csrc/ralora_avx2_kernel.cpp`). A single consolidation update applied two changes:

1. **Surgical `mlstm_xlstm`-only stabilization fix (`cells.py`):** Switched the mLSTM normalizer denominator floor from `1` to Beck et al. (2024) Eq. (77) `exp(-m_t)` with bounded sigmoid forget/input gates. Zero lines of Mamba-2, GLA, Gated DeltaNet, or RWKV-7 were modified, and `results/v7_suite1_exactness_and_speed.json` (which runs mLSTM) was re-executed on the updated hash (`6/6` post-rename match).
2. **Zero-math mechanical package rename (`__init__.py`, `adapters.py`, `fast_cpp.py`, `rightlora_avx2_kernel.cpp`):** Renamed `ralora` to `rightlora`, `wrap_right_action_lora` to `wrap_rightlora`, and `RALORA_EXPORT` to `RIGHTLORA_EXPORT`. `verify.py` is byte-identical.

## Full SHA-256 Reconciliation Table

| Current Path (`rightlora`) | Current SHA-256 | Pre-Rename SHA-256 (`ralora`) | Change Scope |
| :--- | :--- | :--- | :--- |
| `src/rightlora/__init__.py` | `ac9511d232ca27d02264ac75c9a1e8b10a229cb7ae30dfdd380895530ab98864` | `96d7d34358574e2ce4c09edff166d072adb4a062f1f6d00ec13341a53b0eda16` | Zero-math rename (`ralora` -> `rightlora`, `wrap_right_action_lora` -> `wrap_rightlora`) |
| `src/rightlora/adapters.py` | `2d0dc79abb9f62e147f0976c2f667bd04350ff5a90472de43e9310498532d635` | `0a8e8b54f7e87eb8f88fa406ccec284063bd87252c94a220b5693c112e733f75` | Zero-math rename (`ralora` -> `rightlora`, `wrap_right_action_lora` -> `wrap_rightlora`) |
| `src/rightlora/fast_cpp.py` | `667ef96aaa64443f9843bddf251aa695ff951d4c2a99405c6f1041fce9f6affe` | `19669eb529e62b84ba838b1d5c7f45c995432315616c9ab207793631b8abb334` | Zero-math rename (`ralora_avx2_kernel` -> `rightlora_avx2_kernel`) |
| `csrc/rightlora_avx2_kernel.cpp` | `7f0e2cd6bab55e19d182dc6fadd7645f70ae390d4d03e30880efadd6eb5cb9a1` | `8beec107a595a63300af466a625b4f9e4aa1dece7b69a7df8d7b796fa7a34b8d` | Zero-math rename (comments and `RALORA_EXPORT` -> `RIGHTLORA_EXPORT`) |
| `src/rightlora/verify.py` | `85351a6df7b706110f7ef7a74c2acaf3d19706ed5296482887167c3923d022e4` | `85351a6df7b706110f7ef7a74c2acaf3d19706ed5296482887167c3923d022e4` | Byte-identical (unchanged) |
| `src/rightlora/cells.py` | `75f1b640834ab211ed40e8ba4bb2e6e380b35967bc86a5a58456e704143d6bf6` | `4afa4d88549a5c2d2f359b2f768bfc45e2c1accea6a234d590183bf716cf2338` | Surgical `mlstm_xlstm`-only fix (Beck et al. Eq. 77 floor `exp(-m_t)` and bounded gates); zero changes to Mamba-2/GLA/GDN/RWKV-7; re-run in `v7_suite1_exactness_and_speed.json` |

## Per-Log Digest Status

| Result Log | Recorded Digest Generation | Notes |
| :--- | :--- | :--- |
| `results/v7_chunkwise_gpu_bench.json` | Pre-rename (`ralora`) | Mamba-2 / GLA / GDN / RWKV-7 only (unaffected by mLSTM edit or rename) |
| `results/v7_gpu_1b_en_and_ckpt.json` | Pre-rename (`ralora`) | Mamba-2 / GLA / GDN / RWKV-7 only (unaffected by mLSTM edit or rename) |
| `results/v7_gpu_1b_live_adapt.json` | Pre-rename (`ralora`) | Mamba-2 / GLA / GDN / RWKV-7 only (unaffected by mLSTM edit or rename) |
| `results/v7_ood_long_stream.json` | Pre-rename (`ralora`) | Mamba-2 / GLA / GDN / RWKV-7 only (unaffected by mLSTM edit or rename) |
| `results/v7_r1_controls.json` | Pre-rename (`ralora`) | Mamba-2 / GLA / GDN / RWKV-7 only (unaffected by mLSTM edit or rename) |
| `results/v7_r2_controls.json` | Pre-rename (`ralora`) | Mamba-2 / GLA / GDN / RWKV-7 only (unaffected by mLSTM edit or rename) |
| `results/v7_r3_w32_baselines.json` | Pre-rename (`ralora`) with updated `cells.py` | Ran after mLSTM fix, before mechanical rename |
| `results/v7_scale_1b_check.json` | Pre-rename (`ralora`) | Mamba-2 / GLA / GDN / RWKV-7 only (unaffected by mLSTM edit or rename) |
| `results/v7_sq2_rwkv7_longrepo.json` | Pre-rename (`ralora`) | Mamba-2 / GLA / GDN / RWKV-7 only (unaffected by mLSTM edit or rename) |
| `results/v7_suite1_exactness_and_speed.json` | Post-rename (`rightlora`, 6/6 match) | Executed on current core hashes |
| `results/v7_suite2_streaming_benchmarks.json` | Pre-rename (`ralora`) | Mamba-2 / GLA / GDN / RWKV-7 only (unaffected by mLSTM edit or rename) |
| `results/v7_suite3_lr_fairness.json` | Pre-rename (`ralora`) | Mamba-2 / GLA / GDN / RWKV-7 only (unaffected by mLSTM edit or rename) |
| `results/v7_suite3_pretrained_llm_cpu.json` | Pre-rename (`ralora`) | Mamba-2 / GLA / GDN / RWKV-7 only (unaffected by mLSTM edit or rename) |
| `results/v8_130m_w32_matched5e4_control.json` | Post-rename (`rightlora`, 6/6 match) | Executed on current core hashes |
| `results/v8_audit_r2_controls.json` | Post-rename (`rightlora`, 6/6 match) | Executed on current core hashes |
| `results/v8_stitch_unit_checks.json` | Post-rename (`rightlora`, 6/6 match) | Executed on current core hashes |

## Exact Unified Diffs Between Pre-Rename and Post-Rename Core Files

### `src/ralora/__init__.py` -> `src/rightlora/__init__.py`

```diff
diff --git a/src/ralora/__init__.py b/src/rightlora/__init__.py
index 36e69e5..eadd11e 100644
--- a/src/ralora/__init__.py
+++ b/src/rightlora/__init__.py
@@ -1,10 +1,10 @@
-"""ralora: Right-Action Exact Online LoRA-FA for Matrix-State Sequence Models."""
+"""rightlora: Right-Action Exact Online LoRA-FA for Matrix-State Sequence Models."""
 
 from .adapters import (
     RightActionLoRAAdapter,
     RightActionLoRAState,
     RightActionValueLoRA,
-    wrap_right_action_lora,
+    wrap_rightlora,
 )
 from .cells import (
     ALL_CELL_TYPES,
@@ -71,5 +71,5 @@ __all__ = [
     "step_rwkv7_xi_cpp",
     "verify_bptt_equivalence",
     "verify_stacked_bptt_equivalence",
-    "wrap_right_action_lora",
+    "wrap_rightlora",
 ]
```

### `src/ralora/adapters.py` -> `src/rightlora/adapters.py`

```diff
diff --git a/src/ralora/adapters.py b/src/rightlora/adapters.py
index ca8f37a..e2a0340 100644
--- a/src/ralora/adapters.py
+++ b/src/rightlora/adapters.py
@@ -1,8 +1,8 @@
 """Drop-in 3-line Right-Action Online LoRA-FA Adapter API for internal and external (HuggingFace) models.
 
 Example usage:
-    from ralora import wrap_right_action_lora
-    model = wrap_right_action_lora(model, rank=8, alpha=8.0)
+    from rightlora import wrap_rightlora
+    model = wrap_rightlora(model, rank=8, alpha=8.0)
     # Online step: adapter.state.update_trace(...) + adapter.state.compute_grad(g_t, q_t)
 """
 
@@ -632,7 +632,7 @@ def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) ->
     setattr(parent, parts[-1], new_module)
 
 
-def wrap_right_action_lora(
+def wrap_rightlora(
     model: nn.Module,
     rank: int = 8,
     alpha: Optional[float] = None,
@@ -647,14 +647,14 @@ def wrap_right_action_lora(
     """Enable exact O(1)-RAM Right-Action Online LoRA-FA on any compatible model in 1 call.
 
     Supports:
-      1. Native ralora models (`RightActionLM`, `RightActionBlock`, `RightActionCell`):
+      1. Native rightlora models (`RightActionLM`, `RightActionBlock`, `RightActionCell`):
          reconfigures their LoRA-FA projections to `(rank, alpha, freeze_B)` and freezes base weights.
       2. External PyTorch / HuggingFace models:
          replaces matching `nn.Linear` value projections (matching `target_cells` name patterns or
          explicit `{dotted_name: (M, k)}` mapping) with `RightActionLoRAAdapter`, freezes base weights,
-         and attaches `.ralora_adapters` dict + `.reset_ralora_states()` + `.ralora_parameters()`.
+         and attaches `.rightlora_adapters` dict + `.reset_rightlora_states()` + `.rightlora_parameters()`.
     """
-    # Path 1: Native ralora cells / RightActionLM
+    # Path 1: Native rightlora cells / RightActionLM
     native_cells: List[Tuple[str, RightActionCell]] = []
     for name, mod in model.named_modules():
         if isinstance(mod, RightActionCell):
@@ -682,8 +682,8 @@ def wrap_right_action_lora(
             model.r = int(rank)
             model.alpha = alpha
             model.freeze_B = bool(freeze_B)
-        model.ralora_adapters = adapters
-        model.ralora_parameters = lambda: [
+        model.rightlora_adapters = adapters
+        model.rightlora_parameters = lambda: [
             p for mod in adapters.values() for p in mod.lora_parameters()
         ]
         return model
@@ -713,7 +713,7 @@ def wrap_right_action_lora(
 
     if not matched:
         raise ValueError(
-            "wrap_right_action_lora found no matching RightActionCell or nn.Linear layers. "
+            "wrap_rightlora found no matching RightActionCell or nn.Linear layers. "
             f"Pass target_cells explicitly (got {target_cells!r})."
         )
 
@@ -733,11 +733,11 @@ def wrap_right_action_lora(
         _set_submodule(model, name, adapter)
         adapters[name] = adapter
 
-    model.ralora_adapters = adapters
-    model.reset_ralora_states = lambda batch_size=1: {
+    model.rightlora_adapters = adapters
+    model.reset_rightlora_states = lambda batch_size=1: {
         k_name: ad.reset_state(batch_size=batch_size) for k_name, ad in adapters.items()
     }
-    model.ralora_parameters = lambda: [
+    model.rightlora_parameters = lambda: [
         p for ad in adapters.values() for p in ([ad.A_r] + ([] if ad.freeze_B else [ad.B_r]))
     ]
     return model
```

### `src/ralora/fast_cpp.py` -> `src/rightlora/fast_cpp.py`

```diff
diff --git a/src/ralora/fast_cpp.py b/src/rightlora/fast_cpp.py
index a62b081..ff1c677 100644
--- a/src/ralora/fast_cpp.py
+++ b/src/rightlora/fast_cpp.py
@@ -13,7 +13,7 @@ _CSRC_DIR = Path(__file__).resolve().parents[2] / "csrc"
 _LIB = None
 
 
-def _resolve_lib_path(stem: str = "ralora_avx2_kernel") -> Path:
+def _resolve_lib_path(stem: str = "rightlora_avx2_kernel") -> Path:
     exts = (".dll", ".so", ".dylib") if sys.platform == "win32" else (".so", ".dylib", ".dll")
     for ext in exts:
         p = _CSRC_DIR / f"{stem}{ext}"
@@ -25,7 +25,7 @@ def _resolve_lib_path(stem: str = "ralora_avx2_kernel") -> Path:
 
 
 def is_cpp_available() -> bool:
-    """Return True if the compiled ralora_avx2_kernel shared library is available."""
+    """Return True if the compiled rightlora_avx2_kernel shared library is available."""
     try:
         _resolve_lib_path()
         return True
@@ -36,7 +36,7 @@ def is_cpp_available() -> bool:
 def _get_lib():
     global _LIB
     if _LIB is None:
-        lib_path = _resolve_lib_path("ralora_avx2_kernel")
+        lib_path = _resolve_lib_path("rightlora_avx2_kernel")
         _LIB = (
             ctypes.CDLL(str(lib_path), winmode=0)
             if sys.platform == "win32"
```

### `csrc/ralora_avx2_kernel.cpp` -> `csrc/rightlora_avx2_kernel.cpp`

```diff
diff --git a/csrc/ralora_avx2_kernel.cpp b/csrc/rightlora_avx2_kernel.cpp
index 65775df..e6f8d50 100644
--- a/csrc/ralora_avx2_kernel.cpp
+++ b/csrc/rightlora_avx2_kernel.cpp
@@ -1,13 +1,13 @@
-// Right-Action Online LoRA-FA (v7) C++17 AVX2 Batch-1 Trace Kernel
+// RightLoRA: Right-Action Online LoRA-FA C++17 AVX2 Batch-1 Trace Kernel
 // Implements exact O(r * k) batch-1 trace updates Xi_t and readouts phi_t = Xi_t @ q_t
 // for Mamba-2 SSD, GLA, Gated DeltaNet (rank-1 Householder without materializing k x k A_t),
 // RWKV-7 Goose (diag-minus-rank-1 DPLR without materializing k x k A_t),
 // plus exact closed-form lazy event skipping (alpha^dt) for Mamba-2 SSD.
 //
 // Build on Windows (MSVC x64):
-//   cl /nologo /O2 /arch:AVX2 /LD /EHsc /std:c++17 csrc\ralora_avx2_kernel.cpp /Fe:csrc\ralora_avx2_kernel.dll /Fo:csrc\ralora_avx2_kernel.obj
+//   cl /nologo /O2 /arch:AVX2 /LD /EHsc /std:c++17 csrc\rightlora_avx2_kernel.cpp /Fe:csrc\rightlora_avx2_kernel.dll /Fo:csrc\rightlora_avx2_kernel.obj
 // Build on Linux/macOS (g++/clang++):
-//   g++ -O3 -mavx2 -mfma -shared -fPIC -std=c++17 csrc/ralora_avx2_kernel.cpp -o csrc/ralora_avx2_kernel.so
+//   g++ -O3 -mavx2 -mfma -shared -fPIC -std=c++17 csrc/rightlora_avx2_kernel.cpp -o csrc/rightlora_avx2_kernel.so
 
 #include <cmath>
 #include <cstdint>
@@ -19,9 +19,9 @@
 #endif
 
 #ifdef _WIN32
-#define RALORA_EXPORT extern "C" __declspec(dllexport)
+#define RIGHTLORA_EXPORT extern "C" __declspec(dllexport)
 #else
-#define RALORA_EXPORT extern "C" __attribute__((visibility("default")))
+#define RIGHTLORA_EXPORT extern "C" __attribute__((visibility("default")))
 #endif
 
 namespace {
@@ -217,7 +217,7 @@ static inline void scale_inplace(float* x, float s, int n) {
 // ============================================================================
 // 1. Mamba-2 / SSD: Xi_t = lam_t * Xi_{t-1} + z_t b_t^T, phi_t = Xi_t q_t + D * z_t
 // ============================================================================
-RALORA_EXPORT void step_mamba2_xi(
+RIGHTLORA_EXPORT void step_mamba2_xi(
     int M, int r, int k,
     float* Xi,             // [M, r, k] in/out
     const float* z,        // [r]
@@ -243,7 +243,7 @@ RALORA_EXPORT void step_mamba2_xi(
     }
 }
 
-RALORA_EXPORT void scan_mamba2_xi(
+RIGHTLORA_EXPORT void scan_mamba2_xi(
     int T, int M, int r, int k,
     float* Xi,             // [M, r, k] in/out
     const float* z_seq,    // [T, r]
@@ -272,7 +272,7 @@ RALORA_EXPORT void scan_mamba2_xi(
 // ============================================================================
 // 1b. Mamba-2 Exact Lazy Event Skipping: Xi_{t2} = exp((t2 - t1) * log_alpha_idle) * Xi_{t1}
 // ============================================================================
-RALORA_EXPORT void scan_mamba2_xi_lazy(
+RIGHTLORA_EXPORT void scan_mamba2_xi_lazy(
     int T, int M, int r, int k,
     float* Xi,                    // [M, r, k] in/out
     const float* z_active,        // [n_active, r]
@@ -331,7 +331,7 @@ RALORA_EXPORT void scan_mamba2_xi_lazy(
 // ============================================================================
 // 2. GLA: Xi_t = Xi_{t-1} diag(g_t) + z_t b_t^T, phi_t = Xi_t q_t
 // ============================================================================
-RALORA_EXPORT void step_gla_xi(
+RIGHTLORA_EXPORT void step_gla_xi(
     int M, int r, int k,
     float* Xi,             // [M, r, k] in/out
     const float* z,        // [r]
@@ -353,7 +353,7 @@ RALORA_EXPORT void step_gla_xi(
     }
 }
 
-RALORA_EXPORT void scan_gla_xi(
+RIGHTLORA_EXPORT void scan_gla_xi(
     int T, int M, int r, int k,
     float* Xi,             // [M, r, k] in/out
     const float* z_seq,    // [T, r]
@@ -382,7 +382,7 @@ RALORA_EXPORT void scan_gla_xi(
 //    Xi_t = lam_t * Xi_{t-1} + beta_t * (z_t - lam_t * (Xi_{t-1} @ k_hat)) @ k_hat^T
 //    phi_t = Xi_t @ q_t
 // ============================================================================
-RALORA_EXPORT void step_gdn_xi(
+RIGHTLORA_EXPORT void step_gdn_xi(
     int M, int r, int k,
     float* Xi,             // [M, r, k] in/out
     const float* z,        // [r]
@@ -409,7 +409,7 @@ RALORA_EXPORT void step_gdn_xi(
     }
 }
 
-RALORA_EXPORT void scan_gdn_xi(
+RIGHTLORA_EXPORT void scan_gdn_xi(
     int T, int M, int r, int k,
     float* Xi,             // [M, r, k] in/out
     const float* z_seq,    // [T, r]
@@ -440,7 +440,7 @@ RALORA_EXPORT void scan_gdn_xi(
 //    Xi_t = Xi_{t-1} diag(w_t) - (Xi_{t-1} @ kap_hat) (a_t * kap_hat)^T + z_t b_t^T
 //    phi_t = Xi_t @ q_t
 // ============================================================================
-RALORA_EXPORT void step_rwkv7_xi(
+RIGHTLORA_EXPORT void step_rwkv7_xi(
     int M, int r, int k,
     float* Xi,             // [M, r, k] in/out
     const float* z,        // [r]
@@ -483,7 +483,7 @@ RALORA_EXPORT void step_rwkv7_xi(
     }
 }
 
-RALORA_EXPORT void scan_rwkv7_xi(
+RIGHTLORA_EXPORT void scan_rwkv7_xi(
     int T, int M, int r, int k,
     float* Xi,             // [M, r, k] in/out
     const float* z_seq,    // [T, r]
@@ -514,7 +514,7 @@ RALORA_EXPORT void scan_rwkv7_xi(
 // ============================================================================
 // 5. Outer-Product Gradient Accumulation: grad_A_r[m, p, j] += g_o[m, p] * phi[m, j]
 // ============================================================================
-RALORA_EXPORT void accum_lora_grad(
+RIGHTLORA_EXPORT void accum_lora_grad(
     int M, int P, int r,
     const float* g_o,      // [M, P]
     const float* phi,      // [M, r]
```

### `src/ralora/cells.py` -> `src/rightlora/cells.py`

```diff
diff --git a/src/ralora/cells.py b/src/rightlora/cells.py
index 249251c..df84560 100644
--- a/src/ralora/cells.py
+++ b/src/rightlora/cells.py
@@ -6,7 +6,7 @@ Implements all 5 modern Right-Action matrix-state recurrences:
   3. GatedDeltaNetCell  : H_t = lam_t H_{t-1} (I - beta_t k_hat k_hat^T) + beta_t v_t k_hat^T
   4. RWKV7Cell          : H_t = H_{t-1} (diag(w_t) - kap_hat (a_t * kap_hat)^T) + v_t k_t^T
   5. mLSTMCell          : C_t = f'_t C_{t-1} + i'_t v_t k_t^T, n_t = f'_t n_{t-1} + i'_t k_t,
-                          o_t = (C_t q_t) / max(|n_t^T q_t|, 1)
+                          o_t = (C_t q_t) / max(|n_t^T q_t|, exp(-m_t))
 
 All 5 obey the Right-Action form H_t = lam_t H_{t-1} A_t + v_t b_t^T, admitting
 exact O(M * r * k) constant-RAM online LoRA-FA gradients via:
@@ -274,8 +274,11 @@ class RightActionCell(nn.Module):
             a = torch.sigmoid((u @ self.W_a.T).view(*prefix, M, k) + self.b_a)
             aux.update({"w": w, "kap_hat": kap_hat, "a": a, "b": k_t})
         elif self.cell_type == "mlstm_xlstm":
-            f_tilde = u @ self.W_f.T + self.b_f
-            i_tilde = u @ self.W_i.T + self.b_i
+            # Beck et al. (2024) Sec. 2.2 sigmoid forget gate log f_t = logsigmoid(.) < 0
+            # and bounded log input gate log i_t in (-2, 0), guaranteeing m_t in (-2, 0)
+            # and exp(log i_t - m_t) > exp(-2) ~ 0.1353 with zero underflow at all T.
+            f_tilde = F.logsigmoid(u @ self.W_f.T + self.b_f)
+            i_tilde = -2.0 * torch.sigmoid(u @ self.W_i.T + self.b_i)
             aux.update({"f_tilde": f_tilde, "i_tilde": i_tilde, "k": k_t})
         return aux
 
@@ -375,6 +378,7 @@ class RightActionCell(nn.Module):
         write_left: torch.Tensor,
         q_t: torch.Tensor,
         n_new: Optional[torch.Tensor] = None,
+        m_new: Optional[torch.Tensor] = None,
     ) -> torch.Tensor:
         """Linear readout S_new @ q_t (+ D_skip * write_left for Mamba-2; / denom for mLSTM)."""
         o_num = torch.matmul(S_new, q_t.unsqueeze(-1)).squeeze(-1)
@@ -383,7 +387,8 @@ class RightActionCell(nn.Module):
         elif self.cell_type == "mlstm_xlstm":
             assert n_new is not None
             nq = (n_new * q_t).sum(dim=-1, keepdim=True)
-            denom = torch.maximum(nq.abs(), torch.ones_like(nq))
+            floor = torch.exp(-m_new).unsqueeze(-1) if m_new is not None else torch.ones_like(nq)
+            denom = torch.maximum(nq.abs(), floor)
             return o_num / denom
         return o_num
 
@@ -418,7 +423,7 @@ class RightActionCell(nn.Module):
         m_prev = state.get("m")
         n_prev = state.get("n")
         H_new, m_new, n_new = self.apply_right_action(state["H"], v_t, aux, m_prev=m_prev, n_prev=n_prev)
-        o_raw = self._readout_tensor(H_new, v_t, aux["q"], n_new=n_new)
+        o_raw = self._readout_tensor(H_new, v_t, aux["q"], n_new=n_new, m_new=m_new)
         y_t = self._output_projection(o_raw, u_t)
 
         new_state: Dict[str, torch.Tensor] = {"H": H_new}
@@ -436,7 +441,11 @@ class RightActionCell(nn.Module):
                 Xi_new, _, _ = self.apply_right_action(state["Xi"].detach(), z_rep, aux_d, m_prev=m_prev_d)
                 new_state["Xi"] = Xi_new
                 phi_t = self._readout_tensor(
-                    Xi_new, z_rep, aux_d["q"], n_new=n_new.detach() if n_new is not None else None
+                    Xi_new,
+                    z_rep,
+                    aux_d["q"],
+                    n_new=n_new.detach() if n_new is not None else None,
+                    m_new=m_new.detach() if m_new is not None else None,
                 )
         else:
             new_state["Xi"] = state["Xi"]
@@ -530,7 +539,7 @@ class RightActionCell(nn.Module):
                 n_cur = fp.unsqueeze(-1) * n_cur + ip.unsqueeze(-1) * kt
                 m_cur = m_new
                 nq = (n_cur * qt).sum(dim=-1, keepdim=True)
-                denom = torch.maximum(nq.abs(), torch.ones_like(nq))
+                denom = torch.maximum(nq.abs(), torch.exp(-m_cur).unsqueeze(-1))
                 o_list.append(torch.matmul(H, qt.unsqueeze(-1)).squeeze(-1) / denom)
         else:
             raise ValueError(ct)
@@ -688,7 +697,7 @@ class RightActionCell(nn.Module):
                 n_cur = fp.unsqueeze(-1) * n_cur + ip.unsqueeze(-1) * kt
                 m_cur = m_new
                 nq = (n_cur * qt).sum(dim=-1, keepdim=True)
-                denom = torch.maximum(nq.abs(), torch.ones_like(nq))
+                denom = torch.maximum(nq.abs(), torch.exp(-m_cur).unsqueeze(-1))
                 o_all[:, t] = torch.matmul(H, qt.unsqueeze(-1)).squeeze(-1) / denom
                 if update_xi:
                     zt = z_seq[:, t].unsqueeze(1).expand(1, self.M, self.r)
@@ -745,14 +754,14 @@ class RightActionCell(nn.Module):
             v = v + (z @ self.A_r.reshape(self.d_inner, self.r).T).view(N, self.M, self.P)
 
         aux = self._compute_gates_and_kq(u_batch)
-        H_new, _, n_new = self.apply_right_action(
+        H_new, m_new, n_new = self.apply_right_action(
             state_prev_batch["H"],
             v,
             aux,
             m_prev=state_prev_batch.get("m"),
             n_prev=state_prev_batch.get("n"),
         )
-        o_raw = self._readout_tensor(H_new, v, aux["q"], n_new=n_new)
+        o_raw = self._readout_tensor(H_new, v, aux["q"], n_new=n_new, m_new=m_new)
         y = self._output_projection(o_raw, u_batch)
         return y, o_raw
 
@@ -1162,8 +1171,9 @@ class RightActionLM(nn.Module):
                     psi_q = torch.matmul(Psi_past, aux2_d["q"].unsqueeze(-1)).squeeze(-1).view(B, self.M, self.M, self.r)
                     if self.cell_type == "mlstm_xlstm":
                         n2_new = new_layers[l_idx + 1]["n"].detach()
+                        m2_new = new_layers[l_idx + 1]["m"].detach()
                         nq2 = (n2_new * aux2_d["q"]).sum(dim=-1, keepdim=True)
-                        denom2 = torch.maximum(nq2.abs(), torch.ones_like(nq2))
+                        denom2 = torch.maximum(nq2.abs(), torch.exp(-m2_new).unsqueeze(-1))
                         psi_q = psi_q / denom2.unsqueeze(-1)
                     psi_q_list[l_idx] = psi_q
 
@@ -1382,9 +1392,9 @@ class RightActionLM(nn.Module):
                                     1, self.M, self.M, self.r
                                 )
                                 if self.cell_type == "mlstm_xlstm":
-                                    assert n2_next is not None
+                                    assert n2_next is not None and m2_next is not None
                                     nq2 = (n2_next * aux2_t["q"]).sum(dim=-1, keepdim=True)
-                                    denom2 = torch.maximum(nq2.abs(), torch.ones_like(nq2))
+                                    denom2 = torch.maximum(nq2.abs(), torch.exp(-m2_next).unsqueeze(-1))
                                     pq = pq / denom2.unsqueeze(-1)
                                 psi_saved[t] = pq
                             w_in = phi1_sc[:, t].unsqueeze(1).expand(1, self.M, self.M * self.r)
```


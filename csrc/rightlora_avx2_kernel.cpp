// RightLoRA: Right-Action Online LoRA-FA C++17 AVX2 Batch-1 Trace Kernel
// Implements exact O(r * k) batch-1 trace updates Xi_t and readouts phi_t = Xi_t @ q_t
// for Mamba-2 SSD, GLA, Gated DeltaNet (rank-1 Householder without materializing k x k A_t),
// RWKV-7 Goose (diag-minus-rank-1 DPLR without materializing k x k A_t),
// plus exact closed-form lazy event skipping (alpha^dt) for Mamba-2 SSD.
//
// Build on Windows (MSVC x64):
//   cl /nologo /O2 /arch:AVX2 /LD /EHsc /std:c++17 csrc\rightlora_avx2_kernel.cpp /Fe:csrc\rightlora_avx2_kernel.dll /Fo:csrc\rightlora_avx2_kernel.obj
// Build on Linux/macOS (g++/clang++):
//   g++ -O3 -mavx2 -mfma -shared -fPIC -std=c++17 csrc/rightlora_avx2_kernel.cpp -o csrc/rightlora_avx2_kernel.so

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef _WIN32
#define RIGHTLORA_EXPORT extern "C" __declspec(dllexport)
#else
#define RIGHTLORA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline float avx2_dot(const float* a, const float* b, int k) {
    __m256 acc = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= k; d += 8) {
        __m256 va = _mm256_loadu_ps(a + d);
        __m256 vb = _mm256_loadu_ps(b + d);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    float s = hsum256_ps(acc);
    for (; d < k; ++d) {
        s += a[d] * b[d];
    }
    return s;
}
#else
static inline float avx2_dot(const float* a, const float* b, int k) {
    float s = 0.0f;
    for (int d = 0; d < k; ++d) {
        s += a[d] * b[d];
    }
    return s;
}
#endif

// Fused scalar-decay rank-1 update + readout dot:
//   xi[d] = lam * xi[d] + scale_b * b[d]
//   return sum_d xi[d] * q[d]
static inline float fused_scale_axpy_dot(
    float* xi,
    const float* b,
    const float* q,
    float lam,
    float scale_b,
    int k
) {
#if defined(__AVX2__)
    __m256 vlam = _mm256_set1_ps(lam);
    __m256 vsb = _mm256_set1_ps(scale_b);
    __m256 acc = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= k; d += 8) {
        __m256 vx = _mm256_loadu_ps(xi + d);
        __m256 vb = _mm256_loadu_ps(b + d);
        __m256 vq = _mm256_loadu_ps(q + d);
        vx = _mm256_fmadd_ps(vsb, vb, _mm256_mul_ps(vlam, vx));
        _mm256_storeu_ps(xi + d, vx);
        acc = _mm256_fmadd_ps(vx, vq, acc);
    }
    float dot = hsum256_ps(acc);
    for (; d < k; ++d) {
        float x_new = lam * xi[d] + scale_b * b[d];
        xi[d] = x_new;
        dot += x_new * q[d];
    }
    return dot;
#else
    float dot = 0.0f;
    for (int d = 0; d < k; ++d) {
        float x_new = lam * xi[d] + scale_b * b[d];
        xi[d] = x_new;
        dot += x_new * q[d];
    }
    return dot;
#endif
}

// Fused diagonal-decay rank-1 update + readout dot (GLA):
//   xi[d] = xi[d] * g[d] + scale_b * b[d]
//   return sum_d xi[d] * q[d]
static inline float fused_diag_axpy_dot(
    float* xi,
    const float* g,
    const float* b,
    const float* q,
    float scale_b,
    int k
) {
#if defined(__AVX2__)
    __m256 vsb = _mm256_set1_ps(scale_b);
    __m256 acc = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= k; d += 8) {
        __m256 vx = _mm256_loadu_ps(xi + d);
        __m256 vg = _mm256_loadu_ps(g + d);
        __m256 vb = _mm256_loadu_ps(b + d);
        __m256 vq = _mm256_loadu_ps(q + d);
        vx = _mm256_fmadd_ps(vsb, vb, _mm256_mul_ps(vx, vg));
        _mm256_storeu_ps(xi + d, vx);
        acc = _mm256_fmadd_ps(vx, vq, acc);
    }
    float dot = hsum256_ps(acc);
    for (; d < k; ++d) {
        float x_new = xi[d] * g[d] + scale_b * b[d];
        xi[d] = x_new;
        dot += x_new * q[d];
    }
    return dot;
#else
    float dot = 0.0f;
    for (int d = 0; d < k; ++d) {
        float x_new = xi[d] * g[d] + scale_b * b[d];
        xi[d] = x_new;
        dot += x_new * q[d];
    }
    return dot;
#endif
}

// Fused DPLR (RWKV-7) update + readout dot:
//   xi[d] = xi[d] * w[d] - xikap * akap[d] + zj * b[d]
//   return sum_d xi[d] * q[d]
static inline float fused_rwkv7_update_dot(
    float* xi,
    const float* w,
    const float* akap,
    const float* b,
    const float* q,
    float xikap,
    float zj,
    int k
) {
#if defined(__AVX2__)
    __m256 vxk = _mm256_set1_ps(xikap);
    __m256 vzj = _mm256_set1_ps(zj);
    __m256 acc = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= k; d += 8) {
        __m256 vx = _mm256_loadu_ps(xi + d);
        __m256 vw = _mm256_loadu_ps(w + d);
        __m256 vak = _mm256_loadu_ps(akap + d);
        __m256 vb = _mm256_loadu_ps(b + d);
        __m256 vq = _mm256_loadu_ps(q + d);
        vx = _mm256_mul_ps(vx, vw);
        vx = _mm256_fnmadd_ps(vxk, vak, vx);
        vx = _mm256_fmadd_ps(vzj, vb, vx);
        _mm256_storeu_ps(xi + d, vx);
        acc = _mm256_fmadd_ps(vx, vq, acc);
    }
    float dot = hsum256_ps(acc);
    for (; d < k; ++d) {
        float x_new = xi[d] * w[d] - xikap * akap[d] + zj * b[d];
        xi[d] = x_new;
        dot += x_new * q[d];
    }
    return dot;
#else
    float dot = 0.0f;
    for (int d = 0; d < k; ++d) {
        float x_new = xi[d] * w[d] - xikap * akap[d] + zj * b[d];
        xi[d] = x_new;
        dot += x_new * q[d];
    }
    return dot;
#endif
}

static inline void scale_inplace(float* x, float s, int n) {
#if defined(__AVX2__)
    __m256 vs = _mm256_set1_ps(s);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(x + i, _mm256_mul_ps(vx, vs));
    }
    for (; i < n; ++i) {
        x[i] *= s;
    }
#else
    for (int i = 0; i < n; ++i) {
        x[i] *= s;
    }
#endif
}

}  // namespace

// ============================================================================
// 1. Mamba-2 / SSD: Xi_t = lam_t * Xi_{t-1} + z_t b_t^T, phi_t = Xi_t q_t + D * z_t
// ============================================================================
RIGHTLORA_EXPORT void step_mamba2_xi(
    int M, int r, int k,
    float* Xi,             // [M, r, k] in/out
    const float* z,        // [r]
    const float* lam,      // [M]
    const float* b,        // [M, k]
    const float* q,        // [M, k]
    const float* D_skip,   // [M] or nullptr
    float* phi_out         // [M, r]
) {
    const int rk = r * k;
    for (int m = 0; m < M; ++m) {
        const float lm = lam[m];
        const float dm = D_skip ? D_skip[m] : 0.0f;
        const float* bm = b + static_cast<size_t>(m) * k;
        const float* qm = q + static_cast<size_t>(m) * k;
        float* xi_m = Xi + static_cast<size_t>(m) * rk;
        float* phi_m = phi_out + static_cast<size_t>(m) * r;
        for (int j = 0; j < r; ++j) {
            const float zj = z[j];
            float dot = fused_scale_axpy_dot(xi_m + static_cast<size_t>(j) * k, bm, qm, lm, zj, k);
            phi_m[j] = dot + dm * zj;
        }
    }
}

RIGHTLORA_EXPORT void scan_mamba2_xi(
    int T, int M, int r, int k,
    float* Xi,             // [M, r, k] in/out
    const float* z_seq,    // [T, r]
    const float* lam_seq,  // [T, M]
    const float* b_seq,    // [T, M, k]
    const float* q_seq,    // [T, M, k]
    const float* D_skip,   // [M] or nullptr
    float* phi_seq_out     // [T, M, r]
) {
    const size_t mk = static_cast<size_t>(M) * k;
    const size_t mr = static_cast<size_t>(M) * r;
    for (int t = 0; t < T; ++t) {
        step_mamba2_xi(
            M, r, k,
            Xi,
            z_seq + static_cast<size_t>(t) * r,
            lam_seq + static_cast<size_t>(t) * M,
            b_seq + static_cast<size_t>(t) * mk,
            q_seq + static_cast<size_t>(t) * mk,
            D_skip,
            phi_seq_out + static_cast<size_t>(t) * mr
        );
    }
}

// ============================================================================
// 1b. Mamba-2 Exact Lazy Event Skipping: Xi_{t2} = exp((t2 - t1) * log_alpha_idle) * Xi_{t1}
// ============================================================================
RIGHTLORA_EXPORT void scan_mamba2_xi_lazy(
    int T, int M, int r, int k,
    float* Xi,                    // [M, r, k] in/out
    const float* z_active,        // [n_active, r]
    const float* lam_active,      // [n_active, M]
    const float* b_active,        // [n_active, M, k]
    const float* q_active,        // [n_active, M, k]
    const float* D_skip,          // [M] or nullptr
    const float* log_alpha_idle,  // [M]
    const int32_t* active_steps,  // [n_active], strictly increasing in [0, T-1]
    int n_active,
    float* phi_active_out         // [n_active, M, r]
) {
    const int rk = r * k;
    const size_t mk = static_cast<size_t>(M) * k;
    const size_t mr = static_cast<size_t>(M) * r;
    int last_t = -1;

    for (int idx = 0; idx < n_active; ++idx) {
        const int t = active_steps[idx];
        const int dt_idle = (t - 1) - last_t;
        const float* z = z_active + static_cast<size_t>(idx) * r;
        const float* lam = lam_active + static_cast<size_t>(idx) * M;
        const float* b = b_active + static_cast<size_t>(idx) * mk;
        const float* q = q_active + static_cast<size_t>(idx) * mk;
        float* phi_out = phi_active_out + static_cast<size_t>(idx) * mr;

        for (int m = 0; m < M; ++m) {
            float lm = lam[m];
            if (dt_idle > 0) {
                lm *= std::exp(static_cast<float>(dt_idle) * log_alpha_idle[m]);
            }
            const float dm = D_skip ? D_skip[m] : 0.0f;
            const float* bm = b + static_cast<size_t>(m) * k;
            const float* qm = q + static_cast<size_t>(m) * k;
            float* xi_m = Xi + static_cast<size_t>(m) * rk;
            float* phi_m = phi_out + static_cast<size_t>(m) * r;
            for (int j = 0; j < r; ++j) {
                const float zj = z[j];
                float dot = fused_scale_axpy_dot(xi_m + static_cast<size_t>(j) * k, bm, qm, lm, zj, k);
                phi_m[j] = dot + dm * zj;
            }
        }
        last_t = t;
    }

    // Exact flush to end of sequence (t = T - 1)
    const int dt_tail = (T - 1) - last_t;
    if (dt_tail > 0) {
        for (int m = 0; m < M; ++m) {
            const float decay = std::exp(static_cast<float>(dt_tail) * log_alpha_idle[m]);
            scale_inplace(Xi + static_cast<size_t>(m) * rk, decay, rk);
        }
    }
}

// ============================================================================
// 2. GLA: Xi_t = Xi_{t-1} diag(g_t) + z_t b_t^T, phi_t = Xi_t q_t
// ============================================================================
RIGHTLORA_EXPORT void step_gla_xi(
    int M, int r, int k,
    float* Xi,             // [M, r, k] in/out
    const float* z,        // [r]
    const float* g,        // [M, k]
    const float* b,        // [M, k]
    const float* q,        // [M, k]
    float* phi_out         // [M, r]
) {
    const int rk = r * k;
    for (int m = 0; m < M; ++m) {
        const float* gm = g + static_cast<size_t>(m) * k;
        const float* bm = b + static_cast<size_t>(m) * k;
        const float* qm = q + static_cast<size_t>(m) * k;
        float* xi_m = Xi + static_cast<size_t>(m) * rk;
        float* phi_m = phi_out + static_cast<size_t>(m) * r;
        for (int j = 0; j < r; ++j) {
            phi_m[j] = fused_diag_axpy_dot(xi_m + static_cast<size_t>(j) * k, gm, bm, qm, z[j], k);
        }
    }
}

RIGHTLORA_EXPORT void scan_gla_xi(
    int T, int M, int r, int k,
    float* Xi,             // [M, r, k] in/out
    const float* z_seq,    // [T, r]
    const float* g_seq,    // [T, M, k]
    const float* b_seq,    // [T, M, k]
    const float* q_seq,    // [T, M, k]
    float* phi_seq_out     // [T, M, r]
) {
    const size_t mk = static_cast<size_t>(M) * k;
    const size_t mr = static_cast<size_t>(M) * r;
    for (int t = 0; t < T; ++t) {
        step_gla_xi(
            M, r, k,
            Xi,
            z_seq + static_cast<size_t>(t) * r,
            g_seq + static_cast<size_t>(t) * mk,
            b_seq + static_cast<size_t>(t) * mk,
            q_seq + static_cast<size_t>(t) * mk,
            phi_seq_out + static_cast<size_t>(t) * mr
        );
    }
}

// ============================================================================
// 3. Gated DeltaNet: O(r * k) rank-1 Householder without materializing k x k A_t
//    Xi_t = lam_t * Xi_{t-1} + beta_t * (z_t - lam_t * (Xi_{t-1} @ k_hat)) @ k_hat^T
//    phi_t = Xi_t @ q_t
// ============================================================================
RIGHTLORA_EXPORT void step_gdn_xi(
    int M, int r, int k,
    float* Xi,             // [M, r, k] in/out
    const float* z,        // [r]
    const float* lam,      // [M]
    const float* beta,     // [M]
    const float* k_hat,    // [M, k]
    const float* q,        // [M, k]
    float* phi_out         // [M, r]
) {
    const int rk = r * k;
    for (int m = 0; m < M; ++m) {
        const float lm = lam[m];
        const float bm = beta[m];
        const float* km = k_hat + static_cast<size_t>(m) * k;
        const float* qm = q + static_cast<size_t>(m) * k;
        float* xi_m = Xi + static_cast<size_t>(m) * rk;
        float* phi_m = phi_out + static_cast<size_t>(m) * r;
        for (int j = 0; j < r; ++j) {
            float* xij = xi_m + static_cast<size_t>(j) * k;
            const float xik = avx2_dot(xij, km, k);
            const float delta = bm * (z[j] - lm * xik);
            phi_m[j] = fused_scale_axpy_dot(xij, km, qm, lm, delta, k);
        }
    }
}

RIGHTLORA_EXPORT void scan_gdn_xi(
    int T, int M, int r, int k,
    float* Xi,             // [M, r, k] in/out
    const float* z_seq,    // [T, r]
    const float* lam_seq,  // [T, M]
    const float* beta_seq, // [T, M]
    const float* khat_seq, // [T, M, k]
    const float* q_seq,    // [T, M, k]
    float* phi_seq_out     // [T, M, r]
) {
    const size_t mk = static_cast<size_t>(M) * k;
    const size_t mr = static_cast<size_t>(M) * r;
    for (int t = 0; t < T; ++t) {
        step_gdn_xi(
            M, r, k,
            Xi,
            z_seq + static_cast<size_t>(t) * r,
            lam_seq + static_cast<size_t>(t) * M,
            beta_seq + static_cast<size_t>(t) * M,
            khat_seq + static_cast<size_t>(t) * mk,
            q_seq + static_cast<size_t>(t) * mk,
            phi_seq_out + static_cast<size_t>(t) * mr
        );
    }
}

// ============================================================================
// 4. RWKV-7 (Goose): O(r * k) diag-minus-rank-1 DPLR without materializing k x k A_t
//    Xi_t = Xi_{t-1} diag(w_t) - (Xi_{t-1} @ kap_hat) (a_t * kap_hat)^T + z_t b_t^T
//    phi_t = Xi_t @ q_t
// ============================================================================
RIGHTLORA_EXPORT void step_rwkv7_xi(
    int M, int r, int k,
    float* Xi,             // [M, r, k] in/out
    const float* z,        // [r]
    const float* w,        // [M, k]
    const float* kap_hat,  // [M, k]
    const float* a,        // [M, k] (pass nullptr if a_kap is already folded into kap_b)
    const float* b,        // [M, k]
    const float* q,        // [M, k]
    float* phi_out         // [M, r]
) {
    const int rk = r * k;
    float akap_stack[512];
    std::vector<float> akap_heap;
    float* akap_buf = akap_stack;
    if (k > 512) {
        akap_heap.resize(static_cast<size_t>(k));
        akap_buf = akap_heap.data();
    }

    for (int m = 0; m < M; ++m) {
        const float* wm = w + static_cast<size_t>(m) * k;
        const float* km = kap_hat + static_cast<size_t>(m) * k;
        const float* bm = b + static_cast<size_t>(m) * k;
        const float* qm = q + static_cast<size_t>(m) * k;
        const float* akap_m = km;
        if (a != nullptr) {
            const float* am = a + static_cast<size_t>(m) * k;
            for (int d = 0; d < k; ++d) {
                akap_buf[d] = am[d] * km[d];
            }
            akap_m = akap_buf;
        }
        float* xi_m = Xi + static_cast<size_t>(m) * rk;
        float* phi_m = phi_out + static_cast<size_t>(m) * r;
        for (int j = 0; j < r; ++j) {
            float* xij = xi_m + static_cast<size_t>(j) * k;
            const float xikap = avx2_dot(xij, km, k);
            phi_m[j] = fused_rwkv7_update_dot(xij, wm, akap_m, bm, qm, xikap, z[j], k);
        }
    }
}

RIGHTLORA_EXPORT void scan_rwkv7_xi(
    int T, int M, int r, int k,
    float* Xi,             // [M, r, k] in/out
    const float* z_seq,    // [T, r]
    const float* w_seq,    // [T, M, k]
    const float* kap_seq,  // [T, M, k]
    const float* a_seq,    // [T, M, k]
    const float* b_seq,    // [T, M, k]
    const float* q_seq,    // [T, M, k]
    float* phi_seq_out     // [T, M, r]
) {
    const size_t mk = static_cast<size_t>(M) * k;
    const size_t mr = static_cast<size_t>(M) * r;
    for (int t = 0; t < T; ++t) {
        step_rwkv7_xi(
            M, r, k,
            Xi,
            z_seq + static_cast<size_t>(t) * r,
            w_seq + static_cast<size_t>(t) * mk,
            kap_seq + static_cast<size_t>(t) * mk,
            a_seq + static_cast<size_t>(t) * mk,
            b_seq + static_cast<size_t>(t) * mk,
            q_seq + static_cast<size_t>(t) * mk,
            phi_seq_out + static_cast<size_t>(t) * mr
        );
    }
}

// ============================================================================
// 5. Outer-Product Gradient Accumulation: grad_A_r[m, p, j] += g_o[m, p] * phi[m, j]
// ============================================================================
RIGHTLORA_EXPORT void accum_lora_grad(
    int M, int P, int r,
    const float* g_o,      // [M, P]
    const float* phi,      // [M, r]
    float* grad_A_r        // [M, P, r] in/out
) {
    for (int m = 0; m < M; ++m) {
        const float* gm = g_o + static_cast<size_t>(m) * P;
        const float* pm = phi + static_cast<size_t>(m) * r;
        float* am = grad_A_r + static_cast<size_t>(m) * P * r;
        for (int p = 0; p < P; ++p) {
            const float gp = gm[p];
            float* amp = am + static_cast<size_t>(p) * r;
#if defined(__AVX2__)
            __m256 vgp = _mm256_set1_ps(gp);
            int j = 0;
            for (; j + 8 <= r; j += 8) {
                __m256 va = _mm256_loadu_ps(amp + j);
                __m256 vp = _mm256_loadu_ps(pm + j);
                _mm256_storeu_ps(amp + j, _mm256_fmadd_ps(vgp, vp, va));
            }
            for (; j < r; ++j) {
                amp[j] += gp * pm[j];
            }
#else
            for (int j = 0; j < r; ++j) {
                amp[j] += gp * pm[j];
            }
#endif
        }
    }
}

# RightLoRA

**RightLoRA: Constant-Memory Value-Path Credit for Matrix-State Language Models**

RightLoRA computes exact fixed-weight BPTT gradients for value-path LoRA-FA adapters in `O(M r k)` memory (constant in sequence length `T`) across five matrix-state language model families: **Mamba-2 (SSD)**, **GLA**, **Gated DeltaNet (GDN)**, **RWKV-7**, and **xLSTM-mLSTM**.

Because non-scalar state transitions in all five architectures multiply the per-head matrix state `H_t` (`P x k`) from the *right* (key side), a value-path LoRA-FA adapter (`v_t = v_t^(0) + A_r B_r u_t` with frozen `B_r`) acts on the *left* and commutes with the recurrence. The full RTRL sensitivity collapses into a running `r x k` trace `Xi_t` per head (`P` times smaller than row-decoupled RTRL), updated matrix-free in `O(r k)` per step.

## Quickstart

```python
from rightlora import wrap_rightlora

model = wrap_rightlora(model, rank=8, alpha=8.0,
                       target_cells={"v_proj": (M, k)}, use_cpp=True)
adapter = model.rightlora_adapters["v_proj"]

# Per streaming token t (zero BPTT graph; matrix-free AVX2 O(rk) update):
adapter.state.update_gdn(z_t=adapter.state.project_z(u_t),
                         lam_t=lam_t, beta_t=beta_t, k_hat_t=k_hat_t, q_t=q_t)
adapter.compute_grad(g_t=g_t)  # exact fixed-weight BPTT grad in adapter.A_r.grad
```

## Key Results

- **Exactness (CPU & GPU):** Matches autograd BPTT to `<= 2.89e-15` in fp64 across 600/600 single-layer checks (five families, `T <= 4,000`, including Beck et al. Sec. 2.3 / Eq. 77 stabilized mLSTM), `<= 2.40e-15` in chunkwise GPU scans, and `<= 1.08e-15` on top layers of pretrained 48L Mamba-2-1.3B and 24L RWKV-7-1.5B.
- **CPU AVX2 & GPU Chunkwise Memory:** C++17 AVX2 microkernels run at `0.33-0.63 us/step` (`18.2x` faster at 5% active fraction via exact lazy skipping). On an AMD RX 7900 XTX, 48L Mamba-2-1.3B streaming holds flat `3.11 GiB` VRAM across `T = 128..8,192` (`2.93-3.46x` below `w = 8,192` checkpointed TBPTT, avoiding `w = 2,048` / `8,192` OOMs).
- **Controlled Benchmarks:** 48/48 Holm-corrected online-baseline wins on multi-architecture MQAR-Shift, lower CodeLM-Shift BPT than Block-BPTT (isolated via block-reset control), and 5/5 schema-shift seed wins on pretrained RWKV-7-0.1B and Mamba-2-130M (`88.3-89.2%` Q4 accuracy).
- **8k Pretrained Streaming Double Dissociation (`n = 10` unseen Basque Wikipedia):** Under collapse-free 2,048-token resets on 48L Mamba-2-1.3B, `RightLoRA+r2048` reaches `25.92 PPL`, beating `Frozen+r2048` (`27.78`), `d=0+r2048` (`26.76`), and `TBPTT-w32+r2048` (`26.23`) on **10/10 articles** (`p_Holm = 1.75e-4`) in `48 MiB` less VRAM. On un-reset 24L Mamba-2-130M, RightLoRA beats all 5 baselines (including `TBPTT-w32`) in pre-collapse Q1 (10/10) and H1 (9/10), whereas `TBPTT-w32`'s cross-layer backprop wins during H2/Q4 state-stuffing collapse (`89.18` vs `93.52 PPL`).

## Known Boundaries

- Exactness holds for right-action value paths only (not Mamba-1/Griffin left-diagonal decays, key/query/gate projections, or softmax attention), requires frozen `B_r`, and holds strictly at fixed weights (continual updates introduce standard RTRL drift).
- Deep stacks truncate cross-layer temporal credit at 0 hops (earliest-layer induction alignment drops to `+0.022` on Mamba-2-1.3B L4 and `+0.010` on RWKV-7-1.5B L0).
- Pretrained Mamba-2 (`conv1d + SiLU`) and RWKV-7 L1+ (`v_first`) use an unmerged post-activation value-injection bypass (`~0.18%` inference FLOPs at 1.3B, `r = 8`).
- GPU chunkwise scans use vectorized PyTorch matmuls; custom fused Triton kernels remain future work.

## Installation & C++17 AVX2 Kernel Build

```bash
pip install -e .
```

The Python package works out of the box in pure PyTorch. To enable the C++17 AVX2 microkernel (`use_cpp=True`), compile `csrc/rightlora_avx2_kernel.cpp` into `csrc/`:

```bash
# Linux (g++)
g++ -O3 -mavx2 -mfma -shared -fPIC -std=c++17 csrc/rightlora_avx2_kernel.cpp -o csrc/rightlora_avx2_kernel.so

# macOS (clang++; remove -mavx2 -mfma on Apple Silicon)
clang++ -O3 -shared -fPIC -std=c++17 csrc/rightlora_avx2_kernel.cpp -o csrc/rightlora_avx2_kernel.dylib

# Windows (MSVC x64 Developer Prompt)
cl /nologo /O2 /arch:AVX2 /LD /EHsc /std:c++17 csrc\rightlora_avx2_kernel.cpp /Fe:csrc\rightlora_avx2_kernel.dll
```

After building the C++17 kernel above, run all 7 exactness and C++ AVX2 parity tests plus the SHA-256 package lock check:

```bash
python tests/test_rightlora_exactness.py
```

## Reproducing Paper Results

All six core files (`src/rightlora/*.py` and `csrc/rightlora_avx2_kernel.cpp`) are SHA-256-locked in `configs/protocol_rightlora.json`. Sealed JSON logs live under `results/`, and exact commands for every experiment, control, figure, and table are documented in [REPRODUCE.md](REPRODUCE.md).

## Citation

```bibtex
@article{cousins2026rightlora,
  title   = {RightLoRA: Constant-Memory Value-Path Credit for Matrix-State Language Models},
  author  = {Cousins, Sam},
  year    = {2026},
  note    = {Preprint}
}
```

## License

MIT License (see [LICENSE](LICENSE)).

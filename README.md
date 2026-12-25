# RightLoRA

[![CI](https://github.com/SamCousinsGB/rightlora/actions/workflows/ci.yml/badge.svg)](https://github.com/SamCousinsGB/rightlora/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Adapt Mamba-2, GLA, Gated DeltaNet, RWKV-7, and xLSTM-mLSTM online in constant `O(1)` memory.**

Backpropagation Through Time (BPTT) stores an activation graph that grows linearly with stream length `T` and runs out of VRAM on long streams. **RightLoRA** uses value-path LoRA with a frozen down-projection (`B_r`). Because key-side state transitions multiply the per-head matrix state from the *right* while value LoRA acts from the *left*, exact fixed-weight BPTT gradients collapse into a tiny `r x k` running trace (`Xi_t`) per head.

- **Flat memory:** `1.5-12.0 MiB` of trace state at 1.3B-1.5B scale (`3.11 GiB` flat total VRAM on 48L Mamba-2-1.3B where uncheckpointed TBPTT OOMs at `w = 2,048`).
- **Machine-precision exact inside each layer:** `<= 2.89e-15` vs. fp64 BPTT across all 5 architectures (CPU and GPU).
- **Tiny adapters:** Save or reset only `A_r` (`~1.5 MiB` at 130M, `~12 MiB` at 1.3B; setting `A_r = 0` restores exact frozen weights).

## Install

```bash
pip install git+https://github.com/SamCousinsGB/rightlora.git

# With HuggingFace Hub support for pretrained Mamba-2 streaming:
pip install "rightlora[hf] @ git+https://github.com/SamCousinsGB/rightlora.git"
```

## 1. Run the 2-Second Quickstart (No Downloads)

Verifies exact BPTT parity across all 5 architectures and runs a live online streaming loop on a 2-layer Gated DeltaNet LM:

```bash
python examples/quickstart.py
```

## 2. Stream-Adapt a Pretrained Mamba-2 Model on Your Own File

Adapt `state-spaces/mamba2-130m` or `state-spaces/mamba2-1.3b` online on any local text or source-code file (CPU or CUDA/ROCm GPU):

```bash
rightlora-adapt \
  --model state-spaces/mamba2-130m \
  --file README.md \
  --lr 5e-4 \
  --reset-every 2048 \
  --compare-frozen \
  --save my_adapter.pt \
  --prompt "RightLoRA computes"
```

Or in Python:

```python
from rightlora.mamba2 import RightLoRAMamba2

lm = RightLoRAMamba2.from_pretrained("state-spaces/mamba2-130m", rank=8)
lm.adapt_text(open("README.md").read(), lr=5e-4, reset_every=2048)

print(lm.generate("RightLoRA computes", max_new_tokens=48))
lm.save_adapter("my_adapter.pt")   # saves tiny A_r + B_r only
lm.reset_adapter()                 # restores exact frozen model
```

## 3. Attach RightLoRA to Custom Models

```python
from rightlora import wrap_rightlora

model = wrap_rightlora(model, rank=8, alpha=8.0,
                       target_cells={"v_proj": (M, k)}, use_cpp=True)
adapter = model.rightlora_adapters["v_proj"]

# Per streaming token t (zero BPTT graph; O(rk) trace update):
adapter.state.update_gdn(z_t=adapter.state.project_z(u_t),
                         lam_t=lam_t, beta_t=beta_t, k_hat_t=k_hat_t, q_t=q_t)
adapter.compute_grad(g_t=g_t)  # exact fixed-weight BPTT grad in adapter.A_r.grad
```

## Supported Architectures & Roadmap

| Architecture | Exact `O(Mrk)` PyTorch | C++17 AVX2 CPU | Chunkwise GPU (PyTorch) | Fused Triton / FLA Plugin |
| :--- | :---: | :---: | :---: | :---: |
| **Mamba-2 / SSD** | Ready | Ready | Ready (+ HF `mamba2-*` wrapper) | Planned ([spec](docs/TRITON_PLUGIN_SPEC.md)) |
| **Gated DeltaNet (GDN)** | Ready | Ready | Ready | Planned ([spec](docs/TRITON_PLUGIN_SPEC.md)) |
| **GLA** | Ready | Ready | Ready | Planned |
| **RWKV-7 "Goose"** | Ready | Ready | Ready (CPU/PyTorch) | Planned |
| **xLSTM-mLSTM (Eq. 77)** | Ready | PyTorch | PyTorch | Planned |
| **Mamba-1 / Griffin** | Not supported (left-diagonal decay breaks Theorem 2 compression) | - | - | - |

Want to help build the fused Triton kernel (`flash-linear-attention` / `mamba-ssm`)? See [docs/TRITON_PLUGIN_SPEC.md](docs/TRITON_PLUGIN_SPEC.md) for the exact kernel contract (`r/P` ~12.5% extra FLOPs) and acceptance tests.

## Optional: Build the C++17 AVX2 CPU Microkernel

Pure PyTorch works out of the box. For fast single-thread CPU streaming (`0.33-0.63 us/step`), compile `csrc/rightlora_avx2_kernel.cpp`:

```bash
# Linux (g++)
g++ -O3 -mavx2 -mfma -shared -fPIC -std=c++17 csrc/rightlora_avx2_kernel.cpp -o csrc/rightlora_avx2_kernel.so

# macOS (clang++; omit -mavx2 -mfma on Apple Silicon)
clang++ -O3 -shared -fPIC -std=c++17 csrc/rightlora_avx2_kernel.cpp -o csrc/rightlora_avx2_kernel.dylib

# Windows (MSVC x64 Developer Prompt)
cl /nologo /O2 /arch:AVX2 /LD /EHsc /std:c++17 csrc\rightlora_avx2_kernel.cpp /Fe:csrc\rightlora_avx2_kernel.dll
```

Run the exactness + AVX2 parity suite and SHA-256 package lock check:

```bash
python tests/test_rightlora_exactness.py
```

## Caveats to Know Before Using

- **Value paths & frozen `B_r`:** Exactness applies to right-action value paths with frozen `B_r` at fixed weights (continual updates introduce standard RTRL drift).
- **Deep 0-hop truncation:** Credit is exact inside each layer and 0-hop across layers. Mid/upper layers stay tightly aligned (`+0.93` to `+0.95` on 1.3B/1.5B prose), while earliest-layer induction alignment drops near `d = 0`.
- **Periodic resets on long Mamba-2 streams:** Pretrained 2,048-context Mamba-2 models suffer length-extrapolation collapse past ~3k tokens if hidden states are never reset; keep `--reset-every 2048` on long streams (under resets at 1.3B, RightLoRA beats matched `TBPTT-w32` on 10/10 held-out Basque streams in less VRAM).
- **Dense vs. sparse speed:** Vectorized PyTorch dense every-token streaming runs ~3x slower than frozen inference; fused Triton kernels are needed for production GPU throughput.

## Paper & Reproduction

- Full experiment scripts, sealed JSON logs, and reproduction commands: [REPRODUCE.md](REPRODUCE.md)
- Six core files (`src/rightlora/*.py` + `csrc/rightlora_avx2_kernel.cpp`) are SHA-256-locked in `configs/protocol_rightlora.json`.

```bibtex
@article{cousins2026rightlora,
  title   = {RightLoRA: Constant-Memory Value-Path Credit for Matrix-State Language Models},
  author  = {Cousins, Sam},
  year    = {2026},
  note    = {Preprint}
}
```

MIT License ([LICENSE](LICENSE)).

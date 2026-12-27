# RightLoRA

[![CI](https://github.com/SamCousinsGB/rightlora/actions/workflows/ci.yml/badge.svg)](https://github.com/SamCousinsGB/rightlora/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25640126.svg)](https://doi.org/10.5281/zenodo.25640126)
[![Website](https://img.shields.io/badge/Website-dendritic.uk-d8b254)](https://dendritic.uk)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0004--6233--9920-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0004-6233-9920)
[![Google Scholar](https://img.shields.io/badge/Google%20Scholar-Sam%20Cousins-4285F4?logo=googlescholar&logoColor=white)](https://scholar.google.com/citations?user=mbJu-icAAAAJ&hl=en)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Adapt Mamba-2, GLA, Gated DeltaNet, RWKV-7, and xLSTM-mLSTM online in constant `O(1)` memory, with optional local cross-layer credit via `RightLoRA-Stitch-w`.**

Backpropagation Through Time (BPTT) stores an activation graph that grows linearly with stream length `T` and runs out of VRAM on long streams. **RightLoRA** uses value-path LoRA with a frozen down-projection (`B_r`). Because key-side state transitions multiply the per-head matrix state from the *right* while value LoRA acts from the *left*, exact fixed-weight BPTT gradients collapse into a tiny `r x k` running trace (`Xi_t`) per head.

To bridge deep 0-hop truncation without losing `O(1)` scaling in `T`, **RightLoRA-Stitch-w** injects the saved boundary trace `Xi` into each chunk's entry state via a single stop-gradient line (`H_init = sg(H) + (A_r - sg(A_r)) @ sg(Xi)`), unifying `w`-step nonlinear cross-layer credit with unbounded intra-layer eligibility in standard autograd.

- **Flat memory:** `1.5-12.0 MiB` of trace state at 1.3B-1.5B scale (`3.11 GiB` for 0-hop / `3.18 GiB` for `Stitch-w32` flat VRAM on 48L Mamba-2-1.3B, where uncheckpointed TBPTT OOMs at `w = 2,048`).
- **Machine-precision exact:** Single-layer 0-hop matches fp64 BPTT to `<= 2.89e-15` across all 5 architectures (CPU and GPU); `Stitch-w` reduces to 0-hop at `w = 1` (`<= 2.86e-15`) and Full BPTT at `w = T` (`0.00e+00`).
- **Stronger deep adaptation (`Stitch-w32`):** Lifts 48L Mamba-2-1.3B 64-token induction cosine from `+0.695` to `+0.891` (`L4: +0.021 -> +0.828`) and beats both 0-hop and `TBPTT-w32` on matched-LR 8k Basque streaming (`27.65` un-reset, `10/10` and `9/10`; `25.83` reset-2048, `9/10` and `10/10`) in flat `3.18 GiB` VRAM.
- **Tiny adapters:** Save or reset only `A_r` (`~1.5 MiB` at 130M, `~12 MiB` at 1.3B; setting `A_r = 0` restores exact frozen weights).

## Install

```bash
pip install git+https://github.com/SamCousinsGB/rightlora.git

# With HuggingFace Hub support for pretrained Mamba-2 streaming:
pip install "rightlora[hf] @ git+https://github.com/SamCousinsGB/rightlora.git"
```

## 1. Run the 2-Second Quickstart (No Downloads)

Verifies exact BPTT parity across all 5 architectures, runs a live 2-layer Gated DeltaNet streaming loop, and demonstrates `RightLoRA-Stitch-w` on a 4-layer nonlinear Mamba-2 stack:

```bash
python examples/quickstart.py
```

## 2. Stream-Adapt a Pretrained Mamba-2 Model on Your Own File

Adapt `state-spaces/mamba2-130m` or `state-spaces/mamba2-1.3b` online on any local text or source-code file (CPU or CUDA/ROCm GPU). Uses `RightLoRA-Stitch-w` (`w = chunk-size`) by default; pass `--no-stitch` for pure 0-hop RightLoRA:

```bash
rightlora-adapt \
  --model state-spaces/mamba2-130m \
  --file README.md \
  --lr 5e-4 \
  --chunk-size 32 \
  --reset-every 2048 \
  --compare-frozen \
  --save my_adapter.pt \
  --prompt "RightLoRA computes"
```

Or in Python:

```python
from rightlora.mamba2 import RightLoRAMamba2

lm = RightLoRAMamba2.from_pretrained("state-spaces/mamba2-130m", rank=8)
lm.adapt_text(open("README.md").read(), lr=5e-4, chunk_size=32, reset_every=2048, stitch=True)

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

| Architecture | Exact `O(Mrk)` PyTorch | C++17 AVX2 CPU | Chunkwise GPU + `Stitch-w` | Fused Triton / FLA Plugin |
| :--- | :---: | :---: | :---: | :---: |
| **Mamba-2 / SSD** | Ready | Ready | Ready (+ HF `mamba2-*` wrapper) | Planned ([spec](docs/TRITON_PLUGIN_SPEC.md)) |
| **Gated DeltaNet (GDN)** | Ready | Ready | Ready (`src/p3_crosslayer.py`) | Planned ([spec](docs/TRITON_PLUGIN_SPEC.md)) |
| **GLA** | Ready | Ready | Ready (`src/p3_crosslayer.py`) | Planned |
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

Run the exactness, Stitch-w, and SHA-256 package lock suites:

```bash
python tests/test_rightlora_exactness.py
python tests/test_stitch_mamba2.py
python scripts/p3_unit_checks.py
```

## Caveats to Know Before Using

- **Value paths & frozen `B_r`:** Exactness applies to right-action value paths with frozen `B_r` at fixed weights (continual updates introduce standard RTRL drift).
- **Deep 0-hop vs. `Stitch-w` boundary:** Pure 0-hop credit is exact inside each layer and tightly aligned in mid/upper layers (`+0.93` to `+0.95` on 1.3B/1.5B prose), while earliest-layer induction alignment drops near `d = 0`. `RightLoRA-Stitch-w` restores cross-layer credit within each `w`-token chunk (`O(w)` memory, `O(1)` in `T`), yet still omits cross-layer paths whose upper-layer storage lag is `>= w` (L0 plateaus at `+0.453` on Mamba-2-1.3B and `+0.253` on RWKV-7-1.5B for a 64-token distractor at `w = 32`).
- **Periodic resets on long Mamba-2 streams:** Pretrained 2,048-context Mamba-2 models suffer length-extrapolation collapse past ~3k tokens if hidden states are never reset; keep `--reset-every 2048` on long streams.
- **Dense vs. sparse speed:** Vectorized PyTorch dense every-token streaming runs ~3x slower than frozen inference (`Stitch-w32` adds ~11-16% throughput overhead and +19-23 MiB VRAM over matched `TBPTT-w32`); fused Triton kernels are needed for production GPU throughput.

## Paper & Reproduction

- Preprint (Zenodo DOI): [https://doi.org/10.5281/zenodo.25640126](https://doi.org/10.5281/zenodo.25640126)
- Author: Sam Cousins ([dendritic.uk](https://dendritic.uk) | [ORCID: 0009-0004-6233-9920](https://orcid.org/0009-0004-6233-9920) | [Google Scholar](https://scholar.google.com/citations?user=mbJu-icAAAAJ&hl=en))
- Full experiment scripts, sealed JSON logs, and reproduction commands: [REPRODUCE.md](REPRODUCE.md)
- Complete theorem-to-log provenance and extension SHA-256 digests: [evidence_map.json](evidence_map.json)
- Six core files (`src/rightlora/*.py` + `csrc/rightlora_avx2_kernel.cpp`) are SHA-256-locked in `configs/protocol_rightlora.json`.

```bibtex
@misc{cousins2026rightlora,
  title     = {RightLoRA: Constant-Memory Value-Path Credit for Matrix-State Language Models},
  author    = {Cousins, Sam},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25640126},
  url       = {https://doi.org/10.5281/zenodo.25640126}
}
```

MIT License ([LICENSE](LICENSE)).

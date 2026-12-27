# RightLoRA

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SamCousinsGB/rightlora/blob/main/examples/rightlora_colab.ipynb)
[![CI](https://github.com/SamCousinsGB/rightlora/actions/workflows/ci.yml/badge.svg)](https://github.com/SamCousinsGB/rightlora/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25640125.svg)](https://doi.org/10.5281/zenodo.25640125)
[![Website](https://img.shields.io/badge/Website-dendritic.uk-d8b254)](https://dendritic.uk)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Online LoRA adaptation for linear-time sequence models (Mamba-2, Gated DeltaNet, GLA, RWKV-7, and xLSTM-mLSTM) in flat memory. Stream a long document or an entire codebase through a frozen model without storing a growing BPTT graph, save a tiny `.pt` adapter (`~1.5 MiB` at 130M, `~12 MiB` at 1.3B), and roll back to the exact base weights at any time.

```python
from rightlora.mamba2 import RightLoRAMamba2

lm = RightLoRAMamba2.from_pretrained("state-spaces/mamba2-130m", rank=8)
lm.adapt_directory("./my_project", lr=5e-4, reset_every=2048)

print(lm.generate("def ", max_new_tokens=48))
lm.save_adapter("my_project.pt")   # ~1.5 MiB adapter only
lm.reset_adapter()                 # restores exact frozen model
```

![48-Layer Mamba-2-1.3B Peak VRAM: RightLoRA vs. TBPTT](assets/vram_scaling.png)

## Install

```bash
# Core PyTorch library (Mamba-2, GLA, Gated DeltaNet, RWKV-7, xLSTM-mLSTM)
pip install git+https://github.com/SamCousinsGB/rightlora.git

# With HuggingFace Hub support for pretrained Mamba-2 checkpoints
pip install "rightlora[hf] @ git+https://github.com/SamCousinsGB/rightlora.git"
```

Or click **Open in Colab** above to run the full walkthrough on a free Colab GPU with no local setup.

## CLI Usage

Adapt a pretrained Mamba-2 model on a single file or an entire folder, compare frozen vs. adapted output, and save the adapter:

```bash
# Adapt on a single file and compare frozen vs. adapted generation
rightlora-adapt \
  --model state-spaces/mamba2-130m \
  --file README.md \
  --compare-frozen \
  --save readme_adapter.pt \
  --prompt "RightLoRA"

# Adapt across a code repo (skips .git, .venv, node_modules, binaries)
rightlora-adapt \
  --model state-spaces/mamba2-130m \
  --dir ./src \
  --ext .py,.md \
  --max-tokens 8192 \
  --save repo_adapter.pt

# Reload a saved adapter later without re-adapting
rightlora-adapt \
  --model state-spaces/mamba2-130m \
  --load repo_adapter.pt \
  --prompt "def "
```

Pass `--no-stitch` if you want pure 0-hop mode (zero chunk autograd graph at all).

## Examples

- [`examples/rightlora_colab.ipynb`](examples/rightlora_colab.ipynb) - Interactive notebook (exactness check + live `mamba2-130m` adaptation + save/reset).
- [`examples/quickstart.py`](examples/quickstart.py) - 2-second offline demo verifying BPTT parity across all 5 architectures plus a 2-layer streaming run (no downloads).
- [`examples/adapt_repo.py`](examples/adapt_repo.py) - Adapt Mamba-2 on any local folder and print before/after completions.
- [`examples/custom_layer.py`](examples/custom_layer.py) - Minimal template for wrapping your own PyTorch Gated DeltaNet / GLA / Mamba-2 / RWKV-7 layer.

## Wrap Your Own PyTorch Layer

If you have your own linear-time recurrence with a value projection `v_proj`, attach RightLoRA directly:

```python
from rightlora import wrap_rightlora

wrap_rightlora(model, rank=8, alpha=8.0, target_cells={"v_proj": (M, k)})
adapter = model.rightlora_adapters["v_proj"]

# Inside your streaming step (no BPTT graph; O(Mrk) running trace):
adapter.state.update_gdn(
    z_t=adapter.state.project_z(u_t),
    lam_t=lam_t, beta_t=beta_t, k_hat_t=k_hat_t, q_t=q_t,
)
adapter.compute_grad(g_t=g_t)  # accumulates exact fixed-weight BPTT grad into adapter.A_r.grad
```

See [`examples/custom_layer.py`](examples/custom_layer.py) for a complete runnable script.

## When to Use RightLoRA (and When Not To)

**Good fit:**
- You are running a linear-time / matrix-state model (Mamba-2, GDN, GLA, RWKV-7, mLSTM) and want online or test-time adaptation over long streams without VRAM growing with stream length.
- You want tiny, hot-swappable per-session adapters (`A_r` only) that reset cleanly to exact frozen weights.

**Not a fit (yet):**
- Standard Softmax Transformers (they do not have a fixed-size right-action state matrix).
- Mamba-1 or Griffin (their left-diagonal decays break the low-rank trace compression).
- Production high-throughput GPU training today: the current GPU path is pure PyTorch (~3x slower than frozen inference when updating every token). A fused Triton kernel for `flash-linear-attention` / `mamba-ssm` is the open next step; see [`docs/TRITON_PLUGIN_SPEC.md`](docs/TRITON_PLUGIN_SPEC.md) for the exact kernel contract (`r / P` ~12.5% extra FLOPs).

## How It Works (Short Version)

In Mamba-2, GLA, Gated DeltaNet, RWKV-7, and xLSTM-mLSTM, the recurrent state matrix `H_t` (`P x k`) only receives non-scalar transitions on its right (key) side. If you add a value-path LoRA adapter `A_r B_r` with the down-projection `B_r` frozen, `A_r` acts on the left side and commutes with the recurrence.

Because of that symmetry, exact fixed-weight single-layer BPTT collapses into a small `r x k` running trace `Xi_t` per head (`<= 2.89e-15` relative error vs. fp64 BPTT across all 5 architectures). For multi-layer stacks, `RightLoRA` stitches `Xi_t` into each chunk's entry state via a single stop-gradient line (`H_init = sg(H) + (A_r - sg(A_r)) @ sg(Xi)`), recovering local cross-layer credit within each `w`-token chunk while keeping VRAM flat in total stream length `T`.

**Practical caveats:**
- Keep `--reset-every 2048` on long streams with pretrained `mamba2-130m` / `mamba2-1.3b` (their 2,048-token pretraining context drifts past ~3k tokens if hidden states are never reset).
- Chunk stitching bridges cross-layer paths whose upper-layer interaction stays inside a single `w`-token chunk (`chunk_size`); cross-layer paths that cross a chunk boundary (all upper-layer lags `>= w`, plus an average `lag / w` fraction of shorter lags) are still truncated.

## Supported Architectures

| Architecture | Exact `O(Mrk)` PyTorch | C++17 AVX2 CPU | Chunkwise GPU + Stitch | Fused Triton Kernel |
| :--- | :---: | :---: | :---: | :---: |
| **Mamba-2 / SSD** | Ready | Ready | Ready (+ HF `mamba2-*` wrapper) | Planned ([spec](docs/TRITON_PLUGIN_SPEC.md)) |
| **Gated DeltaNet (GDN)** | Ready | Ready | Ready (`src/p3_crosslayer.py`) | Planned ([spec](docs/TRITON_PLUGIN_SPEC.md)) |
| **GLA** | Ready | Ready | Ready (`src/p3_crosslayer.py`) | Planned |
| **RWKV-7** | Ready | Ready | Ready (CPU/PyTorch) | Planned |
| **xLSTM-mLSTM** | Ready | PyTorch | PyTorch | Planned |
| **Mamba-1 / Griffin** | Unsupported | - | - | - |

## Optional: Build the C++17 AVX2 CPU Kernel

Pure PyTorch works out of the box. For fast single-thread CPU streaming (`0.33-0.63 us/step`), compile `csrc/rightlora_avx2_kernel.cpp`:

```bash
# Linux (g++)
g++ -O3 -mavx2 -mfma -shared -fPIC -std=c++17 csrc/rightlora_avx2_kernel.cpp -o csrc/rightlora_avx2_kernel.so

# macOS (clang++; omit -mavx2 -mfma on Apple Silicon)
clang++ -O3 -shared -fPIC -std=c++17 csrc/rightlora_avx2_kernel.cpp -o csrc/rightlora_avx2_kernel.dylib

# Windows (MSVC x64 Developer Prompt)
cl /nologo /O2 /arch:AVX2 /LD /EHsc /std:c++17 csrc\rightlora_avx2_kernel.cpp /Fe:csrc\rightlora_avx2_kernel.dll
```

Run the test suite (exactness, Stitch-w, CLI/directory ingestion, and SHA-256 package lock):

```bash
python tests/test_rightlora_exactness.py
python tests/test_stitch_mamba2.py
python tests/test_mamba2_cli_and_dir.py
python scripts/p3_unit_checks.py
python scripts/verify_v8_paper_numbers.py --require-lr-fairness
```

## Paper, Reproduction & Citation

- Preprint (Zenodo, all versions): [https://doi.org/10.5281/zenodo.25640125](https://doi.org/10.5281/zenodo.25640125) (v1.1.0: [10.5281/zenodo.25695933](https://doi.org/10.5281/zenodo.25695933))
- Author: Sam Cousins ([dendritic.uk](https://dendritic.uk) | [ORCID](https://orcid.org/0009-0004-6233-9920) | [Google Scholar](https://scholar.google.com/citations?user=mbJu-icAAAAJ&hl=en))
- Experiment scripts, sealed JSON logs, and full reproduction commands: [REPRODUCE.md](REPRODUCE.md)
- Core SHA-256 hash reconciliation (pre-rename `ralora` to `rightlora` + unified diffs): [docs/CORE_HASH_CHANGELOG.md](docs/CORE_HASH_CHANGELOG.md)
- Artifact and SHA-256 provenance map: [evidence_map.json](evidence_map.json)

```bibtex
@misc{cousins2026rightlora,
  title     = {RightLoRA: Constant-Memory Value-Path Credit for Matrix-State Language Models},
  author    = {Cousins, Sam},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25640125},
  url       = {https://doi.org/10.5281/zenodo.25640125}
}
```

MIT License ([LICENSE](LICENSE)).

# Reproduction Guide for RightLoRA

This guide documents the exact commands required to reproduce all unit tests, sealed JSON experiment logs, figures, LaTeX tables, automated number checks, and the compiled PDF for **RightLoRA** (Right-Action Online LoRA). The frozen Python package lives at `src/rightlora` with its C++17 AVX2 kernel at `csrc/rightlora_avx2_kernel.cpp` and SHA-256 lock manifest at `configs/protocol_rightlora.json`.

## 1. Environment and Frozen Package Lock

CPU experiments use Python 3.10+, PyTorch, NumPy, SciPy, Matplotlib, a C++17 AVX2 compiler (for `csrc/rightlora_avx2_kernel.cpp`), and Tectonic (for PDF compilation) inside `.venv_repro_clean`. GPU chunkwise and live 1.3B experiments run on an AMD Radeon RX 7900 XTX (24 GB VRAM) using ROCm 7.2.1 + PyTorch 2.9.1+rocm7.2.1 inside `.venv_gpu_amd`.

```powershell
# 1. Verify the 6 SHA-256 frozen package hashes and run all 7 exactness unit test suites
.\.venv_repro_clean\Scripts\python.exe tests\test_rightlora_exactness.py
```

The six frozen package files locked in `configs/protocol_rightlora.json` (protocol ID `RightLoRA_blind51001`) are:
- `src/rightlora/__init__.py`
- `src/rightlora/adapters.py`
- `src/rightlora/cells.py`
- `src/rightlora/fast_cpp.py`
- `src/rightlora/verify.py`
- `csrc/rightlora_avx2_kernel.cpp`

## 2. Running the Sealed Experimental Suites

Each evaluation script automatically verifies the 6 SHA-256 locks at startup and writes deterministic JSON logs into `results/`:

```powershell
# Section 4: Single-layer exactness (600 runs), 2L/4L alignment, AVX2 speed, lazy skip, and RAM footprints
# -> results/v7_suite1_exactness_and_speed.json
.\.venv_repro_clean\Scripts\python.exe scripts\v7_suite1_exactness_and_speed.py

# Section 4 & 6: Vectorized chunkwise-parallel GPU exactness and 24L/48L/64L RX 7900 XTX VRAM/speed benchmarks
# -> results/v7_chunkwise_gpu_bench.json
.\.venv_gpu_amd\Scripts\python.exe scripts\v7_chunkwise_gpu_bench.py

# Section 5: Locked 10-seed MQAR-Shift, CodeLM-Shift, real-file streaming, and ablations D1-D4
# -> results/v7_suite2_streaming_benchmarks.json
.\.venv_repro_clean\Scripts\python.exe scripts\v7_suite2_streaming_benchmarks.py

# Section 4, Section 5 & Appendix B: CodeLM Block-BPTT extended LR + Xi_t block-reset control,
# and non-degenerate Beck et al. (2024) Eq. (77) log-stabilized mLSTM exactness (120 runs)
# -> results/v7_r1_controls.json
.\.venv_repro_clean\Scripts\python.exe scripts\v7_r1_controls.py

# Section 6: Pretrained 12L RWKV-7-0.1B and 24L Mamba-2-130M exactness, RAM, schema-shift, and 2k Basque OOD
# -> results/v7_suite3_pretrained_llm_cpu.json
.\.venv_repro_clean\Scripts\python.exe scripts\v7_suite3_pretrained_llm_cpu.py

# Section 6 & Appendix B: Independent per-arm learning-rate fairness sweeps and seed-51002 diagnostic
# -> results/v7_suite3_lr_fairness.json
.\.venv_repro_clean\Scripts\python.exe scripts\v7_suite3_lr_fairness.py

# Section 6: Pretrained 48L Mamba-2-1.3B and 24L RWKV-7-1.5B exactness, all-layer cosines, live RAM & CPU speed
# -> results/v7_scale_1b_check.json
.\.venv_repro_clean\Scripts\python.exe scripts\v7_scale_1b_check.py

# Section 6: Long-horizon n=10 unseen 8,192-token Basque Wikipedia streaming on 24L Mamba-2-130M (CPU)
# -> results/v7_ood_long_stream.json
.\.venv_repro_clean\Scripts\python.exe scripts\v7_ood_long_stream.py

# Section 6: Live GPU online adaptation of 48L Mamba-2-1.3B (n=10 8k Basque + SVD-B_r + VRAM ladder on RX 7900 XTX)
# -> results/v7_gpu_1b_live_adapt.json
.\.venv_gpu_amd\Scripts\python.exe scripts\v7_gpu_1b_live_adapt.py

# Section 6: torch.utils.checkpoint GPU TBPTT ladder (w=32..8192) & n=6 8k English tech/code streams on 48L 1.3B
# -> results/v7_gpu_1b_en_and_ckpt.json
.\.venv_gpu_amd\Scripts\python.exe scripts\v7_gpu_1b_en_and_ckpt.py

# Section 6: Parity & reset controls (HF Mamba2ForCausalLM T=8192 parity, periodic reset-every-2048 controls
# & collapse-free 1.3B OOD adaptation, checkpointed TBPTT C_sub in {128, 256} ablation, and TBPTT-w128 accuracy)
# -> results/v7_r2_controls.json
.\.venv_gpu_amd\Scripts\python.exe scripts\v7_r2_controls.py

# Section 6: Matched-cadence TBPTT-w32 baselines (1.3B reset-every-2048 & 130M un-reset on RX 7900 XTX)
# -> results/v7_r3_w32_baselines.json
.\.venv_gpu_amd\Scripts\python.exe scripts\v7_r3_w32_baselines.py
```

Pretrained open-weights checkpoints downloaded via HuggingFace Hub:
- `BlinkDL/rwkv-7-world` (`RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth`, `RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth`)
- `state-spaces/mamba2-130m` (`pytorch_model.bin`)
- `state-spaces/mamba2-1.3b` (`pytorch_model.bin`)

## 3. Regenerating Figures, LaTeX Tables, PDF, and Verification Gates

```powershell
# Regenerate all 5 PDF/PNG figures and all 12 LaTeX tables from sealed JSON logs
.\.venv_repro_clean\Scripts\python.exe scripts\generate_v7_figures_and_tables.py

# Compile main.pdf via Tectonic
Push-Location paper_v7
tectonic -X compile main.tex
Pop-Location

# Verify 100% SHA-256 lock parity, evidence map, bibliography, hygiene, and JSON-to-LaTeX numbers
.\.venv_repro_clean\Scripts\python.exe scripts\verify_v7_paper_numbers.py --require-lr-fairness
```

## 4. Manuscript-to-Artifact Traceability Map

| Manuscript Component (Rendered PDF Table / Fig.) | LaTeX File / Script | Sealed JSON Artifact |
| :--- | :--- | :--- |
| Section 4, Table 3 (Speed & Memory) & App. Table 9 (Exactness) | `tab4_suite1_speed_ram.tex`, `tab3_suite1_exactness.tex` (`scripts/v7_suite1_exactness_and_speed.py`) | `results/v7_suite1_exactness_and_speed.json` |
| Section 4 (mLSTM control) & App. Table 13 (Control 2) | `tab11_r1_controls.tex` (`scripts/v7_r1_controls.py`) | `results/v7_r1_controls.json` |
| Section 4 & 6, Fig. 5A/5D, Table 5 (1.3B--1.5B CPU & RX 7900 XTX Chunkwise) | `tab12_scale1b_and_gpu_chunk.tex` (`scripts/v7_scale_1b_check.py`, `scripts/v7_chunkwise_gpu_bench.py`) | `results/v7_scale_1b_check.json`, `results/v7_chunkwise_gpu_bench.json` |
| Section 5, Figs. 2--3, Table 4 (CodeLM/RealText), App. Tables 10--11 (MQAR, Ablations) | `tab6_suite2_codelm_realtext.tex`, `tab5_suite2_mqar.tex`, `tab7_suite2_ablations.tex` (`scripts/v7_suite2_streaming_benchmarks.py`) | `results/v7_suite2_streaming_benchmarks.json` |
| Section 5 (CodeLM carryover control) & App. Table 13 (Control 1) | `tab11_r1_controls.tex` (`scripts/v7_r1_controls.py`) | `results/v7_r1_controls.json` |
| Section 6, Figs. 1B & 4, Table 6 (Pretrained Schema Shift & Short Basque) | `tab8_suite3_pretrained.tex` (`scripts/v7_suite3_pretrained_llm_cpu.py`) | `results/v7_suite3_pretrained_llm_cpu.json` |
| Section 6, Fig. 5B--5C (incl. Checkpointed TBPTT & Segment Ablation), Table 7 (8k Basque 130M CPU/GPU, 1.3B GPU Basque un-reset & reset-2048, TBPTT-w32/w128, & 8k English) | `tab13_ood8k_130m_and_1b_gpu.tex` (`scripts/v7_ood_long_stream.py`, `scripts/v7_gpu_1b_live_adapt.py`, `scripts/v7_gpu_1b_en_and_ckpt.py`, `scripts/v7_r2_controls.py`, `scripts/v7_r3_w32_baselines.py`) | `results/v7_ood_long_stream.json`, `results/v7_gpu_1b_live_adapt.json`, `results/v7_gpu_1b_en_and_ckpt.json`, `results/v7_r2_controls.json`, `results/v7_r3_w32_baselines.json` |
| Section 6 & App. Table 12 (LR Fairness & Seed-51002 Diagnostic) | `tab9_suite3_lr_fairness.tex` (`scripts/v7_suite3_lr_fairness.py`) | `results/v7_suite3_lr_fairness.json` |
| App. Table 8 (SHA-256 Lock Manifest & Dev-Tuned LRs) | `tab10_protocol_and_lrs.tex` (`configs/protocol_rightlora.json`, streaming benchmark log) | `configs/protocol_rightlora.json`, `results/v7_suite2_streaming_benchmarks.json` |
| Evidence map | `paper_v7/evidence_map.json` | All logs above |

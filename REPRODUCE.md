# Reproduction Guide for RightLoRA

This guide documents the exact commands required to reproduce all unit tests, sealed JSON experiment logs, figures, LaTeX tables, automated number checks, and the compiled PDF for **RightLoRA** (Right-Action Online LoRA). The frozen Python package lives at `src/rightlora` with its C++17 AVX2 kernel at `csrc/rightlora_avx2_kernel.cpp` and SHA-256 lock manifest at `configs/protocol_rightlora.json`.

## 1. Environment and Frozen Package Lock

CPU experiments use Python 3.10+, PyTorch, NumPy, SciPy, Matplotlib, a C++17 AVX2 compiler (for `csrc/rightlora_avx2_kernel.cpp`), and Tectonic (for PDF compilation) inside `.venv_repro_clean`. GPU chunkwise and live 1.3B experiments run on an AMD Radeon RX 7900 XTX (24 GB VRAM) using ROCm 7.2.1 + PyTorch 2.9.1+rocm7.2.1 inside `.venv_gpu_amd`.

```powershell
# 1. Verify the 6 SHA-256 frozen package hashes and run all 7 exactness unit test suites
.\.venv_repro_clean\Scripts\python.exe tests\test_rightlora_exactness.py
```

The six frozen core package files locked in `configs/protocol_rightlora.json` (protocol ID `RightLoRA_blind51001`) are:
- `src/rightlora/__init__.py`
- `src/rightlora/adapters.py`
- `src/rightlora/cells.py`
- `src/rightlora/fast_cpp.py`
- `src/rightlora/verify.py`
- `csrc/rightlora_avx2_kernel.cpp`

The Section 6.6 `RightLoRA-Stitch-w` and exploratory diagonal Fisher extensions live in separate extension modules without altering the frozen `src/rightlora/` core; their SHA-256 digests are recorded in `paper_v8/evidence_map.json` and Appendix Table 9:
- `src/p3_crosslayer.py`
- `src/p3_infinite_memory.py`
- `scripts/p3_unit_checks.py`

## 2. Running the Sealed Experimental Suites

Each core evaluation script in Sections 4--6.5 automatically verifies the 6 core SHA-256 locks at startup and writes deterministic JSON logs into `results/`. The Section 6.6 extension scripts import the extension modules above and write deterministic JSON logs into `results/` (with CPU Proposition 1 endpoint checks logged via `scripts/v8_log_stitch_unit_checks.py`, which also verifies the 6 core SHA-256 locks and records extension digests):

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

# Section 3.5 (Proposition 1): Exact fp64 unit checks for RightLoRA-Stitch-w (w=1 == 0-hop, w=T == Full BPTT, plus alpha != r) on CPU
# -> results/v8_stitch_unit_checks.json
.\.venv_repro_clean\Scripts\python.exe scripts\v8_log_stitch_unit_checks.py

# Section 6.6: Pretrained induction alignment for RightLoRA-Stitch-w (24L 130M, 48L 1.3B, 24L RWKV-7-1.5B)
# -> results/p3_gate2a_exact_paper2_induction.json
.\.venv_gpu_amd\Scripts\python.exe scripts\p3_gate2a_exact_paper2_induction.py

# Section 6.6: Live 8,192-token Basque streaming with RightLoRA-Stitch-w32 (130M un-reset, 1.3B un-reset & reset-2048, VRAM ladder)
# -> results/p3_gate2b_basque8k_stitch_gpu.json
.\.venv_gpu_amd\Scripts\python.exe scripts\p3_gate2b_basque8k_stitch_gpu.py

# Section 6.6: Matched-grid 1.3B Basque fair controls (1.5e-3 and 2.0e-3) and n=6 8k English streaming with Stitch-w32
# -> results/p3_gate2b_fair_controls_and_en8k.json
.\.venv_gpu_amd\Scripts\python.exe scripts\p3_gate2b_fair_controls_and_en8k.py

# Section 6.6: Matched-LR 32k diagonal Fisher diagnostic on 48L 1.3B
# -> results/p3_shota_gate2_32k.json
.\.venv_gpu_amd\Scripts\python.exe scripts\p3_shota_gate2_consolidation_32k.py

# Section 6.6: Exploratory 65,536-token 4-segment multi-domain stress test & diagonal Fisher step damping (2 disjoint streams, 48L 1.3B)
# -> results/p3_shota_gate3_64k.json
.\.venv_gpu_amd\Scripts\python.exe scripts\p3_shota_gate3_64k_multidomain.py
```

Pretrained open-weights checkpoints downloaded via HuggingFace Hub:
- `BlinkDL/rwkv-7-world` (`RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth`, `RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth`)
- `state-spaces/mamba2-130m` (`pytorch_model.bin`)
- `state-spaces/mamba2-1.3b` (`pytorch_model.bin`)

## 3. Regenerating Figures, LaTeX Tables, PDF, and Verification Gates

```powershell
# Regenerate all 6 PDF/PNG figures and all 13 LaTeX tables from sealed JSON logs
.\.venv_repro_clean\Scripts\python.exe scripts\generate_v8_figures_and_tables.py

# Compile main.pdf via Tectonic
Push-Location paper_v8
tectonic -X compile main.tex
Pop-Location

# Verify 100% SHA-256 lock parity, evidence map, bibliography, hygiene, and JSON-to-LaTeX numbers
.\.venv_repro_clean\Scripts\python.exe scripts\verify_v8_paper_numbers.py --require-lr-fairness
```

## 4. Manuscript-to-Artifact Traceability Map

| Manuscript Component (Rendered PDF Table / Fig.) | LaTeX File / Script | Sealed JSON Artifact |
| :--- | :--- | :--- |
| Section 4, Table 3 (Speed & Memory) & App. Table 10 (Exactness) | `tab4_suite1_speed_ram.tex`, `tab3_suite1_exactness.tex` (`scripts/v7_suite1_exactness_and_speed.py`) | `results/v7_suite1_exactness_and_speed.json` |
| Section 4 (mLSTM control) & App. Table 14 (Control 2) | `tab11_r1_controls.tex` (`scripts/v7_r1_controls.py`) | `results/v7_r1_controls.json` |
| Section 4 & 6, Fig. 5A/5D, Table 5 (1.3B--1.5B CPU & RX 7900 XTX Chunkwise) | `tab12_scale1b_and_gpu_chunk.tex` (`scripts/v7_scale_1b_check.py`, `scripts/v7_chunkwise_gpu_bench.py`) | `results/v7_scale_1b_check.json`, `results/v7_chunkwise_gpu_bench.json` |
| Section 5, Figs. 2--3, Table 4 (CodeLM/RealText), App. Tables 11--12 (MQAR, Ablations) | `tab6_suite2_codelm_realtext.tex`, `tab5_suite2_mqar.tex`, `tab7_suite2_ablations.tex` (`scripts/v7_suite2_streaming_benchmarks.py`) | `results/v7_suite2_streaming_benchmarks.json` |
| Section 5 (CodeLM carryover control) & App. Table 14 (Control 1) | `tab11_r1_controls.tex` (`scripts/v7_r1_controls.py`) | `results/v7_r1_controls.json` |
| Section 6, Figs. 1B & 4, Table 6 (Pretrained Schema Shift & Short Basque) | `tab8_suite3_pretrained.tex` (`scripts/v7_suite3_pretrained_llm_cpu.py`) | `results/v7_suite3_pretrained_llm_cpu.json` |
| Section 6, Fig. 5B--5C (incl. Checkpointed TBPTT & Segment Ablation), Table 7 (8k Basque 130M CPU/GPU, 1.3B GPU Basque un-reset & reset-2048, TBPTT-w32/w128, & 8k English) | `tab13_ood8k_130m_and_1b_gpu.tex` (`scripts/v7_ood_long_stream.py`, `scripts/v7_gpu_1b_live_adapt.py`, `scripts/v7_gpu_1b_en_and_ckpt.py`, `scripts/v7_r2_controls.py`, `scripts/v7_r3_w32_baselines.py`) | `results/v7_ood_long_stream.json`, `results/v7_gpu_1b_live_adapt.json`, `results/v7_gpu_1b_en_and_ckpt.json`, `results/v7_r2_controls.json`, `results/v7_r3_w32_baselines.json` |
| Section 6 & App. Table 13 (LR Fairness & Seed-51002 Diagnostic) | `tab9_suite3_lr_fairness.tex` (`scripts/v7_suite3_lr_fairness.py`) | `results/v7_suite3_lr_fairness.json` |
| Section 3.5 & 6.6, Fig. 6, Table 8 (RightLoRA-Stitch-w Exactness, Alignment & Live 8k Streaming) | `tab14_stitch.tex` (`scripts/v8_log_stitch_unit_checks.py`, `scripts/p3_gate2a_exact_paper2_induction.py`, `scripts/p3_gate2b_basque8k_stitch_gpu.py`, `scripts/p3_gate2b_fair_controls_and_en8k.py`) | `results/v8_stitch_unit_checks.json`, `results/p3_gate2a_exact_paper2_induction.json`, `results/p3_gate2b_basque8k_stitch_gpu.json`, `results/p3_gate2b_fair_controls_and_en8k.json` |
| Appendix C, Fig. 7, Table 15 (Exploratory 64k 2-Stream Diagonal Fisher Stress Test & 32k Diagnostic) | `tab15_64k_exploratory.tex` (`scripts/p3_shota_gate2_consolidation_32k.py`, `scripts/p3_shota_gate3_64k_multidomain.py`) | `results/p3_shota_gate2_32k.json`, `results/p3_shota_gate3_64k.json` |
| App. Table 9 (Core & Extension SHA-256 Digests & Dev-Tuned LRs) | `tab10_protocol_and_lrs.tex` (`configs/protocol_rightlora.json`, extension modules, streaming benchmark log) | `configs/protocol_rightlora.json`, `results/v7_suite2_streaming_benchmarks.json`, `results/v8_stitch_unit_checks.json` |
| Evidence map | `paper_v8/evidence_map.json` | All logs above |

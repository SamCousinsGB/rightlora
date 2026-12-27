# Reproduction Guide

Commands to reproduce the unit tests, JSON experiment logs, and figure/table outputs for **RightLoRA**. The core package is in `src/rightlora`, the optional C++17 AVX2 kernel is in `csrc/rightlora_avx2_kernel.cpp`, and the SHA-256 lock file is `configs/protocol_rightlora.json`.

## 1. Environment and Package Lock Check

CPU runs require Python 3.10+, PyTorch, NumPy, SciPy, Matplotlib, and a C++17 AVX2 compiler if building the optional CPU kernel. GPU runs were measured on a single 24 GiB AMD Radeon RX 7900 XTX (ROCm 7.2.1, PyTorch 2.9.1) and work on standard CUDA GPUs as well.

```bash
# Verify the 6 SHA-256 core package hashes, run unit tests, and cross-check all paper numbers against sealed JSON logs
python tests/test_rightlora_exactness.py
python tests/test_stitch_mamba2.py
python tests/test_mamba2_cli_and_dir.py
python scripts/p3_unit_checks.py
python scripts/verify_v8_paper_numbers.py --require-lr-fairness
```

For full reconciliation between the pre-rename (`src/ralora/`) SHA-256 hashes recorded in earlier Section 5 to 6.5 JSON logs and the current post-rename (`src/rightlora/`) hashes (including the exact unified `git diff` of all five changed files), see `docs/CORE_HASH_CHANGELOG.md`. Evaluation text corpora live under `data/pretrained_v7/` (see `data/pretrained_v7/README.md`).

The six core files locked in `configs/protocol_rightlora.json` (`RightLoRA_blind51001`) are:
- `src/rightlora/__init__.py`
- `src/rightlora/adapters.py`
- `src/rightlora/cells.py`
- `src/rightlora/fast_cpp.py`
- `src/rightlora/verify.py`
- `csrc/rightlora_avx2_kernel.cpp`

The chunk-boundary stitching (`RightLoRA-Stitch-w`) and exploratory diagonal Fisher modules live separately without modifying the locked core; their SHA-256 digests are recorded in `evidence_map.json`:
- `src/p3_crosslayer.py`
- `src/p3_infinite_memory.py`
- `scripts/p3_unit_checks.py`

## 2. Experimental Suites

Core scripts verify the 6 SHA-256 locks at startup and write deterministic JSON logs into `results/`.

```bash
# Single-layer exactness (600 runs), 2L/4L alignment, AVX2 speed, lazy skip, RAM footprints
# -> results/v7_suite1_exactness_and_speed.json
python scripts/v7_suite1_exactness_and_speed.py

# Chunkwise-parallel GPU exactness and 24L/48L/64L VRAM/speed benchmarks (GPU)
# -> results/v7_chunkwise_gpu_bench.json
python scripts/v7_chunkwise_gpu_bench.py

# 10-seed MQAR-Shift, CodeLM-Shift, real-file streaming, and ablations D1-D4
# -> results/v7_suite2_streaming_benchmarks.json
python scripts/v7_suite2_streaming_benchmarks.py

# CodeLM Block-BPTT extended LR + Xi_t block-reset control, and stabilized mLSTM exactness (120 runs)
# -> results/v7_r1_controls.json
python scripts/v7_r1_controls.py

# Pretrained 12L RWKV-7-0.1B and 24L Mamba-2-130M exactness, RAM, schema-shift, 2k Basque OOD
# -> results/v7_suite3_pretrained_llm_cpu.json
python scripts/v7_suite3_pretrained_llm_cpu.py

# Per-arm learning-rate fairness sweeps and seed-51002 diagnostic
# -> results/v7_suite3_lr_fairness.json
python scripts/v7_suite3_lr_fairness.py

# Pretrained 48L Mamba-2-1.3B and 24L RWKV-7-1.5B exactness, all-layer cosines, RAM & CPU speed
# -> results/v7_scale_1b_check.json
python scripts/v7_scale_1b_check.py

# 8,192-token Basque Wikipedia streaming on 24L Mamba-2-130M (CPU, n=10)
# -> results/v7_ood_long_stream.json
python scripts/v7_ood_long_stream.py

# Live GPU online adaptation of 48L Mamba-2-1.3B (n=10 8k Basque + SVD-B_r + VRAM ladder)
# -> results/v7_gpu_1b_live_adapt.json
python scripts/v7_gpu_1b_live_adapt.py

# Checkpointed GPU TBPTT ladder (w=32..8192) & n=6 8k English tech/code streams on 48L 1.3B
# -> results/v7_gpu_1b_en_and_ckpt.json
python scripts/v7_gpu_1b_en_and_ckpt.py

# HF Mamba2ForCausalLM T=8192 parity, reset-every-2048 controls, and TBPTT-w128 (GPU)
# -> results/v7_r2_controls.json
python scripts/v7_r2_controls.py

# Matched-cadence TBPTT-w32 baselines (1.3B reset-2048 & 130M un-reset dev-tuned 1e-3, GPU)
# -> results/v7_r3_w32_baselines.json
python scripts/v7_r3_w32_baselines.py

# Matched-LR (5e-4) TBPTT-w32 control on 24L Mamba-2-130M un-reset Basque (n=10, GPU)
# -> results/v8_130m_w32_matched5e4_control.json
python scripts/v8_130m_w32_matched5e4_control.py

# Matched-LR 130M Stitch-w32 (1e-3) and 1.3B d=0 / TBPTT-w4 (1.5e-3) controls (GPU)
# -> results/v8_audit_r2_controls.json
python scripts/v8_audit_r2_controls.py

# Exact fp64 unit checks for RightLoRA-Stitch-w (w=1 == 0-hop, w=T == Full BPTT, alpha != r)
# -> results/v8_stitch_unit_checks.json
python scripts/v8_log_stitch_unit_checks.py

# Pretrained induction alignment for RightLoRA-Stitch-w (130M, 1.3B, RWKV-7-1.5B, GPU)
# -> results/p3_gate2a_exact_paper2_induction.json
python scripts/p3_gate2a_exact_paper2_induction.py

# Live 8,192-token Basque streaming with RightLoRA-Stitch-w32 + flat VRAM ladder (GPU)
# -> results/p3_gate2b_basque8k_stitch_gpu.json
python scripts/p3_gate2b_basque8k_stitch_gpu.py

# Matched-grid 1.3B Basque fair controls (1.5e-3, 2.0e-3) & n=6 8k English with Stitch-w32 (GPU)
# -> results/p3_gate2b_fair_controls_and_en8k.json
python scripts/p3_gate2b_fair_controls_and_en8k.py

# Matched-LR 32k diagonal Fisher diagnostic on 48L 1.3B (GPU)
# -> results/p3_shota_gate2_32k.json
python scripts/p3_shota_gate2_consolidation_32k.py

# Exploratory 65,536-token 4-segment multi-domain stress test (2 streams, 48L 1.3B, GPU)
# -> results/p3_shota_gate3_64k.json
python scripts/p3_shota_gate3_64k_multidomain.py
```

Open-weights checkpoints downloaded via HuggingFace Hub:
- `BlinkDL/rwkv-7-world` (`RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth`, `RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth`)
- `state-spaces/mamba2-130m` (`pytorch_model.bin`)
- `state-spaces/mamba2-1.3b` (`pytorch_model.bin`)

## 3. Paper Artifact Map

| Preprint Section / Table / Figure | Script | JSON Log |
| :--- | :--- | :--- |
| Speed, Memory & Exactness (Tables 3, 10) | `scripts/v7_suite1_exactness_and_speed.py` | `results/v7_suite1_exactness_and_speed.json` |
| mLSTM Stabilization & CodeLM Carryover Controls (Table 14) | `scripts/v7_r1_controls.py` | `results/v7_r1_controls.json` |
| 1.3B-1.5B CPU & GPU Chunkwise Benchmarks (Fig. 5, Table 5) | `scripts/v7_scale_1b_check.py`, `scripts/v7_chunkwise_gpu_bench.py` | `results/v7_scale_1b_check.json`, `results/v7_chunkwise_gpu_bench.json` |
| MQAR, CodeLM, RealText & Ablations (Figs. 2-3, Tables 4, 11-12) | `scripts/v7_suite2_streaming_benchmarks.py` | `results/v7_suite2_streaming_benchmarks.json` |
| Pretrained Schema Shift & Short Basque (Figs. 1B, 4, Table 6) | `scripts/v7_suite3_pretrained_llm_cpu.py` | `results/v7_suite3_pretrained_llm_cpu.json` |
| 8k Basque, Checkpointed TBPTT & 8k English (Fig. 5, Table 7) | `scripts/v7_ood_long_stream.py`, `scripts/v7_gpu_1b_live_adapt.py`, `scripts/v7_gpu_1b_en_and_ckpt.py`, `scripts/v7_r2_controls.py`, `scripts/v7_r3_w32_baselines.py`, `scripts/v8_130m_w32_matched5e4_control.py` | `results/v7_ood_long_stream.json`, `results/v7_gpu_1b_live_adapt.json`, `results/v7_gpu_1b_en_and_ckpt.json`, `results/v7_r2_controls.json`, `results/v7_r3_w32_baselines.json`, `results/v8_130m_w32_matched5e4_control.json` |
| LR Fairness Sweeps (Table 13) | `scripts/v7_suite3_lr_fairness.py` | `results/v7_suite3_lr_fairness.json` |
| RightLoRA-Stitch-w Exactness, Induction & 8k Streaming (Fig. 6, Table 8) | `scripts/v8_log_stitch_unit_checks.py`, `scripts/p3_gate2a_exact_paper2_induction.py`, `scripts/p3_gate2b_basque8k_stitch_gpu.py`, `scripts/p3_gate2b_fair_controls_and_en8k.py` | `results/v8_stitch_unit_checks.json`, `results/p3_gate2a_exact_paper2_induction.json`, `results/p3_gate2b_basque8k_stitch_gpu.json`, `results/p3_gate2b_fair_controls_and_en8k.json` |
| Exploratory 64k 2-Stream Diagonal Fisher Check (App. C, Fig. 7, Table 15) | `scripts/p3_shota_gate2_consolidation_32k.py`, `scripts/p3_shota_gate3_64k_multidomain.py` | `results/p3_shota_gate2_32k.json`, `results/p3_shota_gate3_64k.json` |
| Full Provenance Map | `evidence_map.json` | All logs above |

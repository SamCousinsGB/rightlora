# Pretrained Evaluation Text Corpora

This directory bundles the unmodified public text streams used by the Section 6 pretrained streaming scripts:

- `datasets_ood8k/`: 1 dev + 10 held-out Basque Wikipedia articles (CC BY-SA 4.0) with `manifest.json` (`>= 18,288` body tokens each, zero 16-gram overlap).
- `datasets/`: WikiText-2 valid/test splits (CC BY-SA 3.0), short Basque/Icelandic Wikipedia articles (CC BY-SA 4.0), public open-source code files (CPython under PSF License, Linux `sched/core.c` and `mm/memory.c` under GPL-2.0, PicoRV32 under ISC, SQLite shell in public domain), and four 2025 arXiv LaTeX sources (`2501.00663`, `2501.12948`, `2502.01563`, `2503.14451`).

Pretrained model checkpoints (`state-spaces/mamba2-130m`, `state-spaces/mamba2-1.3b`, `BlinkDL/rwkv-7-world`) are downloaded automatically from Hugging Face by the scripts and are not bundled here.

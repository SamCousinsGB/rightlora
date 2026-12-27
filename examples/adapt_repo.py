"""Adapt a pretrained Mamba-2 model on a local code repo or docs folder.

Usage:
    python examples/adapt_repo.py ./src --prompt "def " --save repo_adapter.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rightlora.mamba2 import RightLoRAMamba2


def main() -> None:
    p = argparse.ArgumentParser(description="Adapt Mamba-2 on a local folder and compare frozen vs adapted output.")
    p.add_argument("path", help="File or directory to adapt on")
    p.add_argument("--model", default="state-spaces/mamba2-130m")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--prompt", default=None, help="Prompt to compare before and after adaptation")
    p.add_argument("--save", default="repo_adapter.pt", help="Output path for the small .pt adapter")
    args = p.parse_args()

    target = Path(args.path)
    lm = RightLoRAMamba2.from_pretrained(args.model, rank=8)

    if args.prompt:
        print("--- Before (Frozen) ---")
        print(lm.generate(args.prompt, max_new_tokens=48, use_adapter=False))

    if target.is_dir():
        lm.adapt_directory(target, lr=args.lr, max_tokens=args.max_tokens)
    else:
        lm.adapt_file(target, lr=args.lr, max_tokens=args.max_tokens)

    saved = lm.save_adapter(args.save)
    print(f"Saved adapter: {saved} ({saved.stat().st_size / (1024 ** 2):.2f} MiB)")

    if args.prompt:
        print("\n--- After (Adapted) ---")
        print(lm.generate(args.prompt, max_new_tokens=48, use_adapter=True))


if __name__ == "__main__":
    main()

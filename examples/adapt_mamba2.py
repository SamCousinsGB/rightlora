"""Adapt a pretrained HuggingFace Mamba-2 checkpoint online on any text or code file.

Example:
    python examples/adapt_mamba2.py --model state-spaces/mamba2-130m --file README.md --compare-frozen --save adapter.pt
"""

from rightlora.mamba2 import main

if __name__ == "__main__":
    main()

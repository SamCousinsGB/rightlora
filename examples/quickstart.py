"""2-second standalone RightLoRA demo (zero downloads, CPU or GPU).

1. Verifies exact fixed-weight BPTT gradient equivalence across all 5 right-action families.
2. Runs a live streaming online adaptation loop on a 2-layer Gated DeltaNet LM in O(Mrk) RAM.
"""

from __future__ import annotations

import torch

from rightlora import (
    ALL_CELL_TYPES,
    RightActionLM,
    build_right_action_cell,
    is_cpp_available,
    verify_bptt_equivalence,
)


def main() -> None:
    print(f"RightLoRA C++17 AVX2 kernel active: {is_cpp_available()}\n")

    print("1. Single-layer fixed-weight BPTT gradient equivalence (fp64, T=128):")
    for cell_type in ALL_CELL_TYPES:
        cell = build_right_action_cell(
            cell_type, d_model=32, M=4, P=8, k=16, r=4, dtype=torch.float64, seed=42
        )
        res = verify_bptt_equivalence(cell, T=128, dtype=torch.float64, seed=42)
        print(
            f"   {cell_type:16s} | rel_err vs BPTT: {res['rel_err_xi']:.2e} "
            f"| cos(Xi_t, BPTT): {res['cos_xi']:.9f} "
            f"| cos(d=0, BPTT): {res['cos_d0']:+.3f}"
        )

    print("\n2. Streaming online adaptation on a 2-layer Gated DeltaNet LM (zero BPTT graph):")
    vocab = 32
    model = RightActionLM(
        cell_type="gated_deltanet",
        vocab_size=vocab,
        n_layers=2,
        d_model=64,
        M=4,
        P=16,
        k=16,
        r=8,
        seed=7,
    )
    model.freeze_base_enable_lora_only()
    opt = torch.optim.Adam(model.lora_parameters(), lr=3e-2)

    # Repeating structured token stream (period 16)
    pattern = torch.tensor([3, 7, 11, 2, 19, 4, 25, 8, 13, 6, 21, 1, 17, 9, 29, 5], dtype=torch.long)
    stream = pattern.repeat(40).unsqueeze(0)  # [1, 640]

    states = model.init_states(batch_size=1)
    trace_kb = sum(st["Xi"].numel() * st["Xi"].element_size() for st in states["layers"]) / 1024.0
    losses = []
    chunk = 16
    for s in range(0, stream.shape[1] - 1, chunk):
        e = min(s + chunk, stream.shape[1] - 1)
        x_c = stream[:, s:e]
        y_c = stream[:, s + 1 : e + 1]
        mask = torch.ones_like(y_c, dtype=torch.bool)
        _, loss_val, states = model.online_chunk_grad(x_c, y_c, mask, states, mode="0hop")
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss_val)

    print(
        f"   Trace RAM (constant in T): {trace_kb:.2f} KiB | "
        f"Early NLL (chunks 1-4): {sum(losses[:4])/4:.3f} -> "
        f"Late NLL (last 4): {sum(losses[-4:])/4:.3f}"
    )


if __name__ == "__main__":
    main()

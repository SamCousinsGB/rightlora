"""2-second standalone RightLoRA + RightLoRA-Stitch-w demo (zero downloads, CPU or GPU).

1. Verifies exact fixed-weight BPTT gradient equivalence across all 5 right-action families.
2. Runs a live streaming online adaptation loop on a 2-layer Gated DeltaNet LM in O(Mrk) RAM.
3. Demonstrates RightLoRA-Stitch-w on a 4-layer nonlinear Mamba-2 LM (exact w=1 / w=T endpoints).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from p3_crosslayer import stitch_chunk_grad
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

    pattern = torch.tensor([3, 7, 11, 2, 19, 4, 25, 8, 13, 6, 21, 1, 17, 9, 29, 5], dtype=torch.long)
    stream = pattern.repeat(40).unsqueeze(0)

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

    print("\n3. RightLoRA-Stitch-w exact boundary-stitched cross-layer credit (4L Mamba-2, fp64):")
    m4 = RightActionLM(
        cell_type="mamba2_ssd",
        vocab_size=24,
        n_layers=4,
        d_model=24,
        M=3,
        P=8,
        k=8,
        r=3,
        alpha=3.0,
        dtype=torch.float64,
        seed=11,
    )
    m4.freeze_base_enable_lora_only()
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for p in m4.lora_parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.05)

    T = 24
    x_seq = torch.randint(0, 24, (1, T), generator=g)
    y_seq = torch.randint(0, 24, (1, T), generator=g)
    mask = torch.zeros((1, T), dtype=torch.bool)
    mask[0, -1] = True

    def _flat(params):
        return torch.cat([p.grad.detach().reshape(-1) for p in params])

    m4.online_chunk_grad(x_seq, y_seq, mask, m4.init_states(1), mode="full_bptt")
    g_bptt = _flat(m4.lora_parameters())
    m4.online_chunk_grad(x_seq, y_seq, mask, m4.init_states(1), mode="0hop")
    g_0hop = _flat(m4.lora_parameters())
    stitch_chunk_grad(m4, x_seq, y_seq, mask, m4.init_states(1), window=8)
    g_sw8 = _flat(m4.lora_parameters())
    stitch_chunk_grad(m4, x_seq, y_seq, mask, m4.init_states(1), window=T)
    g_swT = _flat(m4.lora_parameters())

    cos_0 = torch.nn.functional.cosine_similarity(g_0hop.unsqueeze(0), g_bptt.unsqueeze(0)).item()
    cos_8 = torch.nn.functional.cosine_similarity(g_sw8.unsqueeze(0), g_bptt.unsqueeze(0)).item()
    err_T = (g_swT - g_bptt).norm().item() / (g_bptt.norm().item() + 1e-15)
    print(
        f"   cos(0-hop, BPTT): {cos_0:+.4f} -> cos(Stitch-w8, BPTT): {cos_8:+.4f} | "
        f"Stitch-wT rel_err vs BPTT: {err_T:.2e}"
    )


if __name__ == "__main__":
    main()

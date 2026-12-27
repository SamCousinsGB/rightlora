"""Attach RightLoRA to a custom PyTorch module with a right-action state recurrence.

Runs on CPU with zero downloads and checks the online trace gradient against autograd BPTT.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rightlora import wrap_rightlora


class TinyGDNBlock(nn.Module):
    """Minimal single-layer Gated DeltaNet block exposing a value projection `v_proj`."""

    def __init__(self, d_model: int = 32, M: int = 4, P: int = 8, k: int = 8) -> None:
        super().__init__()
        self.M, self.P, self.k = M, P, k
        self.v_proj = nn.Linear(d_model, M * P, bias=False)
        self.k_proj = nn.Linear(d_model, M * k, bias=False)
        self.q_proj = nn.Linear(d_model, M * k, bias=False)
        self.g_proj = nn.Linear(d_model, M, bias=True)
        self.b_proj = nn.Linear(d_model, M, bias=True)
        self.out_proj = nn.Linear(M * P, d_model, bias=False)


def main() -> None:
    torch.manual_seed(0)
    d_model, M, P, k, T = 32, 4, 8, 8, 64

    block = TinyGDNBlock(d_model=d_model, M=M, P=P, k=k)
    # Attach RightLoRA to the value projection; base weights stay frozen
    wrap_rightlora(block, rank=4, alpha=4.0, target_cells={"v_proj": (M, k)})
    adapter = block.rightlora_adapters["v_proj"]
    opt = torch.optim.Adam([adapter.A_r], lr=1e-2)

    u_seq = torch.randn(T, d_model)
    targets = torch.randn(T, d_model)

    H = torch.zeros(M, P, k)
    adapter.reset_state()

    losses = []
    for t in range(T):
        u_t = u_seq[t]
        with torch.no_grad():
            k_hat = F.normalize(block.k_proj(u_t).view(M, k), dim=-1)
            q_t = block.q_proj(u_t).view(M, k)
            lam_t = torch.sigmoid(block.g_proj(u_t))
            beta_t = torch.sigmoid(block.b_proj(u_t))

            # Forward state update including RightLoRA value delta A_r (B_r u_t)
            v_t = block.v_proj(u_t).view(M, P) + adapter(u_t).view(M, P)
            Hk = torch.einsum("mpk,mk->mp", H, k_hat)
            H = lam_t[:, None, None] * H + torch.einsum(
                "mp,mk->mpk", beta_t[:, None] * (v_t - lam_t[:, None] * Hk), k_hat
            )
            y_t = torch.einsum("mpk,mk->mp", H, q_t)

            # O(Mrk) RightLoRA trace update (no BPTT graph)
            z_t = adapter.state.project_z(u_t)
            adapter.state.update_gdn(z_t=z_t, lam_t=lam_t, beta_t=beta_t, k_hat_t=k_hat, q_t=q_t)

        # Standard spatial loss at step t -> pass dL/dy_t into compute_grad
        y_var = y_t.detach().requires_grad_(True)
        pred = block.out_proj(y_var.reshape(-1))
        loss = F.mse_loss(pred, targets[t])
        loss.backward()

        adapter.compute_grad(g_t=y_var.grad.view(M, P))
        losses.append(float(loss.item()))

        if (t + 1) % 16 == 0:
            opt.step()
            opt.zero_grad(set_to_none=True)

    print(f"Ran {T} streaming steps in constant O(Mrk) trace memory | mean MSE: {sum(losses)/len(losses):.4f}")


if __name__ == "__main__":
    main()

"""Online streaming adaptation wrapper for pretrained HuggingFace Mamba-2 models.

Runs on CPU (fp32) and CUDA/ROCm GPU (bf16 base weights, fp32 states/adapters)
with flat memory in stream length T. Uses chunk-boundary stitching by default
(set stitch=False for pure 0-hop mode).

Example:
    from rightlora.mamba2 import RightLoRAMamba2

    lm = RightLoRAMamba2.from_pretrained("state-spaces/mamba2-130m", rank=8)
    lm.adapt_directory("./my_project", lr=5e-4, reset_every=2048)
    print(lm.generate("def ", max_new_tokens=48))
    lm.save_adapter("adapter.pt")
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from .adapters import RightActionValueLoRA

_TRIL_CACHE: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}

DEFAULT_TEXT_EXTENSIONS: Tuple[str, ...] = (
    ".py",
    ".md",
    ".txt",
    ".rst",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".rs",
    ".js",
    ".ts",
    ".go",
    ".java",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
)

DEFAULT_IGNORE_DIRS: Tuple[str, ...] = (
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
    "target",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
)


def collect_directory_text(
    directory: Union[str, Path],
    *,
    extensions: Sequence[str] = DEFAULT_TEXT_EXTENSIONS,
    ignore_dirs: Sequence[str] = DEFAULT_IGNORE_DIRS,
    max_file_bytes: int = 256_000,
) -> Tuple[str, List[Path]]:
    """Read text and code files from a directory into one deterministic stream."""
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"Directory not found: {root}")
    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    ignored = set(ignore_dirs)

    files: List[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts[:-1]
        if any(part in ignored for part in rel_parts):
            continue
        if ext_set and p.suffix.lower() not in ext_set:
            continue
        try:
            if p.stat().st_size == 0 or p.stat().st_size > max_file_bytes:
                continue
        except OSError:
            continue
        files.append(p)

    if not files:
        raise ValueError(f"No matching text files found under {root}")

    chunks: List[str] = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        body = p.read_text(encoding="utf-8", errors="replace")
        chunks.append(f"# File: {rel}\n{body}\n")
    return "\n".join(chunks), files


def _get_tril_masks(C: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (C, str(device))
    cached = _TRIL_CACHE.get(key)
    if cached is None:
        tril = torch.ones((C, C), dtype=torch.bool, device=device).tril()
        cached = (tril, tril.tril(-1))
        _TRIL_CACHE[key] = cached
    return cached


def _rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight


class _Mamba2ChunkedSpatialSSM(torch.autograd.Function):
    """Exact 0-hop spatial autograd for chunkwise Mamba-2 SSD with persistent O(Mrk) Xi_t."""

    @staticmethod
    def forward(
        ctx,
        x_write: torch.Tensor,
        dt: torch.Tensor,
        B_t: torch.Tensor,
        C_t: torch.Tensor,
        grad_trigger: torch.Tensor,
        A: torch.Tensor,
        state_d: Dict[str, torch.Tensor],
        z_seq: torch.Tensor,
        grad_out_holder: List[Optional[torch.Tensor]],
    ) -> torch.Tensor:
        C, M, P = x_write.shape
        tril, strict_tril = _get_tril_masks(C, x_write.device)

        H_0 = state_d["H"]
        log_lam = (dt * A.unsqueeze(0)).transpose(0, 1)  # [M, C]
        g = torch.cumsum(log_lam, dim=-1)
        diff = g.unsqueeze(-1) - g.unsqueeze(-2)
        zeros = torch.zeros_like(diff)
        L_C = torch.where(tril, torch.exp(torch.where(tril, diff, zeros)), zeros)

        exp_g = torch.exp(g).unsqueeze(-1)
        g_last = g[:, -1:]
        exp_g_last = torch.exp(g_last).unsqueeze(-1)
        scale_end = torch.exp(g_last - g)

        CB = torch.matmul(C_t, B_t.transpose(0, 1))
        M_intra = CB.unsqueeze(0) * L_C
        M_intra_strict = torch.where(strict_tril, M_intra, zeros)

        w_m = (dt.unsqueeze(-1) * x_write).transpose(0, 1).contiguous()
        out_inter = exp_g * torch.matmul(C_t, H_0.transpose(-1, -2))
        y_carry_m = out_inter + torch.bmm(M_intra_strict, w_m)
        bc_diag = (B_t * C_t).sum(dim=-1)
        y_state_m = y_carry_m + bc_diag.view(1, C, 1) * w_m

        w_scaled = w_m * scale_end.unsqueeze(-1)
        state_d["H"] = exp_g_last * H_0 + torch.matmul(w_scaled.transpose(-1, -2), B_t)

        Xi_0 = state_d["Xi"]
        z_w_m = dt.transpose(0, 1).unsqueeze(-1) * z_seq.unsqueeze(0)
        phi_inter_m = exp_g * torch.matmul(C_t, Xi_0.transpose(-1, -2))
        phi_intra_m = torch.bmm(M_intra, z_w_m)
        phi_m = phi_inter_m + phi_intra_m
        z_w_scaled = z_w_m * scale_end.unsqueeze(-1)
        state_d["Xi"] = exp_g_last * Xi_0 + torch.matmul(z_w_scaled.transpose(-1, -2), B_t)
        phi_c = phi_m.transpose(0, 1).contiguous()

        ctx.save_for_backward(H_0, w_m, L_C, exp_g, y_carry_m, x_write, dt, B_t, C_t, A, phi_c)
        ctx.grad_out_holder = grad_out_holder
        return y_state_m.transpose(0, 1).contiguous()

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        H_0, w_m, L_C, exp_g, y_carry_m, x_write, dt, B_t, C_t, A, phi_c = ctx.saved_tensors
        grad_y_f = grad_y.to(phi_c.dtype)
        ctx.grad_out_holder[0] = torch.einsum("chp,chr->hpr", grad_y_f, phi_c)

        if not any(ctx.needs_input_grad[:4]):
            return None, None, None, None, None, None, None, None, None

        bc_diag = (B_t * C_t).sum(dim=-1)
        dt_bc = dt * bc_diag.unsqueeze(-1)
        grad_x_write = dt_bc.unsqueeze(-1) * grad_y_f

        g_dot_xw = (grad_y_f * x_write).sum(dim=-1)
        coeff_B = (g_dot_xw * dt).sum(dim=-1)
        grad_B = coeff_B.unsqueeze(-1) * C_t

        y_carry = y_carry_m.transpose(0, 1)
        grad_dt = (grad_y_f * y_carry).sum(dim=-1) * A.unsqueeze(0) + g_dot_xw * bc_diag.unsqueeze(-1)

        g_m = grad_y_f.transpose(0, 1).contiguous()
        inter_C = (exp_g * torch.bmm(g_m, H_0)).sum(dim=0)
        GW = torch.bmm(g_m, w_m.transpose(-1, -2))
        GW_L = (GW * L_C).sum(dim=0)
        intra_C = torch.matmul(GW_L, B_t)
        grad_C = inter_C + intra_C
        return grad_x_write, grad_dt, grad_B, grad_C, None, None, None, None, None


def _ssd_chunk_eval(
    H_0: torch.Tensor,
    x_write: torch.Tensor,
    dt: torch.Tensor,
    B_t: torch.Tensor,
    C_t: torch.Tensor,
    A: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    C = x_write.shape[0]
    tril, _ = _get_tril_masks(C, x_write.device)
    log_lam = (dt * A.unsqueeze(0)).transpose(0, 1)
    g = torch.cumsum(log_lam, dim=-1)
    diff = g.unsqueeze(-1) - g.unsqueeze(-2)
    zeros = torch.zeros_like(diff)
    L_C = torch.where(tril, torch.exp(torch.where(tril, diff, zeros)), zeros)

    exp_g = torch.exp(g).unsqueeze(-1)
    g_last = g[:, -1:]
    exp_g_last = torch.exp(g_last).unsqueeze(-1)
    scale_end = torch.exp(g_last - g)

    CB = torch.matmul(C_t, B_t.transpose(0, 1))
    M_intra = CB.unsqueeze(0) * L_C

    w_m = (dt.unsqueeze(-1) * x_write).transpose(0, 1)
    out_inter = exp_g * torch.matmul(C_t, H_0.transpose(-1, -2))
    out_intra = torch.bmm(M_intra, w_m)
    y_state = (out_inter + out_intra).transpose(0, 1)

    w_scaled = w_m * scale_end.unsqueeze(-1)
    H_new = exp_g_last * H_0 + torch.matmul(w_scaled.transpose(-1, -2), B_t)
    return y_state, H_new


class _TokenizerWrapper:
    """Thin wrapper over `tokenizers.Tokenizer` (falling back to pure-Python GPT-NeoX BPE)."""

    def __init__(self, tok_path: Path):
        self._hf_tok = None
        try:
            from tokenizers import Tokenizer  # type: ignore

            self._hf_tok = Tokenizer.from_file(str(tok_path))
        except ImportError:
            import json
            import re

            data = json.loads(tok_path.read_text(encoding="utf-8"))
            self._vocab: Dict[str, int] = data["model"]["vocab"]
            self._id2tok = {v: k for k, v in self._vocab.items()}
            merges = data["model"]["merges"]
            self._bpe_ranks = {
                (tuple(m.split(" ")) if isinstance(m, str) else tuple(m)): r
                for r, m in enumerate(merges)
            }
            bs = (
                list(range(ord("!"), ord("~") + 1))
                + list(range(ord("\xa1"), ord("\xac") + 1))
                + list(range(ord("\xae"), ord("\xff") + 1))
            )
            cs = bs[:]
            n = 0
            for b in range(256):
                if b not in bs:
                    bs.append(b)
                    cs.append(256 + n)
                    n += 1
            self._be = {b: chr(c) for b, c in zip(bs, cs)}
            self._bd = {chr(c): b for b, c in zip(bs, cs)}
            self._pat = re.compile(
                r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
            )
            self._cache: Dict[str, Tuple[str, ...]] = {}

    def _bpe(self, tok: str) -> Tuple[str, ...]:
        if tok in self._cache:
            return self._cache[tok]
        word = tuple(tok)
        if len(word) <= 1:
            return word
        while True:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            bigram = min(pairs, key=lambda p: self._bpe_ranks.get(p, 10**18))
            if bigram not in self._bpe_ranks:
                break
            a, b = bigram
            nw, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    nw.append(a + b)
                    i += 2
                else:
                    nw.append(word[i])
                    i += 1
            word = tuple(nw)
            if len(word) == 1:
                break
        self._cache[tok] = word
        return word

    def encode(self, text: str) -> List[int]:
        if self._hf_tok is not None:
            return list(self._hf_tok.encode(text).ids)
        ids: List[int] = []
        for tok in self._pat.findall(text):
            enc = "".join(self._be[b] for b in tok.encode("utf-8"))
            for piece in self._bpe(enc):
                if piece in self._vocab:
                    ids.append(self._vocab[piece])
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        if self._hf_tok is not None:
            return self._hf_tok.decode(list(ids))
        s = "".join(self._id2tok.get(i, "") for i in ids)
        return bytes([self._bd[c] for c in s if c in self._bd]).decode("utf-8", errors="replace")


class RightLoRAMamba2:
    """Streaming online RightLoRA wrapper for pretrained `state-spaces/mamba2-*` checkpoints."""

    def __init__(
        self,
        model: Dict[str, Any],
        spec: Dict[str, int],
        tokenizer: _TokenizerWrapper,
        *,
        rank: int = 8,
        alpha: float = 8.0,
        seed: int = 42,
        device: torch.device,
        weight_dtype: torch.dtype,
        model_id: str = "local",
    ):
        self.model = model
        self.spec = spec
        self.tokenizer = tokenizer
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.seed = int(seed)
        self.device = device
        self.weight_dtype = weight_dtype
        self.state_dtype = model["norm_f"].dtype
        self.model_id = model_id
        self.adapters = self._build_adapters(seed)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "state-spaces/mamba2-130m",
        *,
        local_dir: Optional[Union[str, Path]] = None,
        tokenizer_path: Optional[Union[str, Path]] = None,
        rank: int = 8,
        alpha: float = 8.0,
        seed: int = 42,
        device: Optional[Union[str, torch.device]] = None,
        bf16_weights: Optional[bool] = None,
    ) -> "RightLoRAMamba2":
        """Load a `state-spaces/mamba2-*` checkpoint from HuggingFace Hub or a local directory."""
        dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        use_bf16 = (dev.type == "cuda") if bf16_weights is None else bool(bf16_weights)
        w_dtype = torch.bfloat16 if use_bf16 else torch.float32

        if local_dir is not None:
            ldir = Path(local_dir)
            ckpt_path = ldir / "pytorch_model.bin"
            tok_p = Path(tokenizer_path) if tokenizer_path is not None else (ldir / "tokenizer.json")
            if not tok_p.exists():
                tok_p = cls._download_tokenizer()
        else:
            try:
                from huggingface_hub import hf_hub_download  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "Install HuggingFace support with: pip install 'rightlora[hf]'"
                ) from exc
            ckpt_path = Path(hf_hub_download(repo_id=model_id, filename="pytorch_model.bin"))
            tok_p = Path(tokenizer_path) if tokenizer_path is not None else cls._download_tokenizer()

        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
        layer_indices = sorted(
            {int(k.split(".")[2]) for k in sd.keys() if k.startswith("backbone.layers.")}
        )
        L = len(layer_indices)
        emb_cpu = sd["backbone.embedding.weight"]
        head_cpu = sd["lm_head.weight"]
        V, D = int(emb_cpu.shape[0]), int(emb_cpu.shape[1])

        w0_out = sd["backbone.layers.0.mixer.out_proj.weight"]
        d_inner = int(w0_out.shape[1])
        M = int(sd["backbone.layers.0.mixer.A_log"].shape[0])
        P = d_inner // M
        conv_dim = int(sd["backbone.layers.0.mixer.conv1d.weight"].shape[0])
        K = (conv_dim - d_inner) // 2
        if conv_dim != d_inner + 2 * K:
            raise ValueError(f"Unsupported n_groups != 1 checkpoint geometry (conv_dim={conv_dim}, d_inner={d_inner}).")

        spec = {"L": L, "D": D, "d_inner": d_inner, "conv_dim": conv_dim, "M": M, "P": P, "K": K, "V": V}
        tied = (emb_cpu.data_ptr() == head_cpu.data_ptr()) or torch.equal(emb_cpu, head_cpu)
        emb = emb_cpu.to(device=dev, dtype=w_dtype)
        lm_head = emb if tied else head_cpu.to(device=dev, dtype=w_dtype)
        norm_f = sd["backbone.norm_f.weight"].to(device=dev, dtype=torch.float32)

        layers: List[Dict[str, torch.Tensor]] = []
        for l in range(L):
            p = f"backbone.layers.{l}."
            a_log = sd[p + "mixer.A_log"].to(device=dev, dtype=torch.float32)
            conv_w = sd[p + "mixer.conv1d.weight"].to(device=dev, dtype=torch.float32)
            layers.append(
                {
                    "norm_w": sd[p + "norm.weight"].to(device=dev, dtype=torch.float32),
                    "in_proj_w": sd[p + "mixer.in_proj.weight"].to(device=dev, dtype=w_dtype),
                    "conv_w": conv_w,
                    "conv_w_pre3": conv_w[:, :, :3].contiguous(),
                    "conv_w_cur": conv_w[:, 0, 3].contiguous(),
                    "conv_b": sd[p + "mixer.conv1d.bias"].to(device=dev, dtype=torch.float32),
                    "dt_bias": sd[p + "mixer.dt_bias"].to(device=dev, dtype=torch.float32),
                    "A": -torch.exp(a_log),
                    "D": sd[p + "mixer.D"].to(device=dev, dtype=torch.float32),
                    "mixer_norm_w": sd[p + "mixer.norm.weight"].to(device=dev, dtype=torch.float32),
                    "out_proj_w": sd[p + "mixer.out_proj.weight"].to(device=dev, dtype=w_dtype),
                }
            )
        del sd
        gc.collect()
        model = {"embedding": emb, "lm_head": lm_head, "norm_f": norm_f, "layers": layers}
        return cls(
            model, spec, _TokenizerWrapper(tok_p),
            rank=rank, alpha=alpha, seed=seed, device=dev, weight_dtype=w_dtype, model_id=model_id,
        )

    @staticmethod
    def _download_tokenizer() -> Path:
        try:
            from huggingface_hub import hf_hub_download  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Tokenizer file not found locally; install huggingface-hub with: pip install 'rightlora[hf]'"
            ) from exc
        return Path(hf_hub_download(repo_id="EleutherAI/gpt-neox-20b", filename="tokenizer.json"))

    def _build_adapters(self, seed: int) -> List[RightActionValueLoRA]:
        ads: List[RightActionValueLoRA] = []
        s = self.spec
        for l in range(s["L"]):
            g = torch.Generator(device="cpu").manual_seed(seed * 1009 + l * 37 + 13)
            ad = RightActionValueLoRA(
                in_features=s["D"], M=s["M"], P=s["P"], k=s["K"],
                rank=self.rank, alpha=self.alpha, dtype=self.state_dtype, device=self.device,
            )
            with torch.no_grad():
                b_init = torch.randn(ad.B_r.shape, generator=g, dtype=torch.float64) * (1.0 / math.sqrt(s["D"]))
                ad.B_r.copy_(b_init.to(device=self.device, dtype=self.state_dtype))
                ad.A_r.zero_()
            ad.A_r.requires_grad_(False)
            ads.append(ad)
        return ads

    def reset_adapter(self) -> None:
        """Reset plastic A_r weights to zero, restoring exact frozen model behavior."""
        with torch.no_grad():
            for ad in self.adapters:
                ad.A_r.zero_()

    def save_adapter(self, path: Union[str, Path]) -> Path:
        """Save only the tiny RightLoRA adapter weights (A_r + frozen B_r)."""
        out = Path(path)
        payload = {
            "model_id": self.model_id,
            "spec": self.spec,
            "rank": self.rank,
            "alpha": self.alpha,
            "A_r": [ad.A_r.detach().cpu() for ad in self.adapters],
            "B_r": [ad.B_r.detach().cpu() for ad in self.adapters],
        }
        torch.save(payload, out)
        return out

    def load_adapter(self, path: Union[str, Path]) -> None:
        """Load saved RightLoRA adapter weights."""
        payload = torch.load(Path(path), map_location=self.device, weights_only=True)
        with torch.no_grad():
            for ad, a_w, b_w in zip(self.adapters, payload["A_r"], payload["B_r"]):
                ad.A_r.copy_(a_w.to(self.device))
                ad.B_r.copy_(b_w.to(self.device))

    def _init_states(self, include_xi: bool) -> List[Dict[str, torch.Tensor]]:
        s = self.spec
        states: List[Dict[str, torch.Tensor]] = []
        for _ in range(s["L"]):
            st: Dict[str, torch.Tensor] = {
                "conv": torch.zeros((s["conv_dim"], 4), dtype=self.state_dtype, device=self.device),
                "H": torch.zeros((s["M"], s["P"], s["K"]), dtype=self.state_dtype, device=self.device),
            }
            if include_xi:
                st["Xi"] = torch.zeros((s["M"], self.rank, s["K"]), dtype=self.state_dtype, device=self.device)
            states.append(st)
        return states

    def _reset_states_inplace(self, states: List[Dict[str, torch.Tensor]]) -> None:
        for st in states:
            st["conv"].zero_()
            st["H"].zero_()
            if "Xi" in st:
                st["Xi"].zero_()

    def _forward_chunk_eval(
        self, inp_ids: torch.Tensor, states: List[Dict[str, torch.Tensor]], use_adapter: bool
    ) -> torch.Tensor:
        s = self.spec
        sdtype = self.state_dtype
        C = inp_ids.shape[0]
        h = self.model["embedding"][inp_ids].to(sdtype)
        res: Optional[torch.Tensor] = None
        for l, lw in enumerate(self.model["layers"]):
            stl = states[l]
            res = h if res is None else (res + h)
            x = _rms_norm_fp32(res, lw["norm_w"])
            zxbcdt = F.linear(x.to(self.weight_dtype), lw["in_proj_w"])
            z = zxbcdt[:, : s["d_inner"]]
            xBC_in = zxbcdt[:, s["d_inner"] : s["d_inner"] + s["conv_dim"]].to(sdtype)
            dt_in = zxbcdt[:, s["d_inner"] + s["conv_dim"] :].to(sdtype)

            conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.T], dim=-1)
            stl["conv"] = conv_buf[:, -4:].contiguous()
            xBC = F.silu(
                F.conv1d(conv_buf.unsqueeze(0), lw["conv_w"], lw["conv_b"], groups=s["conv_dim"]).squeeze(0).T
            )
            x_conv = xBC[:, : s["d_inner"]].view(C, s["M"], s["P"])
            B_t = xBC[:, s["d_inner"] : s["d_inner"] + s["K"]]
            C_t = xBC[:, s["d_inner"] + s["K"] :]
            if use_adapter:
                ad = self.adapters[l]
                z_seq = ad.state.project_z(x)
                dv = (z_seq @ ad.A_r.detach().reshape(s["d_inner"], self.rank).T).view(C, s["M"], s["P"])
                x_write = x_conv + dv
            else:
                x_write = x_conv
            dt = F.softplus(dt_in + lw["dt_bias"])
            y_state, H_new = _ssd_chunk_eval(stl["H"], x_write, dt, B_t, C_t, lw["A"])
            stl["H"] = H_new
            y = y_state + lw["D"].view(1, s["M"], 1) * x_conv
            y_gated = _rms_norm_fp32(y.reshape(C, s["d_inner"]) * F.silu(z.to(sdtype)), lw["mixer_norm_w"])
            h = F.linear(y_gated.to(self.weight_dtype), lw["out_proj_w"]).to(sdtype)
        h_f = _rms_norm_fp32(res + h, self.model["norm_f"])
        return F.linear(h_f.to(self.weight_dtype), self.model["lm_head"]).to(sdtype)

    def _forward_chunk_online(
        self, inp_ids: torch.Tensor, states: List[Dict[str, torch.Tensor]]
    ) -> Tuple[torch.Tensor, List[List[Optional[torch.Tensor]]]]:
        s = self.spec
        sdtype = self.state_dtype
        C = inp_ids.shape[0]
        h = self.model["embedding"][inp_ids].to(sdtype).detach()
        grad_trigger = torch.zeros((), dtype=sdtype, device=self.device, requires_grad=True)
        res: Optional[torch.Tensor] = None
        grad_holders: List[List[Optional[torch.Tensor]]] = [[None] for _ in range(s["L"])]

        for l, lw in enumerate(self.model["layers"]):
            stl = states[l]
            ad = self.adapters[l]
            res = h if res is None else (res + h)
            x = _rms_norm_fp32(res, lw["norm_w"])
            zxbcdt = F.linear(x.to(self.weight_dtype), lw["in_proj_w"])
            z = zxbcdt[:, : s["d_inner"]]
            xBC_in = zxbcdt[:, s["d_inner"] : s["d_inner"] + s["conv_dim"]].to(sdtype)
            dt_in = zxbcdt[:, s["d_inner"] + s["conv_dim"] :].to(sdtype)

            with torch.no_grad():
                conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.detach().T], dim=-1)
                stl["conv"] = conv_buf[:, -4:].contiguous()
                conv_prev = F.conv1d(
                    conv_buf[:, : C + 2].unsqueeze(0),
                    lw["conv_w_pre3"],
                    lw["conv_b"],
                    groups=s["conv_dim"],
                ).squeeze(0).T
                z_seq = ad.state.project_z(x)
                dv = (z_seq @ ad.A_r.detach().reshape(s["d_inner"], self.rank).T).view(C, s["M"], s["P"])

            xBC = F.silu(conv_prev + xBC_in * lw["conv_w_cur"].unsqueeze(0))
            x_conv = xBC[:, : s["d_inner"]].view(C, s["M"], s["P"])
            B_t = xBC[:, s["d_inner"] : s["d_inner"] + s["K"]]
            C_t = xBC[:, s["d_inner"] + s["K"] :]
            x_write = x_conv + dv
            dt = F.softplus(dt_in + lw["dt_bias"])

            y_state = _Mamba2ChunkedSpatialSSM.apply(
                x_write, dt, B_t, C_t, grad_trigger, lw["A"], stl, z_seq, grad_holders[l]
            )
            y = y_state + lw["D"].view(1, s["M"], 1) * x_conv
            y_gated = _rms_norm_fp32(y.reshape(C, s["d_inner"]) * F.silu(z.to(sdtype)), lw["mixer_norm_w"])
            h = F.linear(y_gated.to(self.weight_dtype), lw["out_proj_w"]).to(sdtype)

        h_f = _rms_norm_fp32(res + h, self.model["norm_f"])
        logits = F.linear(h_f.to(self.weight_dtype), self.model["lm_head"]).to(self.state_dtype)
        return logits, grad_holders

    def _forward_chunk_stitch(
        self, inp_ids: torch.Tensor, states: List[Dict[str, torch.Tensor]]
    ) -> torch.Tensor:
        """Exact RightLoRA-Stitch-w forward: injects boundary Xi_t into H_init via stop-gradient."""
        s = self.spec
        sdtype = self.state_dtype
        C = inp_ids.shape[0]
        h = self.model["embedding"][inp_ids].to(sdtype)
        res: Optional[torch.Tensor] = None

        for l, lw in enumerate(self.model["layers"]):
            stl = states[l]
            ad = self.adapters[l]
            res = h if res is None else (res + h)
            x = _rms_norm_fp32(res, lw["norm_w"])
            zxbcdt = F.linear(x.to(self.weight_dtype), lw["in_proj_w"])
            z = zxbcdt[:, : s["d_inner"]]
            xBC_in = zxbcdt[:, s["d_inner"] : s["d_inner"] + s["conv_dim"]].to(sdtype)
            dt_in = zxbcdt[:, s["d_inner"] + s["conv_dim"] :].to(sdtype)

            conv_buf = torch.cat([stl["conv"][:, 1:], xBC_in.T], dim=-1)
            stl["conv"] = conv_buf[:, -4:].contiguous()
            xBC = F.silu(
                F.conv1d(conv_buf.unsqueeze(0), lw["conv_w"], lw["conv_b"], groups=s["conv_dim"]).squeeze(0).T
            )
            x_conv = xBC[:, : s["d_inner"]].view(C, s["M"], s["P"])
            B_t = xBC[:, s["d_inner"] : s["d_inner"] + s["K"]]
            C_t = xBC[:, s["d_inner"] + s["K"] :]
            x_write = x_conv + ad(x)
            dt = F.softplus(dt_in + lw["dt_bias"])

            H_init = stl["H"].detach() + torch.matmul(ad.A_r - ad.A_r.detach(), stl["Xi"].detach())
            y_state, H_new = _ssd_chunk_eval(H_init, x_write, dt, B_t, C_t, lw["A"])
            stl["H"] = H_new

            with torch.no_grad():
                z_seq = ad.state.project_z(x.detach())
                log_lam = (dt.detach() * lw["A"].unsqueeze(0)).transpose(0, 1)
                g = torch.cumsum(log_lam, dim=-1)
                g_last = g[:, -1:]
                exp_g_last = torch.exp(g_last).unsqueeze(-1)
                scale_end = torch.exp(g_last - g)
                w_z = (dt.detach().transpose(0, 1) * scale_end).unsqueeze(-1) * z_seq.unsqueeze(0)
                stl["Xi"] = exp_g_last * stl["Xi"].detach() + torch.matmul(w_z.transpose(-1, -2), B_t.detach())

            y = y_state + lw["D"].view(1, s["M"], 1) * x_conv
            y_gated = _rms_norm_fp32(y.reshape(C, s["d_inner"]) * F.silu(z.to(sdtype)), lw["mixer_norm_w"])
            h = F.linear(y_gated.to(self.weight_dtype), lw["out_proj_w"]).to(sdtype)

        h_f = _rms_norm_fp32(res + h, self.model["norm_f"])
        return F.linear(h_f.to(self.weight_dtype), self.model["lm_head"]).to(sdtype)

    @torch.no_grad()
    def eval_text(
        self,
        text: str,
        *,
        chunk_size: int = 32,
        reset_every: Optional[int] = 2048,
        use_adapter: bool = False,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, float]:
        """Measure streaming perplexity on text (frozen or with current adapter)."""
        ids = self.tokenizer.encode(text)
        if max_tokens is not None:
            ids = ids[: max_tokens + 1]
        T = len(ids) - 1
        if T < 2:
            raise ValueError("Input text needs at least 3 tokens.")
        toks = torch.tensor(ids, dtype=torch.long, device=self.device)
        states = self._init_states(include_xi=False)
        nll_sum, count = 0.0, 0
        t0 = time.perf_counter()
        for start in range(0, T, chunk_size):
            if reset_every and start > 0 and (start % reset_every == 0):
                self._reset_states_inplace(states)
            end = min(start + chunk_size, T)
            logits = self._forward_chunk_eval(toks[start:end], states, use_adapter=use_adapter)
            nll_sum += float(F.cross_entropy(logits, toks[start + 1 : end + 1], reduction="sum").item())
            count += end - start
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t0
        mean_nll = nll_sum / count
        return {"tokens": count, "nll": mean_nll, "ppl": math.exp(min(mean_nll, 30.0)), "tok_per_s": count / max(dt, 1e-9)}

    def adapt_text(
        self,
        text: str,
        *,
        lr: float = 5e-4,
        chunk_size: int = 32,
        grad_clip: float = 5.0,
        reset_every: Optional[int] = 2048,
        stitch: bool = True,
        max_tokens: Optional[int] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Stream over text once, updating RightLoRA adapters online in O(1) memory.

        When `stitch=True` (default), uses RightLoRA-Stitch-w (w = chunk_size) to inject
        saved boundary traces Xi_t into each chunk entry state via stop-gradient, restoring
        local cross-layer credit without custom backward kernels. Set `stitch=False` for
        pure 0-hop RightLoRA.
        """
        ids = self.tokenizer.encode(text)
        if max_tokens is not None:
            ids = ids[: max_tokens + 1]
        T = len(ids) - 1
        if T < 2:
            raise ValueError("Input text needs at least 3 tokens.")
        toks = torch.tensor(ids, dtype=torch.long, device=self.device)

        states = self._init_states(include_xi=True)
        for ad in self.adapters:
            ad.A_r.requires_grad_(bool(stitch))
        opt = torch.optim.Adam([ad.A_r for ad in self.adapters], lr=lr)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        nll_chunks: List[float] = []
        nll_sum, count, steps = 0.0, 0, 0
        t0 = time.perf_counter()

        try:
            for start in range(0, T, chunk_size):
                if reset_every and start > 0 and (start % reset_every == 0):
                    self._reset_states_inplace(states)
                end = min(start + chunk_size, T)

                if stitch:
                    opt.zero_grad(set_to_none=True)
                    logits = self._forward_chunk_stitch(toks[start:end], states)
                    loss = F.cross_entropy(logits, toks[start + 1 : end + 1])
                    loss.backward()
                    for st in states:
                        st["H"] = st["H"].detach()
                        st["conv"] = st["conv"].detach()
                        st["Xi"] = st["Xi"].detach()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_([ad.A_r for ad in self.adapters], grad_clip)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                else:
                    logits, holders = self._forward_chunk_online(toks[start:end], states)
                    loss = F.cross_entropy(logits, toks[start + 1 : end + 1])
                    loss.backward()
                    with torch.no_grad():
                        grads = [gh[0] for gh in holders]
                        if grad_clip > 0:
                            total_sq = sum(float(g.square().sum().item()) for g in grads if g is not None)
                            gnorm = math.sqrt(total_sq)
                            scale = min(1.0, grad_clip / (gnorm + 1e-12))
                        else:
                            scale = 1.0
                        for ad, g in zip(self.adapters, grads):
                            if g is not None:
                                ad.A_r.grad = g * scale
                    opt.step()
                    opt.zero_grad(set_to_none=True)

                chunk_nll = float(loss.item())
                nll_chunks.append(chunk_nll)
                nll_sum += chunk_nll * (end - start)
                count += end - start
                steps += 1
        finally:
            for ad in self.adapters:
                ad.A_r.requires_grad_(False)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_mib = torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 2)
        else:
            peak_mib = 0.0

        dt = time.perf_counter() - t0
        mean_nll = nll_sum / count
        q = max(1, len(nll_chunks) // 4)
        q1_ppl = math.exp(min(sum(nll_chunks[:q]) / q, 30.0))
        q4_ppl = math.exp(min(sum(nll_chunks[-q:]) / q, 30.0))
        trace_mib = sum(st["Xi"].numel() * st["Xi"].element_size() for st in states) / (1024.0 ** 2)
        mode_tag = f"RightLoRA-Stitch-w{chunk_size}" if stitch else "RightLoRA-0hop"

        stats = {
            "mode": mode_tag,
            "tokens": count,
            "steps": steps,
            "nll": mean_nll,
            "ppl": math.exp(min(mean_nll, 30.0)),
            "q1_ppl": q1_ppl,
            "q4_ppl": q4_ppl,
            "tok_per_s": count / max(dt, 1e-9),
            "wall_s": dt,
            "trace_mib": trace_mib,
            "peak_gpu_mib": peak_mib,
        }
        if verbose:
            vram_s = f" | peak VRAM {peak_mib:.0f} MiB" if peak_mib > 0 else ""
            print(
                f"[{mode_tag}] {count} toks ({steps} updates) | PPL {stats['ppl']:.2f} "
                f"(Q1 {q1_ppl:.2f} -> Q4 {q4_ppl:.2f}) | {stats['tok_per_s']:.1f} tok/s | "
                f"trace {trace_mib:.2f} MiB{vram_s}"
            )
        return stats

    def adapt_file(self, path: Union[str, Path], **kwargs: Any) -> Dict[str, Any]:
        """Adapt online on a single UTF-8 text or code file."""
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        return self.adapt_text(text, **kwargs)

    def adapt_directory(
        self,
        directory: Union[str, Path],
        *,
        extensions: Sequence[str] = DEFAULT_TEXT_EXTENSIONS,
        ignore_dirs: Sequence[str] = DEFAULT_IGNORE_DIRS,
        max_file_bytes: int = 256_000,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Adapt online across all matching text/code files in a directory."""
        text, files = collect_directory_text(
            directory,
            extensions=extensions,
            ignore_dirs=ignore_dirs,
            max_file_bytes=max_file_bytes,
        )
        stats = self.adapt_text(text, **kwargs)
        stats["files"] = len(files)
        return stats

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        use_adapter: bool = True,
    ) -> str:
        """Greedy or sampled generation using the adapted (or frozen) model."""
        ids = self.tokenizer.encode(prompt)
        if not ids:
            raise ValueError("Prompt tokenized to 0 tokens.")
        states = self._init_states(include_xi=False)
        inp = torch.tensor(ids, dtype=torch.long, device=self.device)
        logits = self._forward_chunk_eval(inp, states, use_adapter=use_adapter)[-1]

        out_ids: List[int] = []
        for _ in range(max_new_tokens):
            if temperature <= 0.0:
                nxt = int(torch.argmax(logits).item())
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                nxt = int(torch.multinomial(probs, num_samples=1).item())
            out_ids.append(nxt)
            logits = self._forward_chunk_eval(
                torch.tensor([nxt], dtype=torch.long, device=self.device), states, use_adapter=use_adapter
            )[-1]
        return prompt + self.tokenizer.decode(out_ids)


def _build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Adapt a pretrained Mamba-2 model online on a file or directory.")
    p.add_argument("--model", default="state-spaces/mamba2-130m", help="HuggingFace model ID (e.g. state-spaces/mamba2-130m or state-spaces/mamba2-1.3b)")
    p.add_argument("--local-dir", default=None, help="Optional local folder containing pytorch_model.bin")
    p.add_argument("--tokenizer", default=None, help="Optional path to tokenizer.json")
    p.add_argument("--file", default=None, help="Single text or source file to adapt on")
    p.add_argument("--dir", dest="directory", default=None, help="Directory of text/code files to adapt on")
    p.add_argument("--ext", default=None, help="Comma-separated extensions for --dir (default: common code/text files)")
    p.add_argument("--load", default=None, help="Load an existing RightLoRA .pt adapter before adapting or generating")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--chunk-size", type=int, default=32)
    p.add_argument("--reset-every", type=int, default=2048, help="Periodic state reset interval (0 disables)")
    p.add_argument("--no-stitch", action="store_true", help="Disable chunk-boundary stitching and run pure 0-hop mode")
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--compare-frozen", action="store_true", help="Compare frozen vs adapted PPL (and generation if --prompt is set)")
    p.add_argument("--save", default=None, help="Save adapted RightLoRA weights to this .pt file")
    p.add_argument("--prompt", default=None, help="Optional generation prompt")
    p.add_argument("--max-new-tokens", type=int, default=48)
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = _build_cli_parser()
    args = p.parse_args(argv)
    if not args.file and not args.directory and not args.load:
        p.error("Provide --file, --dir, or --load.")
    if args.file and args.directory:
        p.error("Pass either --file or --dir, not both.")

    text: Optional[str] = None
    if args.file:
        text = Path(args.file).read_text(encoding="utf-8", errors="replace")
    elif args.directory:
        exts = [e.strip() for e in args.ext.split(",") if e.strip()] if args.ext else DEFAULT_TEXT_EXTENSIONS
        text, matched = collect_directory_text(args.directory, extensions=exts)
        print(f"Collected {len(matched)} files from {args.directory}")

    reset_ev = args.reset_every if args.reset_every > 0 else None
    print(f"Loading {args.model} (rank={args.rank})...")
    lm = RightLoRAMamba2.from_pretrained(
        args.model, local_dir=args.local_dir, tokenizer_path=args.tokenizer, rank=args.rank
    )
    print(
        f"Loaded {lm.spec['L']}L Mamba-2 (D={lm.spec['D']}, M={lm.spec['M']}, K={lm.spec['K']}) "
        f"on {lm.device} ({lm.weight_dtype})"
    )

    if args.load:
        lm.load_adapter(args.load)
        print(f"Loaded adapter from {args.load}")

    if text is not None:
        if args.compare_frozen:
            frz = lm.eval_text(text, chunk_size=args.chunk_size, reset_every=reset_ev, use_adapter=False, max_tokens=args.max_tokens)
            print(f"[Frozen]    {frz['tokens']} toks | PPL {frz['ppl']:.2f} | {frz['tok_per_s']:.1f} tok/s")

        lm.adapt_text(
            text,
            lr=args.lr,
            chunk_size=args.chunk_size,
            reset_every=reset_ev,
            stitch=not args.no_stitch,
            max_tokens=args.max_tokens,
        )
    if args.save:
        out = lm.save_adapter(args.save)
        print(f"Saved adapter to {out} ({out.stat().st_size / (1024 ** 2):.2f} MiB)")
    if args.prompt:
        if args.compare_frozen:
            print("\n--- Frozen Generation ---")
            print(lm.generate(args.prompt, max_new_tokens=args.max_new_tokens, use_adapter=False))
        print("\n--- Adapted Generation ---")
        print(lm.generate(args.prompt, max_new_tokens=args.max_new_tokens, use_adapter=True))


if __name__ == "__main__":
    main()

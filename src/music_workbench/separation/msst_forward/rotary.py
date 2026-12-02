"""Minimal rotary position embedding, numerically identical to ``rotary_embedding_torch``.

Vendored (MIT, lucidrains) so the msst_forward module stays within its allowed
dependency set (torch/torchaudio/einops/pyyaml/numpy). Uses the interleaved
convention of rotary_embedding_torch (``repeat(..., r=2)`` angles +
``rotate_half`` on ``(d r)`` pairs), which is what MSST checkpoints were
trained with. The ``freqs`` buffer is persistent on purpose: MSST checkpoints
store ``rotary_embed.freqs`` (shape ``(dim // 2,)``).
"""

from __future__ import annotations

from typing import cast

import torch
from einops import rearrange, repeat
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


class RotaryEmbedding(nn.Module):
    """1-D rotary embedding matching rotary_embedding_torch's math exactly."""

    def __init__(self, dim: int, base: int = 10000) -> None:
        super().__init__()
        freqs = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("freqs", freqs)

    def forward(self, seq_len: int, device: torch.device | str) -> torch.Tensor:
        freqs = cast("torch.Tensor", self.freqs)
        pos = torch.arange(seq_len, device=torch.device(device), dtype=freqs.dtype)
        angles = torch.outer(pos, freqs.to(device))
        # interleaved layout, as in rotary_embedding_torch: [f0, f0, f1, f1, ...]
        return repeat(angles, "... n -> ... (n r)", r=2)

    def rotate_queries_or_keys(self, t: torch.Tensor, seq_dim: int = -2) -> torch.Tensor:
        seq_len = t.shape[seq_dim]
        emb = self.forward(seq_len, device=t.device)
        # broadcast (n, d) over leading dims of t, e.g. (b, h, n, d)
        while emb.ndim < t.ndim:
            emb = emb.unsqueeze(0)
        return t * emb.cos() + rotate_half(t) * emb.sin()

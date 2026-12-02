"""Attention backend vendored from MSST (models/bs_roformer/attend.py, MIT).

Only the inference path is kept: flash attention via
``F.scaled_dot_product_attention`` when requested, otherwise the explicit
similarity/softmax path. Numerically identical to upstream.
"""

from __future__ import annotations

from typing import TypeVar

import torch
import torch.nn.functional as F
from torch import einsum, nn

_T = TypeVar("_T")


def _default(v: _T | None, d: _T) -> _T:
    return v if v is not None else d


class Attend(nn.Module):
    def __init__(
        self,
        dropout: float = 0.0,
        flash: bool = False,
        scale: float | None = None,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.dropout = dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.flash = flash
        assert not (flash and tuple(map(int, torch.__version__.split(".")[:2])) < (2, 0)), (
            "in order to use flash attention, you must be using pytorch 2.0 or above"
        )

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        einstein notation
        b - batch
        h - heads
        n, i, j - sequence length (base sequence length, source, target)
        d - feature dimension
        """
        scale: float = _default(self.scale, q.shape[-1] ** -0.5)

        if self.flash:
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout if self.training else 0.0,
                scale=float(scale),
            )

        sim = einsum("b h i d, b h j d -> b h i j", q, k) * scale
        attn = sim.softmax(dim=-1)
        attn = self.attn_dropout(attn)
        return einsum("b h i j, b h j d -> b h i d", attn, v)

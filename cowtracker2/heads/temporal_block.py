# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Temporal self-attention block of the point refiner."""

from torch import nn, Tensor

from ..third_party.vggt.layers.attention import MemEffAttention
from ..third_party.vggt.layers.mlp import Mlp


class SelfAttentionBlock(nn.Module):
    """Pre-norm self-attention + MLP block."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        # Without xFormers, `MemEffAttention` runs PyTorch's
        # `scaled_dot_product_attention`.
        self.attn = MemEffAttention(dim, num_heads=num_heads, qkv_bias=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=nn.GELU,
            bias=True,
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TemporalSelfAttentionBlock(nn.Module):
    """Self-attention across time, independently for every point.

    Input and output: [B, S, N, C].
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.self_attn_block = SelfAttentionBlock(dim, num_heads, mlp_ratio)

    def forward(self, x: Tensor) -> Tensor:
        B, S, N, C = x.shape
        if S <= 1:
            return x
        x = x.permute(0, 2, 1, 3).reshape(B * N, S, C)
        x = self.self_attn_block(x)
        return x.reshape(B, N, S, C).permute(0, 2, 1, 3)

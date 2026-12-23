# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-point primitives of the tracking head."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def pointwise(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """Apply a 1x1 `nn.Conv2d` to channel-last points `[..., C]`."""
    return F.linear(x, conv.weight.flatten(1), conv.bias)


def sample(fmap: torch.Tensor, q: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Bilinearly sample `fmap` [B*S, C, h, w] at points `q` [B, S, N, 2].

    `q` is in pixels of `fmap` (pixel-centre convention, align_corners=True,
    zero padding outside). `fmap` and `q` are float32 so that the sampling
    position is exact; the result is cast to `out_dtype`.
    """
    B, S, N, _ = q.shape
    h, w = fmap.shape[-2:]
    gx = 2.0 * q[..., 0] / max(w - 1, 1) - 1.0
    gy = 2.0 * q[..., 1] / max(h - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1).reshape(B * S, N, 1, 2)
    out = F.grid_sample(fmap, grid, mode="bilinear", align_corners=True)
    return out.to(out_dtype).reshape(B, S, -1, N).permute(0, 1, 3, 2)


def sincos_embed_1d(embed_dim: int, pos: torch.Tensor) -> torch.Tensor:
    """1D sine / cosine embedding of the positions `pos` -> [1, M, embed_dim]."""
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=torch.double)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    out = torch.einsum("m,d->md", pos.reshape(-1), omega)
    emb = torch.cat([torch.sin(out), torch.cos(out)], dim=1)
    return emb[None].float()

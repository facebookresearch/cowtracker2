# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Point refiner: one token per (frame, point).

A ViT-S whose blocks alternate attention over the points of a frame (spatial)
with attention over the frames of a point (temporal, after every second
block), followed by a DPT-style decoder applied per point. Each point carries a
position embedding read at its query location and a sine / cosine embedding of
its frame index.
"""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import sincos_embed_1d
from .temporal_block import TemporalSelfAttentionBlock

VIT_ENCODER = "vit_small_patch16_224"
VIT_FEATURES = 64
VIT_OUT_CHANNELS = (48, 96, 192, 384)
VIT_TAPS = (2, 5, 8, 11)


class _PointResidualUnit(nn.Module):
    """Residual unit with per-point linear layers: ReLU, Linear, ReLU, Linear, skip."""

    def __init__(self, features: int) -> None:
        super().__init__()
        self.conv1 = nn.Linear(features, features)
        self.conv2 = nn.Linear(features, features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(F.relu(self.conv1(F.relu(x)))) + x


class _PointFusionBlock(nn.Module):
    """DPT feature fusion block without spatial resampling."""

    def __init__(self, features: int, with_skip_input: bool = True) -> None:
        super().__init__()
        self.out_conv = nn.Linear(features, features)
        self.resConfUnit1 = _PointResidualUnit(features) if with_skip_input else None
        self.resConfUnit2 = _PointResidualUnit(features)

    def forward(
        self, x: torch.Tensor, skip: torch.Tensor | None = None
    ) -> torch.Tensor:
        if skip is not None:
            x = x + self.resConfUnit1(skip)
        return self.out_conv(self.resConfUnit2(x))


class PointDPTDecoder(nn.Module):
    """DPT decoder on per-point tokens: four tapped layers, projected and fused
    from the deepest to the shallowest, output `features // 2` channels."""

    def __init__(
        self, in_channels: int, features: int, out_channels: tuple[int, ...]
    ) -> None:
        super().__init__()
        self.projects = nn.ModuleList([nn.Linear(in_channels, c) for c in out_channels])
        self.layer_rn = nn.ModuleList(
            [nn.Linear(c, features, bias=False) for c in out_channels]
        )
        self.refinenet = nn.ModuleList(
            [_PointFusionBlock(features, with_skip_input=i < 3) for i in range(4)]
        )
        self.output_conv1 = nn.Linear(features, features // 2)

    def forward(self, taps: list[torch.Tensor]) -> torch.Tensor:
        layers = [
            rn(proj(t)) for t, proj, rn in zip(taps, self.projects, self.layer_rn)
        ]
        path = self.refinenet[3](layers[3])
        for i in (2, 1, 0):
            path = self.refinenet[i](path, layers[i])
        return self.output_conv1(path)


class PointRefiner(nn.Module):
    """[B, T, N, input_dim] tokens -> [B, T, N, VIT_FEATURES // 2]."""

    def __init__(
        self,
        input_dim: int,
        temporal_interleave_stride: int = 2,
        max_frames: int = 256,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        vit = timm.create_model(VIT_ENCODER, pretrained=False, num_classes=0)
        self.blks = vit.blocks
        self.embed_dim = vit.embed_dim
        self.pos_embed = nn.Parameter(torch.zeros(1, 64, self.embed_dim))
        time_grid = torch.arange(max_frames, dtype=torch.float32)
        self.register_buffer(
            "time_emb", sincos_embed_1d(self.embed_dim, time_grid), persistent=False
        )
        self.point_embed = nn.Linear(input_dim, self.embed_dim)
        self.point_decoder = PointDPTDecoder(
            self.embed_dim, VIT_FEATURES, VIT_OUT_CHANNELS
        )
        num_heads = self.blks[0].attn.num_heads
        self.temporal_interleave_stride = temporal_interleave_stride
        num_temporal = len(self.blks) // temporal_interleave_stride
        self.temporal_blocks = nn.ModuleList(
            [
                TemporalSelfAttentionBlock(self.embed_dim, num_heads, mlp_ratio)
                for _ in range(num_temporal)
            ]
        )

    def time_embed(self, t: int, dtype: torch.dtype) -> torch.Tensor:
        """Frame embedding of a `t`-frame clip, the fixed table linearly
        resampled to `t` frames -> [1, t, 1, D]."""
        if t == self.time_emb.shape[1]:
            return self.time_emb.to(dtype)[:, :, None]
        temb = F.interpolate(
            self.time_emb.float().permute(0, 2, 1),
            size=t,
            mode="linear",
            align_corners=False,
        ).permute(0, 2, 1)
        return temb.to(dtype)[:, :, None]

    def point_pos_embed(
        self, token_xy: torch.Tensor, grid_h: int, grid_w: int
    ) -> torch.Tensor:
        """Position embedding at continuous coordinates of a `grid_h x grid_w`
        token grid (token (i, j) centred at (j, i)): the learned 8x8 table
        resized bicubically to the grid and sampled bilinearly.
        `token_xy` [B, N, 2] -> [B, 1, N, D]."""
        B, N, _ = token_xy.shape
        side = int(round(self.pos_embed.shape[1] ** 0.5))
        table = self.pos_embed.float().reshape(1, side, side, -1).permute(0, 3, 1, 2)
        if (grid_h, grid_w) != (side, side):
            table = F.interpolate(
                table,
                scale_factor=(grid_h / side, grid_w / side),
                mode="bicubic",
                antialias=False,
            )
        gx = 2.0 * token_xy[..., 0].float() / max(grid_w - 1, 1) - 1.0
        gy = 2.0 * token_xy[..., 1].float() / max(grid_h - 1, 1) - 1.0
        grid = torch.stack([gx, gy], dim=-1).reshape(1, B * N, 1, 2)
        pe = F.grid_sample(
            table, grid, mode="bilinear", padding_mode="border", align_corners=True
        )
        return pe[0, :, :, 0].t().reshape(B, 1, N, -1)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """x [B, T, N, input_dim], pos [B, 1, N, D] -> [B, T, N, VIT_FEATURES // 2]."""
        B, T, N, _ = x.shape
        x = self.point_embed(x)
        x = x + self.time_embed(T, x.dtype) + pos.to(x.dtype)
        x = x.reshape(B * T, N, -1)
        taps, j = [], 0
        for i, blk in enumerate(self.blks):
            x = blk(x)
            if (i + 1) % self.temporal_interleave_stride == 0:
                x = self.temporal_blocks[j](x.reshape(B, T, N, -1)).reshape(B * T, N, -1)
                j += 1
            if i in VIT_TAPS:
                taps.append(x)
        return self.point_decoder(taps).reshape(B, T, N, -1)

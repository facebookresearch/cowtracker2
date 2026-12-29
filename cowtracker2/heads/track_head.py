# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Sparse warping track head.

Every frame is turned into a feature map at half resolution (a DPT decoder on
the backbone tokens plus a small ResNet on the raw image). For each query
point, the template is the feature of the query frame at the query location.
The head then iterates: it samples the feature of every frame at the current
estimate of the point (the warp), puts it side by side with the template, the
hidden state and the displacement so far, and lets a point-time transformer
(`PointRefiner`) update the estimate. The same hidden layer that predicts the
update also predicts visibility, confidence and the motion state (whether the
point has moved in the world since the query frame).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..third_party.vggt.heads.dpt_head import DPTHead
from .features import ResNet18Deconv
from .ops import pointwise, sample
from .point_refiner import PointRefiner, VIT_FEATURES


class TrackHead(nn.Module):
    """Backbone tokens + images + query points -> tracks, visibility,
    confidence and motion state."""

    def __init__(
        self,
        dim_in: int = 2048,
        patch_size: int = 16,
        features: int = 128,
        intermediate_layer_idx: tuple[int, ...] = (4, 11, 17, 23),
        down_ratio: int = 2,
        iters: int = 6,
        side_channels: int = 128,
        refine_patch_size: int = 4,
        max_frames: int = 256,
    ) -> None:
        super().__init__()
        self.down_ratio = down_ratio
        self.iters = iters
        # Grid on which the refiner's position table is defined: one cell per
        # `refine_patch_size` pixels of the half-resolution feature map.
        self.refine_patch_size = refine_patch_size
        dim = VIT_FEATURES

        self.feature_extractor = DPTHead(
            dim_in=dim_in,
            patch_size=patch_size,
            features=features,
            feature_only=True,
            down_ratio=down_ratio,
            pos_embed=False,
            intermediate_layer_idx=list(intermediate_layer_idx),
        )
        self.fnet = ResNet18Deconv(3, side_channels)
        # Token per (frame, point): [template, warped feature, hidden, displacement].
        token_dim = 3 * dim + 2
        self.refine_net = PointRefiner(token_dim, max_frames=max_frames)
        self.fmap_conv = nn.Conv2d(features + side_channels, dim, 1, 1, 0, bias=True)
        self.hidden_conv = nn.Conv2d(2 * dim, dim, 1, 1, 0, bias=True)
        self.refine_transform = nn.Conv2d(dim // 2 * 3, dim, 1, 1, 0, bias=True)
        # Hidden layer shared by the update (dx, dy), visibility and confidence
        # logits, and by the motion-state logit (`dyn_out`).
        self.point_flow_head = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.ReLU(inplace=True),
            nn.Linear(2 * dim, 4),
        )
        self.dyn_out = nn.Linear(2 * dim, 1)

    def extract_features(
        self, tokens: list[torch.Tensor], images: torch.Tensor, patch_start_idx: int
    ) -> torch.Tensor:
        """DPT features concatenated with the side features -> [B, S, C, H/2, W/2]."""
        B, S, _, H, W = images.shape
        dpt = self.feature_extractor(tokens, images, patch_start_idx)
        side = self.fnet(images.view(B * S, 3, H, W))[0]
        _, c, hs, ws = side.shape
        side = side.view(B, S, c, hs, ws)
        h, w = dpt.shape[-2:]
        if (hs, ws) != (h, w):
            side = F.interpolate(
                side.view(B * S, c, hs, ws),
                size=(h, w),
                mode="bilinear",
                align_corners=True,
            ).view(B, S, c, h, w)
        return torch.cat([dpt, side], dim=2)

    def encode(
        self, tokens: list[torch.Tensor], images: torch.Tensor, patch_start_idx: int
    ) -> torch.Tensor:
        """Feature map of the clip `images` [B, S, 3, H, W] for `track`
        -> [B, S, C, H/2, W/2]. It does not depend on the queries."""
        B, S = images.shape[:2]
        features = self.extract_features(tokens, images, patch_start_idx)
        fmap = self.fmap_conv(features.flatten(0, 1))
        return fmap.view(B, S, *fmap.shape[1:])

    def forward(
        self,
        tokens: list[torch.Tensor],
        images: torch.Tensor,
        patch_start_idx: int,
        queries: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """`encode` followed by `track`."""
        return self.track(self.encode(tokens, images, patch_start_idx), queries)

    def track(self, fmap: torch.Tensor, queries: torch.Tensor) -> dict[str, torch.Tensor]:
        """Track `queries` [B, N, 2] (pixels of the first frame of the clip)
        through the clip with the feature map `fmap` of `encode`.

        Returns `track` [B, S, N, 2] (pixels), `vis`, `conf` and `motion`
        [B, S, N] (probabilities).
        """
        if queries.dim() != 3 or queries.shape[-1] != 2:
            raise ValueError(f"queries must be [B, N, 2], got {tuple(queries.shape)}")
        B, S, _, hs, ws = fmap.shape
        N = queries.shape[1]
        ratio = self.down_ratio
        dtype = fmap.dtype
        # Exact sampling positions: the map and all coordinates stay float32.
        fmap32 = fmap.flatten(0, 1).float()

        # Coordinates in pixels of the half-resolution map throughout.
        q0 = queries.float() / ratio
        q0_b = q0.unsqueeze(1).expand(B, S, N, 2)
        f0 = sample(
            fmap32.reshape(B, S, *fmap32.shape[1:])[:, 0], q0.unsqueeze(1), dtype
        ).expand(B, S, N, -1)
        p = self.refine_patch_size
        pos = self.refine_net.point_pos_embed((q0 - (p - 1) / 2.0) / p, hs // p, ws // p)

        net = pointwise(self.hidden_conv, torch.cat([f0, sample(fmap32, q0_b, dtype)], -1))
        q = q0_b.contiguous()
        for _ in range(self.iters):
            warp = sample(fmap32, q, dtype)
            tokens_in = torch.cat([f0, warp, net, (q - q0_b).to(dtype)], dim=-1)
            refined = self.refine_net(tokens_in, pos)
            net = pointwise(self.refine_transform, torch.cat([refined, net], -1))
            hidden = self.point_flow_head[1](self.point_flow_head[0](net))
            # Logits in float32 before the sigmoids.
            update = self.point_flow_head[2](hidden).float()
            motion_logit = self.dyn_out(hidden).float()
            q = q + update[..., :2]

        track = q * ratio
        # The query frame is the reference: pin it to the query and shift the
        # whole track by the same amount.
        track = track - (track[:, 0:1] - queries.float().unsqueeze(1))
        return {
            "track": track,
            "vis": torch.sigmoid(update[..., 2]),
            "conf": torch.sigmoid(update[..., 3]),
            "motion": torch.sigmoid(motion_logit[..., 0]),
        }

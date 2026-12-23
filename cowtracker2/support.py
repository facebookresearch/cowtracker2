# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Support points: extra points tracked together with the queries.

The point refiner attends across the points of a frame, so a query tracked
alone lacks the context of its neighbourhood. Support points restore it: the
nodes of one image-aligned grid of spacing `spacing` px that lie within
`radius` px (L-inf) of any query of the group, each node once. They are tracked
with the queries and their outputs are discarded.
"""

import torch

# Paper setting for sparse queries: grid nodes within 28 px, spacing 4.5 px.
SUPPORT_RADIUS = 28.0
SUPPORT_SPACING = 4.5


def shared_lattice(
    pts: torch.Tensor,
    height: int,
    width: int,
    radius: float = SUPPORT_RADIUS,
    spacing: float = SUPPORT_SPACING,
) -> torch.Tensor:
    """Support points [M, 2] (pixels, x / y) for the queries `pts` [K, 2] of an
    image of `height` x `width` pixels. The grid is centred on the image and
    only nodes inside the image are kept; the nodes are sorted by x, then y."""

    def axis(n: int) -> torch.Tensor:
        c, k = (n - 1) / 2, int(((n - 1) / 2) // spacing)
        a = c + spacing * torch.arange(-k, k + 1, device=pts.device, dtype=torch.float32)
        return a[(a >= 0) & (a <= n - 1)]

    xs, ys = axis(width), axis(height)
    p = pts.float()
    near_x = (xs[None] - p[:, :1]).abs() <= radius + 1e-4
    near_y = (ys[None] - p[:, 1:]).abs() <= radius + 1e-4
    iy, ix = (near_y[:, :, None] & near_x[:, None, :]).any(0).nonzero(as_tuple=True)
    nodes = torch.stack([xs[ix], ys[iy]], dim=-1)
    return (torch.unique(torch.round(nodes * 1000), dim=0) / 1000).to(pts.dtype)

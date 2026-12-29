# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Splitting the points into several head calls must not encode the clip again,
and must not change the predictions. Runs on the CPU, without the weights."""

import pytest
import torch
import torch.nn as nn

from cowtracker2 import CoWTracker2, track_queries
from cowtracker2.heads.track_head import TrackHead
from cowtracker2.support import shared_lattice

H, W = 32, 48


class TinyBackbone(nn.Module):
    """Stand-in for the aggregator: random tokens of the right shape."""

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, 16, 16)

    def forward(self, images):
        b, s = images.shape[:2]
        tokens = self.proj(images.flatten(0, 1)).flatten(2).transpose(1, 2)
        return [tokens.view(b, s, *tokens.shape[1:])] * 24, 0


class TinyTracker(CoWTracker2):
    def __init__(self, window_len: int = 125) -> None:
        nn.Module.__init__(self)
        self.aggregator = TinyBackbone()
        self.tracking_head = TrackHead(dim_in=32)
        self.window_len, self.window_stride, self.window_memory = window_len, window_len, 10
        self.autocast_dtype = torch.float32
        self.calls = {"backbone": 0, "features": 0}
        self.aggregator.register_forward_hook(lambda *_: self._count("backbone"))
        self.tracking_head.fnet.register_forward_hook(lambda *_: self._count("features"))

    def _count(self, name: str) -> None:
        self.calls[name] += 1


@pytest.fixture
def setup():
    torch.manual_seed(0)
    video = torch.rand(5, 3, H, W) * 255
    xy = torch.rand(3, 2) * torch.tensor([W - 1.0, H - 1.0])
    return video, xy


@pytest.mark.parametrize("window_len, encodings", [(125, 1), (4, 2)])
def test_split_queries_encode_the_clip_once(setup, window_len, encodings):
    video, xy = setup
    model = TinyTracker(window_len).eval()
    frames = torch.zeros(len(xy), dtype=torch.long)
    out = track_queries(model, video, frames, xy, max_point_frames=1)  # one query per head call
    assert model.calls == {"backbone": encodings, "features": encodings}
    # The same as tracking every query on its own with its support points.
    for i in range(len(xy)):
        pts = torch.cat([xy[i : i + 1], shared_lattice(xy[i : i + 1], H, W)])
        alone = model.track_clip(video[None] / 255, pts[None])
        for key in out:
            torch.testing.assert_close(out[key][:, i], alone[key][0, :, 0])


def test_point_chunks_encode_the_clip_once(setup):
    video, xy = setup
    model = TinyTracker().eval()
    images = video[None] / 255
    out = model.clip_forward(images, xy[None], point_frames=len(video))  # 3 chunks
    assert model.calls == {"backbone": 1, "features": 1}
    for c in range(3):
        alone = model.clip_forward(images, xy[None, c::3])
        for key in out:
            torch.testing.assert_close(out[key][:, :, c::3], alone[key])

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""CoWTracker2: a VGGT-Omega backbone and the sparse warping track head."""

from __future__ import annotations

import contextlib
import os

import torch
import torch.nn as nn

from .heads.track_head import TrackHead
from .heads.windowed import windowed_forward
from .third_party.vggt_omega.models.aggregator import Aggregator

# Input resolution of the model (height, width).
MODEL_HW = (384, 640)
OUTPUT_KEYS = ("track", "vis", "conf", "motion")
# Hugging Face repository and file that hold the released weights.
DEFAULT_REPO_ID = "facebook/cowtracker2"
DEFAULT_FILENAME = "cowtracker2.safetensors"
# Head memory bound for dense grids: points x frames per head call.
POINT_FRAMES = 48 * 3840

_PATCH_SIZE = 16
_EMBED_DIM = 1024
_DEPTH = 24
_TAPS = (4, 11, 17, 23)
_REGISTER_BLOCKS = [2, 6, 9, 14, 20]


class CoWTracker2(nn.Module):
    """Point tracker. `aggregator` encodes the frames of a clip (the query
    frame first); `tracking_head` tracks query points of the first frame
    through the clip.

    Clips longer than `window_len` frames run in windows (see
    `heads/windowed.py`)."""

    def __init__(
        self, window_len: int = 125, window_stride: int = 125, window_memory: int = 10
    ) -> None:
        super().__init__()
        self.aggregator = Aggregator(
            patch_size=_PATCH_SIZE,
            embed_dim=_EMBED_DIM,
            depth=_DEPTH,
            register_attention_block_indices=_REGISTER_BLOCKS,
            cached_layer_indices=_TAPS,
        )
        self.tracking_head = TrackHead(
            dim_in=2 * _EMBED_DIM,
            patch_size=_PATCH_SIZE,
            intermediate_layer_idx=_TAPS,
        )
        self.window_len = window_len
        self.window_stride = window_stride
        self.window_memory = window_memory
        # bf16 autocast, as in the paper's evaluation; torch.float32 runs
        # without autocast.
        self.autocast_dtype = torch.bfloat16

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | None = None,
        device: str | torch.device = "cuda",
        filename: str = DEFAULT_FILENAME,
    ) -> "CoWTracker2":
        """Build the model and load its weights.

        `checkpoint` is one of:
        - None (default): download `filename` from the Hugging Face repository
          `facebook/cowtracker2` (cached after the first call);
        - a local `.safetensors` / `.pth` file, or a local directory holding
          `filename`;
        - the id of another Hugging Face repository ("user/name") holding
          `filename`."""
        checkpoint = _resolve_checkpoint(checkpoint, filename)
        # TF32 for float32 matrix products, as in training and evaluation.
        torch.set_float32_matmul_precision("high")
        with _skip_init():
            model = cls()
        if checkpoint.endswith(".safetensors"):
            from safetensors.torch import load_file

            state = load_file(checkpoint, device="cpu")
        else:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            state = state.get("model", state)
        model.load_state_dict(state, strict=True)
        del state
        model = model.to(device).to(torch.float32).eval()
        for p in model.parameters():
            p.requires_grad = False
        return model

    def _autocast(self, device: torch.device) -> torch.autocast:
        return torch.autocast(
            device_type=device.type,
            dtype=self.autocast_dtype,
            enabled=self.autocast_dtype != torch.float32,
        )

    @torch.inference_mode()
    def clip_forward(
        self,
        images: torch.Tensor,
        queries: torch.Tensor,
        point_frames: int | None = None,
        groups: list[tuple[torch.Tensor, int]] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Track `queries` [1, P, 2] (pixels of the first frame) through
        `images` [1, S, 3, 384, 640] (values in [0, 1]).

        The backbone and the feature decoder of the head run once. The points
        are tracked all together, or, when `point_frames` is set, in
        interleaved subsets such that points x frames stays within
        `point_frames` (each subset is tracked on its own).
        `groups` sets the head calls explicitly: in each
        (index, keep) the points `index` are tracked together, and the results
        of the first `keep` of them are returned (the others are context).
        Returns `track` [1, S, P, 2] and `vis` / `conf` / `motion` [1, S, P],
        float32."""
        if groups is None and point_frames is not None:
            chunks = point_chunks(queries.shape[1], images.shape[1], point_frames, queries.device)
            groups = [(c, len(c)) for c in chunks]
        with self._autocast(images.device):
            tokens, start = self.aggregator(images)
            if groups is None:
                pred = self.tracking_head(tokens, images, start, queries)
                return {k: pred[k].float() for k in OUTPUT_KEYS}
            num_points = queries.shape[1]
            out: dict[str, torch.Tensor] = {}
            fmap = self.tracking_head.encode(tokens, images, start)
            del tokens
            for index, keep in groups:
                pred = self.tracking_head.track(fmap, queries[:, index])
                for key in OUTPUT_KEYS:
                    if key not in out:
                        shape = list(pred[key].shape)
                        shape[2] = num_points
                        out[key] = torch.empty(
                            shape, device=queries.device, dtype=torch.float32
                        )
                    out[key][:, :, index[:keep]] = pred[key][:, :, :keep].float()
        return out

    def track_clip(
        self,
        images: torch.Tensor,
        queries: torch.Tensor,
        point_frames: int | None = None,
        groups: list[tuple[torch.Tensor, int]] | None = None,
    ) -> dict[str, torch.Tensor]:
        """`clip_forward`, in windows when the clip is longer than `window_len`."""
        num_frames = images.shape[1]
        if 0 < self.window_len < num_frames:
            return windowed_forward(
                lambda idx: self.clip_forward(images[:, idx], queries, point_frames, groups),
                num_frames,
                self.window_len,
                self.window_stride,
                self.window_memory,
                keys=OUTPUT_KEYS,
            )
        return self.clip_forward(images, queries, point_frames, groups)


def _resolve_checkpoint(checkpoint: str | None, filename: str) -> str:
    """Path of the weights file for `CoWTracker2.from_pretrained`: a local file
    is used as is, anything else is downloaded from Hugging Face."""
    if checkpoint is None:
        return _download(DEFAULT_REPO_ID, filename)
    checkpoint = os.fspath(checkpoint)
    path = os.path.join(checkpoint, filename) if os.path.isdir(checkpoint) else checkpoint
    if os.path.isfile(path):
        return path
    if path == checkpoint and _is_repo_id(checkpoint):
        return _download(checkpoint, filename)
    raise FileNotFoundError(
        f"checkpoint not found: {path} (pass a local file, a directory holding {filename}, "
        f"a Hugging Face repository id such as {DEFAULT_REPO_ID!r}, or None to download the "
        "released weights)"
    )


def _is_repo_id(name: str) -> bool:
    """Whether `name` reads as a Hugging Face repository id ("user/name")
    rather than as a file path."""
    return (
        name.count("/") == 1
        and not name.startswith((".", "/", "~"))
        and not name.endswith(("/", ".safetensors", ".pth", ".pt"))
    )


def _download(repo_id: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename)


@contextlib.contextmanager
def _skip_init():
    """Skip the random initialization of parameters while building a model
    whose parameters are all loaded from a checkpoint afterwards."""
    names = (
        "uniform_", "normal_", "trunc_normal_", "constant_", "ones_", "zeros_",
        "kaiming_uniform_", "kaiming_normal_", "xavier_uniform_", "xavier_normal_",
    )  # fmt: skip
    saved = {n: getattr(torch.nn.init, n) for n in names}
    for n in names:
        setattr(torch.nn.init, n, lambda tensor, *args, **kwargs: tensor)
    try:
        yield
    finally:
        for n, fn in saved.items():
            setattr(torch.nn.init, n, fn)


def point_chunks(
    num_points: int,
    num_frames: int,
    point_frames: int = POINT_FRAMES,
    device: torch.device | str = "cpu",
) -> list[torch.Tensor]:
    """Interleaved index sets (each a uniform subset of the points) so that
    points x frames stays within `point_frames` per head call."""
    k = max(1, -(-num_points * num_frames // point_frames))
    return [torch.arange(c, num_points, k, device=device) for c in range(k)]

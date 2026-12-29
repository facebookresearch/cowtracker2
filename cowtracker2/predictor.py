# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tracking a video: a grid of points or arbitrary query points.

Frames are resized to the model's 384 x 640 input; tracks are returned in
pixels of the input frames. Coordinates use the pixel-centre convention:
(0, 0) is the centre of the top-left pixel. A query at frame t is tracked
forward on frames t..T-1 and backward on frames t..0, each clip starting at
the query frame.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

from .model import CoWTracker2, MODEL_HW, POINT_FRAMES
from .support import shared_lattice

# Visibility threshold of the paper's evaluation.
VIS_THRESHOLD = 0.6
# Motion-state threshold: a point counts as moving when its probability of
# having moved in the world since the query frame is at least this.
MOTION_THRESHOLD = 0.5
# Grids with an object mask: margin (pixels) kept free of points along the
# outline of the mask, and most object / context points per head call.
MASK_MARGIN = 4
MASK_GROUP = 512


def resize_frames(frames: np.ndarray, hw: tuple[int, int] = MODEL_HW) -> np.ndarray:
    """[T, H, W, 3] uint8 -> [T, h, w, 3] uint8 (bilinear)."""
    h, w = hw
    return np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) for f in frames])


def video_tensor(frames: np.ndarray, device: str | torch.device = "cuda") -> torch.Tensor:
    """[T, H, W, 3] uint8 -> the model input video [T, 3, 384, 640], float32
    in [0, 255], contiguous."""
    small = torch.from_numpy(resize_frames(frames)).to(device)
    return small.permute(0, 3, 1, 2).float().contiguous()


def to_model_xy(
    xy: np.ndarray, native_wh: tuple[int, int], model_wh: tuple[int, int]
) -> np.ndarray:
    scale = np.array(model_wh, np.float64) / np.array(native_wh, np.float64)
    return (xy + 0.5) * scale - 0.5


def to_native_xy(
    xy: np.ndarray, native_wh: tuple[int, int], model_wh: tuple[int, int]
) -> np.ndarray:
    scale = np.array(native_wh, np.float64) / np.array(model_wh, np.float64)
    return (xy + 0.5) * scale - 0.5


def grid_queries(h: int, w: int, step: int) -> np.ndarray:
    """[N, 2] cell centres of a `step`-pixel grid over an h x w image, row-major."""
    ys, xs = np.meshgrid(
        np.arange(h // step) * step + (step - 1) / 2,
        np.arange(w // step) * step + (step - 1) / 2,
        indexing="ij",
    )
    return np.stack([xs.ravel(), ys.ravel()], -1)


def foreground_mask(mask: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """An object mask ([H, W] or [H, W, C], bool or uint8; non-zero = object)
    as a bool array of size `hw`. Label images with one value or colour per
    object work as they are; the faint noise of a JPEG mask is ignored."""
    m = np.asarray(mask)
    if m.dtype == bool:
        m = m.astype(np.uint8)
    if m.ndim == 3:
        m = m[..., :3].max(-1)
    top = float(m.max()) if m.size else 0.0
    m = (m > (0.25 * top if top > 32 else 0)).astype(np.uint8)
    if m.shape != tuple(hw):
        m = cv2.resize(m, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST_EXACT)
    return m > 0


def masked_grid_queries(mask: np.ndarray, grid_step: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Query points for a frame with an object mask [H, W] (bool): a coarse
    grid on the background and a fine grid on the object.

    The fine grid has one point per `grid_step` x `grid_step` cell of the
    384 x 640 model input, inside the mask shrunk by MASK_MARGIN pixels. The
    coarse grid takes every k-th row and column of it (at least 16 pixels
    apart), outside the mask grown by MASK_MARGIN pixels. Returns (background
    [M, 2], object [N, 2]) in pixels of the frame."""
    h, w = mask.shape
    mh, mw = MODEL_HW
    xy = to_native_xy(grid_queries(mh, mw, grid_step), (w, h), (mw, mh))
    r = MASK_MARGIN
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    disk = (xx**2 + yy**2 <= r**2).astype(np.uint8)
    m = mask.astype(np.uint8)
    border = {"borderType": cv2.BORDER_CONSTANT, "borderValue": 0}
    inner = cv2.erode(m, disk, **border) > 0
    outer = cv2.dilate(m, disk, **border) > 0

    def at(image: np.ndarray, ij: np.ndarray) -> np.ndarray:
        return image[ij[:, 1].clip(0, h - 1), ij[:, 0].clip(0, w - 1)]

    nearest = np.rint(xy).astype(int)
    is_object = at(inner, nearest)
    if not is_object.any():  # a thin or tiny object: use the whole mask
        is_object = at(mask, nearest)
    k = -(-max(16, 2 * grid_step) // grid_step)
    row, col = np.divmod(np.arange(len(xy)), mw // grid_step)
    coarse = (row % k == k // 2) & (col % k == k // 2)
    is_background = coarse & ~at(outer, np.floor(xy).astype(int))
    return xy[is_background], xy[is_object]


def _mask_groups(num_background: int, num_object: int, device) -> list[tuple[torch.Tensor, int]]:
    """Head calls for background points followed by object points: all
    background points together, then the object points in groups of MASK_GROUP,
    each with up to MASK_GROUP evenly spaced background points as context."""
    background = torch.arange(num_background, device=device)
    context = background
    if num_background > MASK_GROUP:
        picks = np.round(np.linspace(0, num_background - 1, MASK_GROUP)).astype(np.int64)
        context = torch.from_numpy(picks).to(device)
    groups = [(background, num_background)] if num_background else []
    for part in torch.arange(num_object, device=device).split(MASK_GROUP) if num_object else ():
        groups.append((torch.cat([num_background + part, context]), len(part)))
    return groups


def _images(model: CoWTracker2, video: torch.Tensor, frame_ids: list[int]) -> torch.Tensor:
    """The clip `video[frame_ids]` as model input [1, S, 3, H, W] in [0, 1]."""
    return (video[frame_ids] / 255.0).unsqueeze(0)


def _directions(num_frames: int, t: int, bidirectional: bool) -> list[list[int]]:
    """Frame indices of the backward and forward clips of a query at frame t
    (forward last, so it writes the query frame)."""
    clips = []
    if bidirectional and t > 0:
        clips.append(list(range(t, -1, -1)))
    if t < num_frames - 1:
        clips.append(list(range(t, num_frames)))
    return clips


@torch.inference_mode()
def track_queries(
    model: CoWTracker2,
    video: torch.Tensor,
    query_frames: torch.Tensor,
    query_xy: torch.Tensor,
    support: bool = True,
    bidirectional: bool = True,
    max_point_frames: int | None = POINT_FRAMES,
) -> dict[str, torch.Tensor]:
    """Track queries given in model coordinates.

    `video` [T, 3, 384, 640] float in [0, 255] (`video_tensor`),
    `query_frames` [N] (int) and `query_xy` [N, 2] (pixels of the 384 x 640
    input). Queries are grouped by query frame; each group is tracked with its
    support points (`support.shared_lattice`) in one head call per clip, or
    in several when (queries + support) x frames exceeds `max_point_frames`
    (None: never split); the head calls share one encoding of the clip.
    Returns `track` [T, N, 2] and `vis` / `conf` /
    `motion` [T, N] (float32 tensors); frames a query was not tracked on are
    NaN for `track` and 0 otherwise.
    """
    num_frames, _, height, width = video.shape
    device = video.device
    query_frames = query_frames.to(device).long()
    query_xy = query_xy.to(device).float()
    n = query_xy.shape[0]
    out = {
        "track": torch.full((num_frames, n, 2), float("nan"), device=device),
        "vis": torch.zeros(num_frames, n, device=device),
        "conf": torch.zeros(num_frames, n, device=device),
        "motion": torch.zeros(num_frames, n, device=device),
    }
    for t in torch.unique(query_frames).tolist():
        idx = torch.nonzero(query_frames == t, as_tuple=False)[:, 0]
        for frame_ids in _directions(num_frames, t, bidirectional):
            images = _images(model, video, frame_ids)
            rows = torch.as_tensor(frame_ids, device=device)[:, None]
            per_forward = _forward_len(model, len(frame_ids))
            parts = _query_parts(idx, query_xy, per_forward, support, height, width,
                                 max_point_frames)
            # One head call per part: its queries, then its support points.
            points, groups, start = [], [], 0
            for part in parts:
                pts = query_xy[part]
                if support:
                    pts = torch.cat([pts, shared_lattice(pts, height, width)])
                points.append(pts)
                index = torch.arange(start, start + pts.shape[0], device=device)
                groups.append((index, part.shape[0]))
                start += pts.shape[0]
            pred = model.track_clip(images, torch.cat(points)[None], groups=groups)
            for part, (index, keep) in zip(parts, groups):
                for key in out:
                    out[key][rows, part[None]] = pred[key][0][:, index[:keep]]
    return out


def _query_parts(
    idx: torch.Tensor,
    query_xy: torch.Tensor,
    num_frames: int,
    support: bool,
    height: int,
    width: int,
    max_point_frames: int | None,
) -> list[torch.Tensor]:
    """Split a query group into contiguous parts whose (queries + support)
    x frames fits `max_point_frames`; one part when it fits or when None."""
    if max_point_frames is None:
        return [idx]
    parts = [idx]
    while True:
        biggest = max(
            p.shape[0]
            + (shared_lattice(query_xy[p], height, width).shape[0] if support else 0)
            for p in parts
        )
        if biggest * num_frames <= max_point_frames or max(p.shape[0] for p in parts) == 1:
            return parts
        parts = [h for p in parts for h in torch.tensor_split(p, 2) if h.numel()]


@torch.inference_mode()
def track_points(
    model: CoWTracker2,
    frames: np.ndarray,
    queries: np.ndarray,
    support: bool = True,
    bidirectional: bool = True,
    device: str | torch.device = "cuda",
) -> dict[str, np.ndarray]:
    """Track arbitrary query points through `frames` [T, H, W, 3] (uint8).

    `queries` [N, 3] are (t, x, y): the query frame and the point's pixel
    coordinates in that frame. With `support` (default, the paper's setting)
    each group of queries sharing a query frame is tracked together with
    support points around it. Returns `tracks` [T, N, 2] (pixels of `frames`),
    `vis`, `conf`, `motion` [T, N] (probabilities), `visible` (vis >= 0.6) and
    `moving` (motion >= 0.5) [T, N].
    """
    num_frames, h0, w0 = frames.shape[:3]
    queries = np.asarray(queries, dtype=np.float64)
    if queries.ndim != 2 or queries.shape[1] != 3:
        raise ValueError(f"queries must be [N, 3] (t, x, y), got {queries.shape}")
    t = np.round(queries[:, 0]).astype(np.int64)
    if num_frames < 2 or t.min() < 0 or t.max() >= num_frames:
        raise ValueError(f"query frames must lie in [0, {num_frames}) for a video of >= 2 frames")
    mh, mw = MODEL_HW
    xy = to_model_xy(queries[:, 1:], (w0, h0), (mw, mh)).astype(np.float32)
    video = video_tensor(frames, device)
    res = track_queries(
        model,
        video,
        torch.from_numpy(t),
        torch.from_numpy(xy),
        support=support,
        bidirectional=bidirectional,
    )
    return _to_output(res, (w0, h0), {"queries": queries.astype(np.float32)})


@torch.inference_mode()
def track_grid(
    model: CoWTracker2,
    frames: np.ndarray,
    grid_step: int = 8,
    query_frame: int = 0,
    device: str | torch.device = "cuda",
    object_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Track a regular grid of points from `query_frame` of `frames`
    [T, H, W, 3] (uint8), forward and backward.

    The grid has one point at the centre of every `grid_step` x `grid_step`
    cell of the 384 x 640 model input; no support points are added (the grid
    is its own context). The head runs on interleaved subsets of the grid so
    that points x frames stays within POINT_FRAMES per call. Returns
    `queries_xy` [N, 2] and `tracks` [T, N, 2] (pixels of `frames`), `vis`,
    `conf`, `motion`, `visible` and `moving` [T, N].

    With `object_mask` (the objects in `query_frame`, see `foreground_mask`)
    the grid is fine on the objects and coarse on the background
    (`masked_grid_queries`; `grid_step` 4 gives the density of the videos on
    the project page). The object points are tracked in groups together with
    background points. The background points come first in the output, and
    `is_foreground` [N] marks the object points.
    """
    num_frames, h0, w0 = frames.shape[:3]
    if num_frames < 2:
        raise ValueError("need at least two frames")
    if not 0 <= query_frame < num_frames:
        raise ValueError(f"query_frame {query_frame} outside [0, {num_frames})")
    mh, mw = MODEL_HW
    groups, extra = None, {}
    if object_mask is None:
        q = grid_queries(mh, mw, grid_step)
    else:
        mask = foreground_mask(object_mask, (h0, w0))
        if not mask.any():
            raise ValueError("object_mask has no foreground pixels")
        background, objects = masked_grid_queries(mask, grid_step)
        q = to_model_xy(np.concatenate([background, objects]), (w0, h0), (mw, mh))
        if not len(q):
            raise ValueError("no grid point falls on the mask or the background; use a smaller grid_step")
        groups = _mask_groups(len(background), len(objects), device)
        extra["is_foreground"] = np.arange(len(q)) >= len(background)
    video = video_tensor(frames, device)
    queries = torch.as_tensor(q, dtype=torch.float32, device=device)[None]
    res: dict[str, np.ndarray] = {}
    for frame_ids in _directions(num_frames, query_frame, True):
        images = _images(model, video, frame_ids)
        pred = model.track_clip(images, queries, POINT_FRAMES, groups)
        for key, value in pred.items():
            value = value[0].cpu().numpy()
            if key not in res:
                res[key] = np.zeros((num_frames,) + value.shape[1:], np.float32)
            res[key][frame_ids] = value
    queries_xy = to_native_xy(q, (w0, h0), (mw, mh)).astype(np.float32)
    return _to_output(res, (w0, h0), {"queries_xy": queries_xy, **extra})


def _forward_len(model: CoWTracker2, num_frames: int) -> int:
    """Frames per forward of a clip: the window plus frame 0 and the memory
    frames when the clip runs in windows."""
    if 0 < model.window_len < num_frames:
        return model.window_len + 1 + model.window_memory
    return num_frames


def _to_output(
    res: dict, native_wh: tuple[int, int], extra: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    mh, mw = MODEL_HW
    res = {
        k: v.cpu().numpy() if isinstance(v, torch.Tensor) else v for k, v in res.items()
    }
    tracks = to_native_xy(res.pop("track").astype(np.float64), native_wh, (mw, mh))
    out = dict(extra)
    out["tracks"] = tracks.astype(np.float32)
    out.update({k: res[k].astype(np.float32) for k in ("vis", "conf", "motion")})
    out["visible"] = out["vis"] >= VIS_THRESHOLD
    out["moving"] = out["motion"] >= MOTION_THRESHOLD
    return out

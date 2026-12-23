# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Drawing point tracks on video frames.

`render_tracks` draws the style of the project page: small dots with a thin
dark border and fading trails. `paint_tracks` draws plain discs.
"""

from __future__ import annotations

import math

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

STATIC_COLOR = (255, 255, 255)
# Style of the project page: background / static points, moving points, and
# the border of the dots (with its opacity).
WHITE_RGB = (233, 237, 242)
ORANGE_RGB = (255, 90, 31)
EDGE_RGBA = (20 / 255, 16 / 255, 14 / 255, 230 / 255)


def track_colors(num_points: int, cmap: str = "gist_rainbow") -> np.ndarray:
    """[N, 3] uint8 colours, one per point, sampled along a matplotlib colormap
    in point order (a row-major grid goes from red at the top to magenta at the
    bottom with `gist_rainbow`)."""
    cmap_ = matplotlib.colormaps.get_cmap(cmap)
    colors = [cmap_(i / float(max(num_points, 1)))[:3] for i in range(num_points)]
    return (np.array(colors, dtype=np.float64).reshape(-1, 3) * 255).astype(np.uint8)


def motion_colors(colors: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Per-frame colours [T, N, 3]: a point keeps its colour in the frames
    where it is moving and is white where it is static (`moving` [T, N])."""
    out = np.broadcast_to(colors[None], moving.shape + (3,)).copy()
    out[~moving] = STATIC_COLOR
    return out


def motion_gradient_colors(motion: np.ndarray) -> np.ndarray:
    """Per-frame colours [T, N, 3] (uint8) from motion probabilities [T, N]:
    white while a point is static, orange while it moves, blended between."""
    p = np.clip(np.asarray(motion, dtype=np.float64), 0, 1)[..., None]
    return np.rint(np.array(WHITE_RGB) * (1 - p) + np.array(ORANGE_RGB) * p).astype(np.uint8)


def homepage_colors(
    num_points: int,
    is_foreground: np.ndarray | None = None,
    motion: np.ndarray | None = None,
    mode: str = "rainbow",
) -> np.ndarray:
    """Point colours of the project page (uint8).

    "rainbow": [N, 3], one rainbow over the object points (`is_foreground`
    [N]) and white background points; one rainbow over all points when
    `is_foreground` is None. "motion": [T, N, 3], `motion_gradient_colors` of
    `motion` [T, N]."""
    if mode == "motion":
        if motion is None:
            raise ValueError('mode "motion" needs the motion probabilities')
        return motion_gradient_colors(motion)
    if mode != "rainbow":
        raise ValueError(f'unknown mode {mode!r}, expected "rainbow" or "motion"')
    if is_foreground is None:
        return track_colors(num_points)
    is_foreground = np.asarray(is_foreground, dtype=bool)
    colors = np.tile(np.array(WHITE_RGB, dtype=np.uint8), (num_points, 1))
    colors[is_foreground] = track_colors(int(is_foreground.sum()))
    return colors


def background_points(out: dict[str, np.ndarray]) -> np.ndarray:
    """[N] bool: the background points in the output of `track_grid` or
    `track_points`, i.e. the points outside the object mask or, without a mask,
    the points that are static in most frames."""
    if "is_foreground" in out:
        return ~out["is_foreground"]
    return out["moving"].mean(0) < 0.5


def _radius(spacing: int) -> int:
    if spacing <= 2:
        return 1
    if spacing <= 4:
        return 2
    if spacing <= 8:
        return 4
    return 6


def _disc_weights(dx: torch.Tensor, dy: torch.Tensor, spacing: int) -> torch.Tensor:
    """Opacity of a disc at pixels whose centres are (dx, dy) away from the
    centre of the disc. The edge of the disc is one pixel wide, so the drawn
    disc follows the sub-pixel position of its point."""
    r = _radius(spacing)
    if r == 1:  # a one-pixel dot, shared between the four nearest pixels
        return (1 - dx.abs()).clamp(min=0) * (1 - dy.abs()).clamp(min=0)
    sharpness = 0.15 + 0.05 * math.log2(spacing)
    radius = math.sqrt(r**2 / 2 + r * sharpness)
    return (radius + 0.5 - torch.hypot(dx, dy)).clamp(0, 1)


def paint_tracks(
    frames: np.ndarray,
    tracks: np.ndarray,
    visible: np.ndarray,
    colors: np.ndarray | None = None,
    spacing: int = 8,
    background: float = 0.5,
    device: str | None = None,
) -> np.ndarray:
    """Draw the visible points of `tracks` [T, N, 2] (pixels) on `frames`
    [T, H, W, 3] (uint8) as soft discs, centred at their sub-pixel positions
    ((0, 0) is the centre of the top-left pixel).

    `colors` is [N, 3] or per frame [T, N, 3] (uint8; default: `track_colors`).
    `spacing` (the grid step, in pixels) sets the disc size; `background`
    scales the frames (0 draws on black). Returns [T, H, W, 3] uint8."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    num_frames, num_points = tracks.shape[:2]
    canvas = torch.from_numpy(frames).float().permute(0, 3, 1, 2).to(device) * background
    _, C, H, W = canvas.shape
    if colors is None:
        colors = track_colors(num_points)
    colors_t = torch.as_tensor(np.asarray(colors), dtype=torch.float32, device=device)
    if colors_t.dim() == 2:
        colors_t = colors_t[None].expand(num_frames, -1, -1)
    tracks_t = torch.as_tensor(tracks, dtype=torch.float32, device=device)
    visible_t = torch.as_tensor(visible, device=device).bool() & torch.isfinite(tracks_t).all(-1)

    # Offsets from the pixel at floor(x), floor(y) that cover a disc centred
    # anywhere between that pixel and the next one.
    r = _radius(spacing)
    off = torch.arange(-r, r + 2, device=device)
    off_y, off_x = torch.meshgrid(off, off, indexing="ij")

    for t in range(num_frames):
        mask = visible_t[t]
        if not mask.any():
            continue
        x, y = tracks_t[t, mask][:, :, None, None].unbind(1)
        gx, gy = x.floor().long() + off_x, y.floor().long() + off_y
        inside = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
        weights = _disc_weights(gx - x, gy - y, spacing)[inside]
        col = colors_t[t, mask].T[:, :, None, None].expand(-1, -1, *off_x.shape)[:, inside]
        flat = (gy[inside] * W + gx[inside]).long()
        accum = torch.zeros(C, H * W, device=device)
        weight = torch.zeros(1, H * W, device=device)
        accum.scatter_add_(1, flat[None].expand(C, -1), col * weights)
        weight.scatter_add_(1, flat[None], weights[None])
        alpha = weight.clamp(0, 1).view(1, H, W)
        accum = accum.view(C, H, W) / (weight.view(1, H, W) + 1e-6)
        canvas[t] = canvas[t] * (1 - alpha) + accum * alpha
    return canvas.clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()


def _line_fragments(
    p0: torch.Tensor, p1: torch.Tensor, width: float, height_px: int, width_px: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The pixels under round-capped lines p0 -> p1 [M, 2] (pixels): for every
    touched pixel, line by line, the index of the line, the index of the pixel
    (row-major) and the share of the pixel that the line covers."""
    reach = width / 2 + 0.5
    # Walk along the longer axis (u) of each line, one pixel at a time, and
    # look at the few pixels next to the line on the other axis (v).
    steep = ((p1 - p0)[:, 1].abs() > (p1 - p0)[:, 0].abs())[:, None]
    a, b = torch.where(steep, p0.flip(1), p0), torch.where(steep, p1.flip(1), p1)
    size = torch.where(steep[:, 0], height_px, width_px)
    first = (torch.minimum(a[:, 0], b[:, 0]) - reach).ceil().clamp(min=0)
    last = torch.minimum((torch.maximum(a[:, 0], b[:, 0]) + reach).floor(), size - 1)
    count = (last - first + 1).clamp(min=0).long()
    line = torch.repeat_interleave(torch.arange(len(a), device=a.device), count)
    step = torch.arange(len(line), device=a.device) - (count.cumsum(0) - count)[line]
    u = (first[line] + step)[:, None]
    a, d, steep = a[line], (b - a)[line], steep[line]
    along = ((u - a[:, :1]) / torch.where(d[:, :1] == 0, 1, d[:, :1])).clamp(0, 1)
    rows = math.floor(reach * math.sqrt(2) + 0.5)
    v = (a[:, 1:] + along * d[:, 1:]).round() + torch.arange(-rows, rows + 1, device=a.device)
    # Distance from the centre of each pixel to the line.
    du, dv = u - a[:, :1], v - a[:, 1:]
    along = (du * d[:, :1] + dv * d[:, 1:]) / (d**2).sum(1, keepdim=True).clamp(min=1e-12)
    along = along.clamp(0, 1)
    dist = torch.hypot(du - along * d[:, :1], dv - along * d[:, 1:])
    cover = (reach - dist).clamp(0, 1) - (0.5 - width / 2 - dist).clamp(0, 1)
    u = u.expand_as(v)
    x, y = torch.where(steep, v, u).long(), torch.where(steep, u, v).long()
    touched = (cover > 0) & (x >= 0) & (x < width_px) & (y >= 0) & (y < height_px)
    line = line[:, None].expand_as(v)
    return line[touched], (y * width_px + x)[touched], cover[touched]


def _dot_fragments(
    xy: torch.Tensor, radius: float, border: float, height_px: int, width_px: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The pixels under dots at `xy` [M, 2] (pixels): index of the dot, index
    of the pixel, and the shares of the pixel covered by the disc and by its
    border (`border` wide, centred on the circle)."""
    reach = math.ceil(radius + border / 2 + 0.5)
    off = torch.arange(-reach, reach + 2, device=xy.device)
    x, y = xy[:, :, None, None].unbind(1)
    gx, gy = x.floor().long() + off, y.floor().long() + off[:, None]
    gx, gy = torch.broadcast_tensors(gx, gy)
    dist = torch.hypot(gx - x, gy - y)
    disc = (radius + 0.5 - dist).clamp(0, 1)
    ring = (radius + border / 2 + 0.5 - dist).clamp(0, 1)
    ring = ring - (radius - border / 2 + 0.5 - dist).clamp(0, 1)
    touched = (disc + ring > 0) & (gx >= 0) & (gx < width_px) & (gy >= 0) & (gy < height_px)
    dot = torch.arange(len(xy), device=xy.device)[:, None, None].expand_as(dist)
    return dot[touched], (gy * width_px + gx)[touched], disc[touched], ring[touched]


def _blend(
    canvas: torch.Tensor, pixel: torch.Tensor, color: torch.Tensor, alpha: torch.Tensor
) -> torch.Tensor:
    """Draw fragments over `canvas` [P, 3], one after the other in the given
    order. `color` [F, 3] is already multiplied by the opacity `alpha` [F]."""
    pixel, order = torch.sort(pixel, stable=True)
    color, alpha = color[order], alpha[order]
    # What a fragment lets through, as logarithms: the sum over the fragments
    # drawn later on the same pixel gives how much of it stays visible.
    through = torch.log1p(-alpha.double().clamp(max=1 - 1e-6))
    total = through.cumsum(0)
    top = torch.searchsorted(pixel, pixel, right=True) - 1
    color = color * (total[top] - total).exp().float()[:, None]
    behind = torch.zeros(len(canvas), dtype=torch.float64, device=canvas.device)
    behind.index_add_(0, pixel, through)
    return (canvas * behind.exp().float()[:, None]).index_add_(0, pixel, color)


@torch.inference_mode()
def render_tracks(
    frames: np.ndarray,
    tracks: np.ndarray,
    visible: np.ndarray,
    colors: np.ndarray | None = None,
    trail_length: int = 12,
    background: float = 0.85,
    dot_size: float = 2.6,
    dot_edge: float = 0.5,
    trail_width: float = 0.7,
    trail_alpha: float = 0.85,
    bg_mask: np.ndarray | None = None,
    compensate_camera: bool = False,
    ref_width: float = 854.0,
    device: str | None = None,
) -> np.ndarray:
    """Draw `tracks` [T, N, 2] (pixels) on `frames` [T, H, W, 3] (uint8) in the
    style of the project page: every visible point as a small dot with a dark
    border, and its path over the last `trail_length` frames as a line that
    fades with age. Trails are drawn over the dots, and later points over
    earlier ones.

    `colors` is [N, 3] or per frame [T, N, 3] (uint8; default:
    `homepage_colors`). `background` scales the frames (0 draws on black).
    `dot_size` (diameter), `dot_edge` and `trail_width` are in pixels of a
    frame `ref_width` pixels wide and scale with the frame. A trail is drawn
    only where its point is visible, and only while it is visible now;
    `trail_length` 0 draws no trails.

    With `compensate_camera`, trails show the motion relative to the
    background: earlier positions are shifted by the mean displacement of the
    background points (`bg_mask` [N], bool) since then, measured from frame to
    frame on the points visible in both. Without background points the trails
    are drawn as they are. Returns [T, H, W, 3] uint8."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    num_frames, height, width = frames.shape[:3]
    if colors is None:
        colors = homepage_colors(tracks.shape[1])
    colors_t = torch.as_tensor(np.asarray(colors), dtype=torch.float32, device=device)
    if colors_t.dim() == 2:
        colors_t = colors_t[None].expand(num_frames, -1, -1)
    xy = torch.as_tensor(tracks, dtype=torch.float32, device=device)
    vis = torch.as_tensor(visible, device=device).bool() & torch.isfinite(xy).all(-1)
    camera = xy.new_zeros(num_frames, 2)
    if compensate_camera and bg_mask is not None and np.any(bg_mask):
        static = torch.as_tensor(np.asarray(bg_mask, dtype=bool), device=device)
        seen = vis[1:, static] & vis[:-1, static]
        step = (xy[1:, static] - xy[:-1, static]).masked_fill(~seen[..., None], 0)
        camera[1:] = (step.sum(1) / seen.sum(1, keepdim=True).clamp(min=1)).cumsum(0)
    unit = width / ref_width
    border_rgb = 255 * torch.tensor(EDGE_RGBA[:3], device=device)

    out = np.empty((num_frames, height, width, 3), np.uint8)
    for t in range(num_frames):
        canvas = torch.from_numpy(frames[t]).to(device).float().mul(background).floor()
        # The dots of all points visible now.
        point = vis[t].nonzero()[:, 0]
        dot, pixel, disc, ring = _dot_fragments(
            xy[t, point], dot_size * unit / 2, dot_edge * unit, height, width
        )
        ring = ring * EDGE_RGBA[3]
        fill = disc * (1 - ring)  # the border is drawn over the disc
        color = colors_t[t, point[dot]] * fill[:, None] + border_rgb * ring[:, None]
        pixels, premultiplied, alphas = [pixel], [color], [fill + ring]
        # The trails, over the dots: segments k-1 -> k for k = first..t.
        first = max(1, t - trail_length + 1)
        if first <= t and trail_length > 0:
            drawn = vis[first - 1 : t] & vis[first : t + 1] & vis[t]
            age, point = drawn.nonzero(as_tuple=True)
            k = age + first
            line, pixel, cover = _line_fragments(
                xy[k - 1, point] - camera[k - 1] + camera[t],
                xy[k, point] - camera[k] + camera[t],
                trail_width * unit, height, width,
            )
            k, point = k[line], point[line]
            alpha = cover * trail_alpha * (1 - (t - k) / trail_length)
            pixels.append(pixel)
            premultiplied.append(colors_t[k, point] * alpha[:, None])
            alphas.append(alpha)
        canvas = _blend(
            canvas.view(-1, 3), torch.cat(pixels), torch.cat(premultiplied), torch.cat(alphas)
        )
        out[t] = canvas.view(height, width, 3).round().clamp(0, 255).byte().cpu().numpy()
    return out

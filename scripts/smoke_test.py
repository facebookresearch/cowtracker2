# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Check an installation end to end on one GPU: load the model, track a grid
(with and without an object mask) and a few query points on an example video,
check the outputs, and write a rendered video.

    python scripts/smoke_test.py

The weights are downloaded from Hugging Face (facebook/cowtracker2); pass
--checkpoint /path/to/cowtracker2.safetensors to use a local copy.
"""

import argparse
import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cowtracker2 import CoWTracker2, track_grid, track_points  # noqa: E402
from cowtracker2.utils.video_io import read_video, write_video  # noqa: E402
from cowtracker2.utils.visualization import (  # noqa: E402
    background_points, homepage_colors, motion_colors, paint_tracks, render_tracks, track_colors,
)


def check(name: str, ok: bool) -> None:
    print(f"[{'ok' if ok else 'FAIL'}] {name}")
    if not ok:
        sys.exit(1)


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None,
                        help="local weights (default: download from Hugging Face, facebook/cowtracker2)")
    parser.add_argument("--video", default=os.path.join(root, "examples", "videos", "dog.mp4"))
    parser.add_argument("--frames", type=int, default=24)
    args = parser.parse_args()
    check("CUDA available", torch.cuda.is_available())

    t0 = time.time()
    model = CoWTracker2.from_pretrained(args.checkpoint)
    print(f"model loaded in {time.time() - t0:.1f} s")
    frames, fps = read_video(args.video, args.frames)
    T, H, W = frames.shape[:3]

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    grid = track_grid(model, frames, grid_step=16, query_frame=T // 2)
    print(f"grid: {grid['tracks'].shape[1]} points x {T} frames in {time.time() - t0:.1f} s, "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    n = grid["tracks"].shape[1]
    check("grid shapes", grid["tracks"].shape == (T, n, 2) and grid["vis"].shape == (T, n))
    check("grid finite", all(np.isfinite(grid[k]).all() for k in ("tracks", "vis", "conf", "motion")))
    q = grid["queries_xy"]
    check("grid query frame pinned", np.abs(grid["tracks"][T // 2] - q).max() < 1e-3)
    check("probabilities in [0, 1]", all(((grid[k] >= 0) & (grid[k] <= 1)).all() for k in ("vis", "conf", "motion")))

    queries = np.array([[0, W * 0.5, H * 0.5], [T - 1, W * 0.25, H * 0.75], [T // 2, W * 0.75, H * 0.25]])
    pts = track_points(model, frames, queries)
    check("points shapes", pts["tracks"].shape == (T, 3, 2))
    check("points finite", np.isfinite(pts["tracks"]).all())
    err = np.abs(pts["tracks"][queries[:, 0].astype(int), np.arange(3)] - queries[:, 1:]).max()
    check("points pinned at their query frames", err < 1e-3)

    mask = np.zeros((H, W), bool)
    mask[H // 4 : 3 * H // 4, W // 4 : 3 * W // 4] = True
    masked = track_grid(model, frames, grid_step=8, object_mask=mask)
    fg, q = masked["is_foreground"], masked["queries_xy"]
    inside = mask[q[:, 1].round().astype(int), q[:, 0].round().astype(int)]
    check("mask separates object and background points", fg.any() and not fg.all() and (inside == fg).all())
    check("mask finite and pinned", np.isfinite(masked["tracks"]).all() and np.abs(masked["tracks"][0] - q).max() < 1e-3)
    drawn = render_tracks(frames, masked["tracks"], masked["visible"], homepage_colors(len(fg), fg),
                          bg_mask=background_points(masked), compensate_camera=True)
    check("tracks drawn", drawn.shape == frames.shape and (drawn != (frames * 0.85).astype(np.uint8)).any())

    colors = motion_colors(track_colors(n), grid["moving"])
    painted = paint_tracks(frames, grid["tracks"], grid["visible"], colors, spacing=16)
    out = os.path.join(tempfile.gettempdir(), "cowtracker2_smoke.mp4")
    write_video(painted, out, fps)
    check("video written", os.path.getsize(out) > 0)
    print(f"all checks passed; rendered video: {out}")


if __name__ == "__main__":
    main()

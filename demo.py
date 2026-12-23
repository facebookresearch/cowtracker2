# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Track points through a video with CoWTracker2 and render the result.

Examples:
    # a grid of points from frame 0
    python demo.py --video examples/videos/dog.mp4

    # a fine grid on the objects of a mask, a coarse grid on the background
    python demo.py --video examples/videos/dog.mp4 --mask examples/masks/dog.png --compensate_camera

    # a grid from frame 20, points coloured by their motion state
    python demo.py --video examples/videos/dog.mp4 --query_frame 20 --color motion

    # your own query points: a text file with one "t x y" per line
    python demo.py --video examples/videos/dog.mp4 --queries queries.txt
"""

import argparse
import os

import numpy as np
from PIL import Image

from cowtracker2 import CoWTracker2, track_grid, track_points
from cowtracker2.utils.video_io import read_video, write_video
from cowtracker2.utils.visualization import background_points, homepage_colors, render_tracks


def main() -> None:
    parser = argparse.ArgumentParser(description="CoWTracker2 demo")
    parser.add_argument("--video", required=True, help="input video")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="model weights: a local .safetensors / .pth file or a directory holding "
        "cowtracker2.safetensors (default: download from Hugging Face, facebook/cowtracker2)",
    )
    parser.add_argument("--output", default=None, help="output mp4 (default: <video>_tracked.mp4)")
    parser.add_argument("--queries", default=None, help='text file of query points, one "t x y" per line')
    parser.add_argument("--mask", default=None,
                        help="image of the objects in the query frame (non-zero = object): the grid is fine on "
                        "the objects and coarse on the background")
    parser.add_argument("--grid_step", type=int, default=None,
                        help="grid spacing in pixels of the 384x640 model input (default: 4 with --mask, else 8)")
    parser.add_argument("--query_frame", type=int, default=0, help="frame of the grid")
    parser.add_argument("--max_frames", type=int, default=300, help="track at most this many frames")
    parser.add_argument("--color", choices=["rainbow", "motion"], default="rainbow",
                        help="rainbow: one colour per point (with --mask: the background is white); "
                        "motion: white while static, orange while moving")
    parser.add_argument("--trail", type=int, default=12, help="length of the trails in frames (0: dots only)")
    parser.add_argument("--compensate_camera", action="store_true",
                        help="draw the trails relative to the background, i.e. the points outside --mask or, "
                        "without a mask, the points that are static in most frames")
    parser.add_argument("--no_background", action="store_true", help="draw the tracks on black")
    parser.add_argument("--save_npz", action="store_true", help="also save the predictions as <output>.npz")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    output = args.output or f"{os.path.splitext(os.path.basename(args.video))[0]}_tracked.mp4"
    frames, fps = read_video(args.video, args.max_frames)
    print(f"video: {frames.shape[0]} frames of {frames.shape[2]}x{frames.shape[1]} at {fps:.1f} fps")

    model = CoWTracker2.from_pretrained(args.checkpoint, device=args.device)
    if args.queries:
        queries = np.loadtxt(args.queries, ndmin=2)
        out = track_points(model, frames, queries, device=args.device)
        size = 3.0  # a few points are drawn larger than the dots of a grid
    else:
        mask = np.asarray(Image.open(args.mask).convert("RGB")) if args.mask else None
        step = args.grid_step or (8 if mask is None else 4)
        out = track_grid(model, frames, step, args.query_frame, device=args.device, object_mask=mask)
        size = 1.0
    num_frames, num_points = out["tracks"].shape[:2]
    print(f"tracked {num_points} points over {num_frames} frames")

    colors = homepage_colors(num_points, out.get("is_foreground"), out["motion"], args.color)
    painted = render_tracks(
        frames,
        out["tracks"],
        out["visible"],
        colors,
        trail_length=args.trail,
        background=0.0 if args.no_background else 0.85,
        dot_size=2.6 * size,
        dot_edge=0.5 * size,
        trail_width=0.7 * size,
        bg_mask=background_points(out),
        compensate_camera=args.compensate_camera,
        device=args.device,
    )
    write_video(painted, output, fps)
    print(f"saved {output}")
    if args.save_npz:
        np.savez_compressed(os.path.splitext(output)[0] + ".npz", **out)
        print(f"saved {os.path.splitext(output)[0]}.npz")


if __name__ == "__main__":
    main()

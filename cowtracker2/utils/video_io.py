# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reading and writing videos."""

from __future__ import annotations

import shutil
import subprocess

import cv2
import numpy as np


def read_video(path: str, max_frames: int | None = None) -> tuple[np.ndarray, float]:
    """Decode a video -> ([T, H, W, 3] uint8 RGB, frames per second)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while max_frames is None or len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise IOError(f"no frames decoded from {path}")
    return np.stack(frames), float(fps)


def write_video(frames: np.ndarray, path: str, fps: float, crf: int = 20) -> None:
    """Encode [T, H, W, 3] uint8 RGB frames as an H.264 / yuv420p mp4 with
    ffmpeg (odd sizes are cropped by one pixel, as yuv420p needs even sizes).
    The colours are BT.709 in limited range and tagged as such, so that every
    player decodes them the same way."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH; it is needed to write videos")
    T, H, W, _ = frames.shape
    H2, W2 = H // 2 * 2, W // 2 * 2
    frames = np.ascontiguousarray(frames[:, :H2, :W2])
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W2}x{H2}", "-r", f"{fps}",
        "-i", "-",
        "-vf", "scale=out_range=tv:out_color_matrix=bt709,format=yuv420p,"
        "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709",
        "-c:v", "libx264", "-crf", str(crf),
        "-color_range", "tv", "-colorspace", "bt709",
        "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart", path,
    ]  # fmt: skip
    subprocess.run(cmd, input=frames.tobytes(), check=True)

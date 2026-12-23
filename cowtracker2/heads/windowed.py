# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Windowed inference for videos longer than one forward pass.

Windows of `window_len` frames start every `stride` frames. Every window after
the first is one forward over [frame 0, memory frames, window frames]: frame 0
is the query frame (the template and the backbone's reference frame), and the
memory frames are the two frames before the window plus up to five frames
spread over the history in between. Only the window frames' outputs are kept,
and a later window writes only the frames the earlier ones did not cover. A
video that fits in one window is a single plain forward.
"""

from collections.abc import Callable, Hashable, Sequence

def compute_windows(
    total_frames: int, window_len: int, stride: int
) -> list[tuple[int, int]]:
    """(start, end) of every window; the last one ends at `total_frames`."""
    if total_frames <= window_len:
        return [(0, total_frames)]
    windows, start = [], 0
    while True:
        end = min(start + window_len, total_frames)
        windows.append((start, end))
        if end == total_frames:
            return windows
        start += stride


def select_memory_frames(
    window_idx: int, window_start: int, num_memory_frames: int
) -> list[int]:
    """Memory frames of a window: frame 0, the two frames before the window,
    and five frames spread over the history in between; sorted."""
    if window_idx == 0:
        return []
    memory = [0]
    for offset in (2, 1):
        idx = window_start - offset
        if idx > 0 and idx not in memory:
            memory.append(idx)
    if window_start > 10:
        mid_start, mid_end = 5, window_start - 3
        step = (mid_end - mid_start) / 6
        for i in range(5):
            idx = int(mid_start + (i + 1) * step)
            if idx not in memory:
                memory.append(idx)
    if len(memory) > num_memory_frames:
        memory = sorted(memory)[-num_memory_frames:]
    return sorted(memory)


def window_frames(
    window_idx: int, start: int, end: int, num_memory_frames: int
) -> list[int]:
    """Frame indices of one window's forward: frame 0, memory, window."""
    if window_idx == 0:
        return list(range(start, end))
    memory = select_memory_frames(window_idx, start, num_memory_frames)
    return [0, *(m for m in memory if m != 0), *range(start, end)]


def windowed_forward(
    run: Callable[[list[int]], dict],
    total_frames: int,
    window_len: int,
    stride: int,
    num_memory_frames: int,
    keys: Sequence[Hashable],
) -> dict:
    """`run(frames)` predicts over the given frame indices (frame 0 first),
    returning `keys` tensors shaped [B, len(frames), ...]. Returns those
    keys over all `total_frames` frames."""
    if not 0 < stride <= window_len:
        raise ValueError(f"need 0 < stride <= window_len, got {stride}, {window_len}")
    out: dict = {}
    for w, (start, end) in enumerate(compute_windows(total_frames, window_len, stride)):
        frames = window_frames(w, start, end, num_memory_frames)
        pred = run(frames)
        lead = len(frames) - (end - start)
        skip = min(window_len - stride, end - start) if w > 0 else 0
        for key in keys:
            value = pred[key]
            if key not in out:
                out[key] = value.new_zeros(
                    value.shape[0], total_frames, *value.shape[2:]
                )
            out[key][:, start + skip : end] = value[:, lead + skip :]
        del pred
    return out

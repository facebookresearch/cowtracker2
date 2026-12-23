# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Evaluate CoWTracker2 on TAP-Vid (query mode "first").

Protocol of the paper (Table 1):
- frames resized to 384 x 640 (bilinear); TAP-Vid's normalized coordinates
  scaled by W (DAVIS) or W - 1 (RGB-Stacking, Kinetics), points and frames
  selected as in the AllTracker evaluation, and fed to the model as
  pixel-centre coordinates;
- every query is tracked forward from its first visible frame, together with
  the support points of its query-frame group (grid nodes within 28 px,
  spacing 4.5 px), in a single head call; bf16 autocast;
- a point is predicted occluded when its visibility is below 0.6;
- AJ, delta_avg and OA per video (distances in the 256 x 256 convention),
  averaged over videos.

Usage:
    python scripts/evaluate_tapvid.py --dataset davis \
        --data_root /path/to/tapvid_davis

The weights are downloaded from Hugging Face (facebook/cowtracker2); pass
--checkpoint /path/to/cowtracker2.safetensors to use a local copy.

Several GPUs: run one process per GPU with --rank r --world w and the same
--out directory, then `--merge` to average all videos.
"""

import argparse
import glob
import io
import json
import os
import pickle
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cowtracker2 import CoWTracker2, MODEL_HW, track_queries  # noqa: E402
from cowtracker2.predictor import VIS_THRESHOLD  # noqa: E402

# dataset -> (pickle pattern in --data_root, coordinate scale offset, only_first)
DATASETS = {
    "davis": ("tapvid_davis.pkl", 0, False),
    "rgb_stacking": ("tapvid_rgb_stacking.pkl", 1, False),
    "kinetics": ("*.pkl", 1, True),
}


def load_videos(dataset: str, data_root: str) -> list[dict]:
    pattern = DATASETS[dataset][0]
    videos = []
    for path in sorted(glob.glob(os.path.join(data_root, pattern))):
        with open(path, "rb") as f:
            data = pickle.load(f)
        videos += list(data.values()) if isinstance(data, dict) else list(data)
    if not videos:
        raise FileNotFoundError(f"no {pattern} in {data_root}")
    return videos


def _replace_invalid_with_nearest(xys: np.ndarray, valids: np.ndarray) -> np.ndarray:
    invalid_idx = np.where(valids == 0)[0]
    valid_idx = np.where(valids == 1)[0]
    for idx in invalid_idx:
        xys[idx] = xys[valid_idx[np.argmin(np.abs(valid_idx - idx))]]
    return xys


def standardize(rgbs, trajs, visibs, valids, only_first: bool, max_frames: int = 600):
    """Point and frame selection of the AllTracker TAP-Vid evaluation: keep
    the tracks visible in more than one frame and fill their invalid positions;
    with `only_first` (Kinetics), start the video at the frame that keeps the
    most tracks visible in its first frame and keep only those tracks."""
    trajs = trajs.astype(np.float32)
    visibs = visibs.astype(np.float32)
    valids = valids.astype(np.float32)
    ok = np.sum(valids * visibs, axis=0) > 1
    trajs, visibs, valids = trajs[:, ok], visibs[:, ok], valids[:, ok]
    for n in range(trajs.shape[1]):
        trajs[:, n] = _replace_invalid_with_nearest(trajs[:, n], valids[:, n])
    num = min(len(rgbs), max_frames)
    if only_first:
        best_count, best_ind = 0, 0
        for si in range(0, len(rgbs) - 64):
            vis_ = visibs[si : min(si + num, len(rgbs) + 1)]
            val_ = valids[si : min(si + num, len(rgbs) + 1)]
            all_ok = ((vis_[0] * val_[0]) > 0) & (np.sum(vis_ * val_, axis=0) > 1)
            if np.sum(all_ok) > best_count:
                best_count, best_ind = np.sum(all_ok), si
        si = best_ind
        rgbs = rgbs[si : si + num]
        trajs, visibs, valids = trajs[si : si + num], visibs[si : si + num], valids[si : si + num]
        ok0 = visibs[0] > 0
        trajs, visibs, valids = trajs[:, ok0], visibs[:, ok0], valids[:, ok0]
    ok = np.sum(visibs * valids, axis=0) > 1
    return rgbs, trajs[:, ok], visibs[:, ok]


def prepare_video(dat: dict, offset: int, only_first: bool, hw: tuple[int, int] = MODEL_HW):
    """TAP-Vid entry -> (video [T, 3, H, W] float 0-255, trajs [T, N, 2] in
    pixels of the resized video, visibility [T, N])."""
    frames = dat["video"]
    if isinstance(frames[0], bytes):
        frames = [np.array(Image.open(io.BytesIO(f))) for f in frames]
    trajs = dat["points"].transpose(1, 0, 2)
    visibs = (1 - dat["occluded"]).transpose(1, 0)
    frames, trajs, visibs = standardize(frames, trajs, visibs, visibs.copy(), only_first)
    h, w = hw
    frames = [cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) for f in frames]
    trajs[:, :, 0] *= w - offset
    trajs[:, :, 1] *= h - offset
    video = torch.from_numpy(np.stack(frames, 0)).permute(0, 3, 1, 2).contiguous().float()
    return video, torch.from_numpy(trajs).float(), torch.from_numpy(visibs).float()


def compute_tapvid_metrics(
    query_points: np.ndarray,
    gt_occluded: np.ndarray,
    gt_tracks: np.ndarray,
    pred_occluded: np.ndarray,
    pred_tracks: np.ndarray,
    crop_size: tuple[int, int],
) -> dict[str, np.ndarray]:
    """TAP-Vid metrics in query mode "first" (adapted from the TAP-Vid
    reference implementation, google-deepmind/tapnet, Apache-2.0).

    query_points [b, n, 3] (t, y, x); occlusions [b, n, t]; tracks
    [b, n, t, 2] (x, y) in pixels of a `crop_size` image, rescaled to the
    256 x 256 convention."""
    metrics = {}
    eye = np.eye(gt_tracks.shape[2], dtype=np.int32)
    query_frame_to_eval_frames = np.cumsum(eye, axis=1) - eye
    query_frame = np.round(query_points[..., 0]).astype(np.int32)
    evaluation_points = query_frame_to_eval_frames[query_frame] > 0
    metrics["occlusion_accuracy"] = np.sum(
        np.equal(pred_occluded, gt_occluded) & evaluation_points, axis=(1, 2)
    ) / np.sum(evaluation_points)
    visible = np.logical_not(gt_occluded)
    pred_visible = np.logical_not(pred_occluded)
    sc_pt = np.array(
        [(crop_size[1] - 1) / 255.0, (crop_size[0] - 1) / 255.0]
    ).reshape([1, 1, 1, 2])
    all_frac_within, all_jaccard = [], []
    for thresh in [1, 2, 4, 8, 16]:
        within_dist = np.sum(
            np.square(pred_tracks / sc_pt - gt_tracks / sc_pt), axis=-1
        ) < np.square(thresh)
        is_correct = np.logical_and(within_dist, visible)
        count_correct = np.sum(is_correct & evaluation_points, axis=(1, 2))
        count_visible = np.sum(visible & evaluation_points, axis=(1, 2))
        all_frac_within.append(count_correct / count_visible)
        true_positives = np.sum(is_correct & pred_visible & evaluation_points, axis=(1, 2))
        gt_positives = np.sum(visible & evaluation_points, axis=(1, 2))
        false_positives = (~visible) & pred_visible
        false_positives = false_positives | ((~within_dist) & pred_visible)
        false_positives = np.sum(false_positives & evaluation_points, axis=(1, 2))
        all_jaccard.append(true_positives / (gt_positives + false_positives))
    metrics["average_jaccard"] = np.mean(np.stack(all_jaccard, axis=1), axis=1)
    metrics["average_pts_within_thresh"] = np.mean(np.stack(all_frac_within, axis=1), axis=1)
    return metrics


def evaluate_video(model: CoWTracker2, video, trajs, visibs, offset: int) -> dict[str, float]:
    h, w = MODEL_HW
    # TAP-Vid coordinates -> pixel centres of the model input, and back.
    scale = torch.tensor([w / (w - offset), h / (h - offset)], dtype=torch.float32)
    shift = torch.full((2,), -0.5)
    trajs_in = trajs * scale + shift
    vis_g = visibs.cuda()
    _, first = torch.max(vis_g[None], dim=1)
    first = first[0]
    n = trajs.shape[1]
    query_xy = trajs_in.cuda()[first, torch.arange(n, device="cuda")]
    res = track_queries(
        model, video.cuda(), first, query_xy, support=True, bidirectional=False,
        max_point_frames=None,
    )
    track = torch.nan_to_num(res["track"], nan=0.0)
    track = (track - shift.cuda()) / scale.cuda()
    query_points = torch.stack([first.float(), query_xy[:, 1], query_xy[:, 0]], -1)[None]
    m = compute_tapvid_metrics(
        query_points=query_points.cpu().numpy(),
        gt_occluded=(vis_g < 0.5).T[None].cpu().numpy(),
        gt_tracks=trajs.transpose(0, 1)[None].numpy(),
        pred_occluded=(res["vis"] < VIS_THRESHOLD).T[None].cpu().numpy(),
        pred_tracks=track.transpose(0, 1)[None].cpu().numpy(),
        crop_size=MODEL_HW,
    )
    return {
        "AJ": 100 * float(m["average_jaccard"][0]),
        "delta_avg": 100 * float(m["average_pts_within_thresh"][0]),
        "OA": 100 * float(m["occlusion_accuracy"][0]),
    }


def summarize(rows: list[dict]) -> dict[str, float]:
    return {k: float(np.mean([r[k] for r in rows])) for k in ("AJ", "delta_avg", "OA")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--checkpoint", default=None,
                        help="local weights (default: download from Hugging Face, facebook/cowtracker2)")
    parser.add_argument("--out", default="", help="directory for per-video results")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--merge", action="store_true", help="average the per-video results in --out")
    args = parser.parse_args()

    if args.merge:
        rows = []
        for path in sorted(glob.glob(os.path.join(args.out, f"{args.dataset}.r*.jsonl"))):
            rows += [json.loads(line) for line in open(path)]
        print(json.dumps({"dataset": args.dataset, "videos": len(rows), **summarize(rows)}))
        return

    model = CoWTracker2.from_pretrained(args.checkpoint)
    _, offset, only_first = DATASETS[args.dataset]
    videos = load_videos(args.dataset, args.data_root)
    log = None
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        log = open(os.path.join(args.out, f"{args.dataset}.r{args.rank}of{args.world}.jsonl"), "w")
    rows = []
    for i in range(args.rank, len(videos), args.world):
        t0 = time.time()
        video, trajs, visibs = prepare_video(videos[i], offset, only_first)
        row = {"video": i, **evaluate_video(model, video, trajs, visibs, offset)}
        rows.append(row)
        if log:
            log.write(json.dumps(row) + "\n")
            log.flush()
        print(f"video {i}: AJ {row['AJ']:.2f} delta {row['delta_avg']:.2f} "
              f"OA {row['OA']:.2f} ({time.time() - t0:.1f} s)", flush=True)
    print(json.dumps({"dataset": args.dataset, "videos": len(rows), **summarize(rows)}))


if __name__ == "__main__":
    main()

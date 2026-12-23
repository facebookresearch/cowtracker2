<div align="center">

<h1>CoWTracker2: Motion-Aware Sparse Point Tracking by Warping</h1>

**Zihang Lai**<sup>1,2</sup> &nbsp; **Tom Monnier**<sup>2</sup> &nbsp; **Andrea Vedaldi**<sup>1,2</sup>

<sup>1</sup>Visual Geometry Group, University of Oxford &nbsp;&nbsp; <sup>2</sup>Meta

[![arXiv](https://img.shields.io/badge/arXiv-2612.37752-b31b1b.svg)](https://arxiv.org/abs/2612.37752)
[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://facebookresearch.github.io/cowtracker2/)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow)](https://huggingface.co/facebook/cowtracker2)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-blue)](https://huggingface.co/spaces/facebook/cowtracker2)

*Track any point at its exact position — and know whether it moves in 3D.*

<img src="assets/banner.jpg" width="100%" alt="CoWTracker2">

</div>

CoWTracker2 builds on [CoWTracker](https://github.com/facebookresearch/cowtracker) ([paper](https://arxiv.org/abs/2602.04877), [project page](https://cowtracker.github.io/)), extending dense warping-based tracking to sparse arbitrary-point tracking and 3D motion-state prediction. It tracks any set of query points through a video, forward and backward from any frame, at their exact sub-pixel positions. For every point and frame it predicts the 2D position, visibility, confidence, and the **motion state**: whether the point has moved in the 3D world since the query frame.

## Overview

Feature warping has recently emerged as an alternative to correlation volumes for dense point tracking. CoWTracker2 ports warping to *sparse* tracking:

- **Sparse warping.** For each query point, the features of every frame are sampled at the current estimate of the point and compared with the feature at the query location by a point-time transformer, which refines the estimate iteratively. There is no correlation volume and no dense grid, so nothing quantizes the prediction.
- **Support points.** The transformer attends across the points of a frame. Query points are tracked together with support points on a grid around them, which restores the local context that sparse tracking loses.
- **Motion state.** Because warping preserves the raw features, the same network separates the apparent motion of a point (caused by the camera) from its physical motion with a single additional linear layer.

## Benchmarks

The table below shows how CoWTracker2 compares with CoWTracker and other leading methods across 2D tracking, 3D tracking, and dynamic camera pose estimation:

<p align="center"><img src="assets/summary_table.png" width="100%" alt="CoWTracker2, CoWTracker and other methods on 2D tracking, 3D tracking and dynamic camera pose"></p>

<p align="center"><sub>Per-dataset breakdowns are in <a href="#detailed-results">Detailed Results</a>.</sub></p>

## Tracking with CoWTracker2

For every query point and every frame, CoWTracker2 predicts a sub-pixel position, a visibility, a confidence and a 3D motion state. This makes it useful well beyond 2D tracking:

- **Point tracking.** Track a grid or any points you pick, forward and backward from any frame, at their exact sub-pixel positions.
- **3D motion flag.** Predicts a per-point motion flag that tells points moving in the 3D world apart from points that only appear to move because the camera does.
- **3D tracking and camera pose (applications).** Lift the 2D tracks with the depth of a reconstruction model for 3D point tracking, or pass the static points to bundle adjustment to recover camera poses in dynamic scenes.

<div align="center">

<table>
  <tr>
    <td align="center"><img src="assets/teaser_rgb_1.gif" width="400" alt="Point tracks on a snowboarder"><br><sub>Point tracks: snowboarder</sub></td>
    <td align="center"><img src="assets/teaser_rgb_2.gif" width="400" alt="Point tracks on a racing car"><br><sub>Point tracks: racing car (Lightspeed)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/teaser_motion_1.gif" width="400" alt="Motion state on a girl and her dog"><br><sub>3D motion state: girl and dog (Spring)</sub></td>
    <td align="center"><img src="assets/teaser_motion_2.gif" width="400" alt="Motion state on racing cars at night"><br><sub>3D motion state: night race</sub></td>
  </tr>
</table>

<sub>Top: rainbow = points on the objects, white = background points. Bottom: white = static, orange = moving in 3D.</sub>

</div>

## Installation

```bash
git clone https://github.com/facebookresearch/cowtracker2.git
cd cowtracker2
pip install -e .            # the model and the Python API
pip install -e ".[demo]"    # plus the Gradio demo
```

Requirements: Python 3.10+, PyTorch 2.3+ with a CUDA GPU (tested with PyTorch 2.15 and timm 1.0.31), and `ffmpeg` on the `PATH` to write videos. Tracking a 100-frame video uses about 20 GB of GPU memory.

### Model weights

The weights are a single file, `cowtracker2.safetensors` (3.9 GB, float32), hosted at [facebook/cowtracker2](https://huggingface.co/facebook/cowtracker2) on Hugging Face. `CoWTracker2.from_pretrained()` and all scripts download it on first use and reuse the cached copy afterwards.

To work offline or with your own copy, pass a local path:

```python
model = CoWTracker2.from_pretrained("/path/to/cowtracker2.safetensors")
```

```bash
python demo.py --video examples/videos/dog.mp4 --checkpoint /path/to/cowtracker2.safetensors
```

## Quick start

### Python

```python
import numpy as np
from PIL import Image
from cowtracker2 import CoWTracker2, track_grid, track_points
from cowtracker2.utils.video_io import read_video

model = CoWTracker2.from_pretrained()                        # downloads the weights on first use
frames, fps = read_video("examples/videos/dog.mp4")          # [T, H, W, 3] uint8

# A grid of points from frame 0 (one point every 8 pixels of the 384 x 640 model input).
out = track_grid(model, frames, grid_step=8, query_frame=0)

# With a mask of the objects in the query frame (non-zero = object): a fine grid on the
# objects and a coarse one on the background. out["is_foreground"] marks the object points.
mask = np.asarray(Image.open("examples/masks/dog.png"))
out = track_grid(model, frames, grid_step=4, query_frame=0, object_mask=mask)

# Arbitrary query points: (t, x, y) = query frame and pixel coordinates in that frame.
queries = np.array([[0, 320.0, 240.0], [10, 100.0, 150.0]])
out = track_points(model, frames, queries)

out["tracks"]    # [T, N, 2] positions in pixels of the input frames
out["visible"]   # [T, N] bool
out["moving"]    # [T, N] bool
```

### Command line

```bash
# Grid from frame 0
python demo.py --video examples/videos/dog.mp4

# With an object mask: a fine grid on the objects in rainbow colours, a coarse white grid on the
# background, and trails relative to the background, as in the videos on the project page
python demo.py --video examples/videos/dog.mp4 --mask examples/masks/dog.png --compensate_camera

# Grid from frame 20, points orange while moving and white while static
python demo.py --video examples/videos/dog.mp4 --query_frame 20 --color motion

# Your own query points: a text file with one "t x y" line per point
python demo.py --video examples/videos/dog.mp4 --queries queries.txt --save_npz
```

The output is an H.264 mp4 next to the input name (`dog_tracked.mp4`), and with `--save_npz` the predictions as an `.npz` file.

The tracks are drawn in the style of the project page: small dots with a dark border and trails that fade with age. `--trail` sets the length of the trails in frames (default 12; 0 draws only the dots). `--mask` takes an image of the objects in the query frame, where every non-zero pixel is an object; `examples/masks/` holds one for frame 0 of each example video. In Python, use `render_tracks` and `homepage_colors` from `cowtracker2.utils.visualization`.

### Gradio demo

Try it online in the [Hugging Face Space](https://huggingface.co/spaces/facebook/cowtracker2), or run it locally:

<p align="center"><a href="https://huggingface.co/spaces/facebook/cowtracker2"><img src="assets/demo.png" width="85%" alt="The CoWTracker2 Gradio demo"></a></p>

```bash
python app.py                                                    # downloads the weights on first use
python app.py --checkpoint /path/to/cowtracker2.safetensors      # local weights
```

Then open <http://127.0.0.1:7860>. Upload a video or pick an example, choose the query frame, and track a grid of points or points you click on. An object mask is optional; the examples come with theirs. `--port` changes the port and `--server_name 0.0.0.0` makes the demo reachable from other machines.

### torch.hub

```python
import torch
model = torch.hub.load("facebookresearch/cowtracker2", "cowtracker2")    # downloads the weights on first use

# from a local clone, with local weights
model = torch.hub.load(".", "cowtracker2", source="local", checkpoint="/path/to/cowtracker2.safetensors")
```

## Outputs

`track_grid` and `track_points` return a dictionary of NumPy arrays (T frames, N points):

| key | shape | meaning |
|---|---|---|
| `tracks` | [T, N, 2] | (x, y) in pixels of the input frames; (0, 0) is the centre of the top-left pixel |
| `vis` | [T, N] | probability that the point is visible |
| `conf` | [T, N] | confidence in the predicted position |
| `motion` | [T, N] | probability that the point has moved in the world by more than 0.01 scene units since its query frame |
| `visible` | [T, N] | `vis >= 0.6` (the threshold of the paper's evaluation) |
| `moving` | [T, N] | `motion >= 0.5` |
| `queries` / `queries_xy` | [N, 3] / [N, 2] | the query points (`track_points` / `track_grid`) |
| `is_foreground` | [N] | only from `track_grid` with `object_mask`: the point lies on an object |

Inference details:

- Frames are resized to 384 x 640, and the model runs under bf16 autocast.
- A query at frame t is tracked on frames t..T-1 and, reversed in time, on frames t..0. Each clip starts at the query frame.
- `track_points` groups the queries by query frame. Each group is tracked together with support points: the nodes of a 4.5-pixel grid within 28 pixels of any query (the paper's setting). `track_grid` adds no support points, since the grid is its own context.
- With `object_mask`, `track_grid` places one point per `grid_step` pixels on the objects and one per 16 pixels or more on the background. The object points are tracked in groups of 512, each together with up to 512 background points.
- Videos longer than 125 frames run in windows of 125 frames. Each window also sees the query frame and up to 10 memory frames.

## Detailed Results

<p align="center"><img src="assets/benchmarks.png" width="100%" alt="Per-dataset results of CoWTracker2 and baselines on 2D tracking, 3D tracking and camera pose"></p>
<p align="center"><sub>Per-dataset bars: δavg for 2D tracking, 3D-APD for 3D tracking, AUC@3° for camera pose.</sub></p>

From the paper. 2D point tracking on TAP-Vid (DAVIS, RGB-Stacking, Kinetics) and RoboTAP, query mode "first"; each cell is AJ / δavg / OA:

| Method | Train data | DAVIS | RGB-Stacking | RoboTAP | Kinetics | Mean |
|---|---|---|---|---|---|---|
| CoTracker3 (offline) | Kub+15k | 64.4 / 76.9 / 91.2 | 74.3 / 85.2 / 92.4 | 64.7 / 78.0 / 89.4 | 54.7 / 67.8 / 87.4 | 64.5 / 77.0 / 90.1 |
| AllTracker | Kub+Mix | 63.3 / 76.3 / 90.1 | 81.1 / 90.0 / 92.8 | 71.9 / 83.4 / 92.8 | 59.1 / 72.3 / 90.3 | 68.9 / 80.5 / 91.5 |
| CoWTracker | Kub | 65.5 / 78.0 / 92.1 | 85.4 / 92.8 / 94.9 | 73.2 / 83.4 / 94.7 | 60.9 / 73.1 / 91.5 | 71.3 / 81.8 / 93.3 |
| **CoWTracker2** | Kub | **70.0 / 81.7 / 93.5** | **87.7 / 94.5 / 96.1** | **74.1 / 84.4 / 94.8** | **61.5 / 74.4 / 92.6** | **73.3 / 83.8 / 94.3** |

3D point tracking on TAPVid-3D (minival split, first 48 frames), with the 2D tracks lifted by the depth of an external reconstruction model:

| Method | Depth | APD3D (ADT / DT / PS / Avg.) | AJ | OA |
|---|---|---|---|---|
| CoTracker3 | VGGT-Ω | 43.1 / 29.7 / 29.6 / 34.1 | 23.9 | 87.4 |
| TrackEverything | VGGT-Ω | 45.7 / 28.2 / 30.1 / 34.7 | 24.9 | 87.5 |
| **CoWTracker2** | VGGT-Ω | 45.8 / 33.9 / 33.2 / 37.7 | 27.7 | 90.9 |
| **CoWTracker2** | ARROW | 45.0 / 35.8 / 41.0 / 40.6 | 30.2 | 90.9 |

Camera pose on dynamic videos: the tracks, visibilities and motion states of CoWTracker2 go into a bundle adjustment that ignores the points marked as moving. AUC@3° on five dynamic datasets, without ground-truth intrinsics:

| Method | Sintel | Spring | Shibuya | Lightspeed | DyCheck | Mean |
|---|---|---|---|---|---|---|
| **CoWTracker2 + BA** | **90.7** | **77.7** | **99.7** | **93.5** | **72.3** | **86.8** |
| MegaSaM | 66.4 | 61.9 | 99.3 | 91.0 | 67.6 | 77.2 |
| LoopMap | 58.5 | 55.2 | 97.7 | 90.3 | 70.8 | 74.5 |
| ParticleSfM | 42.1 | 44.7 | 95.1 | 76.3 | 45.2 | 60.7 |
| VGGT-Ω | 57.0 | 42.6 | 85.5 | 57.4 | 36.9 | 55.9 |
| Pi4 | 29.9 | 41.6 | 73.8 | 76.6 | 40.1 | 52.4 |

### Evaluation

`scripts/evaluate_tapvid.py` runs the TAP-Vid evaluation of the paper (DAVIS, RGB-Stacking, Kinetics) on the pickle files of the official TAP-Vid release:

```bash
python scripts/evaluate_tapvid.py --dataset davis --data_root /path/to/tapvid_davis
```

## Citation

```bibtex
@article{lai2026cowtracker2,
  title   = {{CoWTracker2}: Motion-Aware Sparse Point Tracking by Warping},
  author  = {Zihang Lai and Tom Monnier and Andrea Vedaldi},
  journal = {arXiv},
  volume  = {2612.37752},
  year    = {2026}
}
```

## Acknowledgements

Thanks to these great repositories: [VGGT-Omega](https://github.com/facebookresearch/vggt-omega), [VGGT](https://github.com/facebookresearch/vggt), [CoWTracker](https://github.com/facebookresearch/cowtracker), [WAFT](https://github.com/princeton-vl/WAFT), [CoTracker](https://github.com/facebookresearch/co-tracker), [AllTracker](https://github.com/aharley/alltracker), [TAP-Vid](https://github.com/google-deepmind/tapnet), and many other inspiring works in the community.

## License

See the [LICENSE](LICENSE) file for details about the license under which this code is made available.

This release is intended to support the open-source research community and fundamental research. Users are expected to leverage the artifacts for research purposes and make research findings arising from the artifacts publicly available for the benefit of the research community.

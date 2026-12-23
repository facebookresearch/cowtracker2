# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Gradio demo of CoWTracker2.

    python app.py

The weights are downloaded from Hugging Face (facebook/cowtracker2). To use a
local copy, pass --checkpoint /path/to/cowtracker2.safetensors or set the
COWTRACKER2_CHECKPOINT environment variable.
"""

import argparse
import filecmp
import glob
import os
import tempfile
import uuid
from functools import partial

try:  # Hugging Face Spaces with ZeroGPU (to be imported before torch)
    import spaces

    gpu = spaces.GPU
except ImportError:

    def gpu(fn=None, **kwargs):
        return fn if fn is not None else (lambda f: f)


import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

from cowtracker2 import CoWTracker2, foreground_mask, track_grid, track_points  # noqa: E402
from cowtracker2.utils.video_io import read_video, write_video  # noqa: E402
from cowtracker2.utils.visualization import (  # noqa: E402
    background_points, homepage_colors, render_tracks, track_colors,
)

MAX_FRAMES = 200
MAX_SIDE = 1280
EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")
# other names come from the file name
CAPTIONS = {"drivetrack": "DriveTrack", "monkeys-trees": "Monkeys", "robotap": "RoboTAP"}
RAINBOW = "homepage RGB (rainbow foreground, white background)"
MOTION = "motion (white → orange)"
# None: download the released weights from Hugging Face.
CHECKPOINT = os.environ.get("COWTRACKER2_CHECKPOINT") or None
_MODEL = None

NO_VIDEO = f"Upload a video or pick an example below · the first {MAX_FRAMES} frames are used"
NO_MASK = "With a mask, the grid is fine on the objects and coarse on the background."

# The design of the project page: colours, type and recurring elements.
INK, INK2, INK3 = "#17181c", "#50545b", "#8a8e96"
PAPER, BAND, RULE, LINE = "#fcfcfb", "#f6f6f7", "#e6e6ea", "#d9d9de"
CLAY, CLAY_DARK, CLAY_SOFT = "#e8551e", "#cf4816", "#fdf0ea"
SANS = ["-apple-system", "BlinkMacSystemFont", "Segoe UI", "Inter", "Roboto", "Helvetica Neue", "Arial", "sans-serif"]


def eyebrow(text: str, note: str = "") -> str:
    note = f'<span class="cw-note">{note}</span>' if note else ""
    return f'<div class="cw-head"><span class="cw-eyebrow">{text}</span>{note}</div>'


def link(url: str, text: str, icon: str) -> str:
    return (
        f'<a class="cw-btn" href="{url}" target="_blank" rel="noopener"><svg viewBox="0 0 16 16" fill="none" '
        f'stroke="currentColor" stroke-width="1.6" aria-hidden="true">{icon}</svg>{text}</a>'
    )


HEADER = f"""<header class="cw-header">
  <div>
    {eyebrow("Interactive demo")}
    <h1>CoWTracker2</h1>
    <p class="cw-sub">Motion-Aware Sparse Point Tracking by Warping</p>
  </div>
  <nav class="cw-links">
    {link("https://facebookresearch.github.io/cowtracker2/", "Project Page", '<path d="M2 3h12v10H2z"/><path d="M2 6.2h12"/>')}
    {link("https://github.com/facebookresearch/cowtracker2", "GitHub", '<path d="M5.5 4L2 8l3.5 4M10.5 4L14 8l-3.5 4"/>')}
    {link("https://huggingface.co/facebook/cowtracker2", "Model Weights", '<path d="M8 1.6l5.6 3.2v6.4L8 14.4l-5.6-3.2V4.8z"/><path d="M2.4 4.8L8 8l5.6-3.2M8 8v6.4"/>')}
  </nav>
  <p class="cw-lead">Upload a video or pick an example, then track a grid of points or the points you click on.</p>
  <p class="cw-legend"><span><i class="r"></i>object points</span><span><i class="w"></i>background / static</span><span><i class="o"></i>moves in 3D</span></p>
</header>"""
FOOTER = (
    '<footer class="cw-footer">CoWTracker2 · <a href="https://huggingface.co/facebook/cowtracker2/blob/main/LICENSE" '
    'target="_blank" rel="noopener">FAIR Noncommercial Research License</a></footer>'
)

CSS = """
:root, .dark { color-scheme: light;
  --serif: "Iowan Old Style", "Palatino Linotype", Palatino, Charter, "Bitstream Charter", Georgia, serif; }
.gradio-container { -webkit-font-smoothing: antialiased; }
.gradio-container .app { max-width: 1280px !important; margin: 0 auto !important;
  padding: 40px clamp(16px, 3.2vw, 40px) 28px !important; }
.cw-page { gap: 28px !important; }
.cw-page .html-container { padding: 0; }

/* header */
.cw-header { display: grid; grid-template-columns: 1fr auto; column-gap: 40px; row-gap: 18px; align-items: end;
  }
.cw-header h1 { font: 700 52px/1 var(--serif); letter-spacing: -.015em; color: #17181c; margin: 12px 0 8px; }
.cw-sub { font: 400 21px/1.3 var(--serif); color: #50545b; margin: 0; }
.cw-lead { font: italic 400 17px/1.45 var(--serif); color: #50545b; margin: 0; padding-left: 14px;
  border-left: 3px solid #e8551e; }
.cw-links { display: flex; flex-wrap: wrap; gap: 10px; }
.cw-btn { display: inline-flex; align-items: center; gap: 8px; height: 40px; padding: 0 16px;
  border-radius: 10px; background: #fff; color: #17181c !important;
  text-decoration: none !important; font-size: 15px; font-weight: 560; border: 1px solid #d9d9de;
    box-shadow: 0 1px 1px rgba(0,0,0,.03); }
.cw-btn:first-child { background: #17181c; color: #fff !important; border-color: #17181c; }
.cw-btn:hover { border-color: #17181c; }
.cw-btn:first-child:hover { background: #2b2d35; }
.cw-btn svg { width: 16px; height: 16px; }
.cw-btn svg, .cw-btn svg * { color: inherit !important; }
.cw-legend { display: flex; flex-wrap: wrap; gap: 4px 16px; margin: 0; justify-content: flex-end;
  font-size: 14px; color: #50545b; }
.cw-legend span { display: inline-flex; align-items: center; gap: 6px; color: #50545b; }
.cw-legend i { width: 11px; height: 11px; border-radius: 50%; border: 1.5px solid #1a1612; }
.cw-legend .w { background: #e9edf2; }
.cw-legend .o { background: #ff5a1f; }
.cw-legend .r { background: conic-gradient(#ff2a2a, #ffd400, #2cff5a, #00c8ff, #8a2cff, #ff2a9a, #ff2a2a); }

/* section labels */
.cw-head { display: flex; align-items: center; justify-content: space-between; gap: 16px; }
.cw-eyebrow { display: flex; align-items: center; gap: 10px; font-size: 12px; line-height: 16px;
  font-weight: 650; letter-spacing: .14em; text-transform: uppercase; color: #e8551e; }
.cw-eyebrow::before { content: ""; width: 22px; height: 2px; background: #e8551e; border-radius: 2px; }
.cw-note { font-size: 13px; line-height: 16px; color: #8a8e96; }

/* video stage: two equal 16:9 frames with a 42 px bar below each */
.cw-stage, .cw-work { gap: 24px !important; }
.cw-col { gap: 14px !important; }
.cw-frame { aspect-ratio: 16 / 9; height: auto !important; min-height: 0 !important; padding: 0 !important;
  overflow: hidden !important; border-radius: 14px !important;
  border: 1px solid #e6e6ea !important; background: #fff; box-shadow: 0 1px 2px rgba(20,20,30,.05),
    0 10px 28px rgba(20,20,30,.08) !important; }
.cw-frame .video-container, .cw-frame .upload-container, .cw-frame .empty, .cw-frame .image-container,
  .cw-frame .image-container button, .cw-frame .image-frame { height: 100% !important; width: 100% !important;
  min-height: 0 !important; max-height: none !important; }
.cw-frame video, .cw-frame img { width: 100% !important; height: 100% !important; max-height: none !important;
  object-fit: contain !important; background: #0f1115; }
.cw-frame .empty { flex-direction: column; gap: 10px; background: #f6f6f7; font-size: 14px; color: #8a8e96; }
#cw-output .empty::after { content: "The tracked video appears here"; }
#cw-query .empty::after { content: "The query frame appears here"; }
#cw-input .upload-container, #cw-mask .upload-container { background: #f6f6f7; font-size: 14px; color: #50545b;
  }
#cw-input button.upload-container:hover, #cw-mask button.upload-container:hover { background: #fdf0ea; }
.cw-info { min-height: 42px; display: flex; align-items: center; padding: 0 14px !important;
  border: 1px solid #e6e6ea !important; border-radius: 10px !important; background: #f6f6f7 !important; }
.cw-info .prose, .cw-info p { border: 0 !important; padding: 0 !important; min-height: 0; margin: 0;
  background: none !important; font-size: 13.5px; color: #50545b; font-variant-numeric: tabular-nums; }
.cw-actions { gap: 12px !important; }
.cw-page button.lg { height: 42px; padding: 0 10px; border: 1px solid #17181c; white-space: nowrap; }
.cw-page button.cw-clay { background: #e8551e; border-color: #e8551e; color: #fff; }
.cw-page button.cw-clay:hover { background: #cf4816; border-color: #cf4816; color: #fff; }

/* cards */
.cw-card { background: #fff; border: 1px solid #e6e6ea; border-radius: 14px; padding: 20px !important;
  gap: 16px !important;
  box-shadow: 0 1px 2px rgba(20,20,30,.04), 0 8px 24px rgba(20,20,30,.06); }
.cw-card { justify-content: space-between; }
.cw-card > * { flex-grow: 0 !important; }
.cw-card .form, .cw-card .form > .block, .cw-pair > .block { border: 0 !important; background: none !important;
  padding: 0 !important; box-shadow: none !important; border-radius: 0 !important;
  overflow: visible !important; }
.cw-card .form { gap: 16px; }
.cw-pair, .cw-pair .form { gap: 24px !important; }
.cw-card fieldset .wrap { gap: 8px; }
.cw-card fieldset label { font-size: 13.5px; border-radius: 8px; padding: 6px 11px; border: 1px solid #e6e6ea; }
#cw-style label { font-size: 12.5px; padding: 7px; }
#cw-step label { padding: 6px 9px; }
#cw-style .wrap, #cw-step .wrap { gap: 6px; }
#cw-style label span, #cw-step label span { margin-left: 5px; }
.cw-card fieldset label.selected { border-color: #e8551e; }
.cw-card fieldset label:hover { border-color: #e8551e; }
.cw-rule { border: 0 !important; border-top: 1px solid #e6e6ea !important; margin: 0 !important; }
.cw-card > #cw-mask { border-radius: 12px !important; border: 1px dashed #d9d9de !important; }
.cw-bar { align-items: center !important; }
.cw-title { margin-bottom: -8px !important; font-size: 14px; line-height: 20px; font-weight: 600; }
.cw-page button.sm { height: 32px; border: 1px solid #d9d9de; border-radius: 999px; font-size: 13px;
  font-weight: 560; }
.cw-page button.sm:hover { border-color: #17181c; }
.cw-bar .block, .cw-hint { overflow: visible !important; }
.cw-bar p, .cw-hint p { margin: 0; font-size: 13.5px; color: #50545b; }
.cw-hint p { color: #8a8e96; min-height: 20px; }
/* the label on the query frame, like the chips of the 3D viewers */
#cw-query > label.float { top: 10px; left: 10px; padding: 5px 12px; border: 0; border-radius: 999px;
  font-size: 12.5px; font-weight: 560; color: #50545b;
  background: rgba(255,255,255,.9); box-shadow: 0 2px 10px rgba(0,0,0,.08); }
#cw-query > label.float span, #cw-query .icon-button-wrapper { display: none; }
.cw-page .icon-button-wrapper.top-panel { top: 10px; right: 10px; border: 0; border-radius: 999px;
  padding: 2px 6px; background: rgba(255,255,255,.9); box-shadow: 0 2px 10px rgba(0,0,0,.08); }

/* examples */
.cw-band { background: #f6f6f7; border: 1px solid #e6e6ea; border-radius: 14px; padding: 20px !important;
  gap: 16px !important; }
#cw-examples .label { display: none; }
#cw-examples .gallery { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }
#cw-examples .gallery-item { display: block; width: 100%; border: 0; border-radius: 0; background: none;
  box-shadow: none; overflow: visible; text-align: left; }
#cw-examples .gallery-item .container { display: block; width: 100%; height: auto; max-height: none;
  aspect-ratio: 16 / 9; border-radius: 12px; overflow: hidden; border: 0;
  box-shadow: 0 1px 2px rgba(0,0,0,.05), 0 6px 18px rgba(0,0,0,.08); }
#cw-examples .gallery-item video { width: 100%; height: 100%; max-width: none; max-height: none;
  object-fit: cover; }
#cw-examples .gallery-item:hover .container { box-shadow: 0 0 0 2px #e8551e; }
#cw-examples .gallery-item::after { display: block; margin: 7px 0 0 2px; font-size: 13px; line-height: 16px;
  color: #50545b; }
#cw-examples .gallery-item:hover::after { color: #e8551e; }

.cw-footer { border-top: 1px solid #e6e6ea; padding-top: 18px; margin-top: 12px; font-size: 13px;
  color: #8a8e96; }
.cw-footer a { color: #8a8e96; padding: 0; }
.cw-footer a:hover { color: #e8551e; }

@media (max-width: 960px) {
  .cw-header { grid-template-columns: 1fr; }
  .cw-header h1 { font-size: 44px; }
  .cw-legend { justify-content: flex-start; }
  #cw-examples .gallery { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 640px) {
  .cw-links { gap: 8px; }
  .cw-btn { padding: 0 10px; gap: 6px; font-size: 13.5px; }
  .cw-note { display: none; }
  .cw-page button.lg { font-size: 13.5px; padding: 0 6px; }
  .cw-card, .cw-band { padding: 14px !important; }
}
"""


def captions(videos: list) -> str:
    """CSS with the names of the example videos below their thumbnails."""
    names = [os.path.basename(v).split(".")[0] for v in videos]
    names = [CAPTIONS.get(n, n.split("_")[0].replace("-", " ").capitalize()) for n in names]
    return " ".join(
        f'#cw-examples .gallery-item:nth-child({i})::after {{ content: "{name}"; }}'
        for i, name in enumerate(names, 1)
    )


def look() -> gr.themes.Base:
    """The colours of the project page, the same in light and in dark mode."""
    theme = gr.themes.Base(font=SANS, radius_size=gr.themes.sizes.radius_lg).set(
        body_background_fill=PAPER, body_text_color=INK, body_text_color_subdued=INK3,
        background_fill_primary="#ffffff", background_fill_secondary=BAND,
        border_color_primary=RULE, border_color_accent=CLAY, color_accent=CLAY, color_accent_soft=CLAY_SOFT,
        link_text_color=INK, link_text_color_hover=CLAY, link_text_color_active=CLAY, link_text_color_visited=INK,
        block_background_fill="#ffffff", block_border_color=RULE, block_shadow="none", block_radius="14px",
        block_label_background_fill="#ffffff", block_label_border_color=RULE, block_label_text_color=INK2,
        block_label_text_size="12.5px", block_title_text_color=INK, block_title_text_size="14px",
        block_title_text_weight="600", block_info_text_color=INK3, block_info_text_size="12.5px",
        input_background_fill="#ffffff", input_border_color=LINE, input_border_color_focus=CLAY,
        checkbox_background_color="#ffffff", checkbox_background_color_selected=CLAY,
        checkbox_border_color=LINE, checkbox_border_color_hover=CLAY, checkbox_border_color_focus=CLAY,
        checkbox_border_color_selected=CLAY, checkbox_label_background_fill="#ffffff",
        checkbox_label_background_fill_hover="#ffffff", checkbox_label_background_fill_selected=CLAY_SOFT,
        checkbox_label_border_color=RULE, checkbox_label_border_color_hover=CLAY,
        checkbox_label_border_color_selected=CLAY, checkbox_label_text_color=INK,
        checkbox_label_text_color_selected=INK, slider_color=CLAY,
        button_large_radius="10px", button_large_text_size="15px", button_large_text_weight="600",
        button_primary_background_fill=INK, button_primary_background_fill_hover="#2b2d35",
        button_primary_border_color=INK, button_primary_border_color_hover="#2b2d35",
        button_primary_text_color="#ffffff", button_primary_text_color_hover="#ffffff",
        button_secondary_background_fill="#ffffff", button_secondary_background_fill_hover="#ffffff",
        button_secondary_border_color=LINE, button_secondary_border_color_hover=INK,
        button_secondary_text_color=INK, button_secondary_text_color_hover=INK,
    )  # fmt: skip
    for name in [n for n in vars(theme) if n.endswith("_dark")]:
        setattr(theme, name, getattr(theme, name.removesuffix("_dark")))
    return theme


def get_model() -> CoWTracker2:
    global _MODEL
    if _MODEL is None:
        _MODEL = CoWTracker2.from_pretrained(CHECKPOINT, device="cuda")
    return _MODEL


def load_video(path: str):
    """Decode the uploaded video (at most MAX_FRAMES frames, longer side at
    most MAX_SIDE pixels)."""
    frames, fps = read_video(path, MAX_FRAMES)
    h, w = frames.shape[1:3]
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1.0:
        size = (int(round(w * scale)) // 2 * 2, int(round(h * scale)) // 2 * 2)
        frames = np.stack([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames])
    return frames, fps


def example_mask(path: str) -> str | None:
    """The object mask that comes with an example video, None for any other
    video. The files are compared by content: an upload may share a name."""
    for video in glob.glob(os.path.join(EXAMPLES_DIR, "videos", "*.mp4")):
        name = os.path.splitext(os.path.basename(video))[0]
        mask = os.path.join(EXAMPLES_DIR, "masks", f"{name}.png")
        if os.path.isfile(mask) and filecmp.cmp(path, video, shallow=False):
            return mask
    return None


def usable_mask(mask, frames):
    """The mask at the size of the video, None without a mask or an object."""
    if mask is None or frames is None:
        return None
    mask = foreground_mask(mask, frames.shape[1:3])
    return mask if mask.any() else None


def draw_queries(frames, points: list, t) -> np.ndarray | None:
    """The query frame with the points selected on that frame drawn on it."""
    if frames is None:
        return None
    t = int(t)
    out = frames[t].copy()
    size = max(out.shape[:2])
    colors = track_colors(max(len(points), 1))
    r = max(3, round(size / 160))
    for i, (pt, x, y) in enumerate(points):
        if pt == t:
            cv2.circle(out, (int(round(x)), int(round(y))), r, tuple(int(c) for c in colors[i]), -1)
            cv2.circle(out, (int(round(x)), int(round(y))), r, (255, 255, 255), 1)
    return out


def count_text(points: list) -> str:
    return f"{len(points)} query point{'' if len(points) == 1 else 's'}"


def mask_text(mask, t, mask_info) -> str:
    """A hint below the mask. `mask_info`: the frame the mask belongs to and
    whether it came with an example."""
    frame, from_example = mask_info
    if mask is None:
        return NO_MASK
    if int(t) != frame:
        return (
            f"This mask was made for frame {frame}, but the query frame is {int(t)}. "
            "Clear or replace it if it does not fit."
        )
    if from_example:
        return "Auto-loaded example mask for frame 0 (clear it or upload your own)."
    return f"Mask for frame {frame}."


def default_step(step, has_mask: bool) -> int:
    """Grid spacing 4 with an object mask and 8 without one; a coarser grid
    chosen by the user stays."""
    return (4 if has_mask else 8) if int(step) in (4, 8) else int(step)


def on_video(path, step):
    """A new input video: reset the query frame, the points and the mask."""
    mask_info = (0, False)
    if path is None:  # the video was removed
        return (
            None, 30.0, [], gr.update(value=0, interactive=False), None, NO_VIDEO, count_text([]),
            None, mask_info, NO_MASK, default_step(step, False),
        )  # fmt: skip
    frames, fps = load_video(path)
    n = len(frames)
    mask_path, mask = example_mask(path), None
    if mask_path is not None:
        mask, mask_info = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE), (0, True)
    return (
        frames,
        fps,
        [],
        gr.update(minimum=0, maximum=n - 1, value=0, step=1, interactive=True),
        draw_queries(frames, [], 0),
        f"{n} frames · {frames.shape[2]}×{frames.shape[1]} · {fps:.1f} fps",
        count_text([]),
        mask_path,
        mask_info,
        mask_text(mask, 0, mask_info),
        default_step(step, mask is not None),
    )


def on_mask(mask, t, frames, step):
    """The user uploaded a mask, or removed it (`mask` None)."""
    mask_info = (int(t), False)
    text = mask_text(mask, t, mask_info)
    if mask is not None and frames is not None and usable_mask(mask, frames) is None:
        mask, text = None, "This mask is empty, so it is not used."
    return mask_info, text, default_step(step, mask is not None)


def on_frame(t, frames, points, mask, mask_info):
    return draw_queries(frames, points, t), mask_text(mask, t, mask_info)


def on_click(evt: gr.SelectData, t, frames, points):
    if frames is None:
        raise gr.Error("Upload a video first.")
    x, y = evt.index
    points = points + [(int(t), float(x), float(y))]
    return points, draw_queries(frames, points, t), count_text(points)


def on_clear(t, frames):
    return [], draw_queries(frames, [], t), count_text([])


def render(frames, fps, out, color, trail, background, compensate, size: float = 1.0):
    """The tracks in the style of the project page; `size` scales the drawing."""
    colors = homepage_colors(
        out["tracks"].shape[1],
        is_foreground=out.get("is_foreground"),
        motion=out["motion"],
        mode="motion" if color == MOTION else "rainbow",
    )
    painted = render_tracks(
        frames, out["tracks"], out["visible"], colors, trail_length=int(trail),
        background=0.85 if background else 0.0, dot_size=2.6 * size, dot_edge=0.5 * size,
        trail_width=0.7 * size, bg_mask=background_points(out), compensate_camera=compensate,
    )  # fmt: skip
    path = os.path.join(tempfile.gettempdir(), f"cowtracker2_{uuid.uuid4().hex[:8]}.mp4")
    write_video(painted, path, fps)
    return path


@gpu(duration=120)
def on_track_grid(frames, fps, t, step, color, trail, background, compensate, mask):
    if frames is None:
        raise gr.Error("Upload a video first.")
    out = track_grid(
        get_model(), frames, grid_step=int(step), query_frame=int(t),
        object_mask=usable_mask(mask, frames),
    )  # fmt: skip
    return render(frames, fps, out, color, trail, background, compensate)


@gpu(duration=120)
def on_track_points(frames, fps, points, color, trail, background, compensate):
    if frames is None:
        raise gr.Error("Upload a video first.")
    if not points:
        raise gr.Error("Click on the frame to add query points.")
    out = track_points(get_model(), frames, np.array(points, dtype=np.float64))
    # A few points are drawn larger than the dots of a grid.
    return render(frames, fps, out, color, trail, background, compensate, size=3.0)


def build() -> gr.Blocks:
    examples = sorted(glob.glob(os.path.join(EXAMPLES_DIR, "videos", "*.mp4")))
    with gr.Blocks(title="CoWTracker2") as demo, gr.Column(elem_classes="cw-page"):
        gr.HTML(HEADER)
        frames = gr.State(None)
        fps = gr.State(30.0)
        points = gr.State([])
        mask_info = gr.State((0, False))

        with gr.Row(elem_classes="cw-stage"):
            with gr.Column(min_width=320, elem_classes="cw-col"):
                gr.HTML(eyebrow("01 · Input video"))
                video_in = gr.Video(
                    label="Input video", show_label=False, sources=["upload"],
                    elem_id="cw-input", elem_classes="cw-frame",
                )  # fmt: skip
                info = gr.Markdown(NO_VIDEO, elem_classes="cw-info")
            with gr.Column(min_width=320, elem_classes="cw-col"):
                gr.HTML(eyebrow("02 · Tracked output"))
                video_out = gr.Video(
                    label="Tracks", show_label=False, interactive=False,
                    elem_id="cw-output", elem_classes="cw-frame",
                )  # fmt: skip
                with gr.Row(elem_classes="cw-actions"):
                    grid_btn = gr.Button("Track Grid", variant="primary", min_width=140)
                    points_btn = gr.Button("Track Clicked Points", min_width=140, elem_classes="cw-clay")

        with gr.Row(equal_height=True, elem_classes="cw-work"):
            with gr.Column(min_width=320, elem_classes="cw-card"):
                gr.HTML(eyebrow("03 · Query frame & clicked points"))
                t_slider = gr.Slider(
                    0, 1, value=0, step=1, label="Query frame", interactive=False,
                    info="Points are tracked forward and backward from this frame.",
                )  # fmt: skip
                frame_view = gr.Image(
                    label="Query frame (click to add query points)", interactive=False, buttons=[],
                    elem_id="cw-query", elem_classes="cw-frame",
                )  # fmt: skip
                with gr.Row(elem_classes="cw-bar"):
                    n_points = gr.Markdown(count_text([]))
                    clear_btn = gr.Button("Clear points", size="sm", scale=0, min_width=120)
            with gr.Column(min_width=320, elem_classes="cw-card"):
                gr.HTML(eyebrow("04 · Rendering & object mask"))
                color = gr.Radio(
                    [RAINBOW, MOTION], value=RAINBOW, label="Style / Colouring", elem_id="cw-style"
                )
                with gr.Row(elem_classes="cw-pair"):
                    step = gr.Radio(
                        [4, 8, 16, 32], value=8, label="Grid spacing", min_width=200, elem_id="cw-step",
                        info="Pixels of the 384×640 model input",
                    )  # fmt: skip
                    trail = gr.Slider(
                        0, 24, value=12, step=1, label="Trail length", min_width=200,
                        info="Frames (0: dots only)",
                    )  # fmt: skip
                with gr.Row(elem_classes="cw-pair"):
                    background = gr.Checkbox(
                        value=True, label="Show video behind tracks", container=False, min_width=200
                    )
                    compensate = gr.Checkbox(
                        value=True, label="Compensate camera motion (trails)", container=False, min_width=200
                    )
                gr.HTML('<hr class="cw-rule">')
                gr.HTML("Object mask (optional, for query frame)", elem_classes="cw-title")
                mask_in = gr.Image(
                    label="Object mask", show_label=False, type="numpy", sources=["upload"],
                    format="png", height=175, elem_id="cw-mask",
                )  # fmt: skip
                mask_hint = gr.Markdown(NO_MASK, elem_classes="cw-hint")

        if examples:
            with gr.Column(elem_classes="cw-band"):
                gr.HTML(eyebrow("Examples", "Each clip comes with an object mask."))
                # Gradio shows an example as its video or as a label; the labels come from the CSS.
                gr.HTML(f"<style>{captions(examples)}</style>", visible="hidden")
                shown = gr.Examples(examples, inputs=video_in, label="Examples", elem_id="cw-examples")
                # The examples are at the end of the page: go back to the video that was loaded.
                shown.dataset.click(None, js="() => window.scrollTo({top: 0, behavior: 'smooth'})")
        gr.HTML(FOOTER)

        video_in.change(
            on_video, [video_in, step],
            [frames, fps, points, t_slider, frame_view, info, n_points, mask_in, mask_info, mask_hint, step],
        )  # fmt: skip
        after_mask = [mask_info, mask_hint, step]
        mask_in.upload(on_mask, [mask_in, t_slider, frames, step], after_mask)
        # The clear event still sends the mask that was just removed: ignore it.
        mask_in.clear(partial(on_mask, None), [t_slider, frames, step], after_mask)
        t_slider.change(on_frame, [t_slider, frames, points, mask_in, mask_info], [frame_view, mask_hint])
        frame_view.select(on_click, [t_slider, frames, points], [points, frame_view, n_points])
        clear_btn.click(on_clear, [t_slider, frames], [points, frame_view, n_points])
        style = [color, trail, background, compensate]
        grid_btn.click(on_track_grid, [frames, fps, t_slider, step, *style, mask_in], video_out)
        points_btn.click(on_track_points, [frames, fps, points, *style], video_out)
    return demo


def main() -> None:
    global CHECKPOINT
    parser = argparse.ArgumentParser(description="CoWTracker2 Gradio demo")
    parser.add_argument("--checkpoint", default=CHECKPOINT,
                        help="local weights (default: download from Hugging Face, facebook/cowtracker2)")
    # Hugging Face Spaces set GRADIO_SERVER_NAME to serve on all interfaces.
    parser.add_argument("--server_name", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                        help="address to listen on (0.0.0.0: all interfaces)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--root_path", default=None,
                        help="public URL or path of the app when it is served behind a proxy")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    CHECKPOINT = args.checkpoint
    # Load the weights before serving: ZeroGPU runs the calls in forked worker
    # processes, which inherit a model that is already loaded.
    get_model()
    build().queue().launch(
        server_name=args.server_name,
        server_port=args.port,
        root_path=args.root_path,
        share=args.share,
        theme=look(),
        css=CSS,
        footer_links=[],
        allowed_paths=[EXAMPLES_DIR],
    )


if __name__ == "__main__":
    main()

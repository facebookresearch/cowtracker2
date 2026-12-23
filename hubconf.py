# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

dependencies = ["torch", "timm", "numpy", "cv2", "safetensors", "huggingface_hub"]


def cowtracker2(checkpoint: str | None = None, device: str = "cuda"):
    """CoWTracker2 with its released weights, downloaded from Hugging Face
    (`facebook/cowtracker2`), or with the weights of a local `.safetensors` /
    `.pth` file (or directory holding `cowtracker2.safetensors`).

    Use it with `cowtracker2.track_grid` / `cowtracker2.track_points`."""
    from cowtracker2 import CoWTracker2

    return CoWTracker2.from_pretrained(checkpoint, device=device)

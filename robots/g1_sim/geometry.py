# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Back-project synchronized Isaac mesh RGB-D using ROS camera coordinates."""

from __future__ import annotations

import numpy as np


def world_map(
    depth: np.ndarray, intrinsics: np.ndarray, camera_to_world: np.ndarray
) -> np.ndarray:
    """Convert optical-axis depth to world XYZ; invalid depths remain NaN."""
    height, width = depth.shape
    rows, cols = np.mgrid[:height, :width]
    rays = (
        np.stack([cols, rows, np.ones_like(cols)], axis=-1)
        @ np.linalg.inv(intrinsics).T
    )
    points = rays * depth[..., None]
    result = points @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
    result[~np.isfinite(depth) | (depth <= 0) | (depth > 20)] = np.nan
    return result


def sample_points(
    xyz: np.ndarray, pixels: list[list[int]], neighborhood: int = 0
) -> list[dict]:
    """Return median world points near [row, column] pixels, preserving missing depth."""
    if not 0 <= neighborhood <= 8 or not 1 <= len(pixels) <= 256:
        raise ValueError("Expected 1..256 pixels and neighborhood 0..8")
    height, width = xyz.shape[:2]
    result = []
    for pixel in pixels:
        if len(pixel) != 2 or any(type(v) is not int for v in pixel):
            raise ValueError("Pixels must be integer [row, column] pairs")
        row, col = pixel
        if not 0 <= row < height or not 0 <= col < width:
            raise ValueError("Pixel is outside the saved image")
        crop = xyz[
            max(0, row - neighborhood) : min(height, row + neighborhood + 1),
            max(0, col - neighborhood) : min(width, col + neighborhood + 1),
        ]
        valid = crop[np.isfinite(crop).all(axis=-1)]
        result.append(
            {
                "pixel": pixel,
                "xyz": np.median(valid, axis=0).tolist() if len(valid) else None,
                "valid_count": len(valid),
            }
        )
    return result

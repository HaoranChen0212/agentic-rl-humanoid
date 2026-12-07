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

"""Save GR00T inputs at the inference-client boundary without changing them."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from robots.g1_sim.channel import write_json


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _array_metadata(array: np.ndarray) -> dict:
    return {
        "shape": list(array.shape),
        "dtype": array.dtype.str,
        "array_sha256": _digest(array.tobytes(order="C")),
    }


class PolicyInputRecorder:
    """Record one client's request and preserve its return value and exceptions."""

    def __init__(self, client: Any, directory: Path, context: dict) -> None:
        self.client = client
        self.directory = directory
        self.context = context

    def get_action(self, observation: dict, options: dict | None = None) -> Any:
        """Save lossless inputs before invoking the original inference client.

        Args:
            observation: The unchanged video, state and language payload.
            options: Options forwarded unchanged to the inference client.

        Returns:
            The original client's return value, without copying or conversion.
        """
        self.directory.mkdir()
        manifest = {
            "schema": "g1_policy_input_v1",
            "boundary": "client_get_action_before_serialization",
            "context": self.context,
            "status": "prepared",
            "server_received": "not_verified",
            "server_preprocessing": "not_recorded",
            "options": options,
            "language": observation["language"],
            "video": {},
            "state": {},
        }
        manifest = json.loads(json.dumps(manifest, allow_nan=False))
        for index, (key, array) in enumerate(observation["video"].items()):
            if array.dtype != np.uint8 or array.ndim != 5 or array.shape[-1] != 3:
                raise ValueError("Expected uint8 RGB video with shape [B,T,H,W,3]")
            frames = []
            for batch in range(array.shape[0]):
                for time in range(array.shape[1]):
                    frame = array[batch, time]
                    name = f"video_{index:03d}_{batch:03d}_{time:03d}.png"
                    path = self.directory / name
                    Image.fromarray(frame).save(path)
                    frames.append(
                        {
                            "batch": batch,
                            "time": time,
                            "path": name,
                            "file_sha256": _digest(path.read_bytes()),
                        }
                    )
            manifest["video"][key] = {**_array_metadata(array), "frames": frames}
        state_arrays = {}
        for index, (key, array) in enumerate(observation["state"].items()):
            if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
                raise ValueError("Expected finite numeric state arrays")
            archive_key = f"state_{index:03d}"
            state_arrays[archive_key] = array
            manifest["state"][key] = {
                **_array_metadata(array),
                "archive_key": archive_key,
            }
        archive = self.directory / "state.npz"
        np.savez_compressed(archive, **state_arrays)
        manifest["state_archive_sha256"] = _digest(archive.read_bytes())
        path = self.directory / "request.json"
        # A failed write stops before inference; a prepared-only record does not confirm a response.
        write_json(path, manifest)
        try:
            result = self.client.get_action(observation, options=options)
        except Exception as exc:
            manifest.update(
                status="client_error", error_type=type(exc).__name__, error=str(exc)
            )
            write_json(path, manifest)
            raise
        manifest["status"] = "returned"
        write_json(path, manifest)
        return result


def read_policy_input(directory: Path) -> dict:
    """Verify a saved request and return metadata plus absolute image paths.

    Args:
        directory: A recorded query directory containing request.json.

    Returns:
        Verified request metadata; state values remain in the NPZ artifact.
    """
    directory = directory.resolve()
    manifest = json.loads((directory / "request.json").read_text())
    if manifest["schema"] != "g1_policy_input_v1":
        raise ValueError("Expected g1_policy_input_v1 request schema")
    for item in manifest["video"].values():
        array = np.empty(item["shape"], dtype=np.dtype(item["dtype"]))
        seen = set()
        for frame in item["frames"]:
            path = (directory / frame["path"]).resolve()
            if not path.is_relative_to(directory):
                raise ValueError("Expected policy image within its query directory")
            if _digest(path.read_bytes()) != frame["file_sha256"]:
                raise ValueError("Expected unchanged policy input PNG")
            key = (frame["batch"], frame["time"])
            if key in seen:
                raise ValueError("Expected unique video batch/time entries")
            seen.add(key)
            array[key] = np.asarray(Image.open(path))
            frame["path"] = str(path)
        if len(seen) != array.shape[0] * array.shape[1] or _array_metadata(array) != {
            key: item[key] for key in ("shape", "dtype", "array_sha256")
        }:
            raise ValueError("Expected all saved RGB pixels to match recorded video")
    archive = directory / "state.npz"
    if _digest(archive.read_bytes()) != manifest["state_archive_sha256"]:
        raise ValueError("Expected unchanged policy state archive")
    with np.load(archive, allow_pickle=False) as arrays:
        for item in manifest["state"].values():
            if _array_metadata(arrays[item["archive_key"]]) != {
                key: item[key] for key in ("shape", "dtype", "array_sha256")
            }:
                raise ValueError("Expected saved numeric state to match recorded input")
    return {
        **manifest,
        "record_path": str(directory / "request.json"),
        "integrity_checked": True,
    }

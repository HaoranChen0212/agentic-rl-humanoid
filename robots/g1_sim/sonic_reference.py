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

"""Edit motion references before SONIC's dynamic controller, never its PD targets."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class MotionReference:
    """Ten reference frames, in Isaac joint order and the current root frame."""

    positions: np.ndarray
    velocities: np.ndarray
    orientations: np.ndarray

    @classmethod
    def unpack(cls, values: np.ndarray) -> MotionReference:
        """Invert the trained temporal feature layout; positions are not columns 0:29."""
        values = np.asarray(values, dtype=np.float32)
        if values.size != 640 or not np.isfinite(values).all():
            raise ValueError("Expected 640 finite kinematic decoder values")
        window = values.reshape(10, 64)
        command = window[:, :58].copy().reshape(580)
        return cls(
            command[:290].reshape(10, 29),
            command[290:].reshape(10, 29),
            window[:, 58:].copy(),
        )

    def pack(self) -> np.ndarray:
        """Return the trained kinematic feature order for audits and round trips."""
        command = np.concatenate((self.positions.ravel(), self.velocities.ravel()))
        return np.concatenate((command.reshape(10, 58), self.orientations), axis=1)


def rotation_from_6d(values: np.ndarray) -> np.ndarray:
    """Project row-major first-two-column features onto valid rotation matrices."""
    columns = np.asarray(values, dtype=float).reshape(-1, 3, 2)
    x = columns[:, :, 0]
    nx = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(nx < 1e-6):
        raise ValueError("Reference orientation has a degenerate first column")
    x = x / nx
    y = columns[:, :, 1] - x * np.sum(x * columns[:, :, 1], axis=1, keepdims=True)
    ny = np.linalg.norm(y, axis=1, keepdims=True)
    if np.any(ny < 1e-6):
        raise ValueError("Reference orientation columns are collinear")
    y /= ny
    return np.stack((x, y, np.cross(x, y)), axis=-1)


class ReferenceCodec:
    """Use a parameter-matched kinematic decoder and the active SONIC encoder."""

    def __init__(self, policy: object, assets: Path, names: list[str]) -> None:
        import onnxruntime as ort

        manifest = json.loads((assets / "reference-manifest.json").read_text())
        paths = {
            "model_encoder": policy.encoder_model_path,
            "model_decoder": policy.decoder_model_path,
            "model_kinematic": assets / "model_kinematic.onnx",
            "observation_config": policy.models_dir / "observation_config.yaml",
        }
        for key, path in paths.items():
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            if digest != manifest[key + "_sha256"]:
                raise ValueError(f"Reference model mismatch: {key}")
        if list(manifest["joint_names"]) != list(names):
            raise ValueError("Reference and runtime joint order differ")
        if not np.allclose(manifest["reference_offsets_s"], np.arange(10) * 0.1):
            raise ValueError("Expected reference offsets 0..0.9 seconds at 0.1 s")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.kinematic = ort.InferenceSession(
            str(paths["model_kinematic"]), options, providers=["CPUExecutionProvider"]
        )
        self.encoder = ort.InferenceSession(
            str(paths["model_encoder"]), options, providers=["CPUExecutionProvider"]
        )
        self.layout = policy.layout
        self.manifest = manifest
        self.names = list(names)

    def decode(self, token: np.ndarray) -> MotionReference:
        """Decode the existing postprocessed VLA token without clipping or quantizing."""
        values = np.asarray(token, dtype=np.float32)
        if values.shape != (64,) or not np.isfinite(values).all():
            raise ValueError("Expected a finite, postprocessed 64-dimensional token")
        return MotionReference.unpack(
            self.kinematic.run(None, {"token": values[None]})[0]
        )

    def encode(self, reference: MotionReference) -> np.ndarray:
        """Encode the complete reference using the active G1 observation layout."""
        obs = np.zeros((1, self.layout.encoder_dimension), np.float32)
        terms = {
            "motion_joint_positions_10frame_step5": reference.positions,
            "motion_joint_velocities_10frame_step5": reference.velocities,
            "motion_anchor_orientation_10frame_step5": reference.orientations,
        }
        for name, values in terms.items():
            entry = self.layout.encoder_by_name[name]
            values = np.asarray(values, dtype=np.float32).ravel()
            if values.size != entry.dimension or not np.isfinite(values).all():
                raise ValueError(f"Invalid reference term {name}: {values.shape}")
            obs[0, entry.offset : entry.offset + entry.dimension] = values
        # The existing adapter encodes G1 mode with mode_id=0 in encoder_mode_4.
        return self.encoder.run(None, {"obs_dict": obs})[0].reshape(64)


class ReferenceTrajectory:
    """Sample one timestamped whole-body trajectory without repeating future windows."""

    def __init__(
        self,
        times: np.ndarray,
        positions: np.ndarray,
        root_quaternions: np.ndarray,
        velocities: np.ndarray | None = None,
    ) -> None:
        from scipy.interpolate import CubicHermiteSpline
        from scipy.spatial.transform import Rotation, Slerp

        times = np.asarray(times, dtype=float)
        positions = np.asarray(positions, dtype=float)
        quats = np.asarray(root_quaternions, dtype=float)
        if (
            times.ndim != 1
            or len(times) < 2
            or np.any(np.diff(times) <= 0)
            or positions.shape != (len(times), 29)
            or quats.shape != (len(times), 4)
            or not np.isfinite(np.r_[times, positions.ravel(), quats.ravel()]).all()
            or np.any(np.linalg.norm(quats, axis=1) < 1e-6)
        ):
            raise ValueError("Expected aligned, finite, increasing reference samples")
        self.times = times
        if velocities is None:
            velocities = np.gradient(positions, times, axis=0)
        else:
            velocities = np.asarray(velocities, dtype=float)
            if velocities.shape != positions.shape or not np.isfinite(velocities).all():
                raise ValueError(
                    "Expected finite velocities matching reference positions"
                )
        self.joints = CubicHermiteSpline(times, positions, velocities, axis=0)
        self.rotations = Slerp(times, Rotation.from_quat(quats[:, [1, 2, 3, 0]]))

    def sample(self, time_s: float, root_wxyz: list[float]) -> MotionReference:
        """Re-express world orientation in the measured root frame at each step."""
        from scipy.spatial.transform import Rotation

        offsets = time_s + np.arange(10) * 0.1
        times = np.clip(offsets, self.times[0], self.times[-1])
        positions = self.joints(times)
        velocities = self.joints(times, 1)
        velocities[(offsets < self.times[0]) | (offsets >= self.times[-1])] = 0
        current = Rotation.from_quat(np.asarray(root_wxyz)[[1, 2, 3, 0]])
        rotations = (current.inv() * self.rotations(times)).as_matrix()
        return MotionReference(
            positions, velocities, rotations[:, :, :2].reshape(10, 6)
        )


def edit_joint_trajectory(
    reference: MotionReference,
    root_wxyz: list[float],
    names: list[str],
    updates: dict[str, np.ndarray],
    steps: int,
    dt: float,
) -> ReferenceTrajectory:
    """Blend edited joints into decoded references, with consistent reference velocities."""
    from scipy.spatial.transform import Rotation, Slerp

    length = steps + 46
    times = np.arange(length) * dt
    source_times = np.arange(10) * 0.1
    q = np.column_stack(
        [np.interp(times, source_times, reference.positions[:, i]) for i in range(29)]
    )
    # Limit the edit onset; the dynamic controller retains ownership of PD targets.
    phase = np.clip(times / min(0.4, max(dt, steps * dt * 0.4)), 0, 1)
    blend = phase**3 * (10 - 15 * phase + 6 * phase**2)
    for name, values in updates.items():
        index = names.index(name)
        values = np.asarray(values, dtype=float)
        if values.shape != (steps + 1,) or not np.isfinite(values).all():
            raise ValueError(f"Expected {steps + 1} finite reference values: {name}")
        edited = np.interp(times, np.arange(steps + 1) * dt, values)
        q[:, index] += blend * (edited - q[:, index])
    root = Rotation.from_quat(np.asarray(root_wxyz)[[1, 2, 3, 0]])
    world = root * Rotation.from_matrix(rotation_from_6d(reference.orientations))
    quats = Slerp(source_times, world)(np.minimum(times, 0.9)).as_quat()
    return ReferenceTrajectory(times, q, quats[:, [3, 0, 1, 2]])

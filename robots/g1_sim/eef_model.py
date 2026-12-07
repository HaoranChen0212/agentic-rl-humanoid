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

"""Local command-response models with chronological calibration and abstention."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robots.g1_sim.root_motion import yaw_of
from robots.g1_sim.sonic_reference import MotionReference

MODEL_VERSION = "eef_calibrated_pose_v4"
POSE_SCALE = np.array([0.01] * 3 + [np.deg2rad(4)] * 3)
METHODS = ("constant", "affine", "kernel", "smooth_local", "smooth_wide")


def heading(state: dict) -> np.ndarray:
    """Return the body-heading rotation used for relative commands and outcomes."""
    angle = yaw_of(state["root_pose"][3:7])
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def pose_vector(state: dict, arm: str, xyz: list, quat: list) -> np.ndarray:
    """Express a pose relative to the measured starting wrist in six dimensions."""
    from scipy.spatial.transform import Rotation

    wrist = state["wrist_poses"][arm]
    initial = Rotation.from_quat(np.asarray(wrist[3:7])[[1, 2, 3, 0]])
    rotation = Rotation.from_quat(np.asarray(quat)[[1, 2, 3, 0]])
    body = heading(state).T
    return (
        np.r_[
            body @ (np.asarray(xyz) - wrist[:3]),
            body @ (rotation * initial.inv()).as_rotvec(),
        ]
        / POSE_SCALE
    )


def world_pose(state: dict, arm: str, vector: np.ndarray) -> tuple[list, list]:
    """Invert the local pose coordinates without changing the requested duration."""
    from scipy.spatial.transform import Rotation

    wrist = state["wrist_poses"][arm]
    delta = vector * POSE_SCALE
    body = heading(state)
    initial = Rotation.from_quat(np.asarray(wrist[3:7])[[1, 2, 3, 0]])
    rotation = Rotation.from_rotvec(body @ delta[3:]) * initial
    return (np.asarray(wrist[:3]) + body @ delta[:3]).tolist(), rotation.as_quat()[
        [3, 0, 1, 2]
    ].tolist()


def pose_errors(predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Return position distance in meters and geodesic orientation error in radians."""
    from scipy.spatial.transform import Rotation

    p, a = np.atleast_2d(predicted) * POSE_SCALE, np.atleast_2d(actual) * POSE_SCALE
    angles = (
        Rotation.from_rotvec(p[:, 3:]).inv() * Rotation.from_rotvec(a[:, 3:])
    ).magnitude()
    return np.c_[np.linalg.norm(p[:, :3] - a[:, :3], axis=1), angles]


def reference_features(context: dict) -> np.ndarray:
    """Validate and normalize the actual SONIC entry token and reference window."""
    token = np.asarray(context["token"], dtype=float)
    if token.shape != (64,) or not np.isfinite(token).all():
        raise ValueError("Expected a finite 64-dimensional reference token")
    ref = MotionReference.unpack(np.asarray(context["reference"]))
    return np.r_[
        token / (0.1 * np.sqrt(64)),
        ref.positions.ravel() / (0.2 * np.sqrt(290)),
        ref.velocities.ravel() / np.sqrt(290),
        ref.orientations.ravel() / (0.3 * np.sqrt(60)),
    ]


@dataclass
class LocalModel:
    """Fit a constant, affine, or kernel residual to measured command-response pairs."""

    method: str
    x: np.ndarray
    y: np.ndarray

    def __post_init__(self) -> None:
        self.center = self.x.mean(axis=0)
        residual = self.y - self.x
        self.mean = residual.mean(axis=0)
        design = np.c_[np.ones(len(self.x)), self.x - self.center]
        self.information = np.linalg.inv(
            design.T @ design + np.diag([1e-6] + [0.05] * 6)
        )
        if self.method == "affine":
            self.coefficients = self.information @ design.T @ residual
        elif self.method == "kernel":
            kernel = self._kernel(self.x, self.x)
            self.coefficients = np.linalg.solve(
                kernel + 0.05 * np.eye(len(self.x)), residual - self.mean
            )
        elif self.method not in {"constant", "smooth_local", "smooth_wide"}:
            raise ValueError("Expected a supported EEF residual model")

    @staticmethod
    def _kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.exp(-np.sum((a[:, None] - b[None, :]) ** 2, axis=2) / 2)

    def predict(self, commands: np.ndarray) -> np.ndarray:
        """Predict actual local poses for the supplied commands."""
        commands = np.atleast_2d(commands)
        residual = self.mean
        if self.method == "affine":
            residual = (
                np.c_[np.ones(len(commands)), commands - self.center]
                @ self.coefficients
            )
        elif self.method == "kernel":
            residual = self.mean + self._kernel(commands, self.x) @ self.coefficients
        elif self.method.startswith("smooth_"):
            length = 0.5 if self.method == "smooth_local" else 1.0
            distance = np.sum((commands[:, None] - self.x) ** 2, axis=2)
            weights = np.exp(
                -(distance - distance.min(axis=1, keepdims=True)) / (2 * length**2)
            )
            weights /= weights.sum(axis=1, keepdims=True)
            residual = weights @ (self.y - self.x)
        return commands + residual

    def leverage(self, command: np.ndarray) -> float:
        """Measure how weakly the local commands constrain this query."""
        row = np.r_[1, command - self.center]
        return float(row @ self.information @ row)


def _score(errors: np.ndarray) -> float:
    return float(np.mean(np.sum((errors / [0.002, np.deg2rad(1)]) ** 2, axis=1)))


def propose(
    x: np.ndarray, y: np.ndarray, desired: np.ndarray, context_distance: float
) -> dict:
    """Select a forward model and admit a correction only within calibrated support.

    The latest local records calibrate prediction error and are excluded from all
    fits and model selection. Bounds are empirical, not distribution-free promises.
    """
    n = len(x)
    report = {
        "model_version": MODEL_VERSION,
        "command": desired.tolist(),
        "predicted_direct": None,
        "predicted_actual": None,
        "reason": "insufficient_calibrated_support",
        "training_count": 0,
        "calibration_count": 0,
        "accepted": False,
        "bound_kind": "held_out_empirical_error",
        "pose_error_units": ["m", "rad"],
    }
    if n < 12:
        return report
    calibration_count = max(4, min(10, n // 5))
    tx, ty = x[:-calibration_count], y[:-calibration_count]
    cx, cy = x[-calibration_count:], y[-calibration_count:]
    report.update(training_count=len(tx), calibration_count=calibration_count)
    selection_weights = np.exp(-np.sum((tx - desired) ** 2, axis=1) / (2 * 0.5**2))

    def selection_score(errors: np.ndarray) -> float:
        losses = np.sum((errors / [0.002, np.deg2rad(1)]) ** 2, axis=1)
        return float(np.average(losses, weights=selection_weights))

    scores = {}
    for method in METHODS:
        predictions = []
        for i in range(len(tx)):
            keep = np.arange(len(tx)) != i
            predictions.append(LocalModel(method, tx[keep], ty[keep]).predict(tx[i])[0])
        scores[method] = selection_score(pose_errors(np.asarray(predictions), ty))
    baseline_score = selection_score(pose_errors(tx, ty))
    method = min(scores, key=scores.get)
    model = LocalModel(method, tx, ty)
    direct = model.predict(desired)[0]
    calibration_predictions = model.predict(cx)
    validation_errors = pose_errors(calibration_predictions, cy)
    radius = np.maximum(validation_errors.max(axis=0), [0.0005, np.deg2rad(0.25)])
    report.update(
        method=method,
        selection_scores=scores,
        direct_selection_score=baseline_score,
        calibration_errors=validation_errors.tolist(),
        calibration_radius=radius.tolist(),
        predicted_direct=direct.tolist(),
        predicted_actual=direct.tolist(),
        position_uncertainty_region="empirical_axis_residual_envelope",
    )
    if scores[method] >= baseline_score * 0.9:
        report["reason"] = "prediction_not_better_than_direct"
        return report
    if np.linalg.matrix_rank(tx - tx.mean(axis=0), tol=0.02) < 6:
        report["reason"] = "insufficient_command_coverage"
        return report
    low, high = tx.min(axis=0), tx.max(axis=0)
    if np.any(desired < low - 0.05) or np.any(desired > high + 0.05):
        report["reason"] = "goal_outside_command_support"
        return report
    # The calibration set establishes a local scale; leverage inflates uncertainty
    # for commands with less training support, and state mismatch never reduces it.

    def calibration_neighbors(command: np.ndarray) -> tuple[np.ndarray, float]:
        distances = np.linalg.norm(cx - command, axis=1)
        cutoff = np.sort(distances)[min(2, len(cx) - 1)]
        # Select calibration neighbors by command geometry only, including ties.
        local = distances <= cutoff + 1e-8
        calibration_leverage = max(model.leverage(c) for c in cx[local])
        scale = max(1.0, np.sqrt(model.leverage(command) / calibration_leverage))
        return local, scale * (1 + 4 * context_distance)

    def uncertainty(command: np.ndarray) -> np.ndarray:
        local, scale = calibration_neighbors(command)
        local_radius = np.maximum(
            validation_errors[local].max(axis=0), [0.0005, np.deg2rad(0.25)]
        )
        return local_radius * scale

    def position_bounds(command: np.ndarray) -> tuple[float, float]:
        local, scale = calibration_neighbors(command)
        residuals = (cy[local, :3] - calibration_predictions[local, :3]) * POSE_SCALE[
            :3
        ]
        # Preserve measured error directions. A large lateral residual does not
        # imply an equally large uncertainty along the commanded approach axis.
        low = (np.minimum(residuals.min(axis=0), 0) - 0.0005) * scale
        high = (np.maximum(residuals.max(axis=0), 0) + 0.0005) * scale
        error = (model.predict(command)[0, :3] - desired[:3]) * POSE_SCALE[:3]
        lower, upper = error + low, error + high
        closest = np.maximum(lower, 0) + np.minimum(upper, 0)
        farthest = np.maximum(np.abs(lower), np.abs(upper))
        return float(np.linalg.norm(closest)), float(np.linalg.norm(farthest))

    baseline_error = pose_errors(direct, desired)[0]
    baseline_lower = np.maximum(0, baseline_error - uncertainty(desired))
    baseline_lower[0] = position_bounds(desired)[0]
    report.update(
        predicted_direct_error=baseline_error.tolist(),
        direct_error_lower=baseline_lower.tolist(),
        direct_prediction_uncertainty=uncertainty(desired).tolist(),
    )
    jacobian = np.column_stack(
        [
            (
                model.predict(desired + np.eye(6)[i] * 0.01)[0]
                - model.predict(desired - np.eye(6)[i] * 0.01)[0]
            )
            / 0.02
            for i in range(6)
        ]
    )
    singular = np.linalg.svd(jacobian, compute_uv=False)
    report["response_jacobian_singular_values"] = singular.tolist()
    if singular[0] > 3:
        report["reason"] = "unreliable_response_jacobian"
        return report
    # Damping prevents weakly controllable pose directions from amplifying noise.
    correction = np.linalg.solve(
        jacobian.T @ jacobian + 0.01 * np.eye(6), jacobian.T @ (desired - direct)
    )
    correction[:3] *= min(1.0, 0.8 / max(np.linalg.norm(correction[:3]), 1e-12))
    correction[3:] *= min(1.0, 0.75 / max(np.linalg.norm(correction[3:]), 1e-12))
    proposals = [
        (desired + correction * fraction, "inverse_model", fraction, None)
        for fraction in (0.25, 0.5, 0.75, 1.0)
    ]
    outcome_errors = pose_errors(ty, desired)
    closest = np.argsort(
        np.sum((outcome_errors / [0.002, np.deg2rad(1)]) ** 2, axis=1)
    )[:4]
    for index in closest:
        delta = tx[index] - desired
        delta[:3] *= min(1.0, 0.8 / max(np.linalg.norm(delta[:3]), 1e-12))
        delta[3:] *= min(1.0, 0.75 / max(np.linalg.norm(delta[3:]), 1e-12))
        proposals.append((desired + delta, "measured_command", None, int(index)))
    candidates = []
    for command, source, fraction, index in proposals:
        if np.any(command < low - 0.05) or np.any(command > high + 0.05):
            continue
        actual = model.predict(command)[0]
        upper = pose_errors(actual, desired)[0] + uncertainty(command)
        upper[0] = position_bounds(command)[1]
        # Require both position and orientation to improve beyond their error bars.
        accepted = bool(np.all(upper + [0.00025, np.deg2rad(0.1)] < baseline_lower))
        candidates.append(
            {
                "fraction": fraction,
                "source": source,
                "training_index": index,
                "command": command.tolist(),
                "predicted_actual": actual.tolist(),
                "error_upper": upper.tolist(),
                "prediction_uncertainty": uncertainty(command).tolist(),
                "accepted": accepted,
            }
        )
    report["candidates"] = candidates
    admitted = [c for c in candidates if c["accepted"]]
    if not admitted:
        report["reason"] = "improvement_not_supported"
        return report
    best = min(admitted, key=lambda c: _score(np.asarray([c["error_upper"]])))
    report.update(
        command=best["command"],
        predicted_actual=best["predicted_actual"],
        selected_error_upper=best["error_upper"],
        selected_source=best["source"],
        accepted=True,
        reason="calibrated_pose_improvement",
    )
    return report

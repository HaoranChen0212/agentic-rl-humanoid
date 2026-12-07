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

"""Bounded pose-conditioned command compensation using measured arrival feedback."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from robots.g1_sim.channel import write_json
from robots.g1_sim.root_motion import ARM_NAMES, WAIST_NAMES, wrap, yaw_of


def _clip(vector: np.ndarray, radius: float) -> np.ndarray:
    return vector * min(1.0, radius / max(float(np.linalg.norm(vector)), 1e-12))


def _heading(state: dict) -> np.ndarray:
    angle = yaw_of(state["root_pose"][3:7])
    return np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )


def response_features(
    state: dict, arm: str, target: list[float], steps: int, continuous: bool
) -> np.ndarray:
    """Describe the posture, command and hand state in heading-relative coordinates."""
    heading = _heading(state)
    wrist = np.asarray(state["wrist_poses"][arm][:3])
    q = [state["joint_positions"][n] for n in ARM_NAMES if n.startswith(arm)]
    waist = [state["joint_positions"][n] for n in WAIST_NAMES]
    return np.r_[
        np.asarray(q) / 0.6,
        np.asarray(waist) / 0.25,
        heading.T @ (wrist - state["root_pose"][:3]) / 0.15,
        heading.T @ (np.asarray(target) - wrist) / 0.05,
        steps / 120,
        state["hand_commands"][arm] * 3,
        float(continuous) * 3,
    ]


def estimate_bias(
    state: dict,
    arm: str,
    target: list[float],
    steps: int,
    continuous: bool,
    profile: dict | None = None,
) -> dict:
    """Use a small local residual prior only for supported, consistent neighbours."""
    if profile is None:
        path = Path(__file__).with_name("controller_response.json")
        profile = json.loads(path.read_text())
    version = hashlib.sha256(
        Path(__file__).with_name("reference_control.py").read_bytes()
    ).hexdigest()
    empty = {
        "offset_m": [0.0, 0.0, 0.0],
        "neighbours": 0,
        "reason": "outside_validated_support",
    }
    if profile["reference_controller_sha256"] != version:
        return {**empty, "reason": "controller_changed"}
    feature = response_features(state, arm, target, steps, continuous)
    candidates = [
        (np.linalg.norm(np.asarray(r["features"]) - feature), r)
        for r in profile["records"]
        if r["arm"] == arm
    ]
    nearby = [(d, r) for d, r in sorted(candidates, key=lambda p: p[0])[:7] if d < 2.5]
    if len(nearby) < 3:
        return empty
    residuals = np.asarray([r["residual_body_m"] for _, r in nearby])
    median = np.median(residuals, axis=0)
    scatter = float(np.median(np.linalg.norm(residuals - median, axis=1)))
    if scatter > 0.012:
        return {**empty, "reason": "inconsistent_neighbours", "scatter_m": scatter}
    bias = _clip(_heading(state) @ median * 0.5, 0.008)
    return {
        "offset_m": bias.tolist(),
        "predicted_tracking_residual_m": (-_heading(state) @ median).tolist(),
        "neighbours": len(nearby),
        "scatter_m": scatter,
        "reason": "bounded_local_prior",
        "evidence": [r["evidence"] for _, r in nearby],
    }


def _publish(path: Path, report: dict) -> dict:
    """Keep full traces on disk and return command/error summaries plus live state."""
    write_json(path, report)
    compact = {
        key: value for key, value in report.items() if key not in {"initial", "rounds"}
    }
    compact["rounds"] = [
        {
            **{
                key: value
                for key, value in row.items()
                if key not in {"before", "result"}
            },
            "executed_steps": row["result"]["executed_steps"],
            "control_stop_reason": row["result"].get("stop_reason"),
            "balance": row["result"].get("balance"),
            "action_directory": row["result"].get("action_directory"),
            "action_directories": row["result"].get("action_directories"),
        }
        for row in report["rounds"]
    ]
    compact["images"] = (
        report["rounds"][-1]["result"].get("images", {}) if report["rounds"] else {}
    )
    return {**compact, "report_path": str(path)}


def reach_eef(
    session: object,
    arm: str,
    xyz: list[float],
    quat_wxyz: list[float] | None,
    max_steps: int,
    position_tolerance_m: float,
    rotation_tolerance_deg: float,
    max_compensation_m: float,
) -> dict:
    """Keep the desired wrist pose fixed while adapting bounded command offsets."""
    from scipy.spatial.transform import Rotation

    initial = session.state()
    if (
        session.controller_mode != "reference"
        or arm not in {"left", "right"}
        or type(max_steps) is not int
        or not 120 <= max_steps <= 600
        or not 0.003 <= position_tolerance_m <= 0.03
        or not 1 <= rotation_tolerance_deg <= 15
        or not 0 <= max_compensation_m <= 0.04
    ):
        raise ValueError(
            "Expected reference mode, left/right, 120..600 steps and bounded reach tolerances"
        )
    target = np.asarray(xyz, dtype=float)
    start = np.asarray(initial["wrist_poses"][arm])
    quat = np.asarray(start[3:7] if quat_wxyz is None else quat_wxyz, dtype=float)
    if (
        target.shape != (3,)
        or quat.shape != (4,)
        or not np.isfinite(np.r_[target, quat]).all()
        or abs(np.linalg.norm(quat) - 1) > 0.01
        or np.linalg.norm(target - start[:3]) > 0.12
    ):
        raise ValueError(
            "Expected finite xyz within 0.12 m and normalized wxyz orientation"
        )
    desired_rotation = Rotation.from_quat(quat[[1, 2, 3, 0]])
    start_rotation = Rotation.from_quat(start[[4, 5, 6, 3]])
    if (desired_rotation * start_rotation.inv()).magnitude() > np.deg2rad(30):
        raise ValueError("Expected desired wrist rotation within 30 degrees")
    prior = estimate_bias(
        initial, arm, target.tolist(), 120, session.reference_continuation is not None
    )
    bias = _clip(np.asarray(prior["offset_m"]), max_compensation_m)
    rotation_bias = np.zeros(3)
    used, stalled = 0, 0
    rounds = []
    reason = "step_budget"
    best = float("inf")
    while used < max_steps and session.slot.active:
        current = session.state()
        pose = np.asarray(current["wrist_poses"][arm])
        rotation = Rotation.from_quat(pose[[4, 5, 6, 3]])
        error = target - pose[:3]
        angle_error = (desired_rotation * rotation.inv()).as_rotvec()
        distance, angle = (
            float(np.linalg.norm(error)),
            float(np.linalg.norm(angle_error)),
        )
        if distance <= position_tolerance_m and angle <= np.deg2rad(
            rotation_tolerance_deg
        ):
            reason = "reached"
            break
        if max_steps - used < 20:
            break
        command = target + bias
        if np.linalg.norm(command - pose[:3]) > 0.15:
            reason = "command_limit"
            break
        command_rotation = Rotation.from_rotvec(rotation_bias) * desired_rotation
        if (command_rotation * rotation.inv()).magnitude() > np.deg2rad(45):
            reason = "orientation_limit"
            break
        q = command_rotation.as_quat()[[3, 0, 1, 2]].tolist()
        duration = min(120 if not rounds else 100, max_steps - used)
        result = session.move_eef_to(arm, command.tolist(), q, duration)
        used += result["executed_steps"]
        actual = np.asarray(result["state"]["wrist_poses"][arm])
        residual = target - actual[:3]
        angular = (
            desired_rotation * Rotation.from_quat(actual[[4, 5, 6, 3]]).inv()
        ).as_rotvec()
        score = float(np.linalg.norm(residual) + 0.1 * np.linalg.norm(angular))
        rounds.append(
            {
                "desired_xyz": target.tolist(),
                "command_xyz": command.tolist(),
                "command_quat_wxyz": q,
                "offset_m": bias.tolist(),
                "before": current,
                "result": result,
                "desired_position_error_m": float(np.linalg.norm(residual)),
                "desired_rotation_error_deg": float(
                    np.rad2deg(np.linalg.norm(angular))
                ),
            }
        )
        if result["state"]["fall"] or result.get("balance", {}).get("stop_reason"):
            reason = "stability_guard"
            break
        if not result["executed_steps"]:
            reason = "no_execution"
            break
        if not session.slot.active:
            reason = "native_terminal"
            break
        stalled = stalled + 1 if score >= best - 0.001 else 0
        best = min(best, score)
        if stalled >= 2:
            reason = "no_progress"
            break
        bias = _clip(bias + 0.65 * residual, max_compensation_m)
        rotation_bias = _clip(rotation_bias + 0.5 * angular, np.deg2rad(8))
    final = session.state()
    actual = np.asarray(final["wrist_poses"][arm])
    position_error = float(np.linalg.norm(target - actual[:3]))
    rotation_error = float(
        np.rad2deg(
            (
                desired_rotation * Rotation.from_quat(actual[[4, 5, 6, 3]]).inv()
            ).magnitude()
        )
    )
    reached = (
        position_error <= position_tolerance_m
        and rotation_error <= rotation_tolerance_deg
        and not final["fall"]
        and reason != "stability_guard"
    )
    report = {
        "schema": "g1_reach_eef_v1",
        "desired_xyz": target.tolist(),
        "desired_quat_wxyz": quat.tolist(),
        "initial": initial,
        "prior": prior,
        "rounds": rounds,
        "executed_steps": used,
        "target_reached": reached,
        "achieved_position_error_m": position_error,
        "achieved_rotation_error_deg": rotation_error,
        "stop_reason": "reached" if reached else reason,
        "state": final,
        "control_mode": "sonic_reference_tracking",
        "post_decoder_overrides": False,
        "max_compensation_m": max_compensation_m,
        "collision_checked": False,
    }
    path = session.run_dir / f"reach-eef-{initial['steps']:06d}.json"
    return _publish(path, report)


def reach_root(
    session: object,
    offset_xy: list[float],
    yaw_deg: float,
    frame: str,
    max_steps: int,
    position_tolerance_m: float,
    max_compensation_m: float,
) -> dict:
    """Adapt planar goal bias between native root-feedback segments."""
    from robots.g1_sim.root_motion import validate_request

    validate_request(offset_xy, yaw_deg, frame, "hold", max_steps, 0.1)
    if (
        session.controller_mode != "reference"
        or max_steps < 300
        or not 0.01 <= position_tolerance_m <= 0.05
        or not 0 <= max_compensation_m <= 0.06
    ):
        raise ValueError(
            "Expected reference mode, 300..600 steps and bounded root tolerances"
        )
    initial = session.state()
    target = np.asarray(initial["root_pose"][:2]) + (
        _heading(initial)[:2, :2] @ offset_xy if frame == "body" else offset_xy
    )
    desired_yaw = yaw_of(initial["root_pose"][3:7]) + np.deg2rad(yaw_deg)
    bias, rounds, used = np.zeros(2), [], 0
    speed_limit = 0.1
    best, stalled, reason = float("inf"), 0, "step_budget"
    while max_steps - used >= 100 and session.slot.active:
        current = session.state()
        error = target - current["root_pose"][:2]
        yaw_error = wrap(desired_yaw - yaw_of(current["root_pose"][3:7]))
        if (
            np.linalg.norm(error) <= position_tolerance_m
            and abs(yaw_error) <= np.deg2rad(5)
            and np.linalg.norm(current["root_velocity"][:2]) <= 0.04
            and abs(current["root_velocity"][5]) <= 0.08
        ):
            reason = "reached"
            break
        command = error + bias
        if np.linalg.norm(command) > 0.5 or abs(yaw_error) > np.deg2rad(30):
            reason = "command_limit"
            break
        result = session.move_root(
            command.tolist(),
            float(np.rad2deg(yaw_error)),
            "world",
            "hold",
            max_steps - used if max_steps - used <= 400 else 240,
            speed_limit,
        )
        used += result["executed_steps"]
        residual = target - result["state"]["root_pose"][:2]
        distance = float(np.linalg.norm(residual))
        rounds.append(
            {
                "before": current,
                "desired_xy": target.tolist(),
                "command_offset_xy": command.tolist(),
                "speed_limit_m_s": speed_limit,
                "offset_m": bias.tolist(),
                "desired_position_error_m": distance,
                "result": result,
            }
        )
        if result["state"]["fall"] or result.get("stop_reason") in {
            "stability_guard",
            "nonfinite_state",
            "motion_guard",
        }:
            reason = "stability_guard"
            break
        if not result["executed_steps"]:
            reason = "no_execution"
            break
        stalled = stalled + 1 if distance >= best - 0.003 else 0
        best = min(best, distance)
        if stalled >= 2:
            reason = "no_progress"
            break
        if np.linalg.norm(error) - distance < 0.3 * np.linalg.norm(error):
            speed_limit = min(0.2, speed_limit + 0.05)
        bias = _clip(bias + 0.6 * residual, max_compensation_m)
    final = session.state()
    error = float(np.linalg.norm(target - final["root_pose"][:2]))
    yaw_error = float(
        np.rad2deg(abs(wrap(desired_yaw - yaw_of(final["root_pose"][3:7]))))
    )
    reached = (
        error <= position_tolerance_m
        and yaw_error <= 5
        and np.linalg.norm(final["root_velocity"][:2]) <= 0.04
        and abs(final["root_velocity"][5]) <= 0.08
        and not final["fall"]
        and reason != "stability_guard"
    )
    report = {
        "schema": "g1_reach_root_v1",
        "initial": initial,
        "desired_xy": target.tolist(),
        "desired_yaw_rad": float(desired_yaw),
        "rounds": rounds,
        "executed_steps": used,
        "target_reached": reached,
        "achieved_position_error_m": error,
        "achieved_yaw_error_deg": yaw_error,
        "stop_reason": "reached" if reached else reason,
        "state": final,
        "control_mode": "sonic_reference_tracking",
        "post_decoder_overrides": False,
        "collision_checked": False,
    }
    path = session.run_dir / f"reach-root-{initial['steps']:06d}.json"
    return _publish(path, report)

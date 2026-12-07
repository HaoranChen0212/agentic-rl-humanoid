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

"""Measure contiguous recorded motion without advancing the simulator."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _vector(value: Any, length: int, label: str) -> list[float]:
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
    ):
        raise ValueError(f"Expected {length} finite numbers for {label}")
    return value


def _unit_quaternion(pose: list[float]) -> list[float]:
    norm = math.hypot(*pose[3:7])
    if norm == 0:
        raise ValueError("Expected a nonzero pose quaternion")
    return [v / norm for v in pose[3:7]]


def _pose_motion(poses: list[list[float]]) -> dict:
    start, end = poses[0], poses[-1]
    origin = _unit_quaternion(start)
    angles = []
    for pose in poses:
        dot = sum(a * b for a, b in zip(origin, _unit_quaternion(pose), strict=True))
        angles.append(math.degrees(2 * math.acos(min(1.0, abs(dot)))))
    return {
        "start_xyz_m": start[:3],
        "end_xyz_m": end[:3],
        "delta_xyz_m": [end[i] - start[i] for i in range(3)],
        "max_displacement_m": max(math.dist(start[:3], pose[:3]) for pose in poses),
        "max_rotation_deg": max(angles),
        "origin_height_change_range_m": [
            min(pose[2] - start[2] for pose in poses),
            max(pose[2] - start[2] for pose in poses),
        ],
    }


def measure_task1_motion_window(
    trace_path: str,
    start_frame: int,
    end_frame: int,
    arm: str = "right",
    joint_names: list[str] | None = None,
) -> dict:
    """Measure an inclusive same-attempt JSONL state window.

    Args:
        trace_path: Saved trajectory.jsonl or action steps.jsonl file.
        start_frame: First control frame and displacement reference.
        end_frame: Last control frame, inclusive.
        arm: Wrist and hand to measure.
        joint_names: Optional measured joints to summarize in radians.

    Returns:
        Source hash, frame identity, and measured motion without a pass/fail gate.
    """
    if (
        type(start_frame) is not int
        or type(end_frame) is not int
        or start_frame < 0
        or end_frame < start_frame
    ):
        raise ValueError("Expected nonnegative integer start_frame <= end_frame")
    if arm not in {"left", "right"}:
        raise ValueError("Expected left or right arm")
    joints = [] if joint_names is None else joint_names
    if not isinstance(joints, list) or any(
        not isinstance(n, str) or not n for n in joints
    ):
        raise ValueError("Expected joint_names to be a list of nonempty strings")
    if len(set(joints)) != len(joints):
        raise ValueError("Expected unique joint_names")
    path = Path(trace_path).expanduser().resolve()
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ino,
    ):
        raise ValueError("Expected an unchanged trace during measurement")
    states = []
    for number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict) or not isinstance(record.get("state"), dict):
            raise ValueError(f"Expected a state object on trace line {number}")
        state = record["state"]
        if type(state.get("steps")) is not int:
            raise ValueError(f"Expected integer state.steps on trace line {number}")
        if start_frame <= state["steps"] <= end_frame:
            states.append(state)
    if len(states) != end_frame - start_frame + 1 or any(
        s["steps"] != start_frame + i for i, s in enumerate(states)
    ):
        raise ValueError("Expected every requested frame exactly once and in order")
    identity = {key: states[0].get(key) for key in ("pid", "episode", "row")}
    if any(type(v) is not int or v < 0 for v in identity.values()):
        raise ValueError("Expected nonnegative integer pid, episode and row")
    root, wrist, objects, root_speeds, object_speeds, tilts, hands = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    joint_values: dict[str, list[float]] = {name: [] for name in joints}
    for state in states:
        if any(
            type(state.get(key)) is not int or state[key] != value
            for key, value in identity.items()
        ):
            raise ValueError("Expected a single pid/episode/row throughout the window")
        root.append(_vector(state["root_pose"], 7, "root_pose"))
        wrist.append(_vector(state["wrist_poses"][arm], 7, "wrist pose"))
        obj = _vector(state["rigid_states"]["object"], 13, "object state")
        objects.append(obj[:7])
        velocity = _vector(state["root_velocity"], 6, "root_velocity")
        root_speeds.append(math.hypot(*velocity[:3]))
        object_speeds.append(math.hypot(*obj[7:10]))
        quat = _unit_quaternion(root[-1])
        tilts.append(
            math.degrees(
                math.acos(max(-1.0, min(1.0, 1 - 2 * (quat[1] ** 2 + quat[2] ** 2))))
            )
        )
        hand = state["hand_commands"][arm]
        if (
            type(hand) not in (int, float)
            or not math.isfinite(hand)
            or not 0 <= hand <= 1
        ):
            raise ValueError("Expected a finite hand command between zero and one")
        hands.append(hand)
        for key in ("fall", "native_success"):
            if state.get(key) is not None and type(state[key]) is not bool:
                raise ValueError(f"Expected boolean or null state.{key}")
        for name in joints:
            value = state["joint_positions"].get(name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Expected finite measured joint {name}")
            joint_values[name].append(value)
    return {
        "schema": "task1_motion_window_v1",
        "artifact": {
            "path": str(path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
        },
        "session": identity,
        "frame_range": [start_frame, end_frame],
        "sample_count": len(states),
        "displacement_reference_frame": start_frame,
        "coordinate_frame": "world",
        "arm": arm,
        "root": {
            **_pose_motion(root),
            "max_tilt_deg": max(tilts),
            "max_speed_m_s": max(root_speeds),
        },
        "eef": _pose_motion(wrist),
        "object_origin": {**_pose_motion(objects), "max_speed_m_s": max(object_speeds)},
        "joints": {
            name: {
                "start_rad": v[0],
                "end_rad": v[-1],
                "delta_rad": v[-1] - v[0],
                "range_rad": [min(v), max(v)],
            }
            for name, v in joint_values.items()
        },
        "hand": {
            "start_command": hands[0],
            "end_command": hands[-1],
            "closure_transitions_within_window": sum(
                a >= 0.5 > b for a, b in zip(hands, hands[1:])
            ),
            "reopen_transitions_within_window": sum(
                a < 0.5 <= b for a, b in zip(hands, hands[1:])
            ),
        },
        "outcomes": {
            key: {
                "true_frames": sum(s.get(key) is True for s in states),
                "false_frames": sum(s.get(key) is False for s in states),
                "unknown_frames": sum(s.get(key) is None for s in states),
            }
            for key in ("fall", "native_success")
        },
        "measurement_source": "saved_simulator_states",
        "interpretation": "All displacements use the first selected frame. Object-origin height can change through rotation. Measurements do not verify contact, grasp retention, causality, or task success.",
    }

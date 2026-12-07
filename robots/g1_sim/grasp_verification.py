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

"""Measure first-closure lift retention from actual intervention step traces."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def verify_first_grasp(
    anchor: dict, calls: list[dict], arm: str = "right", *, retained: bool = False
) -> dict:
    """Check continuous measured motion; contact still requires planner review."""
    from scipy.spatial.transform import Rotation

    states = [anchor]
    paths = []
    for call in calls:
        result = call["result"]
        count = result.get("executed_steps", 0)
        if not count:
            continue
        directories = result.get("action_directories")
        if directories is None:
            directories = [result["action_directory"]]
        if not isinstance(directories, list) or not directories:
            raise ValueError("Missing executed-step evidence directories")
        records = []
        for directory in directories:
            path = Path(directory) / "steps.jsonl"
            resolved = str(path.resolve())
            if resolved in paths:
                raise ValueError("Duplicate executed-step evidence directory")
            part = [
                json.loads(line)
                for line in path.read_text().splitlines()
                if line.strip()
            ]
            if not part:
                raise ValueError("Missing executed-step evidence")
            records.extend(part)
            paths.append(resolved)
        if len(records) != count:
            raise ValueError("Missing executed-step evidence")
        for key in ("steps", "wrist_poses", "rigid_states", "hand_commands"):
            if records[-1]["state"][key] != result["state"][key]:
                raise ValueError("Trace endpoint differs from tool result")
        states.extend(row["state"] for row in records)
    identity = tuple(anchor[k] for k in ("pid", "episode", "row"))
    for before, after in zip(states, states[1:]):
        if (
            tuple(after[k] for k in ("pid", "episode", "row")) != identity
            or after["steps"] != before["steps"] + 1
        ):
            raise ValueError(
                "Expected contiguous same-attempt evidence after restoration"
            )
    closures = [
        i
        for i in range(1, len(states))
        if states[i - 1]["hand_commands"][arm] >= 0.5 > states[i]["hand_commands"][arm]
    ]
    report = {
        "passed": False,
        "observed_closures": len(closures),
        "frame": states[-1]["steps"],
        "trace_paths": paths,
        "interpretation": "Measured retained-lift proxy; visual review required",
    }
    report["mode"] = "retained_grasp" if retained else "first_closure"
    if retained and (
        anchor["hand_commands"][arm] >= 0.5 or closures or len(states) < 41
    ):
        return {
            **report,
            "reasons": [
                "expected_closed_anchor_and_40_contiguous_frames_without_regrasp"
            ],
        }
    if not retained and len(closures) != 1:
        return {**report, "reasons": ["expected_exactly_one_closure"]}
    first = 0 if retained else closures[0]
    baseline_state = anchor if retained else states[first - 1]
    baseline = baseline_state["rigid_states"]["object"][2]
    after = states[first:]
    tail = after[-40:]

    def relative(state):
        wrist = state["wrist_poses"][arm]
        rotation = Rotation.from_quat([*wrist[4:7], wrist[3]])
        return rotation.inv().apply(
            np.array(state["rigid_states"]["object"][:3]) - wrist[:3]
        )

    def body_metrics(state):
        quat = np.array(state["root_pose"][3:7], dtype=float)
        quat /= np.linalg.norm(quat)
        tilt = math.degrees(
            math.acos(float(np.clip(1 - 2 * (quat[1] ** 2 + quat[2] ** 2), -1, 1)))
        )
        return {
            "tilt_deg": tilt,
            "root_displacement_m": math.dist(
                baseline_state["root_pose"][:3], state["root_pose"][:3]
            ),
            "root_speed_m_s": float(np.linalg.norm(state["root_velocity"][:3])),
        }

    limits = {"tilt_deg": 10.0, "root_displacement_m": 0.03, "root_speed_m_s": 0.08}
    body = [body_metrics(s) for s in after]

    def stable(metrics):
        return all(metrics[key] <= limit for key, limit in limits.items())

    first_raised = next(
        (
            i
            for i, s in enumerate(after)
            if s["rigid_states"]["object"][2] - baseline >= 0.03
        ),
        len(after),
    )
    raised = after if retained else after[first_raised:]
    reference = relative(raised[0]) if raised else relative(after[0])
    follow = (
        max(float(np.linalg.norm(relative(s) - reference)) for s in raised)
        if raised
        else None
    )
    drift = max(float(np.linalg.norm(relative(s) - relative(tail[0]))) for s in tail)
    checks = {
        "no_reopen": all(s["hand_commands"][arm] < 0.5 for s in after),
        "sustained_lift": len(tail) == 40
        and all(s["rigid_states"]["object"][2] - baseline >= 0.03 for s in tail),
        "object_follows_hand": follow is not None and follow <= 0.025,
        "no_drop_after_lift": bool(raised)
        and all(s["rigid_states"]["object"][2] - baseline >= 0.02 for s in raised),
        "retained_during_hold": drift <= 0.015,
        "no_fall": all(not s["fall"] for s in after),
        "body_stable": len(tail) == 40 and all(stable(m) for m in body[-40:]),
    }
    if retained:
        # Retention is a separate phase contract; closure/lift criteria remain unchanged.
        checks.pop("sustained_lift")
        checks.pop("no_drop_after_lift")
        checks["continuous_retention"] = follow is not None and follow <= 0.015
        from scipy.spatial.transform import Rotation

        def relative_rotation(state):
            wrist = np.asarray(state["wrist_poses"][arm])
            obj = np.asarray(state["rigid_states"]["object"])
            return Rotation.from_quat(wrist[[4, 5, 6, 3]]).inv() * Rotation.from_quat(
                obj[[4, 5, 6, 3]]
            )

        reference_rotation = relative_rotation(anchor)
        rotation_drift = max(
            float((reference_rotation.inv() * relative_rotation(s)).magnitude())
            for s in after
        )
        checks["retained_orientation"] = rotation_drift <= math.radians(10)
        report["max_relative_rotation_drift_deg"] = math.degrees(rotation_drift)
    return {
        **report,
        "passed": all(checks.values()),
        "checks": checks,
        "reasons": [k for k, v in checks.items() if not v],
        "max_relative_drift_m": drift,
        "max_lift_relative_drift_m": follow,
        "body_stability": {
            "window_frames": len(tail),
            "required_frames": 40,
            "start_frame": tail[0]["steps"],
            "end_frame": tail[-1]["steps"],
            "limits": limits,
            "window_max": {key: max(m[key] for m in body[-40:]) for key in limits},
            "history_max": {key: max(m[key] for m in body) for key in limits},
            "earlier_unstable_frames": sum(not stable(m) for m in body[:-40]),
        },
    }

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

"""Read privileged scene geometry and compute conditional grasp approaches."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def articulation_geometry(
    robot: Any,
    env_id: int,
    control_frame: int,
    name_filter: str = "table",
    max_results: int = 20,
) -> dict:
    """Read matching rigid-body origins from one environment's physics state.

    Poses use world meters and wxyz quaternions. A link origin needs a calibrated
    local offset to locate a fingertip surface or grasp point.
    """
    if type(max_results) is not int or not 1 <= max_results <= 100:
        raise ValueError("Expected integer max_results between 1 and 100")
    matches = [
        (index, name)
        for index, name in enumerate(robot.body_names)
        if name_filter.lower() in name.lower()
    ]
    selected = matches[:max_results]
    poses = (
        robot.data.body_state_w[env_id, [index for index, _ in selected], :7]
        .detach()
        .cpu()
        .tolist()
    )
    return {
        "control_frame": control_frame,
        "env_id": env_id,
        "source": "live Isaac articulation physics; rigid-body frame origins",
        "pose_format": ["x", "y", "z", "qw", "qx", "qy", "qz"],
        "position_units": "meters",
        "name_filter": name_filter,
        "matched_count": len(matches),
        "truncated": len(matches) > max_results,
        "matches": [
            {"name": name, "pose_world": pose}
            for (_, name), pose in zip(selected, poses, strict=True)
        ],
    }


def scene_geometry(
    stage: Any,
    name_filter: str = "table",
    max_results: int = 20,
    *,
    prim_path: str = "",
    live_bodies: dict[str, list[float]] | None = None,
    control_frame: int | None = None,
) -> dict:
    """Return identified local bounds mapped to live bodies, without stepping."""
    from robots.g1_sim.live_geometry import query_geometry

    return query_geometry(
        stage, name_filter, max_results, prim_path, live_bodies, control_frame
    )


def grasp_approach(
    state: dict,
    arm: str,
    object_grasp_offset: list[float],
    grasp_offset_in_wrist: list[float],
    quat_wxyz: list[float],
    transit_z: float | None = None,
    clearance_m: float = 0.08,
    steps: int = 120,
) -> dict:
    """Compute world wrist waypoints from measured object pose and grasp offsets.

    Offsets are meters in the object and wrist local frames respectively. They
    must come from a calibrated hand frame, geometry, or a verified reference.
    This is a candidate geometric path, not a collision/contact planner.
    """
    from scipy.spatial.transform import Rotation, Slerp

    if arm not in {"left", "right"}:
        raise ValueError("Expected left or right arm")
    if type(steps) is not int or not 20 <= steps <= 160:
        raise ValueError("Expected 20..160 steps per waypoint")
    if not math.isfinite(clearance_m) or not 0.01 <= clearance_m <= 0.25:
        raise ValueError("Expected clearance_m in [0.01,0.25]")
    for value, length in (
        (object_grasp_offset, 3),
        (grasp_offset_in_wrist, 3),
        (quat_wxyz, 4),
    ):
        if len(value) != length or not np.isfinite(value).all():
            raise ValueError("Expected finite 3D offsets and a finite wxyz quaternion")
    obj = state["rigid_states"]["object"][:7]
    wrist = state["wrist_poses"][arm]
    if len(obj) != 7 or len(wrist) != 7 or not np.isfinite(obj + wrist).all():
        raise ValueError("Expected finite object and wrist poses")

    def rotation(quat: list[float]) -> Any:
        if np.linalg.norm(quat) < 1e-8:
            raise ValueError("Expected a nonzero quaternion")
        return Rotation.from_quat([*quat[1:], quat[0]])

    desired = rotation(quat_wxyz)
    contact = np.array(obj[:3]) + rotation(obj[3:]).apply(object_grasp_offset)
    target = contact - desired.apply(grasp_offset_in_wrist)
    height = max(wrist[2], target[2] + clearance_m) if transit_z is None else transit_z
    if not math.isfinite(height) or height < target[2] + clearance_m - 1e-9:
        raise ValueError(
            "Expected transit_z above the grasp wrist target by clearance_m"
        )
    waypoints = []
    previous = np.array(wrist[:3], dtype=float)
    previous_rotation = rotation(wrist[3:])
    goals = [
        (
            "vertical_clearance",
            np.array([wrist[0], wrist[1], height]),
            previous_rotation,
        ),
        (
            "horizontal_approach",
            np.array([target[0], target[1], height]),
            previous_rotation,
        ),
        ("orient", np.array([target[0], target[1], height]), desired),
        ("descend", target, desired),
    ]
    for stage, position, orientation in goals:
        distance = float(np.linalg.norm(position - previous))
        angle = float((orientation * previous_rotation.inv()).magnitude())
        if distance < 1e-9 and angle < 1e-9:
            continue
        count = max(1, math.ceil(distance / 0.12), math.ceil(angle / math.radians(30)))
        interpolation = Slerp(
            [0, 1],
            Rotation.from_quat([previous_rotation.as_quat(), orientation.as_quat()]),
        )
        for i in range(1, count + 1):
            fraction = i / count
            xyz = previous + (position - previous) * fraction
            xyzw = interpolation(fraction).as_quat().tolist()
            waypoints.append(
                {
                    "stage": stage,
                    "tool": "move_eef_to",
                    "arguments": {
                        "arm": arm,
                        "xyz": xyz.tolist(),
                        "quat_wxyz": [xyzw[3], *xyzw[:3]],
                        "steps": steps,
                    },
                    "after": "Observe achieved pose, object motion and stability; adjust or recompute before the next waypoint",
                }
            )
        previous, previous_rotation = position, orientation
    return {
        "schema": "g1_grasp_approach_v1",
        "executed": False,
        "frame": "world",
        "units": "meters",
        "arm": arm,
        "state_identity": {
            key: state[key] for key in ("pid", "episode", "row", "steps")
        },
        "object_pose": obj,
        "contact_world_xyz": contact.tolist(),
        "wrist_target_xyz": target.tolist(),
        "object_grasp_offset": object_grasp_offset,
        "grasp_offset_in_wrist": grasp_offset_in_wrist,
        "transit_z": height,
        "waypoints": waypoints,
        "next": "Inspect grasp geometry before closing once, then verify lift and retention before VLA",
        "collision_checked": False,
        "balance_checked": False,
        "grasp_contact_verified": False,
    }


def held_object_goal(
    state: dict, arm: str, object_goal: list[float], quat_wxyz: list[float]
) -> dict:
    """Compute a candidate wrist goal using the measured retained-object offset.

    Recompute after every segment. This does not establish grasp or clearance,
    and supplies an unbiased desired goal to reach_eef's internal controller.
    """
    from robots.g1_sim.live_geometry import pose_matrix

    if arm not in {"left", "right"}:
        raise ValueError("Expected left or right arm")
    goal = np.asarray(object_goal, dtype=float)
    if goal.shape != (3,) or not np.isfinite(goal).all():
        raise ValueError("Expected finite object_goal XYZ in world meters")
    wrist = pose_matrix(state["wrist_poses"][arm])
    obj = pose_matrix(state["rigid_states"]["object"][:7])
    desired = pose_matrix([0, 0, 0, *quat_wxyz])
    relative = np.linalg.inv(wrist) @ obj
    target = goal - desired[:3, :3] @ relative[:3, 3]
    return {
        "executed": False,
        "control_frame": state["steps"],
        "arm": arm,
        "object_goal_world_m": goal.tolist(),
        "local_offset_m": relative[:3, 3].tolist(),
        "object_in_wrist": relative.tolist(),
        "desired_wrist_xyz": target.tolist(),
        "desired_wrist_quat_wxyz": quat_wxyz,
        "predicted_object_rotation": (desired[:3, :3] @ relative[:3, :3]).tolist(),
        "collision_checked": False,
        "grasp_verified": False,
        "outer_residual_bias_m": [0, 0, 0],
        "next": "Measure actual object progress, rotation, retention and body state after this segment; recompute.",
    }

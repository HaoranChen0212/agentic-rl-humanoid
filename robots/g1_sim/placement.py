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

"""Task1 released-placement checks and bounded measured wrist feedback."""

from __future__ import annotations

import hashlib
from itertools import product
from pathlib import Path

import numpy as np

from robots.g1_sim.kinematics import transform


def read_asset_bounds(asset_path: str) -> dict:
    """Read mesh bounds in the asset root frame, including child USD scaling."""
    from pxr import Usd, UsdGeom

    path = Path(asset_path).resolve()
    stage = Usd.Stage.Open(str(path))
    if stage is None or not stage.GetDefaultPrim():
        raise ValueError("Expected a readable USD asset with a default root")
    cache = UsdGeom.XformCache()
    root_inverse = cache.GetLocalToWorldTransform(stage.GetDefaultPrim()).GetInverse()
    lower, upper = [], []
    for prim in Usd.PrimRange(stage.GetDefaultPrim()):
        if prim.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * root_inverse)
            root_points = (np.column_stack((points, np.ones(len(points)))) @ matrix)[
                :, :3
            ]
            lower.append(root_points.min(axis=0))
            upper.append(root_points.max(axis=0))
    if not lower:
        raise ValueError("Expected at least one mesh in the USD asset")
    return {
        "asset": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "min": np.min(lower, axis=0).tolist(),
        "max": np.max(upper, axis=0).tolist(),
    }


class PlacementValidation:
    """Require release, hand clearance, basket containment, and a stable dwell.

    Bounds are measured from the loaded Task1 USD assets. This is a
    conservative geometry proxy; contact support still needs video review.
    """

    def __init__(self, control_hz: float, geometry: dict) -> None:
        self.geometry = geometry
        self.required_steps = int(round(2 * control_hz))
        self.stable_steps = 0
        self.first_native_step = None
        self.last_step = None
        self.report = {
            "verified_placement": False,
            "stable_steps": 0,
            "required_steps": self.required_steps,
        }

    def update(self, state: dict) -> dict:
        """Count only consecutive physical steps satisfying every placement check."""
        if state["success_metrics"].get("ok") and self.first_native_step is None:
            self.first_native_step = state["steps"]
        obj = np.asarray(state["rigid_states"]["object"])
        basket = np.asarray(state["rigid_states"]["placement"])
        object_matrix = transform(obj[:3], obj[3:7])
        basket_matrix = transform(basket[:3], basket[3:7])
        corners = np.array(
            list(
                product(
                    *zip(
                        self.geometry["object"]["min"],
                        self.geometry["object"]["max"],
                        strict=True,
                    )
                )
            )
        )
        basket_low = np.asarray(self.geometry["placement"]["min"])
        basket_high = np.asarray(self.geometry["placement"]["max"])
        local = (
            np.linalg.inv(basket_matrix)
            @ object_matrix
            @ np.column_stack((corners, np.ones(8))).T
        ).T[:, :3]
        speed = float(np.linalg.norm(obj[7:10]))
        clearance = {
            arm: float(np.linalg.norm(np.asarray(wrist[:3]) - obj[:3]))
            for arm, wrist in state["wrist_poses"].items()
        }
        checks = {
            "right_hand_open": state["hand_commands"]["right"] >= 0.9,
            "hands_clear": min(clearance.values()) >= 0.30,
            "inside_basket_xy": bool(
                np.all(
                    (local[:, 0] >= basket_low[0] + 0.01)
                    & (local[:, 0] <= basket_high[0] - 0.01)
                    & (local[:, 2] >= basket_low[2] + 0.01)
                    & (local[:, 2] <= basket_high[2] - 0.01)
                )
            ),
            "supported_height": bool(
                local[:, 1].min() >= basket_low[1] - 0.01
                and local[:, 1].mean() <= basket_high[1] + 0.02
            ),
            "settled": speed <= 0.025,
            "lifted": state["success_metrics"].get("max_object_lift", 0) >= 0.03,
            "no_fall": not state["fall"],
        }
        step = state["steps"]
        if step != self.last_step:
            consecutive = self.last_step is not None and step == self.last_step + 1
            self.stable_steps = (
                (self.stable_steps + 1 if consecutive else 1)
                if all(checks.values())
                else 0
            )
            self.last_step = step
        self.report = {
            "verified_placement": self.stable_steps >= self.required_steps,
            "stable_steps": self.stable_steps,
            "required_steps": self.required_steps,
            "first_native_success_step": self.first_native_step,
            "checks": checks,
            "object_speed_m_s": speed,
            "wrist_object_distance_m": clearance,
            "geometry": "Loaded USD mesh bounds in basket-local frame; conservative support proxy",
            "object_bounds_basket_local": {
                "min": local.min(axis=0).tolist(),
                "max": local.max(axis=0).tolist(),
            },
        }
        return self.report


class WristFeedback:
    """Track a smooth world path with incremental joint feedback over SONIC legs."""

    def __init__(
        self, session: object, arm: str, goal: list[float], steps: int
    ) -> None:
        self.session, self.arm, self.steps = session, arm, steps
        state = session.state()
        self.start = np.asarray(state["wrist_poses"][arm][:3])
        self.quat = state["wrist_poses"][arm][3:7]
        self.goal = np.asarray(goal)
        self.names = [
            name
            for name in session.kinematics.limits
            if name.startswith(arm + "_")
            and any(part in name for part in ("shoulder", "elbow", "wrist"))
        ]
        last = dict(
            zip(
                session.runtime["action_joint_names"],
                session.slot.last_action.detach().cpu().tolist(),
                strict=True,
            )
        )
        self.command = {name: last[name] for name in self.names}
        self.desired = {name: state["joint_positions"][name] for name in self.names}
        self.bias = {
            name: float(np.clip(last[name] - self.desired[name], -0.45, 0.45))
            for name in self.names
        }
        self.velocity = dict.fromkeys(self.names, 0.0)
        if arm in session.wrist_feedback_history:
            history = session.wrist_feedback_history[arm]
            self.reference = history["reference"]
            self.desired = dict(history["desired"])
            self.bias = dict(history["bias"])
            self.velocity = dict(history["velocity"])
            self.quat = history["quat"]
        else:
            self.reference = dict(self.desired)
        self.path = None
        self.index_offset = 0
        self.spec = {
            "arm": arm,
            "body_intent": "native GR00T and SONIC",
            "ik": "continuous posture regularized",
            "start_xyz": self.start.tolist(),
            "goal_xyz": goal,
            "steps": steps,
            "controller": "bounded_bias_pd",
            "bias_gain": 0.015,
            "max_delta_rad_per_step": 0.012,
            "max_accel_rad_per_step2": 0.0012,
        }

    def set_waypoints(self, waypoints: list[list[float]]) -> None:
        """Interpolate world waypoints with monotone cubic coordinates."""
        from scipy.interpolate import PchipInterpolator

        points = np.vstack((self.start, waypoints))
        distances = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
        )
        self.path = PchipInterpolator(distances / distances[-1], points, axis=0)
        self.spec["waypoints"] = waypoints

    def targets(self, index: int) -> dict:
        """Update IK every four steps and bounded bias and damped tracking every step."""
        index += self.index_offset
        q, base = self.session._coordinates()
        tilt = float(np.degrees(np.arccos(np.clip(base[2, 2], -1, 1))))
        if tilt > 12:
            raise ValueError("Body tilt exceeded 12 degrees; feedback motion paused")
        if index % 4 == 0:
            t = min(1.0, (index + 1) / (0.8 * self.steps))
            blend = t * t * t * (10 + t * (-15 + 6 * t))
            xyz = (
                self.start + blend * (self.goal - self.start)
                if self.path is None
                else self.path(blend)
            )
            solution = self.session.kinematics.solve_continuous(
                q,
                self.arm,
                {"xyz": xyz.tolist(), "quat_wxyz": self.quat},
                base,
                self.reference,
                self.desired,
            )
            self.spec["ik_result"] = solution
            if not solution["converged"]:
                raise ValueError(
                    "Feedback wrist path became unreachable; simulation paused"
                )
            self.desired = solution["joint_targets"]
        state = self.session.state()
        velocities = dict(
            zip(
                self.session.runtime["sim_joint_names"],
                state["joint_velocities"],
                strict=True,
            )
        )
        for name in self.names:
            low, high = self.session.runtime["joint_limits"][name]
            error = self.desired[name] - q[name]
            self.bias[name] = float(
                np.clip(self.bias[name] + 0.015 * error, -0.45, 0.45)
            )
            target = float(
                np.clip(
                    self.desired[name] + self.bias[name] - 0.025 * velocities[name],
                    low,
                    high,
                )
            )
            rate = float(np.clip(0.25 * (target - self.command[name]), -0.012, 0.012))
            self.velocity[name] += float(
                np.clip(rate - self.velocity[name], -0.0012, 0.0012)
            )
            self.command[name] = float(
                np.clip(self.command[name] + self.velocity[name], low, high)
            )
        self.spec["desired_joints"] = dict(self.desired)
        self.spec["bias_rad"] = dict(self.bias)
        self.session.wrist_feedback_history[self.arm] = {
            "reference": self.reference,
            "desired": dict(self.desired),
            "bias": dict(self.bias),
            "velocity": dict(self.velocity),
            "quat": self.quat,
        }
        return dict(self.command)

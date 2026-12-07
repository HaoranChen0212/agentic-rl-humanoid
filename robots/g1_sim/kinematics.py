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

"""URDF kinematics for diagnostic G1 wrist poses and bounded arm IK."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def transform(xyz: list[float], quat_wxyz: list[float]) -> np.ndarray:
    """Build a rigid transform from meters and a normalized wxyz quaternion."""
    from scipy.spatial.transform import Rotation

    q = np.asarray(quat_wxyz, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError("Expected a finite nonzero wxyz quaternion")
    p = np.asarray(xyz, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("Expected three finite position coordinates")
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(np.roll(q, -1)).as_matrix()
    result[:3, 3] = p
    return result


def pose(matrix: np.ndarray) -> dict:
    """Serialize a rigid transform in meters and wxyz order."""
    from scipy.spatial.transform import Rotation

    return {
        "xyz": matrix[:3, 3].tolist(),
        "quat_wxyz": np.roll(
            Rotation.from_matrix(matrix[:3, :3]).as_quat(), 1
        ).tolist(),
    }


class Kinematics:
    """Compute URDF link poses without moving the simulator or reading meshes."""

    def __init__(self, path: Path) -> None:
        from scipy.spatial.transform import Rotation

        root = ET.parse(path).getroot()
        self.joints = {}
        self.links = {item.attrib["name"] for item in root.findall("link")}
        children = set()
        self.limits = {}
        for item in root.findall("joint"):
            name = item.attrib["name"]
            parent = item.find("parent").attrib["link"]
            child = item.find("child").attrib["link"]
            children.add(child)
            origin = item.find("origin")
            xyz = np.fromstring(
                origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" "
            )
            rpy = np.fromstring(
                origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", sep=" "
            )
            matrix = np.eye(4)
            matrix[:3, 3] = xyz
            matrix[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            axis = item.find("axis")
            vector = np.fromstring(
                axis.get("xyz") if axis is not None else "1 0 0", sep=" "
            )
            kind = item.attrib["type"]
            if kind not in {"fixed", "revolute", "continuous"}:
                raise ValueError(f"Unsupported joint type: {kind}")
            limit = item.find("limit")
            if kind != "fixed":
                self.limits[name] = (
                    float(limit.get("lower", "-3.141592653589793")),
                    float(limit.get("upper", "3.141592653589793")),
                )
            self.joints[child] = (parent, name, kind, matrix, vector)
        roots = self.links - children
        if len(roots) != 1:
            raise ValueError("Expected one URDF root")
        self.root = roots.pop()

    def fk(self, q: dict[str, float], link: str, base: np.ndarray) -> np.ndarray:
        """Return the world link pose for a complete set of movable joint angles."""
        from scipy.spatial.transform import Rotation

        if link not in self.links:
            raise ValueError(f"Unknown URDF link: {link}")
        chain = []
        while link != self.root:
            parent, name, kind, origin, axis = self.joints[link]
            motion = np.eye(4)
            if kind != "fixed":
                angle = float(q[name])
                if not np.isfinite(angle):
                    raise ValueError(f"Nonfinite joint angle: {name}")
                motion[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
            chain.append(origin @ motion)
            link = parent
        result = base.copy()
        for matrix in reversed(chain):
            result = result @ matrix
        return result

    def solve(
        self, q: dict[str, float], targets: dict[str, dict], base: np.ndarray
    ) -> dict:
        """Solve one or both 7-DOF arms, keeping waist and base fixed.

        Targets use world meters and optional wxyz orientation. The result has
        joint limits but no collision, contact, or dynamic-balance constraint.
        """
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        if not targets or set(targets) - {"left", "right"}:
            raise ValueError("Expected left and/or right arm targets")
        names = [
            name
            for name in self.limits
            if any(name.startswith(side + "_") for side in targets)
            and any(part in name for part in ("shoulder", "elbow", "wrist"))
        ]
        matrices = {}
        for side, target in targets.items():
            matrices[side] = transform(
                target["xyz"], target.get("quat_wxyz", [1, 0, 0, 0])
            )
        seed = np.array([q[name] for name in names])
        lower = np.array([self.limits[name][0] for name in names])
        upper = np.array([self.limits[name][1] for name in names])

        def residual(values: np.ndarray) -> np.ndarray:
            current = {**q, **dict(zip(names, values, strict=True))}
            errors = []
            for side, target in targets.items():
                actual = self.fk(current, side + "_wrist_yaw_link", base)
                errors.extend((matrices[side][:3, 3] - actual[:3, 3]).tolist())
                if "quat_wxyz" in target:
                    errors.extend(
                        (
                            0.2
                            * Rotation.from_matrix(
                                matrices[side][:3, :3] @ actual[:3, :3].T
                            ).as_rotvec()
                        ).tolist()
                    )
            return np.asarray(errors)

        solution = least_squares(
            residual,
            np.clip(seed, lower + 1e-7, upper - 1e-7),
            bounds=(lower, upper),
            max_nfev=100,
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8,
        )
        angles = {
            name: float(value) for name, value in zip(names, solution.x, strict=True)
        }
        errors = {}
        for side, target in targets.items():
            actual = self.fk({**q, **angles}, side + "_wrist_yaw_link", base)
            errors[side] = {
                "position_error_m": float(
                    np.linalg.norm(actual[:3, 3] - matrices[side][:3, 3])
                ),
                "rotation_error_rad": float(
                    Rotation.from_matrix(
                        matrices[side][:3, :3] @ actual[:3, :3].T
                    ).magnitude()
                )
                if "quat_wxyz" in target
                else None,
                "pose": pose(actual),
            }
        converged = all(
            e["position_error_m"] <= 0.005
            and (e["rotation_error_rad"] is None or e["rotation_error_rad"] <= 0.03)
            for e in errors.values()
        )
        return {
            "converged": converged,
            "joint_targets": angles,
            "residuals": errors,
            "iterations": solution.nfev,
            "frame": "world",
            "end_effector": "wrist_yaw_link",
            "collision_checked": False,
            "balance_checked": False,
            "executed": False,
        }

    def solve_continuous(
        self,
        q: dict,
        arm: str,
        target: dict,
        base: np.ndarray,
        reference: dict,
        previous: dict,
    ) -> dict:
        """Use bounded local IK with posture regularization and soft orientation."""
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        names = list(reference)
        desired = transform(target["xyz"], target["quat_wxyz"])
        seed = np.array([previous[name] for name in names])
        rest = np.array([reference[name] for name in names])
        lower, upper = [], []
        for name, value in zip(names, seed, strict=True):
            lo, hi = self.limits[name]
            if "elbow" in name:
                lo = max(lo, 0.12)
            if "wrist" in name:
                lo, hi = max(lo, -0.95), min(hi, 0.95)
            lower.append(max(lo, value - 0.10))
            upper.append(min(hi, value + 0.10))
        lower, upper = np.array(lower), np.array(upper)
        if np.any(lower >= upper):
            raise ValueError(
                "Current IK reference is outside the posture corridor; "
                "choose a compatible starting posture before feedback motion"
            )

        def residual(values: np.ndarray) -> np.ndarray:
            actual = self.fk(
                {**q, **dict(zip(names, values, strict=True))},
                arm + "_wrist_yaw_link",
                base,
            )
            return np.concatenate(
                (
                    desired[:3, 3] - actual[:3, 3],
                    0.06
                    * Rotation.from_matrix(
                        desired[:3, :3] @ actual[:3, :3].T
                    ).as_rotvec(),
                    0.010 * (values - rest),
                    0.015 * (values - seed),
                )
            )

        solution = least_squares(
            residual,
            np.clip(seed, lower + 1e-8, upper - 1e-8),
            bounds=(lower, upper),
            max_nfev=40,
        )
        angles = dict(zip(names, solution.x.tolist(), strict=True))
        actual = self.fk({**q, **angles}, arm + "_wrist_yaw_link", base)
        position_error = float(np.linalg.norm(actual[:3, 3] - desired[:3, 3]))
        rotation_error = float(
            Rotation.from_matrix(desired[:3, :3] @ actual[:3, :3].T).magnitude()
        )
        return {
            "converged": position_error <= 0.03 and rotation_error <= 0.45,
            "joint_targets": angles,
            "position_error_m": position_error,
            "rotation_error_rad": rotation_error,
            "posture_reference": reference,
            "collision_checked": False,
            "balance_checked": False,
        }


def assess_tracking(target: dict, achieved: dict) -> dict:
    """Separate measured wrist tracking from IK convergence and action execution."""
    from scipy.spatial.transform import Rotation

    position_error = float(
        np.linalg.norm(np.asarray(achieved["xyz"]) - np.asarray(target["xyz"]))
    )
    rotation_error = None
    if "quat_wxyz" in target:
        desired = transform(target["xyz"], target["quat_wxyz"])
        actual = transform(achieved["xyz"], achieved["quat_wxyz"])
        rotation_error = float(
            Rotation.from_matrix(desired[:3, :3] @ actual[:3, :3].T).magnitude()
        )
    return {
        "achieved_position_error_m": position_error,
        "achieved_rotation_error_rad": rotation_error,
        "target_reached": position_error <= 0.005
        and (rotation_error is None or rotation_error <= 0.03),
        "tracking_tolerances": {"position_m": 0.005, "rotation_rad": 0.03},
    }

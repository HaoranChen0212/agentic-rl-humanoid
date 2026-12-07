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

"""Persistent, state-conditioned EEF response learning without extra physics steps."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from robots.g1_sim.eef_model import (
    MODEL_VERSION,
    POSE_SCALE,
    pose_errors,
    pose_vector,
    propose,
    reference_features,
    world_pose,
)
from robots.g1_sim.kinematics import transform
from robots.g1_sim.reach_control import response_features
from robots.g1_sim.root_motion import yaw_of


def controller_runtime_versions() -> dict[str, str | None]:
    """Fingerprint installed runtime packages, including absent optional IK packages."""
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for name in (
        "isaacsim",
        "isaaclab",
        "torch",
        "pin",
        "pin-pink",
        "onnxruntime",
        "numpy",
    ):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def controller_signature(paths: list[Path], settings: dict) -> str:
    """Identify controller contents independently of machine paths and input order."""
    assets = []
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        assets.append((path.name, digest.hexdigest()))
    identity = {"schema": 2, "assets": sorted(assets), "settings": settings}
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _heading(state: dict) -> np.ndarray:
    angle = yaw_of(state["root_pose"][3:7])
    return np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )


def _features(
    state: dict, arm: str, xyz: list, quat: list, steps: int, continuous: bool
) -> tuple[np.ndarray, list[str]]:
    heading = _heading(state)
    wrist = state["wrist_poses"][arm]
    root_rotation = transform([0, 0, 0], state["root_pose"][3:7])[:3, :3]
    rotation = transform([0, 0, 0], wrist[3:7])[:3, :3]
    target_rotation = transform([0, 0, 0], quat)[:3, :3]
    objects = sorted(state["rigid_states"])
    geometry = []
    for name in objects:
        body = state["rigid_states"][name]
        geometry.extend(heading.T @ (np.asarray(body[:3]) - wrist[:3]) / 0.05)
        geometry.extend((heading.T @ transform([0, 0, 0], body[3:7])[:3, :3]).ravel())
        geometry.extend(heading.T @ np.asarray(body[7:10]) / 0.15)
    return np.r_[
        response_features(state, arm, xyz, steps, continuous),
        (heading.T @ rotation).ravel() / 0.3,
        (rotation.T @ target_rotation).ravel() / 0.3,
        (heading.T @ root_rotation).ravel() / 0.2,
        np.asarray(state["root_velocity"]) / 0.3,
        np.asarray(state["joint_velocities"]) / 0.8,
        geometry,
    ], objects


def validate_goal(
    state: dict, arm: str, xyz: list, quat: list | None, steps: int
) -> list:
    """Validate the requested motion before querying a reference or advancing physics."""
    if arm not in {"left", "right"}:
        raise ValueError("Expected left or right arm")
    if type(steps) is not int or not 20 <= steps <= 160:
        raise ValueError("Expected 20..160 control steps")
    wrist = state["wrist_poses"][arm]
    q = wrist[3:7] if quat is None else quat
    goal = transform(xyz, q)
    start = transform(wrist[:3], wrist[3:7])
    if np.linalg.norm(goal[:3, 3] - start[:3, 3]) > 0.15:
        raise ValueError("Expected a wrist displacement of at most 0.15 m")
    cosine = np.clip((np.trace(start[:3, :3].T @ goal[:3, :3]) - 1) / 2, -1, 1)
    if np.arccos(cosine) > np.pi / 4 + 1e-8:
        raise ValueError("Expected a wrist orientation change of at most 45 degrees")
    return (np.asarray(q) / np.linalg.norm(q)).tolist()


class EefExperience:
    """Own a transactional response ledger and an optional frozen read snapshot."""

    def __init__(
        self,
        path: Path,
        signature: str,
        mode: str = "online",
        historical_prior: dict | None = None,
    ) -> None:
        if mode not in {"online", "frozen", "off"}:
            raise ValueError("Expected EEF experience mode online, frozen, or off")
        path = path.resolve()
        self.path, self.signature, self.mode = path, signature, mode
        prior_json = json.dumps(historical_prior, sort_keys=True, allow_nan=False)
        self.historical_prior = json.loads(prior_json) if mode != "off" else None
        self.historical_prior_sha256 = (
            hashlib.sha256(prior_json.encode()).hexdigest()
            if self.historical_prior is not None
            else None
        )
        if mode == "online":
            path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(path, timeout=30)) as db, db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS responses "
                    "(id TEXT PRIMARY KEY, signature TEXT NOT NULL, record TEXT NOT NULL)"
                )
                db.execute(
                    "CREATE INDEX IF NOT EXISTS response_signature ON responses(signature)"
                )
        self.snapshot = self._read() if mode == "frozen" else []
        self.snapshot_sha256 = (
            hashlib.sha256(
                json.dumps(self.snapshot, sort_keys=True).encode()
            ).hexdigest()
            if mode == "frozen"
            else None
        )

    def _read(self) -> list[dict]:
        if self.mode == "off" or not self.path.exists():
            return []
        with closing(
            sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=30)
        ) as db:
            return [
                json.loads(row[0])
                for row in db.execute(
                    "SELECT record FROM responses WHERE signature=? ORDER BY rowid",
                    (self.signature,),
                )
            ]

    def plan(
        self,
        state: dict,
        arm: str,
        xyz: list[float],
        quat: list[float] | None,
        steps: int,
        continuous: bool,
        compensate: bool,
        reference_context: dict | None = None,
    ) -> dict:
        """Predict a pose response and abstain unless calibrated improvement is supported."""
        q = validate_goal(state, arm, xyz, quat, steps)
        feature, objects = _features(state, arm, xyz, q, steps, continuous)
        if not np.isfinite(feature).all():
            raise ValueError("Expected finite EEF response context")
        report = {
            "schema": "g1_eef_prediction_v2",
            "model_version": MODEL_VERSION,
            "mode": self.mode,
            "controller_signature": self.signature,
            "snapshot_sha256": self.snapshot_sha256,
            "compensate_tracking": compensate,
            "desired_xyz": list(xyz),
            "desired_quat_wxyz": q,
            "command_xyz": list(xyz),
            "command_quat_wxyz": q,
            "steps": steps,
            "continuous": continuous,
            "offset_m": [0.0, 0.0, 0.0],
            "orientation_offset_rad": 0.0,
            "predicted_actual_xyz": None,
            "predicted_actual_quat_wxyz": None,
            "predicted_direct_xyz": None,
            "predicted_direct_quat_wxyz": None,
            "support": 0,
            "experience_source": "none",
            "evidence": [],
            "historical_prior_sha256": self.historical_prior_sha256,
            "legacy_prior_records": len(self.historical_prior["records"])
            if self.historical_prior
            else 0,
            "historical_prior_applied": False,
            "reason": "experience_disabled"
            if self.mode == "off"
            else "missing_reference_context",
            "features": feature.tolist(),
            "objects": objects,
            "reference_context": reference_context,
        }
        if reference_context is None or self.mode == "off":
            return report
        wrist = state["wrist_poses"][arm]
        context = np.r_[
            _features(state, arm, wrist[:3], wrist[3:7], steps, continuous)[0],
            reference_features(reference_context),
        ]
        report["reference_context_sha256"] = hashlib.sha256(
            json.dumps(reference_context, sort_keys=True).encode()
        ).hexdigest()
        desired = pose_vector(state, arm, xyz, q)
        records = self.snapshot if self.mode == "frozen" else self._read()
        nearby = []
        for index, rec in enumerate(records):
            if not (
                rec["eligible"]
                and rec["arm"] == arm
                and rec["steps"] == steps
                and rec["continuous"] == continuous
                and rec["objects"] == objects
                and rec.get("reference_context") is not None
            ):
                continue
            before, prediction = rec["before"], rec["prediction"]
            old_wrist = before["wrist_poses"][arm]
            old_context = np.r_[
                _features(
                    before, arm, old_wrist[:3], old_wrist[3:7], steps, continuous
                )[0],
                reference_features(rec["reference_context"]),
            ]
            distance = float(np.linalg.norm(old_context - context))
            command = pose_vector(
                before, arm, prediction["command_xyz"], prediction["command_quat_wxyz"]
            )
            command_distance = float(np.linalg.norm(command - desired))
            if distance <= 0.35 and command_distance <= 3:
                actual = rec["after"]["wrist_poses"][arm]
                outcome = pose_vector(before, arm, actual[:3], actual[3:7])
                nearby.append(
                    (
                        distance + 0.1 * command_distance,
                        index,
                        distance,
                        rec,
                        command,
                        outcome,
                        old_context,
                    )
                )
        nearby = sorted(sorted(nearby, key=lambda r: r[0])[:64], key=lambda r: r[1])
        report.update(
            support=len(nearby),
            experience_source="online_responses" if nearby else "none",
            evidence=[row[3]["id"] for row in nearby],
        )
        model = propose(
            np.asarray([row[4] for row in nearby]).reshape(-1, 6),
            np.asarray([row[5] for row in nearby]).reshape(-1, 6),
            desired,
            max((row[2] for row in nearby), default=0.0),
        )
        count = model["training_count"]
        if count:
            contexts = np.asarray([row[6] for row in nearby])
            calibration_distances = np.linalg.norm(
                contexts[count:, None] - contexts[None, :count], axis=2
            ).min(axis=1)
            radius = float(calibration_distances.max()) + 1e-6
            nearest = min(row[2] for row in nearby[:count])
            model.update(
                nearest_context_distance=nearest,
                calibrated_context_radius=radius,
            )
            # Identical-state experiments cannot justify transfer to a new seed
            # or posture merely because an arbitrary distance cutoff admits it.
            if nearest > radius:
                model.update(
                    accepted=False,
                    command=desired.tolist(),
                    predicted_actual=model["predicted_direct"],
                    reason="context_outside_calibration_support",
                )
        report.update(
            model=model,
            reason=model["reason"],
            training_evidence=report["evidence"][:count],
            calibration_evidence=report["evidence"][count:] if count else [],
        )
        command = np.asarray(model["command"]) if compensate else desired
        if (
            np.linalg.norm(command[:3] * POSE_SCALE[:3]) > 0.15
            or np.linalg.norm(command[3:] * POSE_SCALE[3:]) > np.pi / 4
        ):
            command = desired
            report["reason"] = "compensation_exceeds_motion_limit"
        if not compensate:
            report["reason"] = "explicit_command"
        applied = not np.array_equal(command, desired)
        if applied:
            report["command_xyz"], report["command_quat_wxyz"] = world_pose(
                state, arm, command
            )
        report["offset_m"] = (np.asarray(report["command_xyz"]) - xyz).tolist()
        report["orientation_offset_rad"] = float(pose_errors(command, desired)[0, 1])
        if model["predicted_direct"] is not None:
            report["predicted_direct_xyz"], report["predicted_direct_quat_wxyz"] = (
                world_pose(state, arm, np.asarray(model["predicted_direct"]))
            )
            predicted = (
                model["predicted_actual"] if applied else model["predicted_direct"]
            )
            report["predicted_actual_xyz"], report["predicted_actual_quat_wxyz"] = (
                world_pose(state, arm, np.asarray(predicted))
            )
        report["features"] = _features(
            state,
            arm,
            report["command_xyz"],
            report["command_quat_wxyz"],
            steps,
            continuous,
        )[0].tolist()
        return report

    def record(self, before: dict, arm: str, plan: dict, result: dict) -> dict:
        """Persist a completed response once, then return goal/command/prediction errors."""
        after = result["state"]
        actual = np.asarray(after["wrist_poses"][arm][:3])
        tracking = actual - plan["command_xyz"]
        desired_error = actual - plan["desired_xyz"]
        executed = result["executed_steps"]
        guard = result.get("balance", {}).get("stop_reason")
        eligible = (
            executed == plan["steps"]
            and not after["fall"]
            and not guard
            and after.get("terminal_reason") != "error"
        )
        evidence = str(Path(result["action_directory"]).resolve())
        identifier = hashlib.sha256(evidence.encode()).hexdigest()
        record = {
            "schema": "g1_eef_response_v2",
            "id": identifier,
            "controller_signature": self.signature,
            "arm": arm,
            "steps": plan["steps"],
            "executed_steps": executed,
            "continuous": plan["continuous"],
            "objects": plan["objects"],
            "features": plan["features"],
            "before": before,
            "after": after,
            "prediction": plan,
            "tracking_residual_body_m": (_heading(before).T @ tracking).tolist(),
            "eligible": eligible,
            "action_directory": evidence,
            "reference_context": plan["reference_context"],
        }
        saved = False
        if self.mode == "online":
            payload = json.dumps(record, sort_keys=True, allow_nan=False)
            with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
                previous = db.execute(
                    "SELECT record FROM responses WHERE id=?", (identifier,)
                ).fetchone()
                if previous is not None and previous[0] != payload:
                    raise ValueError(
                        "Conflicting EEF response for the same action directory"
                    )
                db.execute(
                    "INSERT OR IGNORE INTO responses VALUES (?, ?, ?)",
                    (identifier, self.signature, payload),
                )
            saved = True
        predicted = plan["predicted_actual_xyz"]
        actual_pose = after["wrist_poses"][arm]
        actual_vector = pose_vector(before, arm, actual_pose[:3], actual_pose[3:7])
        desired_vector = pose_vector(
            before, arm, plan["desired_xyz"], plan["desired_quat_wxyz"]
        )
        goal_rotation_error = float(pose_errors(actual_vector, desired_vector)[0, 1])
        prediction_rotation_error = None
        if predicted is not None:
            predicted_vector = pose_vector(
                before, arm, predicted, plan["predicted_actual_quat_wxyz"]
            )
            prediction_rotation_error = float(
                pose_errors(actual_vector, predicted_vector)[0, 1]
            )
        return {
            **{
                key: value
                for key, value in plan.items()
                if key not in {"features", "objects", "reference_context"}
            },
            "record_id": identifier,
            "store_path": str(self.path),
            "saved": saved,
            "eligible": eligible,
            "actual_xyz": actual.tolist(),
            "actual_quat_wxyz": list(actual_pose[3:7]),
            "goal_error_m": float(np.linalg.norm(desired_error)),
            "goal_error_xyz_m": desired_error.tolist(),
            "goal_rotation_error_rad": goal_rotation_error,
            "prediction_rotation_error_rad": prediction_rotation_error,
            "command_error_m": float(np.linalg.norm(tracking)),
            "goal_reached": bool(
                np.linalg.norm(desired_error) <= 0.005 and goal_rotation_error <= 0.03
            ),
            "prediction_error_m": float(np.linalg.norm(actual - predicted))
            if predicted is not None
            else None,
        }

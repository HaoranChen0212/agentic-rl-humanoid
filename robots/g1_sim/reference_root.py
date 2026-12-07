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

"""Root displacement through planned gait references and the same SONIC tracker."""

from __future__ import annotations

import hashlib

import numpy as np

from robots.g1_sim.reference_control import ReferenceController
from robots.g1_sim.root_motion import ARM_NAMES, RootGoal, validate_request, yaw_of
from robots.g1_sim.sonic_reference import ReferenceTrajectory


class RootReferencePlan:
    """Generate locomotion references; world XY is enforced by measured feedback."""

    def __init__(self, control: ReferenceController, upper_body: str) -> None:
        import onnxruntime as ort
        from sonic_policy import G1_MUJOCO_BODY_JOINT_NAMES

        self.control = control
        self.upper_body = upper_body
        self.names = control.names
        self.mujoco_names = list(G1_MUJOCO_BODY_JOINT_NAMES)
        path = control.session.policy.models_dir / "planner_sonic.onnx"
        expected = control.codec.manifest["planner_sonic_sha256"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Locomotion planner does not match the reference manifest")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        self.trajectory = None
        self.start_index = 0
        self.replans = 0
        self.root_positions = None
        self.root_times = None

    def _plan(self, index: int, state: dict, command: np.ndarray) -> None:
        from scipy.spatial.transform import Rotation

        yaw = yaw_of(state["root_pose"][3:7])
        heading = Rotation.from_euler("z", yaw)
        context = np.zeros((1, 4, 36), np.float32)
        for k in range(4):
            if self.trajectory is None:
                q = np.array([state["joint_positions"][n] for n in self.names])
                root = Rotation.from_quat(np.asarray(state["root_pose"])[[4, 5, 6, 3]])
                position = np.asarray(state["root_pose"][:3])
            else:
                t = min(
                    (index - self.start_index) * self.control.dt + k / 30,
                    self.trajectory.times[-1],
                )
                q = self.trajectory.joints(t)
                root = self.trajectory.rotations(t)
                position = np.array(
                    [
                        np.interp(t, self.root_times, self.root_positions[:, i])
                        for i in range(3)
                    ]
                )
            local = heading.inv().apply(position - np.r_[state["root_pose"][:2], 0])
            quaternion = (heading.inv() * root).as_quat()
            context[0, k, :3] = local
            context[0, k, 3:7] = quaternion[[3, 0, 1, 2]]
            context[0, k, 7:] = [q[self.names.index(n)] for n in self.mujoco_names]
        speed = float(np.linalg.norm(command[:2]))
        # Official SLOW_WALK references cover 0.1..0.8 m/s. Subrange commands
        # can produce standing motion, so use a short valid-speed gait then idle.
        if self.control.goal.stage == "settle":
            command = np.zeros(3)
            speed = 0.0
        direction = np.r_[command[:2] / speed, 0] if speed > 1e-6 else np.zeros(3)
        if speed > 0.005:
            speed = max(0.1, speed)
        angle = float(command[2]) * 0.8
        inputs = {
            "context_mujoco_qpos": context,
            "target_vel": np.array([speed], np.float32),
            "mode": np.array(
                [1 if speed > 0.005 or abs(angle) > 0.01 else 0], np.int64
            ),
            "movement_direction": direction[None].astype(np.float32),
            "facing_direction": np.array(
                [[np.cos(angle), np.sin(angle), 0]], np.float32
            ),
            "random_seed": np.array([73], np.int64),
            "has_specific_target": np.zeros((1, 1), np.int64),
            "specific_target_positions": np.zeros((1, 4, 3), np.float32),
            "specific_target_headings": np.zeros((1, 4), np.float32),
            "allowed_pred_num_tokens": np.array([[1] * 6 + [0] * 5], np.int64),
            "height": np.array([-1], np.float32),
        }
        qpos, count = self.model.run(None, inputs)
        count = int(count[0])
        if not 16 <= count <= 64 or not np.isfinite(qpos[:, :count]).all():
            raise ValueError(f"Invalid planner reference length or values: {count}")
        qpos = qpos[0, :count]
        q = qpos[:, [7 + self.mujoco_names.index(n) for n in self.names]].copy()
        if self.upper_body == "hold":
            for j, name in enumerate(self.names):
                if name in ARM_NAMES:
                    q[:, j] = self.control.initial["joint_positions"][name]
        roots = heading * Rotation.from_quat(qpos[:, [4, 5, 6, 3]])
        world_quats = roots.as_quat()[:, [3, 0, 1, 2]]
        self.root_times = np.arange(count) / 30
        self.root_positions = (
            heading.apply(qpos[:, :3]) + np.r_[state["root_pose"][:2], 0]
        )
        self.trajectory = ReferenceTrajectory(self.root_times, q, world_quats)
        self.start_index = index
        self.replans += 1

    def sample(self, index: int, state: dict):
        """Replan gait from a continuous future context and actual root error."""
        command = self.control.goal.velocity(state)
        if self.trajectory is None or index - self.start_index >= 20:
            self._plan(index, state, command)
        return self.trajectory.sample(
            (index - self.start_index) * self.control.dt, state["root_pose"][3:7]
        )


def move_root_reference(
    session: object,
    offset_xy: list[float],
    yaw_deg: float,
    frame: str,
    upper_body: str,
    max_steps: int,
    max_speed: float,
) -> dict:
    """Use the locomotion planner and native SONIC without motor or gain overrides."""
    from robots.g1_sim.channel import write_json

    validate_request(offset_xy, yaw_deg, frame, upper_body, max_steps, max_speed)
    if max_speed < 0.1:
        raise ValueError("SONIC reference walking requires max_speed in 0.1..0.2 m/s")
    control = ReferenceController(session, max_steps)
    control.goal = RootGoal(
        control.initial, offset_xy, yaw_deg, frame, max_steps, max_speed
    )
    control.goal.observe(control.initial)
    control.root_plan = RootReferencePlan(control, upper_body)
    results = []
    while control.index < max_steps and not control.goal.reason and session.slot.active:
        result = session._advance(
            min(160, max_steps - control.index), reference_control=control
        )
        results.append(result)
        if not result["executed_steps"]:
            break
    after = session.observe_current()
    report = {
        **control.goal.report(after["state"]),
        "executed": bool(control.index),
        "executed_steps": control.index,
        "control_mode": "sonic_reference_tracking",
        "reference_source": "sonic_locomotion_planner",
        "upper_body": upper_body,
        "upper_body_semantics": "measured arm reference hold; waist follows gait"
        if upper_body == "hold"
        else "planner reference",
        "post_decoder_overrides": False,
        "gain_switch": False,
        "sonic_history_preserved": True,
        "hands_preserved": control.hands,
        "planner_replans": control.root_plan.replans,
        "action_directories": [r["action_directory"] for r in results],
        "state": after["state"],
        "images": after["images"],
        "native_success": after["state"]["native_success"],
    }
    write_json(
        session.run_dir / f"root_motion_{control.initial['steps']:06d}.json", report
    )
    return report

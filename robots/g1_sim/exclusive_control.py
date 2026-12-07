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

"""Tool-owned upper-body motion with independent lower-body balance feedback."""

from __future__ import annotations

import math
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from robots.g1_sim.root_motion import LEG_NAMES, WalkGains, WalkPolicy


class BalanceGoal:
    """Keep zero velocity commands and stop when measured stability leaves bounds."""

    def __init__(self, initial: dict) -> None:
        self.start = np.asarray(initial["root_pose"][:3], dtype=float)
        self.steps = 0
        self.reason = None
        self.max_tilt_deg = 0.0
        self.max_displacement_m = 0.0
        self.min_height_m = float(self.start[2])

    def velocity(self, state: dict) -> np.ndarray:
        self.steps += 1
        return np.zeros(3)

    def observe(self, state: dict) -> None:
        pose = np.asarray(state["root_pose"], dtype=float)
        velocity = np.asarray(state["root_velocity"], dtype=float)
        if not np.isfinite(np.r_[pose, velocity]).all():
            self.reason = "nonfinite_state"
            return
        tilt = math.degrees(
            math.acos(np.clip(1 - 2 * (pose[4] ** 2 + pose[5] ** 2), -1, 1))
        )
        displacement = float(np.linalg.norm(pose[:2] - self.start[:2]))
        self.max_tilt_deg = max(self.max_tilt_deg, tilt)
        self.max_displacement_m = max(self.max_displacement_m, displacement)
        self.min_height_m = min(self.min_height_m, float(pose[2]))
        if (
            state["fall"]
            or tilt > 12
            or pose[2] < self.start[2] - 0.08
            or displacement > 0.15
            or np.linalg.norm(velocity[:2]) > 0.6
        ):
            self.reason = "stability_guard"

    def report(self) -> dict:
        return {
            "stop_reason": self.reason,
            "max_root_tilt_deg": self.max_tilt_deg,
            "max_root_displacement_m": self.max_displacement_m,
            "min_root_height_m": self.min_height_m,
            "limits": {
                "tilt_deg": 12,
                "height_drop_m": 0.08,
                "displacement_m": 0.15,
                "speed_m_s": 0.6,
            },
        }


class FullBodyCommand:
    """Own all targets: interpolate upper joints, balance legs, and retain hand/head commands."""

    def __init__(
        self,
        args: Namespace,
        runtime: dict,
        slot: object,
        targets: dict,
        initial: dict,
        steps: int,
        assets: str,
    ) -> None:
        if not assets:
            raise ValueError(
                "Upper-body control requires balance assets: configure --sim-walk-assets"
            )
        if not math.isclose(args.control_hz, 50):
            raise ValueError("Expected 50 Hz for the decoupled balance controller")
        if any(not a.is_implicit_model for a in runtime["robot"].actuators.values()):
            raise ValueError("Balance gain switch requires implicit Isaac actuators")
        self.names = runtime["body_joint_names"]
        self.start = dict(
            zip(
                runtime["action_joint_names"],
                slot.last_action.detach().cpu().tolist(),
                strict=True,
            )
        )
        if not np.isfinite(list(self.start.values())).all():
            raise ValueError("Expected finite incoming motor targets")
        self.targets = dict(targets)
        self.move_steps = max(1, int(steps * 0.8))
        self.held_targets = {
            name: value
            for name, value in self.start.items()
            if name not in targets and name not in LEG_NAMES
        }
        self.hands = {
            "left": slot.left_hand_state_open01,
            "right": slot.right_hand_state_open01,
        }
        # Disable native hand/head writers so exact incoming motor targets survive.
        self.args = Namespace(**{**vars(args), "enable_head_hand": False})
        self.runtime = {**runtime, "available_action_names": set()}
        self.goal = BalanceGoal(initial)
        self.goal.observe(initial)
        if self.goal.reason:
            raise ValueError(
                "Expected a stable initial root pose for upper-body control"
            )
        self.balance = WalkPolicy(
            Path(assets),
            self.names,
            runtime["sim_joint_names"],
            initial,
            self.goal,
            "hold",
            runtime["joint_limits"],
            self.start,
        )
        self.balance.held.update({n: self.start[n] for n in self.balance.held})
        self.gains = WalkGains(
            runtime["robot"], runtime["sim_joint_names"], self.balance.config
        )
        self.step = 0

    def prepare_step(self, slot: object) -> dict:
        """Supply an upper-body trajectory and adapter transport without VLA inference."""
        self.step += 1
        phase = min(1.0, self.step / self.move_steps)
        blend = phase * phase * (3 - 2 * phase)
        for name, target in self.targets.items():
            self.balance.held[name] = self.start[name] + blend * (
                target - self.start[name]
            )
        slot.chunk = SimpleNamespace(
            token=np.empty((1, 1, 0), dtype=np.float32),
            left_hand_gripper=np.asarray([[[self.hands["left"]]]], dtype=np.float32),
            right_hand_gripper=np.asarray([[[self.hands["right"]]]], dtype=np.float32),
        )
        slot.chunk_pos = 0
        slot.policy = self
        return {
            "control_owner": "tool",
            "balance_controller": "decoupled_g1_balance",
            "sonic_token": None,
            "left_hand": self.hands["left"],
            "right_hand": self.hands["right"],
            "query_index": None,
            "chunk_index": None,
            "pre_control_step": slot.steps,
            "policy_input_record": None,
            "desired_joint_positions": dict(self.balance.held),
        }

    def act_with_token(self, *args: object, **kwargs: object) -> SimpleNamespace:
        """Use balance feedback for legs and the explicit trajectory for upper joints."""
        action = self.balance.act_with_token(*args, **kwargs)
        # The shared walker blends on entry; upper-body targets already have a
        # command-continuous trajectory; unspecified motor targets stay exact.
        for index, name in enumerate(self.names):
            if name not in LEG_NAMES:
                action.q_target_isaaclab[index] = self.balance.held[name]
        return action

    def observe(self, state: dict) -> None:
        self.balance.observe(state)

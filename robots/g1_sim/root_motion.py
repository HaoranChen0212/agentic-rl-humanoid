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

"""Closed-loop root displacement using the provisioned decoupled G1 walk policy."""

from __future__ import annotations

import hashlib
import math
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

LEG_NAMES = [
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in (
        "hip_pitch",
        "hip_roll",
        "hip_yaw",
        "knee",
        "ankle_pitch",
        "ankle_roll",
    )
]
WAIST_NAMES = [f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")]
ARM_NAMES = [
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in (
        "shoulder_pitch",
        "shoulder_roll",
        "shoulder_yaw",
        "elbow",
        "wrist_roll",
        "wrist_pitch",
        "wrist_yaw",
    )
]
BODY_NAMES = LEG_NAMES + WAIST_NAMES + ARM_NAMES
ASSET_FILES = (
    "g1_gear_wbc.yaml",
    "policy/GR00T-WholeBodyControl-Walk.onnx",
    "policy/GR00T-WholeBodyControl-Balance.onnx",
)


def yaw_of(quat: list[float]) -> float:
    """Return world heading from a normalized wxyz quaternion."""
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(angle: float) -> float:
    """Return a heading difference in [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def validate_request(
    offset_xy: list[float],
    yaw_deg: float,
    frame: str,
    upper_body: str,
    max_steps: int,
    max_speed: float,
) -> None:
    """Validate a bounded planar displacement before touching the controller."""
    if len(offset_xy) != 2 or not np.isfinite([*offset_xy, yaw_deg, max_speed]).all():
        raise ValueError("Expected two finite planar offsets and finite yaw/speed")
    if np.linalg.norm(offset_xy) > 0.5 or abs(yaw_deg) > 30:
        raise ValueError("Expected planar displacement <=0.5 m and yaw <=30 degrees")
    if frame not in {"body", "world"} or upper_body not in {"hold", "natural"}:
        raise ValueError("Expected frame body/world and upper_body hold/natural")
    if type(max_steps) is not int or not 100 <= max_steps <= 600:
        raise ValueError("Expected max_steps in 100..600 at 50 Hz")
    if not 0.05 <= max_speed <= 0.2:
        raise ValueError("Expected max_speed in 0.05..0.2 m/s")


class RootGoal:
    """Track a fixed world goal with bounded body velocity and settling criteria."""

    def __init__(
        self,
        initial: dict,
        offset_xy: list[float],
        yaw_deg: float,
        frame: str,
        max_steps: int,
        max_speed: float,
    ) -> None:
        self.start = np.asarray(initial["root_pose"][:3], dtype=float)
        yaw = yaw_of(initial["root_pose"][3:7])
        rotation = np.array(
            [
                [math.cos(yaw), -math.sin(yaw)],
                [math.sin(yaw), math.cos(yaw)],
            ]
        )
        self.target = self.start[:2] + (
            rotation @ offset_xy if frame == "body" else offset_xy
        )
        self.heading = wrap(yaw + math.radians(yaw_deg))
        self.max_steps, self.max_speed = max_steps, max_speed
        self.steps, self.settled = 0, 0
        self.reason = None
        self.command = np.zeros(3)
        self.stage = "warmup"
        self.max_tilt_deg = 0.0
        self.peak_speed_m_s = 0.0
        self.min_height_m = float(self.start[2])

    def errors(self, state: dict) -> tuple[np.ndarray, float]:
        """Return world XY and wrapped heading errors."""
        return self.target - state["root_pose"][:2], wrap(
            self.heading - yaw_of(state["root_pose"][3:7])
        )

    def observe(self, state: dict) -> None:
        """Check the measured post-step state, including settling and stop guards."""
        pose = np.asarray(state["root_pose"], dtype=float)
        velocity = np.asarray(state["root_velocity"], dtype=float)
        if not np.isfinite(np.r_[pose, velocity]).all():
            self.reason = "nonfinite_state"
            return
        tilt = math.acos(np.clip(1 - 2 * (pose[4] ** 2 + pose[5] ** 2), -1, 1))
        self.max_tilt_deg = max(self.max_tilt_deg, math.degrees(tilt))
        self.peak_speed_m_s = max(
            self.peak_speed_m_s, float(np.linalg.norm(velocity[:2]))
        )
        self.min_height_m = min(self.min_height_m, float(pose[2]))
        if state["fall"] or pose[2] < self.start[2] - 0.12 or tilt > math.radians(12):
            self.reason = "stability_guard"
            return
        if (
            np.linalg.norm(velocity[:2]) > 0.6
            or np.linalg.norm(pose[:2] - self.start[:2]) > 0.7
        ):
            self.reason = "motion_guard"
            return
        xy, heading = self.errors(state)
        inside = np.linalg.norm(xy) <= 0.02 and abs(heading) <= math.radians(3)
        slow = np.linalg.norm(velocity[:2]) <= 0.04 and abs(velocity[5]) <= 0.08
        self.settled = self.settled + 1 if inside and slow else 0
        if self.settled >= 20:
            self.reason = "reached"
        if self.steps >= self.max_steps and self.reason is None:
            self.reason = "budget_exhausted"

    def velocity(self, state: dict) -> np.ndarray:
        """Generate acceleration-limited local velocity; reserve a braking tail."""
        xy, heading = self.errors(state)
        yaw = yaw_of(state["root_pose"][3:7])
        rotation = np.array(
            [
                [math.cos(yaw), math.sin(yaw)],
                [-math.sin(yaw), math.cos(yaw)],
            ]
        )
        local = rotation @ xy
        measured = rotation @ np.asarray(state["root_velocity"][:2])
        desired = np.r_[
            2.0 * local - 0.5 * measured,
            3.0 * heading - 0.4 * state["root_velocity"][5],
        ]
        length = np.linalg.norm(desired[:2])
        if length > self.max_speed:
            desired[:2] *= self.max_speed / length
        if np.linalg.norm(xy) > 0.08 and 0 < length < min(0.06, self.max_speed):
            desired[:2] *= min(0.06, self.max_speed) / length
        desired[2] = np.clip(desired[2], -0.3, 0.3)
        inside = np.linalg.norm(xy) <= 0.02 and abs(heading) <= math.radians(3)
        self.stage = "settle" if inside else "drive"
        if self.steps < min(50, self.max_steps // 4):
            desired[:] = 0
            self.stage = "warmup"
        elif self.steps >= self.max_steps - 60:
            desired[:] = 0
            self.stage = "settle" if inside else "brake"
        self.command += np.clip(
            desired - self.command, [-0.006, -0.006, -0.012], [0.006, 0.006, 0.012]
        )
        self.steps += 1
        return self.command.copy()

    def report(self, state: dict) -> dict:
        """Report measured displacement separately from environment task success."""
        xy, heading = self.errors(state)
        return {
            "target_root_xy_world": self.target.tolist(),
            "target_yaw_rad": self.heading,
            "actual_offset_world_m": (
                np.asarray(state["root_pose"][:3]) - self.start
            ).tolist(),
            "position_error_m": float(np.linalg.norm(xy)),
            "yaw_error_deg": math.degrees(heading),
            "root_speed_m_s": float(np.linalg.norm(state["root_velocity"][:2])),
            "target_reached": self.reason == "reached",
            "stop_reason": self.reason or "episode_terminal",
            "settled_frames": self.settled,
            "stability": {
                "max_root_tilt_deg": self.max_tilt_deg,
                "peak_root_speed_m_s": self.peak_speed_m_s,
                "min_root_height_m": self.min_height_m,
            },
            "collision_checked": False,
            "tolerances": {
                "xy_m": 0.02,
                "yaw_deg": 3,
                "speed_m_s": 0.04,
                "settle_frames": 20,
            },
        }


class WalkPolicy:
    """Adapt the NVIDIA decoupled 516D walk/balance ONNX contract to Isaac order."""

    def __init__(
        self,
        assets: Path,
        body_names: list[str],
        sim_names: list[str],
        initial: dict,
        goal: RootGoal,
        upper_body: str,
        joint_limits: dict,
        initial_targets: dict,
    ) -> None:
        import onnxruntime as ort
        import yaml

        self.config = yaml.safe_load((assets / ASSET_FILES[0]).read_text())
        cfg = self.config
        if (cfg["num_obs"], cfg["obs_history_len"], cfg["num_actions"]) != (516, 6, 15):
            raise ValueError(
                "Expected decoupled G1 model contract: 516 observations, 6 history, 15 actions"
            )
        if not math.isclose(cfg["simulation_dt"] * cfg["control_decimation"], 0.02):
            raise ValueError("Expected a 50 Hz locomotion policy")
        if set(body_names) != set(BODY_NAMES):
            raise ValueError("Expected exactly the named 29 G1 body joints")
        self.walk = ort.InferenceSession(
            str(assets / ASSET_FILES[1]), providers=["CPUExecutionProvider"]
        )
        self.balance = ort.InferenceSession(
            str(assets / ASSET_FILES[2]), providers=["CPUExecutionProvider"]
        )
        for model in (self.walk, self.balance):
            if (
                model.get_inputs()[0].shape[-1] != 516
                or model.get_outputs()[0].shape[-1] != 15
            ):
                raise ValueError("Expected ONNX input 516 and output 15")
        self.body_names, self.sim_names = body_names, sim_names
        self.goal, self.mode, self.limits = goal, upper_body, joint_limits
        self.held = {
            name: initial["joint_positions"][name] for name in WAIST_NAMES + ARM_NAMES
        }
        self.previous = np.array([initial_targets[n] for n in body_names], dtype=float)
        self.initial_targets = self.previous.copy()
        self.defaults = np.r_[cfg["default_angles"], np.zeros(14)].astype(np.float32)
        self.action = np.zeros(15, dtype=np.float32)
        self.history = deque(
            [np.zeros(86, dtype=np.float32) for _ in range(5)], maxlen=6
        )
        self.state = initial
        self.last_command = np.zeros(3)
        self.provenance = {
            name: hashlib.sha256((assets / name).read_bytes()).hexdigest()
            for name in ASSET_FILES
        }

    def observation(self, robot_state: object, command: np.ndarray) -> np.ndarray:
        """Match the upstream oldest-first 6x86 observation layout."""
        cfg, state = self.config, self.state
        q = np.array([state["joint_positions"][n] for n in BODY_NAMES])
        dq = np.array(
            [state["joint_velocities"][self.sim_names.index(n)] for n in BODY_NAMES]
        )
        rpy = (
            [
                self.held["waist_roll_joint"],
                self.held["waist_pitch_joint"],
                self.held["waist_yaw_joint"],
            ]
            if self.mode == "hold"
            else cfg["rpy_cmd"]
        )
        obs = np.concatenate(
            (
                command * np.asarray(cfg["cmd_scale"]),
                [cfg["height_cmd"]],
                rpy,
                np.asarray(robot_state.base_ang_vel) * cfg["ang_vel_scale"],
                robot_state.gravity_dir,
                (q - self.defaults) * cfg["dof_pos_scale"],
                dq * cfg["dof_vel_scale"],
                self.action,
            )
        ).astype(np.float32)
        if obs.shape != (86,) or not np.isfinite(obs).all():
            raise ValueError("Expected 86 finite locomotion observations")
        self.history.append(obs)
        return np.concatenate(self.history)[None, :]

    def network_action(self, obs: np.ndarray, command: np.ndarray) -> np.ndarray:
        """Evaluate the selected locomotion policy in its normalized action space."""
        model = self.balance if np.linalg.norm(command) < 0.05 else self.walk
        return np.asarray(
            model.run(None, {model.get_inputs()[0].name: obs})[0], dtype=np.float32
        ).reshape(-1)

    def hold_joint_targets(self) -> dict[str, float]:
        """Return the upper-body references supplied by the owning controller."""
        return self.held

    def act_with_token(
        self, state: object, token: object, frame_idx: int, advance: bool
    ) -> SimpleNamespace:
        """Ignore VLA tokens and execute velocity feedback through the walk policy."""
        command = self.goal.velocity(self.state)
        self.last_command = command
        obs = self.observation(state, command)
        action = self.network_action(obs, command)
        if action.shape != (15,) or not np.isfinite(action).all():
            raise ValueError("Expected 15 finite locomotion actions")
        self.action = action.copy()
        target = dict(
            zip(
                LEG_NAMES + WAIST_NAMES,
                action * self.config["action_scale"] + self.config["default_angles"],
                strict=True,
            )
        )
        if self.mode == "hold":
            target.update(self.hold_joint_targets())
        else:
            swing = (
                0.12
                * min(1, np.linalg.norm(command[:2]) / 0.15)
                * math.sin(
                    2 * math.pi * self.config["freq_cmd"] * self.goal.steps * 0.02
                )
            )
            for side, sign in (("left", 1), ("right", -1)):
                angles = [0.1 + sign * swing, sign * 0.2, 0, 0.9, 0, 0, 0]
                target.update(
                    zip(
                        [n for n in ARM_NAMES if n.startswith(side)],
                        angles,
                        strict=True,
                    )
                )
        values = np.array([target[n] for n in self.body_names], dtype=float)
        fraction = min(1, self.goal.steps / 25)
        values = self.initial_targets + fraction * (values - self.initial_targets)
        for index, name in enumerate(self.body_names):
            if name in ARM_NAMES or (self.mode == "hold" and name in WAIST_NAMES):
                values[index] = self.previous[index] + np.clip(
                    values[index] - self.previous[index], -0.012, 0.012
                )
            values[index] = np.clip(values[index], *self.limits[name])
        self.previous = values.copy()
        return SimpleNamespace(q_target_isaaclab=values.astype(np.float32))

    def chunk(self, horizon: int, hands: dict) -> SimpleNamespace:
        """Provide hand commands to the native stepping adapter without a VLA query."""
        return SimpleNamespace(
            token=np.zeros((1, horizon, 64), dtype=np.float32),
            left_hand_gripper=np.full((1, horizon, 1), hands["left"], dtype=np.float32),
            right_hand_gripper=np.full(
                (1, horizon, 1), hands["right"], dtype=np.float32
            ),
        )

    def observe(self, state: dict) -> None:
        """Update feedback after an actual physics step."""
        self.state = state
        self.goal.observe(state)

    def action_record(self) -> dict:
        """Return the issued command without mislabeling dummy tokens as VLA output."""
        return {
            "controller": "decoupled_g1_walk_balance",
            "upper_body": self.mode,
            "velocity_body_m_s_rad_s": self.last_command.tolist(),
            "stage": self.goal.stage,
            "policy_input_record": None,
            "vla_queried": False,
        }


class RootWalkPolicy(WalkPolicy):
    """Match entry effort and select locomotion from measured goal errors."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.config = dict(self.config)
        self.lower_indices = [self.body_names.index(n) for n in LEG_NAMES + WAIST_NAMES]
        self.action = (
            (self.previous[self.lower_indices] - self.defaults[:15])
            / self.config["action_scale"]
        ).astype(np.float32)
        self.history_seeded = False
        self.walking = False
        self.walk_blend = 0.0
        self.max_target_delta = 0.0

    def hold_joint_targets(self) -> dict[str, float]:
        """Retain torque-matched motor references throughout the root movement."""
        return {
            name: float(self.initial_targets[self.body_names.index(name)])
            for name in self.held
        }

    def match_incoming_torque(self, gains: object) -> None:
        """Convert incoming targets to preserve PD torque at the gain switch."""
        targets = self.previous.copy()
        errors = []
        for i, name in enumerate(self.body_names):
            j = self.sim_names.index(name)
            q = self.state["joint_positions"][name]
            dq = self.state["joint_velocities"][j]
            old_kp, old_kd = float(gains.kp[0, j]), float(gains.kd[0, j])
            new_kp, new_kd = float(gains.target_kp[0, j]), float(gains.target_kd[0, j])
            if (
                not np.isfinite(
                    [
                        old_kp,
                        old_kd,
                        new_kp,
                        new_kd,
                        q,
                        dq,
                        targets[i],
                    ]
                ).all()
                or new_kp <= 0
            ):
                raise ValueError(
                    f"Expected finite state/gains and positive target stiffness for {name}"
                )
            torque = old_kp * (targets[i] - q) - old_kd * dq
            targets[i] = q + (torque + new_kd * dq) / new_kp
            targets[i] = np.clip(targets[i], *self.limits[name])
            errors.append(abs(new_kp * (targets[i] - q) - new_kd * dq - torque))
        self.entry_torque_error = max(errors)
        if self.entry_torque_error > 1e-4:
            raise ValueError("Cannot match entry torque within joint target limits")
        self.previous = self.initial_targets = targets.copy()
        self.action = (
            (targets[self.lower_indices] - self.defaults[:15])
            / self.config["action_scale"]
        ).astype(np.float32)

    def observation(self, robot_state: object, command: np.ndarray) -> np.ndarray:
        """Seed history with measured posture and the incoming motor command."""
        result = super().observation(robot_state, command)
        if not self.history_seeded:
            measured = self.history[-1].copy()
            self.history = deque([measured.copy() for _ in range(6)], maxlen=6)
            self.history_seeded = True
            result = np.concatenate(self.history)[None, :]
        return result

    def network_action(self, obs: np.ndarray, command: np.ndarray) -> np.ndarray:
        """Use separate enter/exit tolerances so slowing commands do not end walking."""
        xy, heading = self.goal.errors(self.state)
        distance = np.linalg.norm(xy)
        if self.goal.stage in {"warmup", "brake"}:
            self.walking = False
        elif not self.walking and (distance > 0.02 or abs(heading) > math.radians(3)):
            self.walking = True
        elif self.walking and distance <= 0.01 and abs(heading) <= math.radians(1):
            self.walking = False
        target = 1.0 if self.walking else 0.0
        self.walk_blend += float(np.clip(target - self.walk_blend, -0.04, 0.04))
        outputs = []
        for model in (self.balance, self.walk):
            outputs.append(
                np.asarray(
                    model.run(None, {model.get_inputs()[0].name: obs})[0],
                    dtype=np.float32,
                ).reshape(-1)
            )
        return (1 - self.walk_blend) * outputs[0] + self.walk_blend * outputs[1]

    def act_with_token(self, *args: object, **kwargs: object) -> SimpleNamespace:
        """Preserve the trained policy action feedback and measure target changes."""
        previous = self.previous.copy()
        result = super().act_with_token(*args, **kwargs)
        self.max_target_delta = max(
            self.max_target_delta, float(np.max(np.abs(self.previous - previous)))
        )
        return result

    def action_record(self) -> dict:
        """Include transition state and height command in the step audit."""
        return {
            **super().action_record(),
            "walk_blend": self.walk_blend,
            "height_command_m": self.config["height_cmd"],
            "max_target_delta_rad": self.max_target_delta,
        }


class WalkGains:
    """Apply provisioned lower-body gains and restore all gains on every exit."""

    def __init__(self, robot: object, sim_names: list[str], config: dict) -> None:
        self.robot, self.names, self.config = robot, sim_names, config

    def __enter__(self) -> WalkGains:
        self.kp = self.robot.data.joint_stiffness.clone()
        self.kd = self.robot.data.joint_damping.clone()
        kp, kd = self.kp.clone(), self.kd.clone()
        for i, name in enumerate(LEG_NAMES + WAIST_NAMES):
            index = self.names.index(name)
            kp[:, index], kd[:, index] = self.config["kps"][i], self.config["kds"][i]
        self.target_kp, self.target_kd = kp, kd
        try:
            self.robot.write_joint_stiffness_to_sim(kp)
            self.robot.write_joint_damping_to_sim(kd)
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def report(self) -> dict:
        """Report the original and requested lower-body gains."""
        indices = [self.names.index(n) for n in LEG_NAMES + WAIST_NAMES]
        return {
            "joint_names": LEG_NAMES + WAIST_NAMES,
            "initial_kp": [float(self.kp[0, i]) for i in indices],
            "initial_kd": [float(self.kd[0, i]) for i in indices],
            "target_kp": self.config["kps"],
            "target_kd": self.config["kds"],
        }

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        try:
            self.robot.write_joint_stiffness_to_sim(self.kp)
        finally:
            self.robot.write_joint_damping_to_sim(self.kd)


def move_root(
    session: object,
    offset_xy: list[float],
    yaw_deg: float = 0,
    frame: str = "body",
    upper_body: str = "hold",
    max_steps: int = 400,
    max_speed: float = 0.15,
) -> dict:
    """Walk a bounded planar offset and pause with measured arrival evidence."""
    validate_request(offset_xy, yaw_deg, frame, upper_body, max_steps, max_speed)
    initial = session.state()
    if not session.walk_assets:
        return {
            "executed": False,
            "executed_steps": 0,
            "target_reached": False,
            "stop_reason": "walk_assets_not_configured",
            "required_option": "--sim-walk-assets",
        }
    if session.arm_smoothers or session.placement_validation is not None:
        return {
            "executed": False,
            "executed_steps": 0,
            "target_reached": False,
            "stop_reason": "incompatible_active_arm_smoothing_or_placement_validation",
        }
    if not math.isclose(session.args.control_hz, 50):
        raise ValueError(
            "Expected 50 Hz physics control for the provisioned walk policy"
        )
    goal = RootGoal(initial, offset_xy, yaw_deg, frame, max_steps, max_speed)
    goal.observe(initial)
    if goal.reason:
        return {**goal.report(initial), "executed": False, "executed_steps": 0}
    runtime = session.runtime
    if any(
        not actuator.is_implicit_model
        for actuator in runtime["robot"].actuators.values()
    ):
        raise ValueError("Walking gain switch requires implicit Isaac actuators")
    initial_targets = dict(
        zip(
            runtime["action_joint_names"],
            session.slot.last_action.detach().cpu().tolist(),
            strict=True,
        )
    )
    policy = RootWalkPolicy(
        Path(session.walk_assets),
        runtime["body_joint_names"],
        runtime["sim_joint_names"],
        initial,
        goal,
        upper_body,
        runtime["joint_limits"],
        initial_targets,
    )
    results = []
    try:
        with WalkGains(
            runtime["robot"], runtime["sim_joint_names"], policy.config
        ) as gains:
            policy.match_incoming_torque(gains)
            while goal.steps < max_steps and not goal.reason and session.slot.active:
                result = session._advance(
                    min(160, max_steps - goal.steps),
                    hands=initial["hand_commands"],
                    body_policy=policy,
                )
                results.append(result)
                if not result["executed_steps"]:
                    break
    finally:
        session.slot.policy = session.policy
        session.slot.chunk = None
        if goal.steps:
            session._resume_native_controller()
    after = session.observe_current()
    result = {
        **goal.report(after["state"]),
        "executed": bool(goal.steps),
        "executed_steps": sum(r["executed_steps"] for r in results),
        "control_mode": "decoupled_g1_walk_balance",
        "upper_body": upper_body,
        "upper_body_semantics": "hold torque-matched arm/waist motor targets"
        if upper_body == "hold"
        else "procedural relaxed arm swing; policy controls legs and waist",
        "hands_preserved": initial["hand_commands"],
        "asset_sha256": policy.provenance,
        "gain_transition": gains.report(),
        "entry_torque_error_nm": policy.entry_torque_error,
        "action_directories": [r["action_directory"] for r in results],
        "state": after["state"],
        "images": after["images"],
        "native_success": after["state"]["native_success"],
        "sonic_history_reinitialized": bool(goal.steps),
    }
    from robots.g1_sim.channel import write_json

    write_json(session.run_dir / f"root_motion_{initial['steps']:06d}.json", result)
    return result

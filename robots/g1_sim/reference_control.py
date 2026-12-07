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

"""Tool-owned motion references with a single SONIC dynamic-control owner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from robots.g1_sim.exclusive_control import BalanceGoal
from robots.g1_sim.sonic_reference import (
    MotionReference,
    ReferenceCodec,
    ReferenceTrajectory,
    edit_joint_trajectory,
    rotation_from_6d,
)


@dataclass
class ReferenceContinuation:
    """Last applied window and its coordinate frame, valid until physics advances."""

    token: np.ndarray
    reference: MotionReference
    root_wxyz: list[float]
    step: int
    run_directory: Path

    def next_reference(self, dt: float, root_wxyz: list[float]) -> MotionReference:
        """Advance the saved horizon by one tick and re-express its world orientation."""
        from scipy.spatial.transform import Rotation

        root = Rotation.from_quat(np.asarray(self.root_wxyz)[[1, 2, 3, 0]])
        world = root * Rotation.from_matrix(
            rotation_from_6d(self.reference.orientations)
        )
        trajectory = ReferenceTrajectory(
            np.arange(10) * 0.1,
            self.reference.positions,
            world.as_quat()[:, [3, 0, 1, 2]],
            self.reference.velocities,
        )
        return trajectory.sample(dt, root_wxyz)


class ReferenceController:
    """Hold hands, edit references, and keep native controller history continuous."""

    def __init__(self, session: object, steps: int, seed_path: str = "") -> None:
        self.session = session
        self.initial = session.state()
        self.steps = steps
        self.index = 0
        self.dt = 1 / session.args.control_hz
        if not np.isclose(self.dt, 0.02):
            raise ValueError("Reference control requires 50 Hz SONIC")
        if session.arm_smoothers or session.placement_validation is not None:
            raise ValueError("Reference control cannot use downstream arm filters")
        if session.reference_codec is None:
            session.reference_codec = ReferenceCodec(
                session.policy,
                session.policy.models_dir,
                session.runtime["body_joint_names"],
            )
        self.codec = session.reference_codec
        self.names = self.codec.names
        continuation = session.reference_continuation
        if seed_path:
            path = Path(seed_path).expanduser().resolve()
            with np.load(path, allow_pickle=False) as saved:
                self.seed = np.asarray(saved["token"], dtype=np.float32).copy()
            self.base = self.codec.decode(self.seed)
            self.seed_directory = str(path.parent)
            self.seed_vla_queries = 0
            self.seed_source = "replay"
        elif (
            continuation is not None
            and continuation.step == self.initial["steps"]
            and continuation.run_directory == session.run_dir
        ):
            self.seed = continuation.token.copy()
            self.base = continuation.next_reference(
                self.dt, self.initial["root_pose"][3:7]
            )
            self.seed_directory = None
            self.seed_vla_queries = 0
            self.seed_source = "previous_tool"
        else:
            self._query_seed()
            self.seed_vla_queries = 1
            self.seed_source = "vla"
        self.hands = dict(self.initial["hand_commands"])
        self.goal = BalanceGoal(self.initial)
        self.goal.observe(self.initial)
        self.trajectory = None
        self.root_plan = None
        self.tokens = []
        self.references = []
        self.last_record = {}
        self.last_token = self.seed.copy()
        self.last_reference = None
        self.last_root = None
        self.feedback_names = []
        self.reference_bias = np.zeros(29)
        session.slot.chunk = None

    def prediction_context(self) -> dict:
        """Expose the actual seed and decoded horizon before an EEF prediction."""
        return {
            "schema": "g1_eef_reference_context_v1",
            "token": self.seed.tolist(),
            "reference": self.base.pack().tolist(),
        }

    def _query_seed(self) -> None:
        from robots.g1_sim.policy_inputs import PolicyInputRecorder

        session = self.session
        seed_dir = session.run_dir / f"reference_seed_{session.slot.steps:06d}"
        suffix = 0
        while seed_dir.exists():
            suffix += 1
            seed_dir = (
                session.run_dir
                / f"reference_seed_{session.slot.steps:06d}_{suffix:03d}"
            )
        recorder = PolicyInputRecorder(
            session.client,
            seed_dir,
            {
                "control_step": session.slot.steps,
                "purpose": "reference_seed_no_physics",
            },
        )
        session.adapter.request_chunk(
            session.args,
            session.runtime,
            recorder,
            session.modalities,
            session.gs,
            session.slot,
            session.adapter,
        )
        self.seed = session.slot.chunk.token[0, 0].copy()
        self.base = self.codec.decode(self.seed)
        np.savez_compressed(
            seed_dir / "seed.npz", token=self.seed, reference=self.base.pack()
        )
        self.seed_directory = str(seed_dir)

    def set_joints(self, updates: dict[str, np.ndarray]) -> None:
        """Set joint-reference samples; positions never become motor targets directly."""
        self.trajectory = edit_joint_trajectory(
            self.base,
            self.initial["root_pose"][3:7],
            self.names,
            updates,
            self.steps,
            self.dt,
        )
        self.feedback_names = list(updates)

    def track_reference(self, reference: object, state: dict) -> None:
        """Correct slow joint tracking error in reference space, before encoding."""
        if self.index < 20:
            return
        rate = np.zeros(29)
        for name in self.feedback_names:
            j = self.names.index(name)
            error = reference.positions[0, j] - state["joint_positions"][name]
            rate[j] = np.clip(error, -0.12, 0.12)
        old = self.reference_bias.copy()
        self.reference_bias = np.clip(old + rate * self.dt, -0.15, 0.15)
        rate = (self.reference_bias - old) / self.dt
        # Forecast a decaying correction rate so future q and dq remain aligned.
        decay = np.exp(-np.arange(10)[:, None] * 0.1 / 0.2)
        future = self.reference_bias + 0.2 * (1 - decay) * rate
        reference.positions += np.clip(future, -0.15, 0.15)
        reference.velocities += np.where(np.abs(future) < 0.15, decay * rate, 0)
        for name in self.feedback_names:
            j = self.names.index(name)
            lower, upper = self.session.runtime["joint_limits"][name]
            clipped = np.clip(reference.positions[:, j], lower, upper)
            reference.velocities[clipped != reference.positions[:, j], j] = 0
            reference.positions[:, j] = clipped

    def prepare_step(self, slot: object) -> dict:
        """Encode the upcoming reference window before a single dynamic-policy step."""
        state = self.session.state()
        if self.root_plan is not None:
            reference = self.root_plan.sample(self.index, state)
        else:
            reference = self.trajectory.sample(
                self.index * self.dt, state["root_pose"][3:7]
            )
            self.track_reference(reference, state)
        encoded = self.codec.encode(reference)
        phase = min(1.0, self.index / 20)
        blend = phase**3 * (10 - 15 * phase + 6 * phase**2)
        self.last_token = ((1 - blend) * self.seed + blend * encoded).astype(np.float32)
        # During the entry blend, the applied token differs from the edited window.
        # Carry the applied motion, not an unexecuted target, into a short next call.
        self.last_reference = (
            self.codec.decode(self.last_token) if blend < 1 else reference
        )
        self.last_root = state["root_pose"][3:7]
        slot.chunk = SimpleNamespace(
            token=self.last_token[None, None],
            left_hand_gripper=np.asarray([[[self.hands["left"]]]], np.float32),
            right_hand_gripper=np.asarray([[[self.hands["right"]]]], np.float32),
        )
        slot.chunk_pos = 0
        slot.policy = self.session.policy
        self.references.append(reference.pack())
        self.tokens.append(self.last_token.copy())
        self.last_record = {
            "control_owner": "reference_tool",
            "control_mode": "sonic_reference_tracking",
            "sonic_token": self.last_token.tolist(),
            "reference_joint_positions": reference.positions[0].tolist(),
            "reference_joint_velocities": reference.velocities[0].tolist(),
            "reference_joint_names": self.names,
            "left_hand": self.hands["left"],
            "right_hand": self.hands["right"],
            "pre_control_step": slot.steps,
            "post_decoder_overrides": False,
            "reference_tracking_bias_rad": self.reference_bias.tolist(),
        }
        self.index += 1
        return self.last_record

    def observe(self, state: dict) -> None:
        """Retain measured stability checks without replacing native PD commands."""
        self.goal.observe(state)
        self.session.reference_handoff = (self.last_token.copy(), 0)
        self.session.reference_continuation = ReferenceContinuation(
            self.last_token.copy(),
            self.last_reference,
            list(self.last_root),
            state["steps"],
            self.session.run_dir,
        )

    def finish(self, directory: Path) -> dict:
        """Persist complete references and arrange a token-space handoff to VLA."""
        if self.tokens:
            np.savez_compressed(
                directory / "references.npz",
                tokens=self.tokens,
                references=self.references,
            )
        return {
            "control_mode": "sonic_reference_tracking",
            "reference_seed_directory": self.seed_directory,
            "seed_vla_queries": self.seed_vla_queries,
            "reference_seed_source": self.seed_source,
            "reference_frames": len(self.tokens),
            "post_decoder_overrides": False,
            "sonic_history_preserved": True,
            "reference_tracking_bias_rad": dict(
                zip(self.names, self.reference_bias.tolist(), strict=True)
            ),
            "hands_preserved": self.hands,
            "reference_artifact": str(directory / "references.npz")
            if self.tokens
            else None,
        }


def hold_reference(session: object, steps: int) -> ReferenceController:
    """Settle body references while changing fingers, without another VLA takeover."""
    from scipy.spatial.transform import Rotation

    control = ReferenceController(session, steps)
    if control.seed_source == "previous_tool":
        q = control.base.positions[0].copy()
        dq = control.base.velocities[0].copy()
        root = Rotation.from_quat(
            np.asarray(control.initial["root_pose"])[[4, 5, 6, 3]]
        )
        world = (
            root * Rotation.from_matrix(rotation_from_6d(control.base.orientations))[0]
        )
    else:
        q = np.array([control.initial["joint_positions"][n] for n in control.names])
        dq = np.zeros(29)
        world = Rotation.from_quat(
            np.asarray(control.initial["root_pose"])[[4, 5, 6, 3]]
        )
    times = np.arange(steps + 46) * control.dt
    # Ease any residual reference velocity to zero over 0.2 s, rather than
    # abruptly freezing it or following a predicted reach during finger closure.
    duration = 0.2
    u = np.clip(times / duration, 0, 1)[:, None]
    positions = q + duration * (u - u**3 + 0.5 * u**4) * dq
    velocities = (1 - 3 * u**2 + 2 * u**3) * dq
    for j, name in enumerate(control.names):
        lower, upper = session.runtime["joint_limits"][name]
        clipped = np.clip(positions[:, j], lower, upper)
        velocities[clipped != positions[:, j], j] = 0
        positions[:, j] = clipped
    quats = np.tile(world.as_quat()[[3, 0, 1, 2]], (len(times), 1))
    control.trajectory = ReferenceTrajectory(times, positions, quats, velocities)
    # Preserve the held reference exactly; feeding residual deflection back here
    # would move the intended wrist pose while the fingers close.
    return control


def upper_reference(session: object, targets: dict, steps: int) -> ReferenceController:
    """Create a smooth absolute arm/waist reference from measured joint angles."""
    control = ReferenceController(session, steps)
    phase = np.clip(np.arange(steps + 1) / max(1, 0.8 * steps), 0, 1)
    blend = phase**3 * (10 - 15 * phase + 6 * phase**2)
    updates = {
        name: control.initial["joint_positions"][name]
        + blend * (value - control.initial["joint_positions"][name])
        for name, value in targets.items()
    }
    control.set_joints(updates)
    return control

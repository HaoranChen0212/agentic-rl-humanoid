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

"""Exercise full-body ownership through the public interactive action contract."""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robots.g1_sim.interactive_worker import ArmTargetSmoother, InteractiveSession
from robots.g1_sim.root_motion import ASSET_FILES, BODY_NAMES, LEG_NAMES


class Array(np.ndarray):
    """CPU tensor boundary used by the external simulator fixture."""

    def clone(self) -> Array:
        return self.copy()

    def detach(self) -> Array:
        return self

    def cpu(self) -> Array:
        return self


class Slot(SimpleNamespace):
    @property
    def active(self) -> bool:
        return self.terminal_reason is None


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> InteractiveSession:
    sim = InteractiveSession.__new__(InteractiveSession)
    sim.paired_sft = None
    sim.paired_sft_dir = ""
    sim.sft_template = ""
    sim.controller_mode = "legacy"
    sim.reference_codec = None
    sim.reference_handoff = None
    sim.reference_continuation = None
    sim.np = np
    sim.run_dir = tmp_path
    sim.args = Namespace(
        task_description="pick banana",
        chunk_horizon=2,
        enable_head_hand=True,
        control_hz=50,
    )
    names = BODY_NAMES + ["left_finger", "right_finger", "head"]
    sim.test_names = names
    joints = np.zeros(len(names), dtype=np.float32).view(Array)
    joints[:12] = 0.1
    joints[names.index("waist_yaw_joint")] = 0.2
    joints[names.index("right_elbow_joint")] = 0.3
    joints[-3:] = [0.37, 0.85, 0.12]
    data = SimpleNamespace(
        joint_stiffness=np.ones((1, len(names))).view(Array),
        joint_damping=np.ones((1, len(names))).view(Array),
    )

    def write_kp(value):
        data.joint_stiffness = value.copy()

    def write_kd(value):
        data.joint_damping = value.copy()

    robot = SimpleNamespace(
        data=data,
        actuators={"body": SimpleNamespace(is_implicit_model=True)},
        write_joint_stiffness_to_sim=write_kp,
        write_joint_damping_to_sim=write_kd,
    )
    sim.walk_assets = str(tmp_path / "assets")
    assets = Path(sim.walk_assets)
    (assets / "policy").mkdir(parents=True)
    cfg = {
        "num_obs": 516,
        "obs_history_len": 6,
        "num_actions": 15,
        "simulation_dt": 0.005,
        "control_decimation": 4,
        "default_angles": [0.0] * 15,
        "action_scale": 0.25,
        "cmd_scale": [2, 2, 0.5],
        "height_cmd": 0.74,
        "rpy_cmd": [0, 0, 0],
        "ang_vel_scale": 0.5,
        "dof_pos_scale": 1,
        "dof_vel_scale": 0.05,
        "kps": [150] * 15,
        "kds": [2] * 15,
    }
    (assets / ASSET_FILES[0]).write_text(json.dumps(cfg))
    for name in ASSET_FILES[1:]:
        (assets / name).write_bytes(b"external model fixture")

    class Model:
        def __init__(self, *args, **kwargs):
            self.queries = 0

        def get_inputs(self):
            return [SimpleNamespace(shape=[1, 516], name="obs")]

        def get_outputs(self):
            return [SimpleNamespace(shape=[1, 15])]

        def run(self, *args):
            self.queries += 1
            return [np.full((1, 15), -0.2)]

    monkeypatch.setitem(
        sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=Model)
    )
    sim.runtime = {
        "body_joint_names": BODY_NAMES,
        "sim_joint_names": names,
        "robot": robot,
        "action_joint_names": names,
        "joint_limits": dict.fromkeys(names, (-2.0, 2.0)),
        "available_action_names": set(names),
        "env": object(),
        "body_joint_sim_ids_t": list(range(29)),
    }
    sim.slot = Slot(
        env_id=0,
        steps=10,
        query_count=7,
        chunk=None,
        chunk_pos=0,
        terminal_reason=None,
        last_action=joints,
        left_hand_state_open01=1.0,
        right_hand_state_open01=1.0,
    )
    sim.client = object()
    sim.modalities = object()
    sim.gs = object()
    sim.record_analysis = True
    sim.post_success = None
    sim.placement_validation = None
    sim.policy_needs_reset = False
    sim.arm_smoothers = {
        "right": ArmTargetSmoother(BODY_NAMES, {"right_elbow_joint": -1.0})
    }
    events = []
    sim.test_events = events
    sim.test_error_step = None
    sim.test_terminal_step = None
    sim.test_unstable_step = None
    sim.test_joint_deflection = {}

    def state() -> dict:
        return {
            "phase": "terminal" if sim.slot.terminal_reason else "paused",
            "terminal_reason": sim.slot.terminal_reason,
            "fall": False,
            "root_pose": [
                0,
                0,
                0.78
                if sim.test_unstable_step is None
                or sim.slot.steps < sim.test_unstable_step
                else 0.60,
                1,
                0,
                0,
                0,
            ],
            "root_velocity": [0] * 6,
            "joint_velocities": [0] * len(names),
            "steps": sim.slot.steps,
            "query_count": sim.slot.query_count,
            "joint_positions": {
                name: value - sim.test_joint_deflection.get(name, 0.0)
                for name, value in zip(
                    names, sim.slot.last_action.tolist(), strict=True
                )
            },
            "hand_commands": {
                "left": sim.slot.left_hand_state_open01,
                "right": sim.slot.right_hand_state_open01,
            },
        }

    sim.state = state
    sim.observe_current = lambda: {
        "snapshot_id": sim.slot.steps,
        "images": {},
        "state": state(),
    }

    def reset_controller(measured: dict, frame_idx: int) -> None:
        events.append(("reset", measured, frame_idx))

    def native_action(*args: object, **kwargs: object) -> SimpleNamespace:
        events.append(("sonic", sim.slot.steps))
        return SimpleNamespace(q_target_isaaclab=np.full(29, -1.0))

    sim.policy = SimpleNamespace(act_with_token=native_action, reset=reset_controller)
    sim.slot.policy = sim.policy

    def request(*args: object) -> None:
        events.append(("vla", sim.slot.steps))
        sim.slot.query_count += 1
        sim.slot.chunk_pos = 0
        sim.slot.chunk = SimpleNamespace(
            token=np.ones((1, 2, 64)),
            left_hand_gripper=np.zeros((1, 2, 1)),
            right_hand_gripper=np.zeros((1, 2, 1)),
        )

    def step(args: Namespace, runtime: dict, slots: list, *unused: object) -> None:
        slot = slots[0]
        if slot.steps == sim.test_error_step:
            raise RuntimeError("external physics failure")
        action = slot.last_action.copy()
        action[:29] = slot.policy.act_with_token(
            SimpleNamespace(base_ang_vel=[0, 0, 0], gravity_dir=[0, 0, -1]),
            slot.chunk.token[0, slot.chunk_pos],
            frame_idx=slot.steps,
            advance=True,
        ).q_target_isaaclab
        for i, side in ((29, "left"), (30, "right")):
            opening = float(
                getattr(slot.chunk, side + "_hand_gripper")[0, slot.chunk_pos, 0]
            )
            setattr(slot, side + "_hand_state_open01", opening)
            if names[i] in runtime["available_action_names"]:
                action[i] = opening
        if args.enable_head_hand:
            action[-1] = -0.5
        slot.last_action = action
        slot.steps += 1
        slot.chunk_pos += 1
        if slot.steps == sim.test_terminal_step:
            slot.terminal_reason = "success"

    sim.adapter = SimpleNamespace(
        request_chunk=request,
        step_active_slots=step,
        before_step=lambda *a: events.append(("before", sim.slot.steps)),
        after_chunk=lambda *a: events.append(("after", sim.slot.steps)),
    )
    monkeypatch.setitem(
        sys.modules,
        "evaluation_runtime",
        SimpleNamespace(env_robot_state=lambda *a: state()),
    )
    return sim


def test_upper_body_owns_every_target_without_inference(
    session: InteractiveSession,
) -> None:
    initial = session.slot.last_action.copy()
    result = session.execute_upper_body(
        {"waist_yaw_joint": 0.3, "right_elbow_joint": 0.2}, steps=10
    )
    assert session.test_events == []
    assert result["vla_queries"] == 0
    assert result["state"]["query_count"] == 7
    assert result["control_mode"] == "tool_full_body"
    assert result["smoothed_arms"] == []
    assert result["target_reached"]
    assert session.slot.policy is session.policy and session.slot.chunk is None
    assert session.args.enable_head_hand
    assert "left_finger" in session.runtime["available_action_names"]
    rows = [
        json.loads(line)
        for line in (session.run_dir / "trajectory.jsonl").read_text().splitlines()
    ]
    for i, row in enumerate(rows, 1):
        action = row["action"]
        held = [
            j
            for j, n in enumerate(session.test_names)
            if n not in LEG_NAMES and n not in {"waist_yaw_joint", "right_elbow_joint"}
        ]
        np.testing.assert_array_equal(
            np.array(action["joint_targets"])[held], initial[held]
        )
        phase = min(1, i / 8)
        blend = phase * phase * (3 - 2 * phase)
        assert action["joint_targets"][12] == pytest.approx(0.2 + blend * 0.1)
        assert action["joint_targets"][
            session.test_names.index("right_elbow_joint")
        ] == pytest.approx(0.3 - blend * 0.1)
        assert action["balance_controller"] == "decoupled_g1_balance"
        assert action["sonic_token"] is None and action["query_index"] is None
        assert action["control_owner"] == "tool"
    assert not np.allclose(session.slot.last_action[:12], initial[:12])
    np.testing.assert_array_equal(session.runtime["robot"].data.joint_stiffness, 1)
    directory = Path(result["action_directory"])
    assert not list(directory.glob("prediction*")) and not list(
        directory.glob("query*")
    )
    assert json.loads((directory / "result.json").read_text())["target_reached"]


def test_consecutive_calls_hold_until_explicit_native_action(
    session: InteractiveSession,
) -> None:
    session.execute_upper_body({"waist_yaw_joint": 0.3}, steps=10)
    session.execute_upper_body({"waist_yaw_joint": 0.4}, steps=10)
    assert session.test_events == []
    measured = session.state()
    result = session.groot_act(chunks=1)
    assert session.test_events[0] == ("reset", measured, 30)
    assert [e[0] for e in session.test_events].count("reset") == 1
    assert [e[0] for e in session.test_events].count("vla") == 1
    assert [e[0] for e in session.test_events].count("sonic") == 2
    assert result["vla_queries"] == 1 and not session.policy_needs_reset
    # Native smoothing starts from the held command, not its stale -1 rad history.
    rows = [
        json.loads(line)
        for line in (Path(result["action_directory"]) / "steps.jsonl")
        .read_text()
        .splitlines()
    ]
    assert rows[0]["executed_joint_targets"][
        session.test_names.index("right_elbow_joint")
    ] == pytest.approx(0.26)


def test_physics_error_releases_ownership_without_auto_resume(
    session: InteractiveSession,
) -> None:
    session.test_error_step = 12
    with pytest.raises(RuntimeError, match="external physics failure"):
        session.execute_upper_body({"waist_yaw_joint": 0.3}, steps=10)
    assert session.slot.steps == 12 and session.test_events == []
    assert session.slot.policy is session.policy and session.slot.chunk is None
    assert session.policy_needs_reset
    np.testing.assert_array_equal(session.runtime["robot"].data.joint_stiffness, 1)
    np.testing.assert_array_equal(session.runtime["robot"].data.joint_damping, 1)
    session.test_error_step = None
    session.groot_act(chunks=1)
    assert session.test_events[0][0] == "reset"
    assert session.test_events[0][2] == 12


def test_native_terminal_stops_tool_early(session: InteractiveSession) -> None:
    session.test_terminal_step = 12
    result = session.execute_upper_body({"waist_yaw_joint": 0.3}, steps=10)
    assert result["executed_steps"] == 2 and session.test_events == []
    assert result["target_reached"] is False
    with pytest.raises(ValueError, match="terminal"):
        session.execute_upper_body({"waist_yaw_joint": 0.3}, steps=10)


@pytest.mark.parametrize(
    "targets,steps",
    [
        ({"left_hip_joint": 0.1}, 10),
        ({"waist_yaw_joint": 0.8}, 10),
        ({"waist_yaw_joint": float("nan")}, 10),
        ({"waist_yaw_joint": 0.3}, 0),
        ({"waist_yaw_joint": 0.3}, True),
    ],
)
def test_invalid_command_never_advances(
    session: InteractiveSession, targets: dict, steps: int
) -> None:
    with pytest.raises(ValueError):
        session.execute_upper_body(targets, steps)
    assert session.slot.steps == 10 and session.test_events == []


def test_rate_limit_includes_incoming_motor_target(session: InteractiveSession) -> None:
    measured = session.state()
    measured["joint_positions"]["waist_yaw_joint"] = 0.39
    session.state = lambda: measured
    with pytest.raises(ValueError, match="0.02 radians per step"):
        session.execute_upper_body({"waist_yaw_joint": 0.4}, steps=2)
    assert session.slot.steps == 10


def dispatch(session: InteractiveSession, method: str, **kwargs: object) -> dict:
    from robots.g1_sim.command_errors import execute_command

    return execute_command(
        session,
        {method: getattr(session, method)},
        {"method": method, "kwargs": kwargs},
    )


def test_rejected_target_allows_next_command_in_same_state(
    session: InteractiveSession,
) -> None:
    error = dispatch(
        session, "execute_upper_body", joint_targets={"waist_yaw_joint": 1.0}, steps=10
    )
    assert error["recoverable"] and error["next_action"] == "adjust_current_attempt"
    assert error["executed_steps"] == 0
    assert dispatch(
        session, "execute_upper_body", joint_targets={"waist_yaw_joint": 0.3}, steps=10
    )["target_reached"]


def test_pre_step_ik_error_keeps_record_and_allows_new_action_directory(
    session: InteractiveSession,
) -> None:
    class Unreachable:
        spec = {"test": "IK rejection"}

        def targets(self, index: int) -> dict:
            raise ValueError("Unreachable waypoint")

    error = dispatch(session, "_advance", steps=10, wrist_feedback=Unreachable())
    assert error["recoverable"] and error["executed_steps"] == 0
    assert error["next_action"] == "adjust_current_attempt"
    assert (Path(error["action_directory"]) / "error.json").is_file()
    result = dispatch(
        session, "execute_upper_body", joint_targets={"waist_yaw_joint": 0.3}, steps=10
    )
    assert result["target_reached"]
    assert result["action_directory"] != error["action_directory"]


def test_tracking_stop_after_steps_requests_review_without_halting(
    session: InteractiveSession,
) -> None:
    class TrackingStop:
        spec = {"test": "tracking stop"}

        def targets(self, index: int) -> dict:
            if index == 2:
                raise ValueError("Pink motion stopped: tracking error")
            return {"waist_yaw_joint": 0.2}

    error = dispatch(session, "_advance", steps=10, wrist_feedback=TrackingStop())
    assert error["recoverable"] and error["execution_known"]
    assert error["executed_steps"] == 2 and error["state"]["steps"] == 12
    assert error["next_action"] == "review_then_reset"
    assert session.slot.policy is session.policy and session.slot.chunk is None


def test_physics_failure_remains_uncertain_even_with_readable_state(
    session: InteractiveSession,
) -> None:
    session.test_error_step = 12
    error = dispatch(
        session, "execute_upper_body", joint_targets={"waist_yaw_joint": 0.3}, steps=10
    )
    assert not error["recoverable"] and not error["execution_known"]
    assert error["next_action"] == "halt" and error["executed_steps"] is None
    assert error["steps_after"] == 12


def test_missing_balance_assets_never_advances(session: InteractiveSession) -> None:
    session.walk_assets = ""
    error = dispatch(
        session, "execute_upper_body", joint_targets={"waist_yaw_joint": 0.3}, steps=10
    )
    assert error["executed_steps"] == 0 and error["recoverable"]
    assert "--sim-walk-assets" in error["error"]
    assert session.slot.steps == 10


def test_stability_guard_is_distinct_from_native_fall(
    session: InteractiveSession,
) -> None:
    session.test_unstable_step = 13
    result = session.execute_upper_body({"waist_yaw_joint": 0.3}, steps=10)
    assert result["executed_steps"] == 3 and not result["target_reached"]
    assert result["balance"]["stop_reason"] == "stability_guard"
    assert not result["state"]["fall"]
    assert session.slot.policy is session.policy and session.slot.chunk is None
    assert session.test_events == []
    np.testing.assert_array_equal(session.runtime["robot"].data.joint_stiffness, 1)
    np.testing.assert_array_equal(session.runtime["robot"].data.joint_damping, 1)


@pytest.mark.parametrize("fall_after", [None, 17])
def test_post_success_runs_native_loop_and_records_each_step(session, fall_after):
    session.slot.terminal_reason = "success"
    session.slot.fall = False
    session.slot.video = object()
    session.args.max_control_steps = 3000
    session.args.fall_height = 0.4
    session.runtime["robot"].data.root_pos_w = np.array([[0, 0, 0.75]]).view(Array)
    original_step = session.adapter.step_active_slots
    start = session.slot.steps

    def step(*args):
        original_step(*args)
        session.slot.terminal_reason = "success"
        if fall_after and session.slot.steps == start + fall_after:
            session.runtime["robot"].data.root_pos_w[0, 2] = 0.2

    session.adapter.step_active_slots = step
    result = session.continue_after_success()
    expected = fall_after or 200
    assert result["executed_steps"] == expected
    assert result["post_success"]["executed_steps"] == expected
    assert result["post_success"]["stop_reason"] == (
        "fall" if fall_after else "completed"
    )
    rows = [
        json.loads(line)
        for line in (session.run_dir / "trajectory.jsonl").read_text().splitlines()
    ]
    assert len(rows) == expected
    assert all(
        row["action"]["control_mode"] == "policy"
        and row["action"]["hand_overrides"] is None
        and row["action"]["joint_overrides"] is None
        for row in rows
    )
    assert sum(event[0] == "sonic" for event in session.test_events) == expected
    assert result["vla_queries"] > 0


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_selected_joint_entry_preserves_motor_target_rate(
    session: InteractiveSession, sign: float
) -> None:
    name = "right_shoulder_roll_joint"
    index = session.test_names.index(name)
    incoming = sign
    session.slot.last_action[index] = incoming
    session.test_joint_deflection[name] = sign * 0.5
    result = session.execute_upper_body({name: sign * 0.8}, steps=60)
    rows = [
        json.loads(line)
        for line in (Path(result["action_directory"]) / "steps.jsonl")
        .read_text()
        .splitlines()
    ]
    targets = [incoming] + [row["executed_joint_targets"][index] for row in rows]
    assert max(abs(change) for change in np.diff(targets)) <= 0.02
    assert targets[-1] == pytest.approx(sign * 0.8)
    assert targets[-12:] == pytest.approx([sign * 0.8] * 12)
    assert result["vla_queries"] == 0 and session.test_events == []
    assert result["target_reached"] is False


@pytest.fixture
def reference_session(session):
    """Use the real worker with CPU substitutes only for VLA, codec and physics."""
    from robots.g1_sim.policy_inputs import PolicyInputRecorder
    from robots.g1_sim.sonic_reference import MotionReference

    class Codec:
        names = BODY_NAMES

        def decode(self, token):
            times = np.arange(10)[:, None] * 0.1
            return MotionReference(
                token[:29] + times * token[29:58],
                np.tile(token[29:58], (10, 1)),
                np.tile([1, 0, 0, 1, 0, 0], (10, 1)),
            )

        def encode(self, reference):
            return np.r_[
                reference.positions[0],
                reference.velocities[0],
                reference.orientations[0],
            ]

    session.controller_mode = "reference"
    session.arm_smoothers = {}
    session.reference_codec = Codec()
    original_request = session.adapter.request_chunk

    def request(*args):
        original_request(*args)
        if isinstance(args[2], PolicyInputRecorder):
            args[2].directory.mkdir()
        token = np.r_[session.slot.last_action[:29], np.zeros(29), [1, 0, 0, 1, 0, 0]]
        session.slot.chunk.token[:] = token

    def action(state, token, **kwargs):
        session.test_events.append(("sonic", session.slot.steps))
        return SimpleNamespace(q_target_isaaclab=token[:29].copy())

    session.adapter.request_chunk = request
    session.policy.act_with_token = action
    return session


def action_tokens(result):
    with np.load(Path(result["action_directory"]) / "references.npz") as archive:
        return archive["tokens"].copy()


def test_reference_move_close_move_keeps_one_owner(reference_session):
    sim = reference_session
    initial_queries = sim.slot.query_count
    stiffness = sim.runtime["robot"].data.joint_stiffness.copy()
    approach = sim.execute_upper_body({"right_elbow_joint": 0.5}, steps=80)
    before_close = sim.slot.last_action[:29].copy()
    continuation = sim.reference_continuation.next_reference(
        0.02, sim.state()["root_pose"][3:7]
    )
    close = sim.set_gripper("right", 0, steps=32)
    lift = sim.execute_upper_body({"right_elbow_joint": 0.6}, steps=60)

    assert sim.slot.query_count - initial_queries == 1
    assert approach["seed_vla_queries"] == 1
    assert close["seed_vla_queries"] == lift["seed_vla_queries"] == 0
    assert (
        close["reference_seed_source"]
        == lift["reference_seed_source"]
        == "previous_tool"
    )
    np.testing.assert_array_equal(action_tokens(close)[0], action_tokens(approach)[-1])
    np.testing.assert_array_equal(action_tokens(lift)[0], action_tokens(close)[-1])
    expected_hold = continuation.positions[0] + 0.1 * continuation.velocities[0]
    np.testing.assert_allclose(action_tokens(close)[-1, :29], expected_hold, atol=1e-6)
    bound = np.abs(continuation.positions[0] - before_close) + 0.1 * np.abs(
        continuation.velocities[0]
    )
    assert np.all(np.abs(action_tokens(close)[:, :29] - before_close) <= bound + 1e-6)
    assert close["state"]["hand_commands"] == {"left": 1, "right": 0}
    assert all(
        r["control_mode"] == "sonic_reference_tracking" for r in (approach, close, lift)
    )
    assert all(r["post_decoder_overrides"] is False for r in (approach, close, lift))
    assert not any(event[0] == "reset" for event in sim.test_events)
    np.testing.assert_array_equal(stiffness, sim.runtime["robot"].data.joint_stiffness)


def test_native_steps_release_saved_reference(reference_session):
    sim = reference_session
    sim.execute_upper_body({"right_elbow_joint": 0.5}, steps=40)
    sim.groot_act()
    assert sim.reference_continuation is None
    result = sim.set_gripper("right", 0, steps=10)
    assert result["seed_vla_queries"] == 1
    assert result["reference_seed_source"] == "vla"


@pytest.mark.parametrize("change", ["step", "episode"])
def test_stale_reference_is_not_reused(reference_session, tmp_path, change):
    sim = reference_session
    sim.execute_upper_body({"right_elbow_joint": 0.5}, steps=40)
    if change == "step":
        sim.slot.steps += 1
    else:
        sim.run_dir = tmp_path / "another_episode"
        sim.run_dir.mkdir()
    result = sim.set_gripper("right", 0, steps=10)
    assert result["seed_vla_queries"] == 1


def test_failed_physics_does_not_commit_unexecuted_reference(reference_session):
    sim = reference_session
    sim.execute_upper_body({"right_elbow_joint": 0.5}, steps=40)
    sim.test_error_step = sim.slot.steps + 1
    with pytest.raises(RuntimeError, match="external physics failure"):
        sim.execute_upper_body({"right_elbow_joint": 0.6}, steps=40)
    saved = sim.reference_continuation
    assert saved.step == sim.slot.steps
    applied = sim.slot.last_action[:29].copy()
    np.testing.assert_array_equal(saved.token[:29], applied)
    sim.test_error_step = None
    result = sim.set_gripper("right", 0, steps=10)
    assert result["seed_vla_queries"] == 0
    np.testing.assert_array_equal(action_tokens(result)[0, :29], applied)


def test_short_reference_action_carries_applied_token(reference_session):
    sim = reference_session
    short = sim.execute_upper_body({"right_elbow_joint": 0.31}, steps=1)
    close = sim.set_gripper("right", 0, steps=10)
    np.testing.assert_array_equal(action_tokens(short)[-1], action_tokens(close)[0])
    np.testing.assert_allclose(
        sim.reference_continuation.reference.positions[0], action_tokens(close)[-1, :29]
    )


@pytest.mark.parametrize("steps", [0, 161, True])
def test_invalid_gripper_steps_do_not_query_vla(reference_session, steps):
    sim = reference_session
    queries = sim.slot.query_count
    with pytest.raises(ValueError, match="1..160"):
        sim.set_gripper("right", 0, steps=steps)
    assert sim.slot.query_count == queries


def test_training_rows_capture_pre_action_state_and_applied_chunk(session, monkeypatch):
    from robots.g1_sim import paired_sft

    session.arm_smoothers.clear()
    rows = []

    def capture(sim):
        return np.full(34, sim.slot.steps), np.zeros((480, 640, 3), np.uint8)

    def action(sim):
        return np.r_[sim.slot.chunk.token[0, sim.slot.chunk_pos], 0.0, 0.0]

    def append(step, state, command, rgb, owner):
        rows.append((step, state.copy(), command.copy(), owner, session.slot.steps))

    session.paired_sft = SimpleNamespace(task="pick banana", append=append)
    monkeypatch.setattr(paired_sft, "capture_observation", capture)
    monkeypatch.setattr(paired_sft, "applied_action", action)
    session._advance(3)
    assert [r[0] for r in rows] == [10, 11, 12]
    assert [r[4] for r in rows] == [11, 12, 13]
    for step, state, command, owner, _ in rows:
        np.testing.assert_array_equal(state, np.full(34, step))
        np.testing.assert_array_equal(command, np.r_[np.ones(64), 0.0, 0.0])
        assert owner == "policy"
    with pytest.raises(ValueError, match="original training task"):
        session._advance(1, prompt="unrelated task")
    assert session.slot.steps == 13


def test_training_does_not_append_unexecuted_physics_step(session, monkeypatch):
    from robots.g1_sim import paired_sft

    session.arm_smoothers.clear()
    session.test_error_step = 10
    rows = []
    session.paired_sft = SimpleNamespace(
        task="pick banana", append=lambda *a: rows.append(a)
    )
    monkeypatch.setattr(
        paired_sft,
        "capture_observation",
        lambda sim: (np.zeros(34), np.zeros((480, 640, 3), np.uint8)),
    )
    monkeypatch.setattr(paired_sft, "applied_action", lambda sim: np.zeros(66))
    with pytest.raises(RuntimeError, match="external physics failure"):
        session._advance(1)
    assert rows == []

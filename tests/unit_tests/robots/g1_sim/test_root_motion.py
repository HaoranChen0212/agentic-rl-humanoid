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

"""Contracts for root feedback, model inputs, and temporary actuator gain ownership."""

from types import SimpleNamespace

import numpy as np
import pytest

from robots.g1_sim.root_motion import RootGoal, WalkGains, validate_request


def state(x=0.0, y=0.0, yaw=0.0, speed=0.0):
    return {
        "root_pose": [x, y, 0.78, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)],
        "root_velocity": [speed, 0.0, 0.0, 0.0, 0.0, 0.0],
        "fall": False,
    }


def test_body_goal_is_frozen_at_initial_heading():
    goal = RootGoal(state(yaw=np.pi / 2), [0.1, 0], 0, "body", 400, 0.15)
    np.testing.assert_allclose(goal.target, [0, 0.1], atol=1e-12)
    error, yaw_error = goal.errors(state(yaw=0))
    np.testing.assert_allclose(error, [0, 0.1], atol=1e-12)
    assert yaw_error == pytest.approx(np.pi / 2)


def test_world_goal_does_not_rotate_with_body():
    goal = RootGoal(state(yaw=np.pi / 2), [0.1, 0], 0, "world", 400, 0.15)
    np.testing.assert_allclose(goal.target, [0.1, 0])


def test_arrival_requires_low_speed_and_twenty_frames():
    goal = RootGoal(state(), [0.1, 0], 0, "body", 400, 0.15)
    for _ in range(30):
        goal.observe(state(x=0.1, speed=0.1))
    assert goal.reason is None
    for _ in range(19):
        goal.observe(state(x=0.1))
    assert goal.reason is None
    goal.observe(state(x=0.1))
    assert goal.report(state(x=0.1))["target_reached"]


def test_velocity_feedback_converges_on_ideal_plant():
    goal = RootGoal(state(), [0.15, 0.05], 5, "body", 400, 0.15)
    current = state()
    for _ in range(400):
        command = goal.velocity(current)
        yaw = np.arctan2(current["root_pose"][6], current["root_pose"][3]) * 2
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        velocity = rotation @ command[:2]
        pos = np.array(current["root_pose"][:2]) + 0.02 * velocity
        current = state(*pos, yaw=yaw + 0.02 * command[2])
        current["root_velocity"][:2] = velocity.tolist()
        current["root_velocity"][5] = command[2]
        goal.observe(current)
        if goal.reason:
            break
    assert goal.reason == "reached"
    assert goal.report(current)["position_error_m"] <= 0.02


def test_timeout_reserves_braking_and_is_not_arrival():
    goal = RootGoal(state(), [0.5, 0], 0, "body", 100, 0.15)
    for _ in range(100):
        command = goal.velocity(state())
        goal.observe(state())
    assert np.linalg.norm(command) == 0
    assert goal.reason == "budget_exhausted"
    assert not goal.report(state())["target_reached"]


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"fall": True}, "stability_guard"),
        ({"root_pose": [0, 0, 0.5, 1, 0, 0, 0]}, "stability_guard"),
        ({"root_velocity": [0.7, 0, 0, 0, 0, 0]}, "motion_guard"),
        ({"root_pose": [0, 0, 0.78, float("nan"), 0, 0, 0]}, "nonfinite_state"),
    ],
)
def test_physical_guards_stop_without_arrival(change, reason):
    goal = RootGoal(state(), [0.1, 0], 0, "body", 400, 0.15)
    goal.observe({**state(), **change})
    assert goal.reason == reason


@pytest.mark.parametrize(
    "offset,yaw,frame,mode,steps,speed",
    [
        ([0, 0, 1], 0, "body", "hold", 400, 0.15),
        ([float("nan"), 0], 0, "body", "hold", 400, 0.15),
        ([0.51, 0], 0, "body", "hold", 400, 0.15),
        ([0.1, 0], 31, "body", "hold", 400, 0.15),
        ([0.1, 0], 0, "camera", "hold", 400, 0.15),
        ([0.1, 0], 0, "body", "frozen_world", 400, 0.15),
        ([0.1, 0], 0, "body", "hold", 601, 0.15),
        ([0.1, 0], 0, "body", "hold", 400, 0.3),
    ],
)
def test_invalid_requests_are_rejected(offset, yaw, frame, mode, steps, speed):
    with pytest.raises(ValueError):
        validate_request(offset, yaw, frame, mode, steps, speed)


class Array(np.ndarray):
    def clone(self):
        return self.copy()


class ActuatorEdge:
    def __init__(self):
        self.data = SimpleNamespace(
            joint_stiffness=np.ones((1, 29)).view(Array),
            joint_damping=np.ones((1, 29)).view(Array) * 2,
        )

    def write_joint_stiffness_to_sim(self, value):
        self.data.joint_stiffness = value.copy()

    def write_joint_damping_to_sim(self, value):
        self.data.joint_damping = value.copy()


def test_gain_context_restores_on_execution_error():
    from robots.g1_sim.root_motion import BODY_NAMES

    robot = ActuatorEdge()
    with pytest.raises(RuntimeError):
        with WalkGains(robot, BODY_NAMES, {"kps": [150] * 15, "kds": [5] * 15}):
            assert robot.data.joint_stiffness[0, 0] == 150
            assert robot.data.joint_stiffness[0, -1] == 1
            raise RuntimeError("physics error")
    np.testing.assert_array_equal(robot.data.joint_stiffness, np.ones((1, 29)))
    np.testing.assert_array_equal(robot.data.joint_damping, np.ones((1, 29)) * 2)


def test_unconfigured_backend_returns_replanning_feedback():
    from robots.g1_sim.root_motion import move_root

    session = SimpleNamespace(state=state, walk_assets="")
    result = move_root(session, [0.1, 0])
    assert result["executed_steps"] == 0
    assert result["stop_reason"] == "walk_assets_not_configured"


def test_external_body_policy_steps_without_vla_and_records_feedback(tmp_path):
    import json

    from robots.g1_sim.interactive_worker import InteractiveSession

    class TensorEdge:
        def detach(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return [0.0]

    class BodyEdge:
        def __init__(self):
            self.goal = SimpleNamespace(reason=None)
            self.calls = 0

        def chunk(self, horizon, hands):
            return SimpleNamespace(
                token=np.zeros((1, horizon, 64)),
                left_hand_gripper=np.full((1, horizon, 1), hands["left"]),
                right_hand_gripper=np.full((1, horizon, 1), hands["right"]),
            )

        def observe(self, measured):
            self.calls += 1
            if self.calls == 3:
                self.goal.reason = "reached"

        def action_record(self):
            return {"controller": "test_walk", "vla_queried": False}

    session = InteractiveSession.__new__(InteractiveSession)
    session.paired_sft = None
    session.paired_sft_dir = ""
    session.sft_template = ""
    session.controller_mode = "legacy"
    session.reference_codec = None
    session.reference_handoff = None
    session.reference_continuation = None
    original = object()
    session.policy = original
    session.policy_needs_reset = False
    session.args = SimpleNamespace(task_description="test", chunk_horizon=2)
    session.runtime = {"action_joint_names": ["right_knee_joint"]}
    session.slot = SimpleNamespace(
        active=True,
        steps=0,
        chunk=None,
        chunk_pos=0,
        query_count=0,
        policy=original,
        last_action=TensorEdge(),
    )
    session.record_analysis = True
    session.run_dir = tmp_path
    session.arm_smoothers = {}
    session.post_success = None
    session.placement_validation = None
    session.gs = None
    session.np = np
    session.state = lambda: {
        "joint_positions": {"right_knee_joint": 0.0},
        "steps": session.slot.steps,
    }
    session.observe_current = lambda: {
        "snapshot_id": session.slot.steps,
        "state": session.state(),
        "images": {},
    }
    body = BodyEdge()

    def step(args, runtime, slots, gs, adapter):
        assert slots[0].policy is body
        assert slots[0].chunk.left_hand_gripper[0, slots[0].chunk_pos, 0] == 0.3
        slots[0].chunk_pos += 1
        slots[0].steps += 1

    def request(*args):
        raise AssertionError("Walking must not query the VLA")

    session.adapter = SimpleNamespace(
        before_step=None, step_active_slots=step, request_chunk=request
    )
    result = session._advance(10, hands={"left": 0.3, "right": 0.0}, body_policy=body)
    assert result["executed_steps"] == 3
    assert result["control_mode"] == "decoupled_g1_walk_balance"
    assert session.slot.policy is original and session.slot.chunk is None
    records = [
        json.loads(line)
        for line in (tmp_path / "trajectory.jsonl").read_text().splitlines()
    ]
    assert len(records) == 3
    assert all(r["action"]["vla_queried"] is False for r in records)
    assert all("sonic_token" not in r["action"] for r in records)


@pytest.fixture
def root_policy(tmp_path, monkeypatch):
    import json
    import sys

    from robots.g1_sim.root_motion import ASSET_FILES, BODY_NAMES, RootWalkPolicy

    (tmp_path / "policy").mkdir()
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
    }
    (tmp_path / ASSET_FILES[0]).write_text(json.dumps(cfg))
    for name in ASSET_FILES[1:]:
        (tmp_path / name).write_bytes(b"fixture")

    class Model:
        def __init__(self, path, **kwargs):
            self.value = 1.0 if "Walk" in path else -1.0

        def get_inputs(self):
            return [SimpleNamespace(shape=[1, 516], name="obs")]

        def get_outputs(self):
            return [SimpleNamespace(shape=[1, 15])]

        def run(self, unused, inputs):
            return [np.full((1, 15), self.value)]

    monkeypatch.setitem(
        sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=Model)
    )
    initial = {
        **state(),
        "joint_positions": dict.fromkeys(BODY_NAMES, 0.1),
        "joint_velocities": [0.0] * 29,
    }
    goal = RootGoal(initial, [0.1, 0], 0, "body", 400, 0.1)
    return RootWalkPolicy(
        tmp_path,
        BODY_NAMES,
        BODY_NAMES,
        initial,
        goal,
        "hold",
        dict.fromkeys(BODY_NAMES, (-2.0, 2.0)),
        dict.fromkeys(BODY_NAMES, 0.15),
    )


def test_root_entry_seeds_live_history_but_keeps_trained_height(root_policy):
    sensor = SimpleNamespace(base_ang_vel=[0, 0, 0], gravity_dir=[0, 0, -1])
    obs = root_policy.observation(sensor, np.zeros(3)).reshape(6, 86)
    assert np.all(obs == obs[0])
    assert obs[0, 3] == pytest.approx(0.74)
    np.testing.assert_allclose(obs[0, -15:], 0.15 / 0.25)
    result = root_policy.act_with_token(sensor, None, 0, True)
    assert result.q_target_isaaclab[0] == pytest.approx(0.15 + (-0.25 - 0.15) / 25)
    # Retain the previous raw ONNX action expected by the trained observation.
    np.testing.assert_allclose(root_policy.action, -1.0)


def test_root_hold_retains_loaded_joint_effort_through_all_motion_phases(root_policy):
    from robots.g1_sim.root_motion import ARM_NAMES, WAIST_NAMES

    policy = root_policy
    policy.goal = RootGoal(policy.state, [0.1, 0], 0, "body", 240, 0.1)
    policy.state["joint_velocities"] = np.linspace(-0.1, 0.1, 29).tolist()
    q = np.array([policy.state["joint_positions"][n] for n in policy.body_names])
    dq = np.array(policy.state["joint_velocities"])
    gains = SimpleNamespace(
        kp=np.full((1, 29), 100.0),
        kd=np.full((1, 29), 2.0),
        target_kp=np.full((1, 29), 100.0),
        target_kd=np.full((1, 29), 2.0),
    )
    for name in WAIST_NAMES:
        index = policy.sim_names.index(name)
        gains.target_kp[0, index] = 150.0
        gains.target_kd[0, index] = 5.0
    incoming_effort = gains.kp[0] * (policy.previous - q) - gains.kd[0] * dq
    policy.match_incoming_torque(gains)
    held_indices = [policy.body_names.index(n) for n in WAIST_NAMES + ARM_NAMES]
    sensor = SimpleNamespace(base_ang_vel=[0, 0, 0], gravity_dir=[0, 0, -1])
    phases = set()
    outputs = []
    for step in range(240):
        output = policy.act_with_token(sensor, None, step, True)
        outputs.append(output.q_target_isaaclab)
        phases.add(policy.goal.stage)
    assert phases == {"warmup", "drive", "brake"}
    efforts = gains.target_kp * (np.array(outputs) - q) - gains.target_kd * dq
    expected = np.broadcast_to(incoming_effort[held_indices], (240, len(held_indices)))
    np.testing.assert_allclose(efforts[:, held_indices], expected, atol=2e-6)
    # The locomotion posture command remains a measured angle, not a motor bias.
    np.testing.assert_allclose(policy.history[-1][4:7], 0.1)


def test_shared_hold_controller_follows_updated_upper_body_targets(
    root_policy, tmp_path
):
    from robots.g1_sim.root_motion import WalkPolicy

    policy = WalkPolicy(
        tmp_path,
        root_policy.body_names,
        root_policy.sim_names,
        root_policy.state,
        root_policy.goal,
        "hold",
        root_policy.limits,
        dict(zip(root_policy.body_names, root_policy.previous, strict=True)),
    )
    sensor = SimpleNamespace(base_ang_vel=[0, 0, 0], gravity_dir=[0, 0, -1])
    for step in range(25):
        policy.act_with_token(sensor, None, step, True)
    for target in (0.25, -0.1):
        policy.held["right_shoulder_pitch_joint"] = target
        policy.held["waist_yaw_joint"] = target
        for step in range(40):
            output = policy.act_with_token(sensor, None, step, True)
        for name in ("right_shoulder_pitch_joint", "waist_yaw_joint"):
            assert output.q_target_isaaclab[
                policy.body_names.index(name)
            ] == pytest.approx(target)


def test_root_model_selection_uses_measured_pose_not_command_deadband(root_policy):
    obs = np.zeros((1, 516))
    root_policy.goal.stage = "drive"
    # A small acceleration-limited command must not leave a distant goal standing.
    root_policy.network_action(obs, np.array([0.006, 0, 0]))
    assert root_policy.walking
    previous = root_policy.walk_blend
    for _ in range(30):
        root_policy.network_action(obs, np.zeros(3))
        assert 0 <= root_policy.walk_blend - previous <= 0.0400001
        previous = root_policy.walk_blend
    assert root_policy.walk_blend == 1.0
    root_policy.state.update(state(x=0.095))
    root_policy.network_action(obs, np.array([0.05, 0, 0]))
    assert not root_policy.walking  # Within the tighter stop tolerance.
    root_policy.state.update(state(x=0.085))
    root_policy.network_action(obs, np.array([0.05, 0, 0]))
    assert not root_policy.walking  # Remain balanced inside arrival tolerances.
    root_policy.state.update(state(x=0.07))
    root_policy.network_action(obs, np.zeros(3))
    assert root_policy.walking
    root_policy.goal.stage = "brake"
    root_policy.network_action(obs, np.array([0.1, 0, 0]))
    assert not root_policy.walking


def test_yaw_only_goal_can_activate_walk_from_small_commands(root_policy):
    root_policy.goal = RootGoal(state(), [0, 0], 5, "body", 400, 0.1)
    root_policy.goal.stage = "drive"
    root_policy.network_action(np.zeros((1, 516)), np.array([0, 0, 0.01]))
    assert root_policy.walking


def test_shared_balance_controller_retains_original_model_selection(root_policy):
    from robots.g1_sim.root_motion import WalkPolicy

    obs = np.zeros((1, 516))
    np.testing.assert_allclose(
        WalkPolicy.network_action(root_policy, obs, np.zeros(3)), -1
    )
    np.testing.assert_allclose(
        WalkPolicy.network_action(root_policy, obs, np.array([0.06, 0, 0])), 1
    )


def test_short_budget_still_contains_a_driving_window():
    goal = RootGoal(state(), [0.1, 0], 0, "body", 100, 0.1)
    commands = [goal.velocity(state()) for _ in range(100)]
    assert any(np.linalg.norm(c) > 0 for c in commands[25:40])
    np.testing.assert_allclose(commands[-1], 0)


def test_minimum_supported_speed_can_activate_walking(root_policy):
    root_policy.goal.stage = "drive"
    root_policy.network_action(np.zeros((1, 516)), np.array([0.05, 0, 0]))
    assert root_policy.walking
    assert root_policy.walk_blend > 0

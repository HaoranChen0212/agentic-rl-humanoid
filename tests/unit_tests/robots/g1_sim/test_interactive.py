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

"""Offline contracts for interactive command transport and humanoid geometry."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robots.g1_sim.channel import CommandChannel, write_json
from robots.g1_sim.geometry import sample_points, world_map
from robots.g1_sim.interactive_worker import InteractiveSession
from robots.g1_sim.kinematics import Kinematics, pose, transform


def test_channel_serializes_and_propagates_worker_error(tmp_path: Path) -> None:
    channel = CommandChannel(tmp_path)
    cancel = threading.Event()

    def worker() -> None:
        path = tmp_path / "request.json"
        for number in range(2):
            deadline = time.monotonic() + 5
            while not path.exists():
                assert time.monotonic() < deadline
                time.sleep(0.005)
            request = json.loads(path.read_text())
            path.unlink()
            response = (
                {"result": {"steps": 16}} if number == 0 else {"error": "invalid joint"}
            )
            write_json(tmp_path / (request["id"] + ".response.json"), response)

    thread = threading.Thread(target=worker)
    thread.start()
    assert channel.call("groot_act", {"chunks": 1}, cancel)["steps"] == 16
    with pytest.raises(ValueError, match="invalid joint"):
        channel.call("execute_upper_body", {}, cancel)
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_channel_timeout_invalidates_session_without_retry(tmp_path: Path) -> None:
    channel = CommandChannel(tmp_path)
    cancel = threading.Event()
    with pytest.raises(TimeoutError):
        channel.call("groot_act", {}, cancel, timeout_s=0.01)
    assert cancel.is_set()
    request = (tmp_path / "request.json").read_text()
    with pytest.raises(RuntimeError, match="Session channel failed"):
        channel.call("groot_act", {}, cancel)
    assert (tmp_path / "request.json").read_text() == request


def test_mesh_backprojection_and_saved_pixel_convention() -> None:
    depth = np.array([[1.0, 2.0], [np.inf, 0.0]])
    intrinsics = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]])
    matrix = transform([1.0, 2.0, 3.0], [1.0, 0.0, 0.0, 0.0])
    with np.errstate(invalid="ignore"):
        xyz = world_map(depth, intrinsics, matrix)
    np.testing.assert_allclose(xyz[0, 1], [1.5, 1.5, 5.0])
    points = sample_points(xyz, [[0, 1], [1, 0]])
    assert points[0]["xyz"] == [1.5, 1.5, 5.0]
    assert points[1]["xyz"] is None
    with pytest.raises(ValueError, match="outside"):
        sample_points(xyz, [[2, 0]])


@pytest.fixture
def model(tmp_path: Path) -> Kinematics:
    pytest.importorskip("scipy")
    links = ['<link name="pelvis"/>']
    joints = []
    for side, y in (("left", 1), ("right", -1)):
        for link in ("shoulder", "elbow", "wrist_yaw_link"):
            links.append(f'<link name="{side}_{link}"/>')
        joints.extend(
            [
                f'<joint name="{side}_shoulder_yaw_joint" type="revolute">'
                f'<parent link="pelvis"/><child link="{side}_shoulder"/>'
                f'<origin xyz="0 {y} 0"/><axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint>',
                f'<joint name="{side}_elbow_joint" type="revolute">'
                f'<parent link="{side}_shoulder"/><child link="{side}_elbow"/>'
                '<origin xyz="1 0 0"/><axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint>',
                f'<joint name="{side}_tip" type="fixed"><parent link="{side}_elbow"/>'
                f'<child link="{side}_wrist_yaw_link"/><origin xyz="1 0 0"/></joint>',
            ]
        )
    path = tmp_path / "robot.urdf"
    path.write_text('<robot name="two_arms">' + "".join(links + joints) + "</robot>")
    return Kinematics(path)


def test_dual_arm_ik_recovers_reachable_targets_and_preserves_input(
    model: Kinematics,
) -> None:
    seed = dict.fromkeys(model.limits, 0.1)
    goal = {name: 0.35 if "shoulder" in name else 0.5 for name in model.limits}
    base = transform([0.2, 0.3, 1.0], [0.9238795, 0, 0, 0.3826834])
    targets = {
        side: pose(model.fk(goal, side + "_wrist_yaw_link", base))
        for side in ("left", "right")
    }
    result = model.solve(seed, targets, base)
    assert result["converged"] and not result["executed"]
    assert result["collision_checked"] is False
    assert seed == dict.fromkeys(model.limits, 0.1)
    for side in targets:
        assert result["residuals"][side]["position_error_m"] < 1e-5


def test_ik_reports_unreachable_target(model: Kinematics) -> None:
    seed = dict.fromkeys(model.limits, 0.1)
    result = model.solve(seed, {"left": {"xyz": [100, 100, 100]}}, np.eye(4))
    assert not result["converged"]
    assert all(
        model.limits[name][0] <= value <= model.limits[name][1]
        for name, value in result["joint_targets"].items()
    )


@pytest.mark.parametrize("quat", [[0, 0, 0, 0], [1, 0, float("nan"), 0], [1, 0]])
def test_invalid_quaternion_is_rejected(quat: list[float]) -> None:
    with pytest.raises(ValueError, match="quaternion"):
        transform([0, 0, 0], quat)


def test_execution_with_large_cartesian_drift_is_not_target_reached() -> None:
    from robots.g1_sim.kinematics import assess_tracking

    target = {"xyz": [0, 0, 1], "quat_wxyz": [1, 0, 0, 0]}
    result = assess_tracking(target, {"xyz": [0.134, 0, 1], "quat_wxyz": [1, 0, 0, 0]})
    assert not result["target_reached"]
    assert result["achieved_position_error_m"] == pytest.approx(0.134)
    assert assess_tracking(target, target)["target_reached"]


def test_orientation_miss_cannot_pass_position_only_success() -> None:
    from robots.g1_sim.kinematics import assess_tracking

    target = {"xyz": [0, 0, 1], "quat_wxyz": [1, 0, 0, 0]}
    achieved = {"xyz": [0, 0, 1], "quat_wxyz": [0, 0, 0, 1]}
    assert not assess_tracking(target, achieved)["target_reached"]


def test_lift_residual_retains_sonic_targets_and_limits() -> None:
    from types import SimpleNamespace

    from robots.g1_sim.interactive_worker import JointResidual

    class NativePolicy:
        def act_with_token(self) -> SimpleNamespace:
            return SimpleNamespace(q_target_isaaclab=native)

    native = np.array([0.2, -0.4, 0.9])
    action = JointResidual(
        NativePolicy(),
        ["leg", "shoulder", "elbow"],
        {"shoulder": -0.1, "elbow": 0.2},
        {"shoulder": (-1.0, 1.0), "elbow": (-1.0, 1.0)},
    ).act_with_token()
    np.testing.assert_allclose(action.q_target_isaaclab, [0.2, -0.5, 1.0])
    np.testing.assert_allclose(native, [0.2, -0.4, 0.9])


def test_smoothing_preserves_history_across_policy_handoff() -> None:
    from types import SimpleNamespace

    from robots.g1_sim.interactive_worker import ArmTargetSmoother, SmoothedPolicy

    class Policy:
        def __init__(self, target: float) -> None:
            self.target = target

        def act_with_token(self) -> SimpleNamespace:
            return SimpleNamespace(q_target_isaaclab=np.array([0.7, self.target]))

    smoother = ArmTargetSmoother(["leg", "arm"], {"arm": -0.4})
    corrected = SmoothedPolicy(Policy(-0.6), smoother)
    first = corrected.act_with_token().q_target_isaaclab
    assert first[1] == pytest.approx(-0.44)
    native = SmoothedPolicy(Policy(0.2), smoother)
    second = native.act_with_token().q_target_isaaclab
    assert second[1] == pytest.approx(-0.4)
    assert first[0] == second[0] == 0.7
    for _ in range(100):
        last = native.act_with_token().q_target_isaaclab
    assert last[1] == pytest.approx(0.2, abs=1e-6)


def test_smoothing_reduces_alternating_target_changes() -> None:
    from robots.g1_sim.interactive_worker import ArmTargetSmoother

    smoother = ArmTargetSmoother(["arm", "leg"], {"arm": 0.0})
    history = []
    for index in range(100):
        target = np.array([0.08 if index % 2 else -0.08, 0.5])
        output = smoother.apply(target)
        history.append(output[0])
        assert output[1] == target[1]
        assert abs(target[0]) == 0.08
    assert np.ptp(history[-20:]) < 0.04
    assert np.max(np.abs(np.diff(history))) <= 0.04


def test_continuous_ik_limits_branch_motion_and_keeps_elbow_bent(
    model: Kinematics,
) -> None:
    seed = dict.fromkeys(model.limits, 0.4)
    goal = {name: 0.48 if "shoulder" in name else 0.65 for name in model.limits}
    target = pose(model.fk(goal, "right_wrist_yaw_link", np.eye(4)))
    reference = {n: v for n, v in seed.items() if n.startswith("right_")}
    previous = dict(reference)
    for _ in range(8):
        result = model.solve_continuous(
            seed, "right", target, np.eye(4), reference, previous
        )
        assert (
            max(abs(result["joint_targets"][n] - previous[n]) for n in previous)
            <= 0.100001
        )
        assert result["joint_targets"]["right_elbow_joint"] >= 0.12
        previous = result["joint_targets"]
    assert result["converged"]
    assert result["position_error_m"] < 0.01


def test_continuous_ik_reports_unreachable_pose_instead_of_unbounded_joint_motion(
    model: Kinematics,
) -> None:
    seed = dict.fromkeys(model.limits, 0.4)
    reference = {n: v for n, v in seed.items() if n.startswith("right_")}
    result = model.solve_continuous(
        seed,
        "right",
        {"xyz": [10, 10, 10], "quat_wxyz": [1, 0, 0, 0]},
        np.eye(4),
        reference,
        reference,
    )
    assert not result["converged"]
    assert all(
        abs(v - reference[n]) <= 0.100001 for n, v in result["joint_targets"].items()
    )


def test_continuous_ik_rejects_incompatible_starting_posture(model: Kinematics) -> None:
    seed = dict.fromkeys(model.limits, 0.0)
    reference = {n: v for n, v in seed.items() if n.startswith("right_")}
    with pytest.raises(ValueError, match="outside the posture corridor"):
        model.solve_continuous(
            seed,
            "right",
            pose(model.fk(seed, "right_wrist_yaw_link", np.eye(4))),
            np.eye(4),
            reference,
            reference,
        )


@pytest.mark.parametrize(
    "walk_assets, expected", [("/configured/wbc", True), ("", False)]
)
def test_robot_info_reports_configured_balance_controller(walk_assets, expected):
    session = object.__new__(InteractiveSession)
    session.controller_mode = "legacy"
    session.reference_codec = None
    session.reference_handoff = None
    session.reference_continuation = None
    session.paired_sft_dir = ""
    session.args = SimpleNamespace(control_hz=50, chunk_horizon=16)
    session.runtime = {
        "body_joint_names": ["waist_yaw_joint"],
        "action_joint_names": ["waist_yaw_joint"],
        "joint_limits": [[-1.0, 1.0]],
        "robot": SimpleNamespace(body_names=["torso_link"]),
    }
    session.walk_assets = walk_assets
    session.eef_experience = SimpleNamespace(mode="off", path=Path("unused.sqlite3"))

    info = session.get_robot_info()

    assert info["upper_body_balance_controller"] is expected
    assert info["move_root_backend"] == (
        "decoupled_g1_walk_balance" if expected else "not_configured"
    )
    assert info["upper_body_control_mode"] == "tool_full_body"

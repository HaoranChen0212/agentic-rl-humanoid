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

"""CPU tests with real Pink QPs and Pinocchio kinematics."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from robots.g1_sim.pink_motion import PinkArmMotion

pin = pytest.importorskip("pinocchio")
pytest.importorskip("pink")
pytest.importorskip("quadprog")


def update_wrist(path: Path, state: dict) -> None:
    model = pin.buildModelFromUrdf(str(path))
    data = model.createData()
    q = np.array([state["joint_positions"][n] for n in list(model.names)[1:]])
    pin.framesForwardKinematics(model, data, q)
    base = state["root_pose"]
    root = pin.SE3(pin.Quaternion(*base[3:]).matrix(), np.array(base[:3]))
    t = root * data.oMf[model.getFrameId("right_wrist_yaw_link")]
    state["wrist_poses"]["right"] = (
        t.translation.tolist()
        + np.roll(pin.Quaternion(t.rotation).coeffs(), 1).tolist()
    )


@pytest.fixture
def robot(tmp_path: Path) -> tuple[Path, dict]:
    parts = ['<robot name="arm"><link name="pelvis"/>']
    names = [
        "waist_yaw_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ]
    axes = ["0 0 1", "0 1 0", "1 0 0", "0 0 1", "0 1 0", "1 0 0", "0 1 0", "0 0 1"]
    parent = "pelvis"
    for i, (name, axis) in enumerate(zip(names, axes, strict=True)):
        child = "right_wrist_yaw_link" if i == 7 else f"link{i}"
        parts.append(
            f'<link name="{child}"/><joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{child}"/><origin xyz="0.04 0 0.04"/><axis xyz="{axis}"/><limit lower="-2" upper="2" velocity="2" effort="100"/></joint>'
        )
        parent = child
    path = tmp_path / "arm.urdf"
    path.write_text("".join(parts) + "</robot>")
    state = {
        "joint_positions": dict.fromkeys(names, 0.3),
        "root_pose": [0.1, -0.2, 0.7, 1, 0, 0, 0],
        "wrist_poses": {},
    }
    update_wrist(path, state)
    return path, state


def test_reachable_pose_velocity_limits_and_non_arm_ownership(robot) -> None:
    path, state = robot
    desired = copy.deepcopy(state)
    desired["joint_positions"]["right_elbow_joint"] += 0.06
    update_wrist(path, desired)
    target = desired["wrist_poses"]["right"]
    motion = PinkArmMotion(path, "right", state, target[:3], target[3:], 120, 0.02)
    for i in range(120):
        before = dict(state["joint_positions"])
        targets = motion.targets(state, i)
        assert "waist_yaw_joint" not in targets
        assert max(abs(targets[n] - before[n]) for n in targets) <= 0.01200001
        assert all(-2 <= v <= 2 for v in targets.values())
        state["joint_positions"].update(targets)
        update_wrist(path, state)
    assert motion.report(state)["target_reached"]


def test_measured_waist_and_base_motion_are_used(robot) -> None:
    path, state = robot
    target = list(state["wrist_poses"]["right"])
    motion = PinkArmMotion(path, "right", state, target[:3], None, 160, 0.02)
    for i in range(160):
        if i < 80:
            state["root_pose"][0] += 0.00005
            state["joint_positions"]["waist_yaw_joint"] += 0.0002
        state["joint_positions"].update(motion.targets(state, i))
        update_wrist(path, state)
    assert motion.report(state)["target_reached"]
    assert motion.spec["quat_wxyz"] == pytest.approx(target[3:])


def test_solver_success_does_not_imply_actual_tracking(robot) -> None:
    path, state = robot
    target = list(state["wrist_poses"]["right"][:3])
    target[2] += 0.03
    motion = PinkArmMotion(path, "right", state, target, None, 120, 0.02)
    motion.targets(state, 0)
    report = motion.report(state)
    assert report["ik"]["qp_solved"]
    assert not report["target_reached"]
    assert report["achieved_position_error_m"] == pytest.approx(0.03)


@pytest.mark.parametrize(
    "xyz,quat,error",
    [
        ([10, 0, 0], None, "displacement"),
        ([0, 0], None, "finite xyz"),
        ([float("nan"), 0, 0], None, "finite xyz"),
        ([0, 0, 0], [0, 0, 0, 0], "quaternion"),
    ],
)
def test_invalid_target_is_rejected(robot, xyz, quat, error) -> None:
    path, state = robot
    with pytest.raises(ValueError, match=error):
        PinkArmMotion(path, "right", state, xyz, quat, 120, 0.02)


def test_frame_mismatch_and_tracking_error_are_rejected(robot) -> None:
    path, state = robot
    target = list(state["wrist_poses"]["right"][:3])
    wrong = copy.deepcopy(state)
    wrong["wrist_poses"]["right"][0] += 0.02
    with pytest.raises(ValueError, match="frames disagree"):
        PinkArmMotion(path, "right", wrong, target, None, 120, 0.02)
    motion = PinkArmMotion(path, "right", state, target, None, 120, 0.02)
    state["joint_positions"]["right_elbow_joint"] += 0.21
    with pytest.raises(ValueError, match="tracking error"):
        motion.targets(state, 0)


def test_isolated_solver_reports_errors_and_reaps_its_process(robot) -> None:
    from robots.g1_sim.pink_motion import PinkProcess

    path, state = robot
    with PinkProcess(
        path, "right", state, state["wrist_poses"]["right"][:3], None, 120, 0.02
    ) as worker:
        targets = worker.targets(state, 0)
        assert set(targets) == {
            n for n in state["joint_positions"] if n.startswith("right_")
        }
        assert worker.report(state)["target_reached"]
        tilted = copy.deepcopy(state)
        tilted["root_pose"][3:] = [float(np.cos(0.2)), float(np.sin(0.2)), 0, 0]
        with pytest.raises(ValueError, match="body tilt"):
            worker.targets(tilted, 1)
    assert worker.process.poll() == 0


@pytest.mark.parametrize("steps", [0, 19, 161, 120.5, True])
def test_invalid_step_budget_is_rejected(robot, steps) -> None:
    path, state = robot
    with pytest.raises(ValueError, match="control steps"):
        PinkArmMotion(
            path, "right", state, state["wrist_poses"]["right"][:3], None, steps, 0.02
        )


def test_unreachable_target_stays_bounded_and_reports_failure(robot) -> None:
    path, state = robot
    state["joint_positions"] = dict.fromkeys(state["joint_positions"], 0.0)
    update_wrist(path, state)
    goal = list(state["wrist_poses"]["right"][:3])
    goal[0] += 0.14
    motion = PinkArmMotion(path, "right", state, goal, None, 120, 0.02)
    for i in range(120):
        before = dict(state["joint_positions"])
        targets = motion.targets(state, i)
        assert max(abs(targets[n] - before[n]) for n in targets) <= 0.01200001
        state["joint_positions"].update(targets)
        update_wrist(path, state)
    assert not motion.report(state)["target_reached"]


def test_measured_feedback_corrects_static_actuator_deflection(robot) -> None:
    path, state = robot
    target = list(state["wrist_poses"]["right"][:3])
    target[2] += 0.01
    motion = PinkArmMotion(path, "right", state, target, None, 160, 0.02)
    for i in range(160):
        commands = motion.targets(state, i)
        state["joint_positions"].update(commands)
        state["joint_positions"]["right_shoulder_roll_joint"] -= 0.08
        update_wrist(path, state)
    assert motion.report(state)["target_reached"]


def test_handoff_preserves_existing_actuator_command(robot) -> None:
    from robots.g1_sim.pink_motion import PinkProcess

    path, state = robot
    commands = dict(state["joint_positions"])
    commands["right_shoulder_roll_joint"] += 0.4
    with PinkProcess(
        path,
        "right",
        state,
        state["wrist_poses"]["right"][:3],
        None,
        120,
        0.02,
        joint_commands=commands,
    ) as worker:
        targets = worker.targets(state, 0)
        assert targets["right_shoulder_roll_joint"] == pytest.approx(
            commands["right_shoulder_roll_joint"], abs=0.012
        )
        assert worker.spec["initial_actuator_deflection_rad"][
            "right_shoulder_roll_joint"
        ] == pytest.approx(0.4)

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

"""Locomotion references must use the planner's supported speed range."""

from types import SimpleNamespace

import numpy as np
import pytest

from robots.g1_sim.reference_root import RootReferencePlan, move_root_reference


@pytest.mark.parametrize(
    "stage,speed,expected",
    [("drive", 0.02, 0.1), ("drive", 0.15, 0.15), ("settle", 0.03, 0), ("brake", 0, 0)],
)
def test_planner_speed_floor_and_idle_transition(stage, speed, expected):
    plan = RootReferencePlan.__new__(RootReferencePlan)
    plan.names = [f"joint_{i}" for i in range(29)]
    plan.mujoco_names = plan.names
    plan.control = SimpleNamespace(goal=SimpleNamespace(stage=stage))
    plan.trajectory = None
    plan.upper_body = "natural"
    plan.replans = 0
    captured = {}

    def run(outputs, inputs):
        captured.update(inputs)
        result = np.zeros((1, 32, 36), np.float32)
        result[:, :, 2] = 0.78
        result[:, :, 3] = 1
        return result, np.array([32])

    plan.model = SimpleNamespace(run=run)
    state = {
        "root_pose": [0, 0, 0.78, 1, 0, 0, 0],
        "joint_positions": dict.fromkeys(plan.names, 0),
    }
    plan._plan(0, state, np.array([0, speed, 0]))
    assert float(captured["target_vel"][0]) == pytest.approx(expected)
    assert int(captured["mode"][0]) == (1 if expected else 0)
    np.testing.assert_allclose(
        captured["movement_direction"][0], [0, 1 if expected else 0, 0]
    )


def test_unsupported_speed_rejected_before_querying_vla():
    with pytest.raises(ValueError, match="requires max_speed"):
        move_root_reference(None, [0, 0.04], 0, "world", "hold", 400, 0.05)


def test_hold_keeps_arm_references_but_leaves_waist_in_gait():
    from robots.g1_sim.root_motion import ARM_NAMES, BODY_NAMES

    plan = RootReferencePlan.__new__(RootReferencePlan)
    plan.names = BODY_NAMES
    plan.mujoco_names = BODY_NAMES
    initial = {
        "root_pose": [0, 0, 0.78, 1, 0, 0, 0],
        "joint_positions": dict.fromkeys(BODY_NAMES, 0.3),
    }
    plan.control = SimpleNamespace(goal=SimpleNamespace(stage="drive"), initial=initial)
    plan.trajectory = None
    plan.upper_body = "hold"
    plan.replans = 0

    def run(outputs, inputs):
        result = np.zeros((1, 32, 36), np.float32)
        result[:, :, 2] = 0.78
        result[:, :, 3] = 1
        result[:, :, 7:] = 0.1
        return result, np.array([32])

    plan.model = SimpleNamespace(run=run)
    plan._plan(0, initial, np.array([0, 0.1, 0]))
    q = plan.trajectory.joints(0.2)
    for name in ARM_NAMES:
        assert q[BODY_NAMES.index(name)] == pytest.approx(0.3)
    assert q[BODY_NAMES.index("waist_roll_joint")] == pytest.approx(0.1)

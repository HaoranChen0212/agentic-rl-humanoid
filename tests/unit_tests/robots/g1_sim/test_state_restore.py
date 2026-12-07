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

"""Physical restoration fidelity and native-prefix validation regressions."""

import copy
import json

import numpy as np
import pytest

from robots.g1_sim.state_restore import (
    compare_state,
    load_prefix,
    recorded_controller_state,
)


@pytest.fixture
def state():
    pose = [0, 0, 1, 1, 0, 0, 0]
    return {
        "steps": 0,
        "terminal_reason": None,
        "root_pose": pose.copy(),
        "root_velocity": [0] * 6,
        "joint_positions": {"a": 0, "b": 1},
        "joint_velocities": [0, 0],
        "rigid_states": {"object": pose + [0] * 6, "placement": pose + [0] * 6},
        "wrist_poses": {"left": pose.copy(), "right": pose.copy()},
        "hand_commands": {"left": 1, "right": 0},
    }


def test_quaternion_sign_and_joint_dictionary_order_are_equivalent(state):
    actual = copy.deepcopy(state)
    actual["root_pose"][3] = -1
    actual["joint_positions"] = {"b": 1, "a": 0}
    assert compare_state(state, actual)["within_tolerance"]


@pytest.mark.parametrize(
    "component",
    [
        "root_pose",
        "root_velocity",
        "joint_velocities",
        "object_velocity",
        "wrist",
        "hand",
        "frame",
    ],
)
def test_restoration_rejects_matching_positions_with_other_state_drift(
    state, component
):
    actual = copy.deepcopy(state)
    if component in ("root_pose", "root_velocity", "joint_velocities"):
        actual[component][0] += 0.1
    elif component == "object_velocity":
        actual["rigid_states"]["object"][7] = 0.1
    elif component == "wrist":
        actual["wrist_poses"]["right"][0] = 0.1
    elif component == "hand":
        actual["hand_commands"]["right"] = 1
    else:
        actual["steps"] = 1
    assert not compare_state(state, actual)["within_tolerance"]


def test_nonfinite_state_does_not_pass(state):
    actual = copy.deepcopy(state)
    actual["joint_velocities"][0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        compare_state(state, actual)


@pytest.fixture
def recording(tmp_path, state):
    (tmp_path / "recording-complete.json").write_text(
        json.dumps({"finalized": True, "control_steps": 1})
    )
    (tmp_path / "analysis-meta.json").write_text(json.dumps({"task": "task1"}))
    after = copy.deepcopy(state)
    after["steps"] = 1
    rows = [
        {"state": state, "action": None},
        {
            "state": after,
            "action": {
                "kind": "policy",
                "sonic_token": [0] * 64,
                "left_hand": 1,
                "right_hand": 0,
                "pre_control_step": 0,
                "hand_overrides": None,
                "joint_overrides": None,
            },
        },
    ]
    (tmp_path / "trajectory.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return tmp_path, rows


def test_prefix_preserves_source_and_accepts_initial_frame(recording):
    path, rows = recording
    initial = load_prefix(str(path), 0)
    assert initial["rows"] == rows[:1]
    assert len(initial["source_sha256"]) == 64
    assert load_prefix(str(path), 1)["rows"] == rows


@pytest.mark.parametrize(
    "change", ["correction", "misaligned", "terminal", "token", "nonfinite_state"]
)
def test_invalid_prefix_rejected_before_reset(recording, change):
    path, rows = recording
    if change == "correction":
        rows[1]["action"]["kind"] = "correction"
    elif change == "misaligned":
        rows[1]["action"]["pre_control_step"] = 9
    elif change == "terminal":
        rows[1]["state"]["terminal_reason"] = "success"
    elif change == "nonfinite_state":
        rows[1]["state"]["root_velocity"][0] = float("nan")
    else:
        rows[1]["action"]["sonic_token"] = [0] * 63
    (path / "trajectory.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError):
        load_prefix(str(path), 1)


def test_controller_uses_body_angular_velocity_and_native_joint_order(state):
    state["root_pose"][3:] = [2**-0.5, 0, 0, 2**-0.5]
    state["root_velocity"][3:] = [1, 0, 0]
    state["joint_velocities"] = [2, 3]
    result = recorded_controller_state(state, ["a", "b"], ["b", "a"])
    np.testing.assert_allclose(result["base_ang_vel"], [0, -1, 0], atol=1e-6)
    np.testing.assert_array_equal(result["joint_position"], [1, 0])
    np.testing.assert_array_equal(result["joint_vel_isaaclab"], [3, 2])

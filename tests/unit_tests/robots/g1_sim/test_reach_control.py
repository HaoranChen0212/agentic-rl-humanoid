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

"""Closed-loop reach contracts against deterministic pose-dependent plant edges."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from robots.g1_sim.reach_control import reach_eef, reach_root
from robots.g1_sim.root_motion import BODY_NAMES


class Plant:
    def __init__(self, path, gain=0.7, bias=0.012):
        self.run_dir = path
        self.controller_mode = "reference"
        self.reference_continuation = None
        self.slot = SimpleNamespace(active=True)
        self.gain, self.bias = gain, bias
        self.s = {
            "steps": 0,
            "wrist_poses": {"right": [0, 0, 1, 1, 0, 0, 0]},
            "root_pose": [0, 0, 0.8, 1, 0, 0, 0],
            "root_velocity": [0] * 6,
            "joint_positions": dict.fromkeys(BODY_NAMES, 0),
            "hand_commands": {"left": 1.0, "right": 1.0},
            "fall": False,
        }
        self.commands = []

    def state(self):
        return copy.deepcopy(self.s)

    def move_eef_to(self, arm, xyz, quat, steps):
        self.commands.append(xyz)
        p = np.asarray(self.s["wrist_poses"][arm][:3])
        end = p + self.gain * (np.asarray(xyz) - p) - np.array([self.bias, 0, 0])
        self.s["wrist_poses"][arm] = [*end, *quat]
        self.s["steps"] += steps
        return {
            "executed_steps": steps,
            "state": self.state(),
            "balance": {"stop_reason": None},
        }

    def move_root(self, offset, yaw, frame, upper, steps, speed):
        self.commands.append(offset)
        self.s["root_pose"][:2] = (
            np.asarray(self.s["root_pose"][:2]) + 0.7 * np.asarray(offset)
        ).tolist()
        self.s["steps"] += steps
        return {
            "executed_steps": steps,
            "state": self.state(),
            "stop_reason": "step_budget",
        }


def test_measured_reach_compensates_bias_and_preserves_desired_goal(tmp_path):
    plant = Plant(tmp_path)
    result = reach_eef(plant, "right", [0.08, 0, 1], None, 420, 0.008, 5, 0.025)
    first = result["rounds"][0]["desired_position_error_m"]
    assert result["target_reached"]
    assert result["achieved_position_error_m"] < first * 0.3
    assert result["desired_xyz"] == [0.08, 0, 1]
    assert len(result["rounds"]) > 1
    assert all(np.linalg.norm(r["offset_m"]) <= 0.02500001 for r in result["rounds"])
    assert result["executed_steps"] <= 420


def test_stalled_motion_is_not_reported_as_arrival(tmp_path):
    plant = Plant(tmp_path, gain=0, bias=0)
    result = reach_eef(plant, "right", [0.08, 0, 1], None, 600, 0.008, 5, 0.025)
    assert result["stop_reason"] == "no_progress"
    assert not result["target_reached"]
    assert result["executed_steps"] < 600


def test_invalid_target_never_moves(tmp_path):
    plant = Plant(tmp_path)
    with pytest.raises(ValueError, match="0.12"):
        reach_eef(plant, "right", [0.2, 0, 1], None, 320, 0.008, 5, 0.025)
    assert plant.commands == []


def test_root_corrections_keep_original_world_goal(tmp_path):
    plant = Plant(tmp_path)
    result = reach_root(plant, [0.1, 0], 0, "body", 600, 0.02, 0.04)
    assert result["desired_xy"] == [0.1, 0]
    assert result["target_reached"]
    assert result["achieved_position_error_m"] < 0.02
    assert result["executed_steps"] <= 600


def test_stability_guard_wins_over_position_arrival(tmp_path):
    plant = Plant(tmp_path, gain=1, bias=0)
    original = plant.move_eef_to

    def guarded(*args):
        result = original(*args)
        result["balance"]["stop_reason"] = "root_height"
        return result

    plant.move_eef_to = guarded
    result = reach_eef(plant, "right", [0.08, 0, 1], None, 420, 0.008, 5, 0.025)
    assert result["achieved_position_error_m"] < 0.008
    assert not result["target_reached"]
    assert result["stop_reason"] == "stability_guard"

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

"""Released placement must survive physical dwell and reject held or dropped objects."""

from copy import deepcopy

import numpy as np
import pytest

from robots.g1_sim.placement import PlacementValidation

GEOMETRY = {
    "object": {"min": [-0.090023, -0.048796, 0], "max": [0.090023, 0.048796, 0.063783]},
    "placement": {
        "min": [-0.151082, -0.041922, -0.143844],
        "max": [0.150950, 0.039636, 0.157711],
    },
}


def placed_state() -> dict:
    """Construct the Task1 asset frame with a released object inside the basket."""
    return {
        "steps": 0,
        "success_metrics": {"ok": True, "max_object_lift": 0.1},
        "rigid_states": {
            "object": [0, 0, 0.78, 0.70710678, 0, 0, 0.70710678, 0, 0, 0, 0, 0, 0],
            "placement": [0, 0, 0.8, 0.70710678, 0.70710678, 0, 0, 0, 0, 0, 0, 0, 0],
        },
        "wrist_poses": {
            "right": [0.4, 0, 1, 1, 0, 0, 0],
            "left": [0.4, 0.3, 1, 1, 0, 0, 0],
        },
        "hand_commands": {"right": 1, "left": 1},
        "fall": False,
    }


def test_requires_continuous_dwell_and_retains_native_event() -> None:
    tracker = PlacementValidation(50, GEOMETRY)
    state = placed_state()
    for step in range(99):
        state["steps"] = step
        assert not tracker.update(state)["verified_placement"]
    state["steps"] = 99
    assert tracker.update(state)["verified_placement"]
    assert tracker.first_native_step == 0
    for _ in range(10):
        tracker.update(state)
    assert tracker.stable_steps == 100
    state["steps"] = 101
    assert not tracker.update(state)["verified_placement"]
    assert tracker.stable_steps == 1


@pytest.mark.parametrize(
    "failure", ["closed", "near", "floor", "outside", "fast", "high", "fall"]
)
def test_native_success_cannot_substitute_for_completed_placement(failure: str) -> None:
    state = deepcopy(placed_state())
    if failure == "closed":
        state["hand_commands"]["right"] = 0
    elif failure == "near":
        state["wrist_poses"]["right"][:3] = [0, 0, 0.85]
    elif failure == "floor":
        state["rigid_states"]["object"][2] = 0.05
    elif failure == "outside":
        state["rigid_states"]["object"][0] = 0.15
    elif failure == "fast":
        state["rigid_states"]["object"][7] = 0.05
    elif failure == "high":
        state["rigid_states"]["object"][2] = 0.9
    else:
        state["fall"] = True
    tracker = PlacementValidation(50, GEOMETRY)
    for step in range(110):
        state["steps"] = step
        assert not tracker.update(state)["verified_placement"]
    assert tracker.first_native_step == 0
    assert tracker.stable_steps == 0


def test_world_rotation_preserves_basket_local_containment() -> None:
    from scipy.spatial.transform import Rotation

    state = placed_state()
    rotation = Rotation.from_euler("z", 0.7)
    for pose in state["rigid_states"].values():
        pose[:3] = (rotation.apply(pose[:3]) + [1, 2, 0]).tolist()
        pose[3:7] = np.roll(
            (rotation * Rotation.from_quat(np.roll(pose[3:7], -1))).as_quat(), 1
        ).tolist()
    for pose in state["wrist_poses"].values():
        pose[:3] = (rotation.apply(pose[:3]) + [1, 2, 0]).tolist()
    assert all(PlacementValidation(50, GEOMETRY).update(state)["checks"].values())


def test_scaled_asset_bounds_change_containment_without_changing_dwell() -> None:
    state = placed_state()
    state["rigid_states"]["object"][1] = 0.035
    actual = PlacementValidation(50, GEOMETRY)
    stale = deepcopy(GEOMETRY)
    stale["placement"]["min"][2] /= 1.15
    stale["placement"]["max"][2] /= 1.15
    assert actual.update(state)["checks"]["inside_basket_xy"]
    assert not PlacementValidation(50, stale).update(state)["checks"][
        "inside_basket_xy"
    ]
    assert not actual.report["verified_placement"]

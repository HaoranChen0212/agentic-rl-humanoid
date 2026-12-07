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

"""Reference layout, time, orientation and velocity regressions, without models."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.g1_sim.sonic_reference import (
    MotionReference,
    ReferenceTrajectory,
    edit_joint_trajectory,
    rotation_from_6d,
)


def test_training_layout_separates_positions_before_velocities():
    positions = np.arange(290).reshape(10, 29).astype(float)
    velocities = 1000 + positions
    orientations = np.tile(np.eye(3)[:, :2].reshape(6), (10, 1))
    command = np.r_[positions.ravel(), velocities.ravel()].reshape(10, 58)
    decoded = np.c_[command, orientations]
    result = MotionReference.unpack(decoded)
    np.testing.assert_array_equal(result.positions, positions)
    np.testing.assert_array_equal(result.velocities, velocities)
    np.testing.assert_array_equal(result.pack(), decoded)
    assert not np.array_equal(decoded[:, :29], positions)


def test_reference_windows_advance_in_time_instead_of_being_concatenated():
    times = np.arange(101) * 0.02
    q = np.tile(times[:, None], (1, 29))
    quats = np.tile([1, 0, 0, 0], (101, 1))
    trajectory = ReferenceTrajectory(times, q, quats)
    first = trajectory.sample(0.2, [1, 0, 0, 0])
    second = trajectory.sample(0.3, [1, 0, 0, 0])
    np.testing.assert_allclose(first.positions[1:], second.positions[:-1], atol=1e-6)
    np.testing.assert_allclose(second.velocities, 1)
    held = trajectory.sample(2, [1, 0, 0, 0])
    np.testing.assert_allclose(held.positions, 2)
    np.testing.assert_allclose(held.velocities, 0)


def test_root_frame_changes_do_not_rotate_world_reference():
    times = np.array([0, 1])
    trajectory = ReferenceTrajectory(
        times, np.zeros((2, 29)), np.tile([1, 0, 0, 0], (2, 1))
    )
    quat = Rotation.from_euler("z", 90, degrees=True).as_quat()[[3, 0, 1, 2]]
    result = trajectory.sample(0, quat)
    rotations = rotation_from_6d(result.orientations)
    expected = Rotation.from_euler("z", -90, degrees=True).as_matrix()
    np.testing.assert_allclose(rotations, np.tile(expected, (10, 1, 1)), atol=1e-7)


def test_edit_updates_velocities_and_preserves_unedited_joints():
    reference = MotionReference(
        np.zeros((10, 29)),
        np.zeros((10, 29)),
        np.tile(np.eye(3)[:, :2].reshape(6), (10, 1)),
    )
    names = [f"joint_{i}" for i in range(29)]
    trajectory = edit_joint_trajectory(
        reference, [1, 0, 0, 0], names, {"joint_4": np.linspace(0, 0.2, 101)}, 100, 0.02
    )
    window = trajectory.sample(0.8, [1, 0, 0, 0])
    np.testing.assert_allclose(window.velocities[:, 4], 0.1, atol=1e-6)
    np.testing.assert_allclose(window.positions[:, [0, 3, 5, 28]], 0)
    np.testing.assert_allclose(window.velocities[:, [0, 3, 5, 28]], 0)
    assert trajectory.sample(0, [1, 0, 0, 0]).positions[0, 4] == 0


def test_invalid_orientation_and_reference_are_rejected():
    with pytest.raises(ValueError, match="degenerate"):
        rotation_from_6d(np.zeros(6))
    with pytest.raises(ValueError, match="640 finite"):
        MotionReference.unpack(np.full(640, np.nan))
    with pytest.raises(ValueError, match="increasing"):
        ReferenceTrajectory(
            np.array([0, 0]), np.zeros((2, 29)), np.tile([1, 0, 0, 0], (2, 1))
        )


def test_feedback_stays_in_reference_space_and_respects_limits():
    from types import SimpleNamespace

    from robots.g1_sim.reference_control import ReferenceController

    control = ReferenceController.__new__(ReferenceController)
    control.index = 20
    control.dt = 0.02
    control.names = [f"joint_{i}" for i in range(29)]
    control.feedback_names = ["joint_4"]
    control.reference_bias = np.zeros(29)
    control.session = SimpleNamespace(
        runtime={"joint_limits": {"joint_4": (-0.25, 0.25)}}
    )
    state = {"joint_positions": {"joint_4": -0.1}}
    for _ in range(100):
        reference = MotionReference(
            np.full((10, 29), 0.2), np.zeros((10, 29)), np.zeros((10, 6))
        )
        control.track_reference(reference, state)
    assert 0 < control.reference_bias[4] <= 0.15
    assert np.max(reference.positions[:, 4]) <= 0.25
    np.testing.assert_allclose(reference.positions[:, 0], 0.2)
    np.testing.assert_allclose(reference.velocities[:, 0], 0)
    np.testing.assert_allclose(
        reference.velocities[reference.positions[:, 4] == 0.25, 4], 0
    )
    # No dynamic controller, actuator target, or gain interface was needed.


def test_reference_feedback_waits_for_entry_blend():
    from robots.g1_sim.reference_control import ReferenceController

    control = ReferenceController.__new__(ReferenceController)
    control.index = 0
    reference = MotionReference(
        np.zeros((10, 29)), np.zeros((10, 29)), np.zeros((10, 6))
    )
    control.track_reference(reference, {})
    np.testing.assert_allclose(reference.positions, 0)
    np.testing.assert_allclose(reference.velocities, 0)


def test_continuation_advances_time_and_preserves_world_orientation(tmp_path):
    from scipy.spatial.transform import Rotation

    from robots.g1_sim.reference_control import ReferenceContinuation
    from robots.g1_sim.sonic_reference import rotation_from_6d

    velocity = np.full((10, 29), 0.2)
    positions = np.arange(10)[:, None] * 0.1 * velocity
    orientation = np.tile([1, 0, 0, 1, 0, 0], (10, 1))
    reference = MotionReference(positions, velocity, orientation)
    saved = ReferenceContinuation(np.zeros(64), reference, [1, 0, 0, 0], 42, tmp_path)
    new_root = Rotation.from_euler("z", 0.2)
    advanced = saved.next_reference(0.02, new_root.as_quat()[[3, 0, 1, 2]].tolist())
    np.testing.assert_allclose(
        advanced.positions[:9, 0], 0.2 * (np.arange(9) * 0.1 + 0.02)
    )
    np.testing.assert_allclose(advanced.velocities[:9], 0.2)
    np.testing.assert_allclose(advanced.positions[-1], 0.18)
    np.testing.assert_allclose(advanced.velocities[-1], 0)
    world = new_root * Rotation.from_matrix(rotation_from_6d(advanced.orientations))
    np.testing.assert_allclose(world.magnitude(), 0, atol=1e-8)


def test_explicit_reference_velocities_must_match_positions():
    with pytest.raises(ValueError, match="velocities"):
        ReferenceTrajectory(
            np.array([0, 1]),
            np.zeros((2, 29)),
            np.tile([1, 0, 0, 0], (2, 1)),
            np.zeros((1, 29)),
        )

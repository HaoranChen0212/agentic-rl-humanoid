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

"""Preserve physical PD effort when transferring root-control ownership."""

from types import SimpleNamespace

import numpy as np
import pytest

from robots.g1_sim.root_motion import RootWalkPolicy


def transfer_policy():
    policy = RootWalkPolicy.__new__(RootWalkPolicy)
    policy.body_names = ["joint_b", "joint_a"]
    policy.sim_names = ["joint_a", "joint_b"]
    policy.lower_indices = [0, 1]
    policy.defaults = np.zeros(2)
    policy.config = {"action_scale": 0.25}
    policy.previous = np.array([0.0, 0.8])
    policy.state = {
        "joint_positions": {"joint_a": 0.2, "joint_b": -0.3},
        "joint_velocities": [0.4, -0.6],
    }
    policy.limits = dict.fromkeys(policy.body_names, (-2, 2))
    gains = SimpleNamespace(
        kp=np.array([[30.0, 50.0]]),
        kd=np.array([[2.0, 3.0]]),
        target_kp=np.array([[150.0, 200.0]]),
        target_kd=np.array([[5.0, 4.0]]),
    )
    return policy, gains


def test_gain_transfer_preserves_effort_with_different_joint_orders():
    policy, gains = transfer_policy()
    before = policy.previous.copy()
    policy.match_incoming_torque(gains)
    for i, name in enumerate(policy.body_names):
        j = policy.sim_names.index(name)
        q = policy.state["joint_positions"][name]
        dq = policy.state["joint_velocities"][j]
        old = gains.kp[0, j] * (before[i] - q) - gains.kd[0, j] * dq
        new = (
            gains.target_kp[0, j] * (policy.previous[i] - q)
            - gains.target_kd[0, j] * dq
        )
        assert new == pytest.approx(old, abs=1e-12)
    assert policy.entry_torque_error < 1e-12
    np.testing.assert_allclose(policy.action, policy.previous / 0.25)


def test_unachievable_transfer_rejects_before_changing_entry_targets():
    policy, gains = transfer_policy()
    before = policy.previous.copy()
    policy.limits = dict.fromkeys(policy.body_names, (-0.01, 0.01))
    with pytest.raises(ValueError, match="joint target limits"):
        policy.match_incoming_torque(gains)
    np.testing.assert_array_equal(policy.previous, before)


def test_equal_gains_preserve_incoming_targets():
    policy, gains = transfer_policy()
    gains.target_kp = gains.kp.copy()
    gains.target_kd = gains.kd.copy()
    before = policy.previous.copy()
    policy.match_incoming_torque(gains)
    np.testing.assert_allclose(policy.previous, before, atol=1e-12)


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_target_stiffness_rejects_transfer(value):
    policy, gains = transfer_policy()
    gains.target_kp[0, 0] = value
    before = policy.previous.copy()
    with pytest.raises(ValueError, match="positive target stiffness"):
        policy.match_incoming_torque(gains)
    np.testing.assert_array_equal(policy.previous, before)

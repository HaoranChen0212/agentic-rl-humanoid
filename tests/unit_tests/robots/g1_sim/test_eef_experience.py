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

"""EEF learning contracts with a measured plant edge and real persistent storage."""

import copy
import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robots.g1_sim.eef_experience import EefExperience, controller_signature
from robots.g1_sim.eef_model import pose_vector, world_pose
from robots.g1_sim.interactive_worker import InteractiveSession
from robots.g1_sim.reach_control import response_features
from robots.g1_sim.root_motion import BODY_NAMES


@pytest.fixture
def state():
    return {
        "steps": 0,
        "wrist_poses": {"right": [0, 0, 1, 1, 0, 0, 0]},
        "root_pose": [0, 0, 0.8, 1, 0, 0, 0],
        "root_velocity": [0] * 6,
        "joint_positions": dict.fromkeys(BODY_NAMES, 0),
        "joint_velocities": [0] * len(BODY_NAMES),
        "hand_commands": {"left": 1.0, "right": 1.0},
        "rigid_states": {"object": [0, 0.4, 0.8, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]},
        "fall": False,
        "terminal_reason": None,
    }


def context():
    from robots.g1_sim.sonic_reference import MotionReference

    reference = MotionReference(
        np.zeros((10, 29)), np.zeros((10, 29)), np.tile([1, 0, 0, 1, 0, 0], (10, 1))
    )
    return {"token": [0.0] * 64, "reference": reference.pack().tolist()}


def execute(
    store,
    state,
    path,
    bias=(0.006, -0.004, 0.005),
    compensate=True,
    vector=None,
    rotation_bias=(0.04, -0.03, 0.02),
):
    vector = np.array([0, 2, 4, 0, 0, 0]) if vector is None else np.asarray(vector)
    xyz, quat = world_pose(state, "right", vector)
    plan = store.plan(state, "right", xyz, quat, 120, True, compensate, context())
    command = pose_vector(
        state, "right", plan["command_xyz"], plan["command_quat_wxyz"]
    )
    # A coupled measured plant, independent of the estimator's chosen model.
    matrix = np.eye(6)
    matrix[0, 1], matrix[2, 4], matrix[4, 0] = 0.06, 0.03, -0.04
    residual = np.r_[np.asarray(bias) / 0.01, np.asarray(rotation_bias) / np.deg2rad(4)]
    actual_xyz, actual_quat = world_pose(state, "right", matrix @ command + residual)
    after = copy.deepcopy(state)
    after["steps"] += 120
    after["wrist_poses"]["right"] = actual_xyz + actual_quat
    result = {
        "executed_steps": 120,
        "state": after,
        "action_directory": str(path),
        "achieved_rotation_error_rad": 0.0,
    }
    return plan, result, store.record(state, "right", plan, result)


def collect(store, state, tmp_path, noisy=False):
    center = np.array([0.0, 2, 4, 0, 0, 0])
    vectors = (
        [center]
        + [center + sign * np.eye(6)[axis] for axis in range(6) for sign in (1, -1)]
        + [center] * 3
    )
    vectors += [
        center + delta
        for delta in (
            [0.3, -0.3, 0.2, 0.25, 0, 0],
            [-0.3, 0.3, -0.2, 0, -0.25, 0],
            [0.4, 0.2, -0.3, 0, 0, 0.25],
            [-0.4, -0.2, 0.3, -0.25, 0, 0],
        )
    ]
    for i, vector in enumerate(vectors):
        kwargs = {"bias": (0.02 * (-1) ** i, 0, 0)} if noisy else {}
        execute(
            store, state, tmp_path / str(i), compensate=False, vector=vector, **kwargs
        )


def test_learning_requires_calibration_and_improves_both_pose_metrics(tmp_path, state):
    path = tmp_path / "responses.sqlite3"
    store = EefExperience(path, "controller")
    first, result, measured = execute(store, state, tmp_path / "cold")
    second, _, _ = execute(store, state, tmp_path / "second")
    assert first["support"] == 0 and second["support"] == 1
    assert first["command_xyz"] == second["command_xyz"] == first["desired_xyz"]
    assert second["reason"] == "insufficient_calibrated_support"
    assert measured["record_id"] in second["evidence"]
    collect(store, state, tmp_path)
    frozen = EefExperience(path, "controller", "frozen")
    direct, _, baseline = execute(frozen, state, tmp_path / "direct", compensate=False)
    adapted, _, improved = execute(frozen, state, tmp_path / "adapted")
    assert adapted["model"]["accepted"]
    assert adapted["steps"] == first["steps"] == result["executed_steps"] == 120
    assert improved["goal_error_m"] < baseline["goal_error_m"] * 0.5
    assert (
        improved["goal_rotation_error_rad"] < baseline["goal_rotation_error_rad"] * 0.5
    )
    assert not set(adapted["training_evidence"]) & set(adapted["calibration_evidence"])
    assert adapted["model"]["calibration_count"] >= 4
    assert np.linalg.norm(adapted["offset_m"]) <= 0.008 + 1e-10
    assert adapted["orientation_offset_rad"] <= np.deg2rad(3) + 1e-10
    restarted = EefExperience(path, "controller", "frozen")
    assert execute(restarted, state, tmp_path / "restart")[0] == adapted
    assert direct["command_xyz"] == direct["desired_xyz"]
    assert direct["predicted_actual_xyz"] is not None
    assert baseline["prediction_error_m"] < 0.001


@pytest.mark.parametrize(
    "change",
    [
        "steps",
        "continuation",
        "hand",
        "posture",
        "velocity",
        "object",
        "orientation",
        "signature",
    ],
)
def test_mismatched_context_does_not_reuse_bias(tmp_path, state, change):
    path = tmp_path / "r.sqlite3"
    store = EefExperience(path, "controller")
    execute(store, state, tmp_path / "a")
    steps, continuous, quat = 120, True, None
    if change == "steps":
        steps = 100
    if change == "continuation":
        continuous = False
    if change == "hand":
        state["hand_commands"]["right"] = 0
    if change == "posture":
        state["joint_positions"]["right_elbow_joint"] = 1
    if change == "velocity":
        state["root_velocity"][0] = 1
    if change == "object":
        state["rigid_states"]["object"][0] += 0.1
    if change == "orientation":
        quat = [np.cos(0.3), 0, 0, np.sin(0.3)]
    if change == "signature":
        store = EefExperience(path, "changed")
    plan = store.plan(
        state, "right", [0, 0.02, 1.04], quat, steps, continuous, True, context()
    )
    assert plan["support"] == 0
    assert plan["command_xyz"] == plan["desired_xyz"]


def test_frozen_snapshot_excludes_later_writes_and_never_updates(tmp_path, state):
    path = tmp_path / "r.sqlite3"
    online = EefExperience(path, "controller")
    execute(online, state, tmp_path / "a")
    frozen = EefExperience(path, "controller", "frozen")
    execute(online, state, tmp_path / "b")
    _, _, response = execute(frozen, state, tmp_path / "c")
    assert response["support"] == 1 and not response["saved"]
    assert response["snapshot_sha256"]
    assert (
        EefExperience(path, "controller", "frozen").snapshot_sha256
        != frozen.snapshot_sha256
    )
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM responses").fetchone()[0] == 2


@pytest.mark.parametrize("kind", ["partial", "fall", "guard", "zero"])
def test_abnormal_responses_are_retained_but_not_trained(tmp_path, state, kind):
    store = EefExperience(tmp_path / "r.sqlite3", "controller")
    plan = store.plan(state, "right", [0, 0.02, 1.04], None, 120, True, True)
    result = {
        "state": copy.deepcopy(state),
        "executed_steps": 120,
        "action_directory": str(tmp_path / "a"),
        "achieved_rotation_error_rad": 0.0,
    }
    if kind == "partial":
        result["executed_steps"] = 90
    if kind == "zero":
        result["executed_steps"] = 0
    if kind == "fall":
        result["state"]["fall"] = True
    if kind == "guard":
        result["balance"] = {"stop_reason": "root_tilt"}
    response = store.record(state, "right", plan, result)
    assert response["saved"] and not response["eligible"]
    assert (
        store.plan(state, "right", [0, 0.02, 1.04], None, 120, True, True)["support"]
        == 0
    )


def test_conflicting_samples_disable_compensation(tmp_path, state):
    store = EefExperience(tmp_path / "r.sqlite3", "controller")
    collect(store, state, tmp_path, noisy=True)
    plan = store.plan(state, "right", [0, 0.02, 1.04], None, 120, True, True, context())
    assert not plan["model"]["accepted"]
    assert plan["command_xyz"] == plan["desired_xyz"]


def test_reference_context_is_required_and_matched(tmp_path, state):
    store = EefExperience(tmp_path / "r.sqlite3", "controller")
    collect(store, state, tmp_path)
    missing = store.plan(state, "right", [0, 0.02, 1.04], None, 120, True, True)
    assert missing["support"] == 0 and missing["reason"] == "missing_reference_context"
    changed = context()
    changed["token"] = [1.0] * 64
    plan = store.plan(state, "right", [0, 0.02, 1.04], None, 120, True, True, changed)
    assert plan["support"] == 0 and plan["command_xyz"] == plan["desired_xyz"]
    changed["token"] = [float("nan")] * 64
    with pytest.raises(ValueError, match="finite"):
        store.plan(state, "right", [0, 0.02, 1.04], None, 120, True, True, changed)


def test_transactional_append_and_idempotence(tmp_path, state):
    path = tmp_path / "r.sqlite3"
    store = EefExperience(path, "controller")
    plan, result, _ = execute(store, state, tmp_path / "first")
    store.record(state, "right", plan, result)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                lambda i: execute(
                    EefExperience(path, "controller"), state, tmp_path / str(i)
                ),
                range(12),
            )
        )
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM responses").fetchone()[0] == 13
    result["state"]["wrist_poses"]["right"][0] += 0.01
    with pytest.raises(ValueError, match="Conflicting"):
        store.record(state, "right", plan, result)


def test_off_and_empty_frozen_never_create_store(tmp_path, state):
    for mode in ("off", "frozen"):
        path = tmp_path / mode / "r.sqlite3"
        plan, _, response = execute(
            EefExperience(path, "controller", mode), state, tmp_path / mode
        )
        assert not response["saved"] and plan["support"] == 0
        assert not path.exists()


def test_signature_tracks_asset_content(tmp_path):
    asset = tmp_path / "model.onnx"
    asset.write_bytes(b"v1")
    before = controller_signature([asset], {"hz": 50})
    asset.write_bytes(b"v2")
    assert controller_signature([asset], {"hz": 50}) != before
    assert controller_signature([asset], {"hz": 40}) != controller_signature(
        [asset], {"hz": 50}
    )


def test_reference_replay_uses_saved_token_before_prediction(tmp_path, state):
    from robots.g1_sim.reference_control import ReferenceController
    from robots.g1_sim.sonic_reference import MotionReference

    class CodecEdge:
        names = BODY_NAMES

        def decode(self, token):
            return MotionReference(
                np.full((10, 29), token[0]),
                np.zeros((10, 29)),
                np.tile([1, 0, 0, 1, 0, 0], (10, 1)),
            )

    token = np.linspace(-0.1, 0.1, 64, dtype=np.float32)
    path = tmp_path / "seed.npz"
    np.savez(path, token=token)
    session = SimpleNamespace(
        state=lambda: copy.deepcopy(state),
        args=SimpleNamespace(control_hz=50),
        arm_smoothers={},
        placement_validation=None,
        reference_codec=CodecEdge(),
        reference_continuation=None,
        slot=SimpleNamespace(chunk=None),
    )
    control = ReferenceController(session, 120, seed_path=str(path))
    context = control.prediction_context()
    np.testing.assert_array_equal(context["token"], token)
    np.testing.assert_array_equal(context["reference"], control.base.pack())
    assert control.seed_source == "replay" and control.seed_vla_queries == 0
    context["token"][0] = 9
    assert control.seed[0] == token[0]


@pytest.fixture
def historical_prior(state):
    from robots.g1_sim import reference_control

    feature = response_features(state, "right", [0, 0.02, 1.04], 120, True)
    return {
        "reference_controller_sha256": hashlib.sha256(
            Path(reference_control.__file__).read_bytes()
        ).hexdigest(),
        "records": [
            {
                "arm": "right",
                "features": feature.tolist(),
                "residual_body_m": [-0.006, 0.004, -0.002],
                "evidence": {"calls": f"historical-{i}.json", "call_index": 1},
            }
            for i in range(3)
        ],
    }


def test_legacy_history_cannot_compensate_without_reference_context(
    tmp_path, state, historical_prior
):
    path = tmp_path / "responses.sqlite3"
    frozen = EefExperience(path, "controller", "frozen", historical_prior)
    first = frozen.plan(
        state, "right", [0, 0.02, 1.04], None, 120, True, True, context()
    )
    assert first["legacy_prior_records"] == 3 and not first["historical_prior_applied"]
    assert first["support"] == 0 and first["command_xyz"] == first["desired_xyz"]
    historical_prior["records"][0]["residual_body_m"] = [0.03, 0, 0]
    collect(EefExperience(path, "controller"), state, tmp_path)
    second = frozen.plan(
        state, "right", [0, 0.02, 1.04], None, 120, True, True, context()
    )
    assert second == first


@pytest.mark.parametrize("condition", ["off", "controller_changed", "rotation"])
def test_historical_prior_respects_mode_version_and_rotation(
    tmp_path, state, historical_prior, condition
):
    if condition == "controller_changed":
        historical_prior["reference_controller_sha256"] = "other"
    store = EefExperience(
        tmp_path / "r.sqlite3",
        "controller",
        "off" if condition == "off" else "frozen",
        historical_prior,
    )
    quat = [np.cos(0.1), 0, 0, np.sin(0.1)] if condition == "rotation" else None
    plan = store.plan(state, "right", [0, 0.02, 1.04], quat, 120, True, True)
    assert plan["support"] == 0
    assert plan["command_xyz"] == [0, 0.02, 1.04]


def test_worker_executes_one_segment_and_records_after_real_dispatch(
    tmp_path, state, monkeypatch
):
    from robots.g1_sim import pink_motion, reference_control

    class PinkEdge:
        def __init__(self, urdf, arm, before, xyz, quat, steps, dt, **kwargs):
            self.xyz = xyz
            self.before = before

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def plan_reference(self, before):
            return {"joint_positions": {"target": self.xyz}, "reference_ik": {}}

        def report(self, state):
            return {"achieved_rotation_error_rad": 0.0}

    class ControlEdge:
        def __init__(self, session, steps, seed_path=""):
            pass

        def prediction_context(self):
            return context()

        def set_joints(self, positions):
            self.xyz = positions["target"]

    monkeypatch.setattr(pink_motion, "PinkProcess", PinkEdge)
    monkeypatch.setattr(reference_control, "ReferenceController", ControlEdge)
    session = object.__new__(InteractiveSession)
    session.arm_smoothers = {}
    session.controller_mode = "reference"
    session.args = SimpleNamespace(control_hz=50)
    session.urdf = tmp_path / "robot.urdf"
    session.runtime = {"body_joint_names": []}
    session.run_dir = tmp_path
    session.eef_experience = EefExperience(tmp_path / "r.sqlite3", "controller")
    live = copy.deepcopy(state)
    session.state = lambda: copy.deepcopy(live)
    session.reference_continuation = SimpleNamespace(step=0, run_directory=tmp_path)
    calls = []

    def advance(steps, reference_control):
        calls.append(steps)
        live["steps"] += steps
        live["wrist_poses"]["right"][:3] = (
            np.array(reference_control.xyz) + [0.006, 0, 0]
        ).tolist()
        action = tmp_path / f"action-{len(calls)}"
        action.mkdir()
        session.reference_continuation.step = live["steps"]
        return {
            "state": session.state(),
            "executed_steps": steps,
            "action_directory": str(action),
        }

    session._advance = advance
    first = session.move_eef_to(
        "right", [0, 0.02, 1.04], steps=120, compensate_tracking=True
    )
    # Same measured start isolates response learning from changed robot geometry.
    live.update(copy.deepcopy(state))
    session.reference_continuation.step = 0
    second = session.move_eef_to(
        "right", [0, 0.02, 1.04], steps=120, compensate_tracking=True
    )
    assert calls == [120, 120]
    assert second["eef_response"]["support"] == 1
    assert second["eef_response"]["command_xyz"] == first["eef_response"]["command_xyz"]
    assert second["eef_response"]["reason"] == "insufficient_calibrated_support"
    saved = json.loads((Path(second["action_directory"]) / "result.json").read_text())
    assert saved["eef_response"] == second["eef_response"]
    assert saved["eef_response"]["saved"]
    before_calls = len(calls)
    with pytest.raises(ValueError):
        session.move_eef_to("right", [1, 0, 1], steps=120, compensate_tracking=True)
    assert len(calls) == before_calls


def test_compensation_bounds_orientation_and_quaternion_sign(tmp_path, state):
    store = EefExperience(tmp_path / "r.sqlite3", "controller")
    execute(store, state, tmp_path / "a", bias=(-0.03, 0, 0))
    plan = store.plan(
        state, "right", [0, 0.02, 1.04], [-1, 0, 0, 0], 120, True, True, context()
    )
    assert plan["support"] == 1
    assert np.linalg.norm(plan["offset_m"]) == 0
    assert plan["command_quat_wxyz"] == [-1, 0, 0, 0]
    for goal, quat, steps in (
        ([np.nan, 0, 1], None, 120),
        ([0, 0, 1], [0, 0, 0, 0], 120),
        ([0, 0, 1], None, 200),
    ):
        with pytest.raises(ValueError):
            store.plan(state, "right", goal, quat, steps, True, True)


def test_calibration_outlier_can_veto_but_cannot_fit_the_model():
    from robots.g1_sim.eef_model import propose

    center = np.array([0.0, 2, 4, 0, 0, 0])
    x = np.array(
        [center]
        + [center + sign * np.eye(6)[axis] for axis in range(6) for sign in (1, -1)]
        + [center] * 7
    )
    y = x + [0.6, -0.4, 0.5, 0.5, -0.4, 0.3]
    before = propose(x, y, center, 0)
    assert before["accepted"]
    y[-1] += [2, 0, 0, 1, 0, 0]
    after = propose(x, y, center, 0)
    assert not after["accepted"]
    assert after["selection_scores"] == before["selection_scores"]
    assert after["predicted_direct"] == before["predicted_direct"]
    np.testing.assert_array_equal(after["command"], center)


def test_single_reference_experience_does_not_certify_nearby_new_seed(tmp_path, state):
    store = EefExperience(tmp_path / "r.sqlite3", "controller")
    collect(store, state, tmp_path)
    changed = context()
    changed["token"][0] = 0.001
    plan = store.plan(state, "right", [0, 0.02, 1.04], None, 120, True, True, changed)
    assert plan["support"] == 20
    assert plan["reason"] == "context_outside_calibration_support"
    assert not plan["model"]["accepted"]
    assert plan["command_xyz"] == plan["desired_xyz"]


def test_signature_survives_relocation_and_asset_reordering(tmp_path):
    paths = []
    for root in ("source", "different-machine"):
        folder = tmp_path / root
        folder.mkdir()
        for name, content in (("model.onnx", b"weights"), ("controller.py", b"source")):
            (folder / name).write_bytes(content)
        paths.append([folder / "model.onnx", folder / "controller.py"])
    settings = {"checkpoint_files": [{"path": "weights", "sha256": "abc"}]}
    assert controller_signature(paths[0], settings) == controller_signature(
        list(reversed(paths[1])), settings
    )
    changed = {"checkpoint_files": [{"path": "weights", "sha256": "def"}]}
    assert controller_signature(paths[0], settings) != controller_signature(
        paths[0], changed
    )


def test_runtime_signature_preserves_optional_ik_dependencies(monkeypatch):
    from importlib import metadata

    from robots.g1_sim.eef_experience import controller_runtime_versions

    def version(name):
        if name in {"pin", "pin-pink"}:
            raise metadata.PackageNotFoundError(name)
        return "installed-version"

    monkeypatch.setattr(metadata, "version", version)
    result = controller_runtime_versions()
    assert result["pin"] is None and result["pin-pink"] is None
    assert result["isaacsim"] == "installed-version"

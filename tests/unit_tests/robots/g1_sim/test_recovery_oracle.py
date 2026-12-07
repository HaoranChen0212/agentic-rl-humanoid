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

"""Geometric oracle candidates use live transforms and bounded composite steps."""

import math
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from robots.g1_sim.recovery_oracle import (
    articulation_geometry,
    grasp_approach,
    scene_geometry,
)


class PhysicsTensor(np.ndarray):
    """CPU stand-in for the simulator's tensor read boundary."""

    def detach(self):
        return self

    def cpu(self):
        return self


@pytest.fixture
def robot_physics():
    names = [
        "right_wrist_yaw_link",
        "right_index_2_link",
        "right_thumb_4_link",
        "left_index_2_link",
    ]
    states = np.zeros((2, len(names), 13)).view(PhysicsTensor)
    states[0, :, :3] = 99
    states[1, :, :3] = [[1, 2, 3], [1.1, 2.1, 3.1], [1.2, 2.2, 3.2], [4, 5, 6]]
    states[:, :, 3] = 1
    states[:, :, 7:] = 42
    return SimpleNamespace(body_names=names, data=SimpleNamespace(body_state_w=states))


def test_articulation_uses_selected_environment_and_preserves_physics(robot_physics):
    before = robot_physics.data.body_state_w.copy()
    result = articulation_geometry(robot_physics, 1, 428, "RIGHT", 2)
    assert result["control_frame"] == 428 and result["env_id"] == 1
    assert result["matched_count"] == 3 and result["truncated"] is True
    assert result["matches"] == [
        {"name": "right_wrist_yaw_link", "pose_world": [1, 2, 3, 1, 0, 0, 0]},
        {"name": "right_index_2_link", "pose_world": [1.1, 2.1, 3.1, 1, 0, 0, 0]},
    ]
    assert result["position_units"] == "meters"
    assert result["pose_format"] == ["x", "y", "z", "qw", "qx", "qy", "qz"]
    np.testing.assert_array_equal(robot_physics.data.body_state_w, before)
    empty = articulation_geometry(robot_physics, 1, 428, "missing")
    assert empty["matches"] == [] and empty["matched_count"] == 0
    assert empty["truncated"] is False
    assert len(articulation_geometry(robot_physics, 1, 428, "")["matches"]) == 4


@pytest.mark.parametrize("limit", [0, 101, 1.5, True])
def test_articulation_rejects_invalid_limit(robot_physics, limit):
    with pytest.raises(ValueError, match="integer max_results"):
        articulation_geometry(robot_physics, 1, 428, "right", limit)


def test_scene_query_separates_live_links_from_stale_usd_without_stepping(
    robot_physics, monkeypatch, tmp_path
):
    from robots.g1_sim import recovery_oracle
    from robots.g1_sim.interactive_worker import InteractiveSession

    omni, usd = ModuleType("omni"), ModuleType("omni.usd")
    usd.get_context = lambda: SimpleNamespace(get_stage=lambda: "stage")
    omni.usd = usd
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.usd", usd)
    monkeypatch.setattr(
        recovery_oracle,
        "scene_geometry",
        lambda *_, **__: {"matches": [{"origin_world_m": [99, 99, 99]}]},
    )
    session = object.__new__(InteractiveSession)
    session.controller_mode = "legacy"
    session.reference_codec = None
    session.reference_handoff = None
    session.reference_continuation = None
    robot_physics.root_physx_view = SimpleNamespace(
        link_paths=[[], ["/robot/" + name for name in robot_physics.body_names]]
    )
    robot_physics.data.body_link_state_w = robot_physics.data.body_state_w
    session.runtime = {"robot": robot_physics, "success_state_assets": []}
    session.slot = SimpleNamespace(env_id=1)
    session.run_dir = tmp_path
    current = {"steps": 428, "query_count": 22}
    session.state = lambda: current.copy()

    def unexpected_step(*args, **kwargs):
        pytest.fail("A scene query must not advance physics")

    session._advance = unexpected_step
    result = session.get_scene_state("right", 100)
    assert result["executed"] is False
    assert result["state"] == current
    assert result["robot_links"]["control_frame"] == current["steps"]
    assert result["robot_links"]["matches"][0]["pose_world"][:3] == [1, 2, 3]
    assert result["geometry"]["matches"][0]["origin_world_m"] == [99, 99, 99]
    assert (tmp_path / "scene-state.json").is_file()


def state():
    return {
        "pid": 1,
        "episode": 2,
        "row": 3,
        "steps": 428,
        "rigid_states": {"object": [0.5, 0.2, 0.8, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]},
        "wrist_poses": {"right": [0, 0, 1.2, 1, 0, 0, 0]},
    }


def test_oracle_accounts_for_rotated_object_and_wrist_grasp_offsets():
    s = state()
    s["rigid_states"]["object"][3:7] = [math.sqrt(0.5), 0, 0, math.sqrt(0.5)]
    result = grasp_approach(
        s, "right", [0.1, 0, 0], [0.1, 0, 0], [math.sqrt(0.5), 0, 0, math.sqrt(0.5)]
    )
    np.testing.assert_allclose(result["contact_world_xyz"], [0.5, 0.3, 0.8])
    np.testing.assert_allclose(result["wrist_target_xyz"], [0.5, 0.2, 0.8])
    assert result["executed"] is False and result["collision_checked"] is False


def test_oracle_lower_horizontal_orient_descend_and_segment_limits():
    result = grasp_approach(
        state(), "right", [0, 0, 0], [0, 0, -0.05], [0, 0, 0, 1], transit_z=1.0
    )
    waypoints = result["waypoints"]
    assert waypoints[0]["stage"] == "vertical_clearance"
    assert waypoints[0]["arguments"]["xyz"][2] < 1.2
    assert waypoints[-1]["stage"] == "descend"
    previous = state()["wrist_poses"]["right"]
    for waypoint in waypoints:
        args = waypoint["arguments"]
        assert math.dist(previous[:3], args["xyz"]) <= 0.12 + 1e-9
        dot = abs(np.dot(previous[3:], args["quat_wxyz"]))
        assert 2 * math.acos(min(1, dot)) <= math.radians(30) + 1e-7
        previous = args["xyz"] + args["quat_wxyz"]
    assert any(w["stage"] == "horizontal_approach" for w in waypoints)
    assert any(w["stage"] == "orient" for w in waypoints)


@pytest.mark.parametrize(
    "change",
    [{"transit_z": 0.7}, {"clearance_m": float("nan")}, {"quat_wxyz": [0, 0, 0, 0]}],
)
def test_invalid_oracle_targets_do_not_produce_commands(change):
    args = {
        "arm": "right",
        "object_grasp_offset": [0, 0, 0],
        "grasp_offset_in_wrist": [0, 0, 0],
        "quat_wxyz": [1, 0, 0, 0],
    }
    args.update(change)
    with pytest.raises(ValueError):
        grasp_approach(state(), **args)


def test_usd_geometry_world_transform_units_and_empty_matches():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    cube = UsdGeom.Cube.Define(stage, "/table")
    cube.GetSizeAttr().Set(100)
    UsdGeom.Xformable(cube).AddTranslateOp().Set((100, 0, 50))
    result = scene_geometry(stage)
    np.testing.assert_allclose(result["matches"][0]["aabb_min_world_m"], [0.5, -0.5, 0])
    np.testing.assert_allclose(result["matches"][0]["aabb_max_world_m"], [1.5, 0.5, 1])
    assert not scene_geometry(stage, "missing")["matches"]


def test_live_bounds_rotate_scaled_offset_geometry():
    from robots.g1_sim.live_geometry import map_local_bounds

    transform = np.eye(4)
    transform[:3, :3] = [[0, -3, 0], [2, 0, 0], [0, 0, 4]]
    transform[:3, 3] = [0.2, 0.1, 0]
    result = map_local_bounds(
        [-1, -1, -1],
        [1, 1, 1],
        transform,
        [10, 20, 30, math.sqrt(0.5), 0, 0, math.sqrt(0.5)],
    )
    np.testing.assert_allclose(result["aabb_min_world_m"], [7.9, 17.2, 26])
    np.testing.assert_allclose(result["aabb_max_world_m"], [11.9, 23.2, 34])


def test_object_goal_cancels_rotation_lever_arm():
    from robots.g1_sim.recovery_oracle import held_object_goal

    current = state()
    current["wrist_poses"]["right"] = [0, 0, 0, 1, 0, 0, 0]
    current["rigid_states"]["object"] = [0.22, 0, 0, 1, 0, 0, 0]
    result = held_object_goal(
        current, "right", [0.22, -0.03, 0], [math.sqrt(0.5), 0, 0, math.sqrt(0.5)]
    )
    np.testing.assert_allclose(
        result["desired_wrist_xyz"], [0.22, -0.25, 0], atol=1e-12
    )
    assert result["outer_residual_bias_m"] == [0, 0, 0]


def test_usd_live_mapping_parent_exact_and_ambiguous_names():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    for root in ("/object", "/other_object"):
        UsdGeom.Xform.Define(stage, root)
        body = UsdGeom.Xform.Define(stage, root + "/body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        body.AddTranslateOp().Set((100, 0, 0))
        body.AddRotateZOp().Set(90)
        body.AddScaleOp().Set((2, 3, 4))
        cube = UsdGeom.Cube.Define(stage, root + "/body/mesh")
        cube.GetSizeAttr().Set(2)
        cube.AddTranslateOp().Set((10, 0, 0))
    poses = {"/object/body": [5, 6, 7, 1, 0, 0, 0]}
    result = scene_geometry(
        stage, prim_path="/object", live_bodies=poses, control_frame=540
    )
    match = result["matches"][0]
    assert match["body_prim_path"] == "/object/body" and match["status"] == "live"
    np.testing.assert_allclose(match["aabb_min_world_m"], [5.18, 5.97, 6.96], atol=1e-6)
    np.testing.assert_allclose(match["aabb_max_world_m"], [5.22, 6.03, 7.04], atol=1e-6)
    assert result["control_frame"] == 540 and not result["whole_sweep_certified"]
    ambiguous = scene_geometry(stage, "object", live_bodies=poses, control_frame=540)
    assert ambiguous["query"]["ambiguous_name"]
    assert ambiguous["matches"][1]["status"] == "unknown"
    with pytest.raises(ValueError, match="does not exist"):
        scene_geometry(stage, prim_path="/missing")

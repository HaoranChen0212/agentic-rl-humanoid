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

"""Check measured windows, evidence boundaries and read-only toolkit dispatch."""

import hashlib
import json
import math
from pathlib import Path

import pytest


def state(frame):
    return {
        "pid": 1,
        "episode": 2,
        "row": 44,
        "steps": frame,
        "root_pose": [0, 0, 0.8, 1, 0, 0, 0],
        "root_velocity": [0, 0, 0, 0, 0, 0],
        "wrist_poses": {"right": [0, 0, 1, 1, 0, 0, 0], "left": [1, 0, 1, 1, 0, 0, 0]},
        "rigid_states": {"object": [0, 0, 0.75, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]},
        "hand_commands": {"right": 1, "left": 1},
        "joint_positions": {"waist_pitch_joint": 0},
        "fall": False,
        "native_success": None,
    }


def save(tmp_path, states):
    path = tmp_path / "trajectory.jsonl"
    path.write_text(
        "".join(json.dumps({"state": s, "action": None}) + "\n" for s in states)
    )
    return path


def measure(path, start, end, **kwargs):
    from robots.g1_sim.motion_window import measure_task1_motion_window

    return measure_task1_motion_window(str(path), start, end, **kwargs)


def test_exact_window_metrics_and_source_provenance(tmp_path):
    states = [state(i) for i in range(50, 53)]
    states[1]["root_pose"][:3] = [0.03, 0.04, 0.8]
    states[1]["root_pose"][3:7] = [
        2 * math.cos(math.radians(10)),
        2 * math.sin(math.radians(10)),
        0,
        0,
    ]
    states[1]["root_velocity"][:3] = [0.03, 0.04, 0.12]
    states[1]["wrist_poses"]["right"][2] += 0.02
    states[1]["rigid_states"]["object"][2] += 0.01
    states[1]["rigid_states"]["object"][7] = 0.3
    states[1]["joint_positions"]["waist_pitch_joint"] = 0.2
    states[1]["hand_commands"]["right"] = 0.1
    states[1]["native_success"] = True
    states[2]["native_success"] = False
    states[2]["fall"] = None
    path = save(tmp_path, states)
    before = path.read_bytes()
    report = measure(path, 50, 52, joint_names=["waist_pitch_joint"])
    assert report["sample_count"] == 3
    assert report["frame_range"] == [50, 52]
    assert report["displacement_reference_frame"] == 50
    assert report["root"]["max_displacement_m"] == pytest.approx(0.05)
    assert report["root"]["max_speed_m_s"] == pytest.approx(0.13)
    assert report["root"]["max_tilt_deg"] == pytest.approx(20)
    assert report["eef"]["origin_height_change_range_m"] == pytest.approx([0, 0.02])
    assert report["object_origin"]["max_speed_m_s"] == pytest.approx(0.3)
    assert report["joints"]["waist_pitch_joint"]["range_rad"] == [0, 0.2]
    assert report["hand"]["closure_transitions_within_window"] == 1
    assert report["hand"]["reopen_transitions_within_window"] == 1
    assert report["outcomes"]["native_success"] == {
        "true_frames": 1,
        "false_frames": 1,
        "unknown_frames": 1,
    }
    assert report["outcomes"]["fall"]["unknown_frames"] == 1
    assert "passed" not in report and "body_stable" not in report
    assert report["artifact"]["sha256"] == hashlib.sha256(before).hexdigest()
    assert path.read_bytes() == before


def test_late_window_excludes_early_drift_and_preserves_unknown(tmp_path):
    states = [state(i) for i in range(80)]
    states[0]["root_velocity"][0] = 1
    for s in states[40:]:
        s["root_pose"][0] = 0.5
        s["wrist_poses"]["left"][3] = -1
    report = measure(save(tmp_path, states), 40, 79, arm="left")
    assert report["sample_count"] == 40
    assert report["root"]["max_displacement_m"] == 0
    assert report["root"]["max_speed_m_s"] == 0
    assert report["root"]["start_xyz_m"][0] == 0.5
    assert report["eef"]["max_rotation_deg"] == 0
    assert report["outcomes"]["native_success"]["unknown_frames"] == 40


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "order",
        "session",
        "boolean_id",
        "nan",
        "zero_quaternion",
        "hand",
        "outcome",
    ],
)
def test_reject_invalid_continuous_evidence(tmp_path, fault):
    states = [state(i) for i in range(3)]
    if fault == "missing":
        states.pop(1)
    elif fault == "duplicate":
        states.insert(1, state(1))
    elif fault == "order":
        states.reverse()
    elif fault == "session":
        states[1]["episode"] = 99
    elif fault == "boolean_id":
        states[1]["pid"] = True
    elif fault == "nan":
        states[1]["root_velocity"][0] = float("nan")
    elif fault == "zero_quaternion":
        states[1]["wrist_poses"]["right"][3:] = [0] * 4
    elif fault == "hand":
        states[1]["hand_commands"]["right"] = 2
    else:
        states[1]["fall"] = 0
    with pytest.raises(ValueError):
        measure(save(tmp_path, states), 0, 2)


@pytest.mark.parametrize(
    "start,end", [(-1, 2), (2, 1), (True, 2), (0, 1.5), (0, 10**30)]
)
def test_invalid_or_unavailable_ranges(tmp_path, start, end):
    with pytest.raises(ValueError):
        measure(save(tmp_path, [state(0)]), start, end)


@pytest.mark.parametrize(
    "joints",
    [
        ["missing_joint"],
        ["waist_pitch_joint", "waist_pitch_joint"],
        "waist_pitch_joint",
    ],
)
def test_requested_joints_must_exist_and_be_unique(tmp_path, joints):
    with pytest.raises(ValueError):
        measure(save(tmp_path, [state(0)]), 0, 0, joint_names=joints)


@pytest.mark.parametrize("interactive", [False, True])
def test_public_toolkit_dispatch_without_simulator(tmp_path, interactive):
    from robots.g1_sim.toolkit import G1SimToolkit
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.memory import MemoryManager
    from rpent.utils.logging import init_output_dir

    class NoSimulator:
        closing = False

        def call(self, *args, **kwargs):
            if self.closing and args == ("stop",):
                return {}
            raise AssertionError("Window measurement must not call the simulator")

    path = save(tmp_path, [state(i) for i in range(40)])
    before = path.read_bytes()
    init_output_dir(tmp_path / "output")
    toolkit = G1SimToolkit(
        rpc=NoSimulator(),
        output_dir=tmp_path / "output",
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        interactive=interactive,
        task="task1",
    )
    try:
        result = toolkit.execute_tool(
            "measure_task1_motion_window",
            {"trace_path": str(path), "start_frame": 0, "end_frame": 39},
        )
        assert not result.is_error, result.data
        assert result.data["sample_count"] == 40
        assert Path(result.data["report_path"]).is_file()
        assert path.read_bytes() == before
    finally:
        toolkit.rpc.closing = True
        toolkit.close()

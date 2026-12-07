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

"""Check event alignment and distinguish measured fingers from hand commands."""

import json
from pathlib import Path

import numpy as np
import pytest

from robots.g1_sim.grasp_dynamics import compare_grasp_dynamics
from tests.unit_tests.robots.g1_sim.test_analysis import rollout


def recording(root, closure=20, finger=0.0, missing=False):
    source = rollout(root, outcome=False)
    path = source / "trajectory.jsonl"
    records = [json.loads(s) for s in path.read_text().splitlines()]
    for frame, record in enumerate(records):
        state = record["state"]
        state["hand_commands"]["right"] = 1 if frame < closure else 0
        if not missing:
            state["joint_positions"]["right_index_1_joint"] = (
                np.deg2rad(finger) if frame >= closure + 10 else 0.0
            )
    path.write_text("".join(json.dumps(s) + "\n" for s in records))
    return source


def test_closures_align_and_delayed_confirmation_keeps_one_window(tmp_path):
    a = recording(tmp_path / "a", closure=20, finger=20)
    b = recording(tmp_path / "b", closure=25)
    report = compare_grasp_dynamics(str(a), 20, str(b), 25, after_s=1)
    assert report["window_complete"]
    assert report["observed_offset_frames"] == [-16, 50]
    assert report["summary"]["max_finger_gap_while_both_closed_deg"] == pytest.approx(
        20
    )
    (event,) = report["events"]
    assert event["source_frame"] == 30
    assert event["reference_frame"] == 35
    assert event["available_at_source_frame"] == 35
    assert event["available_at_reference_frame"] == 40
    assert report["key_review_window"]["source_frames"] == [14, 55]
    assert report["scene_manifest_equal"] is None
    assert report["source"]["native_success"] is False


def test_reopened_hand_does_not_confirm_closed_hand_divergence(tmp_path):
    a = recording(tmp_path / "a", finger=20)
    b = recording(tmp_path / "b")
    path = a / "trajectory.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    for i in range(35, len(rows)):
        rows[i]["state"]["hand_commands"]["right"] = 1
    path.write_text("".join(json.dumps(s) + "\n" for s in rows))
    report = compare_grasp_dynamics(str(a), 20, str(b), 20)
    assert report["events"] == []
    assert report["key_review_window"] is None
    assert report["summary"]["both_closed_samples_after_closure"] == 15


def test_missing_fingers_and_short_record_are_unknown_not_zero(tmp_path):
    a = recording(tmp_path / "a", missing=True)
    b = recording(tmp_path / "b")
    report = compare_grasp_dynamics(str(a), 20, str(b), 20)
    assert report["finger_joint_names"] == []
    assert report["summary"]["max_finger_gap_while_both_closed_deg"] is None
    assert not report["window_complete"]
    assert report["observed_offset_frames"] == [-16, 60]
    assert len(report["missing_source_finger_joints"]) == 12


def test_object_lift_divergence_and_quaternion_sign(tmp_path):
    a = recording(tmp_path / "a")
    b = rollout(tmp_path / "b", outcome=True, lift=True)
    path = b / "trajectory.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    for r in rows:
        r["state"]["wrist_poses"]["right"][3] = -1
    path.write_text("".join(json.dumps(s) + "\n" for s in rows))
    report = compare_grasp_dynamics(str(a), 20, str(b), 20, after_s=1)
    (event,) = report["events"]
    assert event["event"] == "object_lift_diverged"
    assert event["source_frame"] == 25
    assert event["available_at_source_frame"] == 30
    assert report["summary"][
        "max_object_lift_gap_while_both_closed_m"
    ] == pytest.approx(0.06)
    assert all(r["wrist_object_orientation_gap_deg"] == 0 for r in report["alignment"])
    assert report["reference"]["native_success"] is True


def test_wrong_closure_and_rate_are_rejected(tmp_path):
    a = recording(tmp_path / "a")
    b = recording(tmp_path / "b")
    with pytest.raises(ValueError, match="open-to-closed"):
        compare_grasp_dynamics(str(a), 21, str(b), 20)
    path = b / "analysis-meta.json"
    meta = json.loads(path.read_text())
    meta["control_hz"] = 25
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="matching control rates"):
        compare_grasp_dynamics(str(a), 20, str(b), 20)


@pytest.mark.parametrize("corruption", ["missing", "nan"])
def test_corrupt_measured_fingers_are_rejected(tmp_path, corruption):
    a = recording(tmp_path / "a")
    b = recording(tmp_path / "b")
    path = a / "trajectory.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    joints = rows[30]["state"]["joint_positions"]
    if corruption == "missing":
        del joints["right_index_1_joint"]
    else:
        joints["right_index_1_joint"] = float("nan")
    path.write_text("".join(json.dumps(s) + "\n" for s in rows))
    with pytest.raises(ValueError, match="finger joint"):
        compare_grasp_dynamics(str(a), 20, str(b), 20)


@pytest.mark.parametrize(
    "interactive,task",
    [(False, "task1"), (True, "task1"), (True, "task2"), (True, "task3")],
)
def test_tool_saves_full_alignment_without_simulator_calls(tmp_path, interactive, task):
    from robots.g1_sim.toolkit import G1SimToolkit
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.memory import MemoryManager
    from rpent.utils.logging import init_output_dir

    a = recording(tmp_path / "a", finger=20)
    b = recording(tmp_path / "b")
    init_output_dir(tmp_path / "output")

    class NoSimulator:
        closing = False

        def call(self, *args, **kwargs):
            if self.closing and args == ("stop",):
                return {}
            raise AssertionError("Offline analysis must not call simulator RPC")

    toolkit = G1SimToolkit(
        rpc=NoSimulator(),
        output_dir=tmp_path / "output",
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        interactive=interactive,
        task=task,
    )
    try:
        assert ("compare_grasp_dynamics" in {t.name for t in toolkit.list_tools()}) == (
            task == "task1"
        )
        if task == "task1":
            result = toolkit.execute_tool(
                "compare_grasp_dynamics",
                {
                    "source": str(a),
                    "closure_frame": 20,
                    "reference": str(b),
                    "reference_closure_frame": 20,
                },
            )
            assert not result.is_error, result.data
            assert "alignment" not in result.data
            assert result.data["events"][0]["source_frame"] == 30
            stored = json.loads(Path(result.data["report_path"]).read_text())
            assert len(stored["alignment"]) == 77
    finally:
        toolkit.rpc.closing = True
        toolkit.close()

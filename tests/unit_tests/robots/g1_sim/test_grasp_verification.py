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

"""Continuous grasp proxies reject empty lifting, regrasping and broken traces."""

import copy
import json
import math

import pytest

from robots.g1_sim.grasp_verification import verify_first_grasp


def evidence(tmp_path, mode="good", disturbance=None, at_step=70, total_steps=120):
    anchor = {
        "pid": 10,
        "episode": 2,
        "row": 73,
        "steps": 428,
        "wrist_poses": {"right": [0, 0, 0.8, 1, 0, 0, 0]},
        "rigid_states": {"object": [0, 0, 0.8, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]},
        "hand_commands": {"right": 1},
        "root_pose": [0, 0, 0.8, 1, 0, 0, 0],
        "root_velocity": [0] * 6,
        "fall": False,
    }
    records = []
    for step in range(1, total_steps + 1):
        s = copy.deepcopy(anchor)
        s["steps"] += step
        s["hand_commands"]["right"] = 1 if step < 20 else 0
        lift = min(0.05, max(0, (step - 20) * 0.0025))
        s["wrist_poses"]["right"][2] += lift
        if mode != "empty":
            s["rigid_states"]["object"][2] += lift
        if mode == "regrasp" and step == 70:
            s["hand_commands"]["right"] = 1
        if mode == "drop" and step == 70:
            s["rigid_states"]["object"][2] -= 0.05
        if mode == "fall" and step == 70:
            s["fall"] = True
        if mode == "gap" and step == 70:
            s["steps"] += 1
        if mode == "session" and step == 70:
            s["episode"] += 1
        if step == at_step:
            if disturbance == "speed":
                s["root_velocity"][0] = 0.08317
            elif disturbance == "tilt":
                half_angle = math.radians(11) / 2
                s["root_pose"][3:7] = [math.cos(half_angle), math.sin(half_angle), 0, 0]
            elif disturbance == "displacement":
                s["root_pose"][0] = 0.031
        records.append({"state": s})
    (tmp_path / "steps.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in records)
    )
    result = {
        "action_directory": str(tmp_path),
        "executed_steps": total_steps,
        "state": records[-1]["state"],
    }
    return anchor, [{"action": "servo_wrist", "result": result}]


def test_one_closure_with_retained_lift(tmp_path):
    anchor, calls = evidence(tmp_path)
    assert verify_first_grasp(anchor, calls)["passed"]


@pytest.mark.parametrize("mode", ["empty", "regrasp", "drop", "fall"])
def test_failed_grasp_cannot_pass(tmp_path, mode):
    anchor, calls = evidence(tmp_path, mode)
    assert not verify_first_grasp(anchor, calls)["passed"]


@pytest.mark.parametrize("mode", ["gap", "session"])
def test_discontinuous_evidence_is_rejected(tmp_path, mode):
    anchor, calls = evidence(tmp_path, mode)
    with pytest.raises(ValueError, match="contiguous"):
        verify_first_grasp(anchor, calls)


@pytest.mark.parametrize("disturbance", ["speed", "tilt", "displacement"])
@pytest.mark.parametrize("at_step, passed", [(80, True), (81, False), (120, False)])
def test_handoff_uses_the_latest_stable_window(tmp_path, disturbance, at_step, passed):
    anchor, calls = evidence(tmp_path, disturbance=disturbance, at_step=at_step)
    report = verify_first_grasp(anchor, calls)
    assert report["passed"] is passed
    assert report["checks"]["body_stable"] is passed
    assert report["checks"]["no_fall"]
    assert report["body_stability"]["earlier_unstable_frames"] == (1 if passed else 0)
    assert report["body_stability"]["start_frame"] == 509
    assert report["body_stability"]["end_frame"] == 548


def test_stabilizing_in_the_same_attempt_can_enable_handoff(tmp_path):
    for total_steps, passed in [(80, False), (119, False), (120, True)]:
        anchor, calls = evidence(
            tmp_path, disturbance="speed", at_step=80, total_steps=total_steps
        )
        report = verify_first_grasp(anchor, calls)
        assert report["passed"] is passed
        assert report["observed_closures"] == 1
        assert report["body_stability"]["history_max"]["root_speed_m_s"] == 0.08317


def test_earlier_fall_still_blocks_after_body_stabilizes(tmp_path):
    anchor, calls = evidence(tmp_path, mode="fall")
    report = verify_first_grasp(anchor, calls)
    assert report["checks"]["body_stable"]
    assert report["checks"]["no_fall"] is False
    assert report["passed"] is False
    assert "no_fall" in report["reasons"]


@pytest.mark.parametrize("mode, passed", [("good", True), ("empty", False)])
def test_move_root_plural_directories_keep_grasp_evidence(tmp_path, mode, passed):
    anchor, calls = evidence(tmp_path, mode)
    rows = (tmp_path / "steps.jsonl").read_text().splitlines(keepends=True)
    directories = []
    for index, part in enumerate((rows[:45], rows[45:])):
        directory = tmp_path / str(index)
        directory.mkdir()
        (directory / "steps.jsonl").write_text("".join(part))
        directories.append(str(directory))
    result = calls[0]["result"]
    result.pop("action_directory")
    result["action_directories"] = directories
    calls[0]["action"] = "move_root"
    report = verify_first_grasp(anchor, calls)
    assert report["passed"] is passed
    assert len(report["trace_paths"]) == 2
    assert report["observed_closures"] == 1


@pytest.mark.parametrize("damage", ["duplicate", "gap", "count", "endpoint", "empty"])
def test_plural_evidence_rejects_incomplete_or_repeated_steps(tmp_path, damage):
    anchor, calls = evidence(tmp_path)
    rows = (tmp_path / "steps.jsonl").read_text().splitlines(keepends=True)
    directory = tmp_path / "part2"
    directory.mkdir()
    (tmp_path / "steps.jsonl").write_text("".join(rows[:45]))
    (directory / "steps.jsonl").write_text("".join(rows[45:]))
    result = calls[0]["result"]
    result.pop("action_directory")
    result["action_directories"] = [str(tmp_path), str(directory)]
    if damage == "duplicate":
        result["action_directories"].append(str(directory))
    elif damage == "gap":
        row = json.loads(rows[45])
        row["state"]["steps"] += 1
        rows[45] = json.dumps(row) + "\n"
        (directory / "steps.jsonl").write_text("".join(rows[45:]))
    elif damage == "count":
        result["executed_steps"] += 1
    elif damage == "endpoint":
        result["state"]["steps"] += 1
    else:
        (directory / "steps.jsonl").write_text("")
    with pytest.raises(ValueError):
        verify_first_grasp(anchor, calls)


def retained_evidence(tmp_path):
    anchor, calls = evidence(tmp_path)
    anchor["hand_commands"]["right"] = 0
    path = tmp_path / "steps.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["state"]["hand_commands"]["right"] = 0
        row["state"]["wrist_poses"]["right"][2] = 0.8
        row["state"]["rigid_states"]["object"][2] = 0.8
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls[0]["result"]["state"] = rows[-1]["state"]
    calls[0]["result"]["target_reached"] = False
    return anchor, calls


def test_retained_phase_acceptance_is_independent_of_wrist_target(tmp_path):
    anchor, calls = retained_evidence(tmp_path)
    report = verify_first_grasp(anchor, calls, retained=True)
    assert report["passed"] and report["mode"] == "retained_grasp"
    assert not verify_first_grasp(anchor, calls)["passed"]


@pytest.mark.parametrize("fault", ["reopen", "slip", "rotation", "fall", "unstable"])
def test_retained_grasp_rejects_loss_regrasp_and_unstable_body(tmp_path, fault):
    anchor, calls = retained_evidence(tmp_path)
    path = tmp_path / "steps.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    state = rows[-10]["state"]
    if fault == "reopen":
        state["hand_commands"]["right"] = 1
    elif fault == "slip":
        state["rigid_states"]["object"][0] += 0.02
    elif fault == "rotation":
        state["rigid_states"]["object"][3:7] = [0, 0, 0, 1]
    elif fault == "fall":
        state["fall"] = True
    else:
        state["root_velocity"][0] = 0.2
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert not verify_first_grasp(anchor, calls, retained=True)["passed"]

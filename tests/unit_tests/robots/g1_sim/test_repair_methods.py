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

"""Verify composite methods, measured effects and immutable attempt records."""

import hashlib
import json

import pytest

from robots.g1_sim.failure_attribution import attribute_task1_failure
from robots.g1_sim.repair_methods import (
    METHODS,
    measure_task1_repair_state,
    plan_task1_repair,
    review_task1_repair_sequence,
)
from tests.unit_tests.robots.g1_sim.test_analysis import rollout


def save(path, value):
    path.write_text(json.dumps(value))
    return str(path)


def snapshot(tmp_path, name, step, dx=0, native=None, fall=False):
    pose = [0, 0, 1, 1, 0, 0, 0]
    state = {
        "pid": 21,
        "episode": 1,
        "row": 3,
        "steps": step,
        "root_pose": pose,
        "root_velocity": [0] * 6,
        "wrist_poses": {"right": [dx, *pose[1:]]},
        "rigid_states": {
            "object": [dx, *pose[1:], *([0] * 6)],
            "placement": pose + [0] * 6,
        },
        "hand_commands": {"right": 0, "left": 1},
        "joint_positions": {},
        "native_success": native,
        "fall": fall,
        "terminal_reason": None,
    }
    return save(tmp_path / name, {"state": state})


def attribution(tmp_path):
    source = rollout(tmp_path / "attempt", outcome=False)
    report = attribute_task1_failure(str(source))
    return save(tmp_path / "attribution.json", report)


@pytest.mark.parametrize("cause", list(METHODS))
def test_every_category_has_conditional_multi_stage_method(tmp_path, cause):
    p = plan_task1_repair(attribution(tmp_path), cause)
    assert p["executed"] is False
    assert p["stages"][0]["id"] == "inspect"
    assert p["stages"][-1]["id"] == "handoff"
    assert all(s["completion_check"] and s["on_unmet"] for s in p["stages"])
    assert "move_root" not in p["capability_gaps"]
    assert "--sim-walk-assets" in p["conditional_capabilities"]["move_root"]
    for stage in p["stages"]:
        if stage["id"] == "approach":
            assert "move_root" in stage["tool_options"]
    assert p["evidence_required_first"] == (
        cause not in {"grasp_misaligned", "grasp_timing"}
    )


def test_measure_real_geometry_without_inventing_grasp_or_visibility(tmp_path):
    path = snapshot(tmp_path, "s.json", 25, 0.1)
    m = measure_task1_repair_state(path)
    assert m["object_eef_distance_m"] == 0
    assert m["object_target_distance_m"] == pytest.approx(0.1)
    assert "grasp_contact" in m["unknown"]
    assert "policy_visibility" in m["unknown"]
    assert m["native_success"] is None
    d = json.loads(open(path).read())
    d["state"]["root_pose"][0] = float("nan")
    save(tmp_path / "s.json", d)
    with pytest.raises(ValueError, match="finite"):
        measure_task1_repair_state(path)


def sequence(tmp_path):
    a = attribution(tmp_path)
    plan = plan_task1_repair(a, "grasp_misaligned")
    p = tmp_path / "plan.json"
    save(p, plan)
    snapshot(tmp_path, "before.json", 10)
    snapshot(tmp_path, "middle.json", 20, 0.02)
    snapshot(tmp_path, "after.json", 40, 0.04, native=True)
    save(tmp_path / "result1.json", {"target_reached": False})
    save(tmp_path / "result2.json", {})
    record = {
        "schema": "task1_repair_sequence_v1",
        "attempt_id": "failure3-composite1",
        "plan_path": "plan.json",
        "plan_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "status": "complete",
        "steps": [
            {
                "stage_id": "align",
                "tool": "move_eef_to",
                "arguments": {"xyz": [0.02, 0, 1]},
                "before_path": "before.json",
                "after_path": "middle.json",
                "result_path": "result1.json",
            },
            {
                "stage_id": "handoff",
                "tool": "groot_act",
                "arguments": {"chunks": 1},
                "before_path": "middle.json",
                "after_path": "after.json",
                "result_path": "result2.json",
            },
        ],
    }
    return save(tmp_path / "sequence.json", record)


def test_sequence_keeps_native_success_and_tracking_failure_separate(tmp_path):
    r = review_task1_repair_sequence(sequence(tmp_path))
    assert r["native_success_observed"] is True
    assert r["policy_handoff_observed"] is True
    assert r["steps"][0]["next_decision"] == "review_tracking_and_phase"
    assert r["steps"][0]["target_reached"] is False
    assert r["grasp_intervention_review"]["verified"] is False
    assert r["steps"][0]["eef_delta_xyz_m"] == pytest.approx([0.02, 0, 0])
    assert r["steps"][0]["root_delta_xyz_m"] == [0, 0, 0]
    assert r["automatic_retry"] is False


@pytest.mark.parametrize("fault", ["plan", "session", "time", "tool"])
def test_sequence_rejects_mixed_or_mutated_records(tmp_path, fault):
    path = sequence(tmp_path)
    if fault == "plan":
        p = tmp_path / "plan.json"
        p.write_text(p.read_text() + " ")
    elif fault in {"session", "time"}:
        p = tmp_path / "after.json"
        d = json.loads(p.read_text())
        d["state"]["episode" if fault == "session" else "steps"] = 0
        save(p, d)
    else:
        p = tmp_path / "sequence.json"
        d = json.loads(p.read_text())
        d["steps"][0]["tool"] = "move_root"
        save(p, d)
    with pytest.raises(ValueError):
        review_task1_repair_sequence(path)


def test_error_is_recorded_without_counting_steps_as_attempts(tmp_path):
    path = sequence(tmp_path)
    save(tmp_path / "result1.json", {"error": "IK unavailable"})
    r = review_task1_repair_sequence(path)
    assert r["execution_error_observed"] is True
    assert len(r["steps"]) == 2
    assert r["attempt_id"] == "failure3-composite1"


def test_grasp_method_requires_one_verified_grasp_before_handoff(tmp_path):
    plan = plan_task1_repair(attribution(tmp_path), "grasp_misaligned")
    assert plan["method_version"] == "1.4"
    assert plan["skill"]["cause"] == "grasp_misaligned"
    assert plan["objective"] == "first_attempt_verified_grasp"
    contract = plan["handoff_contract"]
    assert contract["required_stages"] == ["align", "close", "lift"]
    assert contract["maximum_grasp_closures"] == 1
    assert contract["allow_policy_regrasp"] is False
    assert contract["native_success_is_grasp_evidence"] is False
    assert "禁止" in plan["branches"]["early_handoff"]


def test_native_success_after_perturbation_does_not_complete_grasp_repair(tmp_path):
    review = review_task1_repair_sequence(sequence(tmp_path))
    assert review["native_success_observed"] is True
    grasp = review["grasp_intervention_review"]
    assert grasp["verified"] is False
    assert grasp["closure_commands_before_handoff"] == 0
    assert grasp["stage_contract_satisfied"] is False
    assert grasp["status"] == "incomplete_grasp_intervention"
    assert grasp["policy_handoff_without_verified_grasp"] is True


def test_visibility_repair_does_not_require_grasp_completion(tmp_path):
    plan = plan_task1_repair(attribution(tmp_path), "target_not_visible")
    assert plan["handoff_contract"]["requires_verified_grasp"] is False


def test_historical_method_version_still_reviewable(tmp_path):
    path = sequence(tmp_path)
    plan_path = tmp_path / "plan.json"
    plan = json.loads(plan_path.read_text())
    plan["method_version"] = "1.0"
    plan.pop("handoff_contract")
    save(plan_path, plan)
    record = json.loads(open(path).read())
    record["plan_sha256"] = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    save(tmp_path / "sequence.json", record)
    review = review_task1_repair_sequence(path)
    assert review["native_success_observed"] is True
    assert review["grasp_intervention_review"] is None


@pytest.mark.parametrize("version", ["1.0", "1.1", "1.2", "1.3"])
def test_previous_method_versions_remain_reviewable(tmp_path, version):
    path = sequence(tmp_path)
    plan_path = tmp_path / "plan.json"
    plan = json.loads(plan_path.read_text())
    plan["method_version"] = version
    plan.pop("skill")
    save(plan_path, plan)
    record = json.loads(open(path).read())
    record["plan_sha256"] = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    save(tmp_path / "sequence.json", record)
    assert review_task1_repair_sequence(path)["native_success_observed"] is True


def test_execution_error_still_stops_phase_review(tmp_path):
    path = sequence(tmp_path)
    save(
        tmp_path / "result1.json",
        {"target_reached": False, "error": "execution failed"},
    )
    review = review_task1_repair_sequence(path)
    assert review["steps"][0]["next_decision"] == "stop_and_diagnose"
    assert review["execution_error_observed"]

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

"""Offline intervention review contracts with recorded state evidence."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from robots.g1_sim.intervention_experience import (
    find_intervention_experience,
    review_intervention_attempt,
)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def experiment(tmp_path):
    candidate = {
        "attempt": 1,
        "tool": "rotate_waist",
        "arguments": {"yaw": 0.1},
        "reference_id": 0,
        "correction_fraction": 0.5,
        "base_geometry_gap_m": 0.02,
        "heading_gap_deg": 1,
        "rationale": "Improve view (hypothesis)",
    }
    before = {
        "steps": 10,
        "root_pose": [0, 0, 1],
        "joint_positions": {"waist_yaw_joint": 0},
        "placement_validation": {"verified_placement": False},
    }
    handoff = copy.deepcopy(before)
    handoff["steps"] = 20
    handoff["joint_positions"]["waist_yaw_joint"] = 0.1
    end = {
        "steps": 30,
        "phase": "terminal",
        "fall": False,
        "placement_validation": {
            "first_native_success_step": 25,
            "verified_placement": True,
            "checks": {"settled": True},
        },
    }
    trial = {
        "failure_id": 2,
        "attempt": 1,
        "candidate": candidate,
        "source": "original-attempt",
        "anchor_frame": 10,
        "status": "complete",
        "finished_at": 1,
        "restored_state": before,
        "handoff_state": handoff,
        "handoff_step": 20,
        "policy_steps_after_handoff": 10,
        "end_state": end,
        "native_success_after_handoff": True,
        "verified_placement_after_handoff": True,
        "commands": [
            {
                "tool": "restore_to_frame",
                "result": {
                    "physical_state_matches": True,
                    "controller": {"controller_targets_match": True},
                },
            },
            {
                "tool": "rotate_waist",
                "arguments": {"yaw": 0.1},
                "result": {"state": handoff, "target_reached": True},
                "is_error": False,
            },
        ],
    }
    plan = {
        "total_attempts": 3,
        "failures": [
            {
                "sample_id": 2,
                "attempt": "original-attempt",
                "anchor_frame": 10,
                "phase": "pregrasp",
                "anchor_features": {},
                "candidates": [],
            }
        ],
    }
    for i, status in enumerate(("complete", "error", "running"), 1):
        row = copy.deepcopy(trial)
        row.update(attempt=i, status=status, finished_at=i if i < 3 else None)
        row["candidate"]["attempt"] = i
        if i != 1:
            for key in (
                "end_state",
                "handoff_state",
                "handoff_step",
                "policy_steps_after_handoff",
                "native_success_after_handoff",
                "verified_placement_after_handoff",
            ):
                row.pop(key)
            row["commands"][-1]["result"] = {"error": "body tilt", "state": handoff}
            row["commands"][-1]["is_error"] = True
        plan["failures"][0]["candidates"].append(row["candidate"])
        save(tmp_path / f"failure_002/trial_{i:02}.json", row)
    save(tmp_path / "plan.json", plan)
    save(
        tmp_path / "started.json",
        {
            "plan_sha256": hashlib.sha256(
                (tmp_path / "plan.json").read_bytes()
            ).hexdigest()
        },
    )
    return tmp_path


def test_rates_include_errors_exclude_pending_and_do_not_infer_visibility(experiment):
    report = review_intervention_attempt(str(experiment), 2, 2)
    assert report["context_rates_before"]["strict_proxy_rate"] == 1
    assert report["context_rates_after"]["strict_proxy_rate"] == 0.5
    assert report["execution_error"] == "body tilt"
    first = review_intervention_attempt(str(experiment), 2, 1)
    assert first["observed_state_changes"]["waist_yaw_change_deg"] == pytest.approx(
        5.72958
    )
    assert first["visibility_effect"] == "unknown_requires_before_after_image_review"
    result = find_intervention_experience(str(experiment), top_k=1)
    assert result["matching_rates"]["ended_attempts"] == 2
    assert result["matching_rates"]["pending_attempts"] == 1
    assert result["matching_rates"]["complete_policy_continuations"] == 1
    assert len(result["examples"]["execution_error"]) == 1
    assert (
        find_intervention_experience(str(experiment), phase="early_lift")[
            "matching_rates"
        ]["native_rate"]
        is None
    )


@pytest.mark.parametrize(
    "field", ["native_success_after_handoff", "verified_placement_after_handoff"]
)
def test_inconsistent_success_is_rejected(experiment, field):
    path = experiment / "failure_002/trial_01.json"
    data = json.loads(path.read_text())
    data[field] = False
    save(path, data)
    with pytest.raises(ValueError, match="consistent"):
        review_intervention_attempt(str(experiment), 2, 1)


def test_success_during_intervention_is_not_policy_success(experiment):
    path = experiment / "failure_002/trial_01.json"
    data = json.loads(path.read_text())
    data["end_state"]["placement_validation"]["first_native_success_step"] = 19
    data["native_success_after_handoff"] = False
    save(path, data)
    assert (
        review_intervention_attempt(str(experiment), 2, 1)[
            "native_success_after_handoff"
        ]
        is False
    )


@pytest.mark.parametrize(
    "corruption", ["duplicate", "plan", "candidate", "restore", "repeat_command"]
)
def test_corrupted_evidence_is_rejected(experiment, corruption):
    path = experiment / "failure_002/trial_01.json"
    data = json.loads(path.read_text())
    if corruption == "duplicate":
        save(experiment / "failure_002/trial_copy.json", data)
    elif corruption == "plan":
        (experiment / "plan.json").write_text(
            (experiment / "plan.json").read_text() + " "
        )
    else:
        if corruption == "candidate":
            data["candidate"]["arguments"]["yaw"] = 1
        elif corruption == "restore":
            data["commands"][0]["result"]["physical_state_matches"] = False
        else:
            data["commands"].append(data["commands"][-1])
        save(path, data)
    with pytest.raises(ValueError):
        find_intervention_experience(str(experiment))


@pytest.mark.parametrize(
    "interactive,task", [(False, "task1"), (True, "task1"), (True, "task2")]
)
def test_tool_registration_and_readonly_dispatch(
    experiment, tmp_path, interactive, task
):
    from robots.g1_sim.toolkit import G1SimToolkit
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.memory import MemoryManager
    from rpent.utils.logging import init_output_dir

    init_output_dir(tmp_path / "output")

    class NoSimulator:
        closing = False

        def call(self, *args, **kwargs):
            if self.closing and args == ("stop",):
                return {}
            raise AssertionError("Read-only review must not call the simulator")

    toolkit = G1SimToolkit(
        rpc=NoSimulator(),
        output_dir=tmp_path / "output",
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        interactive=interactive,
        task=task,
    )
    try:
        names = {t.name for t in toolkit.list_tools()}
        assert ("review_intervention_attempt" in names) == (task == "task1")
        assert ("find_intervention_experience" in names) == (task == "task1")
        if task == "task1":
            result = toolkit.execute_tool(
                "review_intervention_attempt",
                {"experiment_dir": str(experiment), "failure_id": 2, "attempt": 1},
            )
            assert not result.is_error, result.data
            assert result.data["strict_proxy_success_after_handoff"] is True
            assert Path(result.data["report_path"]).is_file()
    finally:
        toolkit.rpc.closing = True
        toolkit.close()


def test_review_links_actual_boundary_inputs_and_rejects_wrong_step(experiment):
    import numpy as np

    from robots.g1_sim.policy_inputs import PolicyInputRecorder

    class Client:
        def get_action(self, observation, options=None):
            return {}, {}

    path = experiment / "failure_002/trial_01.json"
    trial = json.loads(path.read_text())
    payload = {
        "video": {"ego_view": np.zeros((1, 1, 4, 6, 3), dtype=np.uint8)},
        "state": {"waist": np.zeros((1, 1, 3), dtype=np.float32)},
        "language": {"task": [["Pick up the banana"]]},
    }
    for name, step in (("intervention", 10), ("policy", 20)):
        directory = experiment / name
        directory.mkdir()
        PolicyInputRecorder(
            Client(), directory / "query_0000", {"control_step": step}
        ).get_action(payload)
    trial["commands"][-1]["result"]["action_directory"] = str(
        experiment / "intervention"
    )
    trial["commands"].append(
        {
            "tool": "collect_policy",
            "result": {"action_directory": str(experiment / "policy")},
        }
    )
    save(path, trial)
    report = review_intervention_attempt(str(experiment), 2, 1)
    pair = report["evidence"]["policy_inputs"]
    assert pair["before_intervention"]["context"]["control_step"] == 10
    assert pair["after_handoff"]["context"]["control_step"] == 20
    assert pair["after_handoff"]["integrity_checked"]
    assert report["visibility_effect"] == "unknown_requires_before_after_image_review"
    record_path = experiment / "policy/query_0000/request.json"
    saved = json.loads(record_path.read_text())
    saved["context"]["control_step"] = 21
    save(record_path, saved)
    with pytest.raises(ValueError, match="control step"):
        review_intervention_attempt(str(experiment), 2, 1)


def test_native_success_is_repair_success_without_control_or_strict_proxy(experiment):
    path = experiment / "failure_002/trial_01.json"
    trial = json.loads(path.read_text())
    trial["end_state"]["placement_validation"].update(
        verified_placement=False, checks={"inside_basket_xy": False}
    )
    trial["verified_placement_after_handoff"] = False
    save(path, trial)
    report = review_intervention_attempt(str(experiment), 2, 1)
    assert report["effect_assessment"].startswith("success:")
    assert report["repair_workflow"]["untreated_control_required"] is False
    assert report["repair_rates_after"]["native_rate"] == 1
    assert report["repair_rates_after"]["strict_proxy_rate"] == 0
    result = find_intervention_experience(str(experiment))
    assert result["repair_rates"]["native_rate"] == 0.5
    assert result["repair_rates"]["execution_errors"] == 1
    assert result["repair_rates"]["pending_attempts"] == 1
    assert len(result["repair_success_examples"]) == 1


def test_historical_untreated_control_is_excluded_from_repair_rates(experiment):
    path = experiment / "failure_002/trial_01.json"
    trial = json.loads(path.read_text())
    trial["candidate"].update(
        condition="direct_policy", tool="observe_current", arguments={}
    )
    trial["commands"][-1].update(tool="observe_current", arguments={})
    save(path, trial)
    plan = json.loads((experiment / "plan.json").read_text())
    plan["failures"][0]["candidates"][0] = trial["candidate"]
    save(experiment / "plan.json", plan)
    save(
        experiment / "started.json",
        {
            "plan_sha256": hashlib.sha256(
                (experiment / "plan.json").read_bytes()
            ).hexdigest()
        },
    )
    result = find_intervention_experience(str(experiment))
    assert result["matching_rates"]["ended_attempts"] == 2
    assert result["matching_rates"]["native_successes"] == 1
    assert result["repair_rates"]["ended_attempts"] == 1
    assert result["repair_rates"]["native_successes"] == 0
    assert result["repair_rates"]["execution_errors"] == 1
    assert not result["repair_success_examples"]

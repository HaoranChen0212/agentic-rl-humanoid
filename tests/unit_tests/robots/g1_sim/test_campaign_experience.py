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

"""Campaign retrieval preserves committed outcomes without running robot actions."""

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
def campaign(tmp_path):
    root = tmp_path / "campaign"
    save(
        root / "cohort.json",
        {
            "failure_count": 2,
            "max_attempts_per_failure": 3,
            "max_total_attempts": 6,
            "failures": [
                {
                    "sample_id": sample,
                    "attempt": f"original-{sample}",
                    "trajectory_sha256": f"source-{sample}",
                }
                for sample in (2, 3)
            ],
        },
    )
    for sample, attempt, success, error in [
        (2, 1, False, "IK failed"),
        (2, 2, True, None),
        (3, 1, False, None),
        (3, 2, None, None),
    ]:
        trial = root / f"failure_{sample:03d}/trial_{attempt:02d}"
        plan_path = trial.parent / f"plan_{attempt:02d}/repair-plan.json"
        save(
            plan_path,
            {
                "sample_id": sample,
                "source": f"original-{sample}",
                "trajectory_sha256": f"source-{sample}",
                "cause": "grasp_misaligned",
                "objective": "first_grasp",
                "restore_frame": 100,
            },
        )
        save(
            trial / "reserved.json",
            {
                "sample_id": sample,
                "attempt": attempt,
                "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
            },
        )
        if sample == 3 and attempt == 2:
            # Partial evidence is not a committed review.
            save(trial / "evidence.json", {"native_success": True})
            continue
        actions = (
            []
            if error
            else [
                {"action": "move_eef_to", "executed_steps": 40},
                {"action": "servo_wrist", "executed_steps": 20},
            ]
        )
        if success:
            actions += [
                {"action": "groot_act", "executed_steps": 15},
                {"action": "continue_after_success", "executed_steps": 200},
            ]
        evidence = {
            "sample_id": sample,
            "campaign_attempt": attempt,
            "native_success": success,
            "restore_passed": True,
            "local_outcome": "verified" if success else "failed",
            "policy_handoff": bool(success),
            "execution_error": error,
            "fall": False,
            "post_success": {"executed_steps": 200} if success else None,
            "executed_actions": actions,
            "process_exit": {"exit_code": 0},
            "public_audit": str(trial / "public-audit.json"),
        }
        save(trial / "evidence.json", evidence)
        save(
            trial / "review-summary.json",
            {
                **evidence,
                "remote_review": {
                    "skill_action": "keep",
                    "next_change": "Recheck measured alignment; untested proposal.",
                },
            },
        )
        save(
            trial / "completed.json",
            {"time": sample * 10 + attempt, "native_success": success},
        )
    save(
        root / "model-config-audit/request-audit.json",
        {
            "stages": [
                {
                    "stage": "failure_002/trial_02",
                    "actual_high_verified": False,
                    "configurations": [
                        {"model": "gpt-6-astra", "effort": "medium", "requests": 3}
                    ],
                }
            ]
        },
    )
    return root


def test_completed_counts_and_costs_preserve_pending_and_zero_motion_errors(campaign):
    result = find_intervention_experience(str(campaign), top_k=1)
    counts = result["matching_counts"]
    assert (
        counts["allocated_slots"],
        counts["completed_slots"],
        counts["pending_slots"],
    ) == (4, 3, 1)
    assert (
        counts["native_successes"],
        counts["native_failures"],
        counts["execution_errors"],
    ) == (1, 2, 1)
    assert counts["policy_handoffs"] == 1
    assert len(result["examples"]["unsuccessful"]) == 1
    row = result["repair_success_examples"][0]
    assert row["cost"] == {
        "intervention_actions": 2,
        "intervention_steps": 60,
        "policy_task_steps": 15,
        "policy_post_success_steps": 200,
    }
    assert row["actual_high_verified"] is False
    assert row["model_request_configurations"][0]["effort"] == "medium"
    assert "native_rate" not in counts


def test_filters_use_executed_components_and_exact_objective(campaign):
    result = find_intervention_experience(
        str(campaign), phase="first_grasp", tool_name="servo_wrist"
    )
    assert result["matching_counts"]["completed_slots"] == 2
    assert result["matching_counts"]["pending_slots"] == 0
    assert (
        find_intervention_experience(str(campaign), tool_name="move_root")[
            "matching_counts"
        ]["allocated_slots"]
        == 0
    )
    assert (
        find_intervention_experience(str(campaign), failure_id=2)["matching_counts"][
            "allocated_slots"
        ]
        == 2
    )
    assert (
        find_intervention_experience(str(campaign), phase="transport")[
            "matching_counts"
        ]["allocated_slots"]
        == 0
    )


def test_single_review_keeps_chronology_and_does_not_publish_partial_success(campaign):
    result = review_intervention_attempt(str(campaign), 2, 2)
    assert result["context_counts_before"]["native_successes"] == 0
    assert result["context_counts_after"]["native_successes"] == 1
    assert result["context_counts_after"]["execution_errors"] == 1
    pending = review_intervention_attempt(str(campaign), 3, 2)
    assert pending["status"] == "pending"
    assert "native_success" not in pending
    assert pending["context_counts_after"]["pending_slots"] == 1
    with pytest.raises(ValueError, match="none found"):
        review_intervention_attempt(str(campaign), 3, 3)


def test_unknown_outcomes_and_post_success_errors_remain_separate(campaign):
    for relative, success, error in [
        ("failure_002/trial_01", None, "startup failed"),
        ("failure_002/trial_02", True, "post-success error"),
    ]:
        trial = campaign / relative
        for name in ["evidence.json", "review-summary.json", "completed.json"]:
            path = trial / name
            data = json.loads(path.read_text())
            data["native_success"] = success
            if name != "completed.json":
                data["execution_error"] = error
            save(path, data)
    result = find_intervention_experience(str(campaign))
    counts = result["matching_counts"]
    assert counts["native_successes"] == 1
    assert counts["native_unknown"] == 1
    assert counts["native_failures"] == 1
    assert counts["execution_errors"] == 2
    assert (
        result["repair_success_examples"][0]["execution_error"] == "post-success error"
    )
    assert result["examples"]["execution_error"][0]["attempt"] == 2


@pytest.mark.parametrize(
    "corruption",
    [
        "plan_hash",
        "source",
        "identity",
        "summary",
        "marker",
        "duplicate",
        "unreserved",
        "budget",
    ],
)
def test_corrupted_campaign_binding_is_rejected(campaign, corruption):
    trial = campaign / "failure_002/trial_02"
    plan = trial.parent / "plan_02/repair-plan.json"
    if corruption == "plan_hash":
        plan.write_text(plan.read_text() + " ")
    elif corruption == "source":
        data = json.loads(plan.read_text())
        data["source"] = "wrong-source"
        save(plan, data)
        reserved = json.loads((trial / "reserved.json").read_text())
        reserved["plan_sha256"] = hashlib.sha256(plan.read_bytes()).hexdigest()
        save(trial / "reserved.json", reserved)
    elif corruption == "duplicate":
        save(
            trial.parent / "trial_duplicate/reserved.json",
            json.loads((trial / "reserved.json").read_text()),
        )
    elif corruption == "unreserved":
        (trial / "reserved.json").unlink()
    elif corruption == "budget":
        p = campaign / "cohort.json"
        data = json.loads(p.read_text())
        data["max_total_attempts"] = 3
        save(p, data)
    else:
        p = (
            trial
            / {
                "identity": "evidence.json",
                "summary": "review-summary.json",
                "marker": "completed.json",
            }[corruption]
        )
        data = json.loads(p.read_text())
        data["sample_id" if corruption == "identity" else "native_success"] = (
            99 if corruption == "identity" else False
        )
        save(p, data)
    with pytest.raises(ValueError):
        find_intervention_experience(str(campaign))


def test_real_toolkit_dispatch_is_readonly_for_campaign(campaign, tmp_path):
    from robots.g1_sim.toolkit import G1SimToolkit
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.memory import MemoryManager
    from rpent.utils.logging import init_output_dir

    class NoSimulator:
        closing = False

        def call(self, *args, **kwargs):
            if self.closing and args == ("stop",):
                return {}
            raise AssertionError("Campaign retrieval must not call the simulator")

    before = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in campaign.rglob("*.json")
    }
    init_output_dir(tmp_path / "output")
    toolkit = G1SimToolkit(
        rpc=NoSimulator(),
        output_dir=tmp_path / "output",
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        interactive=True,
        task="task1",
    )
    try:
        result = toolkit.execute_tool(
            "find_intervention_experience",
            {"experiment_dir": str(campaign), "top_k": 1},
        )
        assert not result.is_error, result.data
        assert result.data["matching_counts"]["completed_slots"] == 3
        assert Path(result.data["report_path"]).is_file()
        result = toolkit.execute_tool(
            "review_intervention_attempt",
            {"experiment_dir": str(campaign), "failure_id": 2, "attempt": 2},
        )
        assert not result.is_error, result.data
        assert result.data["native_success"] is True
    finally:
        toolkit.rpc.closing = True
        toolkit.close()
    assert {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in campaign.rglob("*.json")
    } == before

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

"""Read completed composite repairs from a Task1 campaign without replaying them."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

POLICY_ACTIONS = {"groot_act", "continue_after_success"}
LIMITATIONS = [
    "Counts describe recorded slots, not generalization rates or causal uplift.",
    "Cause labels and proposed next changes retain their recorded evidence status.",
    "Native success, local grasp verification and policy handoff are separate outcomes.",
    "Source binding is checked against the cohort and reserved plan; raw trajectories are not reread.",
    "Only completed.json commits a reviewed result; other reserved slots remain pending.",
    "Tool versions can differ between attempts; check contract and deployment records before reuse.",
]


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _load(root: Path) -> list[dict]:
    cohort = _read(root / "cohort.json")
    failures = {row["sample_id"]: row for row in cohort["failures"]}
    if len(failures) != cohort["failure_count"] or len(failures) != len(
        cohort["failures"]
    ):
        raise ValueError("Expected unique cohort failures matching failure_count")
    for marker in root.glob("failure_*/trial_*/completed.json"):
        if not (marker.parent / "reserved.json").is_file():
            raise ValueError(f"Expected reserved slot for completed attempt: {marker}")
    model_path = root / "model-config-audit/request-audit.json"
    models = (
        {row["stage"]: row for row in _read(model_path)["stages"]}
        if model_path.is_file()
        else {}
    )
    rows, seen = [], set()
    for reservation_path in sorted(root.glob("failure_*/trial_*/reserved.json")):
        trial = reservation_path.parent
        reserved = _read(reservation_path)
        sample, attempt = reserved["sample_id"], reserved["attempt"]
        key = (sample, attempt)
        expected = root / f"failure_{sample:03d}" / f"trial_{attempt:02d}"
        if (
            key in seen
            or trial != expected
            or sample not in failures
            or not 1 <= attempt <= cohort["max_attempts_per_failure"]
        ):
            raise ValueError(f"Expected unique authorized campaign slot: {trial}")
        seen.add(key)
        plan_path = trial.parent / f"plan_{attempt:02d}/repair-plan.json"
        plan_bytes = plan_path.read_bytes()
        plan = json.loads(plan_bytes)
        original = failures[sample]
        if (
            hashlib.sha256(plan_bytes).hexdigest() != reserved["plan_sha256"]
            or plan["sample_id"] != sample
            or plan["source"] != original["attempt"]
            or plan["trajectory_sha256"] != original["trajectory_sha256"]
        ):
            raise ValueError(
                f"Expected reserved plan and cohort source to match: {trial}"
            )
        row = {
            "failure_id": sample,
            "attempt": attempt,
            "status": "pending",
            "finished_at": None,
            "cause": plan["cause"],
            "phase": plan["objective"],
            "restore_frame": plan["restore_frame"],
            "tools": [],
            "evidence": {"plan": str(plan_path), "reservation": str(reservation_path)},
        }
        marker = trial / "completed.json"
        if marker.is_file():
            row.update(_completed(trial, row, _read(marker), models))
        rows.append(row)
    if len(rows) > cohort["max_total_attempts"]:
        raise ValueError("Expected allocated slots within campaign max_total_attempts")
    return sorted(
        rows,
        key=lambda r: (r["finished_at"] or math.inf, r["failure_id"], r["attempt"]),
    )


def _completed(trial: Path, row: dict, marker: dict, models: dict) -> dict:
    evidence_path = trial / "evidence.json"
    review_path = trial / "review-summary.json"
    evidence, summary = _read(evidence_path), _read(review_path)
    if (
        evidence["sample_id"] != row["failure_id"]
        or evidence["campaign_attempt"] != row["attempt"]
        or any(summary.get(key) != value for key, value in evidence.items())
        or marker["native_success"] is not evidence["native_success"]
        or not any(evidence["native_success"] is value for value in (True, False, None))
        or not math.isfinite(marker["time"])
        or marker["time"] <= 0
    ):
        raise ValueError(f"Expected consistent committed campaign evidence: {trial}")
    review = summary["remote_review"]
    actions = evidence.get("executed_actions", [])
    interventions = [a for a in actions if a["action"] not in POLICY_ACTIONS]
    process_exit = evidence["process_exit"]
    execution_error = evidence["execution_error"]
    if not execution_error and process_exit["exit_code"] != 0:
        execution_error = f"process_exit_{process_exit['exit_code']}"
    model = models.get(f"{trial.parent.name}/{trial.name}", {})
    return {
        "status": "completed",
        "finished_at": marker["time"],
        "execution_started_at": process_exit.get("started_at"),
        "tools": sorted({a["action"] for a in interventions}),
        "native_success": evidence["native_success"],
        "restore_passed": evidence["restore_passed"],
        "local_outcome": evidence["local_outcome"],
        "policy_handoff": evidence["policy_handoff"],
        "execution_error": execution_error,
        "fall": evidence["fall"],
        "post_success": evidence["post_success"],
        "cost": {
            "intervention_actions": len(interventions),
            "intervention_steps": sum(a["executed_steps"] for a in interventions),
            "policy_task_steps": sum(
                a["executed_steps"] for a in actions if a["action"] == "groot_act"
            ),
            "policy_post_success_steps": sum(
                a["executed_steps"]
                for a in actions
                if a["action"] == "continue_after_success"
            ),
        },
        "skill_action": review["skill_action"],
        "next_change": review["next_change"],
        "model_request_configurations": model.get("configurations", []),
        "actual_high_verified": model.get("actual_high_verified"),
        "evidence": {
            **row["evidence"],
            "attempt": str(evidence_path),
            "review": str(review_path),
            "public_audit": evidence["public_audit"],
        },
    }


def _counts(rows: list[dict]) -> dict:
    done = [r for r in rows if r["status"] == "completed"]
    return {
        "allocated_slots": len(rows),
        "completed_slots": len(done),
        "pending_slots": len(rows) - len(done),
        "native_successes": sum(r["native_success"] is True for r in done),
        "native_failures": sum(r["native_success"] is False for r in done),
        "native_unknown": sum(r["native_success"] is None for r in done),
        "execution_errors": sum(bool(r["execution_error"]) for r in done),
        "policy_handoffs": sum(r["policy_handoff"] is True for r in done),
        "local_verified": sum(r["local_outcome"] == "verified" for r in done),
        "scope": "Recorded completed slots; outcome and error counts can overlap.",
    }


def find_campaign_experience(
    root: Path, failure_id: int, phase: str, tool_name: str, top_k: int
) -> dict:
    """Return committed campaign cases and counts, with executed-tool filtering."""
    rows = [
        row
        for row in _load(root)
        if (failure_id == -1 or row["failure_id"] == failure_id)
        and (not phase or row["phase"] == phase)
        and (not tool_name or tool_name in row["tools"])
    ]
    done = list(reversed([r for r in rows if r["status"] == "completed"]))
    return {
        "schema": "task1_campaign_experience_v1",
        "tool_contracts": str(root / "TOOL-CONTRACTS.md")
        if (root / "TOOL-CONTRACTS.md").is_file()
        else None,
        "example_order": "most recently completed first",
        "matching_counts": _counts(rows),
        "repair_success_examples": [r for r in done if r["native_success"] is True][
            :top_k
        ],
        "examples": {
            "unsuccessful": [r for r in done if r["native_success"] is False][:top_k],
            "execution_error": [r for r in done if r["execution_error"]][:top_k],
            "unknown": [r for r in done if r["native_success"] is None][:top_k],
        },
        "limitations": LIMITATIONS,
    }


def review_campaign_attempt(root: Path, failure_id: int, attempt: int) -> dict:
    """Read one campaign slot and counts for preceding cases in its context."""
    rows = _load(root)
    selected = next(
        (r for r in rows if (r["failure_id"], r["attempt"]) == (failure_id, attempt)),
        None,
    )
    if selected is None:
        raise ValueError(
            f"Expected recorded campaign attempt {failure_id}/{attempt}; none found"
        )
    prior = [
        r
        for r in rows[: rows.index(selected)]
        if all(r[k] == selected[k] for k in ("failure_id", "cause", "phase"))
    ]
    return {
        "schema": "task1_campaign_experience_v1",
        **selected,
        "context_counts_before": _counts(prior),
        "context_counts_after": _counts(prior + [selected]),
        "limitations": LIMITATIONS,
    }

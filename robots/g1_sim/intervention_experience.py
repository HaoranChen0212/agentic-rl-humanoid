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

"""Read recorded Task1 interventions without connecting to the simulator."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

TERMINAL = {"complete", "error"}
REPAIR_WORKFLOW = {
    "objective": "intervene_then_original_policy_succeeds",
    "untreated_control_required": False,
    "success_criterion": "environment_native_success_after_handoff",
    "placement_proxy_role": "diagnostic_only",
    "handoff_guidance": (
        "Inspect achieved motion, grasp, clearance and robot stability before "
        "resuming policy; elapsed action steps alone do not establish readiness. "
        "These review tools report evidence and do not enforce a runtime handoff gate."
    ),
    "iteration_guidance": (
        "Review the failure cause, intended versus achieved effect and policy outcome "
        "after each attempt. Change the next correction only within the authorized "
        "budget and plan; do not automatically retry execution errors."
    ),
}
LIMITATIONS = [
    "Untreated replay is optional; recorded repair success does not claim causal uplift.",
    "Contexts group the same failure, phase and tool; parameters can still differ.",
    "Phase-only matches do not establish geometric or visual similarity.",
    "Visibility and exact policy input images require separate image review.",
    "Placement validation is a conservative geometry proxy, not contact ground truth.",
]


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _load(experiment_dir: str) -> list[dict]:
    root = Path(experiment_dir).expanduser().resolve()
    plan_bytes = (root / "plan.json").read_bytes()
    plan = json.loads(plan_bytes)
    if (
        _read(root / "started.json")["plan_sha256"]
        != hashlib.sha256(plan_bytes).hexdigest()
    ):
        raise ValueError("Expected unchanged started plan; plan SHA256 differs")
    expected = {}
    for failure in plan["failures"]:
        for candidate in failure["candidates"]:
            key = (failure["sample_id"], candidate["attempt"])
            if key in expected:
                raise ValueError(
                    f"Expected unique planned attempt; found duplicate {key}"
                )
            expected[key] = (failure, candidate)
    if len(expected) != plan["total_attempts"]:
        raise ValueError("Expected total_attempts to match unique planned candidates")
    seen, rows = set(), []
    for path in sorted(root.glob("failure_*/trial_*.json")):
        trial = _read(path)
        key = (trial["failure_id"], trial["attempt"])
        if key in seen or key not in expected:
            raise ValueError(
                f"Expected unique planned attempt; found duplicate or unplanned {key}"
            )
        seen.add(key)
        failure, candidate = expected[key]
        if (
            trial["candidate"] != candidate
            or trial["source"] != failure["attempt"]
            or trial["anchor_frame"] != failure["anchor_frame"]
        ):
            raise ValueError(
                f"Expected trial to match frozen candidate/source/frame: {path}"
            )
        rows.append(_review(trial, failure, path))
    return sorted(
        rows,
        key=lambda r: (r["finished_at"] or math.inf, r["failure_id"], r["attempt"]),
    )


def _policy_input_pair(trial: dict, intervention: dict) -> dict:
    from robots.g1_sim.policy_inputs import read_policy_input

    after = next(
        (
            command["result"]
            for command in trial["commands"]
            if command["tool"] in {"collect_policy", "groot_act"}
        ),
        {},
    )
    records = {}
    for label, result, expected_step in (
        ("before_intervention", intervention, trial["anchor_frame"]),
        ("after_handoff", after, trial.get("handoff_step")),
    ):
        action_directory = result.get("action_directory")
        directory = Path(action_directory) / "query_0000" if action_directory else None
        if directory is None or not (directory / "request.json").exists():
            records[label] = None
            continue
        record = read_policy_input(directory)
        if record["context"]["control_step"] != expected_step:
            raise ValueError(
                "Expected policy input at the intervention/handoff control step"
            )
        records[label] = record
    return records


def _review(trial: dict, failure: dict, path: Path) -> dict:
    if trial["status"] in TERMINAL and not trial.get("finished_at"):
        raise ValueError(f"Expected finished_at for ended attempt: {path}")
    candidate = trial["candidate"]
    commands = trial["commands"]
    interventions = [c for c in commands if c["tool"] == candidate["tool"]]
    if len(interventions) > 1:
        raise ValueError(f"Expected at most one candidate execution: {path}")
    if interventions and interventions[0]["arguments"] != candidate["arguments"]:
        raise ValueError(f"Expected executed arguments to match candidate: {path}")
    result = interventions[0].get("result", {}) if interventions else {}
    before = trial.get("restored_state", {})
    after = trial.get("handoff_state") or result.get("state", {})
    end = trial.get("end_state") or result.get("state", {})
    restoration = next(
        (c["result"] for c in commands if c["tool"] == "restore_to_frame"), {}
    )
    restore_valid = (
        restoration.get("physical_state_matches") is True
        and restoration.get("controller", {}).get("controller_targets_match") is True
    )
    handoff = trial.get("handoff_step")
    steps = trial.get("policy_steps_after_handoff", 0)
    validation = end.get("placement_validation", {})
    first_native = validation.get("first_native_success_step")
    complete = trial["status"] == "complete"
    if complete:
        if not restore_valid or not interventions or interventions[0].get("is_error"):
            raise ValueError(
                f"Expected valid restore and executed intervention for complete trial: {path}"
            )
        if handoff is None or steps <= 0 or end.get("steps", 0) - handoff != steps:
            raise ValueError(
                f"Expected complete policy continuation after handoff: {path}"
            )
        if end.get("phase") != "terminal":
            raise ValueError(f"Expected terminal state for complete trial: {path}")
    native = bool(complete and first_native is not None and first_native > handoff)
    strict = bool(
        complete
        and validation.get("verified_placement")
        and not trial.get("handoff_state", {})
        .get("placement_validation", {})
        .get("verified_placement")
    )
    for field, computed in (
        ("native_success_after_handoff", native),
        ("verified_placement_after_handoff", strict),
    ):
        if complete and trial.get(field) is not computed:
            raise ValueError(
                f"Expected {field} consistent with recorded states: {path}"
            )
    changes: dict[str, Any] = {}
    if "root_pose" in before and "root_pose" in after:
        changes["base_translation_m"] = math.dist(
            before["root_pose"][:3], after["root_pose"][:3]
        )
    for side in ("left", "right"):
        a, b = (
            before.get("wrist_poses", {}).get(side),
            after.get("wrist_poses", {}).get(side),
        )
        if a and b:
            changes[f"{side}_wrist_delta_world_m"] = [b[i] - a[i] for i in range(3)]
    a, b = (
        before.get("rigid_states", {}).get("object"),
        after.get("rigid_states", {}).get("object"),
    )
    if a and b:
        changes["object_height_change_m"] = b[2] - a[2]
    a = before.get("joint_positions", {}).get("waist_yaw_joint")
    b = after.get("joint_positions", {}).get("waist_yaw_joint")
    if a is not None and b is not None:
        changes["waist_yaw_change_deg"] = math.degrees(b - a)
    images = {
        "before": restoration.get("images", {}),
        "after": result.get("images", {}),
    }
    if trial["status"] == "error":
        assessment = "execution_error; policy recovery not established"
    elif not complete:
        assessment = "pending; excluded from rates"
    elif native:
        assessment = "success: original policy reached native success after handoff; placement proxy is diagnostic"
    elif first_native is not None and handoff is not None and first_native <= handoff:
        assessment = "native success occurred before policy handoff; no new post-handoff success recorded"
    else:
        assessment = "policy did not recover; inspect actual intervention tracking and subsequent trajectory"
    return {
        "failure_id": trial["failure_id"],
        "is_repair_attempt": candidate.get("condition") != "direct_policy"
        and candidate["tool"] not in {"observe_current", "collect_policy", "groot_act"},
        "attempt": trial["attempt"],
        "status": trial["status"],
        "finished_at": trial.get("finished_at"),
        "context": {
            "phase": failure["phase"],
            "condition": candidate.get("condition", "unspecified"),
            "tool": candidate["tool"],
            "anchor_frame": trial["anchor_frame"],
            "anchor_features": failure["anchor_features"],
        },
        "candidate": {
            k: candidate[k]
            for k in (
                "reference_id",
                "correction_fraction",
                "arguments",
                "base_geometry_gap_m",
                "heading_gap_deg",
            )
        },
        "intended_effect_unverified": candidate["rationale"],
        "restore_valid": restore_valid,
        "observed_state_changes": changes,
        "intervention_target_reached": result.get("target_reached"),
        "wrist_position_error_m": result.get("achieved_position_error_m"),
        "execution_error": result.get("error") if trial["status"] == "error" else None,
        "fall": end.get("fall"),
        "policy_steps_after_handoff": steps,
        "native_success_after_handoff": native if trial["status"] in TERMINAL else None,
        "strict_proxy_success_after_handoff": strict
        if trial["status"] in TERMINAL
        else None,
        "terminal_failed_placement_checks": [
            k for k, v in validation.get("checks", {}).items() if v is False
        ],
        "visibility_effect": "unknown_requires_before_after_image_review",
        "effect_assessment": assessment,
        "evidence": {
            "trial_path": str(path),
            "images": images,
            "policy_inputs": _policy_input_pair(trial, result),
            "action_directory": result.get("action_directory"),
        },
    }


def _rates(rows: list[dict]) -> dict:
    ended = [r for r in rows if r["status"] in TERMINAL]
    n = len(ended)
    native = sum(r["native_success_after_handoff"] for r in ended)
    strict = sum(r["strict_proxy_success_after_handoff"] for r in ended)
    return {
        "ended_attempts": n,
        "pending_attempts": len(rows) - n,
        "complete_policy_continuations": sum(r["status"] == "complete" for r in ended),
        "execution_errors": sum(r["status"] == "error" for r in ended),
        "native_successes": native,
        "strict_proxy_successes": strict,
        "native_rate": native / n if n else None,
        "strict_proxy_rate": strict / n if n else None,
        "denominator": "all ended attempts including execution errors",
    }


def _context_key(row: dict) -> tuple:
    return (
        row["failure_id"],
        row["context"]["phase"],
        row["context"]["tool"],
        row["context"]["condition"],
    )


def review_intervention_attempt(
    experiment_dir: str, failure_id: int, attempt: int
) -> dict:
    """Review one saved attempt and its chronological context rates.

    Args:
        experiment_dir: Legacy frozen-plan directory or composite campaign with cohort.json.
        failure_id: Original rollout sample ID.
        attempt: One-based planned attempt number.

    Returns:
        Legacy measured effects and rates, or campaign outcomes and context counts.
    """
    root = Path(experiment_dir).expanduser().resolve()
    if (root / "cohort.json").is_file():
        from robots.g1_sim.campaign_experience import review_campaign_attempt

        return review_campaign_attempt(root, failure_id, attempt)
    rows = _load(experiment_dir)
    selected = next(
        (r for r in rows if (r["failure_id"], r["attempt"]) == (failure_id, attempt)),
        None,
    )
    if selected is None:
        raise ValueError(
            f"Expected recorded attempt {failure_id}/{attempt}; none found"
        )
    prior = [
        r
        for r in rows[: rows.index(selected)]
        if _context_key(r) == _context_key(selected)
    ]
    return {
        **selected,
        "repair_workflow": REPAIR_WORKFLOW,
        "repair_rates_before": _rates([r for r in prior if r["is_repair_attempt"]]),
        "repair_rates_after": _rates(
            [r for r in prior + [selected] if r["is_repair_attempt"]]
        ),
        "context_rates_before": _rates(prior),
        "context_rates_after": _rates(prior + [selected]),
        "limitations": LIMITATIONS,
    }


def find_intervention_experience(
    experiment_dir: str,
    failure_id: int = -1,
    phase: str = "",
    tool_name: str = "",
    top_k: int = 3,
    before_round: int = 0,
    source_sha256: str = "",
    anchor_frame: int = -1,
    historical: bool = False,
) -> dict:
    """Query recorded outcomes with bounded examples and full matching denominators.

    Args:
        experiment_dir: Legacy frozen-plan directory or composite campaign with cohort.json.
        failure_id: Exact original failure ID, or -1 for all failures.
        phase: Exact phase, or campaign objective such as first_grasp.
        tool_name: Exact intervention tool; campaigns match any executed component.
        top_k: Maximum examples in each outcome category, between 1 and 10.
        before_round: Required RSI cutoff; excludes this round and later rounds.
        source_sha256: Optional exact RSI source trajectory hash.
        anchor_frame: Optional exact RSI restore frame, or -1.
        historical: Label historical RSI evidence; does not override the cutoff.

    Returns:
        Legacy rates or campaign counts, bounded examples and evidence paths.
    """
    if not 1 <= top_k <= 10:
        raise ValueError(f"Expected top_k between 1 and 10; found {top_k}")
    root = Path(experiment_dir).expanduser().resolve()
    if (root / "rounds").is_dir() and (root / "anchors.json").is_file():
        from robots.g1_sim.rsi_experience import completed_experience

        return completed_experience(
            root,
            failure_id,
            phase,
            tool_name,
            top_k,
            before_round,
            source_sha256,
            anchor_frame,
            historical,
        )
    if (root / "cohort.json").is_file():
        from robots.g1_sim.campaign_experience import find_campaign_experience

        return find_campaign_experience(root, failure_id, phase, tool_name, top_k)
    rows = [
        r
        for r in _load(experiment_dir)
        if (failure_id == -1 or r["failure_id"] == failure_id)
        and (not phase or r["context"]["phase"] == phase)
        and (not tool_name or r["context"]["tool"] == tool_name)
    ]
    groups = defaultdict(list)
    for row in rows:
        groups[_context_key(row)].append(row)
    examples = {
        "strict_success": [],
        "native_only": [],
        "unsuccessful": [],
        "execution_error": [],
    }
    for row in rows:
        if row["status"] not in TERMINAL:
            continue
        category = (
            "execution_error"
            if row["status"] == "error"
            else "strict_success"
            if row["strict_proxy_success_after_handoff"]
            else "native_only"
            if row["native_success_after_handoff"]
            else "unsuccessful"
        )
        if len(examples[category]) < top_k:
            examples[category].append(row)
    return {
        "repair_workflow": REPAIR_WORKFLOW,
        "repair_rates": _rates([r for r in rows if r["is_repair_attempt"]]),
        "repair_success_examples": [
            r
            for r in rows
            if r["is_repair_attempt"] and r["native_success_after_handoff"]
        ][:top_k],
        "matching_rates": _rates(rows),
        "contexts": [
            {
                "failure_id": k[0],
                "phase": k[1],
                "tool": k[2],
                "condition": k[3],
                **_rates(v),
            }
            for k, v in groups.items()
        ],
        "examples": examples,
        "limitations": LIMITATIONS,
    }

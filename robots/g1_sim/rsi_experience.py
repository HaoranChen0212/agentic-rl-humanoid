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

"""Read committed RSI slots with source identity and strict round isolation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def completed_experience(
    root: Path,
    failure_id: int,
    phase: str,
    tool_name: str,
    top_k: int,
    before_round: int,
    source_sha256: str = "",
    anchor_frame: int = -1,
    historical: bool = False,
) -> dict:
    """Read only hash-sealed completed slots strictly before the requested round.

    historical labels provenance; it never overrides the cutoff. Exact-source
    queries can additionally pin the trajectory hash and restore frame.
    """
    if type(before_round) is not int or before_round < 1:
        raise ValueError(
            "RSI retrieval requires an explicit positive before_round cutoff"
        )
    cohort = {r["sample_id"]: r for r in _read(root / "cohort.json")["failures"]}
    anchors_doc = _read(root / "anchors.json")
    if anchors_doc["cohort_sha256"] != _hash(root / "cohort.json"):
        raise ValueError("RSI cohort hash does not match anchors")
    anchors = {r["sample_id"]: r for r in anchors_doc["anchors"]}
    rows = []
    for path in sorted(root.glob("rounds/r[0-9][0-9]/slots/*/completed.json")):
        round_no = int(path.parents[2].name[1:])
        sample = int(path.parent.name)
        if round_no >= before_round or (failure_id != -1 and sample != failure_id):
            continue
        done = _read(path)
        folder = path.parent
        for filename, key in (
            ("evidence.json", "evidence_sha256"),
            ("reserved.json", "reserved_sha256"),
            ("review/decision.json", "review_sha256"),
        ):
            if _hash(folder / filename) != done[key]:
                raise ValueError(f"RSI completed artifact changed: {folder / filename}")
        reserved = _read(folder / "reserved.json")
        plan = _read(folder / "plan.json")
        row, anchor = cohort[sample], anchors[sample]
        if (
            reserved["sample_id"] != sample
            or reserved["round"] != round_no
            or not done["consumed"]
            or not reserved["consumed"]
            or _hash(folder / "plan.json") != reserved["plan_sha256"]
            or plan["source"] != row["attempt"]
            or plan["trajectory_sha256"] != row["trajectory_sha256"]
            or any(
                plan[k] != anchor[k]
                for k in (
                    "sample_id",
                    "source",
                    "trajectory_sha256",
                    "restore_frame",
                    "fixed_initial_state",
                    "fixed_restore_state",
                    "scenario",
                    "source_metadata_sha256",
                )
            )
        ):
            raise ValueError("RSI reservation/source/anchor mismatch")
        if source_sha256 and row["trajectory_sha256"] != source_sha256:
            continue
        if anchor_frame != -1 and anchor["restore_frame"] != anchor_frame:
            continue
        evidence = _read(folder / "evidence.json")
        if (
            evidence["sample_id"] != sample
            or evidence["native_success"] is not done["native_success"]
        ):
            raise ValueError("RSI evidence identity or native outcome differs")
        commands = evidence.get("executed_actions", [])
        if phase and phase not in {plan.get("cause"), plan.get("objective")}:
            continue
        if tool_name and not any(
            c.get("action", c.get("tool")) == tool_name for c in commands
        ):
            continue
        rows.append(
            {
                "sample_id": sample,
                "round": round_no,
                "source": row["attempt"],
                "trajectory_sha256": row["trajectory_sha256"],
                "anchor_frame": anchor["restore_frame"],
                "historical": historical,
                "native_success": done["native_success"],
                "local_outcome": evidence.get("local_outcome"),
                "executed_actions": commands,
                "infrastructure_fault": evidence.get("infrastructure_fault"),
                "evidence_path": str(folder / "evidence.json"),
                "review_path": str(folder / "review/decision.json"),
                "completed_sha256": _hash(path),
            }
        )
    return {
        "layout": "rsi_completed_slots",
        "historical": historical,
        "before_round": before_round,
        "matched_completed": len(rows),
        "native_successes": sum(r["native_success"] is True for r in rows),
        "examples": {
            name: [r for r in rows if r["native_success"] is value][:top_k]
            for name, value in (
                ("success", True),
                ("failure", False),
                ("unknown", None),
            )
        },
        "limitations": [
            "Phase evidence is not a coordinate command or proof of safety.",
            "Uncommitted and same-round slots are excluded.",
        ],
    }

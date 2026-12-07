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

"""Cause-specific repair skills with evidence updates in native RPent memory."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from robots.g1_sim.skill_contracts import (
    behavior_contracts,
    content_revision,
    robot_code_revision,
)

CAUSE_SKILLS = {
    "grasp_misaligned": "g1-grasp-misaligned",
    "grasp_timing": "g1-grasp-timing",
    "target_out_of_reach": "g1-target-out-of-reach",
    "target_not_visible": "g1-target-not-visible",
    "transport_slip": "g1-transport-slip",
    "transport_collision": "g1-transport-collision",
    "premature_release": "g1-premature-release",
    "placement_misaligned": "g1-placement-misaligned",
}


def _document(path: Path) -> tuple[dict, str]:
    text = path.read_text()
    _, header, body = text.split("---", 2)
    return yaml.safe_load(header), body.strip()


def _artifact(path: Path) -> dict:
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _audit_observation(
    metadata: dict, method_revision: str, code_revision: str
) -> dict:
    record = metadata.get("observation_record")
    if record is None:
        return {"status": "legacy_unbound", "eligible": False}
    try:
        if record["schema"] != "g1_skill_observation_v1":
            raise ValueError("expected g1_skill_observation_v1")
        path = Path(record["archive"]["path"])
        if _artifact(path)["sha256"] != record["archive"]["sha256"]:
            raise ValueError("archive hash mismatch")
        archive = json.loads(path.read_text())
        selected = archive["repair_skill"]
        if archive["reviewed"] is not True or selected != record["selection"]:
            raise ValueError("review or selected contract mismatch")
        if selected["id"] != metadata["skill_id"]:
            raise ValueError("skill identity mismatch")
        if archive["local_outcome"] not in {"verified", "failed", "unverified"}:
            raise ValueError("expected a recorded local verdict")
        if (
            archive["native_success"] is not None
            and type(archive["native_success"]) is not bool
        ):
            raise ValueError("expected boolean or unknown native success")
        executed = any(
            c["result"].get("executed_steps", 0) > 0
            and c["action"] not in {"groot_act", "continue_after_success"}
            for c in archive["commands"]
        )
        matches = (
            selected.get("method_revision") == method_revision
            and selected.get("robot_code_revision") == code_revision
        )
        return {
            "status": "current_revision" if matches else "other_revision",
            "eligible": matches and executed and archive.get("restore_passed") is True,
            "archive_sha256": record["archive"]["sha256"],
            "anchor": f"{selected['trajectory_sha256']}:{selected['restore_frame']}",
            "local_outcome": archive["local_outcome"],
            "policy_handoff": archive.get("policy_handoff", False),
            "native_success": archive["native_success"],
            "execution_errors": len(archive.get("command_errors", [])),
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"status": "unverifiable", "eligible": False, "reason": str(exc)}


def _evidence_summary(updates: list[dict]) -> dict:
    records = {
        u["evidence_audit"]["archive_sha256"]: u["evidence_audit"]
        for u in updates
        if u["evidence_audit"]["eligible"]
    }
    values = list(records.values())
    return {
        "current_revision_attempts": len(values),
        "distinct_anchors": len({v["anchor"] for v in values}),
        "local_verified": sum(v["local_outcome"] == "verified" for v in values),
        "local_failed": sum(v["local_outcome"] == "failed" for v in values),
        "local_unverified": sum(v["local_outcome"] == "unverified" for v in values),
        "policy_handoffs": sum(v["policy_handoff"] is True for v in values),
        "native_successes": sum(v["native_success"] is True for v in values),
        "native_success_anchors": len(
            {v["anchor"] for v in values if v["native_success"] is True}
        ),
        "native_failures": sum(v["native_success"] is False for v in values),
        "native_unknown": sum(v["native_success"] is None for v in values),
        "attempts_with_errors": sum(v["execution_errors"] > 0 for v in values),
        "excluded_updates": sum(not u["evidence_audit"]["eligible"] for u in updates),
        "validation": "not_promoted",
        "interpretation": "Archive integrity and recorded outcomes only; no causal, runtime-asset or cross-scene validation. Local verdicts are planner reviews.",
    }


def load_repair_skill(
    cause: str, memory_dir: Path | None = None, inbox_dir: Path | None = None
) -> dict:
    """Load a category's base skill and latest observed cases, without execution.

    Published updates and this run's drafts remain labeled evidence, not changes
    to tool limits or task success. Their hashes identify the delivered revision.
    """
    from robots.g1_sim.repair_catalog import repair_catalog

    entry = repair_catalog(memory_dir, inbox_dir).get(cause)
    if entry is None:
        raise ValueError(f"Expected registered repair cause, found {cause!r}")
    if entry["origin"] == "builtin":
        path = Path(entry["definition"]["path"])
        metadata, body = _document(path)
        references = [
            {**_artifact(p), "content": p.read_text()}
            for p in sorted((path.parent / "references").glob("*.md"))
        ]
    else:
        metadata, body = entry["metadata"], entry["instructions"]
        references = []
    base = entry["definition"]
    behaviors = behavior_contracts(entry["stages"])
    method_revision = content_revision(
        [base["sha256"], *[r["sha256"] for r in references], behaviors]
    )
    code_revision = robot_code_revision()
    updates = {}
    locations = [(memory_dir / "global", "published")] if memory_dir else []
    if inbox_dir is not None:
        locations.append((inbox_dir, "current_run_draft"))
    for location, status in locations:
        for update in sorted(location.glob(f"g1-repair-{cause}-*.md")):
            meta, content = _document(update)
            if (
                meta.get("repair_cause") != cause
                or meta.get("skill_id") != metadata["name"]
            ):
                raise ValueError(f"Expected matching repair skill metadata: {update}")
            updates[meta["id"]] = {
                **_artifact(update),
                "id": meta["id"],
                "status": status,
                "reviewed_at": meta["reviewed_at"],
                "content": content,
                "evidence_audit": _audit_observation(
                    meta, method_revision, code_revision
                ),
            }
    ordered = sorted(updates.values(), key=lambda x: (x["reviewed_at"], x["id"]))
    recent = ordered[-5:]
    revision_parts = [base["sha256"], *[r["sha256"] for r in references]]
    revision_parts.extend(u["sha256"] for u in recent)
    return {
        "id": metadata["name"],
        "cause": cause,
        "base_version": metadata["metadata"]["version"],
        "validation": metadata["metadata"]["validation"],
        "description": metadata["description"],
        "base": base,
        "kind": "diagnostic_repair_method",
        "method_revision": method_revision,
        "robot_code_revision": code_revision,
        "behavior_contracts": behaviors,
        "evidence_summary": _evidence_summary(ordered),
        "revision": hashlib.sha256("\n".join(revision_parts).encode()).hexdigest(),
        "instructions": body,
        "references": references,
        "updates": recent,
        "older_updates": [
            {k: u[k] for k in ("id", "path", "sha256", "evidence_audit")}
            for u in ordered[:-5]
        ],
        "update_rule": "Observed cases and proposed next changes are separate; recheck applicability and contradictions. Runtime tool contracts take precedence.",
    }


def write_repair_skill_update(
    archive_path: Path, inbox_dir: Path, cell_tag: str
) -> Path:
    """Write one idempotent category update from a reviewed native Explore archive.

    The original attempt, its selected skill revision and native outcome remain
    immutable. Native memory merge publishes this draft after the run.
    """
    archive = json.loads(archive_path.read_text())
    if archive.get("reviewed") is not True:
        raise ValueError("Expected a reviewed Explore attempt")
    selection = archive["repair_skill"]
    cause = selection["cause"]
    expected_id = CAUSE_SKILLS.get(cause, "g1-" + cause.replace("_", "-"))
    if expected_id != selection["id"]:
        raise ValueError("Expected selected cause and skill to match")
    identity = hashlib.sha256(str(archive_path.resolve()).encode()).hexdigest()[:20]
    identifier = f"g1-repair-{cause}-{identity}"
    motion = [
        c for c in archive["commands"] if c["result"].get("executed_steps", 0) > 0
    ]
    intervention = [
        c for c in motion if c["action"] not in {"groot_act", "continue_after_success"}
    ]
    metadata = {
        "id": identifier,
        "scope": "global",
        "kind": "strategy",
        "title": f"{selection['id']} attempt {archive['attempt']}",
        "applies_when": f"Zero-HLM Task1 cause={cause}; inspect this case's scene and restore anchor",
        "confidence": "single-shot",
        "evidence": {"cells": [cell_tag], "attempts": 1},
        "skill_id": selection["id"],
        "repair_cause": cause,
        "artifact_type": "observation_with_proposal",
        "proposal_status": "proposed",
        "observation_record": {
            "schema": "g1_skill_observation_v1",
            "archive": _artifact(archive_path),
            "selection": selection,
        },
        "reviewed_at": datetime.fromtimestamp(
            archive_path.stat().st_mtime, timezone.utc
        ).isoformat(),
    }
    facts = {
        "archive": _artifact(archive_path),
        "selection": selection,
        "selection_history": archive.get("repair_skill_history", [selection]),
        "restore_passed": archive.get("restore_passed"),
        "grasp_verification": archive.get("grasp_verification"),
        "local_outcome": archive["local_outcome"],
        "policy_handoff": archive.get("policy_handoff", False),
        "native_success": archive["native_success"],
        "execution_errors": archive.get("command_errors", []),
        "intervention_actions": len(intervention),
        "intervention_steps": sum(c["result"]["executed_steps"] for c in intervention),
        "evidence_paths": archive["evidence_paths"],
    }
    # Full command payloads stay in the archive; the skill receives bounded facts.
    facts["execution_errors"] = [
        {"action": e["action"], "error": e["result"]["error"]}
        for e in facts["execution_errors"]
    ]
    if facts["grasp_verification"] is not None:
        facts["grasp_verification"] = {
            k: facts["grasp_verification"].get(k)
            for k in ("passed", "checks", "reasons", "frame")
        }
    body = (
        "# 本次观察（规划器复盘）\n\n"
        + archive["observation"]
        + "\n\n## 失败解释与适用限制\n\n"
        + archive["failure_reason"]
        + "\n\n## 下一次改进（待验证）\n\n"
        + archive["next_change"]
        + "\n\n## 技能方法完善（规划器建议，适用范围仍需验证）\n\n"
        + archive.get("skill_refinement", archive["next_change"])
        + "\n\n## 已记录事实\n\n```json\n"
        + json.dumps(facts, ensure_ascii=False, indent=2)
        + "\n```\n"
        + "\n同一恢复点的尝试不是跨场景成功率；后续改进建议尚未通过本次结果验证。\n"
    )
    text = (
        "---\n"
        + yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False)
        + "---\n"
        + body
    )
    destination = inbox_dir / f"{identifier}.md"
    inbox_dir.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_text() != text:
            raise ValueError(
                "Expected unchanged category update for this reviewed attempt"
            )
    else:
        destination.write_text(text)
    return destination

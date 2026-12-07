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

"""Discover and register Task1 repair skills through native memory proposals."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml


def repair_catalog(
    memory_dir: Path | None = None, inbox_dir: Path | None = None
) -> dict[str, dict]:
    """Read built-in categories and published or current-run skill definitions."""
    from robots.g1_sim.failure_attribution import TAXONOMY
    from robots.g1_sim.repair_methods import GRASP_METHODS, METHODS
    from robots.g1_sim.repair_skills import CAUSE_SKILLS, _artifact, _document

    catalog = {}
    for cause, identifier in CAUSE_SKILLS.items():
        path = Path(__file__).parent / "skills" / identifier / "SKILL.md"
        meta, _ = _document(path)
        catalog[cause] = {
            "id": identifier,
            "cause": cause,
            **TAXONOMY[cause],
            "description": meta["description"],
            "validation": meta["metadata"]["validation"],
            "stages": METHODS[cause],
            "objective": "first_grasp" if cause in GRASP_METHODS else "task",
            "origin": "builtin",
            "definition": _artifact(path),
        }
    locations = [(memory_dir / "global", "published")] if memory_dir else []
    if inbox_dir is not None:
        locations.append((inbox_dir, "current_run_draft"))
    for location, origin in locations:
        for path in sorted(location.glob("g1-skill-definition-*.md")):
            outer, document = _document(path)
            if outer.get("schema") != "g1_repair_skill_definition_v1":
                raise ValueError(f"Expected repair skill definition: {path}")
            _, header, body = document.split("---", 2)
            meta = yaml.safe_load(header)
            data = meta["metadata"]
            cause = data["cause"]
            digest = hashlib.sha256(document.encode()).hexdigest()
            if cause in catalog and catalog[cause].get("document_sha256") != digest:
                raise ValueError(f"Expected one definition per repair cause: {cause}")
            catalog[cause] = {
                "id": meta["name"],
                "cause": cause,
                **{
                    k: data[k]
                    for k in (
                        "label",
                        "phase",
                        "required",
                        "next_check",
                        "stages",
                        "objective",
                        "validation",
                    )
                },
                "description": meta["description"],
                "origin": origin,
                "definition": _artifact(path),
                "document_sha256": digest,
                "document": document,
                "metadata": meta,
                "instructions": body.strip(),
            }
    return catalog


def find_repair_skills(
    query: str = "", memory_dir: Path | None = None, inbox_dir: Path | None = None
) -> dict:
    """Return the full lightweight catalog; text matches only help order inspection."""
    entries = repair_catalog(memory_dir, inbox_dir)
    terms = query.casefold().split()
    rows = []
    for entry in entries.values():
        row = {
            k: entry[k]
            for k in (
                "id",
                "cause",
                "label",
                "phase",
                "description",
                "validation",
                "origin",
            )
        }
        text = " ".join(str(v) for v in row.values()).casefold()
        row["text_match"] = bool(terms) and any(term in text for term in terms)
        rows.append(row)
    rows.sort(key=lambda row: (not row["text_match"], row["cause"]))
    definitions = {
        cause: entry["definition"]["sha256"] for cause, entry in entries.items()
    }
    return {
        "schema": "g1_repair_skill_catalog_v1",
        "query": query,
        "skills": rows,
        "revision": hashlib.sha256(
            json.dumps(definitions, sort_keys=True).encode()
        ).hexdigest(),
        "match_rule": "Inspect applicability across the full catalog; no text match does not establish a new cause.",
    }


def create_repair_skill(
    *,
    cause: str,
    label: str,
    description: str,
    phase: str,
    required_evidence: str,
    next_check: str,
    instructions: str,
    stages: list[str],
    objective: str,
    distinction: str,
    attribution_path: str,
    evidence_paths: list[str],
    lookup: dict,
    memory_dir: Path,
    inbox_dir: Path,
    output_dir: Path,
    cell_tag: str,
) -> dict:
    """Register a proposed skill after catalog lookup, without robot execution.

    The standalone SKILL.md and native memory proposal contain the same document.
    Definitions never overwrite existing categories; reviews refine their evidence.
    """
    from robots.g1_sim.repair_methods import STAGES
    from robots.g1_sim.repair_skills import _artifact

    if not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", cause) or len(cause) > 48:
        raise ValueError(
            "Expected cause as lowercase snake_case, at most 48 characters"
        )
    catalog = find_repair_skills(memory_dir=memory_dir, inbox_dir=inbox_dir)
    if lookup.get("revision") != catalog["revision"]:
        raise ValueError(
            "Expected a fresh find_task1_repair_skills lookup before creation"
        )
    existing = next((s for s in catalog["skills"] if s["cause"] == cause), None)
    if existing:
        return {"status": "reuse_existing", "skill": existing, "executed": False}
    for value in (
        label,
        description,
        phase,
        required_evidence,
        next_check,
        instructions,
        distinction,
    ):
        if not value.strip():
            raise ValueError(
                "Expected nonempty skill instructions, applicability and distinction"
            )
    if objective not in {"task", "first_grasp"}:
        raise ValueError("Expected task or first_grasp repair objective")
    if (
        not stages
        or stages[0] != "inspect"
        or stages[-1] != "handoff"
        or any(s not in STAGES for s in stages)
    ):
        raise ValueError(f"Expected inspect-to-handoff stages from {sorted(STAGES)}")
    if objective == "first_grasp" and not {"align", "close", "lift"} <= set(stages):
        raise ValueError("Expected align, close and lift for a first_grasp skill")
    attribution_file = Path(attribution_path).resolve()
    attribution = json.loads(attribution_file.read_text())
    if (
        attribution.get("schema") != "task1_failure_attribution_v2"
        or attribution.get("native_outcome") != "failure"
    ):
        raise ValueError("Expected a saved native failure attribution")
    evidence = [Path(p).resolve() for p in evidence_paths]
    if not evidence or not all(p.is_file() for p in evidence):
        raise ValueError("Expected existing evidence for the proposed failure cause")
    identifier = "g1-" + cause.replace("_", "-")
    meta = {
        "name": identifier,
        "description": description,
        "metadata": {
            "version": "1.0",
            "cause": cause,
            "label": label,
            "phase": phase,
            "required": required_evidence,
            "next_check": next_check,
            "stages": stages,
            "objective": objective,
            "validation": "proposed",
            "distinction": distinction,
            "compared_causes": [s["cause"] for s in catalog["skills"]],
            "attribution": _artifact(attribution_file),
            "trajectory_sha256": attribution["trajectory_sha256"],
            "evidence": [_artifact(p) for p in evidence],
        },
    }
    document = (
        "---\n"
        + yaml.safe_dump(meta, allow_unicode=True, sort_keys=False)
        + "---\n"
        + instructions.strip()
        + "\n"
    )
    skill_path = output_dir / "repair-skills" / identifier / "SKILL.md"
    draft = inbox_dir / f"g1-skill-definition-{cause}.md"
    if skill_path.exists() or draft.exists():
        raise ValueError("Expected unused skill output and proposal paths")
    skill_path.parent.mkdir(parents=True, exist_ok=True)
    skill_path.write_text(document)
    outer = {
        "id": draft.stem,
        "schema": "g1_repair_skill_definition_v1",
        "scope": "global",
        "kind": "strategy",
        "title": label,
        "applies_when": description,
        "confidence": "single-shot",
        "evidence": {"cells": [cell_tag]},
    }
    inbox_dir.mkdir(parents=True, exist_ok=True)
    draft.write_text(
        "---\n"
        + yaml.safe_dump(outer, allow_unicode=True, sort_keys=False)
        + "---\n"
        + document
    )
    return {
        "status": "created",
        "cause": cause,
        "skill_id": identifier,
        "validation": "proposed",
        "skill_path": str(skill_path),
        "proposal_path": str(draft),
        "executed": False,
        "next_action": "Classify the trajectory with reviewed evidence for this cause, then plan_task1_repair; creation is not evidence of task success.",
    }

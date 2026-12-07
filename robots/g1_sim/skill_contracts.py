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

"""Behavior contracts independent of diagnostic causes and observed knowledge."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rpent.tools import Tool

BEHAVIORS = {
    "first_grasp": {
        "applies_when": "Object can be approached before the first closure at a validated restore.",
        "exclude_when": "Closure already failed, object irrecoverable, or grasp geometry unknown.",
        "stages": ["inspect", "align", "close", "lift"],
        "completion": "Passed verify_grasp with continuous lift/retention and visual evidence.",
    },
    "reveal_target": {
        "applies_when": "Target is absent from the actual policy input and a safe view change exists.",
        "exclude_when": "Pose is unknown or turning would collide, lose grasp or destabilize the body.",
        "stages": ["inspect", "reveal"],
        "completion": "Target visible in refreshed policy input; actual root/hand/object state checked.",
    },
    "carry_with_clearance": {
        "applies_when": "Object is retained and current hand/object bounds and observed obstacles justify a bounded segment.",
        "exclude_when": "Grasp lost, relevant obstacle geometry unavailable, or only wrist clearance was checked.",
        "stages": ["inspect", "clear", "carry"],
        "completion": "Object over destination with measured clearance, retained grasp and stable body.",
    },
    "place_and_release": {
        "applies_when": "Retained object is over a reachable placement region with known geometry.",
        "exclude_when": "Object dropped, placement pose unknown, or lowering path obstructed.",
        "stages": ["inspect", "lower", "release"],
        "completion": "Measured release and object response recorded; native outcome checked separately.",
    },
}


def content_revision(value: object) -> str:
    """Hash JSON contract content independently of serialization whitespace."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def robot_code_revision() -> str:
    """Identify robot sources, prompt guides and controller prior, excluding memories.

    External assets and runtime mode remain runtime evidence, not part of this hash.
    """
    root = Path(__file__).parent
    paths = [
        *sorted(root.glob("*.py")),
        *sorted(root.glob("guides/*.md")),
        root / "controller_response.json",
    ]
    return content_revision(
        {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        }
    )


def behavior_contracts(stages: list[str] | None = None) -> list[dict]:
    """Return planner procedures whose stages fit a repair, without executing them."""
    from robots.g1_sim.repair_methods import STAGES

    contracts = []
    for identifier, definition in BEHAVIORS.items():
        if stages is not None and not set(definition["stages"]).issubset(stages):
            continue
        procedure = [
            {
                "stage": stage,
                "tool_options": STAGES[stage][1],
                "check": STAGES[stage][2],
            }
            for stage in definition["stages"]
        ]
        contract = {
            "schema": "g1_behavior_contract_v1",
            "id": identifier,
            "version": "1.0",
            "kind": "planner_procedure",
            "validation": "proposed",
            "program_entrypoint": None,
            **definition,
            "parameters": {
                "wrist_goal": "Current-scene wrist_yaw_link xyz, world meters; quaternion wxyz.",
                "root_offset": "Meters relative to initial heading or world; specify frame explicitly.",
                "angles": "Joint targets in radians; *_deg tool arguments in degrees.",
                "duration": "Control steps at runtime-reported control_hz; use tool-specific limits.",
                "hand": "Opening 0 closed, 1 open; right hand binary.",
            },
            "preconditions": [
                "Validated restore and latest measured geometry, grasp and body state.",
                "Inspect registered tool schemas and runtime controller_mode/backend availability.",
                "Check live hand/object bounds, real obstacles and entry/compensation envelope for each segment; whole-sweep certification stays unknown.",
            ],
            "procedure": procedure,
            "on_unmet": "Pause, observe and revise within this attempt; failed first grasp ends it.",
            "returns": [
                "local_outcome",
                "policy_handoff",
                "native_success",
                "stop_reason",
            ],
            "dependencies": sorted({t for p in procedure for t in p["tool_options"]}),
            "execution": "Native RPent planner selects one action, inspects actual response, then continues.",
        }
        contract["revision"] = content_revision(contract)
        contracts.append(contract)
    return contracts


def tool_contracts(tools: tuple[Tool, ...], name: str = "") -> dict:
    """Inspect the current registration, so unavailable mode-specific tools stay absent."""
    entries = []
    for declared in sorted(tools, key=lambda item: item.name):
        contract = {
            "name": declared.name,
            "description": declared.description,
            "input_schema": declared.input_schema,
            "readonly": declared.readonly,
        }
        contract["revision"] = content_revision(contract)
        entries.append(contract)
    if name and name not in {item["name"] for item in entries}:
        raise ValueError(f"Expected a currently registered tool, found {name!r}")
    return {
        "schema": "g1_tool_contracts_v1",
        "revision": content_revision(entries),
        "robot_code_revision": robot_code_revision(),
        "tools": [e for e in entries if e["name"] == name]
        if name
        else [{k: e[k] for k in ("name", "readonly", "revision")} for e in entries],
        "rules": [
            "Use name to inspect full schema and documented units/limits before execution.",
            "Runtime validators enforce backend bounds beyond the argument JSON schema.",
            "readonly is a scheduling annotation; analysis can write reports or select a plan.",
            "Tool success means the call completed; inspect executed_steps, tracking and stop_reason.",
            "IK convergence does not establish collision-free motion, balance or actual arrival.",
            "Read controller mode, assets and control rate from get_robot_info when available.",
        ],
    }

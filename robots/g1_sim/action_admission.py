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

"""Audit commands that advance G1 physics before dispatch to the robot RPC."""

import json
from pathlib import Path
from uuid import uuid4

from rpent.session.request_audit import current_request_receipt
from rpent.session.request_context import current_mcp_call_id

# Scheduling readonly also describes image/file writes; it is not physics semantics.
PHYSICS_COMMANDS = frozenset(
    {
        "groot_act",
        "continue_after_success",
        "reset",
        "advance_restore",
        "prepare_restore",
        "start_rollout",
        "set_gripper",
        "execute_upper_body",
        "servo_wrist",
        "servo_wrist_path",
        "lift_wrist",
        "rotate_waist",
        "move_root",
        "move_eef_to",
        "reach_eef",
        "reach_root",
        "move_to",
        "rotate_wrist",
    }
)


def admit_action(directory: Path, trace_root: Path | None, method: str) -> dict:
    """Persist actual request admission, or a known-not-dispatched rejection."""
    directory.mkdir(parents=True, exist_ok=True)
    attempt_id = uuid4().hex
    mcp_id = current_mcp_call_id.get()
    try:
        if trace_root is None:
            raise ValueError("Missing current run trace root; action not admitted")
        receipt = current_request_receipt(
            trace_root, mcp_id, model="gpt-6-astra", effort="high"
        )
    except (ValueError, OSError, KeyError, TypeError) as exc:
        rejected = {
            "passed": False,
            "method": method,
            "mcp_call_id": mcp_id,
            "error": f"Action admission rejected before RPC: {exc}",
            "executed": False,
            "recoverable": False,
            "next_action": "halt",
            "dispatch_status": "known_not_dispatched",
            "execution_known": True,
            "executed_steps": 0,
            "infrastructure_fault": True,
        }
        (directory / f"{attempt_id}.rejected.json").write_text(
            json.dumps(rejected) + "\n"
        )
        return rejected
    receipt = {
        **receipt,
        "method": method,
        "dispatch_status": "admitted_not_yet_dispatched",
    }
    (directory / f"{attempt_id}.json").write_text(json.dumps(receipt) + "\n")
    return receipt

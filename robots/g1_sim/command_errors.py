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

"""Return acknowledged command failures without cancelling the planner loop."""

from __future__ import annotations

import json
from collections.abc import Callable

from robots.g1_sim.channel import write_json

_TRANSACTION_METHODS = {
    "reset",
    "prepare_restore",
    "advance_restore",
    "end_intervention",
    "finalize_recording",
    "begin_placement_validation",
}


def execute_command(
    session: object, methods: dict[str, Callable], request: dict
) -> dict:
    """Classify a command using its execution boundary and a fresh physical state.

    Only acknowledged failures outside physics/recording may be recovered. The
    channel still treats a missing response as an ambiguous execution and fails.
    """
    before = session.slot.steps
    session.command_phase = "preparing"
    session.command_action_directory = None
    method = request["method"]
    try:
        if method not in methods:
            raise ValueError("Unsupported interactive method")
        return methods[method](**request["kwargs"])
    except Exception as exc:
        state = None
        state_error = None
        try:
            state = session.state()
            json.dumps(state, allow_nan=False)
        except Exception as state_exc:
            state = None
            state_error = f"{type(state_exc).__name__}: {state_exc}"
        known = session.command_phase != "stepping"
        completed = session.slot.steps - before
        recoverable = (
            known
            and session.command_phase != "recording"
            and method not in _TRANSACTION_METHODS
            and not isinstance(exc, (OSError, MemoryError))
            and state is not None
            and state["phase"] in {"paused", "terminal"}
            and state["terminal_reason"] != "error"
        )
        adjust = (
            recoverable
            and completed == 0
            and isinstance(exc, (ValueError, TypeError))
            and state["phase"] == "paused"
            and not state["fall"]
        )
        result = {
            "schema": "g1_command_error_v1",
            "error": f"{type(exc).__name__}: {exc}",
            "recoverable": recoverable,
            "next_action": "adjust_current_attempt"
            if adjust
            else "review_then_reset"
            if recoverable
            else "halt",
            "command_phase": session.command_phase,
            "execution_known": known,
            "steps_before": before,
            "steps_after": session.slot.steps,
            "executed_steps": completed if known else None,
            "state": state,
            "state_error": state_error,
            "action_directory": session.command_action_directory,
        }
        if session.command_action_directory is not None:
            from pathlib import Path

            write_json(Path(session.command_action_directory) / "error.json", result)
        return result

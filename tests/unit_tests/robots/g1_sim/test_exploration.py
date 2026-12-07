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

"""Native exploration contracts, with only the simulator RPC replaced."""

from __future__ import annotations

import copy
import json
from argparse import ArgumentParser
from pathlib import Path

import pytest

from robots.g1_sim.exploration import G1ExploreToolkit
from robots.g1_sim.robot_spec import get_robot_spec
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.utils.logging import init_output_dir


class SimulatorRPC:
    def __init__(self):
        self.phase = "idle"
        self.success = None
        self.calls = []
        self.restore_ok = True
        self.controller_ok = True
        self.failure = None
        self.command_error = None

    def call(self, method, kwargs=None, timeout_s=None):
        kwargs = kwargs or {}
        self.calls.append((method, copy.deepcopy(kwargs)))
        if method == "start":
            self.phase = "paused"
        if method == "stop":
            self.phase = "stopped"
        if method in {"status", "start", "stop"}:
            return {"phase": self.phase, "native_success": self.success}
        action = kwargs["method"]
        if self.failure == action:
            raise TimeoutError("simulator connection lost")
        if self.command_error is not None and self.command_error[0] == action:
            return copy.deepcopy(self.command_error[1])
        if action == "advance_restore":
            self.success = None
            self.phase = "paused"
            return {
                "done": True,
                "current_frame": 428,
                "physical_state_matches": self.restore_ok,
                "source_sha256": "digest",
                "controller": {
                    "reconstructed_steps": 428,
                    "controller_targets_match": self.controller_ok,
                },
            }
        if action == "end_intervention":
            self.phase = "terminal"
            if self.success is None:
                self.success = False
        if action == "solve_ik":
            return {"success": False, "executed": False}
        return {"executed_steps": 20 if action == "move_eef_to" else 0}


def build(root, rpc, session="session_001", limit=2, total=4):
    init_output_dir(root)
    return G1ExploreToolkit(
        rpc=rpc,
        output_dir=root,
        state_output_dir=root / "sessions" / session,
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(
            root / "memory", memory_access="inbox_write", inbox_cell_tag="cell"
        ),
        recipe_tag="cell",
        recovery={
            "source": "source",
            "source_sha256": "digest",
            "frame": 428,
            "row": 73,
            "attempt_limit": total,
            "objective": "first_grasp",
        },
        attempts_per_session=limit,
    )


def review(toolkit, root, local="failed"):
    evidence = root / "evidence.json"
    evidence.write_text("{}")
    return toolkit.execute_tool(
        "review_attempt",
        {
            "observation": "Wrist moved but object stayed on table",
            "failure_reason": "alignment",
            "next_change": "Change approach orientation before descending",
            "local_outcome": local,
            "evidence_paths": [str(evidence)],
        },
    )


def test_review_required_and_composite_motion_stays_in_one_attempt(tmp_path):
    rpc = SimulatorRPC()
    tk = build(tmp_path, rpc)
    try:
        assert not tk.initial_result.is_error
        assert tk.execute_tool("groot_act", {}).is_error
        assert tk.execute_tool("reset", {}).is_error
        for _ in range(2):
            assert not tk.execute_tool(
                "move_eef_to", {"arm": "right", "xyz": [0.1, 0.2, 1.0]}
            ).is_error
        assert not tk.execute_tool("solve_ik", {"targets": {}}).is_error
        assert (
            len(json.loads((tmp_path / "exploration.json").read_text())["attempts"])
            == 1
        )
        assert tk.execute_tool("finish", {"summary": "done"}).is_error
        assert not review(tk, tmp_path).is_error
        assert tk.execute_tool(
            "move_eef_to", {"arm": "right", "xyz": [0.1, 0.2, 1.0]}
        ).is_error
        assert not tk.execute_tool("reset", {}).is_error
        assert not review(tk, tmp_path).is_error
        assert tk.execute_tool("reset", {}).is_error
        assert tk.execute_tool("finish", {"summary": "budget spent"}).data["_finish"]
        assert not tk.solved()
        archives = list((tmp_path / "attempts").glob("*_failed.json"))
        assert len(archives) == 2
        assert (
            "Change approach orientation"
            in (tmp_path / "memory/_internal/inbox/cell/wip/notes.md").read_text()
        )
    finally:
        tk.close()


@pytest.mark.parametrize("failure", ["restore", "controller", "command"])
def test_failure_consumes_one_slot_and_blocks_new_actions_and_sessions(
    tmp_path, failure
):
    rpc = SimulatorRPC()
    rpc.restore_ok = failure != "restore"
    rpc.controller_ok = failure != "controller"
    tk = build(tmp_path, rpc)
    try:
        if failure == "command":
            rpc.failure = "move_eef_to"
            assert tk.execute_tool(
                "move_eef_to", {"arm": "right", "xyz": [0.0, 0.0, 1.0]}
            ).is_error
        count = len(rpc.calls)
        assert tk.execute_tool("reset", {}).is_error
        assert not any(m == "command" for m, _ in rpc.calls[count:])
        ledger = json.loads((tmp_path / "exploration.json").read_text())
        assert len(ledger["attempts"]) == 1 and ledger["halted"]
        assert ledger["attempts"][0]["status"] == "error"
        assert tk.execute_tool("finish", {"summary": "halted"}).data["_finish"]
    finally:
        tk.close()
    with pytest.raises(ValueError, match="halted"):
        build(tmp_path, rpc, session="session_002")
    assert sum(method == "start" for method, _ in rpc.calls) == 1


def test_native_success_independent_of_local_verdict_and_recipe_scope(tmp_path):
    rpc = SimulatorRPC()
    tk = build(tmp_path, rpc)
    try:
        assert review(tk, tmp_path, local="verified").is_error
        assert not review(tk, tmp_path, local="failed").is_error
        assert not tk.solved()
        assert not tk.execute_tool("reset", {}).is_error
        assert not tk.execute_tool(
            "move_eef_to", {"arm": "right", "xyz": [0.0, 0.0, 1.0]}
        ).is_error
        rpc.success = True
        assert not review(tk, tmp_path, local="unverified").is_error
        assert tk.solved()
        assert tk.execute_tool("reset", {}).is_error
        path = tk.write_recipe("cell")
        recipe = [json.loads(line) for line in Path(path).read_text().splitlines()]
        assert recipe == [
            {
                "action": "move_eef_to",
                "arm": "right",
                "xyz": [0.0, 0.0, 1.0],
                "quat_wxyz": None,
                "steps": 120,
                "compensate_tracking": False,
                "reference_seed_path": "",
            }
        ]
        result = tk.memory.merge_memory(
            cell_tag="cell", run_state_dir=tmp_path, solved=True
        )
        assert result
        assert list((tmp_path / "memory/task-specific").glob("**/*recipe.jsonl"))
    finally:
        tk.close()


def test_native_session_handoff_continues_unique_budget(tmp_path):
    rpc = SimulatorRPC()
    first = build(tmp_path, rpc, limit=1, total=2)
    assert not review(first, tmp_path).is_error
    first.close()
    second = build(tmp_path, rpc, session="session_002", limit=1, total=2)
    assert second.initial_result.data["attempt"] == 2
    assert not review(second, tmp_path).is_error
    second.close()
    ledger = json.loads((tmp_path / "exploration.json").read_text())
    assert [a["attempt"] for a in ledger["attempts"]] == [1, 2]
    assert ledger["halted"] is None
    with pytest.raises(ValueError, match="budget"):
        build(tmp_path, rpc, session="session_003", limit=1, total=2)


def test_no_raw_reset_bypasses_and_interrupted_run_does_not_restart(tmp_path):
    rpc = SimulatorRPC()
    tk = build(tmp_path, rpc)
    names = {t.name for t in tk.list_tools()}
    assert {
        "reset",
        "review_attempt",
        "move_eef_to",
        "rotate_waist",
        "move_root",
        "groot_act",
    } <= names
    assert (
        not {
            "start_rollout",
            "stop_rollout",
            "restore_to_frame",
            "begin_placement_validation",
        }
        & names
    )
    tk.close()
    with pytest.raises(ValueError, match="halted"):
        build(tmp_path, rpc)


def test_cli_validation_rejects_unbounded_or_underfunded_exploration():
    spec = get_robot_spec()
    parser = ArgumentParser()
    spec.add_cli_args(parser, True)
    parser.add_argument("--explore", action="store_true")
    args = parser.parse_args(
        [
            "--explore",
            "--sim-interactive",
            "--sim-record-analysis",
            "--sim-recover-source",
            "source",
            "--sim-recover-frame",
            "428",
            "--sim-max-episodes",
            "6",
        ]
    )
    spec.validate_args(args)
    assert spec.supports_exploration
    args.sim_max_episodes = 5
    with pytest.raises(ValueError, match="bootstrap"):
        spec.validate_args(args)
    args.sim_max_episodes = 100
    args.explore_attempts_per_session = 0
    with pytest.raises(ValueError, match="positive"):
        spec.validate_args(args)


def test_exploration_prompt_renders_native_tools_and_memory_paths():
    spec = get_robot_spec()
    variables = {
        "task": "task1",
        "row": 73,
        "instruction": "Recover a first grasp",
        "mode": "explore",
        "memory_dir": "/memory/g1_sim",
        "memory_inbox": "/memory/g1_sim/_internal/inbox/cell",
        "output_dir": "/output",
        "recipe_tag": "cell",
        "recover_source": "/source",
        "recover_frame": 428,
        "explore_attempts_per_session": 2,
    }
    prompt = spec.prompts.render("system", variables=variables)
    assert "{{" not in prompt
    assert "review_attempt" in prompt and "reset()" in prompt
    assert "plan_grasp_approach" in prompt and "verify_grasp" in prompt
    assert "Stop the rollout before finish" not in prompt
    assert "/memory/g1_sim/_internal/inbox/cell/wip/notes.md" in prompt


def recoverable_error(steps: int = 0) -> dict:
    return {
        "schema": "g1_command_error_v1",
        "error": "ValueError: tracking stop",
        "recoverable": True,
        "execution_known": True,
        "executed_steps": steps,
        "next_action": "adjust_current_attempt" if steps == 0 else "review_then_reset",
    }


def test_agent_can_correct_rejected_command_without_spending_another_attempt(tmp_path):
    rpc = SimulatorRPC()
    tk = build(tmp_path, rpc)
    try:
        rpc.command_error = ("move_eef_to", recoverable_error())
        error = tk.execute_tool("move_eef_to", {"arm": "right", "xyz": [0.0, 0.0, 1.0]})
        assert error.is_error and error.data["next_action"] == "adjust_current_attempt"
        assert tk.ledger["halted"] is None and len(tk.ledger["attempts"]) == 1
        rpc.command_error = None
        assert not tk.execute_tool(
            "move_eef_to", {"arm": "right", "xyz": [0.1, 0.0, 1.0]}
        ).is_error
        assert not review(tk, tmp_path).is_error
        assert tk.current["status"] == "complete"
        assert len(tk.current["command_errors"]) == 1
        assert (
            "tracking stop" in (tmp_path / "attempts/attempt_001_failed.md").read_text()
        )
    finally:
        tk.close()


def test_partial_execution_requires_review_then_next_unique_attempt(tmp_path):
    rpc = SimulatorRPC()
    tk = build(tmp_path, rpc, limit=3, total=3)
    try:
        for number in (1, 2, 3):
            assert tk.current["attempt"] == number
            rpc.command_error = ("move_eef_to", recoverable_error(7))
            error = tk.execute_tool(
                "move_eef_to", {"arm": "right", "xyz": [0.0, 0.0, 1.0]}
            )
            assert error.is_error and error.data["executed_steps"] == 7
            assert error.data["next_action"] == "review_then_reset"
            assert tk.ledger["halted"] is None
            assert tk.execute_tool("reset", {}).is_error
            count = len(rpc.calls)
            assert tk.execute_tool(
                "set_gripper", {"arm": "right", "value": 0.0}
            ).is_error
            assert not any(method == "command" for method, _ in rpc.calls[count:])
            rpc.command_error = None
            assert not tk.execute_tool("observe_current", {}).is_error
            assert not review(tk, tmp_path).is_error
            assert tk.current["status"] == "error" and tk.current["reviewed"]
            if number < 3:
                assert not tk.execute_tool("reset", {}).is_error
        assert tk.execute_tool("reset", {}).is_error
        assert tk.execute_tool("finish", {"summary": "three reviewed failures"}).data[
            "_finish"
        ]
        assert [a["attempt"] for a in tk.ledger["attempts"]] == [1, 2, 3]
        assert sum(m == "start" for m, _ in rpc.calls) == 1
        assert (
            sum(
                m == "command" and k["method"] == "prepare_restore"
                for m, k in rpc.calls
            )
            == 3
        )
        archive = json.loads(
            (tmp_path / "attempts/attempt_001_failed.json").read_text()
        )
        assert archive["commands"][0]["result"]["error"]
    finally:
        tk.close()


@pytest.mark.parametrize(
    "payload",
    [
        {"error": "legacy unclassified failure"},
        {
            "schema": "g1_command_error_v1",
            "error": "physics step failed",
            "recoverable": False,
            "next_action": "halt",
            "executed_steps": None,
        },
    ],
)
def test_unclassified_or_uncertain_response_halts_and_is_archived(tmp_path, payload):
    rpc = SimulatorRPC()
    tk = build(tmp_path, rpc)
    try:
        rpc.command_error = ("move_eef_to", payload)
        error = tk.execute_tool("move_eef_to", {"arm": "right", "xyz": [0.0, 0.0, 1.0]})
        assert error.is_error and error.data["next_action"] == "halt"
        assert tk.ledger["halted"]
        assert tk.execute_tool("reset", {}).is_error
        assert not review(tk, tmp_path).is_error
        assert tk.current["status"] == "error"
    finally:
        tk.close()


def test_restore_error_result_preserves_original_reason(tmp_path):
    rpc = SimulatorRPC()
    rpc.command_error = ("advance_restore", recoverable_error())
    tk = build(tmp_path, rpc)
    try:
        assert tk.initial_result.is_error
        assert "tracking stop" in tk.ledger["halted"]
        assert tk.execute_tool("reset", {}).is_error
        assert len(tk.ledger["attempts"]) == 1
    finally:
        tk.close()


def test_optional_success_followup_blocks_review_and_finalize(tmp_path):
    rpc = SimulatorRPC()
    tk = build(tmp_path, rpc)
    tk.recovery["post_success_steps"] = 200
    try:
        rpc.success = True
        assert review(tk, tmp_path, local="unverified").is_error
        assert tk.execute_tool("end_intervention", {"reason": "done"}).is_error
        assert not tk.current.get("reviewed")
        original = rpc.call

        def with_followup(method, **kwargs):
            result = original(method, **kwargs)
            if method == "status":
                result["simulation"] = {
                    "post_success": {
                        "stop_reason": "completed",
                        "executed_steps": 200,
                    }
                }
            return result

        rpc.call = with_followup
        assert not review(tk, tmp_path, local="unverified").is_error
        assert tk.current["native_success"] is True
    finally:
        tk.close()


def test_optimize_success_uses_remaining_budget_without_early_finish(tmp_path):
    rpc = SimulatorRPC()
    tk = build(tmp_path, rpc, limit=2, total=2)
    tk.recovery["optimize_success"] = True
    try:
        rpc.success = True
        assert not review(tk, tmp_path, local="unverified").is_error
        assert tk.execute_tool("finish", {"summary": "early"}).is_error
        assert not tk.execute_tool("reset", {}).is_error
        assert tk.current["attempt"] == 2
        assert not review(tk, tmp_path).is_error
        assert tk.execute_tool("reset", {}).is_error
        assert not tk.execute_tool("finish", {"summary": "two reviewed"}).is_error
        assert len(tk.ledger["attempts"]) == 2
        assert tk.solved()  # The earlier reviewed success survives later failure.
    finally:
        tk.close()


def test_task_retry_cannot_use_vla_to_hide_failed_intervention(tmp_path, monkeypatch):
    rpc = SimulatorRPC()
    kit = build(tmp_path, rpc)
    kit.recovery["objective"] = "task"
    kit.current["grasp_verification"] = {"passed": False}
    monkeypatch.setenv("RPENT_REQUIRE_RECOVERY_PHASE_VERIFICATION", "1")
    before = len(rpc.calls)
    with pytest.raises(ValueError, match="retained-grasp phase"):
        kit._command("groot_act", chunks=1)
    assert len(rpc.calls) == before


def test_missing_request_halts_before_motion_and_keeps_native_unknown(
    tmp_path, monkeypatch
):
    import asyncio

    from mcp.shared.memory import create_connected_server_and_client_session

    from rpent.planner.utils.http_mcp_server import build_mcp_server

    monkeypatch.setenv("RPENT_REQUIRE_ACTION_REQUEST_AUDIT", "1")
    rpc = SimulatorRPC()
    tk = build(tmp_path, rpc)
    assert (
        not tk.initial_result.is_error
    )  # Reserved startup restore precedes inference.
    initial = len(rpc.calls)

    async def scenario():
        async with create_connected_server_and_client_session(
            build_mcp_server(tk)
        ) as session:
            result = await session.call_tool(
                "move_eef_to", {"arm": "right", "xyz": [0.1, 0.2, 1.0]}
            )
            assert result.isError
            data = json.loads(result.content[0].text)
            assert data["execution_known"] is True and data["executed_steps"] == 0
            assert data["next_action"] == "halt"
            assert not review(tk, tmp_path, local="unverified").is_error
            assert (await session.call_tool("reset", {})).isError

    try:
        asyncio.run(scenario())
        assert not any(route == "command" for route, _ in rpc.calls[initial:])
        ledger = json.loads((tmp_path / "exploration.json").read_text())
        assert len(ledger["attempts"]) == 1
        assert ledger["attempts"][0]["native_success"] is None
        assert ledger["halted"]
        assert list(tk.analysis_output.glob("pre-action-audit/*.rejected.json"))
    finally:
        tk.close()

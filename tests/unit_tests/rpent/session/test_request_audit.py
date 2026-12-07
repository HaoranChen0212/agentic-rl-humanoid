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

"""Action entry checks bind actual metadata to the current MCP request."""

import json
import struct
import subprocess

import pytest

from rpent.session.request_audit import current_request_receipt


def trace(tmp_path, *, model="gpt-6-astra", current=True, payload=True):
    events = []

    def event(kind, **data):
        events.append(
            {
                "schema_version": 3,
                "seq": len(events),
                "rollout_id": "run",
                "thread_id": "thread",
                "codex_turn_id": "turn",
                "payload": {"type": kind, **data},
            }
        )

    event(
        "inference_started",
        inference_call_id="old-fault",
        request_payload={"shard": 99, "raw_payload_id": "missing"},
    )
    if current:
        event(
            "inference_started",
            inference_call_id="current",
            request_payload={"shard": 0, "raw_payload_id": "request"},
        )
    event(
        "tool_call_started",
        tool_call_id="model-call",
        model_visible_call_id="model-call",
        requester={"type": "model"},
    )
    event(
        "code_cell_started", runtime_cell_id="cell", model_visible_call_id="model-call"
    )
    event(
        "tool_call_started",
        tool_call_id="execution",
        requester={"type": "code_cell", "runtime_cell_id": "cell"},
    )
    event(
        "mcp_tool_call_correlation_assigned",
        tool_call_id="execution",
        mcp_call_id="current-mcp",
    )
    (tmp_path / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    if payload:
        body = json.dumps(
            {"model": model, "reasoning": {"effort": "high"}, "input": "never exported"}
        ).encode()
        record = struct.pack("<HQ", 7, len(body)) + b"request" + body
        directory = tmp_path / "payloads"
        directory.mkdir(parents=True)
        compressed = subprocess.run(
            ["zstd", "-q", "-c"], input=record, capture_output=True, check=True
        ).stdout
        (directory / "000000.zst").write_bytes(compressed)


def test_current_request_passes_before_final_audit_despite_historical_fault(tmp_path):
    trace(tmp_path)
    receipt = current_request_receipt(
        tmp_path, "current-mcp", model="gpt-6-astra", effort="high"
    )
    assert receipt["passed"] and receipt["inference_id"] == "current"
    assert receipt["whole_run_audit"] == "pending"
    assert "never exported" not in json.dumps(receipt)
    assert not (tmp_path / "model-audit.json").exists()


@pytest.mark.parametrize(
    "changes", [{"current": False}, {"payload": False}, {"model": "wrong"}]
)
def test_missing_or_mismatched_current_request_blocks(tmp_path, changes):
    trace(tmp_path, **changes)
    with pytest.raises(ValueError):
        current_request_receipt(
            tmp_path, "current-mcp", model="gpt-6-astra", effort="high"
        )


def test_unrelated_mcp_identity_cannot_borrow_passed_request(tmp_path):
    trace(tmp_path)
    with pytest.raises(ValueError, match="binding"):
        current_request_receipt(
            tmp_path, "other-mcp", model="gpt-6-astra", effort="high"
        )


@pytest.mark.parametrize("captured", [False, True])
def test_action_entry_persists_current_receipt_before_rpc(
    tmp_path, monkeypatch, captured
):
    import asyncio

    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    from robots.g1_sim.toolkit import G1SimToolkit
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.memory import MemoryManager
    from rpent.planner.utils.http_mcp_server import HttpMcpServer
    from rpent.session import Payload
    from rpent.utils.logging import init_output_dir

    audit_dir = tmp_path / "run/analysis/pre-action-audit"

    class RPC:
        commands = []

        def call(self, route, kwargs=None, timeout_s=None):
            if route in {"status", "stop"}:
                return {"phase": "paused", "native_success": None}
            method = kwargs["method"]
            if method == "move_eef_to":
                receipts = [json.loads(p.read_text()) for p in audit_dir.glob("*.json")]
                assert any(
                    r["passed"] and r["mcp_call_id"] == "current-mcp" for r in receipts
                )
            self.commands.append(method)
            return {"executed_steps": 40 if method == "move_eef_to" else 0}

    init_output_dir(tmp_path / "run")
    rpc = RPC()
    kit = G1SimToolkit(
        rpc=rpc,
        output_dir=tmp_path / "run",
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        interactive=True,
    )
    if captured:
        kit.state.start_task(instruction="test", config=Payload("test", {}))
    directory = (
        kit.state.trajectory_dir / "codex" if captured else tmp_path / "live-traces"
    )
    directory.mkdir(parents=True)
    trace(directory)
    monkeypatch.setenv("CODEX_ROLLOUT_TRACE_ROOT", str(directory))
    monkeypatch.setenv("RPENT_REQUIRE_ACTION_REQUEST_AUDIT", "1")
    server = HttpMcpServer(kit)

    async def scenario(url):
        async with httpx.AsyncClient(trust_env=False) as client:
            async with streamable_http_client(url, http_client=client) as (
                read,
                write,
                _,
            ):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    observation = await session.call_tool("observe_current", {})
                    assert not observation.isError
                    assert rpc.commands == ["observe_current"]
                    assert not audit_dir.exists()
                    args = {"arm": "right", "xyz": [0.1, 0.2, 1.0]}
                    ok = await session.call_tool(
                        "move_eef_to",
                        args,
                        meta={"codex_bridge_mcp_call_id": "current-mcp"},
                    )
                    assert not ok.isError
                    for meta in ({"codex_bridge_mcp_call_id": "wrong"}, None):
                        rejected = await session.call_tool(
                            "move_eef_to", args, meta=meta
                        )
                        assert rejected.isError
                        result = json.loads(rejected.content[0].text)
                        assert result["dispatch_status"] == "known_not_dispatched"
                        assert result["execution_known"] is True
                        assert result["executed_steps"] == 0
                    assert rpc.commands == ["observe_current", "move_eef_to"]

    try:
        asyncio.run(scenario(server.start()))
        rejected = [
            json.loads(p.read_text()) for p in audit_dir.glob("*.rejected.json")
        ]
        assert len(rejected) == 2
        assert {r["mcp_call_id"] for r in rejected} == {None, "wrong"}
    finally:
        kit.close()
        server.stop()

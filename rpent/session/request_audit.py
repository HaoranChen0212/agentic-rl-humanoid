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

"""Check the actual request configuration bound to an admitted Codex MCP call."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
from pathlib import Path


def request_configuration(trace: Path, reference: dict) -> dict:
    """Read only scalar configuration from one complete schema-3 request record.

    An active zstd shard may have an incomplete trailing frame. Only a completely
    framed requested record is accepted; partial records never become receipts.
    """
    shard = reference["shard"]
    identity = reference["raw_payload_id"]
    if type(shard) is not int or shard < 0 or not isinstance(identity, str):
        raise ValueError("Expected a valid request payload reference")
    result = subprocess.run(
        ["zstd", "-q", "-d", "-c", str(trace.parent / "payloads" / f"{shard:06d}.zst")],
        capture_output=True,
        check=False,
    )
    raw, pos = result.stdout, 0
    while pos + 10 <= len(raw):
        length, size = struct.unpack_from("<HQ", raw, pos)
        pos += 10
        if length < 1 or pos + length + size > len(raw):
            break
        record_id = raw[pos : pos + length].decode()
        pos += length
        body = raw[pos : pos + size]
        pos += size
        if record_id != identity:
            continue
        value = json.loads(body)
        if isinstance(value, list):
            value = json.loads("null".join(value))
        return {
            "model": value.get("model"),
            "effort": (value.get("reasoning") or {}).get("effort"),
            "service_tier": value.get("service_tier", "omitted"),
            "request_payload_sha256": hashlib.sha256(body).hexdigest(),
        }
    raise ValueError(
        "Current request payload missing or incomplete; action not admitted"
    )


def current_request_receipt(
    trace_root: Path,
    mcp_call_id: str | None,
    *,
    model: str,
    effort: str,
    service_tiers: tuple[str, ...] = ("default", "omitted"),
) -> dict:
    """Resolve current MCP correlation to its issuing inference and check metadata.

    Historical inferences are not prerequisites. This receipt covers this action's
    request only; a separate final audit must still examine the entire run.
    """
    if not mcp_call_id:
        raise ValueError("Missing current MCP call identity; action not admitted")
    candidates = []
    for trace in trace_root.rglob("trace.jsonl"):
        events = []
        for line in trace.read_text().splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("schema_version") == 3:
                events.append(event)
        correlations = [
            e["payload"]["tool_call_id"]
            for e in events
            if e["payload"]["type"] == "mcp_tool_call_correlation_assigned"
            and e["payload"].get("mcp_call_id") == mcp_call_id
        ]
        for tool_id in correlations:
            starts = [
                e
                for e in events
                if e["payload"]["type"] == "tool_call_started"
                and e["payload"]["tool_call_id"] == tool_id
            ]
            if len(starts) != 1:
                raise ValueError("Missing or ambiguous current tool start")
            start = starts[0]
            requester = start["payload"]["requester"]
            if requester["type"] == "code_cell":
                parents = [
                    e
                    for e in events
                    if e["payload"]["type"] == "code_cell_started"
                    and e["thread_id"] == start["thread_id"]
                    and e["payload"]["runtime_cell_id"] == requester["runtime_cell_id"]
                ]
                if len(parents) != 1:
                    raise ValueError("Missing or ambiguous parent code cell")
                call_id = parents[0]["payload"]["model_visible_call_id"]
                starts = [
                    e
                    for e in events
                    if e["payload"]["type"] == "tool_call_started"
                    and e["thread_id"] == start["thread_id"]
                    and e["payload"].get("model_visible_call_id") == call_id
                    and e["payload"]["requester"]["type"] == "model"
                ]
                if len(starts) != 1:
                    raise ValueError("Missing or ambiguous issuing model call")
                start = starts[0]
            elif requester["type"] != "model":
                raise ValueError("Unsupported current tool requester")
            prior = [
                e
                for e in events
                if e["payload"]["type"] == "inference_started"
                and e["thread_id"] == start["thread_id"]
                and e["codex_turn_id"] == start["codex_turn_id"]
                and e["seq"] < start["seq"]
            ]
            if not prior:
                raise ValueError("Missing current issuing inference")
            inference = max(prior, key=lambda e: e["seq"])
            metadata = request_configuration(
                trace, inference["payload"]["request_payload"]
            )
            candidates.append(
                {
                    **metadata,
                    "trace": str(trace),
                    "rollout_id": inference["rollout_id"],
                    "thread_id": inference["thread_id"],
                    "inference_id": inference["payload"]["inference_call_id"],
                    "mcp_call_id": mcp_call_id,
                    "tool_call_id": tool_id,
                }
            )
    if len(candidates) != 1:
        raise ValueError(
            "Expected exactly one current request binding; missing or ambiguous"
        )
    receipt = candidates[0]
    if (
        receipt["model"] != model
        or receipt["effort"] != effort
        or receipt["service_tier"] not in service_tiers
    ):
        raise ValueError(
            "Current request configuration does not match required model/effort/tier"
        )
    return {
        **receipt,
        "passed": True,
        "scope": "current_action_request",
        "whole_run_audit": "pending",
        "hidden_reasoning_exported": False,
    }

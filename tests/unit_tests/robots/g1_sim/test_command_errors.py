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

"""Failure classification at the serialized simulator command boundary."""

from types import SimpleNamespace

import pytest

from robots.g1_sim.command_errors import execute_command


@pytest.mark.parametrize(
    "phase,method,error,state,expected",
    [
        (
            "preparing",
            "move_eef_to",
            ValueError("IK"),
            {"phase": "paused", "terminal_reason": None, "fall": False},
            "adjust_current_attempt",
        ),
        (
            "preparing",
            "move_eef_to",
            RuntimeError("solver process exit"),
            {"phase": "paused", "terminal_reason": None, "fall": False},
            "review_then_reset",
        ),
        (
            "recording",
            "move_eef_to",
            ValueError("bad trace"),
            {"phase": "paused", "terminal_reason": None, "fall": False},
            "halt",
        ),
        (
            "preparing",
            "prepare_restore",
            ValueError("mismatch"),
            {"phase": "paused", "terminal_reason": None, "fall": False},
            "halt",
        ),
        (
            "preparing",
            "move_eef_to",
            ValueError("bad state"),
            {
                "phase": "paused",
                "terminal_reason": None,
                "fall": False,
                "q": float("nan"),
            },
            "halt",
        ),
        (
            "preparing",
            "move_eef_to",
            OSError("disk full"),
            {"phase": "paused", "terminal_reason": None, "fall": False},
            "halt",
        ),
        (
            "preparing",
            "move_eef_to",
            ValueError("IK"),
            {"phase": "terminal", "terminal_reason": "fall", "fall": True},
            "review_then_reset",
        ),
    ],
)
def test_recovery_requires_known_valid_state_outside_critical_boundaries(
    phase, method, error, state, expected
):
    session = SimpleNamespace(slot=SimpleNamespace(steps=428), state=lambda: state)

    def fail():
        session.command_phase = phase
        raise error

    result = execute_command(session, {method: fail}, {"method": method, "kwargs": {}})
    assert result["next_action"] == expected
    assert result["recoverable"] == (expected != "halt")


def test_acknowledged_error_keeps_serial_channel_usable(tmp_path):
    import json
    import threading
    import time

    from robots.g1_sim.channel import CommandChannel, write_json

    session = SimpleNamespace(
        slot=SimpleNamespace(steps=428),
        state=lambda: {"phase": "paused", "terminal_reason": None, "fall": False},
    )

    def reject():
        raise ValueError("Target outside joint limits")

    methods = {"reject": reject, "next": lambda: {"continued": True}}
    channel = CommandChannel(tmp_path)
    cancelled = threading.Event()
    errors = []

    def worker():
        try:
            for _ in range(2):
                path = tmp_path / "request.json"
                deadline = time.monotonic() + 5
                while not path.exists():
                    if time.monotonic() > deadline:
                        raise TimeoutError("Expected next command")
                    time.sleep(0.005)
                request = json.loads(path.read_text())
                path.unlink()
                result = execute_command(session, methods, request)
                write_json(
                    tmp_path / (request["id"] + ".response.json"), {"result": result}
                )
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        error = channel.call("reject", {}, cancelled, timeout_s=5)
        assert error["next_action"] == "adjust_current_attempt"
        assert not channel.failed and not cancelled.is_set()
        assert channel.call("next", {}, cancelled, timeout_s=5) == {"continued": True}
    finally:
        thread.join(timeout=6)
    assert not errors and not thread.is_alive()

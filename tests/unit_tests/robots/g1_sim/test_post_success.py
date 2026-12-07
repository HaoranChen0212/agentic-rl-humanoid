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

"""Bounds, terminal precedence and success latching for native follow-up."""

from types import SimpleNamespace

import pytest

from robots.g1_sim.interactive_worker import InteractiveSession
from robots.g1_sim.post_success import PostSuccess


def test_repeated_success_does_not_extend_budget():
    follow = PostSuccess(1262)
    for frame in range(1263, 1462):
        assert follow.update(frame, "success", False, 3000) is None
    assert follow.update(1462, None, False, 3000) == "post_success_complete"
    assert follow.report()["completed"] is True
    assert follow.first_native_step == 1262
    assert follow.executed_steps == 200
    assert follow.last_native_success is False


@pytest.mark.parametrize(
    "reason,fallen,expected",
    [
        ("success", True, "fall"),
        ("error", False, "error"),
        ("horizon", False, "horizon"),
    ],
)
def test_early_stop_is_independent_of_first_success(reason, fallen, expected):
    follow = PostSuccess(1262)
    assert follow.update(1300, reason, fallen, 3000) == expected
    assert follow.executed_steps == 38
    assert not follow.report()["completed"]


class Slot(SimpleNamespace):
    @property
    def active(self):
        return self.terminal_reason is None


def fake_session(tmp_path, stop_at=None, fail=False):
    sim = InteractiveSession.__new__(InteractiveSession)
    sim.paired_sft = None
    sim.paired_sft_dir = ""
    sim.sft_template = ""
    sim.controller_mode = "legacy"
    sim.reference_codec = None
    sim.reference_handoff = None
    sim.reference_continuation = None
    sim.post_success = sim.placement_validation = None
    sim.record_analysis = True
    sim.slot = Slot(
        steps=1262, query_count=0, terminal_reason="success", fall=False, video=object()
    )
    sim.args = SimpleNamespace(max_control_steps=3000)
    sim.run_dir = tmp_path
    sim.observe_current = lambda: {
        "state": {"native_success": sim.post_success is not None},
        "images": {},
    }
    sim.calls = []

    def advance(steps):
        sim.calls.append(steps)
        start = sim.slot.steps
        for _ in range(steps):
            if fail and sim.slot.steps == 1299:
                raise RuntimeError("execution failed")
            sim.slot.steps += 1
            sim.slot.query_count += 1
            sim.slot.terminal_reason = sim.post_success.update(
                sim.slot.steps, "success", sim.slot.steps == stop_at, 3000
            )
            if not sim.slot.active:
                break
        return {
            "executed_steps": sim.slot.steps - start,
            "action_directory": str(tmp_path / str(start)),
        }

    sim._advance = advance
    return sim


def test_followup_batches_exactly_200_and_cannot_repeat(tmp_path):
    sim = fake_session(tmp_path)
    result = sim.continue_after_success()
    assert sim.calls == [160, 40]
    assert result["executed_steps"] == result["vla_queries"] == 200
    assert result["state"]["native_success"]
    assert result["post_success"]["first_native_step"] == 1262
    with pytest.raises(ValueError, match="consumed"):
        sim.continue_after_success()
    assert sim.slot.steps == 1462


def test_followup_stops_on_fall_and_preserves_success(tmp_path):
    sim = fake_session(tmp_path, stop_at=1300)
    result = sim.continue_after_success()
    assert result["executed_steps"] == 38
    assert result["post_success"]["stop_reason"] == "fall"
    assert result["state"]["native_success"]


def test_followup_error_consumes_request(tmp_path):
    sim = fake_session(tmp_path, fail=True)
    with pytest.raises(RuntimeError):
        sim.continue_after_success()
    assert sim.post_success.report()["stop_reason"] == "error"
    assert sim.post_success.executed_steps == 37
    with pytest.raises(ValueError, match="consumed"):
        sim.continue_after_success()


def test_followup_requires_native_success(tmp_path):
    sim = fake_session(tmp_path)
    sim.slot.terminal_reason = None
    with pytest.raises(ValueError, match="Expected native"):
        sim.continue_after_success()
    assert not sim.calls

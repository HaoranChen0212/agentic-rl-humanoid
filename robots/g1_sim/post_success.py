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

"""Count bounded native-policy steps after a latched task success."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class PostSuccess:
    """Preserve first success while tracking subsequent execution separately."""

    first_native_step: int
    requested_steps: int = 200
    executed_steps: int = 0
    stop_reason: str | None = None
    last_native_success: bool = True

    def update(
        self, frame: int, reason: str | None, fallen: bool, horizon: int
    ) -> str | None:
        """Count actual frames without extending the budget on repeated success."""
        self.executed_steps = frame - self.first_native_step
        self.last_native_success = reason == "success"
        if fallen or reason == "fall":
            self.stop_reason = "fall"
        elif reason == "error":
            self.stop_reason = "error"
        elif self.executed_steps >= self.requested_steps:
            self.stop_reason = "completed"
        elif frame >= horizon or reason == "horizon":
            self.stop_reason = "horizon"
        return (
            "post_success_complete"
            if self.stop_reason == "completed"
            else self.stop_reason
        )

    def report(self) -> dict:
        """Return the original success and the independent continuation outcome."""
        return {**asdict(self), "completed": self.stop_reason == "completed"}

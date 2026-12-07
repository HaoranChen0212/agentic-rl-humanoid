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

"""Atomic local command files between the CPU bridge and Isaac main thread."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any


def write_json(path: Path, value: Any) -> None:
    """Publish one complete JSON document with an atomic rename."""
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False) + "\n")
    temporary.replace(path)


class CommandChannel:
    """Serialize commands and abandon the session after an ambiguous timeout."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.failed = False

    def call(
        self,
        method: str,
        kwargs: dict,
        cancelled: threading.Event,
        timeout_s: float = 180,
    ) -> dict:
        """Wait for one response, checking cancellation without retrying actions."""
        with self.lock:
            if self.failed:
                raise RuntimeError(
                    "Session channel failed; stop and start a new session"
                )
            request_id = uuid.uuid4().hex
            response = self.directory / (request_id + ".response.json")
            write_json(
                self.directory / "request.json",
                {"id": request_id, "method": method, "kwargs": kwargs},
            )
            deadline = time.monotonic() + timeout_s
            while not response.exists():
                if cancelled.wait(0.05) or time.monotonic() >= deadline:
                    self.failed = True
                    cancelled.set()
                    raise TimeoutError(
                        "Command cancelled or timed out; session must stop"
                    )
            result = json.loads(response.read_text())
            if "error" in result:
                raise ValueError(result["error"])
            return result["result"]


def parent_alive(pid: int) -> bool:
    """Check the owning CPU bridge without signaling it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True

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

"""Shared file tools with run-owned memory authorization."""

from __future__ import annotations

import hashlib
import json
import threading
from typing import TYPE_CHECKING

from rpent.tools.base import MAX_TOOL_TEXT_BYTES, ToolResult, tool
from rpent.utils.logging import get_output_dir

if TYPE_CHECKING:
    from rpent.memory import MemoryManager


class CommonTools:
    """Bind common tools to the current run's memory access policy."""

    def __init__(self, *, memory: MemoryManager) -> None:
        if memory is None:
            raise TypeError("memory must be a MemoryManager, not None")
        self._memory = memory
        self._file_lock = threading.Lock()

    @tool(readonly=True)
    def read_text_file(
        self, path: str, max_chars: int = 40000, offset: int = 0
    ) -> ToolResult:
        """Read a bounded UTF-8 text page under the run's memory access policy.

        Continue with next_offset until null. Negative offsets read from the end.
        Offsets count decoded characters; sha256 identifies the full decoded text.
        Escaped JSON size can shorten a page below max_chars.

        Args:
            path: Absolute or repo-relative path
            max_chars: Positive maximum page length (default 40000).
            offset: Character offset; negative values select a tail (default 0).
        """
        resolved = self._memory.authorize_read(path)
        if max_chars <= 0:
            raise ValueError(f"Expected positive max_chars, got {max_chars}")
        if not resolved.exists():
            return ToolResult(data={"error": f"file not found: {resolved}"})
        if resolved.is_dir():
            return ToolResult(data={"error": f"is a directory: {resolved}"})
        with self._file_lock:
            text = resolved.read_text(encoding="utf-8", errors="replace")
        start = min(len(text), max(0, offset if offset >= 0 else len(text) + offset))
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

        def page(end: int) -> dict:
            return {
                "path": str(resolved),
                "size": len(text),
                "offset": start,
                "next_offset": end if end < len(text) else None,
                "truncated": end < len(text),
                "sha256": digest,
                "content": text[start:end],
            }

        # Budget the serialized payload so its cursor survives tool transport.
        low, high = start, min(len(text), start + min(max_chars, MAX_TOOL_TEXT_BYTES))
        while low < high:
            end = (low + high + 1) // 2
            if (
                len(json.dumps(page(end), indent=2, ensure_ascii=True))
                <= MAX_TOOL_TEXT_BYTES
            ):
                low = end
            else:
                high = end - 1
        data = page(low)
        self._memory.record_read(resolved, data["content"])
        return ToolResult(data=data)

    @tool(readonly=True)
    def write_text_file(self, path: str, content: str) -> ToolResult:
        """Write a UTF-8 text file (creates parent dirs). Use this to save the working recipe JSONL and the final audit JSON at the end of a successful run. Published memory is read-only. During exploration, you may write only to your current memory inbox. Memory for other robots is unavailable."""
        resolved = self._memory.authorize_write(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with self._file_lock:
            resolved.write_text(content, encoding="utf-8")
        return ToolResult(
            data={"path": str(resolved), "bytes_written": len(content.encode("utf-8"))}
        )

    @tool(readonly=True)
    def list_dir(self, path: str = "") -> ToolResult:
        """List files in a directory (non-recursive). Default = {{output_dir}}. Use to inspect the working directory or discover existing resource files. Published memory is read-only. During exploration, you may write only to your current memory inbox. Memory for other robots is unavailable.

        Args:
            path: Default: {{output_dir}}
        """
        resolved, files = self._memory.list_directory(path or get_output_dir())
        if files is None:
            return ToolResult(data={"error": f"directory not found: {resolved}"})
        return ToolResult(
            data={"path": str(resolved), "count": len(files), "files": files}
        )

    @tool(readonly=True)
    def finish(self, status: str, summary: str) -> ToolResult:
        """Call when the task is complete or unrecoverable. Halts the agent loop. Save any artifacts (recipe, audit) BEFORE calling finish.

        Args:
            status: Outcome, e.g. 'success', 'failure', or 'stuck'.
            summary: Short natural-language summary of the run.
        """
        return ToolResult(data={"_finish": True, "status": status, "summary": summary})

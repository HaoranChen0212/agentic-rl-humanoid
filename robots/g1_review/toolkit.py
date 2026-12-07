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

"""Read-only rollout inspection tools shared by all RPent planners."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from robots.g1_review.episode_reader import EpisodeReader, output_outside_data
from rpent.dashboard.events import DashboardEventSink
from rpent.memory import MemoryManager
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, iter_tools, tool


class G1ReviewToolkit(Toolkit):
    """Expose offline bundle evidence without robot control tools."""

    def __init__(
        self,
        *,
        reader: EpisodeReader,
        output_dir: Path,
        dashboard_events: DashboardEventSink,
        memory: MemoryManager,
    ) -> None:
        self.reader = reader
        output_dir = output_outside_data(reader.root, output_dir)
        super().__init__(
            dashboard_events=dashboard_events,
            state=EnvState(output_dir),
            memory=memory,
        )

    def _register_common_tools(self) -> None:
        # Expose only bounded bundle readers, without generic filesystem writes.
        self.add_tools(iter_tools(self))

    @tool(readonly=True)
    def list_episodes(
        self,
        outcome: Literal["all", "success", "failure"] = "all",
        offset: int = 0,
        limit: int = 20,
    ) -> ToolResult:
        """List recorded outcomes, completeness, and quality flags.

        Args:
            outcome: Filter by the recorded outcome.
            offset: Zero-based result offset.
            limit: Number of episodes, from 1 to 100.
        """
        return ToolResult(data=self.reader.list_episodes(outcome, offset, limit))

    @tool(readonly=True)
    def describe_episode(
        self,
        episode: str,
        offset: int = 0,
        limit: int = 20,
    ) -> ToolResult:
        """Read episode metadata and request references before inspecting frames.

        Args:
            episode: Directory name from list_episodes.
            offset: Zero-based request offset in recording order.
            limit: Number of request references, from 1 to 100.
        """
        return ToolResult(data=self.reader.describe_episode(episode, offset, limit))

    @tool(readonly=True)
    def inspect_request(
        self,
        episode: str,
        request_key: str,
        action_start: int = 0,
        action_count: int = 1,
    ) -> ToolResult:
        """View an ego-camera frame with observed state and both action layers.

        Args:
            episode: Directory name from list_episodes.
            request_key: Exact request key from describe_episode.
            action_start: First chunk timestep to inspect.
            action_count: Number of chunk timesteps, from 1 to 4.
        """
        data, image = self.reader.inspect_request(
            episode, request_key, action_start, action_count
        )
        return ToolResult(data=data, images=[image])

    @tool(readonly=True)
    def read_events(
        self,
        episode: str,
        kind: str = "sent_frame",
        request_key: str = "",
        offset: int = 0,
        limit: int = 3,
    ) -> ToolResult:
        """Read timestamped sent commands, feedback, or scheduler events.

        Args:
            episode: Directory name from list_episodes.
            kind: Event kind, or all for every kind.
            request_key: Exact request key to filter, or empty for all requests.
            offset: Zero-based offset in the filtered events.
            limit: Number of events, from 1 to 4.
        """
        return ToolResult(
            data=self.reader.read_events(episode, kind, request_key, offset, limit)
        )

    @tool(readonly=True)
    def verify_episode(self, episode: str) -> ToolResult:
        """Check all manifest-listed file hashes without opening trace pickles.

        Args:
            episode: Directory name from list_episodes.
        """
        return ToolResult(data=self.reader.verify_episode(episode))

    @tool(readonly=True)
    def finish(
        self,
        status: Literal["completed", "stuck"],
        summary: str,
    ) -> ToolResult:
        """Finish evidence review without relabeling the recorded task outcome.

        Args:
            status: Whether review completed or needs more evidence.
            summary: Evidence, hypotheses, uncertainties, and proposed next checks.
        """
        return ToolResult(data={"_finish": True, "status": status, "summary": summary})

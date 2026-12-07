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

"""RPent hooks for offline G1 rollout review."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.g1_review.episode_reader import EpisodeReader, output_outside_data
from robots.g1_review.prompt_bundle import system_prompt, user_prompt
from rpent.dashboard.events import DashboardEventSink
from rpent.memory import MemoryManager
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.utils.config import get_repo_root

if TYPE_CHECKING:
    from robots.g1_review.toolkit import G1ReviewToolkit
    from rpent.utils.daemon import ProcessDaemon


def get_robot_spec() -> RobotSpec:
    """Return an offline extension that starts no robot services."""
    return RobotSpec(
        name="g1_review",
        prompts=PromptBundle(system=system_prompt, user=user_prompt),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        prepare_memory=_prepare_memory,
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    parser.add_argument(
        "--data-root",
        type=Path,
        required=not use_dashboard,
        help="Round directory containing episode_NNNN bundles.",
    )
    parser.add_argument(
        "--review-instruction",
        default="Locate evidence of failure and compare with a successful episode.",
    )


def _parse_config(args: argparse.Namespace) -> RunConfig:
    reader = EpisodeReader(args.data_root)
    tag = "g1_review_" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = output_outside_data(
        reader.root,
        Path(args.output_dir) if args.output_dir else get_repo_root() / "logs" / tag,
    )
    memory = output_outside_data(
        reader.root,
        Path(args.memory_dir) if args.memory_dir else output / "memory",
    )
    return RunConfig(
        recipe_tag=tag,
        output_dir=output,
        prompt_vars={
            "data_root": str(reader.root),
            "memory_dir": str(memory),
            "review_instruction": args.review_instruction,
        },
        task_desc={"task": "offline_rollout_review", "data_root": str(reader.root)},
    )


def _prepare_memory(args: argparse.Namespace, config: RunConfig) -> None:
    # Review uses only supplied episodes; no unrelated remote memory corpus.
    Path(config.prompt_vars["memory_dir"]).mkdir(parents=True, exist_ok=True)


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    return [], {"reader": EpisodeReader(args.data_root)}


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    **_: Any,
) -> G1ReviewToolkit:
    """Build the review tools using the same contracts as other RPent robots."""
    from robots.g1_review.toolkit import G1ReviewToolkit

    return G1ReviewToolkit(
        reader=runtime_kwargs["reader"],
        output_dir=config.output_dir,
        dashboard_events=dashboard_events,
        memory=MemoryManager(
            root=config.prompt_vars["memory_dir"], memory_access="read_only"
        ),
    )

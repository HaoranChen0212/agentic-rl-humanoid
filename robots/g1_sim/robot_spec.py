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

"""RPent hooks for external Zero-HLM / Isaac deployments."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.g1_sim.config import SimConfig
from robots.g1_sim.prompt_bundle import system_prompt, user_prompt
from rpent.dashboard.events import DashboardEventSink
from rpent.memory import MemoryManager
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import try_spawn_server, try_wait_server
from rpent.utils.config import get_memory_dir, get_repo_root
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.rpc import RpcClient, make_rpc_client

if TYPE_CHECKING:
    from robots.g1_sim.toolkit import G1SimToolkit


def get_robot_spec() -> RobotSpec:
    """Return an episode-level simulator integration with no Dashboard."""
    return RobotSpec(
        name="g1_sim",
        prompts=PromptBundle(system=system_prompt, user=user_prompt),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        prepare_memory=_prepare_memory,
        validate_args=_validate_args,
        supports_exploration=True,
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    for name in ("zerohlm-root", "sim-python", "policy-python", "checkpoint"):
        parser.add_argument("--" + name, type=Path, required=not use_dashboard)
    parser.add_argument(
        "--sim-task", choices=("task1", "task2", "task3"), default="task1"
    )
    parser.add_argument("--sim-device", default="cuda:0")
    parser.add_argument("--sim-timeout-s", type=int, default=600)
    parser.add_argument("--sim-max-episodes", type=int, default=2)
    parser.add_argument("--sim-row", type=int, default=0)
    parser.add_argument("--sim-interactive", action="store_true")
    parser.add_argument("--sim-urdf", type=Path)
    parser.add_argument(
        "--sim-walk-assets",
        type=Path,
        help="Directory containing g1_gear_wbc.yaml and walk/balance ONNX policies",
    )
    parser.add_argument("--sim-record-analysis", action="store_true")
    parser.add_argument(
        "--sim-paired-sft-dir",
        type=Path,
        help="Opt in to paired success SFT export; omitted means disabled",
    )
    parser.add_argument(
        "--sim-sft-template",
        type=Path,
        help="Original LeRobot dataset; defaults to Zero-HLM data/task1",
    )
    parser.add_argument(
        "--sim-controller-mode", choices=("reference", "legacy"), default="reference"
    )
    parser.add_argument("--sim-eef-experience-path", type=Path)
    parser.add_argument(
        "--sim-eef-experience-mode",
        choices=("online", "frozen", "off"),
        default="online",
    )
    parser.add_argument("--sim-recover-source", type=Path)
    parser.add_argument("--sim-recover-frame", type=int)
    parser.add_argument(
        "--sim-repair-objective", choices=("first_grasp", "task"), default="first_grasp"
    )
    parser.add_argument(
        "--sim-post-success-steps", type=int, choices=(0, 200), default=0
    )
    parser.add_argument("--sim-optimize-success", action="store_true")
    parser.add_argument("--explore-attempts-per-session", type=int, default=5)
    parser.add_argument("--explore-sessions", type=int, default=1)
    parser.add_argument(
        "--auto-merge-memory", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--sim-instruction", default="Run the initial row once and inspect its outcome."
    )


def _validate_args(args: argparse.Namespace) -> None:
    if not 0 <= args.sim_row < 100:
        raise ValueError("Expected sim-row between 0 and 99")
    if not 1 <= args.sim_timeout_s <= 3600 or not 1 <= args.sim_max_episodes <= 100:
        raise ValueError("Expected timeout 1..3600 and episode budget 1..100")
    explore = getattr(args, "explore", False)
    if args.sim_paired_sft_dir and not explore:
        raise ValueError(
            "Paired success SFT export requires --explore and a failed recovery source"
        )
    if (args.sim_post_success_steps or args.sim_optimize_success) and not explore:
        raise ValueError("Post-success and optimization options require --explore")
    if args.sim_optimize_success and args.explore_sessions != 1:
        raise ValueError(
            "Success optimization requires one bounded exploration session"
        )
    if explore:
        if (
            args.sim_task != "task1"
            or not args.sim_interactive
            or not args.sim_record_analysis
        ):
            raise ValueError(
                "G1 exploration requires task1, --sim-interactive and --sim-record-analysis"
            )
        if (
            args.sim_recover_source is None
            or args.sim_recover_frame is None
            or args.sim_recover_frame < 0
        ):
            raise ValueError(
                "G1 exploration requires --sim-recover-source and a nonnegative --sim-recover-frame"
            )
        if args.explore_attempts_per_session < 1 or args.explore_sessions < 1:
            raise ValueError("Expected positive exploration attempt and session limits")
        required = args.explore_sessions * (args.explore_attempts_per_session + 1)
        if args.sim_max_episodes < required:
            raise ValueError(
                f"Expected --sim-max-episodes >= {required}: attempts plus one bootstrap per session"
            )
    elif args.sim_recover_source is not None or args.sim_recover_frame is not None:
        raise ValueError("Recovery source/frame options require --explore")


def _settings(args: argparse.Namespace) -> SimConfig:
    return SimConfig(
        root=str(args.zerohlm_root.expanduser().resolve()),
        sim_python=str(args.sim_python.expanduser().absolute()),
        policy_python=str(args.policy_python.expanduser().absolute()),
        checkpoint=str(args.checkpoint.expanduser().resolve()),
        task=args.sim_task,
        device=args.sim_device,
        timeout_s=args.sim_timeout_s,
        max_episodes=args.sim_max_episodes,
        interactive=args.sim_interactive,
        record_analysis=args.sim_record_analysis,
        controller_mode=args.sim_controller_mode,
        eef_experience_mode=args.sim_eef_experience_mode,
        eef_experience_path=str(
            (
                args.sim_eef_experience_path
                or (
                    Path(args.memory_dir)
                    if args.memory_dir
                    else get_memory_dir("g1_sim")
                )
                / "_internal"
                / "eef-responses.sqlite3"
            )
            .expanduser()
            .resolve()
        ),
        paired_sft_dir=str(args.sim_paired_sft_dir.expanduser().resolve())
        if args.sim_paired_sft_dir
        else "",
        sft_template=str(
            (args.sim_sft_template or args.zerohlm_root / "data/task1")
            .expanduser()
            .resolve()
        ),
        walk_assets=str(args.sim_walk_assets.expanduser().resolve())
        if args.sim_walk_assets
        else "",
        urdf=str(args.sim_urdf.expanduser().resolve())
        if args.sim_urdf
        else str(
            args.zerohlm_root.resolve().parent
            / "GR00T-WholeBodyControl/decoupled_wbc/control/robot_model/model_data/g1/g1_29dof.urdf"
        ),
    )


def _parse_config(args: argparse.Namespace) -> RunConfig:
    settings = _settings(args)
    settings.validate()
    tag = "g1_sim_" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else get_repo_root() / "logs" / tag
    )
    explore = getattr(args, "explore", False)
    memory_dir = (
        Path(args.memory_dir).expanduser().resolve()
        if args.memory_dir
        else get_memory_dir("g1_sim")
        if explore
        else output / "memory"
    )
    recovery = None
    if explore:
        from robots.g1_sim.state_restore import load_prefix

        prefix = load_prefix(str(args.sim_recover_source), args.sim_recover_frame)
        recovery = {key: prefix[key] for key in ("source", "source_sha256", "frame")}
        recovery["row"] = prefix["metadata"]["scenario"]["row_index"]
        recovery["attempt_limit"] = (
            args.explore_sessions * args.explore_attempts_per_session
        )
        recovery["objective"] = args.sim_repair_objective
        recovery["post_success_steps"] = args.sim_post_success_steps
        recovery["optimize_success"] = args.sim_optimize_success
    return RunConfig(
        recipe_tag=tag,
        output_dir=output,
        prompt_vars={
            "task": args.sim_task,
            "row": recovery["row"] if recovery else args.sim_row,
            "instruction": args.sim_instruction,
            "memory_dir": str(memory_dir),
            "mode": "explore" if explore else "eval",
            "recipe_tag": tag,
            "memory_inbox": str(memory_dir / "_internal" / "inbox" / tag),
            "explore_attempts_per_session": args.explore_attempts_per_session,
            "session_max": args.explore_sessions,
            "recover_source": recovery["source"] if recovery else "",
            "recover_frame": args.sim_recover_frame,
            "post_success_steps": args.sim_post_success_steps,
            "optimize_success": args.sim_optimize_success,
        },
        task_desc={
            "task": args.sim_task,
            "row": recovery["row"] if recovery else args.sim_row,
            "deployment": asdict(settings),
            "recovery": recovery,
        },
    )


def _prepare_memory(args: argparse.Namespace, config: RunConfig) -> None:
    Path(config.prompt_vars["memory_dir"]).mkdir(parents=True, exist_ok=True)
    if config.prompt_vars["mode"] == "explore":
        (Path(config.prompt_vars["memory_inbox"]) / "wip").mkdir(
            parents=True, exist_ok=True
        )


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "sim-config.json"
    config_path.write_text(json.dumps(asdict(_settings(args)), indent=2) + "\n")
    port = pick_free_port()
    rpc = make_rpc_client(f"http://127.0.0.1:{port}")
    daemons: dict[str, ProcessDaemon] = {}

    def spawn() -> tuple[ProcessDaemon, RpcClient]:
        daemon = ProcessDaemon(
            "g1-sim-bridge",
            [
                sys.executable,
                "-m",
                "robots.g1_sim.server",
                "--config",
                str(config_path),
                "--output",
                str(output_dir / "episodes"),
                "--port",
                str(port),
                "--parent-watch",
            ],
            log_path=str(output_dir / "bridge.log"),
            cwd=str(get_repo_root()),
        )
        daemon.start()
        return daemon, rpc

    daemon, rpc = try_spawn_server(daemons, dashboard_events, "env", spawn)
    try_wait_server(daemons, dashboard_events, "env", rpc, daemon, 30)
    return list(daemons.values()), {"rpc": rpc}


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    mode: str = "evaluation",
    attempts_per_session: int = 0,
    state_output_dir: Path | str | None = None,
    **_: Any,
) -> G1SimToolkit:
    """Build the planner toolkit for the owned simulator bridge."""
    from robots.g1_sim.toolkit import G1SimToolkit

    if mode == "exploration":
        from robots.g1_sim.exploration import G1ExploreToolkit

        return G1ExploreToolkit(
            rpc=runtime_kwargs["rpc"],
            output_dir=config.output_dir,
            state_output_dir=Path(state_output_dir or config.output_dir),
            dashboard_events=dashboard_events,
            memory=MemoryManager(
                root=config.prompt_vars["memory_dir"],
                memory_access="inbox_write",
                inbox_cell_tag=config.recipe_tag,
            ),
            recipe_tag=config.recipe_tag,
            recovery=config.task_desc["recovery"],
            attempts_per_session=attempts_per_session,
        )
    if mode != "evaluation":
        raise ValueError(f"Expected evaluation or exploration, got {mode!r}")
    return G1SimToolkit(
        rpc=runtime_kwargs["rpc"],
        interactive=config.task_desc["deployment"]["interactive"],
        task=config.task_desc["task"],
        output_dir=config.output_dir,
        dashboard_events=dashboard_events,
        memory=MemoryManager(
            root=config.prompt_vars["memory_dir"], memory_access="read_only"
        ),
    )

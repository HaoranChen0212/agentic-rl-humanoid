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

"""Exercise Pink wrist motion through the RPent toolkit in Isaac."""

from __future__ import annotations

import json
import time
from argparse import ArgumentParser
from pathlib import Path

from robots.g1_sim.robot_spec import get_robot_spec, get_toolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.logging import get_logger, init_output_dir

logger = get_logger("g1-interactive-smoke")


def main() -> None:
    """Check Pink dispatch, measured tracking, and owned-process cleanup."""
    spec = get_robot_spec()
    parser = ArgumentParser()
    spec.add_cli_args(parser, False)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--restore-source", type=Path)
    parser.add_argument("--restore-frame", type=int, default=480)
    parser.add_argument("--settle-steps", type=int, default=0, choices=[0, 160])
    args = parser.parse_args()
    if not args.sim_interactive or args.sim_max_episodes < 2:
        raise ValueError("Smoke requires interactive mode and at least two episodes")
    spec.validate_args(args)
    config = spec.parse_config(args)
    init_output_dir(config.output_dir)
    spec.prepare_memory(args, config)
    sink = NullDashboardEventSink()
    daemons, runtime = spec.init_runtime(args, config.output_dir, sink, None)
    toolkit = None
    evidence = {"commands": []}

    def call(name: str, **kwargs: object) -> dict:
        result = toolkit.execute_tool(name, kwargs)
        evidence["commands"].append(
            {
                "tool": name,
                "arguments": kwargs,
                "result": result.data,
                "image_count": len(result.images),
                "is_error": result.is_error,
            }
        )
        (config.output_dir / "interactive-result.json").write_text(
            json.dumps(evidence, indent=2)
        )
        if result.is_error:
            raise RuntimeError(f"{name}: {result.data}")
        return result.data

    try:
        toolkit = get_toolkit(
            runtime_kwargs=runtime, dashboard_events=sink, config=config
        )
        call("start_rollout", row=args.sim_row)
        deadline = time.monotonic() + args.sim_timeout_s
        while True:
            state = runtime["rpc"].call("status")
            logger.info("Simulator phase: %s", state["phase"])
            if state["phase"] == "paused":
                break
            if state["phase"] not in {"starting_policy", "running"}:
                raise RuntimeError(state)
            if time.monotonic() >= deadline:
                raise TimeoutError("Simulator did not become ready")
            time.sleep(10)
        if args.restore_source:
            restored = call(
                "restore_to_frame",
                source=str(args.restore_source),
                frame=args.restore_frame,
            )
            assert restored["physical_state_matches"]
            assert restored["controller"]["controller_targets_match"]
        observation = call("observe_current")
        state = observation["state"]
        target = list(state["wrist_poses"]["right"][:3])
        target[2] += 0.01
        moved = call("move_eef_to", arm="right", xyz=target, steps=160)
        evidence["first_command_tracking"] = {
            "target_reached": moved["target_reached"],
            "position_error_m": moved["achieved_position_error_m"],
            "rotation_error_rad": moved["achieved_rotation_error_rad"],
        }
        if args.settle_steps:
            moved = call(
                "move_eef_to",
                arm="right",
                xyz=target,
                quat_wxyz=state["wrist_poses"]["right"][3:],
                steps=args.settle_steps,
            )
        assert moved["backend"] == "pink" and moved["executed"]
        assert moved["state"]["pid"] == state["pid"]
        assert not moved["state"]["fall"]
        evidence["physical_target_reached"] = moved["target_reached"]
        evidence["position_error_m"] = moved["achieved_position_error_m"]
        evidence["rotation_error_rad"] = moved["achieved_rotation_error_rad"]
        stopped = call("stop_rollout")
        assert stopped["cleanup_complete"]
        call("finish", summary="Pink wrist integration smoke")
        evidence["integration_passed"] = True
        assert evidence["physical_target_reached"], (
            "Measured wrist did not reach the requested pose"
        )
        evidence["passed"] = True
    finally:
        try:
            if toolkit is not None:
                toolkit.close()
        finally:
            for daemon in reversed(daemons):
                daemon.stop()
            evidence["bridge_cleanup_complete"] = all(
                d.poll() is not None for d in daemons
            )
            (config.output_dir / "interactive-result.json").write_text(
                json.dumps(evidence, indent=2)
            )


if __name__ == "__main__":
    main()

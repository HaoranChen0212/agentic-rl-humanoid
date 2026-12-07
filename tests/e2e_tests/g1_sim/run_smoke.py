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

"""Run one provisioned Zero-HLM episode through RPent without a planner."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

from robots.g1_sim.robot_spec import get_robot_spec, get_toolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.logging import get_logger, init_output_dir

logger = get_logger("g1-sim-smoke")


def main() -> None:
    """Check real RPC dispatch, policy execution, artifacts, and process cleanup."""
    spec = get_robot_spec()
    parser = ArgumentParser()
    spec.add_cli_args(parser, False)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    spec.validate_args(args)
    config = spec.parse_config(args)
    init_output_dir(config.output_dir)
    spec.prepare_memory(args, config)
    sink = NullDashboardEventSink()
    daemons, runtime = spec.init_runtime(args, config.output_dir, sink, None)
    toolkit = None
    result = {}
    frames = {}
    try:
        toolkit = get_toolkit(
            runtime_kwargs=runtime, dashboard_events=sink, config=config
        )
        start = toolkit.execute_tool("start_rollout", {"row": args.sim_row})
        if start.is_error:
            raise RuntimeError(start.data)
        while True:
            status = toolkit.execute_tool("get_rollout_status", {"wait_s": 30.0})
            if status.is_error:
                raise RuntimeError(status.data)
            result = status.data
            logger.info("Episode phase: %s", result["phase"])
            if result["phase"] not in {"starting_policy", "running"}:
                break
        for view in ("first", "final"):
            observation = toolkit.execute_tool("observe", {"view": view})
            frames[view] = {
                "metadata": observation.data,
                "image_count": len(observation.images),
            }
        finish = toolkit.execute_tool(
            "finish", {"summary": "Bounded simulator integration check"}
        )
        if finish.is_error:
            raise RuntimeError(finish.data)
    finally:
        try:
            if toolkit is not None:
                toolkit.close()
        finally:
            for daemon in reversed(daemons):
                daemon.stop()
            evidence = {
                "result": result,
                "frames": frames,
                "bridge_cleanup_complete": all(d.poll() is not None for d in daemons),
            }
            (config.output_dir / "smoke-result.json").write_text(
                json.dumps(evidence, indent=2) + "\n"
            )
    if result["phase"] != "completed":
        raise RuntimeError(f"Simulation did not complete: {result}")
    if any(frame["image_count"] != 1 for frame in frames.values()):
        raise RuntimeError("Expected first and final episode images")


if __name__ == "__main__":
    main()

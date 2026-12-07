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

"""Exercise interactive G1 tools with a real Isaac/GR00T/SONIC deployment."""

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
    """Check persistent stepping, humanoid kinematics, corrections, reset, and cleanup."""
    spec = get_robot_spec()
    parser = ArgumentParser()
    spec.add_cli_args(parser, False)
    parser.add_argument("--output-dir", type=Path, required=True)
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
        info = call("get_robot_info")
        assert len(info["body_joints"]) == 29
        first = call("observe_current")
        pid = first["state"]["pid"]
        assert first["geometry"]["valid_pixels"] > 0
        call("sample_world_xyz", pixels=[[240, 320]], snapshot_id=first["snapshot_id"])
        points = call("query_world_map", bbox=[0, 0, 480, 640], max_points=10)
        assert len(points["points"]) == 10
        fk = call("forward_kinematics")
        targets = {
            side: fk["links"][side + "_wrist_yaw_link"]["native_pose"]
            for side in ("left", "right")
        }
        solution = call("solve_ik", targets=targets)
        assert solution["converged"]
        advanced = call("groot_act", chunks=1)
        assert advanced["executed_steps"] > 0 and advanced["state"]["pid"] == pid
        call("view_env_state", snapshot_id=first["snapshot_id"])
        call("set_gripper", arm="left", value=0.0, steps=5)
        call("release", arm="both", steps=5)
        fk = call("forward_kinematics")
        target = fk["links"]["left_wrist_yaw_link"]["native_pose"]
        target["xyz"][2] += 0.003
        moved = call("move_to", arm="left", **target, steps=10)
        assert moved["executed"] and moved["ik"]["converged"]
        rotated = call("rotate_wrist", arm="right", delta_yaw_deg=1.0, steps=10)
        assert rotated["executed"] and rotated["ik"]["converged"]
        call("rotate_waist", yaw_deg=2.0, steps=10)
        reset = call("reset", row=args.sim_row)
        assert reset["state"]["steps"] == 0 and reset["state"]["pid"] == pid
        call("groot_act", chunks=1)
        stopped = call("stop_rollout")
        assert stopped["cleanup_complete"]
        assert stopped["episodes_remaining"] == args.sim_max_episodes - 2
        call("finish", summary="Interactive simulation integration smoke")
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

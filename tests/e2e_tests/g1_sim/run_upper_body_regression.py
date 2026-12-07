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

"""Reproduce sample 273 waist tracking with balance and native-policy handoff."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from robots.g1_sim.robot_spec import get_robot_spec, get_toolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.logging import init_output_dir


def main() -> None:
    """Run the bounded restored-state regression and preserve every outcome."""
    spec = get_robot_spec()
    parser = argparse.ArgumentParser()
    spec.add_cli_args(parser, False)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--memory-dir", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    spec.validate_args(args)
    config = spec.parse_config(args)
    # One invocation only. This is independent of all repair attempt ledgers.
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with (config.output_dir / "reserved.json").open("x") as f:
        json.dump(
            {
                "started": time.time(),
                "scope": "120-step retreat, exact 120-step waist command, return and one native chunk if reached",
            },
            f,
        )
    init_output_dir(config.output_dir)
    spec.prepare_memory(args, config)
    sink = NullDashboardEventSink()
    daemons = []
    toolkit = None
    report = {"calls": [], "passed": False}

    def save():
        (config.output_dir / "control-smoke.json").write_text(
            json.dumps(report, indent=2)
        )

    def call(name, **kwargs):
        result = toolkit.execute_tool(name, kwargs)
        report["calls"].append(
            {
                "tool": name,
                "arguments": kwargs,
                "result": result.data,
                "is_error": result.is_error,
            }
        )
        save()
        if result.is_error:
            raise RuntimeError(f"{name}: {result.data.get('error')}")
        return result.data

    try:
        daemons, runtime = spec.init_runtime(args, config.output_dir, sink, None)
        toolkit = get_toolkit(
            runtime_kwargs=runtime, dashboard_events=sink, config=config
        )
        call("start_rollout", row=73)
        deadline = time.monotonic() + args.sim_timeout_s
        while True:
            status = runtime["rpc"].call("status")
            if status["phase"] == "paused":
                break
            if status["phase"] not in {"starting_policy", "running"}:
                raise RuntimeError(status)
            if time.monotonic() > deadline:
                raise TimeoutError("startup")
            time.sleep(5)
        restored = call(
            "restore_to_frame", source=str(args.source.resolve()), frame=428
        )
        assert restored["physical_state_matches"], restored
        report["restored_state"] = restored["state"]
        retreat = call(
            "move_eef_to", arm="right", xyz=[-1.025, 0.205, 0.963], steps=120
        )
        before = retreat["state"]
        report["before_waist"] = before
        result = call(
            "execute_upper_body",
            joint_targets={"waist_yaw_joint": 0.45, "waist_roll_joint": -0.04},
            steps=120,
        )
        report["waist"] = result
        lines = [
            json.loads(x)
            for x in (Path(result["action_directory"]) / "steps.jsonl")
            .read_text()
            .splitlines()
        ]
        held_errors = []
        for row in lines:
            targets = dict(
                zip(
                    row["action_joint_names"],
                    row["executed_joint_targets"],
                    strict=True,
                )
            )
            held_errors.extend(
                abs(targets[name] - value)
                for name, value in result["held_joint_targets"].items()
            )
        report["verification"] = {
            "target_reached": result["target_reached"],
            "full_body_owner": result["control_mode"] == "tool_full_body",
            "vla_queries": result["vla_queries"],
            "steps": result["executed_steps"],
            "max_held_target_error_rad": max(held_errors),
            "roll_range_rad": [
                min(x["state"]["joint_positions"]["waist_roll_joint"] for x in lines),
                max(x["state"]["joint_positions"]["waist_roll_joint"] for x in lines),
            ],
            "balance": result["balance"],
            "root_min_height_m": min(x["state"]["root_pose"][2] for x in lines),
            "fall": any(x["state"]["fall"] for x in lines),
            "wrist_displacement_m": [
                result["state"]["wrist_poses"]["right"][i]
                - before["wrist_poses"]["right"][i]
                for i in range(3)
            ],
        }
        save()
        if result["target_reached"] and not result["balance"]["stop_reason"]:
            returned = call(
                "execute_upper_body",
                joint_targets={
                    name: before["joint_positions"][name]
                    for name in ("waist_yaw_joint", "waist_roll_joint")
                },
                steps=120,
            )
            report["return_verification"] = {
                "target_reached": returned["target_reached"],
                "errors_rad": returned["joint_tracking_errors_rad"],
                "balance": returned["balance"],
                "vla_queries": returned["vla_queries"],
            }
            resumed = call("groot_act", chunks=1)
            report["native_resume"] = {
                "vla_queries": resumed["vla_queries"],
                "executed_steps": resumed["executed_steps"],
                "controller_reset_pending": resumed["controller_reset_pending"],
                "control_mode": resumed["control_mode"],
                "fall": resumed["state"]["fall"],
            }
        # The base toolkit exposes stop_rollout; end_intervention is an exploration-only hook.
        stopped = call("stop_rollout")
        assert stopped["cleanup_complete"]
        report["passed"] = bool(
            report["verification"]["target_reached"]
            and not result["balance"]["stop_reason"]
            and not report["verification"]["fall"]
            and report["verification"]["vla_queries"] == 0
            and report["verification"]["steps"] == 120
            and report["verification"]["max_held_target_error_rad"] < 1e-6
            and report.get("return_verification", {}).get("target_reached", False)
            and report.get("native_resume", {}).get("vla_queries", 0) > 0
        )
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            if toolkit is not None:
                toolkit.close()
        finally:
            for daemon in reversed(daemons):
                daemon.stop()
            report["bridge_cleanup_complete"] = all(
                d.poll() is not None for d in daemons
            )
            report["finished"] = time.time()
            save()

    if not report["passed"]:
        raise AssertionError(
            "Waist tracking, balance, return, or native resume failed; see control-smoke.json"
        )


if __name__ == "__main__":
    main()

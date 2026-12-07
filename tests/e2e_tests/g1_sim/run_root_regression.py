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

"""Bounded root-motion regression from a verified sample-273 restored state."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from robots.g1_sim import root_motion
from robots.g1_sim.robot_spec import get_robot_spec, get_toolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.logging import init_output_dir


def measurements(rows: list[dict], initial: dict) -> dict:
    """Measure motion and command continuity from actual per-step records."""
    initial_yaw = root_motion.yaw_of(initial["root_pose"][3:7])
    states = [r["state"] for r in rows]
    velocities = [np.linalg.norm(s["root_velocity"][:2]) for s in states]
    tilts = [
        math.degrees(
            math.acos(
                np.clip(
                    1 - 2 * (s["root_pose"][4] ** 2 + s["root_pose"][5] ** 2), -1, 1
                )
            )
        )
        for s in states
    ]
    targets = np.array([r["executed_joint_targets"] for r in rows])
    return {
        "frames": len(rows),
        "peak_speed_m_s": float(max(velocities, default=0)),
        "peak_tilt_deg": float(max(tilts, default=0)),
        "height_drop_m": initial["root_pose"][2]
        - min(s["root_pose"][2] for s in states),
        "peak_yaw_excursion_deg": max(
            abs(
                math.degrees(
                    root_motion.wrap(
                        root_motion.yaw_of(s["root_pose"][3:7]) - initial_yaw
                    )
                )
            )
            for s in states
        ),
        "peak_motor_target_step_rad": float(np.max(np.abs(np.diff(targets, axis=0))))
        if len(rows) > 1
        else 0,
        "fall": any(s["fall"] for s in states),
    }


def main() -> None:
    """Execute one uniquely reserved root test without a grasp planner."""
    spec = get_robot_spec()
    parser = argparse.ArgumentParser()
    spec.add_cli_args(parser, False)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--memory-dir", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root-steps", type=int, default=240)
    parser.add_argument("--offset", type=float, nargs=2, default=[-0.045, 0.085])
    parser.add_argument("--without-prelude", action="store_true")
    parser.add_argument("--yaw-deg", type=float, default=0.0)
    args = parser.parse_args()
    spec.validate_args(args)
    config = spec.parse_config(args)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"calls": [], "finished": False, "passed": False}
    with (config.output_dir / "reserved.json").open("x") as stream:
        json.dump(
            {
                "started": time.time(),
                "scope": "one root engineering regression; no grasp or Explore slot",
                "code_sha256": hashlib.sha256(
                    Path(root_motion.__file__).read_bytes()
                ).hexdigest(),
            },
            stream,
        )
    init_output_dir(config.output_dir)
    spec.prepare_memory(args, config)
    sink = NullDashboardEventSink()
    daemons = []
    toolkit = None

    def save() -> None:
        (config.output_dir / "root-regression.json").write_text(
            json.dumps(report, indent=2)
        )

    def call(name: str, **kwargs: Any) -> dict:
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
            raise RuntimeError(f"{name}: {result.data}")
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
        if (
            not restored["physical_state_matches"]
            or not restored["controller"]["controller_targets_match"]
        ):
            raise AssertionError("Restored-state verification failed")
        before = restored["state"]
        if not args.without_prelude:
            call("move_eef_to", arm="right", xyz=[-1.025, 0.205, 0.963], steps=120)
            call(
                "execute_upper_body",
                joint_targets={"waist_yaw_joint": 0.45, "waist_roll_joint": -0.04},
                steps=120,
            )
            approach = call(
                "move_eef_to",
                arm="right",
                xyz=[-0.9895505295, 0.2193690944, 0.9892363234],
                steps=120,
            )
            before = approach["state"]
        report["before_root"] = before
        result = call(
            "move_root",
            offset_xy=args.offset,
            yaw_deg=args.yaw_deg,
            frame="world",
            upper_body="hold",
            max_speed=0.1,
            max_steps=args.root_steps,
        )
        report["root"] = result
        rows = []
        for directory in result.get("action_directories", []):
            rows.extend(
                json.loads(line)
                for line in (Path(directory) / "steps.jsonl").read_text().splitlines()
            )
        if rows:
            report["measurements"] = measurements(rows, before)
        report["root_vla_queries"] = (
            result["state"]["query_count"] - before["query_count"]
        )
        # A bounded handoff is informative even if the root goal used its budget.
        if not result["state"]["fall"] and result["stop_reason"] in {
            "reached",
            "budget_exhausted",
        }:
            resumed = call("groot_act", chunks=1)
            report["native_resume"] = {
                k: resumed[k]
                for k in ("executed_steps", "vla_queries", "control_mode", "state")
            }
        stopped = call("stop_rollout")
        report["passed"] = bool(
            result["target_reached"]
            and not result["state"]["fall"]
            and report["root_vla_queries"] == 0
            and stopped["cleanup_complete"]
            and not report.get("native_resume", {}).get("state", {}).get("fall", True)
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


if __name__ == "__main__":
    main()

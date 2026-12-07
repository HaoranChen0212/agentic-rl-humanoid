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

"""Collect resumable, unmodified-policy Task1 attempts without an LLM planner."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import time
from pathlib import Path

from robots.g1_sim.analysis_data import inspect_episode
from robots.g1_sim.channel import write_json
from robots.g1_sim.robot_spec import get_robot_spec
from robots.g1_sim.runner import EpisodeRunner
from rpent.utils.logging import get_logger, init_output_dir

logger = get_logger("task1-collection")


def collect(args: argparse.Namespace) -> None:
    """Resume stable sample IDs; only native terminal trajectories count as complete."""
    spec = get_robot_spec()
    spec.validate_args(args)
    config = spec.parse_config(args)
    deployment = {
        **config.task_desc["deployment"],
        "max_episodes": args.episodes_per_session,
    }
    if (
        args.sim_task != "task1"
        or not args.sim_interactive
        or not args.sim_record_analysis
    ):
        raise ValueError(
            "Collection requires Task1, --sim-interactive and --sim-record-analysis"
        )
    if not 1 <= args.count <= 100000 or not 1 <= args.episodes_per_session <= 100:
        raise ValueError("Expected count 1..100000 and episodes-per-session 1..100")
    rows = (
        [int(value) for value in args.rows.split(",")]
        if args.rows
        else list(range(100))
    )
    if not rows or len(set(rows)) != len(rows) or any(not 0 <= r < 100 for r in rows):
        raise ValueError("Expected distinct manifest rows in 0..99")
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    init_output_dir(output)
    lock = (output / "collector.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (output / "collector.pid").write_text(str(os.getpid()))
    checkpoint = Path(deployment["checkpoint"])
    identity = {
        p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
        for p in sorted(checkpoint.iterdir())
        if p.is_file()
    }
    source_identity = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in (
            "collect_task1.py",
            "runner.py",
            "interactive_worker.py",
            "analysis_data.py",
            "config.py",
        )
    }
    plan = {
        "source_sha256": source_identity,
        "schema": "task1_collection_v1",
        "count": args.count,
        "rows": rows,
        "deployment": deployment,
        "checkpoint_file_identity": identity,
        "policy": "native_unmodified",
        "randomness": "Native torch RNG; per-episode RNG seed unavailable. Repeats are not independent scenes.",
    }
    plan_path = output / "collection-plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError(
            "Existing collection plan differs; use its original inputs or a new output directory"
        )
    write_json(plan_path, plan)
    journal = output / "episodes.jsonl"
    entries = (
        [json.loads(line) for line in journal.read_text().splitlines()]
        if journal.exists()
        else []
    )
    completed = {
        entry["sample_id"]: entry for entry in entries if entry["status"] == "complete"
    }
    if len(completed) != sum(entry["status"] == "complete" for entry in entries):
        raise ValueError("Duplicate completed sample IDs in collection journal")
    for entry in completed.values():
        attempt = Path(entry["attempt"])
        if not (attempt / "recording-complete.json").exists():
            raise ValueError(f"Completed recording marker missing: {attempt}")
        path = attempt / "trajectory.jsonl"
        if (
            not path.exists()
            or hashlib.sha256(path.read_bytes()).hexdigest()
            != entry["trajectory_sha256"]
        ):
            raise ValueError(f"Completed trajectory missing or changed: {path}")
    stopping = False

    def request_stop(signum: int, frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    started = time.monotonic()
    resumed_count = len(completed)
    errors = 0
    runner = None
    session_used = 0
    session_id = len(list(output.glob("session_*")))
    native_fingerprint = None

    def status(phase: str, **extra: object) -> None:
        successes = sum(e["native_success"] for e in completed.values())
        elapsed = time.monotonic() - started
        newly_done = len(completed) - resumed_count
        write_json(
            output / "collection-status.json",
            {
                "phase": phase,
                "pid": os.getpid(),
                "target": args.count,
                "completed": len(completed),
                "successes": successes,
                "failures": len(completed) - successes,
                "errors_this_run": errors,
                "elapsed_s_this_run": elapsed,
                "estimated_remaining_s": elapsed
                / newly_done
                * (args.count - len(completed))
                if newly_done
                else None,
                "updated_at_unix": time.time(),
                **extra,
            },
        )

    def append(entry: dict) -> None:
        with journal.open("a") as stream:
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    status("starting")
    try:
        for sample_id in range(args.count):
            if sample_id in completed:
                continue
            if stopping or (output / "STOP").exists():
                break
            row = rows[sample_id % len(rows)]
            repeat = sample_id // len(rows)
            status("collecting", sample_id=sample_id, row=row, repeat=repeat)
            try:
                if shutil.disk_usage(output).free < args.min_free_gb * 1024**3:
                    raise RuntimeError("Free disk is below the collection reserve")
                if runner is None or session_used >= args.episodes_per_session:
                    if runner is not None:
                        runner.close()
                    from robots.g1_sim.config import SimConfig

                    session_id += 1
                    session_dir = output / f"session_{session_id:05d}"
                    settings = SimConfig(
                        **{**deployment, "max_episodes": args.episodes_per_session}
                    )
                    runner = EpisodeRunner(settings, session_dir)
                    runner.start(row)
                    session_used = 0
                    while True:
                        state = runner.status()
                        if state["phase"] == "paused":
                            break
                        if state["phase"] not in {"starting_policy", "running"}:
                            raise RuntimeError(f"Simulator startup failed: {state}")
                        if stopping or (output / "STOP").exists():
                            raise InterruptedError("Collection stop requested")
                        time.sleep(2)
                    run_dir = Path(state["output_dir"])
                    fingerprint = json.loads((run_dir / "checkpoint.json").read_text())[
                        "checkpoint_files"
                    ]
                    saved_identity = output / "checkpoint-files.json"
                    if native_fingerprint is None:
                        native_fingerprint = (
                            json.loads(saved_identity.read_text())
                            if saved_identity.exists()
                            else fingerprint
                        )
                        write_json(saved_identity, native_fingerprint)
                    if native_fingerprint != fingerprint:
                        raise ValueError("Checkpoint digest changed during collection")
                else:
                    runner.command("reset", {"row": row})
                session_used += 1
                attempt = run_dir / f"attempt_{session_used:04d}"
                write_json(
                    attempt / "sample.json",
                    {
                        "sample_id": sample_id,
                        "row": row,
                        "repeat": repeat,
                        "session_id": session_id,
                    },
                )
                while True:
                    if stopping or (output / "STOP").exists():
                        raise InterruptedError("Collection stop requested")
                    result = runner.command("collect_policy", {"chunks": 10})
                    state = result["state"]
                    status(
                        "collecting",
                        sample_id=sample_id,
                        row=row,
                        repeat=repeat,
                        control_steps=state["steps"],
                        attempt=str(attempt),
                    )
                    if state["terminal_reason"]:
                        break
                runner.command("finalize_recording", {})
                report = inspect_episode(str(attempt))
                if report["native_success"] is None or report[
                    "terminal_reason"
                ] not in {"success", "fall", "horizon"}:
                    raise ValueError("Expected native success/fall/horizon outcome")
                write_json(attempt / "inspection.json", report)
                write_json(attempt / "end-state.json", state)
                entry = {
                    "sample_id": sample_id,
                    "row": row,
                    "repeat": repeat,
                    "status": "complete",
                    "attempt": str(attempt),
                    "native_success": report["native_success"],
                    "terminal_reason": report["terminal_reason"],
                    "control_steps": state["steps"],
                    "trajectory_sha256": report["metadata"]["trajectory"]["sha256"],
                }
                append(entry)
                completed[sample_id] = entry
                logger.info(
                    "Completed %s/%s row=%s result=%s steps=%s",
                    len(completed),
                    args.count,
                    row,
                    entry["terminal_reason"],
                    state["steps"],
                )
            except InterruptedError:
                break
            except Exception as exc:
                errors += 1
                append(
                    {
                        "sample_id": sample_id,
                        "row": row,
                        "repeat": repeat,
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                logger.exception("Sample %s failed; stopping for inspection", sample_id)
                status("error", error=str(exc))
                raise
        status("complete" if len(completed) == args.count else "stopped")
    finally:
        if runner is not None:
            runner.close()
        write_json(
            output / "cleanup.json",
            {
                "owned_processes_stopped": True,
                "collector_pid": os.getpid(),
                "at_unix": time.time(),
            },
        )
        lock.close()


def main() -> None:
    """Parse deployment and collection arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    get_robot_spec().add_cli_args(parser, False)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--rows", default="")
    parser.add_argument("--episodes-per-session", type=int, default=5)
    parser.add_argument("--min-free-gb", type=float, default=30)
    args = parser.parse_args()
    if args.min_free_gb <= 0:
        parser.error("--min-free-gb must be positive")
    collect(args)


if __name__ == "__main__":
    main()

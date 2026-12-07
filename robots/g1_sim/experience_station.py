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

"""Launch bounded EEF collection through the native RPent planner."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from robots.g1_sim.config import SimConfig

PATH_KEYS = (
    "zerohlm_root",
    "sim_python",
    "policy_python",
    "checkpoint",
    "urdf",
    "walk_assets",
    "anchor",
    "reference_seed",
    "experience",
    "output",
)


def load_config(path: Path) -> dict:
    """Resolve deployment paths relative to the configured root."""
    config = json.loads(path.read_text())
    root = (path.resolve().parent / Path(config["root"]).expanduser()).resolve()
    for key in PATH_KEYS:
        target = root / Path(config[key]).expanduser()
        config[key] = str(
            target.absolute()
            if key in {"sim_python", "policy_python"}
            else target.resolve()
        )
    config["plan"] = str((path.resolve().parent / config["plan"]).resolve())
    return config


def prepare(config: dict) -> tuple[dict, str]:
    """Validate local files and freeze a collection prompt without starting physics."""
    SimConfig(
        root=config["zerohlm_root"],
        sim_python=config["sim_python"],
        policy_python=config["policy_python"],
        checkpoint=config["checkpoint"],
        interactive=True,
        urdf=config["urdf"],
        walk_assets=config["walk_assets"],
        record_analysis=True,
    ).validate()
    with tempfile.TemporaryDirectory(prefix="g1-station-check-") as temporary:
        preflight = subprocess.run(
            [
                config["sim_python"],
                str(Path(config["zerohlm_root"]) / "scripts/start_client.py"),
                "--task",
                "task1",
                "--python",
                config["sim_python"],
                "--output",
                str(Path(temporary) / "episode"),
                "--row-start",
                "0",
                "--row-count",
                "1",
                "--check",
            ],
            cwd=config["zerohlm_root"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    if preflight.returncode:
        raise ValueError(
            "Zero-HLM input validation failed: "
            + (preflight.stderr or preflight.stdout).strip()
        )
    from robots.g1_sim.state_restore import load_prefix

    plan = json.loads(Path(config["plan"]).read_text())
    if plan["eef_steps"] != 120 or plan["waist_steps"] != 80:
        raise ValueError("Expected 120 EEF steps and 80 waist steps for this protocol")
    if not 1 <= len(plan["position_trials"]) + len(plan["waist_trials"]) <= 98:
        raise ValueError("Expected 1..98 independently restored trials")
    positions, waists = len(plan["position_trials"]), len(plan["waist_trials"])
    expected_budget = {
        "max_restores": positions + waists,
        "max_eef_calls": positions + 2 * waists,
        "max_waist_calls": waists,
        "max_control_steps": 120 * positions + 320 * waists,
    }
    if plan["budget"] != expected_budget:
        raise ValueError("Expected collection budget to match the trial counts")
    load_prefix(config["anchor"], plan["frame"])
    if not Path(config["reference_seed"]).is_file():
        raise ValueError("Expected an existing reference seed NPZ")
    plan.update(source=config["anchor"], reference_seed=config["reference_seed"])
    prompt = f"""Collect controller response experience in simulation using ONLY native RPent robot tools.
Use the fixed protocol below. Shell/Python/RPC must never execute robot actions. Do not edit code or databases.
Read the local memory index and inspect tool contracts. The simulator is initially idle: call start_rollout(row=0), then poll get_rollout_status until the interactive simulator is ready. Only then call get_robot_info, observe_current or other live-state tools. Check reference controller, online experience and paired_sft_enabled=false.
For every position trial, restore_to_frame(source=protocol.source, frame=protocol.frame), verify physical_state_matches and controller_targets_match and check the right wrist against start_xyz/quat_wxyz. exact_restore remains false; report this limit.
Inspect robot/tool contracts and current scene geometry. Confirm clearance for the entire target range and waist sweep before motion. Read-only FK/IK is allowed. Stop on invalid geometry, restoration mismatch, fall, guard, error, or out-of-range target; preserve unfinished trials.
For each position trial call right move_eef_to ONCE at xyz/quat_wxyz, steps=120, compensate_tracking=false, reference_seed_path=protocol.reference_seed. Verify replay and seed_vla_queries=0. Never add steps or reach_eef corrections.
For every waist trial independently restore and check the same anchor, then run right move_eef_to at primer_xyz/quat_wxyz (120 steps, compensate_tracking=false, same replay seed); rotate_waist at yaw_deg, roll_deg=0, pitch_deg=0 (80 steps); finally right move_eef_to at goal_xyz/quat_wxyz (120 steps, compensate_tracking=false, same replay seed). Waist rotation must inherit previous_tool reference with seed_vla_queries=0. Preserve actual waist angle, root and both wrist poses. Do not substitute relative goals or additional motion.
Do position trials then waist trials, once each. Keep hands unchanged. No VLA continuation, task completion attempts, SFT export, or public/shared memory writes. Do not execute heldout_validation targets.
Record each tool call, action_directory, record_id, measured pose/error, restore checks and failures in measurements.json under this run's output directory. The numerical tool artifacts are authoritative. Do not read hidden reasoning or unfiltered planner trace files.
Stop_rollout and confirm cleanup_complete, then finish. A clean planner exit does not prove complete collection or improved precision. Collection samples are not validation results.
Protocol:\n{json.dumps(plan, indent=2)}"""
    return plan, prompt


def command(config: dict, output: Path, prompt: str, trials: int) -> list[str]:
    """Build the standard RPent launch command with station-owned output and memory."""
    return [
        sys.executable,
        "-m",
        "rpent.cli.main",
        "--robot",
        "g1_sim",
        "--planner",
        "codex",
        "--model",
        config.get("model", "gpt-6-astra"),
        "--codex-sandbox",
        "read-only",
        "--reasoning-effort",
        "high",
        "--record-trajectory",
        "--max-turns",
        "250",
        "--planner-timeout-s",
        "7200",
        "--sim-timeout-s",
        "3500",
        "--zerohlm-root",
        config["zerohlm_root"],
        "--sim-python",
        config["sim_python"],
        "--policy-python",
        config["policy_python"],
        "--checkpoint",
        config["checkpoint"],
        "--sim-task",
        "task1",
        "--sim-row",
        "0",
        "--sim-interactive",
        "--sim-record-analysis",
        "--sim-urdf",
        config["urdf"],
        "--sim-walk-assets",
        config["walk_assets"],
        "--sim-max-episodes",
        str(trials + 1),
        "--sim-controller-mode",
        "reference",
        "--sim-eef-experience-mode",
        "online",
        "--sim-eef-experience-path",
        config["experience"],
        "--memory-profile",
        "local",
        "--memory-dir",
        str(output / "memory"),
        "--output-dir",
        str(output),
        "--sim-instruction",
        prompt,
    ]


def run(config: dict) -> int:
    """Run one bounded native session and retain its samples in the station ledger."""
    plan, prompt = prepare(config)
    codex = shutil.which(config.get("codex_bin", "codex"))
    if codex is None:
        raise ValueError("Expected an installed and authenticated Codex executable")
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CODEX_BIN=codex)
    with (root / ".collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = root / uuid.uuid4().hex
        output.mkdir()
        memory = output / "memory"
        memory.mkdir()
        (memory / "MEMORY.md").write_text(
            "# Experience collection\n\n"
            "This run has no published task-memory leaves. Follow protocol.json "
            "for the bounded collection plan. Controller response samples are "
            "stored in the configured SQLite ledger; this index contains no "
            "calibration results.\n"
        )
        (output / "protocol.json").write_text(json.dumps(plan, indent=2))
        (output / "requested-task.txt").write_text(prompt)
        receipt = {
            "schema": "g1_experience_station_v1",
            "protocol_sha256": hashlib.sha256(
                json.dumps(plan, sort_keys=True).encode()
            ).hexdigest(),
            "config": config,
            "sft_enabled": False,
        }
        (output / "station.json").write_text(json.dumps(receipt, indent=2))
        trials = len(plan["position_trials"]) + len(plan["waist_trials"])
        status = subprocess.run(
            command(config, output, prompt, trials), env=env, check=False
        ).returncode
        (output / "exit.json").write_text(json.dumps({"returncode": status}))
        return status


def split_plan(plan: dict) -> list[dict]:
    """Keep trial order and horizons while limiting each planner to four trials."""
    trials = [("position_trials", p) for p in plan["position_trials"]] + [
        ("waist_trials", w) for w in plan["waist_trials"]
    ]
    batches = []
    for offset in range(0, len(trials), 4):
        batch = {**plan, "position_trials": [], "waist_trials": []}
        for kind, trial in trials[offset : offset + 4]:
            batch[kind].append(trial)
        positions, waists = len(batch["position_trials"]), len(batch["waist_trials"])
        batch["budget"] = {
            "max_restores": positions + waists,
            "max_eef_calls": positions + 2 * waists,
            "max_waist_calls": waists,
            "max_control_steps": 120 * positions + 320 * waists,
        }
        batches.append(batch)
    return batches


def collection_completion(output: Path, plan: dict) -> dict:
    """Check numerical action and cleanup artifacts before starting another batch."""
    actions = [
        json.loads(path.read_text())
        for path in sorted(output.glob("episodes/*/attempt_*/action_*/result.json"))
    ]
    restores = [
        json.loads(path.read_text())
        for path in output.glob("episodes/*/attempt_*/restore-progress.json")
    ]
    statuses = [
        json.loads(path.read_text()) for path in output.glob("episodes/*/status.json")
    ]
    eef = [action for action in actions if "eef_response" in action]
    waist = [action for action in actions if "eef_response" not in action]
    counts = {
        "max_restores": len(restores),
        "max_eef_calls": len(eef),
        "max_waist_calls": len(waist),
        "max_control_steps": sum(action["executed_steps"] for action in actions),
    }
    checks = {
        "budget_complete": counts == plan["budget"],
        "restores_match": bool(restores)
        and all(
            r.get("done", False)
            and r["current_frame"] == plan["frame"]
            and r["physical_state_matches"]
            and r["controller"]["controller_targets_match"]
            for r in restores
        ),
        "eef_saved": all(
            a["executed_steps"] == 120
            and a["eef_response"]["saved"]
            and a["eef_response"]["eligible"]
            and a["reference_seed_source"] == "replay"
            for a in eef
        ),
        "eef_goals": [a["eef_response"]["desired_xyz"] for a in eef]
        == [p["xyz"] for p in plan["position_trials"]]
        + [
            xyz
            for w in plan["waist_trials"]
            for xyz in (w["primer_xyz"], w["goal_xyz"])
        ]
        and all(
            a["eef_response"]["compensate_tracking"] is False
            and a["eef_response"]["command_xyz"] == a["eef_response"]["desired_xyz"]
            for a in eef
        ),
        "waist_reference": all(
            a["executed_steps"] == 80 and a["reference_seed_source"] == "previous_tool"
            for a in waist
        ),
        "actions_stable": all(
            not a["state"]["fall"]
            and a["state"]["terminal_reason"] != "error"
            and not a["balance"]["stop_reason"]
            and a["seed_vla_queries"] == 0
            for a in actions
        ),
        "cleanup_complete": bool(statuses)
        and all(s.get("cleanup_complete") is True for s in statuses),
    }
    return {"complete": all(checks.values()), "counts": counts, "checks": checks}


def run_batches(config: dict) -> int:
    """Run short native sessions sequentially and stop on incomplete collection."""
    plan, _ = prepare(config)
    batches = split_plan(plan)
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = root / ("queue_" + uuid.uuid4().hex)
        queue.mkdir()
        (queue / "protocol.json").write_text(json.dumps(plan, indent=2))
        progress = {"complete": False, "planned_batches": len(batches), "batches": []}
        for index, batch in enumerate(batches, 1):
            path = queue / f"batch_{index:03}.json"
            path.write_text(json.dumps(batch, indent=2))
            batch_root = queue / f"batch_{index:03}"
            batch_config = {**config, "plan": str(path), "output": str(batch_root)}
            progress["active_batch"] = index
            (queue / "collection.json").write_text(json.dumps(progress, indent=2))
            status = run(batch_config)
            output = next(batch_root.glob("*/station.json")).parent
            result = collection_completion(output, batch)
            progress["batches"].append(
                {"output": str(output), "returncode": status, **result}
            )
            (queue / "collection.json").write_text(json.dumps(progress, indent=2))
            if status or not result["complete"]:
                return status or 2
        progress["complete"] = True
        progress["active_batch"] = None
        (queue / "collection.json").write_text(json.dumps(progress, indent=2))
        return 0


def main() -> None:
    """Check a station configuration or start a bounded native collection run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.prepare_only:
        plan, _ = prepare(config)
        parser.exit(
            message=json.dumps(
                {
                    "ready": True,
                    "gpu_started": False,
                    "trials": len(plan["position_trials"]) + len(plan["waist_trials"]),
                    "planner_sessions": len(split_plan(plan)),
                    "experience": config["experience"],
                },
                indent=2,
            )
            + "\n"
        )
    raise SystemExit(run_batches(config))


if __name__ == "__main__":
    main()

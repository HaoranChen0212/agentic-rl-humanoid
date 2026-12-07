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

"""Contracts for moving numerical experience across independent stations."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from robots.g1_sim import experience_station
from robots.g1_sim.eef_store import merge, snapshot
from robots.g1_sim.experience_station import (
    collection_completion,
    command,
    load_config,
    split_plan,
)


def ledger(path, records):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE responses(id TEXT PRIMARY KEY, signature TEXT, record TEXT)"
        )
        for identifier, signature, value in records:
            payload = {
                "schema": "g1_eef_response_v2",
                "id": identifier,
                "controller_signature": signature,
                "value": value,
            }
            db.execute(
                "INSERT INTO responses VALUES (?, ?, ?)",
                (identifier, signature, json.dumps(payload)),
            )


def test_snapshot_captures_wal_without_overwriting(tmp_path):
    source, output = tmp_path / "source.db", tmp_path / "out.db"
    ledger(source, [("one", "old-controller", 1)])
    with closing(sqlite3.connect(source)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(
            "INSERT INTO responses SELECT 'two', signature, replace(record, 'one', 'two') FROM responses"
        )
        db.commit()
        assert snapshot(source, output)["records"] == 2
    with pytest.raises(FileExistsError):
        snapshot(source, output)


def test_merge_is_idempotent_and_preserves_partitions(tmp_path):
    source, output = tmp_path / "source.db", tmp_path / "out.db"
    ledger(source, [("one", "old-controller", 1), ("two", "new-controller", 2)])
    assert merge(source, output)["inserted"] == 2
    assert merge(source, output)["duplicates"] == 2
    with closing(sqlite3.connect(output)) as db:
        assert db.execute("SELECT signature FROM responses ORDER BY id").fetchall() == [
            ("old-controller",),
            ("new-controller",),
        ]


def test_conflict_rolls_back_whole_merge(tmp_path):
    source, output = tmp_path / "source.db", tmp_path / "out.db"
    ledger(output, [("conflict", "controller", 1)])
    ledger(source, [("new", "controller", 3), ("conflict", "controller", 2)])
    with pytest.raises(ValueError, match="Conflicting"):
        merge(source, output)
    with closing(sqlite3.connect(output)) as db:
        assert db.execute("SELECT id FROM responses").fetchall() == [("conflict",)]


def test_corrupt_identity_is_rejected_before_merge(tmp_path):
    source, output = tmp_path / "source.db", tmp_path / "out.db"
    ledger(source, [("one", "controller", 1)])
    with closing(sqlite3.connect(source)) as db, db:
        db.execute("UPDATE responses SET signature='mismatch'")
    with pytest.raises(ValueError, match="identity"):
        merge(source, output)
    assert not output.exists()


def test_station_paths_and_launch_stay_local(tmp_path):
    template = Path("deployment/g1-experience/station.example.json")
    config_file = tmp_path / "station.json"
    config_file.write_text(template.read_text())
    config = load_config(config_file)
    assert config["experience"] == str(tmp_path / "experience/eef-responses.sqlite3")
    assert config["plan"] == str(tmp_path / "RPent/deployment/g1-experience/plan.json")
    args = command(config, tmp_path / "unique-run", "native tool task", 18)
    for option, value in [
        ("--planner", "codex"),
        ("--sim-max-episodes", "19"),
        ("--memory-profile", "local"),
        ("--sim-eef-experience-mode", "online"),
    ]:
        assert args[args.index(option) + 1] == value
    assert "--sim-paired-sft-dir" not in args
    assert args[args.index("--memory-dir") + 1] == str(tmp_path / "unique-run/memory")


def test_station_preserves_virtual_environment_interpreters(tmp_path):
    template = Path("deployment/g1-experience/station.example.json")
    config_file = tmp_path / "station.json"
    config_file.write_text(template.read_text())
    system_python = tmp_path / "system-python"
    system_python.touch()
    for name in ("zerohlm-sim", "zerohlm-policy"):
        interpreter = tmp_path / "envs" / name / "bin/python"
        interpreter.parent.mkdir(parents=True)
        interpreter.symlink_to(system_python)
    config = load_config(config_file)
    for key, name in (
        ("sim_python", "zerohlm-sim"),
        ("policy_python", "zerohlm-policy"),
    ):
        assert config[key] == str(tmp_path / "envs" / name / "bin/python")
        assert Path(config[key]).is_symlink()


def test_batches_preserve_trial_order_targets_and_total_budget():
    plan = json.loads(Path("deployment/g1-experience/plan.json").read_text())
    batches = split_plan(plan)
    assert len(batches) == 5
    for kind in ("position_trials", "waist_trials"):
        assert [trial for b in batches for trial in b[kind]] == plan[kind]
    for batch in batches:
        assert 1 <= len(batch["position_trials"]) + len(batch["waist_trials"]) <= 4
        assert batch["eef_steps"] == 120
        assert batch["waist_steps"] == 80
        assert batch["held_out_validation"] == plan["held_out_validation"]
    for key, value in plan["budget"].items():
        assert sum(batch["budget"][key] for batch in batches) == value


def test_completion_requires_recorded_steps_goals_restore_and_cleanup(tmp_path):
    goal = [0.1, 0.2, 1.0]
    plan = {
        "frame": 350,
        "position_trials": [{"xyz": goal}],
        "waist_trials": [],
        "budget": {
            "max_restores": 1,
            "max_eef_calls": 1,
            "max_waist_calls": 0,
            "max_control_steps": 120,
        },
    }
    episode = tmp_path / "episodes/episode_0001"
    attempt = episode / "attempt_0002"
    action = attempt / "action_000350/result.json"
    action.parent.mkdir(parents=True)
    (episode / "status.json").write_text('{"cleanup_complete": true}')
    restore = attempt / "restore-progress.json"
    restore.write_text('{"current_frame": 0}')
    result = {
        "executed_steps": 120,
        "eef_response": {
            "saved": True,
            "eligible": True,
            "desired_xyz": goal,
            "command_xyz": goal,
            "compensate_tracking": False,
        },
        "reference_seed_source": "replay",
        "seed_vla_queries": 0,
        "state": {"fall": False, "terminal_reason": None},
        "balance": {"stop_reason": None},
    }
    action.write_text(json.dumps(result))
    assert not collection_completion(tmp_path, plan)["complete"]
    restore.write_text(
        json.dumps(
            {
                "done": True,
                "current_frame": 350,
                "physical_state_matches": True,
                "controller": {"controller_targets_match": True},
            }
        )
    )
    assert collection_completion(tmp_path, plan)["complete"]
    result["executed_steps"] = 119
    action.write_text(json.dumps(result))
    assert not collection_completion(tmp_path, plan)["complete"]
    result["executed_steps"] = 120
    result["eef_response"]["desired_xyz"] = [0.2, 0.2, 1.0]
    action.write_text(json.dumps(result))
    assert not collection_completion(tmp_path, plan)["complete"]
    action.write_text(
        json.dumps(
            {**result, "eef_response": {**result["eef_response"], "desired_xyz": goal}}
        )
    )
    (episode / "status.json").write_text('{"cleanup_complete": false}')
    assert not collection_completion(tmp_path, plan)["complete"]


def test_clean_planner_exit_without_samples_stops_queue(tmp_path, monkeypatch):
    config_path = tmp_path / "station.json"
    config_path.write_text(
        Path("deployment/g1-experience/station.example.json").read_text()
    )
    config = load_config(config_path)
    plan = json.loads(Path("deployment/g1-experience/plan.json").read_text())
    monkeypatch.setattr(
        experience_station,
        "prepare",
        lambda c: (json.loads(Path(c["plan"]).read_text()), "native collection"),
    )
    Path(config["plan"]).parent.mkdir(parents=True)
    Path(config["plan"]).write_text(json.dumps(plan))
    monkeypatch.setattr(experience_station.shutil, "which", lambda _: "/bin/true")
    monkeypatch.setattr(
        experience_station.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0),
    )
    assert experience_station.run_batches(config) == 2
    queue = next(Path(config["output"]).glob("queue_*"))
    progress = json.loads((queue / "collection.json").read_text())
    assert not progress["complete"]
    assert progress["planned_batches"] == 5
    assert len(progress["batches"]) == 1
    assert progress["batches"][0]["returncode"] == 0
    assert not progress["batches"][0]["complete"]
    assert not (queue / "batch_002.json").exists()

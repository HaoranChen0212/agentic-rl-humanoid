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

import pytest

from robots.g1_sim.eef_store import merge, snapshot
from robots.g1_sim.experience_station import command, load_config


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

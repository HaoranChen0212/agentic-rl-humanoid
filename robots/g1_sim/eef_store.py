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

"""Snapshot and merge EEF ledgers without overwriting another station's samples."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def _rows(db: sqlite3.Connection) -> list[tuple[str, str, str]]:
    if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
        raise ValueError("Expected an intact EEF SQLite ledger")
    rows = db.execute(
        "SELECT id, signature, record FROM responses ORDER BY rowid"
    ).fetchall()
    for identifier, signature, payload in rows:
        record = json.loads(payload)
        if (record["id"], record["controller_signature"]) != (identifier, signature):
            raise ValueError("EEF record identity differs from its database row")
        if record["schema"] != "g1_eef_response_v2":
            raise ValueError("Expected g1_eef_response_v2 records")
        json.dumps(record, allow_nan=False)
    return rows


def snapshot(source: Path, destination: Path) -> dict:
    """Save a consistent SQLite backup to a new file, including committed WAL data."""
    source, destination = source.resolve(), destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb"):
        pass
    try:
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
            with closing(sqlite3.connect(destination)) as dst:
                src.backup(dst)
                rows = _rows(dst)
    except Exception:
        destination.unlink()
        raise
    return {
        "path": str(destination),
        "records": len(rows),
        "signatures": sorted({r[1] for r in rows}),
    }


def merge(source: Path, destination: Path) -> dict:
    """Merge records atomically; preserve signatures and reject conflicting identities."""
    source, destination = source.resolve(), destination.resolve()
    if source == destination:
        raise ValueError("Expected distinct source and destination ledgers")
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
        rows = _rows(src)
    destination.parent.mkdir(parents=True, exist_ok=True)
    inserted = 0
    with closing(sqlite3.connect(destination, timeout=30)) as dst, dst:
        dst.execute("BEGIN IMMEDIATE")
        dst.execute(
            "CREATE TABLE IF NOT EXISTS responses (id TEXT PRIMARY KEY, signature TEXT NOT NULL, record TEXT NOT NULL)"
        )
        dst.execute(
            "CREATE INDEX IF NOT EXISTS response_signature ON responses(signature)"
        )
        _rows(dst)
        for identifier, signature, payload in rows:
            old = dst.execute(
                "SELECT signature, record FROM responses WHERE id=?", (identifier,)
            ).fetchone()
            if old is not None:
                if old[0] != signature or json.loads(old[1]) != json.loads(payload):
                    raise ValueError(f"Conflicting EEF response: {identifier}")
                continue
            dst.execute(
                "INSERT INTO responses VALUES (?, ?, ?)",
                (identifier, signature, payload),
            )
            inserted += 1
    return {
        "inserted": inserted,
        "duplicates": len(rows) - inserted,
        "signatures": sorted({r[1] for r in rows}),
    }


def main() -> None:
    """Export or merge a station's numerical experience ledger."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("snapshot", "merge"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = {"snapshot": snapshot, "merge": merge}[args.operation](
        args.source, args.destination
    )
    parser.exit(message=json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

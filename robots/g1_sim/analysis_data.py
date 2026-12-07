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

"""Load Task1 demonstrations and recorded simulation attempts with explicit provenance."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

JOINTS = (
    [
        f"{side}_{part}_joint"
        for side in ("left", "right")
        for part in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
    ]
    + [f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")]
    + [
        f"{side}_{part}_joint"
        for side in ("left", "right")
        for part in (
            "hip_pitch",
            "hip_roll",
            "hip_yaw",
            "knee",
            "ankle_pitch",
            "ankle_roll",
        )
    ]
)
FEATURE_NAMES = JOINTS + ["left_hand", "right_hand"]
TASK_PROMPT = "walk to the table, pick up the object and put it to the basket"


@dataclass
class Episode:
    """One time-aligned trajectory; absent geometry stays absent."""

    source: Path
    kind: str
    fps: float
    steps: np.ndarray
    features: np.ndarray
    states: list[dict]
    metadata: dict
    outcome: bool | None
    terminal: str | None
    videos: list[str]
    warnings: list[str]

    def window(self, start: int, end: int) -> np.ndarray:
        """Select an inclusive control-frame window."""
        if start < int(self.steps[0]) or end > int(self.steps[-1]) or end <= start:
            raise ValueError(
                f"Expected increasing window within {self.steps[0]}..{self.steps[-1]}"
            )
        return np.flatnonzero((self.steps >= start) & (self.steps <= end))


def read_json(path: Path) -> dict:
    """Read a JSON artifact."""
    return json.loads(path.read_text())


def fingerprint(path: Path) -> dict:
    """Identify a source file by content, without following arbitrary artifact links."""
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def load_episode(source: str | Path) -> Episode:
    """Load one Task1 Parquet demonstration or one completed/paused attempt directory."""
    path = Path(source).expanduser().resolve()
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        root = path.parents[2]
        info = read_json(root / "meta/info.json")
        tasks = [
            json.loads(line)["task"]
            for line in (root / "meta/tasks.jsonl").read_text().splitlines()
        ]
        if tasks != [TASK_PROMPT] or info["features"]["observation.state"]["shape"] != [
            34
        ]:
            raise ValueError("Expected Task1 34-dimensional LeRobot demonstrations")
        table = pq.read_table(path)
        state = np.asarray(table["observation.state"].to_pylist(), dtype=float)
        action = np.asarray(table["action"].to_pylist(), dtype=float)
        if state.ndim != 2 or state.shape[1] != 34 or action.shape != (len(state), 66):
            raise ValueError("Expected state Nx34 and action Nx66")
        steps = np.asarray(table["frame_index"].to_pylist(), dtype=int)
        fps = float(info["fps"])
        timestamps = np.asarray(table["timestamp"].to_pylist())
        if not np.allclose(timestamps, steps / fps, atol=1e-4):
            raise ValueError("Demo frame indices and timestamps disagree")
        features = state[:, list(range(14)) + list(range(16, 31)) + [14, 15]]
        video = (
            root
            / "videos"
            / path.parent.name
            / "observation.images.cam_high"
            / (path.stem + ".mp4")
        )
        metadata = {
            "task": "task1",
            "source": fingerprint(path),
            "demo_episode": int(table["episode_index"][0].as_py()),
            "reference_label": "demonstration_unverified",
        }
        episode = Episode(
            path,
            "demonstration",
            fps,
            steps,
            features,
            [],
            metadata,
            None,
            None,
            [str(video)] if video.exists() else [],
            [
                "No object/base world poses or contact measurements; demonstration success is unverified."
            ],
        )
    else:
        metadata = read_json(path / "analysis-meta.json")
        if metadata["schema"] != "g1_task1_analysis_v1" or metadata["task"] != "task1":
            raise ValueError("Expected g1_task1_analysis_v1 Task1 attempt")
        records_path = path / "trajectory.jsonl"
        records = [json.loads(line) for line in records_path.read_text().splitlines()]
        if not records:
            raise ValueError("Expected at least an initial trajectory state")
        restored_path = path / "restored-state.json"
        progress_path = path / "restore-progress.json"
        restored = None
        has_replay = any(
            (r.get("action") or {}).get("kind") == "replay" for r in records
        )
        if has_replay or restored_path.exists() or progress_path.exists():
            if not restored_path.exists() or not progress_path.exists():
                raise ValueError(
                    "Expected restored-state.json and restore-progress.json for replay analysis"
                )
            restored = read_json(restored_path)
            progress = read_json(progress_path)
            frame = restored["steps"]
            if (
                not progress["done"]
                or progress["physical_state_matches"] is not True
                or not progress.get("controller")
                or progress["controller"]["controller_targets_match"] is not True
                or progress["target_frame"] != frame
                or progress["current_frame"] != frame
                or not 0 <= frame < len(records)
                or any(r["state"]["steps"] != i for i, r in enumerate(records))
                or any(
                    (r.get("action") or {}).get("kind") != "replay"
                    for r in records[1 : frame + 1]
                )
                or any(
                    (r.get("action") or {}).get("kind") == "replay"
                    for r in records[frame + 1 :]
                )
            ):
                raise ValueError(
                    "Expected a verified restoration followed by a contiguous continuation"
                )
            metadata = {
                **metadata,
                "restoration": {
                    "aligned_state": fingerprint(restored_path),
                    "restore_checks": fingerprint(progress_path),
                    "source": progress["source"],
                    "source_sha256": progress["source_sha256"],
                    "start_frame": frame,
                    "excluded_replay_frames": frame,
                    "scope": "post_alignment_continuation",
                },
            }
            records = [{"state": restored, "action": None}] + records[frame + 1 :]
        states = [record["state"] for record in records]
        steps = np.asarray([s["steps"] for s in states], dtype=int)
        features = np.asarray(
            [
                [s["joint_positions"][j] for j in JOINTS]
                + [s["hand_commands"][side] for side in ("left", "right")]
                for s in states
            ],
            dtype=float,
        )
        last = states[-1]
        warnings = []
        if restored is not None:
            warnings.append(
                "Analysis starts at the aligned restore state; the replay prefix is excluded. Keep this continuation separate from native-policy baselines."
            )
        if last["native_success"] is None:
            warnings.append(
                "Censored/ongoing attempt: no native terminal outcome; do not label as failure."
            )
        if any((r.get("action") or {}).get("kind") == "correction" for r in records):
            warnings.append(
                "Contains interventions; keep separate from unmodified-policy baselines."
            )
        if not all("rigid_states" in s and "wrist_poses" in s for s in states):
            raise ValueError(
                "Expected rigid and wrist states in every trajectory frame"
            )
        metadata = {**metadata, "trajectory": fingerprint(records_path)}
        episode = Episode(
            path,
            "rollout",
            float(metadata["control_hz"]),
            steps,
            features,
            states,
            metadata,
            last["native_success"],
            last["terminal_reason"],
            [str(p) for p in sorted(path.rglob("*.mp4"))],
            warnings,
        )
    if len(episode.steps) == 0 or not np.array_equal(
        np.diff(episode.steps), np.ones(len(episode.steps) - 1)
    ):
        raise ValueError("Expected contiguous, unique, increasing frame indices")
    if not np.isfinite(episode.features).all() or not 0 < episode.fps <= 1000:
        raise ValueError("Expected finite features and a positive control rate")
    if episode.states:
        for state in episode.states:
            values = list(state["root_pose"]) + list(state["root_velocity"])
            for value in state["rigid_states"].values():
                values.extend(value)
            for value in state["wrist_poses"].values():
                values.extend(value)
            if not np.isfinite(values).all():
                raise ValueError(
                    "Nonfinite simulation state; trajectory requires explicit corruption review"
                )
    return episode


def inspect_episode(source: str) -> dict:
    """Summarize provenance, completeness, outcome, and available evidence."""
    episode = load_episode(source)
    return {
        "source": str(episode.source),
        "kind": episode.kind,
        "frames": len(episode.steps),
        "frame_range": [int(episode.steps[0]), int(episode.steps[-1])],
        "duration_s": float((episode.steps[-1] - episode.steps[0]) / episode.fps),
        "fps": episode.fps,
        "native_success": episode.outcome,
        "terminal_reason": episode.terminal,
        "world_geometry": bool(episode.states),
        "contacts_measured": False,
        "videos": episode.videos,
        "metadata": episode.metadata,
        "warnings": episode.warnings,
    }

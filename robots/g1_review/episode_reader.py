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

"""Read immutable G1 rollout bundles without loading model trace pickles."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import imageio.v3 as iio
import numpy as np

SCHEMA = "g1_real_rl_episode_bundle_v1"


def _inside(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes data directory: {relative}")
    return path


def output_outside_data(root: Path, output: Path) -> Path:
    """Resolve an output directory and reject overlap with the source data."""
    output = output.expanduser().resolve()
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("Output directory must not overlap the rollout data root")
    return output


def _page(offset: int, limit: int, maximum: int) -> None:
    if offset < 0 or not 1 <= limit <= maximum:
        raise ValueError(f"Expected offset >= 0 and limit in [1, {maximum}]")


class EpisodeReader:
    """Read one round containing episode_NNNN directories.

    Args:
        root: Directory containing exported episode bundles.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Data root must be a directory containing episodes")

    def manifest(self, episode: str) -> tuple[Path, dict[str, Any]]:
        """Read and validate the selected episode manifest."""
        if re.fullmatch(r"episode_[0-9]+", episode) is None:
            raise ValueError("Expected an episode directory name such as episode_0011")
        folder = _inside(self.root, episode)
        manifest = _inside(folder, "episode.json")
        data = json.loads(manifest.read_text())
        if data.get("schema") != SCHEMA:
            raise ValueError(f"Expected schema {SCHEMA}, found {data.get('schema')!r}")
        return folder, data

    def list_episodes(
        self, outcome: str = "all", offset: int = 0, limit: int = 20
    ) -> dict[str, Any]:
        """List episode labels and data quality flags with bounded pagination."""
        _page(offset, limit, 100)
        if outcome not in {"all", "success", "failure"}:
            raise ValueError("Expected outcome all, success, or failure")
        rows = []
        errors = []
        for path in sorted(self.root.glob("episode_*/episode.json")):
            name = path.parent.name
            try:
                _, m = self.manifest(name)
            except (ValueError, OSError) as exc:
                errors.append({"episode": name, "error": str(exc)})
                continue
            e = m["episode"]
            if outcome != "all" and e.get("outcome") != outcome:
                continue
            rows.append(
                {
                    "episode": name,
                    "episode_id": m["episode_id"],
                    "outcome": e.get("outcome"),
                    "complete": m.get("complete"),
                    "invalid_reasons": e.get("invalid_reasons", []),
                    "training_ready": m.get("training_ready"),
                    "checkpoint_identity": m.get("checkpoint_identity"),
                    "duration_s": e["end_monotonic"] - e["start_monotonic"],
                }
            )
        return {
            "total": len(rows),
            "episodes": rows[offset : offset + limit],
            "next_offset": offset + limit if offset + limit < len(rows) else None,
            "invalid_bundle_count": len(errors),
            "invalid_bundles": errors[:20],
        }

    def describe_episode(
        self, episode: str, offset: int = 0, limit: int = 20
    ) -> dict[str, Any]:
        """Read metadata and a page of request references in recording order."""
        _page(offset, limit, 100)
        _, m = self.manifest(episode)
        requests = list(m["requests"].items())
        fields = (
            "schema",
            "complete",
            "episode_id",
            "run_id",
            "group_id",
            "episode",
            "sampler",
            "training_ready",
            "training_blockers",
            "checkpoint_identity",
        )
        return {
            **{key: m.get(key) for key in fields},
            "episode_name": episode,
            "request_count": len(requests),
            "requests": [
                {"request_key": key, **ref}
                for key, ref in requests[offset : offset + limit]
            ],
            "next_offset": offset + limit if offset + limit < len(requests) else None,
            "execution_note": "executed is the recorder label; inspect sent_frame events for sent actions. Feedback is not a consumed-command acknowledgement.",
        }

    def inspect_request(
        self,
        episode: str,
        request_key: str,
        action_start: int = 0,
        action_count: int = 1,
    ) -> tuple[dict[str, Any], bytes]:
        """Read the camera frame, state, and bounded action slices for a request."""
        _page(action_start, action_count, 4)
        folder, m = self.manifest(episode)
        ref = m["requests"][request_key]
        path = _inside(folder, ref["observation"])
        with np.load(path, allow_pickle=False) as archive:
            scalar_keys = (
                "request/prompt",
                "request/request_id",
                "request/generation",
                "request/observation_tick",
                "request/planned_switch_tick",
                "request/created_monotonic",
                "observation/timestamps",
                "inference_started_monotonic",
                "inference_finished_monotonic",
                "policy_info/rtc_applied",
                "policy_info/postfsq",
                "policy_info/hard_close",
                "error",
            )
            metadata = {k: archive[k].tolist() for k in scalar_keys if k in archive}
            states = {
                k: archive[k].tolist()
                for k in archive.files
                if k.startswith("observation/state/")
            }
            actions = {}
            for key in archive.files:
                if not key.startswith(
                    ("policy_info/raw_decoded_action/", "postprocessed_actions/")
                ):
                    continue
                array = archive[key]
                steps = (
                    array[0]
                    if key.startswith("policy_info/raw_decoded_action/")
                    else array
                )
                if action_start >= len(steps):
                    raise ValueError(
                        f"action_start {action_start} exceeds {key} horizon {len(steps)}"
                    )
                actions[key] = {
                    "shape": list(array.shape),
                    "start": action_start,
                    "values": steps[
                        action_start : action_start + action_count
                    ].tolist(),
                }
            image = archive["observation/video/ego_view"]
            if (
                image.ndim != 5
                or image.shape[:2] != (1, 1)
                or image.shape[-1] != 3
                or image.dtype != np.uint8
            ):
                raise ValueError(
                    f"Expected uint8 ego image [1, 1, H, W, 3], found {image.shape} {image.dtype}"
                )
            png = iio.imwrite("<bytes>", image[0, 0], extension=".png")
        return {
            "episode": episode,
            "request_key": request_key,
            "reference": ref,
            "metadata": metadata,
            "observed_state": states,
            "actions": actions,
            "trace_present": bool(ref.get("trace"))
            and _inside(folder, ref["trace"]).is_file(),
            "timestamp_note": "observation/timestamps is preserved from the recording; it is not inference start time. Monotonic clocks are comparable only within the same run.",
            "action_note": "These are predicted and postprocessed chunks, not proof of execution. SONIC tokens are latent commands, not joint positions.",
        }, png

    def read_events(
        self,
        episode: str,
        kind: str = "sent_frame",
        request_key: str = "",
        offset: int = 0,
        limit: int = 3,
    ) -> dict[str, Any]:
        """Read event rows preserving command, feedback, and timestamp fields."""
        _page(offset, limit, 4)
        folder, _ = self.manifest(episode)
        counts: Counter[str] = Counter()
        rows = []
        matched = 0
        with _inside(folder, "events.jsonl").open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                counts[row["kind"]] += 1
                if kind != "all" and row["kind"] != kind:
                    continue
                if request_key and row.get("request_key") != request_key:
                    continue
                if offset <= matched < offset + limit:
                    rows.append(row)
                matched += 1
        return {
            "episode": episode,
            "kind_counts": dict(counts),
            "matched": matched,
            "consumption_verified": False,
            "events": rows,
            "next_offset": offset + limit if offset + limit < matched else None,
            "evidence_note": "sent_frame records a sent command and nearby feedback. It does not establish which command the low-level controller consumed.",
        }

    def verify_episode(self, episode: str) -> dict[str, Any]:
        """Check size and SHA-256 for every file listed in the bundle manifest."""
        folder, m = self.manifest(episode)
        failures = []
        for name, expected in m["files"].items():
            try:
                path = _inside(folder, name)
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                if (
                    path.stat().st_size != expected["size"]
                    or digest.hexdigest() != expected["sha256"]
                ):
                    failures.append({"file": name, "error": "size or SHA-256 mismatch"})
            except (ValueError, OSError) as exc:
                failures.append({"file": name, "error": str(exc)})
        return {
            "episode": episode,
            "checked_files": len(m["files"]),
            "manifest_files_valid": bool(m["files"]) and not failures,
            "failure_count": len(failures),
            "failures": failures[:20],
            "complete": m.get("complete"),
            "training_ready": m.get("training_ready"),
            "scope": "Manifest-listed file integrity only; no task-success or RL-readiness claim.",
        }

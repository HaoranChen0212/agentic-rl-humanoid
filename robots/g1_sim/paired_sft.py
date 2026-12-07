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

"""Opt-in, synchronized LeRobot success episodes paired with an immutable failure."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from robots.g1_sim.channel import write_json

STATE_KEYS = (
    "left_q",
    "right_q",
    "left_hand_gripper",
    "right_hand_gripper",
    "waist",
    "left_leg",
    "right_leg",
    "projected_gravity",
)
VIDEO_KEY = "observation.images.cam_high"


def digest(path: Path) -> str:
    """Hash a recorded file without loading video bytes into memory."""
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def validate_template(template: Path) -> dict:
    """Accept the original Task1 50 Hz, 34-state, 66-action LeRobot contract."""
    info = json.loads((template / "meta/info.json").read_text())
    modality = json.loads((template / "meta/modality.json").read_text())
    features = info["features"]
    if (
        info["codebase_version"] != "v2.1"
        or info["fps"] != 50
        or features["observation.state"]["shape"] != [34]
        or features["action"]["shape"] != [66]
        or features[VIDEO_KEY]["shape"] != [480, 640, 3]
        or features["observation.state"]["dtype"] != "float32"
        or features["action"]["dtype"] != "float32"
        or modality["action"]["sonic_token"]
        != {"start": 0, "end": 64, "original_key": "action"}
    ):
        raise ValueError(
            "Expected Task1 LeRobot v2.1 with 50 Hz, state 34, action 66 and RGB 640x480"
        )
    start = 0
    for key, size in zip(STATE_KEYS, (7, 7, 1, 1, 3, 6, 6, 3), strict=True):
        if modality["state"][key] != {
            "start": start,
            "end": start + size,
            "original_key": "observation.state",
        }:
            raise ValueError(f"Unexpected Task1 state order for {key}")
        start += size
    for key, start in (("left_hand_gripper", 64), ("right_hand_gripper", 65)):
        if modality["action"][key] != {
            "start": start,
            "end": start + 1,
            "original_key": "action",
        }:
            raise ValueError(f"Unexpected Task1 action order for {key}")
    if modality["video"]["ego_view"]["original_key"] != VIDEO_KEY:
        raise ValueError("Expected the original ego_view camera mapping")
    return info


def capture_observation(session: object) -> tuple[np.ndarray, np.ndarray]:
    """Capture the same unnormalized state and RGB source used by VLA inference."""
    from evaluation_runtime import build_gr00t_observation_env

    session.adapter.refresh_eval_head_camera(session.args, session.runtime)
    obs, frame = build_gr00t_observation_env(
        session.runtime["env"],
        session.gs,
        session.runtime["robot"],
        session.runtime["sim_joint_names"],
        session.runtime["joint_limits"],
        session.modalities,
        session.args.task_description,
        session.slot.env_id,
        (session.slot.left_hand_state_open01, session.slot.right_hand_state_open01)
        if session.args.gripper_state_source == "command_binary"
        else None,
        session.adapter,
    )
    state = np.concatenate([obs["state"][key][0, 0] for key in STATE_KEYS]).astype(
        np.float32
    )
    return state, np.asarray(frame, dtype=np.uint8).copy()


def applied_action(session: object) -> np.ndarray:
    """Record the token and hand commands that the native adapter will execute."""
    from evaluation_runtime import binarize_right_gripper

    chunk, i = session.slot.chunk, session.slot.chunk_pos
    return np.r_[
        chunk.token[0, i],
        np.clip(chunk.left_hand_gripper[0, i, 0], 0, 1),
        binarize_right_gripper(float(chunk.right_hand_gripper[0, i, 0])),
    ].astype(np.float32)


def _stats(array: np.ndarray) -> dict:
    values = np.asarray(array, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    return {
        **{
            key: fn(values, axis=0).tolist()
            for key, fn in (
                ("min", np.min),
                ("max", np.max),
                ("mean", np.mean),
                ("std", np.std),
            )
        },
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
        "count": [len(values)],
    }


class PairedSFTRecorder:
    """Stage dense pre-action observations and publish only finalized native success."""

    def __init__(
        self,
        output: Path,
        template: Path,
        attempt: Path,
        recovery: dict,
        task: str,
        control_hz: float,
    ) -> None:
        self.info = validate_template(template)
        importlib.import_module("pyarrow.parquet")

        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            raise ValueError("Paired SFT recording requires ffmpeg and ffprobe")
        tasks = [
            json.loads(line)["task"]
            for line in (template / "meta/tasks.jsonl").read_text().splitlines()
        ]
        if tasks != [task]:
            raise ValueError("Expected the original single Task1 training instruction")
        if control_hz != self.info["fps"]:
            raise ValueError("Training and control frequency must both be 50 Hz")
        source = Path(recovery["source"]).resolve()
        source_hash = digest(source / "trajectory.jsonl")
        marker = json.loads((source / "recording-complete.json").read_text())
        source_end = json.loads((source / "end-state.json").read_text())
        if (
            source_hash != recovery["source_sha256"]
            or not marker["finalized"]
            or source_end["native_success"] is not False
        ):
            raise ValueError(
                "Expected the unchanged, finalized original failed rollout"
            )
        self.output, self.template, self.attempt = output, template, attempt
        self.recovery, self.task = dict(recovery), task
        self.first_step = int(recovery["frame"])
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.owners: list[str] = []
        self.result: dict | None = None
        self.process: subprocess.Popen | None = None
        self.staging: Path | None = None
        self.source = {
            "path": str(source),
            "trajectory_sha256": source_hash,
            "restore_frame": self.first_step,
            "restoration": {
                key: recovery[key]
                for key in (
                    "exact_restore",
                    "physical_state_matches",
                    "controller_targets_match",
                )
            },
            "native_success": False,
            "video_sha256": {
                str(p.relative_to(source)): digest(p)
                for p in sorted(source.glob("videos/**/*.mp4"))
            },
        }
        self.pair_id = hashlib.sha256(
            f"{source_hash}:{self.first_step}:{attempt.resolve()}".encode()
        ).hexdigest()[:24]

    def append(
        self,
        step: int,
        state: np.ndarray,
        action: np.ndarray,
        rgb: np.ndarray,
        owner: str,
    ) -> None:
        """Append one executed action with its synchronized preceding observation."""
        if self.result is not None:
            raise ValueError("Cannot append to a finalized training episode")
        if step != self.first_step + len(self.states):
            raise ValueError("Expected contiguous pre-action control steps")
        state, action = np.asarray(state, np.float32), np.asarray(action, np.float32)
        if (
            state.shape != (34,)
            or action.shape != (66,)
            or not np.isfinite(state).all()
            or not np.isfinite(action).all()
            or rgb.shape != (480, 640, 3)
            or rgb.dtype != np.uint8
        ):
            raise ValueError(
                "Expected finite state[34], action[66] and uint8 RGB[480,640,3]"
            )
        if not np.all((action[-2:] >= 0) & (action[-2:] <= 1)) or action[-1] not in (
            0,
            1,
        ):
            raise ValueError(
                "Expected applied hand commands in [0,1] and a binary right hand"
            )
        if owner not in {"policy", "sonic_reference_tracking"}:
            raise ValueError(
                "Paired SFT requires native SONIC without downstream overrides"
            )
        if self.process is None:
            staging_root = self.output / ".staging"
            staging_root.mkdir(parents=True, exist_ok=True)
            self.staging = Path(
                tempfile.mkdtemp(prefix=self.pair_id + "-", dir=staging_root)
            )
            video = self.staging / "videos/chunk-000" / VIDEO_KEY / "episode_000000.mp4"
            video.parent.mkdir(parents=True)
            self.process = subprocess.Popen(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "640x480",
                    "-r",
                    "50",
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-preset",
                    "fast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(video),
                ],
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        self.process.stdin.write(rgb.tobytes())
        self.states.append(state.copy())
        self.actions.append(action.copy())
        self.owners.append(owner)

    def discard(self) -> None:
        """Remove owned staging data for failed or interrupted attempts."""
        if self.process is not None:
            self.process.stdin.close()
            error = self.process.stderr.read().decode()
            code = self.process.wait()
            self.process.stderr.close()
            self.process = None
            if code:
                raise RuntimeError(f"Training video encoder failed ({code}): {error}")
        if self.staging is not None and self.staging.exists():
            shutil.rmtree(self.staging)
        self.states.clear()
        self.actions.clear()
        self.owners.clear()

    def finalize(self, native_success: bool, final_state: dict) -> dict:
        """Validate and atomically publish one independent LeRobot success dataset."""
        if self.result is not None:
            return self.result
        if native_success is not True:
            self.discard()
            self.result = {"status": "discarded", "reason": "native_success_false"}
            return self.result
        if not self.states or final_state["steps"] != self.first_step + len(
            self.states
        ):
            raise ValueError(
                "Expected a complete captured suffix ending at the final state"
            )
        self.process.stdin.close()
        error = self.process.stderr.read().decode()
        code = self.process.wait()
        self.process.stderr.close()
        self.process = None
        if code:
            raise RuntimeError(f"Training video encoder failed ({code}): {error}")
        if (
            digest(Path(self.source["path"]) / "trajectory.jsonl")
            != self.source["trajectory_sha256"]
        ):
            raise ValueError(
                "Original failure changed while recording its paired success"
            )
        import pyarrow as pa
        import pyarrow.parquet as pq

        n = len(self.states)
        arrays = {
            "observation.state": np.stack(self.states),
            "action": np.stack(self.actions),
            "timestamp": np.arange(n, dtype=np.float32) / np.float32(50),
            "frame_index": np.arange(n, dtype=np.int64),
            "episode_index": np.zeros(n, dtype=np.int64),
            "index": np.arange(n, dtype=np.int64),
            "task_index": np.zeros(n, dtype=np.int64),
        }
        table = pa.table(
            {
                key: pa.array(
                    value.tolist(),
                    type=pa.list_(pa.float32())
                    if value.ndim == 2
                    else pa.float32()
                    if key == "timestamp"
                    else pa.int64(),
                )
                for key, value in arrays.items()
            }
        )
        data = self.staging / "data/chunk-000/episode_000000.parquet"
        data.parent.mkdir(parents=True)
        pq.write_table(table, data)
        meta = self.staging / "meta"
        meta.mkdir()
        info = copy.deepcopy(self.info)
        info.update(
            total_episodes=1,
            total_frames=n,
            total_tasks=1,
            total_videos=1,
            total_chunks=1,
            splits={"train": "0:1"},
        )
        info["features"][VIDEO_KEY]["info"].update(
            {"video.codec": "h264", "video.fps": 50, "video.pix_fmt": "yuv420p"}
        )
        write_json(meta / "info.json", info)
        shutil.copyfile(self.template / "meta/modality.json", meta / "modality.json")
        stats = {key: _stats(value) for key, value in arrays.items()}
        write_json(meta / "stats.json", stats)
        for name, row in (
            ("tasks.jsonl", {"task_index": 0, "task": self.task}),
            ("episodes.jsonl", {"episode_index": 0, "tasks": [self.task], "length": n}),
            ("episodes_stats.jsonl", {"episode_index": 0, "stats": stats}),
        ):
            (meta / name).write_text(json.dumps(row, allow_nan=False) + "\n")
        segments = []
        for i, owner in enumerate(self.owners):
            if not segments or segments[-1]["control_mode"] != owner:
                segments.append(
                    {
                        "start_frame": i,
                        "end_frame_exclusive": i + 1,
                        "control_mode": owner,
                    }
                )
            else:
                segments[-1]["end_frame_exclusive"] = i + 1
        video = self.staging / "videos/chunk-000" / VIDEO_KEY / "episode_000000.mp4"
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name,width,height,avg_frame_rate,nb_frames",
                    "-of",
                    "json",
                    str(video),
                ],
                text=True,
            )
        )["streams"][0]
        if (
            int(probe["nb_frames"]) != n
            or probe["avg_frame_rate"] != "50/1"
            or probe["codec_name"] != "h264"
            or (probe["width"], probe["height"]) != (640, 480)
        ):
            raise ValueError(
                f"Training video does not match synchronized rows: {probe}"
            )
        subprocess.run(
            ["ffmpeg", "-v", "error", "-xerror", "-i", str(video), "-f", "null", "-"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        pair = {
            "schema": "g1_paired_sft_v1",
            "pair_id": self.pair_id,
            "failure": self.source,
            "success": {
                "attempt_path": str(self.attempt.resolve()),
                "trajectory_sha256": digest(self.attempt / "trajectory.jsonl"),
                "native_success": True,
                "post_success": final_state.get("post_success"),
                "source_control_steps": [self.first_step, final_state["steps"]],
                "episode_index": 0,
                "frames": n,
                "segments": segments,
            },
            "template": {
                "path": str(self.template),
                "info_sha256": digest(self.template / "meta/info.json"),
                "modality_sha256": digest(self.template / "meta/modality.json"),
            },
            "alignment": "RGB and state at t, action applied over t to t+1; recovery prefix excluded",
            "hand_action_semantics": "Applied left command clipped to [0,1]; applied right command after native binarization",
            "normalization": "Unnormalized float32; statistics recomputed from this episode",
            "files": {
                str(p.relative_to(self.staging)): digest(p)
                for p in sorted(self.staging.rglob("*"))
                if p.is_file()
            },
            "training_ready": n >= 40,
            "training_action_horizon": 40,
            "valid_training_windows": max(0, n - 39),
        }
        write_json(self.staging / "pair.json", pair)
        target = self.output / self.pair_id
        if target.exists():
            raise FileExistsError(f"Paired dataset already exists: {target}")
        os.rename(self.staging, target)
        self.staging = None
        self.result = {
            "status": "saved",
            "path": str(target),
            "pair_id": self.pair_id,
            "frames": n,
            "training_ready": n >= 40,
            "training_action_horizon": 40,
            "valid_training_windows": max(0, n - 39),
        }
        self.states.clear()
        self.actions.clear()
        self.owners.clear()
        return self.result

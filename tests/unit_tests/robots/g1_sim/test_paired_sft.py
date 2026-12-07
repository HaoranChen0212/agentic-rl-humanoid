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

"""Exercise actual video/Parquet export, native success gating and source pairing."""

import json
import shutil
from argparse import ArgumentParser

import numpy as np
import pytest

from robots.g1_sim.paired_sft import STATE_KEYS, PairedSFTRecorder, digest
from robots.g1_sim.robot_spec import get_robot_spec


@pytest.fixture
def recording(tmp_path):
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("Video codec tools unavailable")
    pytest.importorskip("pyarrow")
    template = tmp_path / "template"
    (template / "meta").mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "robot_type": "Unitree_G1_Inspire_wholebody_sonic_token",
        "fps": 50,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"shape": [34], "dtype": "float32"},
            "action": {"shape": [66], "dtype": "float32"},
            "observation.images.cam_high": {
                "shape": [480, 640, 3],
                "dtype": "video",
                "info": {},
            },
        },
    }
    (template / "meta/info.json").write_text(json.dumps(info))
    (template / "meta/modality.json").write_text(
        json.dumps(
            {
                "action": {
                    "sonic_token": {"start": 0, "end": 64, "original_key": "action"}
                }
            }
        )
    )
    modality = {
        "state": {},
        "action": {
            "sonic_token": {"start": 0, "end": 64, "original_key": "action"},
            "left_hand_gripper": {"start": 64, "end": 65, "original_key": "action"},
            "right_hand_gripper": {"start": 65, "end": 66, "original_key": "action"},
        },
        "video": {"ego_view": {"original_key": "observation.images.cam_high"}},
    }
    start = 0
    for key, size in zip(STATE_KEYS, [7, 7, 1, 1, 3, 6, 6, 3], strict=True):
        modality["state"][key] = {
            "start": start,
            "end": start + size,
            "original_key": "observation.state",
        }
        start += size
    (template / "meta/modality.json").write_text(json.dumps(modality))
    (template / "meta/tasks.jsonl").write_text('{"task_index":0,"task":"pick"}\n')
    source = tmp_path / "failure"
    source.mkdir()
    (source / "trajectory.jsonl").write_text('{"immutable":"failure"}\n')
    (source / "recording-complete.json").write_text('{"finalized":true}')
    (source / "end-state.json").write_text('{"native_success":false}')
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    (attempt / "trajectory.jsonl").write_text('{"success":true}\n')
    recovery = {
        "source": str(source),
        "source_sha256": digest(source / "trajectory.jsonl"),
        "frame": 350,
        "exact_restore": False,
        "physical_state_matches": True,
        "controller_targets_match": True,
    }
    return tmp_path / "pairs", template, attempt, recovery


def fill(recorder, n=40):
    for i in range(n):
        state = np.full(34, i, np.float32)
        action = np.r_[np.full(64, 10 + i, np.float32), 1.0, 0.0].astype(np.float32)
        frame = np.full((480, 640, 3), (i % 6) * 40, np.uint8)
        recorder.append(
            350 + i,
            state,
            action,
            frame,
            "sonic_reference_tracking" if i < 2 else "policy",
        )


def test_success_exports_original_contract_and_explicit_pair(recording):
    import pyarrow.parquet as pq

    output, template, attempt, recovery = recording
    rec = PairedSFTRecorder(*recording, "pick", 50)
    fill(rec)
    result = rec.finalize(
        True, {"steps": 390, "post_success": {"first_native_step": 352}}
    )
    root = output / result["pair_id"]
    table = pq.read_table(root / "data/chunk-000/episode_000000.parquet")
    assert table.num_rows == 40
    np.testing.assert_allclose(
        table["timestamp"].to_pylist()[:4], [0, 0.02, 0.04, 0.06]
    )
    np.testing.assert_allclose(table["observation.state"][2].as_py(), np.full(34, 2))
    np.testing.assert_allclose(
        table["action"][2].as_py(), np.r_[np.full(64, 12), 1.0, 0.0]
    )
    assert str(table.schema.field("action").type) == "list<element: float>"
    pair = json.loads((root / "pair.json").read_text())
    assert pair["failure"]["trajectory_sha256"] == recovery["source_sha256"]
    assert pair["failure"]["restore_frame"] == 350
    assert pair["success"]["source_control_steps"] == [350, 390]
    assert pair["success"]["segments"] == [
        {
            "start_frame": 0,
            "end_frame_exclusive": 2,
            "control_mode": "sonic_reference_tracking",
        },
        {"start_frame": 2, "end_frame_exclusive": 40, "control_mode": "policy"},
    ]
    assert pair["training_ready"] is True
    assert rec.finalize(True, {"steps": 390}) == result
    assert json.loads((root / "meta/info.json").read_text())["fps"] == 50
    assert json.loads((root / "meta/stats.json").read_text())["action"]["count"] == [40]
    assert not list((output / ".staging").iterdir())


def test_failure_does_not_publish_training_data(recording):
    rec = PairedSFTRecorder(*recording, "pick", 50)
    fill(rec)
    assert rec.finalize(False, {"steps": 390})["status"] == "discarded"
    assert not list(recording[0].rglob("*.parquet"))
    assert not list(recording[0].rglob("*.mp4"))


def test_source_must_be_original_unchanged_failure(recording):
    output, template, attempt, recovery = recording
    recovery["source_sha256"] = "wrong"
    with pytest.raises(ValueError, match="unchanged"):
        PairedSFTRecorder(*recording, "pick", 50)
    assert not output.exists()


def test_missing_or_out_of_order_steps_are_rejected(recording):
    rec = PairedSFTRecorder(*recording, "pick", 50)
    with pytest.raises(ValueError, match="contiguous"):
        rec.append(
            351, np.zeros(34), np.zeros(66), np.zeros((480, 640, 3), np.uint8), "policy"
        )
    with pytest.raises(ValueError, match="downstream"):
        rec.append(
            350, np.zeros(34), np.zeros(66), np.zeros((480, 640, 3), np.uint8), "legacy"
        )
    assert not recording[0].exists()


def test_export_is_disabled_unless_explicitly_configured():
    parser = ArgumentParser()
    get_robot_spec().add_cli_args(parser, True)
    args = parser.parse_args([])
    assert args.sim_paired_sft_dir is None
    assert args.sim_sft_template is None


def test_short_success_is_saved_but_marked_without_training_windows(recording):
    rec = PairedSFTRecorder(*recording, "pick", 50)
    fill(rec, n=4)
    result = rec.finalize(True, {"steps": 354})
    assert result["status"] == "saved"
    assert not result["training_ready"]
    assert result["valid_training_windows"] == 0

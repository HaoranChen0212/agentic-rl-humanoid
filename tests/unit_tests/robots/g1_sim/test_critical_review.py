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

"""Verify state/video alignment and stale-source rejection with a real encoded clip."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from robots.g1_sim.critical_regions import judge_critical_regions
from robots.g1_sim.critical_review import export_critical_review, video_frame_range
from tests.unit_tests.robots.g1_sim.test_analysis import rollout


def test_frame_mapping_preserves_inclusive_bounds_and_initial_state_gap():
    assert video_frame_range(10, 20, kind="rollout", last_step=80) == (9, 20, 10, 20)
    assert video_frame_range(0, 20, kind="rollout", last_step=80) == (0, 20, 1, 20)
    assert video_frame_range(10, 20, kind="demonstration", last_step=80) == (
        10,
        21,
        10,
        20,
    )
    with pytest.raises(ValueError, match="no corresponding"):
        video_frame_range(0, 0, kind="rollout", last_step=80)
    with pytest.raises(ValueError, match="valid"):
        video_frame_range(1.5, 2, kind="rollout", last_step=80)


def test_delayed_symptom_keeps_earlier_action_and_later_evidence_separate(tmp_path):
    source = rollout(tmp_path / "episode", outcome=False)
    report = judge_critical_regions(str(source), "events", top_k=1, window_s=0.4)
    selected = report["regions"][0]
    assert selected["anchor_frame"] == 20
    related = {w["role"]: w for w in selected["related_windows"]}
    assert related["candidate_action"]["end_frame"] == 20
    assert related["symptom_confirmation"]["start_frame"] == 70
    assert related["symptom_confirmation"]["end_frame"] == 80
    assert report["coverage_including_context_fraction"] > report["coverage_fraction"]
    assert all(
        w["relation"] == "temporal_context_not_proven_cause" for w in related.values()
    )


def _first_gray(path: Path, frame: int) -> bytes:
    return subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-vf",
            f"select=eq(n\\,{frame})",
            "-frames:v",
            "1",
            "-pix_fmt",
            "gray",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="ffmpeg and ffprobe required for encoded-video contract",
)
def test_export_matches_source_frames_and_rejects_stale_report(tmp_path):
    source = rollout(tmp_path / "episode", outcome=False)
    video = source / "ego.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:size=32x32:rate=50,geq=lum='16+2*N':cb=128:cr=128",
            "-frames:v",
            "80",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-crf",
            "0",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
        capture_output=True,
    )
    (source / "recording-complete.json").write_text(
        json.dumps({"finalized": True, "control_steps": 80, "video_frames": 80})
    )
    report = judge_critical_regions(str(source), "events", top_k=1, window_s=0.4)
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(report))
    output = tmp_path / "review"
    result = export_critical_review(str(path), str(output))
    assert len(result["clips"]) == 3
    selected = result["clips"][0]
    assert selected["actual_state_frames"] == [10, 30]
    assert selected["source_video_frames_half_open"] == [9, 30]
    assert selected["frames"] == 21
    decoded = _first_gray(output / selected["clip"], 0)
    expected = _first_gray(video, 9)
    wrong = _first_gray(video, 10)
    assert max(abs(a - b) for a, b in zip(decoded, expected, strict=True)) <= 1
    assert max(abs(a - b) for a, b in zip(decoded, wrong, strict=True)) > 1
    assert (output / selected["contact_sheet"]).stat().st_size > 0
    assert "Causes are unverified" in Path(result["index_path"]).read_text()
    with pytest.raises(FileExistsError):
        export_critical_review(str(path), str(output))
    trajectory = source / "trajectory.jsonl"
    records = [json.loads(line) for line in trajectory.read_text().splitlines()]
    records[5]["state"]["root_pose"][0] = 0.001
    trajectory.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="hash"):
        export_critical_review(str(path), str(tmp_path / "stale"))
    assert not (tmp_path / "stale").exists()

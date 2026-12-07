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

"""Export frame-checked ego clips for selected regions and their temporal context."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

from robots.g1_sim.analysis_data import load_episode
from robots.g1_sim.channel import write_json


def video_frame_range(
    start: int, end: int, *, kind: str, last_step: int
) -> tuple[int, int, int, int]:
    """Map inclusive state frames to [start, end) video frames; rollout state 0 has no image."""
    if (
        type(start) is not int
        or type(end) is not int
        or kind not in {"rollout", "demonstration"}
        or not 0 <= start <= end <= last_step
    ):
        raise ValueError(
            "Expected a valid episode kind and an inclusive state-frame interval"
        )
    first_image_step = 1 if kind == "rollout" else 0
    actual_start = max(start, first_image_step)
    if end < actual_start:
        raise ValueError("The initial rollout state has no corresponding video frame")
    return (
        actual_start - first_image_step,
        end - first_image_step + 1,
        actual_start,
        end,
    )


def _probe(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    streams = json.loads(result.stdout)["streams"]
    if len(streams) != 1 or "nb_frames" not in streams[0]:
        raise ValueError(f"Expected one video stream with a frame count: {path}")
    return {
        "fps": float(Fraction(streams[0]["avg_frame_rate"])),
        "frames": int(streams[0]["nb_frames"]),
    }


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_critical_review(report_path: str, output_dir: str) -> dict:
    """Export a completed recording without changing its source or advancing simulation."""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("Review export requires ffmpeg and ffprobe on PATH")
    report_file = Path(report_path).expanduser().resolve()
    report = json.loads(report_file.read_text())
    if report["schema"] != "task1_critical_regions_v1":
        raise ValueError("Expected a task1_critical_regions_v1 report")
    ep = load_episode(report["source"])
    expected = ep.metadata["trajectory" if ep.states else "source"]["sha256"]
    if expected != report["source_sha256"] or report["fps"] != ep.fps:
        raise ValueError("Report source hash or frame rate differs from the episode")
    if ep.kind == "rollout":
        marker = json.loads((ep.source / "recording-complete.json").read_text())
        if (
            not marker["finalized"]
            or marker["control_steps"] != int(ep.steps[-1])
            or marker["video_frames"] != int(ep.steps[-1])
        ):
            raise ValueError(
                "Expected a finalized video with one frame per control step"
            )
        videos = [Path(v) for v in ep.videos if Path(v).name == "ego.mp4"]
    else:
        videos = [Path(v) for v in ep.videos]
    if len(videos) != 1:
        raise ValueError("Expected exactly one recorded ego video")
    video = videos[0]
    probe = _probe(video)
    first_image_step = 1 if ep.kind == "rollout" else 0
    if (
        int(ep.steps[0]) != 0
        or probe["frames"] != int(ep.steps[-1]) + 1 - first_image_step
        or abs(probe["fps"] - ep.fps) > 1e-6
    ):
        raise ValueError(
            "Video frame count/rate does not match contiguous episode state frames"
        )
    output = Path(output_dir).expanduser().resolve()
    if output == ep.source or (
        ep.kind == "rollout" and output.is_relative_to(ep.source)
    ):
        raise ValueError("Review output must be outside the source recording")
    requests = []
    for rank, region in enumerate(report["regions"], 1):
        windows = [
            {
                "start_frame": region["start_frame"],
                "end_frame": region["end_frame"],
                "role": "selected_region",
            },
            *region.get("related_windows", []),
        ]
        for window in windows:
            mapping = video_frame_range(
                window["start_frame"],
                window["end_frame"],
                kind=ep.kind,
                last_step=int(ep.steps[-1]),
            )
            requests.append((rank, region, window, mapping))
    if len(requests) > 80:
        raise ValueError("Expected at most 80 review clips")
    output.mkdir(parents=True, exist_ok=False)
    clips = []
    cards = []
    for number, (rank, region, window, mapping) in enumerate(requests, 1):
        start, stop, actual_start, actual_end = mapping
        clip = output / f"clip-{number:03d}.mp4"
        sheet = output / f"clip-{number:03d}.jpg"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "1",
                "-i",
                str(video),
                "-vf",
                f"trim=start_frame={start}:end_frame={stop},setpts=PTS-STARTPTS",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(clip),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
        clip_probe = _probe(clip)
        if (
            clip_probe["frames"] != stop - start
            or abs(clip_probe["fps"] - ep.fps) > 1e-6
        ):
            raise ValueError(
                "Exported clip frame count/rate differs from the requested interval"
            )
        indices = sorted({0, (stop - start - 1) // 2, stop - start - 1})
        select = "+".join(f"eq(n\\,{i})" for i in indices)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "1",
                "-i",
                str(clip),
                "-vf",
                f"select={select},scale=320:-2,tile={len(indices)}x1",
                "-frames:v",
                "1",
                "-threads",
                "1",
                str(sheet),
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )
        item = {
            "rank": rank,
            "kind": region["kind"],
            "role": window["role"],
            "requested_state_frames": [window["start_frame"], window["end_frame"]],
            "actual_state_frames": [actual_start, actual_end],
            "source_video_frames_half_open": [start, stop],
            "clip": clip.name,
            "contact_sheet": sheet.name,
            "contact_sheet_state_frames": [actual_start + i for i in indices],
            "frames": clip_probe["frames"],
            "clip_sha256": _sha(clip),
            "causal_validation": "not_performed",
        }
        clips.append(item)
        title = html.escape(
            f"{rank}. {window['role']} / {region['kind']}: {actual_start / ep.fps:.2f}–{actual_end / ep.fps:.2f}s"
        )
        evidence = html.escape(
            json.dumps(region["evidence"], ensure_ascii=False, indent=2)
        )
        cards.append(
            f'<section><h2>{title}</h2><video controls preload="metadata" src="{clip.name}"></video><img src="{sheet.name}" alt="First, middle and last frames"><p>Control frames: {item["contact_sheet_state_frames"]}</p><details><summary>Evidence and hypotheses</summary><pre>{evidence}</pre></details></section>'
        )
    result = {
        "schema": "task1_critical_review_v1",
        "source": str(ep.source),
        "source_sha256": expected,
        "report_sha256": _sha(report_file),
        "video": str(video),
        "video_sha256": _sha(video),
        "source_video": probe,
        "native_success": ep.outcome,
        "clips": clips,
        "index_path": str(output / "index.html"),
        "manifest_path": str(output / "review.json"),
        "causal_validation": "not_performed",
        "limits": [
            "Temporal predecessors are candidate context, not verified causes.",
            "Context clips add review time beyond the selector's primary window budget.",
            "Video time zero corresponds to control step 1 for rollouts, and frame 0 for demonstrations.",
            "Only the ego view is exported; camera visibility can limit visual conclusions.",
        ],
    }
    write_json(output / "review.json", result)
    write_json(output / "selection.json", report)
    document = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Task1 critical-region review</title><style>body{font:16px system-ui;max-width:1050px;margin:30px auto;padding:0 16px;background:#f6f7f9;color:#17212b}section{background:white;padding:18px;margin:20px 0;border:1px solid #ccd3da}video{display:block;width:640px;max-width:100%}img{display:block;max-width:100%;margin-top:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere}h2{font-size:18px}</style><h1>Task1 critical-region review</h1><p>Selected windows and temporal context. Causes are unverified; inspect visible evidence before proposing an intervention.</p><p><a href="selection.json">Selection report</a> · <a href="review.json">Frame mapping and provenance</a></p>'
        + "".join(cards)
        + "</html>"
    )
    (output / "index.html").write_text(document)
    return result


def main() -> None:
    """Export a self-contained review directory from a selection report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    export_critical_review(args.report, args.output_dir)


if __name__ == "__main__":
    main()

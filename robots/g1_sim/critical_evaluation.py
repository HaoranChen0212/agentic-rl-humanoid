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

"""Compare offline review windows on a frozen cohort and optional video annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from robots.g1_sim.analysis_data import load_episode
from robots.g1_sim.channel import write_json
from robots.g1_sim.critical_regions import METHODS, judge_critical_regions


def window_metrics(
    regions: list[dict], annotations: list[dict], first: int, last: int
) -> dict:
    """Measure discrete-frame coverage and overlap, without interpreting unannotated time."""
    if last < first:
        raise ValueError("Expected last frame >= first frame")
    covered: set[int] = set()
    for region in regions:
        start, end = region["start_frame"], region["end_frame"]
        if not first <= start <= end <= last:
            raise ValueError("Review windows must lie inside the episode")
        covered.update(range(start, end + 1))
    events = []
    for annotation in annotations:
        start, end = annotation["start_frame"], annotation["end_frame"]
        if not first <= start <= end <= last:
            raise ValueError("Annotation windows must lie inside the episode")
        frames = set(range(start, end + 1))
        intersection = len(frames & covered)
        events.append(
            {
                "label": annotation["label"],
                "hit": intersection > 0,
                "fraction_covered": intersection / len(frames),
            }
        )
    return {
        "window_count": len(regions),
        "coverage_fraction": len(covered) / (last - first + 1),
        "annotated_events": len(events),
        "event_hits": sum(e["hit"] for e in events),
        "events": events,
        "unannotated_time_is_negative": False,
    }


def baseline_windows(
    first: int,
    last: int,
    fps: float,
    top_k: int,
    width_s: float,
    *,
    seed: int | None = None,
) -> list[dict]:
    """Place at most K full-width, nonoverlapping windows, uniformly or in random strata."""
    width = max(1, round(width_s * fps) + 1)
    count = min(top_k, max(1, (last - first + 1) // width))
    edges = np.linspace(first, last + 1, count + 1).astype(int)
    rng = np.random.default_rng(seed) if seed is not None else None
    result = []
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        length = min(width, right - left)
        start = (
            (left + right - length) // 2
            if rng is None
            else int(rng.integers(left, right - length + 1))
        )
        result.append({"start_frame": int(start), "end_frame": int(start + length - 1)})
    return result


def evaluate(
    cohort_path: Path,
    output_dir: Path,
    *,
    annotations_path: Path | None = None,
    top_k: int = 3,
    window_s: float = 2.0,
) -> dict:
    """Save each method's report and development-only coverage comparisons."""
    if (
        type(top_k) is not int
        or not 1 <= top_k <= 20
        or not np.isfinite(window_s)
        or not 0.2 <= window_s <= 10
    ):
        raise ValueError("Expected top_k 1..20 and window_s 0.2..10")
    cohort = json.loads(cohort_path.read_text())
    annotation_file = (
        json.loads(annotations_path.read_text())
        if annotations_path
        else {"episodes": {}}
    )
    sample_ids = [str(row["sample_id"]) for row in cohort["episodes"]]
    if len(set(sample_ids)) != len(sample_ids) or not sample_ids:
        raise ValueError("Expected a nonempty cohort of unique sample IDs")
    if set(annotation_file["episodes"]) - set(sample_ids):
        raise ValueError("Annotations contain sample IDs outside the cohort")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in cohort["episodes"]:
        source = Path(row["attempt"])
        if not (source / "recording-complete.json").is_file():
            raise ValueError(f"Expected a finalized recording: {source}")
        digest = hashlib.sha256((source / "trajectory.jsonl").read_bytes()).hexdigest()
        if digest != row["trajectory_sha256"]:
            raise ValueError(f"Trajectory changed since cohort selection: {source}")
        ep = load_episode(str(source))
        if ep.outcome is None or ep.outcome != row["native_success"]:
            raise ValueError(f"Expected the cohort's recorded native outcome: {source}")
        first, last = int(ep.steps[0]), int(ep.steps[-1])
        annotations = annotation_file["episodes"].get(str(row["sample_id"]), [])
        results = {}
        for method in (*METHODS, "ensemble"):
            started = time.perf_counter()
            report = judge_critical_regions(str(source), method, top_k, window_s)
            elapsed = time.perf_counter() - started
            report_path = output_dir / f"sample-{row['sample_id']:04d}-{method}.json"
            write_json(report_path, report)
            results[method] = {
                **window_metrics(report["regions"], annotations, first, last),
                "elapsed_s": elapsed,
                "report": str(report_path.resolve()),
                "windows_s": [[r["start_s"], r["end_s"]] for r in report["regions"]],
            }
        uniform = baseline_windows(first, last, ep.fps, top_k, window_s)
        results["uniform"] = window_metrics(uniform, annotations, first, last)
        results["uniform"]["windows_s"] = [
            [r["start_frame"] / ep.fps, r["end_frame"] / ep.fps] for r in uniform
        ]
        random_trials = [
            window_metrics(
                baseline_windows(first, last, ep.fps, top_k, window_s, seed=seed),
                annotations,
                first,
                last,
            )
            for seed in range(100)
        ]
        results["random_stratified"] = {
            "seeds": [0, 99],
            "mean_event_hits": float(np.mean([r["event_hits"] for r in random_trials])),
            "mean_coverage_fraction": float(
                np.mean([r["coverage_fraction"] for r in random_trials])
            ),
            "trials": [
                {k: r[k] for k in ("event_hits", "coverage_fraction")}
                for r in random_trials
            ],
        }
        rows.append(
            {
                "sample_id": row["sample_id"],
                "scenario_row": row["row"],
                "repeat": row["repeat"],
                "source_sha256": digest,
                "native_success": ep.outcome,
                "duration_s": last / ep.fps,
                "methods": results,
            }
        )
    summary = {
        "schema": "task1_critical_comparison_v1",
        "cohort": {
            "path": str(cohort_path.resolve()),
            "sha256": hashlib.sha256(cohort_path.read_bytes()).hexdigest(),
            "selection": cohort["selection"],
        },
        "annotations": annotation_file,
        "config": {"top_k": top_k, "window_s": window_s, "random_seeds": [0, 99]},
        "episodes": rows,
        "limits": [
            "Development comparison; no held-out accuracy or causal attribution claim.",
            "Event overlap measures review coverage, not whether a selected action caused the outcome.",
            "Annotations can be incomplete; unannotated windows are not false positives.",
            "Equal maximum window count and width; actual count and frame coverage can differ.",
            "A scenario's repeats must stay in one split before learned or calibrated comparisons.",
        ],
    }
    write_json(output_dir / "comparison.json", summary)
    return summary


def main() -> None:
    """Run comparison against a frozen collector cohort."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--window-s", type=float, default=2.0)
    args = parser.parse_args()
    evaluate(
        args.cohort,
        args.output_dir,
        annotations_path=args.annotations,
        top_k=args.top_k,
        window_s=args.window_s,
    )


if __name__ == "__main__":
    main()

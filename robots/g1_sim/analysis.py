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

"""Evidence-based Task1 event segmentation, reference retrieval, and diagnosis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from robots.g1_sim.analysis_data import (
    FEATURE_NAMES,
    Episode,
    inspect_episode,
    load_episode,
)
from robots.g1_sim.channel import write_json

RULES = {
    "lift_m": 0.03,
    "drop_m": 0.025,
    "sustain_s": 0.12,
    "lookback_s": 1.0,
    "root_motion_review_m_s": 0.15,
    "target_x_half_extent_m": 0.15,
    "target_y_half_extent_m": 0.10,
}


def _event(episode: Episode, index: int, name: str, evidence: dict) -> dict:
    step = int(episode.steps[index])
    return {
        "event": name,
        "frame": step,
        "time_s": step / episode.fps,
        "evidence_level": "observed",
        "evidence": evidence,
    }


def _runs(mask: np.ndarray, minimum: int) -> list[int]:
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return [
        int(start)
        for start, end in zip(
            np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
        )
        if end - start >= minimum
    ]


def segment_task1(source: str) -> dict:
    """Identify measurable events; semantic grasp and causal claims remain unverified."""
    ep = load_episode(source)
    events = []
    for side, column in (("left", -2), ("right", -1)):
        closed = ep.features[:, column] < 0.5
        for index in np.flatnonzero(closed[1:] != closed[:-1]) + 1:
            events.append(
                _event(
                    ep,
                    int(index),
                    "hand_closed" if closed[index] else "hand_opened",
                    {
                        "side": side,
                        "command": float(ep.features[index, column]),
                        "contact_confirmed": False,
                    },
                )
            )
    if ep.states:
        objects = np.asarray([s["rigid_states"]["object"] for s in ep.states])
        lift = objects[:, 2] - objects[0, 2]
        minimum = max(1, round(RULES["sustain_s"] * ep.fps))
        for index in _runs(lift >= RULES["lift_m"], minimum):
            events.append(
                _event(
                    ep,
                    index,
                    "object_lifted",
                    {
                        "lift_m": float(lift[index]),
                        "sustained_frames": minimum,
                        "grasp_confirmed": False,
                    },
                )
            )
        drop = (np.maximum.accumulate(lift) >= RULES["lift_m"]) & (
            (np.maximum.accumulate(lift) - lift) >= RULES["drop_m"]
        )
        for index in _runs(drop, minimum):
            events.append(
                _event(
                    ep,
                    index,
                    "object_descended",
                    {
                        "drop_from_peak_m": float(
                            np.maximum.accumulate(lift)[index] - lift[index]
                        ),
                        "could_be_intentional_placement": True,
                    },
                )
            )
        for index in _runs(
            np.asarray([bool(s["success_metrics"].get("ok")) for s in ep.states]), 1
        ):
            events.append(
                _event(ep, index, "native_success", ep.states[index]["success_metrics"])
            )
        for index in _runs(np.asarray([bool(s["fall"]) for s in ep.states]), 1):
            events.append(
                _event(
                    ep,
                    index,
                    "fall",
                    {"root_height_m": ep.states[index]["root_pose"][2]},
                )
            )
    events.sort(key=lambda event: (event["frame"], event["event"]))
    boundaries = sorted(
        {int(ep.steps[0]), int(ep.steps[-1])} | {event["frame"] for event in events}
    )
    intervals = [
        {
            "start_frame": a,
            "end_frame": b,
            "events_at_start": [e["event"] for e in events if e["frame"] == a],
        }
        for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]
    return {
        "source": str(ep.source),
        "fps": ep.fps,
        "rules": RULES,
        "events": events,
        "intervals": intervals,
        "native_success": ep.outcome,
        "warnings": ep.warnings
        + [
            "Intervals are event-based, not verified semantic phases; wrist origin is not a calibrated grasp point."
        ],
    }


def build_reference_index(sources: list[str], output: str) -> dict:
    """Index pre-event joint/hand states from demos and native-success rollouts."""
    paths = set()
    for source in sources:
        path = Path(source).expanduser().resolve()
        if path.is_file():
            paths.add(path)
        elif (path / "analysis-meta.json").exists():
            paths.add(path)
        else:
            paths.update(path.rglob("*.parquet"))
            paths.update(p.parent for p in path.rglob("analysis-meta.json"))
    entries, excluded = [], []
    for path in sorted(paths):
        ep = load_episode(path)
        if ep.kind == "rollout" and ep.outcome is not True:
            excluded.append({"source": str(path), "reason": "No native success"})
            continue
        events = segment_task1(str(path))["events"]
        anchors = [{"event": "start", "frame": int(ep.steps[0]), "evidence": {}}] + [
            e
            for e in events
            if e["event"] in {"hand_closed", "hand_opened", "object_lifted"}
        ]
        for event in anchors:
            start = max(int(ep.steps[0]), event["frame"] - round(0.4 * ep.fps))
            end = min(int(ep.steps[-1]), event["frame"] + round(0.8 * ep.fps))
            if end <= start:
                continue
            index = int(np.searchsorted(ep.steps, start))
            entries.append(
                {
                    "source": str(path),
                    "source_sha256": ep.metadata[
                        "source" if ep.kind == "demonstration" else "trajectory"
                    ]["sha256"],
                    "label": "native_success"
                    if ep.outcome is True
                    else "demonstration_unverified",
                    "event": event["event"],
                    "side": event["evidence"].get("side"),
                    "start_frame": start,
                    "end_frame": end,
                    "anchor_frame": event["frame"],
                    "start_features": ep.features[index].tolist(),
                }
            )
    result = {
        "schema": "task1_reference_index_v1",
        "features": FEATURE_NAMES,
        "metric": "RMS joint radians and hand opening at pre-event start; no world geometry matching",
        "entries": entries,
        "excluded": excluded,
        "sources": len(paths),
    }
    write_json(Path(output), result)
    return {
        "index": str(Path(output).resolve()),
        "sources": len(paths),
        "segments": len(entries),
        "excluded": len(excluded),
    }


def find_reference_segments(
    source: str,
    start_frame: int,
    end_frame: int,
    index_path: str,
    event: str = "hand_closed",
    side: str = "",
    top_k: int = 3,
) -> dict:
    """Retrieve posture-matched references; scene equivalence and success labels stay explicit."""
    if not 1 <= top_k <= 10:
        raise ValueError("Expected top_k in 1..10")
    ep = load_episode(source)
    selection = ep.window(start_frame, end_frame)
    index = json.loads(Path(index_path).read_text())
    if (
        index["schema"] != "task1_reference_index_v1"
        or index["features"] != FEATURE_NAMES
    ):
        raise ValueError("Expected a compatible Task1 reference index")
    query = ep.features[selection[0]]
    ranked = []
    for entry in index["entries"]:
        if (
            entry["source"] == str(ep.source)
            or (event and entry["event"] != event)
            or (side and entry["side"] != side)
        ):
            continue
        distance = float(
            np.sqrt(np.mean((query - np.asarray(entry["start_features"])) ** 2))
        )
        ranked.append(
            {k: v for k, v in entry.items() if k != "start_features"}
            | {"posture_distance": distance}
        )
    ranked.sort(key=lambda item: item["posture_distance"])
    results = []
    for entry in ranked:
        candidate = load_episode(entry["source"])
        digest = candidate.metadata[
            "source" if candidate.kind == "demonstration" else "trajectory"
        ]["sha256"]
        if digest != entry["source_sha256"]:
            raise ValueError(f"Reference changed since indexing: {entry['source']}")
        results.append(entry)
        if len(results) >= top_k:
            break
    return {
        "query": {"source": str(ep.source), "frames": [start_frame, end_frame]},
        "references": results,
        "evidence_level": "posture_similarity_only",
        "limitations": [
            "World layout and visual similarity are not matched.",
            "Demonstrations have no verified native-success labels.",
            "Do not splice SONIC tokens between different states.",
        ],
    }


def _alignment(a: np.ndarray, b: np.ndarray) -> list[tuple[int, int]]:
    cost = np.full((len(a) + 1, len(b) + 1), np.inf)
    cost[0, 0] = 0
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost[i, j] = float(np.sqrt(np.mean((a[i - 1] - b[j - 1]) ** 2))) + min(
                cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1]
            )
    i, j = len(a), len(b)
    path = []
    while i and j:
        path.append((i - 1, j - 1))
        direction = int(np.argmin([cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1]]))
        if direction != 2:
            i -= 1
        if direction != 1:
            j -= 1
    return path[::-1]


def compare_segments(
    source: str,
    start_frame: int,
    end_frame: int,
    reference: str,
    reference_start: int,
    reference_end: int,
) -> dict:
    """Align at most 100 samples per segment and report differences, not causal errors."""
    ep, ref = load_episode(source), load_episode(reference)
    a, b = ep.window(start_frame, end_frame), ref.window(reference_start, reference_end)
    a = a[np.unique(np.linspace(0, len(a) - 1, min(100, len(a))).astype(int))]
    b = b[np.unique(np.linspace(0, len(b) - 1, min(100, len(b))).astype(int))]
    alignment = _alignment(ep.features[a], ref.features[b])
    differences = np.asarray(
        [ep.features[a[i]] - ref.features[b[j]] for i, j in alignment]
    )
    means = np.mean(np.abs(differences), axis=0)
    names = np.argsort(means)[::-1][:6]
    return {
        "query": {"source": str(ep.source), "frames": [start_frame, end_frame]},
        "reference": {
            "source": str(ref.source),
            "frames": [reference_start, reference_end],
            "label": "native_success" if ref.outcome is True else ref.kind,
        },
        "method": "bounded joint/hand DTW; no world-coordinate registration",
        "duration_ratio": ((end_frame - start_frame) / ep.fps)
        / ((reference_end - reference_start) / ref.fps),
        "mean_rms_difference": float(np.mean(np.sqrt(np.mean(differences**2, axis=1)))),
        "largest_differences": [
            {
                "feature": FEATURE_NAMES[k],
                "mean_absolute_difference": float(means[k]),
                "units": "opening_0_1" if k >= 29 else "rad",
            }
            for k in names
        ],
        "alignment": [
            {
                "query_frame": int(ep.steps[a[i]]),
                "reference_frame": int(ref.steps[b[j]]),
                "rms_difference": float(np.sqrt(np.mean(delta**2))),
            }
            for (i, j), delta in zip(alignment, differences, strict=True)
        ],
        "evidence_level": "descriptive_comparison",
        "limitations": [
            "A different trajectory can still succeed; DTW similarity does not establish cause.",
            "Timing warps can hide timing faults; inspect original event times and duration_ratio.",
        ],
    }


def diagnose_episode(source: str, index_path: str = "") -> dict:
    """Return no-lift or target-exterior descent symptoms and unverified correction hypotheses."""
    ep = load_episode(source)
    segmentation = segment_task1(source)
    candidates = []
    closure_outcomes = []
    if ep.states:
        objects = np.asarray([s["rigid_states"]["object"] for s in ep.states])
        lift = objects[:, 2] - objects[0, 2]
        for event in segmentation["events"]:
            if event["event"] != "hand_closed":
                continue
            index = int(np.searchsorted(ep.steps, event["frame"]))
            side = event["evidence"]["side"]
            opened = [
                e["frame"]
                for e in segmentation["events"]
                if e["event"] == "hand_opened"
                and e["evidence"]["side"] == side
                and e["frame"] > event["frame"]
            ]
            end = (
                int(np.searchsorted(ep.steps, opened[0]))
                if opened
                else len(ep.steps) - 1
            )
            minimum = max(1, round(RULES["sustain_s"] * ep.fps))
            closed_end = end if opened else end + 1
            lifted = _runs(lift[index:closed_end] >= RULES["lift_m"], minimum)
            closure_outcomes.append(
                {
                    "side": side,
                    "closure_frame": event["frame"],
                    "observation_end_frame": int(ep.steps[end]),
                    "lift_delay_s": float(lifted[0] / ep.fps) if len(lifted) else None,
                    "lift_confirmed_frame": int(
                        ep.steps[index + lifted[0] + minimum - 1]
                    )
                    if lifted
                    else None,
                    "required_sustained_frames": minimum,
                    "closed_duration_frames": closed_end - index,
                    "sufficient_observation_duration": closed_end - index >= minimum,
                    "closed_interval_complete": bool(opened) or ep.outcome is not None,
                }
            )
            if (
                len(lifted)
                or closed_end - index < minimum
                or (not opened and ep.outcome is None)
            ):
                continue
            start = max(0, index - round(RULES["lookback_s"] * ep.fps))
            state = ep.states[index]
            speed = float(np.linalg.norm(state["root_velocity"][:2]))
            distance = float(
                np.linalg.norm(
                    np.asarray(state["wrist_poses"][side][:3]) - objects[index, :3]
                )
            )
            candidate = {
                "symptom": "no_object_lift_after_closure",
                "symptom_frame": int(ep.steps[end]),
                "candidate_cause_window": [int(ep.steps[start]), event["frame"]],
                "correction_window": [int(ep.steps[start]), int(ep.steps[end])],
                "side": side,
                "evidence_level": "hypothesis_from_observation",
                "observations": {
                    "closure_frame": event["frame"],
                    "lift_criterion": "sustained_while_hand_command_closed",
                    "required_sustained_frames": minimum,
                    "max_lift_after_closure_m": float(np.max(lift[index : end + 1])),
                    "root_xy_speed_at_closure_m_s": speed,
                    "wrist_origin_object_distance_m": distance,
                },
                "hypotheses": [
                    "Closure timing or hand/object alignment did not establish a grasp.",
                    "Hand actuation or contact dynamics prevented lifting.",
                    "The policy may be pausing intentionally before lifting.",
                ],
                "proposed_changes": [
                    "Inspect video and compare pre-closure posture with reference segments.",
                    "Test a local change to closure timing; verify actual hand state and object response.",
                ],
                "causal_validation": "not_performed",
            }
            if speed > RULES["root_motion_review_m_s"]:
                candidate["hypotheses"].append(
                    "Base motion near closure may have changed hand/object alignment."
                )
                candidate["proposed_changes"].append(
                    "Test stabilizing the base before closure only with a validated whole-body controller."
                )
            if index_path:
                query_start = max(
                    int(ep.steps[0]), event["frame"] - round(0.4 * ep.fps)
                )
                candidate["references"] = find_reference_segments(
                    source,
                    query_start,
                    int(ep.steps[end]),
                    index_path,
                    "hand_closed",
                    side,
                )["references"]
            candidates.append(candidate)
        candidates.extend(_descent_candidates(ep, segmentation, index_path))
    return {
        "schema": "task1_diagnosis_v1",
        "diagnosis_status": "candidates_found"
        if candidates
        else ("unresolved_failure" if ep.outcome is False else "no_detected_symptom"),
        "episode": inspect_episode(source),
        "segmentation": segmentation,
        "candidates": candidates,
        "closure_outcomes": closure_outcomes,
        "native_failed_checks": ep.states[-1]["success_metrics"].get("reasons", [])
        if ep.states
        else [],
        "success_milestones": [
            e
            for e in segmentation["events"]
            if e["event"] in {"object_lifted", "native_success"}
        ],
        "causal_validation": "not_performed",
        "limitations": [
            "No automatic counterfactual execution or causal proof.",
            "No-contact, slip, reachability and balance causes require additional evidence.",
            "A paused/truncated attempt is not labeled a task failure.",
            "Successful milestones are not proven necessary actions.",
        ],
    }


def _descent_candidates(ep: Episode, segmentation: dict, index_path: str) -> list[dict]:
    objects = np.asarray([s["rigid_states"]["object"][:3] for s in ep.states])
    placement = np.asarray([s["rigid_states"]["placement"][:3] for s in ep.states])
    delta = objects - placement
    height = objects[:, 2] - objects[0, 2]
    peak = np.maximum.accumulate(height)
    outside = (np.abs(delta[:, 0]) > RULES["target_x_half_extent_m"]) | (
        np.abs(delta[:, 1]) > RULES["target_y_half_extent_m"]
    )
    minimum = max(1, round(RULES["sustain_s"] * ep.fps))
    descending_outside = (
        (peak >= RULES["lift_m"]) & (peak - height >= RULES["drop_m"]) & outside
    )
    result = []
    for index in _runs(descending_outside, minimum):
        frame = int(ep.steps[index])
        lifts = [
            e
            for e in segmentation["events"]
            if e["event"] == "object_lifted" and e["frame"] + minimum - 1 <= frame
        ]
        if not lifts:
            continue
        lift_frame = lifts[-1]["frame"]
        closures = [
            e
            for e in segmentation["events"]
            if e["event"] == "hand_closed" and e["frame"] <= lift_frame
        ]
        action_frame = closures[-1]["frame"] if closures else lift_frame
        start = max(
            int(ep.steps[0]),
            frame - round(10 * ep.fps),
            action_frame - round(RULES["lookback_s"] * ep.fps),
        )
        confirmed = int(ep.steps[index + minimum - 1])
        candidate = {
            "symptom": "object_descended_outside_target",
            "symptom_frame": frame,
            "available_at_frame": confirmed,
            "candidate_cause_window": [start, frame],
            "correction_window": [start, confirmed],
            "side": "",
            "evidence_level": "hypothesis_from_observation",
            "observations": {
                "preceding_lift_frame": lift_frame,
                "preceding_close_frame": closures[-1]["frame"] if closures else None,
                "drop_from_peak_m": float(peak[index] - height[index]),
                "object_minus_target_m": delta[index].tolist(),
                "hand_commands_at_descent": ep.states[index]["hand_commands"],
                "required_sustained_frames": minimum,
                "target_xy_half_extents_m": [
                    RULES["target_x_half_extent_m"],
                    RULES["target_y_half_extent_m"],
                ],
                "contact_confirmed": False,
                "can_be_intermediate_motion": True,
            },
            "hypotheses": [
                "The object may have lost support during transport.",
                "The object may have been released or placed outside the target.",
                "This may be an intentional intermediate lowering before recovery.",
            ],
            "proposed_changes": [
                "Inspect retention and hand commands from lift through descent; compare a native-success transport segment.",
                "Test a local change to transport or release timing after checking target alignment; contact data is needed to distinguish slip from collision.",
            ],
            "causal_validation": "not_performed",
        }
        if index_path:
            candidate["references"] = find_reference_segments(
                source=str(ep.source),
                start_frame=max(int(ep.steps[0]), lift_frame - round(0.4 * ep.fps)),
                end_frame=confirmed,
                index_path=index_path,
                event="object_lifted",
            )["references"]
        result.append(candidate)
    return result


def main() -> None:
    """Build a reference index or save a standalone JSON diagnosis."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index")
    index.add_argument("--sources", nargs="+", required=True)
    index.add_argument("--output", required=True)
    diagnose = commands.add_parser("diagnose")
    diagnose.add_argument("--source", required=True)
    diagnose.add_argument("--index", default="")
    diagnose.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "index":
        result = build_reference_index(args.sources, args.output)
    else:
        result = diagnose_episode(args.source, args.index)
        write_json(Path(args.output), result)
    print(
        json.dumps(
            result
            if args.command == "index"
            else {
                "report": str(Path(args.output).resolve()),
                "candidates": len(result["candidates"]),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

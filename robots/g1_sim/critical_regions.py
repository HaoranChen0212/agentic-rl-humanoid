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

"""Select review windows using task events, trajectory structure and policy disagreement."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from robots.g1_sim.analysis import RULES, diagnose_episode
from robots.g1_sim.analysis_data import FEATURE_NAMES, Episode, load_episode
from robots.g1_sim.channel import write_json

METHODS = ("events", "waypoints", "pelt", "chunk_disagreement")
REFERENCES = {
    "waypoints": "https://proceedings.mlr.press/v229/shi23b.html",
    "pelt": "https://centre-borelli.github.io/ruptures-docs/user-guide/detection/pelt/",
    "chunk_disagreement": "https://arxiv.org/abs/2410.04640",
}


def trajectory_signal(ep: Episode) -> tuple[np.ndarray, list[str], list[float]]:
    """Build physically scaled signals without terminal flags or outcome labels."""
    values = ep.features.copy()
    names = list(FEATURE_NAMES)
    scales = [0.25] * 29 + [1.0, 1.0]
    if ep.states:
        obj = np.asarray([s["rigid_states"]["object"][:3] for s in ep.states])
        basket = np.asarray([s["rigid_states"]["placement"][:3] for s in ep.states])
        wrists = [
            np.asarray([s["wrist_poses"][side][:3] for s in ep.states])
            for side in ("left", "right")
        ]
        speed = np.asarray([np.linalg.norm(s["root_velocity"][:2]) for s in ep.states])
        geometry = np.column_stack(
            (
                obj[:, 2] - obj[0, 2],
                np.linalg.norm((obj - basket)[:, :2], axis=1),
                np.minimum(*[np.linalg.norm(w - obj, axis=1) for w in wrists]),
                speed,
            )
        )
        values = np.column_stack((values, geometry))
        names += [
            "object_lift_m",
            "object_basket_xy_m",
            "nearest_wrist_object_m",
            "root_xy_speed_m_s",
        ]
        scales += [0.03, 0.1, 0.1, 0.15]
    return values / np.asarray(scales), names, scales


def reconstruction_error(signal: np.ndarray, indices: list[int]) -> np.ndarray:
    """Return per-frame max-coordinate error under time-linear interpolation."""
    predicted = np.column_stack(
        [
            np.interp(np.arange(len(signal)), indices, signal[indices, col])
            for col in range(signal.shape[1])
        ]
    )
    return np.max(np.abs(predicted - signal), axis=1)


def extract_waypoints(
    signal: np.ndarray,
    *,
    epsilon: float = 0.5,
    max_grid: int = 160,
    mandatory: list[int] | None = None,
) -> dict:
    """Find minimum waypoints on a candidate grid, then refine the full-resolution bound."""
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 2 or len(signal) < 2 or not np.isfinite(signal).all():
        raise ValueError("Expected a finite NxD trajectory with N >= 2")
    if not np.isfinite(epsilon) or epsilon <= 0 or not 2 <= max_grid <= 500:
        raise ValueError("Expected positive epsilon and max_grid in 2..500")
    required = sorted({0, len(signal) - 1, *(mandatory or [])})
    if any(type(i) is not int or not 0 <= i < len(signal) for i in required):
        raise ValueError("Mandatory indices must be valid integer frame offsets")
    grid = sorted(
        set(
            np.linspace(0, len(signal) - 1, min(max_grid, len(signal)))
            .astype(int)
            .tolist()
        )
        | set(required)
    )
    indices = {0, len(signal) - 1}
    for low, high in zip(required[:-1], required[1:], strict=True):
        nodes = np.asarray([g for g in grid if low <= g <= high])
        costs = np.full(len(nodes), np.inf)
        previous = np.full(len(nodes), -1, dtype=int)
        costs[0] = 1
        for end in range(1, len(nodes)):
            for start in range(end):
                if costs[start] + 1 >= costs[end]:
                    continue
                alpha = (nodes[start : end + 1] - nodes[start]) / (
                    nodes[end] - nodes[start]
                )
                line = signal[nodes[start]] + alpha[:, None] * (
                    signal[nodes[end]] - signal[nodes[start]]
                )
                if np.max(np.abs(signal[nodes[start : end + 1]] - line)) <= epsilon:
                    costs[end] = costs[start] + 1
                    previous[end] = start
        cursor = len(nodes) - 1
        while cursor >= 0:
            indices.add(int(nodes[cursor]))
            cursor = int(previous[cursor])
    grid_count = len(indices)
    # A narrow spike between candidate samples must not disappear in downsampling.
    while True:
        selected = sorted(indices)
        errors = reconstruction_error(signal, selected)
        worst = int(np.argmax(errors))
        if errors[worst] <= epsilon + 1e-12:
            break
        indices.add(worst)
    selected = sorted(indices)
    importance = []
    for position, index in enumerate(selected[1:-1], 1):
        left, right = selected[position - 1], selected[position + 1]
        alpha = (index - left) / (right - left)
        importance.append(
            float(
                np.max(
                    np.abs(
                        signal[index]
                        - (signal[left] + alpha * (signal[right] - signal[left]))
                    )
                )
            )
        )
    return {
        "indices": selected,
        "importance": importance,
        "grid_waypoints": grid_count,
        "full_resolution_refinements": len(selected) - grid_count,
        "max_error": float(np.max(errors)),
        "epsilon": epsilon,
        "reconstruction_verified": True,
        "global_minimum_full_resolution": False,
    }


def pelt_boundaries(
    signal: np.ndarray, *, penalty: float = 12.0, min_size: int = 5
) -> list[int]:
    """Run the upstream ruptures L2 PELT implementation on a supplied signal."""
    import ruptures as rpt

    if not np.isfinite(penalty) or penalty <= 0 or min_size < 2:
        raise ValueError("Expected positive PELT penalty and min_size >= 2")
    if len(signal) < 2 * min_size:
        return []
    return [
        int(i)
        for i in rpt.Pelt(model="l2", min_size=min_size, jump=1)
        .fit(signal)
        .predict(pen=penalty)
        if i < len(signal)
    ]


def chunk_overlap_scores(source: Path) -> dict:
    """Align single prediction samples by absolute action time, excluding interventions."""
    predictions = []
    fingerprints = []
    for directory in sorted(source.glob("action_*")):
        step_path = directory / "steps.jsonl"
        if not step_path.exists():
            continue
        records = [json.loads(line) for line in step_path.read_text().splitlines()]
        corrected = any(record["kind"] != "policy" for record in records)
        base = int(directory.name.split("_")[-1])
        for path in sorted(directory.glob("prediction_*.npz")):
            start = base + int(path.stem.split("_")[-1])
            with np.load(path, allow_pickle=False) as data:
                token = np.asarray(data["token"], dtype=float)
                left, right = (
                    np.asarray(data["left"], dtype=float),
                    np.asarray(data["right"], dtype=float),
                )
            if (
                token.ndim != 3
                or token.shape[0] != 1
                or token.shape[2] != 64
                or left.shape != (*token.shape[:2], 1)
                or right.shape != left.shape
            ):
                raise ValueError(f"Expected prediction shapes 1xHx64 and 1xHx1: {path}")
            if not all(np.isfinite(v).all() for v in (token, left, right)):
                raise ValueError(f"Nonfinite action prediction: {path}")
            predictions.append(
                (
                    start,
                    token[0],
                    np.column_stack((left[0, :, 0], right[0, :, 0])),
                    corrected,
                )
            )
            fingerprints.append(
                {
                    "path": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    predictions.sort(key=lambda item: item[0])
    scores = []
    skipped = 0
    for a, b in zip(predictions[:-1], predictions[1:], strict=True):
        offset = b[0] - a[0]
        if offset <= 0:
            raise ValueError("Expected unique increasing prediction start frames")
        overlap = min(len(a[1]) - offset, len(b[1]))
        if overlap <= 0 or a[3] or b[3]:
            skipped += 1
            continue
        token_rms = float(
            np.sqrt(np.mean((a[1][offset : offset + overlap] - b[1][:overlap]) ** 2))
        )
        hand_rms = float(
            np.sqrt(np.mean((a[2][offset : offset + overlap] - b[2][:overlap]) ** 2))
        )
        scores.append(
            {
                "frame": b[0],
                "token_rms": token_rms,
                "hand_rms": hand_rms,
                "overlap_steps": overlap,
                "previous_prediction_start": a[0],
            }
        )
    return {
        "scores": scores,
        "prediction_files": fingerprints,
        "skipped_pairs": skipped,
        "distribution_samples_per_query": 1,
        "calibrated_failure_probability": False,
    }


def _window(
    ep: Episode,
    frame: int,
    width_s: float,
    method: str,
    score: float,
    kind: str,
    evidence: dict,
) -> dict:
    half = max(1, round(width_s * ep.fps / 2))
    start, end = (
        max(int(ep.steps[0]), frame - half),
        min(int(ep.steps[-1]), frame + half),
    )
    return {
        "method": method,
        "anchor_frame": frame,
        "start_frame": start,
        "end_frame": end,
        "start_s": start / ep.fps,
        "end_s": end / ep.fps,
        "raw_score": score,
        "kind": kind,
        "evidence_level": "observed_signal_candidate",
        "causal_validation": "not_performed",
        "evidence": evidence,
    }


def select_windows(
    candidates: list[dict], *, top_k: int, max_overlap: float = 0.25
) -> list[dict]:
    """Select ranked windows with bounded intersection over shorter-window length."""
    result = []
    for candidate in sorted(
        candidates, key=lambda item: (-item["raw_score"], item["anchor_frame"])
    ):
        overlap = False
        for prior in result:
            intersection = max(
                0,
                min(prior["end_frame"], candidate["end_frame"])
                - max(prior["start_frame"], candidate["start_frame"])
                + 1,
            )
            shorter = min(
                prior["end_frame"] - prior["start_frame"] + 1,
                candidate["end_frame"] - candidate["start_frame"] + 1,
            )
            if intersection / shorter > max_overlap:
                overlap = True
                break
        if not overlap:
            result.append(candidate)
        if len(result) >= top_k:
            break
    return result


def _task_events(ep: Episode, width_s: float) -> list[dict]:
    result = []
    diagnosis = diagnose_episode(str(ep.source))
    for candidate in diagnosis["candidates"]:
        is_descent = candidate["symptom"] == "object_descended_outside_target"
        frame = (
            candidate["symptom_frame"]
            if is_descent
            else candidate["observations"]["closure_frame"]
        )
        result.append(
            _window(
                ep,
                frame,
                width_s,
                "events",
                3.0 if is_descent else 2.0,
                "object_descended_outside_target"
                if is_descent
                else "closure_without_lift",
                {
                    "observation_end_frame": candidate["symptom_frame"],
                    "available_at_frame": candidate.get(
                        "available_at_frame", candidate["symptom_frame"]
                    ),
                    "observations": candidate["observations"],
                    "alternatives": candidate["hypotheses"],
                    "proposed_changes": candidate["proposed_changes"],
                    "symptom_is_not_root_cause": True,
                    "required_sustained_frames": candidate["observations"][
                        "required_sustained_frames"
                    ],
                },
            )
        )
        cause_start, cause_end = candidate["candidate_cause_window"]
        result[-1]["related_windows"] = [
            _review_context(ep, cause_start, cause_end, "candidate_action"),
            _review_context(
                ep,
                candidate["symptom_frame"] - round(width_s * ep.fps / 2),
                candidate["symptom_frame"] + round(width_s * ep.fps / 2),
                "symptom_confirmation",
            ),
        ]
    if ep.states:
        obj = np.asarray([s["rigid_states"]["object"][:3] for s in ep.states])
        basket = np.asarray([s["rigid_states"]["placement"][:3] for s in ep.states])
        delta = obj - basket
        outside = (np.abs(delta[:, 0]) > RULES["target_x_half_extent_m"]) | (
            np.abs(delta[:, 1]) > RULES["target_y_half_extent_m"]
        )
        lost = (obj[:, 2] < obj[0, 2] - 0.10) & outside
        minimum = max(1, round(0.12 * ep.fps))
        indices = (
            np.flatnonzero(
                np.convolve(lost.astype(int), np.ones(minimum, dtype=int), mode="valid")
                >= minimum
            )
            if len(lost) >= minimum
            else []
        )
        if len(indices):
            i = int(indices[0])
            frame = int(ep.steps[i])
            preceding = [
                e
                for e in diagnosis["segmentation"]["events"]
                if e["event"] in {"hand_closed", "object_lifted", "hand_opened"}
                and e["frame"] <= frame
            ]
            result.append(
                _window(
                    ep,
                    frame,
                    width_s,
                    "events",
                    4.0,
                    "object_below_initial_surface_outside_target",
                    {
                        "height_loss_m": float(obj[0, 2] - obj[i, 2]),
                        "object_minus_basket_m": delta[i].tolist(),
                        "preceding_event": preceding[-1] if preceding else None,
                        "available_at_frame": int(ep.steps[i + minimum - 1]),
                        "cause_hypotheses": [
                            "Loss of object support or grasp",
                            "Release outside the target",
                        ],
                        "proposed_changes": [
                            "Inspect the preceding contact/transport interval; verify grasp retention and release location before intervention."
                        ],
                        "contact_unmeasured": True,
                    },
                )
            )
            result[-1]["related_windows"] = [
                _review_context(
                    ep,
                    e["frame"] - round(width_s * ep.fps / 2),
                    e["frame"] + round(width_s * ep.fps / 2),
                    "preceding_" + e["event"],
                )
                for e in preceding[-3:]
                if frame - e["frame"] <= round(10 * ep.fps)
            ]
    for event in diagnosis["segmentation"]["events"]:
        if event["event"] in {"object_lifted", "hand_opened", "fall"}:
            result.append(
                _window(
                    ep,
                    event["frame"],
                    width_s,
                    "events",
                    3.0 if event["event"] == "fall" else 1.0,
                    "task_event",
                    event,
                )
            )
    return result


def _review_context(ep: Episode, start: int, end: int, role: str) -> dict:
    return {
        "start_frame": max(int(ep.steps[0]), start),
        "end_frame": min(int(ep.steps[-1]), end),
        "role": role,
        "relation": "temporal_context_not_proven_cause",
    }


def judge_critical_regions(
    source: str,
    method: str = "ensemble",
    top_k: int = 5,
    window_s: float = 2.0,
    waypoint_error: float = 0.5,
    pelt_penalty: float = 12.0,
) -> dict:
    """Rank offline review windows; method scores are not calibrated causal importance."""
    if method not in (*METHODS, "ensemble"):
        raise ValueError(f"Expected one of {METHODS} or ensemble")
    if (
        type(top_k) is not int
        or not 1 <= top_k <= 20
        or not np.isfinite(window_s)
        or not 0.2 <= window_s <= 10
    ):
        raise ValueError("Expected top_k 1..20 and window_s 0.2..10")
    if (
        not np.isfinite(waypoint_error)
        or waypoint_error <= 0
        or not np.isfinite(pelt_penalty)
        or pelt_penalty <= 0
    ):
        raise ValueError("Expected positive finite method parameters")
    ep = load_episode(source)
    if len(ep.steps) < 2:
        raise ValueError("Critical region selection requires at least two states")
    signal, names, scales = trajectory_signal(ep)
    enabled = METHODS if method == "ensemble" else (method,)
    candidates = []
    details = {}
    if "events" in enabled:
        candidates += _task_events(ep, window_s)
    if "waypoints" in enabled:
        hand_edges = (
            np.flatnonzero(np.any(np.diff(ep.features[:, -2:] < 0.5, axis=0), axis=1))
            + 1
        ).tolist()
        required = sorted(set(hand_edges + [max(0, i - 1) for i in hand_edges]))
        details["waypoints"] = extract_waypoints(
            signal, epsilon=waypoint_error, mandatory=required
        )
        indices = details["waypoints"]["indices"]
        for i, score in zip(
            indices[1:-1], details["waypoints"]["importance"], strict=True
        ):
            if score > 1e-10:
                candidates.append(
                    _window(
                        ep,
                        int(ep.steps[i]),
                        window_s,
                        "waypoints",
                        score,
                        "trajectory_reconstruction",
                        {"removal_error_scaled": score, "not_a_failure_alarm": True},
                    )
                )
    if "pelt" in enabled:
        stride = max(1, round(ep.fps / 10))
        samples = np.arange(0, len(signal), stride)
        minimum = max(2, round(0.5 * ep.fps / stride))
        boundaries = pelt_boundaries(
            signal[samples], penalty=pelt_penalty, min_size=minimum
        )
        details["pelt"] = {
            "version": version("ruptures"),
            "stride_frames": stride,
            "penalty": pelt_penalty,
            "min_segment_samples": minimum,
            "boundary_frames": [int(ep.steps[samples[b]]) for b in boundaries],
        }
        for boundary in boundaries:
            score = float(
                np.linalg.norm(
                    np.mean(
                        signal[samples[max(0, boundary - minimum) : boundary]], axis=0
                    )
                    - np.mean(signal[samples[boundary : boundary + minimum]], axis=0)
                )
            )
            candidates.append(
                _window(
                    ep,
                    int(ep.steps[samples[boundary]]),
                    window_s,
                    "pelt",
                    score,
                    "signal_change",
                    {"local_mean_change_scaled": score, "not_a_failure_alarm": True},
                )
            )
    if "chunk_disagreement" in enabled:
        if ep.kind == "rollout":
            details["chunk_disagreement"] = chunk_overlap_scores(ep.source)
            for value in details["chunk_disagreement"]["scores"]:
                if value["token_rms"] > 1e-10:
                    candidates.append(
                        _window(
                            ep,
                            value["frame"],
                            window_s,
                            "chunk_disagreement",
                            value["token_rms"],
                            "prediction_disagreement",
                            value
                            | {"multimodal_sampling_can_disagree_on_success": True},
                        )
                    )
        else:
            details["chunk_disagreement"] = {
                "unavailable": "Demo stores executed actions, not overlapping policy predictions."
            }
    if method == "ensemble":
        # Reciprocal within-method ranks preserve units; they do not estimate probability.
        normalized = []
        for name in METHODS:
            own = sorted(
                [c for c in candidates if c["method"] == name],
                key=lambda c: (-c["raw_score"], c["anchor_frame"]),
            )
            for rank, candidate in enumerate(own, 1):
                normalized.append(
                    {
                        **candidate,
                        "original_method_score": candidate["raw_score"],
                        "raw_score": 1 / (rank + 1),
                    }
                )
        candidates = normalized
        for candidate in candidates:
            support = {
                c["method"]
                for c in candidates
                if abs(c["anchor_frame"] - candidate["anchor_frame"])
                <= window_s * ep.fps / 4
            }
            candidate["supporting_methods"] = sorted(support)
            candidate["raw_score"] *= 1 + 0.1 * (len(support) - 1)
    selected = select_windows(candidates, top_k=top_k)
    covered = {
        frame
        for candidate in selected
        for frame in range(candidate["start_frame"], candidate["end_frame"] + 1)
    }
    context_covered = covered | {
        frame
        for candidate in selected
        for context in candidate.get("related_windows", [])
        for frame in range(context["start_frame"], context["end_frame"] + 1)
    }
    return {
        "schema": "task1_critical_regions_v1",
        "source": str(ep.source),
        "source_sha256": ep.metadata["trajectory" if ep.states else "source"]["sha256"],
        "method": method,
        "native_success": ep.outcome,
        "terminal_reason": ep.terminal,
        "fps": ep.fps,
        "regions": selected,
        "candidate_count": len(candidates),
        "coverage_fraction": len(covered) / len(ep.steps),
        "coverage_including_context_fraction": len(context_covered) / len(ep.steps),
        "config": {
            "top_k": top_k,
            "window_s": window_s,
            "waypoint_error": waypoint_error,
            "pelt_penalty": pelt_penalty,
        },
        "features": {"names": names, "scales": scales, "terminal_flags_excluded": True},
        "details": details,
        "research_sources": {m: REFERENCES[m] for m in enabled if m in REFERENCES},
        "limits": [
            "Offline selection may use future frames; selected anchor is not online detection time.",
            "Keyframes, changes and prediction disagreement are review candidates, not proven causes.",
            "Scores across methods are not probabilities; ensemble uses reciprocal ranks and local agreement.",
            "Waypoint adaptation uses scaled state coordinates and full-resolution refinement, not the original controller or training method.",
            "Chunk disagreement uses one sample, not STAC distribution estimation or conformal calibration.",
        ],
        "causal_validation": "not_performed",
    }


def main() -> None:
    """Write a standalone critical-window report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--method", choices=(*METHODS, "ensemble"), default="ensemble")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--window-s", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = judge_critical_regions(args.source, args.method, args.top_k, args.window_s)
    write_json(args.output, report)
    print(
        json.dumps(
            {
                "report": str(args.output.resolve()),
                "regions": len(report["regions"]),
                "coverage_fraction": report["coverage_fraction"],
            }
        )
    )


if __name__ == "__main__":
    main()

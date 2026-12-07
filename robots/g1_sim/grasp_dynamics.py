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

"""Compare recorded hand motion around matched closure events on CPU."""

from __future__ import annotations

import math

import numpy as np

from robots.g1_sim.analysis_data import Episode, load_episode


def _rotation(quaternion: list[float]) -> np.ndarray:
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or np.linalg.norm(q) < 1e-12:
        raise ValueError("Expected a nonzero wxyz pose quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _closure_index(episode: Episode, frame: int, side: str) -> int:
    if not episode.states:
        raise ValueError("Expected recorded Task1 rollout states, not a demonstration")
    index = int(np.searchsorted(episode.steps, frame))
    if index == 0 or index >= len(episode.steps) or episode.steps[index] != frame:
        raise ValueError("Expected a recorded closure frame with its preceding frame")
    before = episode.states[index - 1]["hand_commands"][side]
    after = episode.states[index]["hand_commands"][side]
    if not before >= 0.5 > after:
        raise ValueError(
            f"Expected an open-to-closed {side} hand command at frame {frame}"
        )
    return index


def _motion(episode: Episode, index: int, anchor: int, side: str) -> dict:
    state = episode.states[index]
    original = episode.states[anchor]
    obj = np.asarray(state["rigid_states"]["object"][:3])
    wrist = np.asarray(state["wrist_poses"][side][:3])
    start_distance = np.linalg.norm(
        np.asarray(original["wrist_poses"][side][:3])
        - original["rigid_states"]["object"][:3]
    )
    velocity = None
    if index:
        velocity = (
            (wrist - episode.states[index - 1]["wrist_poses"][side][:3]) * episode.fps
        ).tolist()
    return {
        "frame": int(episode.steps[index]),
        "hand_command": float(state["hand_commands"][side]),
        "wrist_velocity_world_m_s": velocity,
        "wrist_object_distance_m": float(np.linalg.norm(wrist - obj)),
        "wrist_object_distance_change_from_closure_m": float(
            np.linalg.norm(wrist - obj) - start_distance
        ),
        "object_lift_from_closure_m": float(
            obj[2] - original["rigid_states"]["object"][2]
        ),
    }


def _first_run(mask: list[bool], count: int) -> int | None:
    run = 0
    for i, value in enumerate(mask):
        run = run + 1 if value else 0
        if run >= count:
            return i - count + 1
    return None


def compare_grasp_dynamics(
    source: str,
    closure_frame: int,
    reference: str,
    reference_closure_frame: int,
    side: str = "right",
    before_s: float = 0.32,
    after_s: float = 3.0,
) -> dict:
    """Compare measured fingers and wrist/object motion around two closures.

    Windows align by elapsed control time from each closure. Both inputs must
    be recorded Task1 attempts with equal control rates. Missing fingers remain
    unknown; a sustained difference suggests a review window, not a cause.
    """
    if side not in {"left", "right"}:
        raise ValueError("Expected side left or right")
    if not 0 <= before_s <= 5 or not 0 < after_s <= 10:
        raise ValueError("Expected before_s in [0, 5] and after_s in (0, 10]")
    a, b = load_episode(source), load_episode(reference)
    if a.fps != b.fps:
        raise ValueError("Expected matching control rates for framewise comparison")
    ai = _closure_index(a, closure_frame, side)
    bi = _closure_index(b, reference_closure_frame, side)
    pre, post = round(before_s * a.fps), round(after_s * a.fps)
    low = max(-pre, -ai, -bi)
    high = min(post, len(a.steps) - ai - 1, len(b.steps) - bi - 1)
    finger_names = [
        f"{side}_{finger}_{joint}_joint"
        for finger in ("index", "middle", "ring", "little", "thumb")
        for joint in range(1, 5 if finger == "thumb" else 3)
    ]
    available_a = set(a.states[ai]["joint_positions"])
    available_b = set(b.states[bi]["joint_positions"])
    common = [name for name in finger_names if name in available_a & available_b]
    alignment = []
    for offset in range(low, high + 1):
        sa, sb = a.states[ai + offset], b.states[bi + offset]
        try:
            qa = np.asarray([sa["joint_positions"][name] for name in common])
            qb = np.asarray([sb["joint_positions"][name] for name in common])
        except KeyError as error:
            raise ValueError(
                "Measured finger joints are missing within the window"
            ) from error
        if not np.isfinite(qa).all() or not np.isfinite(qb).all():
            raise ValueError("Expected finite measured finger joint positions")
        oa = _rotation(sa["rigid_states"]["object"][3:7])
        ob = _rotation(sb["rigid_states"]["object"][3:7])
        wa = _rotation(sa["wrist_poses"][side][3:7])
        wb = _rotation(sb["wrist_poses"][side][3:7])
        pa = oa.T @ (
            np.asarray(sa["wrist_poses"][side][:3]) - sa["rigid_states"]["object"][:3]
        )
        pb = ob.T @ (
            np.asarray(sb["wrist_poses"][side][:3]) - sb["rigid_states"]["object"][:3]
        )
        relative_rotation = (oa.T @ wa).T @ (ob.T @ wb)
        am, bm = _motion(a, ai + offset, ai, side), _motion(b, bi + offset, bi, side)
        alignment.append(
            {
                "offset_frames": offset,
                "time_from_closure_s": offset / a.fps,
                "source": am,
                "reference": bm,
                "both_closed": am["hand_command"] < 0.5 and bm["hand_command"] < 0.5,
                "source_finger_positions_rad": qa.tolist(),
                "reference_finger_positions_rad": qb.tolist(),
                "max_finger_gap_deg": float(np.rad2deg(np.max(np.abs(qa - qb))))
                if common
                else None,
                "wrist_object_position_gap_m": float(np.linalg.norm(pa - pb)),
                "wrist_object_orientation_gap_deg": math.degrees(
                    math.acos(
                        float(np.clip((np.trace(relative_rotation) - 1) / 2, -1, 1))
                    )
                ),
                "object_lift_gap_m": abs(
                    am["object_lift_from_closure_m"] - bm["object_lift_from_closure_m"]
                ),
            }
        )
    minimum = max(1, math.ceil(0.12 * a.fps))
    events = []
    for name, field, threshold in (
        ("measured_fingers_diverged", "max_finger_gap_deg", 15.0),
        ("object_lift_diverged", "object_lift_gap_m", 0.03),
    ):
        mask = [
            r["offset_frames"] >= 0
            and r["both_closed"]
            and r[field] is not None
            and r[field] >= threshold
            for r in alignment
        ]
        start = _first_run(mask, minimum)
        if start is not None:
            onset, confirmed = alignment[start], alignment[start + minimum - 1]
            events.append(
                {
                    "event": name,
                    "offset_frames": onset["offset_frames"],
                    "source_frame": onset["source"]["frame"],
                    "reference_frame": onset["reference"]["frame"],
                    "available_at_source_frame": confirmed["source"]["frame"],
                    "available_at_reference_frame": confirmed["reference"]["frame"],
                    "threshold": threshold,
                    "sustained_frames": minimum,
                    "interpretation": "observed_difference_not_verified_cause",
                }
            )
    events.sort(key=lambda event: event["offset_frames"])
    review = None
    if events:
        first = events[0]
        review_low = max(low, first["offset_frames"] - round(0.32 * a.fps))
        review_high = min(high, first["offset_frames"] + round(0.5 * a.fps))
        review = {
            "trigger": first["event"],
            "source_frames": [closure_frame + review_low, closure_frame + review_high],
            "reference_frames": [
                reference_closure_frame + review_low,
                reference_closure_frame + review_high,
            ],
            "causal_validation": "not_performed",
        }

    def provenance(ep: Episode, anchor: int) -> dict:
        return {
            "source": str(ep.source),
            "trajectory": ep.metadata["trajectory"],
            "closure_frame": anchor,
            "native_success": ep.outcome,
            "terminal_reason": ep.terminal,
            "videos": ep.videos,
            "warnings": ep.warnings,
        }

    closed = [r for r in alignment if r["offset_frames"] >= 0 and r["both_closed"]]
    finger_gaps = [
        r["max_finger_gap_deg"] for r in closed if r["max_finger_gap_deg"] is not None
    ]
    scene_a, scene_b = a.metadata.get("scenario"), b.metadata.get("scenario")
    return {
        "schema": "g1_grasp_dynamics_v1",
        "source": provenance(a, closure_frame),
        "reference": provenance(b, reference_closure_frame),
        "scene_manifest_equal": scene_a == scene_b
        if scene_a is not None and scene_b is not None
        else None,
        "alignment_method": "elapsed_control_time_from_verified_hand_command_closure",
        "control_hz": a.fps,
        "side": side,
        "requested_offset_frames": [-pre, post],
        "observed_offset_frames": [low, high],
        "window_complete": low == -pre and high == post,
        "finger_joint_names": common,
        "missing_source_finger_joints": [
            n for n in finger_names if n not in available_a
        ],
        "missing_reference_finger_joints": [
            n for n in finger_names if n not in available_b
        ],
        "summary": {
            "paired_samples": len(alignment),
            "both_closed_samples_after_closure": len(closed),
            "max_finger_gap_while_both_closed_deg": max(finger_gaps)
            if finger_gaps
            else None,
            "max_object_lift_gap_while_both_closed_m": max(
                (r["object_lift_gap_m"] for r in closed), default=None
            ),
        },
        "events": events,
        "key_review_window": review,
        "alignment": alignment,
        "limitations": [
            "Review thresholds are uncalibrated heuristics, not online triggers or causal proof.",
            "Hand commands do not establish actual contact; finger differences may follow a missed grasp.",
            "Wrist origin is not a calibrated fingertip contact point.",
            "Visibility and actual policy input images are not evaluated.",
            "World velocities are recorded per source; scene equality does not imply matching hidden state.",
            "No event in a partial window does not prove absence of later divergence.",
        ],
    }

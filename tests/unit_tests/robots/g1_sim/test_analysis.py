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

"""Check temporal evidence, source labels, data corruption, and reference contracts."""

import json
from pathlib import Path

import numpy as np
import pytest

from robots.g1_sim.analysis import (
    build_reference_index,
    compare_segments,
    diagnose_episode,
    find_reference_segments,
    segment_task1,
)
from robots.g1_sim.analysis_data import (
    JOINTS,
    TASK_PROMPT,
    inspect_episode,
    load_episode,
)


def rollout(root: Path, *, outcome=None, lift=False, shift=0.0) -> Path:
    root.mkdir()
    (root / "analysis-meta.json").write_text(
        json.dumps(
            {"schema": "g1_task1_analysis_v1", "task": "task1", "control_hz": 50}
        )
    )
    records = []
    for frame in range(81):
        state = {
            "steps": frame,
            "joint_positions": dict.fromkeys(JOINTS, shift),
            "root_pose": [0, 0, 0.8, 1, 0, 0, 0],
            "root_velocity": [0.2, 0, 0, 0, 0, 0],
            "hand_commands": {"left": 1, "right": 1 if frame < 20 else 0},
            "rigid_states": {
                "object": [
                    0,
                    0,
                    0.8 + (0.06 if lift and frame >= 25 else 0),
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                "placement": [0, 0, 0.9, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            },
            "wrist_poses": {
                side: [0.1, 0, 0.8, 1, 0, 0, 0] for side in ("left", "right")
            },
            "native_success": outcome if frame == 80 else None,
            "terminal_reason": ("success" if outcome else "horizon")
            if frame == 80 and outcome is not None
            else None,
            "fall": False,
            "success_metrics": {"ok": outcome is True and frame == 80, "reasons": []},
        }
        records.append(
            {"state": state, "action": None if frame == 0 else {"kind": "policy"}}
        )
    (root / "trajectory.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    return root


def test_initial_frame_without_action_and_censored_outcome(tmp_path):
    source = rollout(tmp_path / "attempt")
    report = inspect_episode(str(source))
    assert report["frames"] == 81
    assert report["native_success"] is None
    assert any("Censored" in warning for warning in report["warnings"])
    diagnosis = diagnose_episode(str(source))
    assert diagnosis["episode"]["native_success"] is None
    assert not diagnosis["candidates"]
    assert diagnosis["closure_outcomes"][0]["closed_interval_complete"] is False
    failed = rollout(tmp_path / "failed", outcome=False)
    diagnosis = diagnose_episode(str(failed))
    assert diagnosis["candidates"][0]["symptom_frame"] == 80
    assert diagnosis["candidates"][0]["candidate_cause_window"] == [0, 20]
    assert diagnosis["candidates"][0]["causal_validation"] == "not_performed"


def test_closing_hand_is_not_lifting_and_recovered_success_is_not_failure(tmp_path):
    closed = rollout(tmp_path / "closed", outcome=True)
    lifted = rollout(tmp_path / "lifted", outcome=True, lift=True)
    assert "object_lifted" not in [
        e["event"] for e in segment_task1(str(closed))["events"]
    ]
    events = segment_task1(str(lifted))["events"]
    assert next(e for e in events if e["event"] == "object_lifted")["frame"] == 25
    assert not diagnose_episode(str(lifted))["candidates"]
    assert diagnose_episode(str(closed))["episode"]["native_success"] is True


@pytest.mark.parametrize("lift_frames", [[25], list(range(50, 81))])
def test_brief_spike_or_lift_after_reopening_does_not_clear_failed_pickup(
    tmp_path, lift_frames
):
    source = rollout(tmp_path / "attempt", outcome=False)
    path = source / "trajectory.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for frame in range(50, 81):
        records[frame]["state"]["hand_commands"]["right"] = 1
    for frame in lift_frames:
        records[frame]["state"]["rigid_states"]["object"][2] = 0.86
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    result = diagnose_episode(str(source))
    assert result["closure_outcomes"][0]["lift_delay_s"] is None
    assert result["candidates"][0]["observations"]["closure_frame"] == 20
    assert result["candidates"][0]["symptom_frame"] == 50


def test_sustained_lift_records_when_evidence_becomes_available(tmp_path):
    result = diagnose_episode(
        str(rollout(tmp_path / "attempt", outcome=True, lift=True))
    )
    outcome = result["closure_outcomes"][0]
    assert outcome["lift_delay_s"] == pytest.approx(0.1)
    assert outcome["lift_confirmed_frame"] == 30
    assert not result["candidates"]


@pytest.mark.parametrize("corruption", ["gap", "nan"])
def test_corrupt_trajectory_rejected(tmp_path, corruption):
    source = rollout(tmp_path / "attempt")
    path = source / "trajectory.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if corruption == "gap":
        records.pop(20)
    else:
        records[10]["state"]["rigid_states"]["object"][0] = float("nan")
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(ValueError):
        load_episode(source)


def test_reference_index_excludes_failures_and_unknown_outcomes(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    good = rollout(sources / "good", outcome=True, lift=True)
    rollout(sources / "bad", outcome=False)
    rollout(sources / "incomplete")
    query = rollout(tmp_path / "query", outcome=False)
    index = tmp_path / "index.json"
    result = build_reference_index([str(sources)], str(index))
    assert result["excluded"] == 2
    references = find_reference_segments(str(query), 0, 45, str(index), side="right")
    assert references["references"][0]["source"] == str(good)
    assert references["references"][0]["label"] == "native_success"
    assert references["references"][0]["posture_distance"] == 0
    with (good / "trajectory.jsonl").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError):
        find_reference_segments(str(query), 0, 45, str(index))


def test_comparison_reports_difference_without_claiming_cause(tmp_path):
    query = rollout(tmp_path / "query")
    reference = rollout(tmp_path / "ref", outcome=True, shift=0.2)
    result = compare_segments(str(query), 0, 60, str(reference), 0, 60)
    assert result["mean_rms_difference"] > 0.1
    assert result["evidence_level"] == "descriptive_comparison"
    assert result["alignment"][0]["query_frame"] == 0
    assert result["alignment"][-1]["query_frame"] == 60
    with pytest.raises(ValueError, match="window"):
        compare_segments(str(query), 20, 10, str(reference), 0, 60)


def test_demo_layout_and_unverified_success(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    root = tmp_path / "task1"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(
        json.dumps({"fps": 50, "features": {"observation.state": {"shape": [34]}}})
    )
    (root / "meta/tasks.jsonl").write_text(json.dumps({"task": TASK_PROMPT}))
    path = root / "data/chunk-000/episode_000000.parquet"
    path.parent.mkdir(parents=True)
    state = np.tile(np.arange(34), (10, 1))
    pq.write_table(
        pa.table(
            {
                "observation.state": state.tolist(),
                "action": np.zeros((10, 66)).tolist(),
                "frame_index": list(range(10)),
                "timestamp": (np.arange(10) / 50).tolist(),
                "episode_index": [0] * 10,
            }
        ),
        path,
    )
    ep = load_episode(path)
    assert ep.features[0, 14] == 16
    assert ep.features[0, -2:].tolist() == [14, 15]
    assert ep.outcome is None and not ep.states
    assert ep.metadata["reference_label"] == "demonstration_unverified"


def test_short_close_pulse_is_insufficient_evidence_not_failed_grasp(tmp_path):
    source = rollout(tmp_path / "pulse", outcome=False)
    path = source / "trajectory.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows[23:]:
        row["state"]["hand_commands"]["right"] = 1
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = diagnose_episode(str(source))
    assert result["candidates"] == []
    assert result["diagnosis_status"] == "unresolved_failure"
    assert result["closure_outcomes"][0]["closed_duration_frames"] == 3
    assert result["closure_outcomes"][0]["sufficient_observation_duration"] is False


@pytest.mark.parametrize("outside,brief", [(True, False), (False, False), (True, True)])
def test_descent_after_lift_distinguishes_target_placement_and_brief_motion(
    tmp_path, outside, brief
):
    source = rollout(tmp_path / "descent", outcome=False, lift=True)
    path = source / "trajectory.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows[50 : 53 if brief else 81]:
        obj = row["state"]["rigid_states"]["object"]
        obj[2] = 0.8
        obj[1] = 0.4 if outside else 0
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = diagnose_episode(str(source))
    candidates = [
        c
        for c in result["candidates"]
        if c["symptom"] == "object_descended_outside_target"
    ]
    if not outside or brief:
        assert candidates == []
    else:
        assert len(candidates) == 1
        candidate = candidates[0]
        assert candidate["symptom_frame"] == 50
        assert candidate["available_at_frame"] == 55
        assert candidate["observations"]["preceding_lift_frame"] == 25
        assert candidate["observations"]["preceding_close_frame"] == 20
        assert candidate["causal_validation"] == "not_performed"
        reference = rollout(tmp_path / "success", outcome=True, lift=True)
        index = tmp_path / "references.json"
        build_reference_index([str(reference)], str(index))
        enriched = diagnose_episode(str(source), str(index))
        assert enriched["candidates"][0]["references"][0]["label"] == "native_success"


def test_isolated_lift_spike_does_not_create_transport_loss_diagnosis(tmp_path):
    source = rollout(tmp_path / "spike", outcome=False)
    path = source / "trajectory.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[25]["state"]["rigid_states"]["object"][2] = 0.86
    for row in rows[26:]:
        row["state"]["rigid_states"]["object"][1] = 0.4
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = diagnose_episode(str(source))
    assert [c["symptom"] for c in result["candidates"]] == [
        "no_object_lift_after_closure"
    ]


def restored_rollout(root, frame=30):
    source = rollout(root, outcome=False, lift=True)
    trajectory = source / "trajectory.jsonl"
    rows = [json.loads(line) for line in trajectory.read_text().splitlines()]
    state = json.loads(json.dumps(rows[frame]["state"]))
    # The replay drifts vertically; physical alignment removes that drift.
    for row in rows[1 : frame + 1]:
        row["action"]["kind"] = "replay"
        row["state"]["rigid_states"]["object"][2] += 0.2
    trajectory.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (source / "restored-state.json").write_text(json.dumps(state))
    (source / "restore-progress.json").write_text(
        json.dumps(
            {
                "done": True,
                "physical_state_matches": True,
                "controller": {"controller_targets_match": True},
                "target_frame": frame,
                "current_frame": frame,
                "source": "/recorded/source",
                "source_sha256": "a" * 64,
            }
        )
    )
    return source, state


def test_restored_analysis_excludes_replay_and_uses_aligned_anchor(tmp_path):
    source, aligned = restored_rollout(tmp_path / "restored")
    before = (source / "trajectory.jsonl").read_bytes()
    episode = load_episode(source)
    assert episode.steps.tolist() == list(range(30, 81))
    assert episode.states[0] == aligned
    assert episode.metadata["restoration"]["excluded_replay_frames"] == 30
    assert episode.outcome is False
    assert any("replay prefix is excluded" in w for w in episode.warnings)
    events = segment_task1(str(source))["events"]
    assert all(event["frame"] >= 30 for event in events)
    assert not any(event["event"] == "object_descended" for event in events)
    assert (source / "trajectory.jsonl").read_bytes() == before


@pytest.mark.parametrize(
    "change",
    [
        "missing_state",
        "missing_checks",
        "physical",
        "controller",
        "frame",
        "late_replay",
        "gap",
    ],
)
def test_incomplete_or_inconsistent_restoration_is_not_analyzed(tmp_path, change):
    source, aligned = restored_rollout(tmp_path / "restored")
    if change == "missing_state":
        (source / "restored-state.json").unlink()
    elif change == "missing_checks":
        (source / "restore-progress.json").unlink()
    elif change in {"physical", "controller", "frame"}:
        path = source / "restore-progress.json"
        progress = json.loads(path.read_text())
        if change == "physical":
            progress["physical_state_matches"] = False
        elif change == "controller":
            progress["controller"]["controller_targets_match"] = False
        else:
            progress["target_frame"] += 1
        path.write_text(json.dumps(progress))
    else:
        path = source / "trajectory.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if change == "late_replay":
            rows[50]["action"]["kind"] = "replay"
        else:
            rows[10]["state"]["steps"] = 11
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Expected"):
        load_episode(source)


def test_restore_at_zero_has_no_replay_prefix(tmp_path):
    source, aligned = restored_rollout(tmp_path / "restored", frame=0)
    episode = load_episode(source)
    assert len(episode.steps) == 81 and episode.states[0] == aligned
    assert episode.metadata["restoration"]["excluded_replay_frames"] == 0

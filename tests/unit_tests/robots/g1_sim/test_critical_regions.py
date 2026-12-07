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

"""Check key-window selection against known trace changes and prediction alignment."""

import json

import numpy as np
import pytest

from robots.g1_sim.critical_regions import (
    chunk_overlap_scores,
    extract_waypoints,
    judge_critical_regions,
    pelt_boundaries,
    reconstruction_error,
    select_windows,
)
from tests.unit_tests.robots.g1_sim.test_analysis import rollout


def test_waypoints_compress_linear_motion_and_preserve_narrow_spike():
    signal = np.arange(101, dtype=float)[:, None] / 100
    linear = extract_waypoints(signal, epsilon=0.01, max_grid=10)
    assert linear["indices"] == [0, 100]
    signal[53] += 2
    result = extract_waypoints(signal, epsilon=0.1, max_grid=10)
    assert 53 in result["indices"]
    assert result["full_resolution_refinements"] > 0
    assert np.max(reconstruction_error(signal, result["indices"])) <= 0.1 + 1e-12


def test_waypoints_preserve_required_gripper_boundaries():
    result = extract_waypoints(np.zeros((80, 2)), epsilon=0.5, mandatory=[29, 30])
    assert result["indices"] == [0, 29, 30, 79]


def test_pelt_detects_known_change_and_leaves_constant_signal_empty():
    pytest.importorskip("ruptures")
    assert pelt_boundaries(np.zeros((100, 2)), penalty=12) == []
    signal = np.zeros((100, 2))
    signal[40:, 0] = 5
    assert pelt_boundaries(signal, penalty=12) == [40]


def prediction(root, start, values, corrected=False):
    directory = root / f"action_{start:06d}"
    directory.mkdir()
    (directory / "steps.jsonl").write_text(
        json.dumps({"kind": "correction" if corrected else "policy"}) + "\n"
    )
    np.savez(
        directory / "prediction_0000.npz",
        token=np.repeat(np.asarray(values)[None, :, None], 64, axis=2),
        left=np.ones((1, len(values), 1)),
        right=np.ones((1, len(values), 1)),
    )


def test_chunk_overlap_compares_same_absolute_times_and_skips_interventions(tmp_path):
    prediction(tmp_path, 0, [0, 1, 2, 3])
    prediction(tmp_path, 2, [2, 3, 4, 5])
    prediction(tmp_path, 4, [5, 6, 7, 8])
    prediction(tmp_path, 6, [50, 50, 50, 50], corrected=True)
    result = chunk_overlap_scores(tmp_path)
    assert [s["token_rms"] for s in result["scores"]] == [0, 1]
    assert [s["frame"] for s in result["scores"]] == [2, 4]
    assert result["scores"][0]["overlap_steps"] == 2
    assert result["skipped_pairs"] == 1
    assert result["calibrated_failure_probability"] is False


def test_nonfinite_prediction_is_not_silently_ranked(tmp_path):
    prediction(tmp_path, 0, [0, 1, np.nan, 3])
    with pytest.raises(ValueError, match="Nonfinite"):
        chunk_overlap_scores(tmp_path)


def test_window_budget_and_suppression():
    candidates = [
        {
            "anchor_frame": a,
            "start_frame": a - 10,
            "end_frame": a + 10,
            "raw_score": score,
        }
        for a, score in [(50, 3), (52, 2), (90, 1)]
    ]
    result = select_windows(candidates, top_k=2)
    assert [r["anchor_frame"] for r in result] == [50, 90]


def test_structural_methods_do_not_use_terminal_success_labels(tmp_path):
    pytest.importorskip("ruptures")
    a = rollout(tmp_path / "success", outcome=True, lift=True)
    b = rollout(tmp_path / "failure", outcome=False, lift=True)
    for method in ("waypoints", "pelt"):
        first = judge_critical_regions(str(a), method, top_k=3, window_s=0.4)
        second = judge_critical_regions(str(b), method, top_k=3, window_s=0.4)
        assert first["regions"] == second["regions"]
        assert first["causal_validation"] == "not_performed"
        assert len(first["regions"]) <= 3


def test_loss_outside_target_is_high_priority_and_preserves_earlier_evidence(tmp_path):
    path = rollout(tmp_path / "failure", outcome=False, lift=True)
    records = [
        json.loads(l) for l in (path / "trajectory.jsonl").read_text().splitlines()
    ]
    for record in records[50:]:
        record["state"]["rigid_states"]["object"][2] = 0.1
        record["state"]["rigid_states"]["object"][1] = 0.4
    (path / "trajectory.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    result = judge_critical_regions(str(path), "events", top_k=3, window_s=0.4)
    loss = result["regions"][0]
    assert loss["kind"] == "object_below_initial_surface_outside_target"
    assert loss["anchor_frame"] == 50
    assert loss["evidence"]["available_at_frame"] == 55
    assert loss["evidence"]["preceding_event"]["frame"] == 25
    assert loss["causal_validation"] == "not_performed"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_s": float("nan")},
        {"method": "unknown"},
        {"top_k": 0},
        {"waypoint_error": 0},
    ],
)
def test_invalid_selector_inputs_rejected(tmp_path, kwargs):
    with pytest.raises(ValueError):
        judge_critical_regions(str(tmp_path / "unused"), **kwargs)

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

"""Check interval metrics and equal-budget baselines independently of selectors."""

import pytest

from robots.g1_sim.critical_evaluation import baseline_windows, window_metrics


def test_coverage_uses_union_and_inclusive_frames():
    regions = [
        {"start_frame": 10, "end_frame": 20},
        {"start_frame": 15, "end_frame": 25},
    ]
    annotations = [
        {"label": "hit", "start_frame": 20, "end_frame": 29},
        {"label": "miss", "start_frame": 50, "end_frame": 60},
    ]
    result = window_metrics(regions, annotations, 0, 99)
    assert result["coverage_fraction"] == pytest.approx(0.16)
    assert result["event_hits"] == 1
    assert result["events"][0]["fraction_covered"] == pytest.approx(0.6)
    assert result["unannotated_time_is_negative"] is False


def test_unannotated_episode_has_no_accuracy():
    result = window_metrics([], [], 0, 10)
    assert result["annotated_events"] == 0
    assert result["coverage_fraction"] == 0
    with pytest.raises(ValueError, match="inside"):
        window_metrics([{"start_frame": -1, "end_frame": 2}], [], 0, 10)


def test_random_baseline_is_reproducible_and_matches_uniform_budget():
    uniform = baseline_windows(0, 2000, 50, 3, 2.0)
    random = baseline_windows(0, 2000, 50, 3, 2.0, seed=42)
    assert random == baseline_windows(0, 2000, 50, 3, 2.0, seed=42)
    assert random != uniform
    assert (
        window_metrics(random, [], 0, 2000)["coverage_fraction"]
        == window_metrics(uniform, [], 0, 2000)["coverage_fraction"]
    )
    assert len(random) == 3
    short = baseline_windows(0, 10, 50, 3, 2.0)
    assert short == [{"start_frame": 0, "end_frame": 10}]

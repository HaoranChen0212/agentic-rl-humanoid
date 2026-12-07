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

"""Committed RSI results preserve source, anchor and round isolation."""

import hashlib
import json

import pytest

from robots.g1_sim.intervention_experience import find_intervention_experience


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def rsi(tmp_path):
    row = {"sample_id": 392, "attempt": "/original", "trajectory_sha256": "hash"}
    cohort_hash = write(tmp_path / "cohort.json", {"failures": [row]})
    plan = {
        "sample_id": 392,
        "source": "/original",
        "trajectory_sha256": "hash",
        "restore_frame": 401,
        "fixed_initial_state": {},
        "fixed_restore_state": {},
        "scenario": {},
        "source_metadata_sha256": "metadata",
        "cause": "grasp",
        "objective": "task",
    }
    write(tmp_path / "anchors.json", {"anchors": [plan], "cohort_sha256": cohort_hash})
    for number in (1, 2, 3):
        folder = tmp_path / f"rounds/r{number:02d}/slots/392"
        plan_hash = write(folder / "plan.json", plan)
        reservation_hash = write(
            folder / "reserved.json",
            {
                "round": number,
                "sample_id": 392,
                "consumed": True,
                "plan_sha256": plan_hash,
            },
        )
        evidence_hash = write(
            folder / "evidence.json", {"sample_id": 392, "native_success": False}
        )
        review_hash = write(
            folder / "review/decision.json", {"decision_owner": "native"}
        )
        if number != 3:
            write(
                folder / "completed.json",
                {
                    "consumed": True,
                    "native_success": False,
                    "evidence_sha256": evidence_hash,
                    "review_sha256": review_hash,
                    "reserved_sha256": reservation_hash,
                },
            )
    return tmp_path


def test_cutoff_and_uncommitted_exclusion(rsi):
    result = find_intervention_experience(
        str(rsi),
        392,
        before_round=2,
        historical=True,
        source_sha256="hash",
        anchor_frame=401,
    )
    assert result["matched_completed"] == 1
    assert result["examples"]["failure"][0]["round"] == 1
    assert (
        find_intervention_experience(str(rsi), before_round=4)["matched_completed"] == 2
    )
    assert not (rsi / "started.json").exists()


def test_missing_cutoff_and_tampering_fail(rsi):
    with pytest.raises(ValueError, match="before_round"):
        find_intervention_experience(str(rsi))
    write(rsi / "rounds/r01/slots/392/evidence.json", {"native_success": True})
    with pytest.raises(ValueError, match="changed"):
        find_intervention_experience(str(rsi), before_round=2)


@pytest.mark.parametrize("filters", [{"source_sha256": "wrong"}, {"anchor_frame": 402}])
def test_exact_identity_filters_do_not_return_different_anchor(rsi, filters):
    assert (
        find_intervention_experience(str(rsi), before_round=3, **filters)[
            "matched_completed"
        ]
        == 0
    )


def test_resealed_plan_cannot_change_source_anchor(rsi):
    folder = rsi / "rounds/r01/slots/392"
    plan = json.loads((folder / "plan.json").read_text())
    plan["restore_frame"] = 402
    reservation = json.loads((folder / "reserved.json").read_text())
    reservation["plan_sha256"] = write(folder / "plan.json", plan)
    done = json.loads((folder / "completed.json").read_text())
    done["reserved_sha256"] = write(folder / "reserved.json", reservation)
    write(folder / "completed.json", done)
    with pytest.raises(ValueError, match="anchor mismatch"):
        find_intervention_experience(str(rsi), before_round=2)

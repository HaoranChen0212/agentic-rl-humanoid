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

"""Test cause separation, review provenance and native outcome semantics."""

import json

import pytest

from robots.g1_sim.analysis_data import fingerprint
from robots.g1_sim.failure_attribution import attribute_task1_failure
from tests.unit_tests.robots.g1_sim.test_analysis import rollout


def loss(tmp_path, *, opened=False, reclosed=False, recovered=False):
    source = rollout(tmp_path / "attempt", outcome=False, lift=True)
    path = source / "trajectory.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for i, r in enumerate(records):
        s = r["state"]
        s["rigid_states"]["placement"][0] = 1.0
        s["wrist_poses"]["right"][:3] = [0, 0, 0.86]
        if i >= 50:
            s["rigid_states"]["object"][2] = 0.8
        if opened and i >= 45:
            s["hand_commands"]["right"] = 1
        if reclosed and i >= 48:
            s["hand_commands"]["right"] = 0
        if recovered and i >= 65:
            s["rigid_states"]["object"][2] = 0.86
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return source


def category(report, code):
    return next(c for c in report["categories"] if c["code"] == code)


def review(tmp_path, source, findings):
    artifact = tmp_path / "reviewed-frame.txt"
    artifact.write_text("fixture artifact representing an external observation")
    path = tmp_path / "review.json"
    path.write_text(
        json.dumps(
            {
                "schema": "task1_attribution_review_v1",
                "reviewer": "test reviewer",
                "trajectory_sha256": fingerprint(source / "trajectory.jsonl")["sha256"],
                "findings": [
                    {
                        "frames": [20, 50],
                        "evidence_path": artifact.name,
                        "evidence_kind": "video",
                        "event_frame": 30,
                        "loss_frame": 45,
                        "note": "Reviewed sequence",
                        **f,
                    }
                    for f in findings
                ],
            }
        )
    )
    return str(path)


def test_no_lift_does_not_prove_bad_grasp_reachability_or_visibility(tmp_path):
    source = rollout(tmp_path / "attempt", outcome=False)
    r = attribute_task1_failure(str(source))
    assert category(r, "grasp_misaligned")["status"] == "candidate"
    assert category(r, "grasp_timing")["status"] == "candidate"
    for code in ["target_out_of_reach", "target_not_visible", "transport_collision"]:
        assert category(r, code)["status"] == "insufficient_evidence"
    assert r["summary"]["classification"] == "unresolved"


def test_closed_hand_separation_is_slip_candidate_not_collision_proof(tmp_path):
    r = attribute_task1_failure(str(loss(tmp_path)))
    assert category(r, "transport_slip")["status"] == "candidate"
    assert category(r, "transport_collision")["status"] == "insufficient_evidence"
    assert category(r, "premature_release")["status"] == "insufficient_evidence"


def test_opening_before_descent_supports_release_without_causal_claim(tmp_path):
    r = attribute_task1_failure(str(loss(tmp_path, opened=True)))
    assert category(r, "premature_release")["status"] == "supported"
    assert category(r, "transport_slip")["status"] != "supported"
    assert r["summary"]["task_failure_cause_confirmed"] is False


def test_open_then_reclose_does_not_support_premature_release(tmp_path):
    r = attribute_task1_failure(str(loss(tmp_path, opened=True, reclosed=True)))
    assert category(r, "premature_release")["status"] != "supported"


def test_wrong_hand_and_outside_window_do_not_inherit_loss(tmp_path):
    source = loss(tmp_path, opened=True)
    left = attribute_task1_failure(str(source), side="left")
    assert not left["summary"]["supported_causes"]
    early = attribute_task1_failure(str(source), 0, 15)
    assert not early["symptoms"]
    assert not early["summary"]["candidate_causes"]


def test_recovered_event_remains_explicit(tmp_path):
    r = attribute_task1_failure(str(loss(tmp_path, recovered=True)))
    assert r["symptoms"][0]["later_lift_frames"] == [65]
    assert r["symptoms"][0]["recovery_status"] == "later_lift_observed"


@pytest.mark.parametrize(
    "outcome,expected", [(True, "success"), (None, "unknown"), (False, "failure")]
)
def test_native_outcome_is_not_redefined_by_symptoms(tmp_path, outcome, expected):
    source = rollout(tmp_path / "attempt", outcome=outcome)
    assert attribute_task1_failure(str(source))["native_outcome"] == expected


def test_review_support_and_contradiction_preserve_conflict(tmp_path):
    source = loss(tmp_path)
    path = review(
        tmp_path,
        source,
        [
            {"cause": "transport_collision", "assessment": "supports"},
            {"cause": "transport_collision", "assessment": "contradicts"},
        ],
    )
    r = attribute_task1_failure(str(source), review_path=path)
    c = category(r, "transport_collision")
    assert c["status"] == "conflicting"
    assert c["evidence"][0]["artifact"]["sha256"]
    assert c["counterevidence"][0]["reviewer"] == "test reviewer"


def test_attribution_report_error_identifies_required_review_format(tmp_path):
    source = rollout(tmp_path / "attempt", outcome=False)
    report = attribute_task1_failure(str(source))
    path = tmp_path / "attribution.json"
    path.write_text(json.dumps(report))
    original = fingerprint(source / "trajectory.jsonl")

    with pytest.raises(ValueError) as rejected:
        attribute_task1_failure(str(source), review_path=str(path))

    message = str(rejected.value)
    assert "review_path" in message
    assert "task1_attribution_review_v1" in message
    assert repr(report["schema"]) in message
    assert "findings" in message
    assert fingerprint(source / "trajectory.jsonl") == original


@pytest.mark.parametrize(
    "cause,kind", [("target_not_visible", "video"), ("target_out_of_reach", "video")]
)
def test_visibility_and_reachability_require_specific_evidence(tmp_path, cause, kind):
    source = loss(tmp_path)
    path = review(
        tmp_path,
        source,
        [{"cause": cause, "assessment": "supports", "evidence_kind": kind}],
    )
    with pytest.raises(ValueError):
        attribute_task1_failure(str(source), review_path=path)


def test_missing_artifact_wrong_hash_and_invalid_scope_are_rejected(tmp_path):
    source = loss(tmp_path)
    path = review(
        tmp_path, source, [{"cause": "transport_slip", "assessment": "supports"}]
    )
    with pytest.raises(ValueError, match="bounded"):
        attribute_task1_failure(str(source), 60, 80, review_path=path)
    (tmp_path / "reviewed-frame.txt").unlink()
    with pytest.raises(ValueError, match="existing"):
        attribute_task1_failure(str(source), review_path=path)
    data = json.loads(open(path).read())
    data["trajectory_sha256"] = "wrong"
    open(path, "w").write(json.dumps(data))
    with pytest.raises(ValueError, match="SHA256"):
        attribute_task1_failure(str(source), review_path=path)


def test_collision_after_loss_cannot_support_attribution(tmp_path):
    source = loss(tmp_path)
    path = review(
        tmp_path,
        source,
        [
            {
                "cause": "transport_collision",
                "assessment": "supports",
                "event_frame": 45,
                "loss_frame": 30,
            }
        ],
    )
    with pytest.raises(ValueError, match="before loss_frame"):
        attribute_task1_failure(str(source), review_path=path)


def test_reviewed_visibility_and_reachability_are_provenance_bound_hypotheses(tmp_path):
    source = rollout(tmp_path / "attempt", outcome=False)
    path = review(
        tmp_path,
        source,
        [
            {
                "cause": "target_not_visible",
                "assessment": "supports",
                "evidence_kind": "policy_input",
            },
            {
                "cause": "target_out_of_reach",
                "assessment": "supports",
                "evidence_kind": "reachability",
            },
        ],
    )
    report = attribute_task1_failure(str(source), review_path=path)
    assert report["summary"]["supported_causes"] == [
        "target_out_of_reach",
        "target_not_visible",
    ]
    assert report["causal_validation"] == "not_performed"
    assert (
        category(report, "target_not_visible")["evidence"][0]["reviewer"]
        == "test reviewer"
    )

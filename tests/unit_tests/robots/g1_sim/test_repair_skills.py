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

"""Category selection and reviewed evidence survive native memory publication."""

import json
from pathlib import Path

import pytest

from robots.g1_sim.failure_attribution import TAXONOMY, attribute_task1_failure
from robots.g1_sim.repair_methods import plan_task1_repair
from robots.g1_sim.repair_skills import (
    CAUSE_SKILLS,
    load_repair_skill,
    write_repair_skill_update,
)
from tests.unit_tests.robots.g1_sim.test_analysis import rollout
from tests.unit_tests.robots.g1_sim.test_exploration import SimulatorRPC, build, review


def saved_attribution(root, digest="digest"):
    path = root / "attribution.json"
    path.write_text(
        json.dumps(
            {
                "schema": "task1_failure_attribution_v2",
                "native_outcome": "failure",
                "source": "source",
                "trajectory_sha256": digest,
                "side": "right",
                "categories": [{"code": c, "status": "candidate"} for c in TAXONOMY],
            }
        )
    )
    return str(path)


@pytest.mark.parametrize("cause", list(TAXONOMY))
def test_every_category_loads_its_own_versioned_skill(tmp_path, cause):
    plan = plan_task1_repair(saved_attribution(tmp_path), cause)
    skill = plan["skill"]
    assert skill["id"] == CAUSE_SKILLS[cause]
    assert skill["cause"] == cause
    assert skill["revision"] == load_repair_skill(cause)["revision"]
    assert Path(skill["base"]["path"]).is_file()
    assert plan["executed"] is False
    if cause == "grasp_misaligned":
        assert skill["validation"] == "single_anchor_evidence"
        assert skill["references"]
    else:
        assert skill["validation"] == "method_only"


def test_attribution_routes_only_candidate_or_supported_causes(tmp_path):
    source = rollout(tmp_path / "source", outcome=False)
    result = attribute_task1_failure(str(source))
    statuses = {c["code"]: c["status"] for c in result["categories"]}
    assert result["repair_skill_routes"]
    assert all(
        r["cause_status"] == statuses[r["cause"]] for r in result["repair_skill_routes"]
    )
    assert all(
        r["cause_status"] in {"candidate", "supported"}
        for r in result["repair_skill_routes"]
    )


def test_review_updates_selected_skill_and_next_attempt_reads_it(tmp_path):
    rpc = SimulatorRPC()
    tk = build(tmp_path, rpc)
    try:
        count = len(rpc.calls)
        selected = tk.execute_tool(
            "plan_task1_repair",
            {
                "attribution_path": saved_attribution(tmp_path),
                "cause": "grasp_misaligned",
            },
        )
        assert not selected.is_error
        assert len(rpc.calls) == count
        original_revision = selected.data["skill"]["revision"]
        tk.execute_tool("move_eef_to", {"arm": "right", "xyz": [0.1, 0, 1]})
        result = review(tk, tmp_path)
        assert not result.is_error
        update = Path(result.data["skill_update_path"])
        assert update.is_file()
        archive = Path(result.data["archive"])
        assert write_repair_skill_update(archive, tk.inbox, tk.recipe_tag) == update
        assert len(list(tk.inbox.glob("g1-repair-*.md"))) == 1
        assert tk.execute_tool("reset", {}).is_error is False
        second = tk.execute_tool(
            "plan_task1_repair",
            {
                "attribution_path": saved_attribution(tmp_path),
                "cause": "grasp_misaligned",
            },
        ).data["skill"]
        assert second["revision"] != original_revision
        assert second["updates"][0]["status"] == "current_run_draft"
        assert len(second["updates"]) == 1
        other = tk.execute_tool(
            "get_task1_repair_skill", {"cause": "target_not_visible"}
        )
        assert other.data["updates"] == []
        assert not review(tk, tmp_path).is_error
        merged = tk.memory.merge_memory(
            cell_tag="cell", run_state_dir=tmp_path, solved=False
        )
        assert merged["global"] == 2 and merged["conflicts"] == 0
        next_run = load_repair_skill("grasp_misaligned", tk.memory.root)
        assert len(next_run["updates"]) == 2
        assert all(u["status"] == "published" for u in next_run["updates"])
        assert all(
            '"native_success": false' in u["content"] for u in next_run["updates"]
        )
        assert all('"intervention_steps"' in u["content"] for u in next_run["updates"])
        assert len({u["id"] for u in next_run["updates"]}) == 2
    finally:
        tk.close()


def test_wrong_trajectory_cannot_select_skill_and_unselected_review_invents_no_cause(
    tmp_path,
):
    rpc = SimulatorRPC()
    tk = build(tmp_path, rpc)
    try:
        wrong = tk.execute_tool(
            "plan_task1_repair",
            {
                "attribution_path": saved_attribution(tmp_path, "different"),
                "cause": "grasp_misaligned",
            },
        )
        assert wrong.is_error and "repair_skill" not in tk.current
        result = review(tk, tmp_path)
        assert not result.is_error
        assert result.data["skill_update_path"] is None
        assert not list(tk.inbox.glob("g1-repair-*.md"))
    finally:
        tk.close()


def test_unknown_category_is_rejected():
    with pytest.raises(ValueError, match="registered"):
        load_repair_skill("unknown")


def new_skill_arguments(attribution, evidence):
    return {
        "cause": "object_rolls_on_approach",
        "label": "接近时物体滚动",
        "description": "手指接近期间物体滚动，原抓取位姿失效；需核对接触及位姿变化。",
        "phase": "接近",
        "required_evidence": "连续物体位姿及接近接触证据",
        "next_check": "核对滚动开始时间与手指接近的关系",
        "instructions": "先检查物体局部抓取点；撤离并重新测量，调整接近方向。单次闭手后验证持续抬升，再交给 VLA。该方法有待验证。",
        "stages": ["inspect", "align", "close", "lift", "handoff"],
        "objective": "first_grasp",
        "distinction": "已有错位类描述闭手几何；本候选关注接近期间物体滚动导致目标持续变化，需额外接触证据。",
        "attribution_path": str(attribution),
        "evidence_paths": [str(evidence)],
    }


@pytest.mark.parametrize(
    "objective, stages",
    [
        ("first_grasp", ["inspect", "align", "close", "lift", "handoff"]),
        ("task", ["inspect", "reveal", "handoff"]),
    ],
)
def test_new_category_lookup_attribution_review_and_publication(
    tmp_path, objective, stages
):
    from robots.g1_sim.exploration import G1ExploreToolkit
    from robots.g1_sim.repair_catalog import find_repair_skills
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.memory import MemoryManager
    from rpent.utils.logging import init_output_dir

    source = rollout(tmp_path / "recorded", outcome=False)
    original = attribute_task1_failure(str(source))
    digest = original["trajectory_sha256"]
    attribution = tmp_path / "attribution.json"
    attribution.write_text(json.dumps(original))
    evidence = source / "trajectory.jsonl"

    class RecordedRPC(SimulatorRPC):
        def call(self, method, kwargs=None, timeout_s=None):
            result = super().call(method, kwargs, timeout_s)
            if (kwargs or {}).get("method") == "advance_restore":
                result.update(source_sha256=digest, current_frame=40)
                result["controller"]["reconstructed_steps"] = 40
            return result

    rpc = RecordedRPC()
    init_output_dir(tmp_path)
    memory = MemoryManager(
        tmp_path / "memory", memory_access="inbox_write", inbox_cell_tag="cell"
    )
    tk = G1ExploreToolkit(
        rpc=rpc,
        output_dir=tmp_path,
        state_output_dir=tmp_path / "session",
        dashboard_events=NullDashboardEventSink(),
        memory=memory,
        recipe_tag="cell",
        recovery={
            "source": str(source),
            "source_sha256": digest,
            "frame": 40,
            "row": 0,
            "attempt_limit": 2,
            "objective": "first_grasp",
        },
        attempts_per_session=2,
    )
    try:
        args = new_skill_arguments(attribution, evidence)
        args.update(objective=objective, stages=stages)
        count = len(rpc.calls)
        assert tk.execute_tool("create_task1_repair_skill", args).is_error
        found = tk.execute_tool("find_task1_repair_skills", {"query": "滚动"})
        assert len(found.data["skills"]) == 8
        created = tk.execute_tool("create_task1_repair_skill", args)
        assert not created.is_error, created.data
        assert created.data["validation"] == "proposed"
        assert Path(created.data["skill_path"]).is_file()
        assert all(method == "status" for method, _ in rpc.calls[count:])
        assert len(tk.ledger["attempts"]) == 1
        skill = tk.execute_tool("get_task1_repair_skill", {"cause": args["cause"]}).data
        assert skill["validation"] == "proposed" and "单次闭手" in skill["instructions"]
        # Registration alone supplies neither an attribution finding nor handoff permission.
        assert tk.execute_tool(
            "plan_task1_repair",
            {"attribution_path": str(attribution), "cause": args["cause"]},
        ).is_error
        measured = tk.execute_tool(
            "attribute_task1_failure", {"source": str(source)}
        ).data
        category = next(c for c in measured["categories"] if c["code"] == args["cause"])
        assert category["status"] == "insufficient_evidence"
        assert args["cause"] not in {
            r["cause"] for r in measured["repair_skill_routes"]
        }
        review_path = tmp_path / "cause-review.json"
        review_path.write_text(
            json.dumps(
                {
                    "schema": "task1_attribution_review_v1",
                    "trajectory_sha256": digest,
                    "reviewer": "offline contract test",
                    "findings": [
                        {
                            "cause": args["cause"],
                            "assessment": "candidate",
                            "frames": [5, 20],
                            "note": "Synthetic candidate for contract testing; no measured rolling claim.",
                            "evidence_path": str(evidence),
                            "evidence_kind": "contact_log",
                        }
                    ],
                }
            )
        )
        classified = tk.execute_tool(
            "attribute_task1_failure",
            {"source": str(source), "review_path": str(review_path)},
        ).data
        assert args["cause"] in classified["summary"]["candidate_causes"]
        selected = tk.execute_tool(
            "plan_task1_repair",
            {"attribution_path": classified["report_path"], "cause": args["cause"]},
        )
        assert not selected.is_error, selected.data
        assert selected.data["handoff_contract"]["requires_verified_grasp"] is (
            objective == "first_grasp"
        )
        assert [s["id"] for s in selected.data["stages"]] == stages
        first_revision = selected.data["skill"]["revision"]
        assert tk.execute_tool("groot_act", {}).is_error
        assert not tk.execute_tool(
            "move_eef_to", {"arm": "right", "xyz": [0.1, 0, 1]}
        ).is_error
        result = tk.execute_tool(
            "review_attempt",
            {
                "observation": "Object did not lift",
                "failure_reason": "Candidate remains unconfirmed",
                "next_change": "Inspect contact before choosing another approach",
                "local_outcome": "failed",
                "evidence_paths": [str(evidence)],
                "skill_refinement": "When the object moves during approach, remeasure before closing; improvement remains untested.",
            },
        )
        assert not result.is_error, result.data
        assert (
            "remeasure before closing"
            in Path(result.data["skill_update_path"]).read_text()
        )
        assert not tk.execute_tool("reset", {}).is_error
        revised = tk.execute_tool(
            "plan_task1_repair",
            {"attribution_path": classified["report_path"], "cause": args["cause"]},
        ).data["skill"]
        assert revised["revision"] != first_revision
        assert len(revised["updates"]) == 1
        assert revised["validation"] == "proposed"
        assert not review(tk, tmp_path).is_error
        published = memory.merge_memory(
            cell_tag="cell", run_state_dir=tmp_path, solved=False
        )
        assert published["global"] == 3 and published["conflicts"] == 0
        later = load_repair_skill(args["cause"], memory.root)
        assert len(later["updates"]) == 2
        assert all(u["status"] == "published" for u in later["updates"])
        assert args["cause"] in {
            s["cause"] for s in find_repair_skills(memory_dir=memory.root)["skills"]
        }
        assert len(tk.ledger["attempts"]) == 2
    finally:
        tk.close()


def test_creation_reuses_existing_and_rejects_invalid_or_stale_requests(tmp_path):
    tk = build(tmp_path, SimulatorRPC())
    try:
        path = saved_attribution(tmp_path)
        args = new_skill_arguments(path, path)
        assert not tk.execute_tool("find_task1_repair_skills", {}).is_error
        for changes in (
            {"cause": "../../bad"},
            {"evidence_paths": []},
            {"stages": ["inspect", "unknown", "handoff"]},
            {"stages": ["inspect", "handoff"]},
        ):
            assert tk.execute_tool(
                "create_task1_repair_skill", {**args, **changes}
            ).is_error
        assert not list(tk.inbox.glob("g1-skill-definition-*.md"))
        reused = tk.execute_tool(
            "create_task1_repair_skill", {**args, "cause": "grasp_misaligned"}
        )
        assert reused.data["status"] == "reuse_existing"
        assert not tk.execute_tool("create_task1_repair_skill", args).is_error
        stale = tk.execute_tool(
            "create_task1_repair_skill", {**args, "cause": "another_cause"}
        )
        assert stale.is_error and "fresh" in str(stale.data)
        assert not tk.execute_tool("find_task1_repair_skills", {}).is_error
        again = tk.execute_tool("create_task1_repair_skill", args)
        assert again.data["status"] == "reuse_existing"
        assert len(list(tk.inbox.glob("g1-skill-definition-*.md"))) == 1
    finally:
        tk.close()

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

"""Versioned procedures and observations cannot silently become validated skills."""

import json
from pathlib import Path

import yaml

from robots.g1_sim.repair_skills import load_repair_skill, write_repair_skill_update
from tests.unit_tests.robots.g1_sim.test_exploration import SimulatorRPC, build, review
from tests.unit_tests.robots.g1_sim.test_repair_skills import saved_attribution


def test_scene_query_contract_exposes_and_enforces_result_limit(tmp_path):
    rpc = SimulatorRPC()
    tk = build(tmp_path, rpc)
    try:
        contract = tk.execute_tool(
            "get_tool_contract", {"name": "get_scene_state"}
        ).data["tools"][0]
        limit = contract["input_schema"]["properties"]["max_results"]
        assert (limit["minimum"], limit["maximum"]) == (1, 100)
        calls = len(rpc.calls)
        for invalid in (0, 101, 200):
            assert tk.execute_tool("get_scene_state", {"max_results": invalid}).is_error
        assert len(rpc.calls) == calls
        assert not tk.execute_tool("get_scene_state", {"max_results": 100}).is_error
    finally:
        tk.close()


def test_behavior_and_tool_contracts_use_registered_interfaces_without_motion(tmp_path):
    rpc = SimulatorRPC()
    tk = build(tmp_path, rpc)
    try:
        calls = len(rpc.calls)
        catalog = tk.execute_tool("get_tool_contract", {}).data
        registered = {t.name: t for t in tk.list_tools()}
        assert {t["name"] for t in catalog["tools"]} == set(registered)
        assert "start_rollout" not in registered
        assert tk.execute_tool("get_tool_contract", {"name": "start_rollout"}).is_error
        wrist = tk.execute_tool("get_tool_contract", {"name": "move_eef_to"}).data
        assert wrist["revision"] == catalog["revision"]
        assert (
            wrist["tools"][0]["input_schema"] == registered["move_eef_to"].input_schema
        )
        assert "world meters" in wrist["tools"][0]["description"]
        assert wrist["tools"][0]["readonly"] is False
        all_behaviors = tk.execute_tool("get_task1_behavior_skills", {}).data["skills"]
        for behavior in all_behaviors:
            assert behavior["program_entrypoint"] is None
            assert behavior["kind"] == "planner_procedure"
            assert behavior["validation"] == "proposed"
            assert set(behavior["dependencies"]).issubset(registered)
        by_cause = {}
        for cause in ("transport_collision", "placement_misaligned", "transport_slip"):
            by_cause[cause] = {
                b["id"]
                for b in tk.execute_tool(
                    "get_task1_behavior_skills", {"cause": cause}
                ).data["skills"]
            }
        assert "carry_with_clearance" in by_cause["transport_collision"]
        assert "carry_with_clearance" in by_cause["placement_misaligned"]
        assert "first_grasp" in by_cause["transport_slip"]
        assert len(rpc.calls) == calls
    finally:
        tk.close()


def test_observation_version_counts_integrity_and_native_outcome_are_separate(tmp_path):
    rpc = SimulatorRPC()
    tk = build(tmp_path, rpc)
    try:
        attribution = saved_attribution(tmp_path)
        original = None
        archives = []
        for number in range(2):
            selected = tk.execute_tool(
                "plan_task1_repair",
                {"attribution_path": attribution, "cause": "grasp_misaligned"},
            ).data["skill"]
            original = original or selected
            assert selected["method_revision"] == original["method_revision"]
            assert selected["robot_code_revision"] == original["robot_code_revision"]
            if number:
                assert selected["revision"] != original["revision"]
            assert not tk.execute_tool(
                "move_eef_to", {"arm": "right", "xyz": [0.1, 0, 1]}
            ).is_error
            rpc.success = bool(number)
            result = review(tk, tmp_path)
            assert not result.is_error
            archives.append(Path(result.data["archive"]))
            assert tk.current["repair_skill"]["tool_contract_revision"]
            if not number:
                assert not tk.execute_tool("reset", {}).is_error

        loaded = load_repair_skill("grasp_misaligned", tk.memory.root, tk.inbox)
        summary = loaded["evidence_summary"]
        assert summary["current_revision_attempts"] == 2
        assert summary["distinct_anchors"] == 1
        assert summary["local_verified"] == 0
        assert summary["local_failed"] == 2
        assert summary["native_successes"] == 1
        assert summary["native_failures"] == 1
        assert summary["policy_handoffs"] == 0
        assert summary["validation"] == "not_promoted"

        old = json.loads(archives[0].read_text())
        old["repair_skill"]["method_revision"] = "historical-method"
        old_path = tmp_path / "old.json"
        old_path.write_text(json.dumps(old))
        write_repair_skill_update(old_path, tk.inbox, tk.recipe_tag)
        # A legacy note remains readable without counting its prose as runtime evidence.
        legacy = next(tk.inbox.glob("g1-repair-*.md"))
        _, header, body = legacy.read_text().split("---", 2)
        metadata = yaml.safe_load(header)
        metadata.pop("observation_record")
        metadata["id"] = "g1-repair-grasp_misaligned-legacy"
        (tk.inbox / f"{metadata['id']}.md").write_text(
            "---\n" + yaml.safe_dump(metadata) + "---\n" + body
        )
        archives[1].write_text(archives[1].read_text() + "\n")
        loaded = load_repair_skill("grasp_misaligned", tk.memory.root, tk.inbox)
        assert {u["evidence_audit"]["status"] for u in loaded["updates"]} == {
            "current_revision",
            "other_revision",
            "legacy_unbound",
            "unverifiable",
        }
        assert loaded["evidence_summary"]["current_revision_attempts"] == 1
        assert loaded["evidence_summary"]["native_successes"] == 0
        assert loaded["evidence_summary"]["excluded_updates"] == 3
    finally:
        tk.close()

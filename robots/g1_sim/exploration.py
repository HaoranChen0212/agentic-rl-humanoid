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

"""G1 recovery attempts within RPent's native exploration sessions."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from robots.g1_sim.channel import write_json
from robots.g1_sim.toolkit import G1SimToolkit
from rpent.dashboard.events import DashboardEventSink
from rpent.memory import MemoryManager
from rpent.tools import Toolkit, ToolResult, iter_tools, tool
from rpent.utils.rpc import RpcClient


class G1ExploreToolkit(G1SimToolkit):
    """Restore one fixed failure and require a review before another attempt."""

    def __init__(
        self,
        *,
        rpc: RpcClient,
        output_dir: Path,
        state_output_dir: Path,
        dashboard_events: DashboardEventSink,
        memory: MemoryManager,
        recipe_tag: str,
        recovery: dict[str, Any],
        attempts_per_session: int,
    ) -> None:
        if recovery is None or attempts_per_session < 1:
            raise ValueError("Expected a recovery anchor and a positive attempt limit")
        self.run_output = output_dir
        self.recipe_tag = recipe_tag
        self.recovery = recovery
        self.session_limit = attempts_per_session
        self.session_attempts = 0
        self.current: dict[str, Any] | None = None
        self.restoring = False
        self.calls: list[dict[str, Any]] = []
        self.inbox = memory.root / "_internal" / "inbox" / recipe_tag
        self.ledger_path = output_dir / "exploration.json"
        self.ledger = (
            json.loads(self.ledger_path.read_text())
            if self.ledger_path.exists()
            else {"recovery": recovery, "attempts": [], "halted": None}
        )
        if self.ledger["recovery"] != recovery:
            raise ValueError("Recovery anchor or budget differs from the saved run")
        if self.ledger["halted"] or any(
            a["status"] == "active" for a in self.ledger["attempts"]
        ):
            raise ValueError(
                "Exploration halted or interrupted; automatic restart is forbidden"
            )
        if not recovery.get("optimize_success", False) and any(
            a.get("native_success") is True for a in self.ledger["attempts"]
        ):
            raise ValueError(
                "Exploration already succeeded; additional attempts are forbidden"
            )
        super().__init__(
            rpc=rpc,
            output_dir=state_output_dir,
            dashboard_events=dashboard_events,
            memory=memory,
            interactive=True,
            task="task1",
        )
        self.repair_skill_inbox = self.inbox
        self._initializing = True
        try:
            self.initial_result = self.reset()
        finally:
            self._initializing = False
        self.get_env_state(
            command={"action": "reset"}, result=self.initial_result.data, elapsed_s=0
        )

    def _register_common_tools(self) -> None:
        Toolkit._register_common_tools(self)
        excluded = {
            "start_rollout",
            "stop_rollout",
            "restore_to_frame",
            "begin_placement_validation",
        }
        for declaration in iter_tools(self):
            if declaration.name not in excluded:
                self.add_tool(declaration, replace=declaration.name == "finish")

    @staticmethod
    def _write(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, data)

    def _save(self) -> None:
        self._write(self.ledger_path, self.ledger)

    def _halt(self, reason: str) -> None:
        self.ledger["halted"] = reason
        if self.current is not None and self.current["status"] == "active":
            self.current.update(status="error", execution_error=reason)
        self._save()

    def _action_admission(self, method: str) -> dict | None:
        # Constructor restoration belongs to the reserved runner lifecycle. It
        # precedes inference; subsequent model-directed resets require admission.
        if self._initializing and method in {
            "reset",
            "prepare_restore",
            "advance_restore",
        }:
            return None
        return super()._action_admission(method)

    def _command(self, method: str, **kwargs: Any) -> ToolResult:
        if self.ledger["halted"]:
            raise ValueError(f"Exploration halted: {self.ledger['halted']}")
        if self.current is None or self.current["status"] != "active":
            raise ValueError("Attempt ended; use reset after reviewing it")
        if not self.restoring and not self.current.get("restore_passed"):
            raise ValueError("Expected a validated restore before commands")
        if self.current.get("needs_review") and method not in {
            "get_robot_info",
            "get_scene_state",
            "plan_grasp_approach",
            "observe_current",
            "view_env_state",
            "forward_kinematics",
            "solve_ik",
            "sample_world_xyz",
            "query_world_map",
            "end_intervention",
        }:
            return ToolResult(
                data={
                    "error": "Attempt requires review before further execution",
                    "recoverable": True,
                    "next_action": "review_then_reset",
                }
            )
        if method in {"groot_act", "continue_after_success"} and (
            self.recovery["objective"] == "first_grasp"
            or os.environ.get("RPENT_REQUIRE_RECOVERY_PHASE_VERIFICATION") == "1"
        ):
            verification = self.current.get("grasp_verification", {})
            if not self.current.get("policy_handoff") and not verification.get(
                "passed"
            ):
                raise ValueError(
                    "Verify acquisition or retained-grasp phase before VLA continuation"
                )
        if method == "end_intervention" and self.recovery.get("post_success_steps", 0):
            status = self.rpc.call("status")
            if status.get("native_success") is True and not (
                status.get("simulation", status).get("post_success") or {}
            ).get("stop_reason"):
                raise ValueError(
                    "Call continue_after_success before ending this success"
                )
        try:
            result = super()._command(method, **kwargs)
        except Exception as exc:
            result = ToolResult(
                data={
                    "error": f"{type(exc).__name__}: {exc}",
                    "recoverable": False,
                    "next_action": "halt",
                    "execution_known": False,
                }
            )
        if result.is_error:
            data = result.data
            recoverable = (
                not self.restoring
                and data.get("schema") == "g1_command_error_v1"
                and data.get("recoverable") is True
                and data.get("next_action")
                in {"adjust_current_attempt", "review_then_reset"}
            )
            self.current.setdefault("command_errors", []).append(
                {
                    "action": method,
                    "arguments": kwargs,
                    "result": data,
                }
            )
            if recoverable:
                if data["next_action"] == "review_then_reset":
                    self.current["needs_review"] = True
                    self.current["execution_error"] = data["error"]
            else:
                data["recoverable"] = False
                data["next_action"] = "halt"
                self._halt(f"{method}: {data['error']}")
        if not self.restoring:
            self.calls.append(
                {"action": method, "arguments": kwargs, "result": result.data}
            )
            self._write(
                self.run_output
                / "attempts"
                / f"attempt_{self.current['attempt']:03d}_calls.json",
                self.calls,
            )
            if not result.is_error and method in {
                "groot_act",
                "continue_after_success",
            }:
                self.current["policy_handoff"] = True
            elif result.is_error or result.data.get("executed_steps", 0) > 0:
                self.current.pop("grasp_verification", None)
        self._save()
        return result

    @tool()
    def verify_grasp(
        self,
        visual_observation: str,
        evidence_paths: list[str],
        mode: Literal["first_closure", "retained_grasp"] = "first_closure",
        clearance_observation: str = "",
    ) -> ToolResult:
        """Verify one right-hand closure, continuous lift/hold, and current visual evidence.

        retained_grasp requires a closed restore anchor, 40 continuous frames,
        <=1.5 cm wrist-local drift, <=10 degree relative rotation and stable body.
        It cannot certify initial acquisition. Report measured obstacle clearance.
        target_reached is a tracking metric, independent of this phase verdict.
        Supply a grounded visual assessment and image paths from the latest
        observation at the current frame. Numeric checks require 40 retained
        lift frames, object rise >=3 cm, relative drift <=1.5 cm and body stability
        over the latest 40 frames. Falls since closure always block handoff.
        If only body_stable fails, stabilize and verify again in this attempt.
        VLA retries cannot substitute for a verified grasp.
        """
        from robots.g1_sim.grasp_verification import verify_first_grasp

        if (
            self.current is None
            or self.current["status"] != "active"
            or self.ledger["halted"]
        ):
            raise ValueError("Expected an active restored attempt")
        if not visual_observation.strip():
            raise ValueError("Expected a visual grasp assessment")
        observation = self._command("observe_current")
        if observation.is_error:
            return observation
        latest = {
            str(Path(p).resolve()) for p in observation.data.get("images", {}).values()
        }
        # The new snapshot can be viewed before confirming; the last viewed
        # snapshot at the same physical frame is also valid evidence.
        for call in self.calls[:-1]:
            result = call["result"]
            if (
                result.get("state", {}).get("steps")
                == observation.data["state"]["steps"]
            ):
                latest.update(
                    str(Path(p).resolve()) for p in result.get("images", {}).values()
                )
        paths = [str(Path(p).resolve()) for p in evidence_paths]
        if (
            not paths
            or not set(paths) <= latest
            or not all(Path(p).is_file() for p in paths)
        ):
            raise ValueError(
                "Expected image evidence from this attempt's current physical frame"
            )
        if mode not in {"first_closure", "retained_grasp"}:
            raise ValueError("Expected first_closure or retained_grasp mode")
        if (
            os.environ.get("RPENT_REQUIRE_RECOVERY_PHASE_VERIFICATION") == "1"
            and not clearance_observation.strip()
        ):
            raise ValueError("Expected current measured obstacle clearance assessment")
        report = verify_first_grasp(
            self.current["restore"]["state"],
            self.calls,
            retained=mode == "retained_grasp",
        )
        report.update(
            clearance_observation=clearance_observation,
            visual_observation=visual_observation,
            visual_evidence=paths,
            reviewer="planner",
        )
        self.current["grasp_verification"] = report
        self._save()
        return ToolResult(data=report, images=observation.images)

    @tool()
    def reset(self) -> ToolResult:
        """Begin the next budgeted attempt at the fixed failure frame, after review.

        Reserves the slot before restoring. Recoverable execution errors remain
        charged to their attempt; review it before reset. Uncertain execution or
        failed restoration halts the run. No restart or replacement is automatic.
        """
        if self.ledger["halted"]:
            raise ValueError(f"Exploration halted: {self.ledger['halted']}")
        if self.current is not None:
            if not self.current.get("reviewed"):
                raise ValueError("Call review_attempt before resetting")
            if self.current.get("native_success") is True and not self.recovery.get(
                "optimize_success", False
            ):
                raise ValueError("Native task success already reached; finish this run")
        if (
            self.session_attempts >= self.session_limit
            or len(self.ledger["attempts"]) >= self.recovery["attempt_limit"]
        ):
            raise ValueError("Attempt budget exhausted; finish this session")
        receipt = self._action_admission("reset")
        if receipt is not None and not receipt["passed"]:
            self._halt(receipt["error"])
            return ToolResult(data=receipt)
        self.current = {
            "attempt": len(self.ledger["attempts"]) + 1,
            "status": "active",
            "reviewed": False,
        }
        self.ledger["attempts"].append(self.current)
        self.session_attempts += 1
        self.calls = []
        self._save()
        try:
            if self.session_attempts == 1:
                self.rpc.call("start", kwargs={"row": self.recovery["row"]})
                while True:
                    self.raise_if_cancelled()
                    status = self.rpc.call("status", kwargs={"wait_s": 1}, timeout_s=10)
                    if status["phase"] == "paused":
                        break
                    if status["phase"] not in {"starting_policy", "running"}:
                        raise RuntimeError(f"Simulator did not become ready: {status}")
            self.restoring = True
            result = super().restore_to_frame(
                self.recovery["source"], self.recovery["frame"]
            )
            data = result.data
            if result.is_error:
                raise RuntimeError(str(data["error"]))
            passed = (
                data["physical_state_matches"] is True
                and data["current_frame"] == self.recovery["frame"]
                and data["source_sha256"] == self.recovery["source_sha256"]
                and data["controller"] is not None
                and data["controller"]["reconstructed_steps"] == self.recovery["frame"]
                and data["controller"]["controller_targets_match"] is True
            )
            self.current["restore_passed"] = passed
            self.current["restore"] = data
            if not passed:
                raise RuntimeError("Recovery state or controller validation failed")
            self._save()
            return ToolResult(
                data={"attempt": self.current["attempt"], **data}, images=result.images
            )
        except Exception as exc:
            self._halt(str(exc))
            return ToolResult(
                data={
                    "error": str(exc),
                    "halted": True,
                    "attempt": self.current["attempt"],
                }
            )
        finally:
            self.restoring = False

    @tool()
    def create_task1_repair_skill(
        self,
        cause: str,
        label: str,
        description: str,
        phase: str,
        required_evidence: str,
        next_check: str,
        instructions: str,
        stages: list[str],
        objective: Literal["task", "first_grasp"],
        distinction: str,
        attribution_path: str,
        evidence_paths: list[str],
    ) -> ToolResult:
        """Create a proposed category skill after searching existing skills.

        Explain applicability, difference from existing causes, required evidence,
        composite actions and completion checks. Stages use the plan's existing
        inspect/reveal/approach/align/close/lift/clear/carry/lower/release/handoff
        vocabulary. This writes a SKILL.md and native memory draft, not actions.
        Reclassify with evidence for the new cause before selecting its plan.
        """
        from robots.g1_sim.repair_catalog import create_repair_skill

        if self.ledger["halted"] or self.current is None:
            raise ValueError("Expected a non-halted recovery session")
        attribution = json.loads(Path(attribution_path).read_text())
        if attribution.get("trajectory_sha256") != self.recovery["source_sha256"]:
            raise ValueError("Expected attribution for this recovery trajectory")
        if self.repair_skill_lookup is None:
            raise ValueError("Call find_task1_repair_skills before creating a category")
        result = create_repair_skill(
            cause=cause,
            label=label,
            description=description,
            phase=phase,
            required_evidence=required_evidence,
            next_check=next_check,
            instructions=instructions,
            stages=stages,
            objective=objective,
            distinction=distinction,
            attribution_path=attribution_path,
            evidence_paths=evidence_paths,
            lookup=self.repair_skill_lookup,
            memory_dir=self.memory.root,
            inbox_dir=self.inbox,
            output_dir=self.run_output,
            cell_tag=self.recipe_tag,
        )
        return self._analysis_result("repair_skill_registration", result)

    @tool(readonly=True)
    def plan_task1_repair(
        self, attribution_path: str, cause: str, snapshot_path: str = ""
    ) -> ToolResult:
        """Bind this attempt to a classified cause and the loaded repair skill revision."""
        if (
            self.current is None
            or self.current["status"] != "active"
            or self.ledger["halted"]
        ):
            raise ValueError(
                "Expected an active attempt before selecting a repair skill"
            )
        result = super().plan_task1_repair(attribution_path, cause, snapshot_path)
        plan = result.data
        if plan["trajectory_sha256"] != self.recovery["source_sha256"]:
            raise ValueError("Expected attribution for this recovery trajectory")
        skill = plan["skill"]
        selection = {
            key: skill[key]
            for key in (
                "id",
                "cause",
                "base_version",
                "revision",
                "validation",
                "method_revision",
                "robot_code_revision",
            )
        }
        selection.update(
            attribution=plan["attribution"],
            cause_status=plan["cause_status"],
            source=plan["source"],
            trajectory_sha256=plan["trajectory_sha256"],
            restore_frame=self.recovery["frame"],
            plan_path=plan["report_path"],
            tool_contract_revision=plan["tool_contract_revision"],
            behavior_contracts=[
                {k: behavior[k] for k in ("id", "revision", "kind", "validation")}
                for behavior in skill["behavior_contracts"]
            ],
        )
        self.current["repair_skill"] = selection
        self.current.setdefault("repair_skill_history", []).append(selection)
        self._save()
        return result

    @tool()
    def review_attempt(
        self,
        observation: str,
        failure_reason: str,
        next_change: str,
        local_outcome: Literal["verified", "failed", "unverified"],
        evidence_paths: list[str],
        skill_refinement: str = "",
    ) -> ToolResult:
        """End and archive this attempt with observed effect and one next change.

        Supply existing evidence files and distinguish a local intervention
        verdict from simulator-owned native_success. Use skill_refinement for reusable
        applicability/action guidance and its limits; proposals remain unvalidated.
        'verified' is the planner's
        evidence assessment, not an automatic contact or grasp certificate.
        """
        if self.current is None or self.current.get("reviewed"):
            raise ValueError("Expected an unreviewed attempt")
        if (
            self.recovery["objective"] == "first_grasp"
            and local_outcome == "verified"
            and not self.current.get("grasp_verification", {}).get("passed")
        ):
            raise ValueError(
                "Expected passed verify_grasp before a verified local verdict"
            )
        if not all(
            value.strip() for value in (observation, failure_reason, next_change)
        ):
            raise ValueError(
                "Expected observation, failure_reason and next_change; use 'none' if inapplicable"
            )
        paths = [str(Path(path).resolve()) for path in evidence_paths]
        if not paths or not all(Path(path).is_file() for path in paths):
            raise ValueError("Expected existing evidence files")
        status = self.rpc.call("status")
        if (
            self.recovery.get("post_success_steps", 0)
            and status.get("native_success") is True
            and not (status.get("simulation", status).get("post_success") or {}).get(
                "stop_reason"
            )
        ):
            raise ValueError(
                "Call continue_after_success before reviewing this success"
            )
        try:
            status = self.rpc.call("status")
            if not self.ledger["halted"]:
                if status["phase"] not in {"paused", "terminal"}:
                    self._halt(f"Simulator unavailable at review: {status['phase']}")
                else:
                    self._command("end_intervention", reason=observation)
                    status = self.rpc.call("status")
        except Exception as exc:
            self._halt(f"Simulator unavailable at review: {exc}")
            status = {"phase": "unavailable", "native_success": None, "error": str(exc)}
        self.current.update(
            status="error" if self.current.get("execution_error") else "complete",
            reviewed=True,
            native_success=status["native_success"],
            final_state=status,
            observation=observation,
            failure_reason=failure_reason,
            next_change=next_change,
            skill_refinement=skill_refinement.strip() or next_change,
            local_outcome=local_outcome,
            local_outcome_source="planner_review",
            evidence_paths=paths,
        )
        number = self.current["attempt"]
        outcome = "success" if self.current["native_success"] is True else "failed"
        archive = self.run_output / "attempts" / f"attempt_{number:03d}_{outcome}.json"
        self._write(archive, {**self.current, "commands": self.calls})
        markdown = archive.with_suffix(".md")
        lines = [
            f"# 修复尝试 {number}",
            "",
            f"- 状态：{self.current['status']}",
            f"- 任务原生成功：{self.current['native_success']}",
            f"- 局部修正：{local_outcome}（规划器判断，抓取检查另存）",
            f"- 恢复校验：{self.current.get('restore_passed')}",
            "",
            "## 实际效果",
            "",
            observation,
            "",
            "## 原因与下一轮调整",
            "",
            failure_reason,
            "",
            next_change,
            "",
            "## 技能方法完善",
            "",
            self.current["skill_refinement"],
            "",
            "## 动作组合",
            "",
        ]
        for call in self.calls:
            if (call["result"].get("executed_steps") or 0) > 0:
                lines.append(
                    f"- `{call['action']}`：`{json.dumps(call['arguments'], ensure_ascii=False)}`"
                )
        if self.current.get("repair_skill"):
            skill = self.current["repair_skill"]
            lines.extend(
                [
                    "",
                    "## 使用的分类技能",
                    "",
                    f"- 原因：{skill['cause']}（{skill['cause_status']}）",
                    f"- 技能：`{skill['id']}`，基础版本 {skill['base_version']}",
                    f"- 本次加载内容：`{skill['revision']}`",
                    f"- [修复计划与技能内容]({skill['plan_path']})",
                ]
            )
        if self.current.get("command_errors"):
            lines.extend(["", "## 工具异常", ""])
            for error in self.current["command_errors"]:
                data = error["result"]
                lines.append(
                    f"- `{error['action']}`：{data['error']}；"
                    f"已执行步数：{data.get('executed_steps')}；后续：{data['next_action']}"
                )
        lines.extend(["", "## 证据", "", *[f"- {path}" for path in paths], ""])
        markdown.write_text("\n".join(lines))
        self._save()
        notes = self.inbox / "wip" / "notes.md"
        notes.parent.mkdir(parents=True, exist_ok=True)
        with notes.open("a") as stream:
            stream.write(
                f"\n## Attempt {number}\n{observation}\n\nReason: {failure_reason}\nNext: {next_change}\nEvidence: {archive}\n"
            )
        skill_update = None
        if "repair_skill" in self.current:
            from robots.g1_sim.repair_skills import write_repair_skill_update

            skill_update = write_repair_skill_update(
                archive, self.inbox, self.recipe_tag
            )
            with markdown.open("a") as stream:
                stream.write(f"\n[本类别经验更新提案]({skill_update})\n")
        return ToolResult(
            data={
                "archive": str(archive),
                "markdown": str(markdown),
                "native_success": self.current["native_success"],
                "local_outcome": local_outcome,
                "halted": self.ledger["halted"],
                "repair_skill": self.current.get("repair_skill"),
                "skill_update_path": str(skill_update) if skill_update else None,
            }
        )

    @tool()
    def finish(self, summary: str) -> ToolResult:
        """Finish after reviewed success, spent session budget, or a halted run."""
        if not self.ledger["halted"]:
            if self.current is None or not self.current.get("reviewed"):
                raise ValueError("Review the attempt before finish")
            if (
                self.recovery.get("optimize_success", False) or not self.solved()
            ) and self.session_attempts < self.session_limit:
                raise ValueError(
                    "Attempts remain; read the review and reset with a changed approach"
                )
        return ToolResult(
            data={
                "_finish": True,
                "summary": summary,
                "native_success": self.solved(),
                "halted": self.ledger["halted"],
            }
        )

    def solved(self) -> bool:
        """Keep reviewed successes visible when later optimization attempts fail."""
        return (
            any(a.get("native_success") is True for a in self.ledger["attempts"])
            or super().solved()
        )

    def write_recipe(self, recipe_tag: str) -> str:
        """Export only the reviewed successful attempt for native memory merge."""
        if (
            self.current is None
            or not self.current.get("reviewed")
            or self.current.get("native_success") is not True
        ):
            return ""
        path = self.run_output / f"{recipe_tag}_recipe.jsonl"
        actions = [
            {"action": call["action"], **call["arguments"]}
            for call in self.calls
            if not call["result"].get("error")
            and (call["result"].get("executed_steps") or 0) > 0
        ]
        path.write_text("".join(json.dumps(action) + "\n" for action in actions))
        self._write(
            self.run_output / f"{recipe_tag}.json",
            {**self.current, "recovery": self.recovery},
        )
        return str(path)

    def close(self) -> None:
        """Keep interrupted slots consumed before shared runtime cleanup."""
        try:
            self.cancel_active_and_wait()
            if self.current is not None and self.current["status"] == "active":
                self._halt("Planner session ended before attempt review")
        finally:
            super().close()

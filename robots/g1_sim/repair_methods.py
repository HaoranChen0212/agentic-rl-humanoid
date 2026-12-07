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

"""Compose Task1 repair methods and review recorded motion without execution."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

VERSION = "1.4"
GRASP_METHODS = {
    "grasp_misaligned",
    "grasp_timing",
    "target_out_of_reach",
    "transport_slip",
}
# Every stage is a decision boundary, not an unconditional macro.
STAGES = {
    "inspect": (
        "定位并检查可修复状态",
        ["observe_current", "get_scene_state", "view_env_state", "forward_kinematics"],
        "恢复校验通过；物体未不可恢复地掉落；检查真实策略视野、抓持与稳定性",
    ),
    "reveal": (
        "调整视野",
        ["rotate_waist"],
        "真实策略输入中目标可见；测量实际腰角、根部和手物变化",
    ),
    "approach": (
        "调整接近姿态",
        ["move_root", "rotate_waist", "move_eef_to"],
        "检查行走后端是否配置；调整站位后重新测量并求 IK，确认手物关系适合接近",
    ),
    "align": (
        "对齐抓取位置与姿态",
        ["move_eef_to", "rotate_wrist"],
        "抓取点与手指对齐，实际 EEF 到位且无碰撞、异常扭曲或失稳",
    ),
    "close": (
        "调整闭手时机并建立抓持",
        ["set_gripper", "servo_wrist"],
        "根据接近过程决定闭手；确认实际手指和物体响应，命令闭手不等于抓住",
    ),
    "lift": (
        "小幅抬升检查抓持",
        ["move_eef_to", "servo_wrist"],
        "物体随手抬升；连续画面中抓持保持；根部与关节运动可接受",
    ),
    "clear": (
        "抬升或绕开障碍",
        ["move_eef_to", "servo_wrist_path"],
        "物体整体越过障碍并保持抓持；不能只检查腕高",
    ),
    "carry": (
        "运输到目标上方",
        ["move_eef_to", "servo_wrist_path", "rotate_waist"],
        "物体到达目标上方；检查持物、障碍间隙、实际跟踪和根部稳定性",
    ),
    "lower": (
        "受控降低与放置对齐",
        ["move_eef_to", "servo_wrist"],
        "根据物体相对容器姿态确认适合放置；仅中心距离不足以证明可松手",
    ),
    "release": (
        "在合适位置松手",
        ["set_gripper"],
        "物体位于可放置区域；记录实际松手和物体响应；原生成功即成功",
    ),
    "handoff": (
        "交回原策略",
        ["groot_act"],
        "在已完成必要修正、抓持或放置合适且机器人稳定时可提前交接；记录真实策略输入及原生结果",
    ),
}
METHODS = {
    "grasp_misaligned": ["inspect", "align", "close", "lift", "handoff"],
    "target_out_of_reach": ["inspect", "approach", "align", "close", "lift", "handoff"],
    "target_not_visible": ["inspect", "reveal", "handoff"],
    "transport_slip": ["inspect", "align", "close", "lift", "carry", "handoff"],
    "transport_collision": ["inspect", "clear", "carry", "lower", "handoff"],
    "premature_release": [
        "inspect",
        "close",
        "clear",
        "carry",
        "lower",
        "release",
        "handoff",
    ],
    "grasp_timing": ["inspect", "align", "close", "lift", "handoff"],
    "placement_misaligned": [
        "inspect",
        "clear",
        "carry",
        "lower",
        "release",
        "handoff",
    ],
}


def _read(path: str | Path) -> tuple[dict, dict]:
    p = Path(path).expanduser().resolve()
    raw = p.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {p}")
    return value, {"path": str(p), "sha256": hashlib.sha256(raw).hexdigest()}


def _vector(value: Any, size: int, label: str) -> list[float]:
    if (
        not isinstance(value, list)
        or len(value) != size
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
    ):
        raise ValueError(f"Expected {size} finite numbers for {label}")
    return value


def measure_task1_repair_state(snapshot_path: str, arm: str = "right") -> dict:
    """Measure a saved observation in world meters, preserving evidence provenance."""
    if arm not in {"left", "right"}:
        raise ValueError("Expected left or right arm")
    record, artifact = _read(snapshot_path)
    state = record.get("state", record)
    for key in ("pid", "episode", "row", "steps"):
        if type(state.get(key)) is not int or state[key] < 0:
            raise ValueError(f"Expected nonnegative integer state.{key}")
    obj = _vector(state["rigid_states"]["object"], 13, "object state")
    target = _vector(state["rigid_states"]["placement"], 13, "placement state")
    wrist = _vector(state["wrist_poses"][arm], 7, "wrist pose")
    root = _vector(state["root_pose"], 7, "root pose")
    velocity = _vector(state["root_velocity"], 6, "root velocity")
    for key in ("native_success", "fall"):
        if state.get(key) is not None and type(state[key]) is not bool:
            raise ValueError(f"Expected boolean or null state.{key}")
    return {
        "schema": "task1_repair_measurement_v1",
        "artifact": artifact,
        "session": {key: state[key] for key in ("pid", "episode", "row")},
        "step": state["steps"],
        "arm": arm,
        "frame": "world",
        "units": "meters",
        "object_pose": obj[:7],
        "object_velocity": obj[7:],
        "target_pose": target[:7],
        "eef_pose": wrist,
        "root_pose": root,
        "root_velocity": velocity,
        "root_speed_m_s": math.sqrt(sum(v * v for v in velocity[:3])),
        "object_relative_eef_xyz": [obj[i] - wrist[i] for i in range(3)],
        "object_eef_distance_m": math.dist(obj[:3], wrist[:3]),
        "object_target_distance_m": math.dist(obj[:3], target[:3]),
        "hand_commands": state["hand_commands"],
        "joint_positions": state["joint_positions"],
        "native_success": state.get("native_success"),
        "fall": state.get("fall"),
        "terminal_reason": state.get("terminal_reason"),
        "images": record.get("images", {}),
        "unknown": [
            "grasp_contact",
            "collision",
            "policy_visibility",
            "reachability",
            "balance",
            "object_containment",
        ],
        "measurement_source": "simulator_ground_truth; not policy perception",
    }


def plan_task1_repair(
    attribution_path: str,
    cause: str,
    snapshot_path: str = "",
    *,
    memory_dir: Path | None = None,
    inbox_dir: Path | None = None,
) -> dict:
    """Return a versioned, conditional repair method; it never dispatches actions."""
    from robots.g1_sim.repair_catalog import repair_catalog
    from robots.g1_sim.repair_skills import load_repair_skill

    attribution, artifact = _read(attribution_path)
    if attribution.get("schema") != "task1_failure_attribution_v2":
        raise ValueError("Expected task1_failure_attribution_v2 attribution")
    if attribution.get("native_outcome") != "failure":
        raise ValueError("Expected a native failed episode for repair planning")
    entry = repair_catalog(memory_dir, inbox_dir).get(cause)
    if entry is None:
        raise ValueError(f"Expected a registered Task1 cause code, found {cause!r}")
    category = next((c for c in attribution["categories"] if c["code"] == cause), None)
    if category is None:
        raise ValueError(
            "Expected attribution evidence for this cause; classify it before planning"
        )
    measurement = (
        measure_task1_repair_state(snapshot_path, attribution["side"])
        if snapshot_path
        else None
    )
    grasp_required = entry["objective"] == "first_grasp"
    stages = []
    for identifier in entry["stages"]:
        label, tools, condition = STAGES[identifier]
        stages.append(
            {
                "id": identifier,
                "objective": label,
                "tool_options": list(tools),
                "completion_check": condition,
                "parameter_rule": "从本步最新观测选择目标、坐标系和执行时长；先检查 IK，再调用实际工具的参数校验",
                "on_unmet": "暂停并检查本步实际效果；重新测量和调整参数，不能自动进入下一步或补跑",
            }
        )
    if grasp_required:
        for stage in stages:
            if stage["id"] == "align":
                stage["parameter_rule"] = (
                    "依据物体形状、当前位姿、手指抓取区域和已验证的参考抓持，"
                    "确定绝对抓取位姿及接近路径；腕原点不等于抓取中心，"
                    "不把参考差向量截成固定小扰动，不用增大扰动代替抓取几何求解"
                )
            if stage["id"] == "lift":
                stage["completion_check"] = (
                    "本次唯一闭手后，物体随手离开支撑面，连续轨迹中保持抬升且"
                    "物体相对手的位姿无明显滑移；结合实际手指与图像复核，"
                    "单帧高度、腕部抬升或闭手命令均不足以通过"
                )
            if stage["id"] == "handoff":
                stage["completion_check"] = (
                    "一次闭手抓起并保持的连续证据已经通过审阅；"
                    "未抓住不得交回 VLA 让其重试，也不得用后续任务成功替代抓取验收"
                )
            stage["on_unmet"] = (
                "闭手前可在同一尝试内重新观测并完成必要的对齐；"
                "闭手或抬升后抓持未成立则结束并记干预失败，不自动重抓或交回策略"
            )
    return {
        "schema": "task1_repair_method_v1",
        "method_id": cause,
        "method_version": VERSION,
        "skill": load_repair_skill(cause, memory_dir, inbox_dir),
        "objective": "first_attempt_verified_grasp"
        if grasp_required
        else "repair_then_policy_continuation",
        "handoff_contract": {
            "requires_verified_grasp": grasp_required,
            "required_stages": ["align", "close", "lift"] if grasp_required else [],
            "maximum_grasp_closures": 1 if grasp_required else None,
            "allow_policy_regrasp": not grasp_required,
            "verification": "连续物体/手部轨迹、离开支撑面、抓持保持及实际手指/图像审阅；参数须在运行计划中固定并记录",
            "native_success_is_grasp_evidence": False,
        },
        "cause_label": entry["label"],
        "cause_status": category["status"],
        "attribution": artifact,
        "trajectory_sha256": attribution["trajectory_sha256"],
        "source": attribution["source"],
        "arm": attribution["side"],
        "status": "requires_grounding_and_review",
        "executed": False,
        "evidence_required_first": category["status"] not in {"candidate", "supported"},
        "entry_conditions": [
            "核对归因和恢复结果；本快照本身不能证明恢复正确",
            "判断物体是否仍在手中；已滑脱时重新抓取或重新选择恢复点",
            "所有动作使用当前状态，转腰后重新测量 EEF 和物体",
        ],
        "initial_measurement": measurement,
        "stages": stages,
        "branches": {
            "early_handoff": (
                "禁止在已验证抓起之前交接；对齐未完成不是交回策略的理由"
                if grasp_required
                else "经检查原策略已经具备继续条件，可交回策略"
            ),
            "body_unstable_only": "抓持已通过但当前身体不稳时，在同一尝试中稳定并重新 verify_grasp；历史瞬时超限不代替最近窗口的检查",
            "grasp_lost": (
                "本次抓取干预失败；记录滑脱时点并结束，不在当前尝试重抓"
                if grasp_required
                else "停止运输分支；重新归因，下一次实验另行选择修复点"
            ),
            "root_motion_needed": "检查行走后端是否配置；用 move_root 调整站位，核对实际位移和稳定后重新观测与求 IK",
            "native_success": "保持任务原生成功统计；与局部抓取修复是否完成分别记录，不以任务成功替代抓取证据",
            "execution_error": "遵循 next_action：adjust_current_attempt 在本次改参数；review_then_reset 先复盘再使用下一编号；halt 才停止整轮，错误不补跑",
        },
        "conditional_capabilities": {
            "move_root": "requires --sim-walk-assets; verify actual arrival and re-observe"
        },
        "capability_gaps": [
            "collision-aware whole-body planning",
            "automatic policy visibility gate",
        ],
        "iteration": {
            "unit": "一次恢复后的完整组合介入及策略续跑",
            "version_rule": "改变动作顺序或判据应产生新方法版本；仅参数变化保留具体参数记录",
            "record": "每步保存 tool、arguments、before_path、after_path、result_path；按方法版本和场景统计原生成功，单个动作不算独立尝试",
        },
    }


def review_task1_repair_sequence(record_path: str) -> dict:
    """Compare saved steps of one composite intervention without retry or dispatch."""
    record, artifact = _read(record_path)
    if record.get("schema") != "task1_repair_sequence_v1":
        raise ValueError("Expected task1_repair_sequence_v1 record")
    base = Path(artifact["path"]).parent
    plan, plan_artifact = _read(base / record["plan_path"])
    if plan.get("schema") != "task1_repair_method_v1" or plan["method_version"] not in {
        "1.0",
        "1.1",
        "1.2",
        "1.3",
        VERSION,
    }:
        raise ValueError("Expected supported task1_repair_method_v1 version")
    if record["plan_sha256"] != plan_artifact["sha256"]:
        raise ValueError("Expected unchanged plan SHA256")
    if (
        not isinstance(record.get("attempt_id"), str)
        or not record["attempt_id"].strip()
    ):
        raise ValueError("Expected nonempty attempt_id")
    if record.get("status") not in {"running", "complete", "error"}:
        raise ValueError("Expected running, complete or error status")
    stage_tools = {s["id"]: s["tool_options"] for s in plan["stages"]}
    if not isinstance(record.get("steps"), list) or (
        record["status"] == "complete" and not record["steps"]
    ):
        raise ValueError("Expected recorded steps for a complete sequence")
    rows, session, last, previous_after = [], None, -1, None
    for item in record["steps"]:
        if (
            item["stage_id"] not in stage_tools
            or item["tool"] not in stage_tools[item["stage_id"]]
        ):
            raise ValueError("Expected tool from the selected method stage")
        if not isinstance(item["arguments"], dict):
            raise ValueError("Expected recorded tool arguments")
        before = measure_task1_repair_state(
            str(base / item["before_path"]), plan["arm"]
        )
        after = measure_task1_repair_state(str(base / item["after_path"]), plan["arm"])
        if session is None:
            session = before["session"]
        if before["session"] != session or after["session"] != session:
            raise ValueError(
                "Expected snapshots from one simulator session/episode/row"
            )
        if before["step"] < last or after["step"] < before["step"]:
            raise ValueError("Expected chronological, non-overlapping step records")
        if (
            previous_after
            and before["step"] == last
            and any(
                before[k] != previous_after[k]
                for k in (
                    "object_pose",
                    "target_pose",
                    "eef_pose",
                    "root_pose",
                    "hand_commands",
                    "joint_positions",
                )
            )
        ):
            raise ValueError(
                "Expected matching physical state at a shared boundary step"
            )
        result, result_artifact = _read(base / item["result_path"])
        error = result.get("is_error") is True or bool(result.get("error"))
        failed_tracking = result.get("target_reached") is False
        rows.append(
            {
                "stage_id": item["stage_id"],
                "tool": item["tool"],
                "arguments": copy.deepcopy(item["arguments"]),
                "before": before,
                "after": after,
                "result_artifact": result_artifact,
                "object_delta_xyz_m": [
                    after["object_pose"][i] - before["object_pose"][i] for i in range(3)
                ],
                "eef_delta_xyz_m": [
                    after["eef_pose"][i] - before["eef_pose"][i] for i in range(3)
                ],
                "root_delta_xyz_m": [
                    after["root_pose"][i] - before["root_pose"][i] for i in range(3)
                ],
                "hand_object_distance_change_m": after["object_eef_distance_m"]
                - before["object_eef_distance_m"],
                "target_reached": result.get("target_reached"),
                "execution_error": error,
                "tracking_metrics": {
                    k: v
                    for k, v in result.items()
                    if "error" in k or "tracking" in k or "reached" in k
                },
                "next_decision": "stop_and_diagnose"
                if error or after["fall"]
                else "review_tracking_and_phase"
                if failed_tracking
                else "review_completion_check",
                "completion_check": next(
                    s["completion_check"]
                    for s in plan["stages"]
                    if s["id"] == item["stage_id"]
                ),
            }
        )
        last, previous_after = after["step"], after
    native = any(r["after"]["native_success"] is True for r in rows)
    grasp = None
    if plan.get("handoff_contract", {}).get("requires_verified_grasp"):
        # Endpoint snapshots audit stage order, not continuous grasp retention.
        prefix = []
        for row in rows:
            if row["tool"] == "groot_act":
                break
            prefix.append(row)
        order = [r["stage_id"] for r in prefix]
        closures = [
            r
            for r in prefix
            if r["tool"] == "set_gripper" and r["arguments"].get("value") == 0
        ]
        required = ["align", "close", "lift"]
        ordered = all(k in order for k in required) and [
            order.index(k) for k in required
        ] == sorted(order.index(k) for k in required)
        failures = [r for r in prefix if r["next_decision"] == "stop_and_diagnose"]
        grasp = {
            "objective": "first_attempt_verified_grasp",
            "closure_commands_before_handoff": len(closures),
            "required_stage_order_observed": ordered,
            "stage_contract_satisfied": ordered and len(closures) == 1 and not failures,
            "verified": False,
            "status": "continuous_grasp_review_required"
            if ordered and len(closures) == 1 and not failures
            else "incomplete_grasp_intervention",
            "policy_handoff_without_verified_grasp": any(
                r["tool"] == "groot_act" for r in rows
            ),
            "reason": "本接口只有阶段端点，不能证明连续抓持；不得把后续 VLA 原生成功当作本次抓取修复完成",
        }
    return {
        "schema": "task1_repair_sequence_review_v1",
        "record": artifact,
        "plan": plan_artifact,
        "attempt_id": record["attempt_id"],
        "method_id": plan["method_id"],
        "method_version": plan["method_version"],
        "status": record["status"],
        "steps": rows,
        "native_success_observed": native,
        "grasp_intervention_review": grasp,
        "execution_error_observed": any(r["execution_error"] for r in rows),
        "fall_observed": any(r["after"]["fall"] is True for r in rows),
        "policy_handoff_observed": any(r["tool"] == "groot_act" for r in rows),
        "interpretation": "一次组合介入记录；局部位移不证明抓持、视野改善或任务因果。检查结果来自记录，未自动执行阶段门控，也未证明完整策略续跑。",
        "automatic_retry": False,
    }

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

"""Classify Task1 failure hypotheses with temporal and reviewed evidence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from robots.g1_sim.analysis import diagnose_episode
from robots.g1_sim.analysis_data import fingerprint, load_episode

TAXONOMY = {
    "grasp_misaligned": {
        "label": "抓取位置或姿态不正确",
        "phase": "抓取",
        "required": "连续画面或标定后的抓取点证明闭手时手与香蕉错位",
        "next_check": "回看闭手前后的手指与香蕉位置，核对实际手部运动",
    },
    "target_out_of_reach": {
        "label": "香蕉位置过远",
        "phase": "接近",
        "required": "结合当前身体姿态、关节限制与碰撞约束的可达性检查",
        "next_check": "检查当前全身姿态下的可达范围；腕原点距离不能替代可达性",
    },
    "target_not_visible": {
        "label": "视野内没有香蕉，未形成抓取",
        "phase": "观察 / 接近",
        "required": "闭手或接近阶段真实策略输入图像及未形成抓持的证据",
        "next_check": "审阅 VLA 实际收到的连续图像，区分遮挡、出画和渲染异常",
    },
    "transport_slip": {
        "label": "运输时滑落",
        "phase": "运输",
        "required": "先形成抓持，随后物体相对手滑动；区分主动松手和碰撞",
        "next_check": "逐帧检查手物相对运动、实际手指状态和接触记录",
    },
    "transport_collision": {
        "label": "运输时碰撞掉落",
        "phase": "运输",
        "required": "物体或手与障碍发生碰撞的证据，且碰撞先于失去支撑",
        "next_check": "核对掉落前接触对、碰撞时刻与连续画面；轨迹突变不能单独证明碰撞",
    },
    "premature_release": {
        "label": "松手过早",
        "phase": "运输 / 释放",
        "required": "已抬升，目标范围外发出开手命令，随后目标外下降；核对实际松手",
        "next_check": "检查开手时物体是否已对准目标以及实际手指释放时刻",
    },
    "grasp_timing": {
        "label": "闭手时机不合适",
        "phase": "抓取",
        "required": "手物接近过程与实际闭手时刻的连续证据",
        "next_check": "对齐手物接近、闭手命令、实际手指闭合和物体响应",
    },
    "placement_misaligned": {
        "label": "放置位置不对",
        "phase": "放置",
        "required": "物体在目标外被主动放下或释放的连续证据",
        "next_check": "检查释放前的目标对齐和物体随后运动，区分掉落与主动放置",
    },
}
STATUS_LABELS = {
    "supported": "有证据支持",
    "candidate": "候选原因",
    "insufficient_evidence": "证据不足",
    "conflicting": "证据冲突",
    "not_supported": "当前证据不支持",
}


def _review(
    path: str, source_hash: str, frame_range: list[int], taxonomy: dict
) -> list[dict]:
    if not path:
        return []
    review_path = Path(path).expanduser().resolve()
    data = json.loads(review_path.read_text())
    if data.get("schema") != "task1_attribution_review_v1":
        raise ValueError(
            "Expected review_path schema 'task1_attribution_review_v1' with "
            "reviewer, trajectory_sha256 and findings; "
            f"found {data.get('schema')!r}. "
            "Omit review_path for automatic attribution."
        )
    if (
        data.get("trajectory_sha256") != source_hash
        or not isinstance(data.get("reviewer"), str)
        or not data["reviewer"].strip()
    ):
        raise ValueError("Expected matching trajectory SHA256 and named reviewer")
    entries = data.get("findings")
    if not isinstance(entries, list):
        raise ValueError("Expected review findings list")
    result = []
    for entry in entries:
        frames = entry.get("frames", [])
        if (
            entry.get("cause") not in taxonomy
            or entry.get("assessment") not in {"supports", "contradicts", "candidate"}
            or len(frames) != 2
            or any(type(f) is not int for f in frames)
            or not frame_range[0] <= frames[0] <= frames[1] <= frame_range[1]
            or not isinstance(entry.get("note"), str)
            or not entry["note"].strip()
            or entry.get("evidence_kind")
            not in {"video", "policy_input", "contact_log", "reachability"}
        ):
            raise ValueError(
                "Expected valid cause, assessment, bounded frames and evidence note"
            )
        if (
            entry["cause"] == "target_not_visible"
            and entry["evidence_kind"] != "policy_input"
        ):
            raise ValueError(
                "Expected actual policy_input evidence for visibility attribution"
            )
        if (
            entry["cause"] == "target_out_of_reach"
            and entry["evidence_kind"] != "reachability"
        ):
            raise ValueError("Expected reachability evidence, not wrist distance alone")
        if (
            entry["cause"] == "transport_collision"
            and entry["assessment"] == "supports"
        ):
            collision, loss = entry.get("event_frame"), entry.get("loss_frame")
            if (
                type(collision) is not int
                or type(loss) is not int
                or not frames[0] <= collision < loss <= frames[1]
            ):
                raise ValueError(
                    "Expected collision event_frame before loss_frame within reviewed frames"
                )
        artifact = (review_path.parent / entry.get("evidence_path", "")).resolve()
        if not artifact.is_file():
            raise ValueError(f"Expected existing review evidence file: {artifact}")
        result.append(
            {**entry, "reviewer": data["reviewer"], "artifact": fingerprint(artifact)}
        )
    return result


def attribute_task1_failure(
    source: str,
    start_frame: int = -1,
    end_frame: int = -1,
    side: str = "right",
    review_path: str = "",
    *,
    memory_dir: Path | None = None,
    inbox_dir: Path | None = None,
) -> dict:
    """Classify one temporal window; reviewed evidence stays attributable to its author.

    Args:
        source: Recorded Task1 attempt directory.
        start_frame: Inclusive control frame, or -1 for the first available state.
        end_frame: Inclusive control frame, or -1 for the final available state.
        side: Hand whose grasp and transport are being reviewed.
        review_path: Path to task1_attribution_review_v1 JSON with reviewer,
            trajectory_sha256 and findings citing evidence artifacts.
        memory_dir: Published repair skill definitions.
        inbox_dir: Current run's proposed repair skill definitions.

    Returns:
        Multi-label hypotheses, evidence, missing checks and a separate native outcome.
    """
    from robots.g1_sim.repair_catalog import repair_catalog

    catalog = repair_catalog(memory_dir, inbox_dir)
    taxonomy = {
        cause: {k: entry[k] for k in ("label", "phase", "required", "next_check")}
        for cause, entry in catalog.items()
    }
    ep = load_episode(source)
    if not ep.states or side not in {"left", "right"}:
        raise ValueError("Expected rollout world states and side left or right")
    start = int(ep.steps[0]) if start_frame == -1 else start_frame
    end = int(ep.steps[-1]) if end_frame == -1 else end_frame
    ep.window(start, end)
    reviews = _review(
        review_path, ep.metadata["trajectory"]["sha256"], [start, end], taxonomy
    )
    diagnosis = diagnose_episode(source)
    events = diagnosis["segmentation"]["events"]
    candidates = [
        c
        for c in diagnosis["candidates"]
        if (
            c["symptom"] == "no_object_lift_after_closure"
            and c["side"] == side
            and start <= c["observations"]["closure_frame"] <= end
        )
        or (
            c["symptom"] == "object_descended_outside_target"
            and start <= c["symptom_frame"] <= end
        )
    ]
    labels = {
        key: {
            "code": key,
            **value,
            "status": "insufficient_evidence",
            "evidence": [],
            "counterevidence": [],
            "missing_evidence": [value["required"]],
        }
        for key, value in taxonomy.items()
    }
    symptoms = []

    def add(code: str, strength: str, evidence: dict) -> None:
        item = labels[code]
        item["evidence"].append(evidence)
        if item["status"] == "insufficient_evidence" or strength == "supported":
            item["status"] = strength

    def state_at(frame: int) -> dict:
        return ep.states[int(np.searchsorted(ep.steps, frame))]

    def outside(frame: int) -> bool:
        s = state_at(frame)
        d = (
            np.asarray(s["rigid_states"]["object"][:3])
            - s["rigid_states"]["placement"][:3]
        )
        return bool(abs(d[0]) > 0.15 or abs(d[1]) > 0.10)

    for c in candidates:
        frame = c["symptom_frame"]
        close = c["observations"].get("closure_frame")
        future_lifts = [
            e["frame"]
            for e in events
            if e["event"] == "object_lifted" and e["frame"] > frame
        ]
        symptoms.append(
            {
                "type": c["symptom"],
                "frame": frame,
                "cause_window": c["candidate_cause_window"],
                "observation_end_beyond_window": frame > end,
                "later_lift_frames": future_lifts,
                "recovery_status": "later_lift_observed"
                if future_lifts
                else "no_later_lift_observed",
                "evidence": c["observations"],
            }
        )
        if close is not None:
            evidence = {
                "kind": "trajectory",
                "frames": [close, frame],
                "fact": "闭手命令后未满足持续抬升判据；不能单独区分位置、时机或接触问题",
                "values": c["observations"],
            }
            add("grasp_misaligned", "candidate", evidence)
            add("grasp_timing", "candidate", evidence)
            continue
        lift = c["observations"]["preceding_lift_frame"]
        openings = [
            e["frame"]
            for e in events
            if e["event"] == "hand_opened"
            and e["evidence"]["side"] == side
            and lift <= e["frame"] <= frame
        ]
        # Associate the event with this hand only when its closed command spans the lift.
        owns_lift = state_at(lift)["hand_commands"][side] < 0.5
        release = openings[-1] if openings else None
        release_stays_open = release is not None and all(
            s["hand_commands"][side] >= 0.5
            for s in ep.states[
                int(np.searchsorted(ep.steps, release)) : int(
                    np.searchsorted(ep.steps, frame)
                )
                + 1
            ]
        )
        if (
            owns_lift
            and release is not None
            and outside(release)
            and frame - release <= round(ep.fps)
            and release_stays_open
        ):
            add(
                "premature_release",
                "supported",
                {
                    "kind": "trajectory",
                    "frames": [release, frame],
                    "fact": "抬升后在目标 XY 范围外发出开手命令，随后出现目标外下降；实际接触释放尚未测得",
                    "values": {
                        "lift_frame": lift,
                        "open_command_frame": release,
                        "descent_frame": frame,
                    },
                },
            )
            add(
                "placement_misaligned",
                "candidate",
                {
                    "kind": "trajectory",
                    "frames": [release, frame],
                    "fact": "目标外开手后下降；可能为释放位置错误，也可能是其他过程",
                },
            )
        begin_i, end_i = np.searchsorted(ep.steps, [lift, frame])
        closed = all(
            s["hand_commands"][side] < 0.5 for s in ep.states[begin_i : end_i + 1]
        )
        a, b = state_at(lift), state_at(frame)

        def distance(s: dict) -> float:
            return float(
                np.linalg.norm(
                    np.asarray(s["wrist_poses"][side][:3])
                    - s["rigid_states"]["object"][:3]
                )
            )

        growth = distance(b) - distance(a)
        if owns_lift and closed and growth >= 0.025:
            add(
                "transport_slip",
                "candidate",
                {
                    "kind": "trajectory",
                    "frames": [lift, frame],
                    "fact": "闭手命令保持期间出现目标外下降，腕物距离增加；仍需区分滑脱、碰撞和实际手部执行",
                    "values": {
                        "wrist_object_distance_growth_m": growth,
                        "threshold_m": 0.025,
                    },
                },
            )
        if release is not None:
            labels["transport_slip"]["counterevidence"].append(
                {
                    "frames": [release, frame],
                    "fact": "下降前出现开手命令，不能默认归为闭手运输滑落",
                }
            )

    for entry in reviews:
        item = labels[entry["cause"]]
        evidence = {"kind": "review", **entry}
        if entry["assessment"] == "supports":
            add(entry["cause"], "supported", evidence)
            item["missing_evidence"] = [
                "审阅证据支持该解释，但与最终失败的因果关系仍需验证"
            ]
        elif entry["assessment"] == "candidate":
            add(entry["cause"], "candidate", evidence)
        else:
            item["counterevidence"].append(evidence)
    for item in labels.values():
        contradicted = any(
            e.get("assessment") == "contradicts" for e in item["counterevidence"]
        )
        if contradicted:
            item["status"] = "conflicting" if item["evidence"] else "not_supported"
        item["status_label"] = STATUS_LABELS[item["status"]]
    supported = [x["code"] for x in labels.values() if x["status"] == "supported"]
    possible = [x["code"] for x in labels.values() if x["status"] == "candidate"]
    conflicts = [x["code"] for x in labels.values() if x["status"] == "conflicting"]
    outcome = (
        "success"
        if ep.outcome is True
        else "failure"
        if ep.outcome is False
        else "unknown"
    )
    return {
        "schema": "task1_failure_attribution_v2",
        "source": str(ep.source),
        "trajectory_sha256": ep.metadata["trajectory"]["sha256"],
        "native_outcome": outcome,
        "side": side,
        "frame_range": [start, end],
        "taxonomy": taxonomy,
        "categories": list(labels.values()),
        "repair_skill_routes": [
            {
                "cause": cause,
                "skill_id": catalog[cause]["id"],
                "cause_status": labels[cause]["status"],
            }
            for cause in supported + possible
        ],
        "symptoms": symptoms,
        "summary": {
            "supported_causes": supported,
            "candidate_causes": possible,
            "conflicting_causes": conflicts,
            "classification": "supported_hypotheses" if supported else "unresolved",
            "label": "有证据支持的原因假设" if supported else "原因待确认",
            "task_failure_cause_confirmed": False,
        },
        "causal_validation": "not_performed",
        "evidence_coverage": {
            "world_states": True,
            "hand_commands": True,
            "automatic_contact_analysis": False,
            "automatic_visibility_analysis": False,
            "automatic_reachability_analysis": False,
            "reviewed_evidence_count": len(reviews),
        },
        "limitations": [
            "类别为可并存的原因假设；有证据支持不等于已验证最终失败因果。",
            "腕原点不是标定抓取点，距离不能单独证明抓取错位或目标不可达。",
            "闭手命令不证明接触；轨迹突变不证明碰撞；第一视角录像不保证等同真实策略输入。",
            "后续再次抬升仅表示可能恢复，不证明此前异常无影响。",
            "native_outcome 为 success 或 unknown 时，不计入失败原因统计。",
        ],
    }

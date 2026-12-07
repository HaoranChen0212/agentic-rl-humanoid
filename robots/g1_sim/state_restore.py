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

"""Reconstruct a recorded Task1 prefix and measure restoration fidelity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

TOLERANCES = {
    "position_m": 0.001,
    "orientation_rad": 0.01,
    "joint_position_rad": 0.005,
    "linear_velocity_m_s": 0.01,
    "angular_velocity_rad_s": 0.02,
    "joint_velocity_rad_s": 0.02,
    "hand_command": 1e-6,
}


def load_prefix(source: str, frame: int) -> dict:
    """Validate a finalized native recording before changing simulation state."""
    path = Path(source).resolve()
    marker = json.loads((path / "recording-complete.json").read_text())
    if (
        not marker["finalized"]
        or type(frame) is not int
        or not 0 <= frame <= marker["control_steps"]
    ):
        raise ValueError(
            "Expected a finalized recording and an available nonnegative frame"
        )
    meta = json.loads((path / "analysis-meta.json").read_text())
    if meta["task"] != "task1":
        raise ValueError("Recorded-state restoration supports Task1 only")
    raw = (path / "trajectory.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != marker["control_steps"] + 1 or any(
        r["state"]["steps"] != i for i, r in enumerate(rows)
    ):
        raise ValueError("Expected contiguous states starting at frame zero")
    if rows[frame]["state"]["terminal_reason"]:
        raise ValueError("Select a frame before native termination")
    for row in rows[: frame + 1]:
        compare_state(row["state"], row["state"])
    for i, row in enumerate(rows[1 : frame + 1], 1):
        action = row["action"]
        if (
            action["kind"] != "policy"
            or action["joint_overrides"]
            or action["hand_overrides"]
        ):
            raise ValueError(
                "Replay currently requires an unmodified native-policy prefix"
            )
        token = np.asarray(action["sonic_token"], dtype=float)
        hands = np.asarray([action["left_hand"], action["right_hand"]], dtype=float)
        if (
            token.shape != (64,)
            or not np.isfinite(token).all()
            or not np.isfinite(hands).all()
        ):
            raise ValueError(
                "Expected finite 64-dimensional SONIC tokens and hand commands"
            )
        if action["pre_control_step"] != i - 1:
            raise ValueError(
                "Recorded actions are not aligned to their preceding state"
            )
    return {
        "source": str(path),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "frame": frame,
        "metadata": meta,
        "rows": rows[: frame + 1],
    }


def compare_state(expected: dict, actual: dict) -> dict:
    """Compare physical state, including quaternion sign equivalence and velocities."""
    errors = dict.fromkeys(TOLERANCES, 0.0)

    def maximum(key: str, a: object, b: object) -> None:
        left, right = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if (
            left.shape != right.shape
            or not np.isfinite(left).all()
            or not np.isfinite(right).all()
        ):
            raise ValueError("State arrays must have equal shapes and finite values")
        errors[key] = max(errors[key], float(np.max(np.abs(left - right))))

    def pose(left: list, right: list) -> None:
        maximum("position_m", left[:3], right[:3])
        a, b = np.asarray(left[3:7]), np.asarray(right[3:7])
        if (
            not np.isfinite(a).all()
            or not np.isfinite(b).all()
            or min(np.linalg.norm(a), np.linalg.norm(b)) == 0
        ):
            raise ValueError("Expected finite nonzero quaternions")
        angle = 2 * np.arccos(
            np.clip(
                abs(float(np.dot(a, b))) / (np.linalg.norm(a) * np.linalg.norm(b)), 0, 1
            )
        )
        errors["orientation_rad"] = max(errors["orientation_rad"], float(angle))

    pose(expected["root_pose"], actual["root_pose"])
    maximum(
        "linear_velocity_m_s",
        expected["root_velocity"][:3],
        actual["root_velocity"][:3],
    )
    maximum(
        "angular_velocity_rad_s",
        expected["root_velocity"][3:],
        actual["root_velocity"][3:],
    )
    if (
        expected["joint_positions"].keys() != actual["joint_positions"].keys()
        or expected["rigid_states"].keys() != actual["rigid_states"].keys()
    ):
        raise ValueError("Joint names and rigid asset names must match")
    names = sorted(expected["joint_positions"])
    maximum(
        "joint_position_rad",
        [expected["joint_positions"][n] for n in names],
        [actual["joint_positions"][n] for n in names],
    )
    maximum(
        "joint_velocity_rad_s", expected["joint_velocities"], actual["joint_velocities"]
    )
    for name, left in expected["rigid_states"].items():
        right = actual["rigid_states"][name]
        pose(left, right)
        maximum("linear_velocity_m_s", left[7:10], right[7:10])
        maximum("angular_velocity_rad_s", left[10:13], right[10:13])
    for side in ("left", "right"):
        pose(expected["wrist_poses"][side], actual["wrist_poses"][side])
        maximum(
            "hand_command",
            expected["hand_commands"][side],
            actual["hand_commands"][side],
        )
    passed = (
        all(errors[k] <= v for k, v in TOLERANCES.items())
        and expected["steps"] == actual["steps"]
    )
    return {
        "within_tolerance": passed,
        "max_errors": errors,
        "tolerances": TOLERANCES,
        "expected_frame": expected["steps"],
        "actual_frame": actual["steps"],
    }


def prepare_restore(session: object, source: str, frame: int) -> dict:
    """Reset the original manifest scene and validate deployment provenance."""
    from dataclasses import asdict

    prefix = load_prefix(source, frame)
    meta = prefix["metadata"]
    current = json.loads((session.directory / "launch.json").read_text())
    for key in ("config_sha256", "manifest_sha256", "processor_sha256"):
        if current[key] != meta["launch"][key]:
            raise ValueError(f"Restoration deployment differs in {key}")
    checkpoint = json.loads((session.directory / "checkpoint.json").read_text())
    if checkpoint["checkpoint_files"] != meta["checkpoint"]["checkpoint_files"]:
        raise ValueError("Restoration checkpoint digest differs")
    row = meta["scenario"]["row_index"]
    if asdict(session.rows[row]) != meta["scenario"]:
        raise ValueError(
            "Manifest scene, background transform, or initial poses differ"
        )
    session.reset(row)
    meta_path = session.run_dir / "analysis-meta.json"
    replay_meta = json.loads(meta_path.read_text())
    replay_meta["restoration"] = {
        "mode": "replay_then_align",
        "source": prefix["source"],
        "source_sha256": prefix["source_sha256"],
        "target_frame": frame,
        "exact_restore": False,
    }
    meta_path.write_text(json.dumps(replay_meta, indent=2))
    prefix["initial_comparison"] = compare_state(
        prefix["rows"][0]["state"], session.state()
    )
    session.restore_context = prefix
    write_path = session.run_dir / "restore-progress.json"
    result = {
        "target_frame": frame,
        "current_frame": 0,
        "initial_comparison": prefix["initial_comparison"],
        "source": prefix["source"],
        "source_sha256": prefix["source_sha256"],
    }
    write_path.write_text(json.dumps(result, indent=2))
    return result


def recorded_controller_state(state: dict, sim_names: list, body_names: list) -> dict:
    """Extract SONIC inputs, rotating world angular velocity into the base frame."""
    quat = np.asarray(state["root_pose"][3:7], dtype=np.float32)
    velocity = np.asarray(state["root_velocity"][3:], dtype=np.float32)
    xyz = -quat[1:]
    cross = 2 * np.cross(xyz, velocity)
    angular = velocity + quat[0] * cross + np.cross(xyz, cross)
    indices = [sim_names.index(name) for name in body_names]
    return {
        "root_quat_wxyz": quat,
        "joint_position": np.asarray(
            [state["joint_positions"][name] for name in body_names], dtype=np.float32
        ),
        "joint_vel_isaaclab": np.asarray(state["joint_velocities"], dtype=np.float32)[
            indices
        ],
        "base_ang_vel": angular,
    }


def align_recorded_state(session: object, context: dict) -> dict:
    """Write recorded dynamics and rebuild the native controller from recorded inputs."""
    import torch
    from sonic_policy import (
        G1_DEFAULT_ANGLES_ISAACLAB,
        RobotState,
        projected_gravity_from_root_quat,
    )

    runtime, slot = session.runtime, session.slot
    env, robot = runtime["env"], runtime["robot"]
    rows = context["rows"]
    target = rows[-1]["state"]

    def controller_state(state: dict) -> RobotState:
        values = recorded_controller_state(
            state, runtime["sim_joint_names"], runtime["body_joint_names"]
        )
        values["joint_pos_rel_isaaclab"] = (
            values.pop("joint_position") - G1_DEFAULT_ANGLES_ISAACLAB
        )
        values["gravity_dir"] = projected_gravity_from_root_quat(
            values["root_quat_wxyz"]
        )
        return RobotState(**values)

    session.policy.reset(controller_state(rows[0]["state"]), frame_idx=0)
    max_target_error = 0.0
    for index, row in enumerate(rows[1:]):
        sonic_action = session.policy.act_with_token(
            controller_state(rows[index]["state"]),
            np.asarray(row["action"]["sonic_token"], dtype=np.float32),
            frame_idx=index,
            advance=True,
        )
        expected = np.asarray(row["action"]["joint_targets"])[
            runtime["body_action_ids"]
        ]
        actual = sonic_action.q_target_isaaclab
        if "body_soft_limits" in runtime:
            limits = runtime["body_soft_limits"].detach().cpu().numpy()
            actual = np.clip(actual, limits[:, 0], limits[:, 1])
        max_target_error = max(
            max_target_error, float(np.max(np.abs(actual - expected)))
        )
    slot.policy = session.policy

    def tensor(values: object) -> object:
        return torch.as_tensor(
            values, dtype=torch.float32, device=runtime["device"]
        ).unsqueeze(0)

    robot.write_root_pose_to_sim(tensor(target["root_pose"]))
    robot.write_root_velocity_to_sim(tensor(target["root_velocity"]))
    robot.write_joint_state_to_sim(
        tensor(
            [target["joint_positions"][name] for name in runtime["sim_joint_names"]]
        ),
        tensor(target["joint_velocities"]),
    )
    for name, values in target["rigid_states"].items():
        env.scene[name].write_root_pose_to_sim(tensor(values[:7]))
        env.scene[name].write_root_velocity_to_sim(tensor(values[7:13]))
    if context["frame"]:
        slot.last_action = tensor(rows[-1]["action"]["joint_targets"])[0]
        robot.set_joint_position_target(
            slot.last_action.unsqueeze(0), joint_ids=runtime["action_joint_sim_ids_t"]
        )
    slot.left_hand_state_open01 = target["hand_commands"]["left"]
    slot.right_hand_state_open01 = target["hand_commands"]["right"]
    slot.steps = target["steps"]
    slot.query_count = target["query_count"]
    slot.terminal_reason = target["terminal_reason"]
    slot.fall = target["fall"]
    slot.min_root_height = min(row["state"]["root_pose"][2] for row in rows)
    slot.success_state_history = {
        name: {
            "root_pose": [
                np.asarray(row["state"]["rigid_states"][name][:7], dtype=np.float64)
                for row in rows
            ],
            "root_velocity": [
                np.asarray(row["state"]["rigid_states"][name][7:13], dtype=np.float64)
                for row in rows
            ],
        }
        for name in runtime["success_state_assets"]
    }
    slot.success_result = target["success_metrics"].copy()
    slot.max_object_lift = float(slot.success_result.get("max_object_lift", 0.0))
    slot.final_delta = slot.success_result.get("final_object_placement_delta")
    slot.final_object_speed = slot.success_result.get("final_object_speed")
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.scene.update(dt=0.0)
    # Preserve the replay record; state injection is a separate, explicit event.
    (session.run_dir / "restored-state.json").write_text(
        json.dumps(session.state(), indent=2)
    )
    return {
        "reconstructed_steps": context["frame"],
        "max_reconstructed_body_target_error_rad": max_target_error,
        "controller_targets_match": max_target_error
        <= TOLERANCES["joint_position_rad"],
    }


def advance_restore(session: object, steps: int = 160) -> dict:
    """Rebuild SONIC history and physics contacts by applying recorded token actions."""
    from types import SimpleNamespace

    context = session.restore_context
    if context is None or type(steps) is not int or not 1 <= steps <= 160:
        raise ValueError("Expected an active restoration and 1..160 replay steps")
    for _ in range(min(steps, context["frame"] - session.slot.steps)):
        if session.slot.terminal_reason:
            break
        action = context["rows"][session.slot.steps + 1]["action"]
        session.slot.chunk = SimpleNamespace(
            token=np.asarray(action["sonic_token"], dtype=np.float32).reshape(1, 1, 64),
            left_hand_gripper=np.asarray([[[action["left_hand"]]]], dtype=np.float32),
            right_hand_gripper=np.asarray([[[action["right_hand"]]]], dtype=np.float32),
        )
        session.slot.chunk_pos = 0
        session.slot.query_count = action["query_index"]
        if session.adapter.before_step is not None:
            session.adapter.before_step(session.args, session.runtime, [session.slot])
        session.adapter.step_active_slots(
            session.args, session.runtime, [session.slot], session.gs, session.adapter
        )
        state = session.state()
        replay_action = {
            **action,
            "kind": "replay",
            "joint_targets": session.slot.last_action.detach().cpu().tolist(),
        }
        with (session.run_dir / "trajectory.jsonl").open("a") as stream:
            stream.write(
                json.dumps({"state": state, "action": replay_action}, allow_nan=False)
                + "\n"
            )
    session.slot.chunk = None
    comparison = compare_state(
        context["rows"][session.slot.steps]["state"], session.state()
    )
    done = session.slot.steps == context["frame"] or bool(session.slot.terminal_reason)
    before_alignment = comparison
    controller = None
    if done and session.slot.steps == context["frame"]:
        controller = align_recorded_state(session, context)
        comparison = compare_state(context["rows"][-1]["state"], session.state())
    result = {
        "done": done,
        "target_frame": context["frame"],
        "current_frame": session.slot.steps,
        "physical_state_matches": session.slot.steps == context["frame"]
        and comparison["within_tolerance"],
        "comparison": comparison,
        "before_alignment": before_alignment,
        "controller": controller,
        "source": context["source"],
        "source_sha256": context["source_sha256"],
        "exact_restore": False,
        "mode": "replay_then_align",
        "limitations": [
            "Source GR00T RNG was not recorded; future stochastic samples cannot be restored identically.",
            "Contact cache is rebuilt by replay and may change after alignment; hidden solver state is not restored exactly.",
            "Static background and scene transforms are reloaded from the verified manifest; pixel identity is not asserted.",
        ],
    }
    (session.run_dir / "restore-progress.json").write_text(json.dumps(result, indent=2))
    if done:
        result.update(session.observe_current())
        session.restore_context = None
    return result

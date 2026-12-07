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

"""Drive Zero-HLM callbacks on the Isaac main thread with bounded commands."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

# Executed by the provisioned simulator Python, outside RPent's environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from robots.g1_sim.channel import parent_alive, write_json


class JointOverride:
    """Keep SONIC running while substituting selected upper-body targets."""

    def __init__(self, policy: object, names: list[str], targets: dict) -> None:
        self.policy = policy
        self.names = names
        self.targets = targets

    def act_with_token(self, *args: object, **kwargs: object) -> SimpleNamespace:
        """Return SONIC lower-body targets plus the requested joint overrides."""
        action = self.policy.act_with_token(*args, **kwargs)
        values = action.q_target_isaaclab.copy()
        for name, value in self.targets.items():
            values[self.names.index(name)] = value
        return SimpleNamespace(q_target_isaaclab=values)


class JointResidual:
    """Add bounded arm offsets to native SONIC targets, retaining its feedforward."""

    def __init__(
        self, policy: object, names: list[str], offsets: dict, limits: dict
    ) -> None:
        self.policy, self.names = policy, names
        self.offsets, self.limits = offsets, limits

    def act_with_token(self, *args: object, **kwargs: object) -> SimpleNamespace:
        """Preserve untouched targets and clip corrected joints to their limits."""
        action = self.policy.act_with_token(*args, **kwargs)
        values = action.q_target_isaaclab.copy()
        for name, offset in self.offsets.items():
            index = self.names.index(name)
            lower, upper = self.limits[name]
            values[index] = min(upper, max(lower, values[index] + offset))
        return SimpleNamespace(q_target_isaaclab=values)


class ArmTargetSmoother:
    """Keep arm target history across commands; leave other body targets intact."""

    def __init__(self, names: list[str], initial: dict[str, float]) -> None:
        self.indices = {name: names.index(name) for name in initial}
        self.previous = dict(initial)
        self.alpha = 0.25
        self.max_delta = 0.04

    def apply(self, targets: object) -> object:
        """Low-pass and limit each selected target to 0.04 radians per step."""
        values = targets.copy()
        for name, index in self.indices.items():
            previous = self.previous[name]
            delta = self.alpha * (float(values[index]) - previous)
            value = previous + min(self.max_delta, max(-self.max_delta, delta))
            values[index] = value
            self.previous[name] = value
        return values


class SmoothedPolicy:
    """Filter native or corrected targets with shared cross-command history."""

    def __init__(self, policy: object, smoother: ArmTargetSmoother) -> None:
        self.policy, self.smoother = policy, smoother

    def act_with_token(self, *args: object, **kwargs: object) -> SimpleNamespace:
        """Return filtered arm targets while preserving the underlying policy update."""
        action = self.policy.act_with_token(*args, **kwargs)
        return SimpleNamespace(
            q_target_isaaclab=self.smoother.apply(action.q_target_isaaclab)
        )


class InteractiveSession:
    """Own one paused-between-commands simulation and its trajectory evidence."""

    def __init__(
        self,
        args: argparse.Namespace,
        adapter: object,
        directory: Path,
        row: int,
        budget: int,
        urdf: Path,
        record_analysis: bool = False,
        walk_assets: str = "",
        controller_mode: str = "reference",
        paired_sft_dir: str = "",
        sft_template: str = "",
        eef_experience_path: str = "",
        eef_experience_mode: str = "online",
    ) -> None:
        import numpy as np
        from evaluation_runner import validate_policy_modalities

        from robots.g1_sim.kinematics import Kinematics

        self.args, self.adapter, self.directory = args, adapter, directory
        self.walk_assets = walk_assets
        self.controller_mode = controller_mode
        self.reference_codec = None
        self.reference_handoff = None
        self.reference_continuation = None
        self.record_analysis = record_analysis
        self.paired_sft_dir = paired_sft_dir
        self.sft_template = sft_template
        self.paired_sft = None
        if record_analysis:
            args.diagnostic_video_interval = 1
        self.rows = adapter.read_manifest(
            args.manifest, expected_count=args.manifest_count
        )
        self.runtime = adapter.setup_runtime(args, 1, adapter)
        self.client = adapter.robot_inference_client(
            args.gr00t_host, args.gr00t_port, args.gr00t_timeout_ms
        )
        self.gs = None
        self.slot = None
        self.episode = 0
        self.budget = budget
        self.snapshot_id = 0
        self.restore_context = None
        self.arm_smoothers = {}
        self.policy_needs_reset = False
        self.placement_validation = None
        self.post_success = None
        self.wrist_feedback_history = {}
        self.closed = False
        self.urdf = urdf
        self.kinematics = Kinematics(urdf)
        self.np = np
        self.modalities = adapter.load_processor_modality_configs(
            args.checkpoint_dir, args.embodiment
        )
        self.client.ping()
        validate_policy_modalities(self.modalities, self.client.get_modality_config())
        if adapter.configure_runtime is not None:
            adapter.configure_runtime(args, self.runtime, self.modalities)
        self.gs = adapter.init_gs_renderer(args, self.runtime["env"])
        if self.gs is None:
            raise RuntimeError("Expected the native GS renderer")
        self.runtime["gs_render"] = self.gs
        self.policy = adapter.make_policies(args, self.runtime, 1)[0]
        from importlib.metadata import version

        from robots.g1_sim.eef_experience import EefExperience, controller_signature

        sources = [
            Path(__file__).with_name(name)
            for name in (
                "reference_control.py",
                "sonic_reference.py",
                "pink_motion.py",
                "interactive_worker.py",
                "reach_control.py",
                "root_motion.py",
            )
        ]
        assets = sorted(
            {
                *self.policy.models_dir.rglob("*.onnx"),
                *self.policy.models_dir.rglob("*.yaml"),
                Path(self.policy.encoder_model_path),
                Path(self.policy.decoder_model_path),
                Path(args.checkpoint_dir) / "processor_config.json",
                Path(args.manifest),
            }
        )
        signature = controller_signature(
            [*sources, urdf, *assets],
            {
                "controller_mode": controller_mode,
                "control_hz": args.control_hz,
                "chunk_horizon": args.chunk_horizon,
                "joint_names": self.runtime["sim_joint_names"],
                "checkpoint_files": json.loads(
                    (directory / "checkpoint.json").read_text()
                )["checkpoint_files"],
                "eef_response_abi": 3,
                "runtime_versions": {
                    name: version(name)
                    for name in (
                        "isaacsim",
                        "isaaclab",
                        "torch",
                        "pin",
                        "pin-pink",
                        "onnxruntime",
                        "numpy",
                    )
                },
            },
        )
        self.eef_experience = EefExperience(
            Path(eef_experience_path or directory / "eef-responses.sqlite3").resolve(),
            signature,
            eef_experience_mode,
            historical_prior=json.loads(
                Path(__file__).with_name("controller_response.json").read_text()
            )
            if controller_mode == "reference"
            else None,
        )
        self.reset(row)

    def get_robot_info(self) -> dict:
        """Describe action names, limits, coordinate frames, and controller semantics."""
        return {
            "body_joints": self.runtime["body_joint_names"],
            "action_joints": self.runtime["action_joint_names"],
            "joint_limits_rad": self.runtime["joint_limits"],
            "body_links": list(self.runtime["robot"].body_names),
            "control_hz": self.args.control_hz,
            "chunk_horizon": self.args.chunk_horizon,
            "wrist_frame": "wrist_yaw_link",
            "position_frame": "world",
            "quaternion_order": "wxyz",
            "correction_limit_rad": 0.35,
            "correction_rate_rad_per_step": 0.02,
            "control": "Reference mode edits motion before SONIC; legacy mode uses downstream overrides and decoupled balance",
            "controller_mode": self.controller_mode,
            "upper_body_control_mode": "sonic_reference_tracking"
            if self.controller_mode == "reference"
            else "tool_full_body",
            "upper_body_balance_controller": self.controller_mode == "reference"
            or bool(self.walk_assets),
            "move_root_backend": "sonic_reference_tracking"
            if self.controller_mode == "reference"
            else "decoupled_g1_walk_balance"
            if self.walk_assets
            else "not_configured",
            "move_eef_to_backend": "pink_reference_then_sonic"
            if self.controller_mode == "reference"
            else "pink_isolated_process",
            "measured_reach_tools": ["reach_eef", "reach_root"]
            if self.controller_mode == "reference"
            else [],
            "paired_sft_enabled": bool(self.paired_sft_dir),
            "eef_experience_mode": self.eef_experience.mode,
            "eef_experience_path": str(self.eef_experience.path),
            "eef_compensation_limit_m": 0.008,
            "collision_aware_ik": False,
            "balance_constrained_ik": False,
            "policy_rgb_depth": False,
            "mesh_rgb_depth": True,
        }

    def state(self) -> dict:
        """Return physical state and task-owned metrics without advancing physics."""
        robot = self.runtime["robot"]
        slot = self.slot
        return {
            "phase": "terminal" if slot.terminal_reason else "paused",
            "pid": os.getpid(),
            "episode": self.episode,
            "row": slot.scenario.row_index,
            "steps": slot.steps,
            "query_count": slot.query_count,
            "native_success": True
            if self.post_success is not None
            else self.placement_validation.first_native_step is not None
            if self.placement_validation is not None
            else (slot.terminal_reason == "success")
            if slot.terminal_reason
            else None,
            "post_success": self.post_success.report() if self.post_success else None,
            "terminal_reason": slot.terminal_reason,
            "fall": slot.fall,
            "success_metrics": slot.success_result,
            "joint_positions": dict(
                zip(
                    self.runtime["sim_joint_names"],
                    robot.data.joint_pos[0].detach().cpu().tolist(),
                    strict=True,
                )
            ),
            "joint_velocities": robot.data.joint_vel[0].detach().cpu().tolist(),
            "root_pose": robot.data.root_state_w[0, :7].detach().cpu().tolist(),
            "root_velocity": robot.data.root_state_w[0, 7:13].detach().cpu().tolist(),
            "rigid_states": {
                name: self.runtime["env"]
                .scene[name]
                .data.root_state_w[0]
                .detach()
                .cpu()
                .tolist()
                for name in self.runtime["success_state_assets"]
            },
            "wrist_poses": {
                side: robot.data.body_state_w[
                    0, list(robot.body_names).index(side + "_wrist_yaw_link"), :7
                ]
                .detach()
                .cpu()
                .tolist()
                for side in ("left", "right")
            },
            "hand_commands": {
                "left": slot.left_hand_state_open01,
                "right": slot.right_hand_state_open01,
            },
            "episodes_remaining": self.budget - self.episode,
            "protocol": "interactive_intervention",
            "arm_smoothing": {
                arm: {
                    "alpha": item.alpha,
                    "max_delta_rad_per_step": item.max_delta,
                    "previous_targets": dict(item.previous),
                }
                for arm, item in self.arm_smoothers.items()
            },
            "placement_validation": self.placement_validation.report
            if self.placement_validation is not None
            else None,
            "training_ready": False,
        }

    def get_scene_state(
        self, name_filter: str = "table", max_results: int = 20, prim_path: str = ""
    ) -> dict:
        """Read physics poses and selected USD scene geometry without stepping."""
        import omni.usd

        from robots.g1_sim.live_geometry import live_body_poses
        from robots.g1_sim.recovery_oracle import articulation_geometry, scene_geometry

        state = self.state()
        bodies = live_body_poses(self.runtime, self.slot.env_id)
        result = {
            "state": state,
            "robot_links": articulation_geometry(
                self.runtime["robot"],
                self.slot.env_id,
                state["steps"],
                name_filter,
                max_results,
            ),
            "geometry": scene_geometry(
                omni.usd.get_context().get_stage(),
                name_filter,
                max_results,
                prim_path=prim_path,
                live_bodies=bodies,
                control_frame=state["steps"],
            ),
            "source": "privileged simulator state; not VLA perception",
            "executed": False,
        }
        write_json(self.run_dir / "scene-state.json", result)
        return result

    def plan_held_object_motion(
        self, arm: str, object_goal: list[float], quat_wxyz: list[float]
    ) -> dict:
        """Compute an object-aware candidate from one paused live state."""
        from robots.g1_sim.recovery_oracle import held_object_goal

        return held_object_goal(self.state(), arm, object_goal, quat_wxyz)

    def plan_grasp_approach(
        self,
        arm: str,
        object_grasp_offset: list[float],
        grasp_offset_in_wrist: list[float],
        quat_wxyz: list[float],
        transit_z: float | None = None,
        clearance_m: float = 0.08,
        steps: int = 120,
    ) -> dict:
        """Compute a composite candidate and per-waypoint IK without robot motion."""
        from robots.g1_sim.recovery_oracle import grasp_approach

        result = grasp_approach(
            self.state(),
            arm,
            object_grasp_offset,
            grasp_offset_in_wrist,
            quat_wxyz,
            transit_z,
            clearance_m,
            steps,
        )
        for waypoint in result["waypoints"]:
            args = waypoint["arguments"]
            waypoint["ik"] = self.solve_ik(
                {arm: {"xyz": args["xyz"], "quat_wxyz": args["quat_wxyz"]}}
            )
        result["all_waypoint_ik_converged"] = all(
            w["ik"]["converged"] for w in result["waypoints"]
        )
        result["ik_scope"] = (
            "Each target from current posture, fixed waist/root; no swept collision check"
        )
        write_json(self.run_dir / "grasp-approach.json", result)
        return result

    def reset(self, row: int) -> dict:
        """Reset to a manifest initial state, including policy history and counters."""
        if type(row) is not int or not 0 <= row < len(self.rows):
            raise ValueError("Expected a valid zero-based manifest row")
        if self.episode >= self.budget:
            raise ValueError("Session episode budget exhausted")
        if self.paired_sft is not None:
            self.paired_sft.discard()
            self.paired_sft = None
        if self.slot is not None:
            write_json(self.run_dir / "end-state.json", self.state())
            if self.slot.video is not None:
                self.slot.video.close()
        self.episode += 1
        self.restore_context = None
        self.arm_smoothers = {}
        self.policy_needs_reset = False
        self.reference_handoff = None
        self.reference_continuation = None
        self.placement_validation = None
        self.post_success = None
        self.wrist_feedback_history = {}
        self.run_dir = self.directory / f"attempt_{self.episode:04d}"
        self.run_dir.mkdir()
        self.client.reset()
        self.slot = self.adapter.env_slot_type(env_id=0)
        self.adapter.reset_slot(
            self.args,
            self.runtime,
            self.slot,
            self.rows[row],
            self.policy,
            self.run_dir,
            self.adapter,
        )
        self.adapter.synchronize_reset_wave(self.args, self.runtime, [self.slot])
        if self.record_analysis:
            from dataclasses import asdict

            checkpoint_path = self.directory / "checkpoint.json"
            write_json(
                self.run_dir / "analysis-meta.json",
                {
                    "schema": "g1_task1_analysis_v1",
                    "task": "task1",
                    "control_hz": self.args.control_hz,
                    "chunk_horizon": self.args.chunk_horizon,
                    "scenario": asdict(self.rows[row]),
                    "checkpoint": json.loads(checkpoint_path.read_text()),
                    "launch": json.loads((self.directory / "launch.json").read_text()),
                    "video_frame_zero_control_step": 1,
                    "policy_rng": "Native torch random sampling; reset does not reseed. RNG state not captured.",
                    "contact_state": "unavailable",
                    "training_ready": False,
                },
            )
            with (self.run_dir / "trajectory.jsonl").open("w") as stream:
                stream.write(
                    json.dumps({"state": self.state(), "action": None}, allow_nan=False)
                    + "\n"
                )
        return self.observe_current()

    def prepare_restore(self, source: str, frame: int) -> dict:
        """Start a validated replay from the recorded manifest initial state."""
        from robots.g1_sim.state_restore import prepare_restore

        if not self.record_analysis:
            raise ValueError("State restoration requires --sim-record-analysis")
        return prepare_restore(self, source, frame)

    def advance_restore(self, steps: int = 160) -> dict:
        """Reconstruct up to 160 recorded control steps and report state error."""
        from robots.g1_sim.state_restore import advance_restore

        result = advance_restore(self, steps)
        if (
            self.paired_sft_dir
            and result["done"]
            and result["physical_state_matches"]
            and result["controller"]["controller_targets_match"]
            and self.paired_sft is None
        ):
            from robots.g1_sim.paired_sft import PairedSFTRecorder

            self.paired_sft = PairedSFTRecorder(
                Path(self.paired_sft_dir),
                Path(self.sft_template),
                self.run_dir,
                {
                    "source": result["source"],
                    "source_sha256": result["source_sha256"],
                    "frame": result["target_frame"],
                    "exact_restore": result["exact_restore"],
                    "physical_state_matches": result["physical_state_matches"],
                    "controller_targets_match": result["controller"][
                        "controller_targets_match"
                    ],
                },
                self.args.task_description,
                self.args.control_hz,
            )
        return result

    def observe_current(self) -> dict:
        """Save current ego/third-person RGB and state at one physical step."""
        from evaluation_video import capture_third_person
        from PIL import Image

        env = self.runtime["env"]
        self.adapter.refresh_eval_head_camera(self.args, self.runtime)
        env.sim.render()
        env.scene.update(dt=0.0)
        frame = self.adapter.capture_gs_frame_env(
            env,
            self.gs,
            self.runtime["robot"],
            self.runtime["sim_joint_names"],
            0,
            self.adapter,
        )
        self.slot.final_frame = frame
        self.snapshot_id += 1
        prefix = self.directory / f"observation_{self.snapshot_id:06d}"
        images = {}
        for name, rgb in (
            ("ego", frame),
            ("third_person", capture_third_person(env, 0)),
        ):
            if rgb is not None:
                path = str(prefix) + "_" + name + ".png"
                Image.fromarray(rgb).save(path)
                images[name] = path
        geometry = self._save_mesh_geometry(prefix, images)
        result = {
            "geometry": geometry,
            "snapshot_id": self.snapshot_id,
            "images": images,
            "state": self.state(),
            "camera_source": "native_gs_ego_and_isaac_third_person",
        }
        write_json(prefix.with_suffix(".json"), result)
        write_json(self.directory / "live-state.json", result["state"])
        return result

    def _save_mesh_geometry(self, prefix: Path, images: dict) -> dict:
        from PIL import Image
        from wbc_play_groot_sonic import get_head_camera

        from robots.g1_sim.geometry import world_map
        from robots.g1_sim.kinematics import transform

        camera = get_head_camera(self.runtime["env"])
        camera.update(dt=0.0, force_recompute=True)
        data = camera.data
        rgb = data.output["rgb"][0].detach().cpu().numpy()[..., :3]
        depth = (
            data.output["distance_to_image_plane"][0].detach().cpu().numpy().squeeze(-1)
        )
        intrinsics = data.intrinsic_matrices[0].detach().cpu().numpy()
        position = data.pos_w[0].detach().cpu().tolist()
        quaternion = data.quat_w_ros[0].detach().cpu().tolist()
        matrix = transform(position, quaternion)
        xyz = world_map(depth, intrinsics, matrix)
        images["mesh_head"] = str(prefix) + "_mesh_head.png"
        Image.fromarray(rgb).save(images["mesh_head"])
        path = str(prefix) + "_mesh_geometry.npz"
        self.np.savez_compressed(
            path,
            depth=depth,
            world_xyz=xyz,
            intrinsics=intrinsics,
            camera_to_world=matrix,
        )
        return {
            "path": path,
            "view": "mesh_head",
            "shape": list(depth.shape),
            "depth_units": "meters",
            "depth_convention": "optical_axis",
            "camera_axes": "ROS: x right, y down, z forward",
            "intrinsics": intrinsics.tolist(),
            "camera_to_world": matrix.tolist(),
            "valid_pixels": int(self.np.isfinite(xyz).all(axis=-1).sum()),
            "source": "Isaac mesh only; GS background has no corresponding depth",
        }

    def sample_world_xyz(
        self, pixels: list[list[int]], snapshot_id: int = -1, neighborhood: int = 0
    ) -> dict:
        """Sample saved mesh-head pixels, never policy GS background pixels."""
        from robots.g1_sim.geometry import sample_points

        record = self.view_env_state(snapshot_id)
        with self.np.load(record["geometry"]["path"]) as data:
            points = sample_points(data["world_xyz"], pixels, neighborhood)
        return {
            "snapshot_id": record["snapshot_id"],
            "view": "mesh_head",
            "frame": "world",
            "units": "meters",
            "points": points,
        }

    def query_world_map(
        self, bbox: list[int], snapshot_id: int = -1, max_points: int = 256
    ) -> dict:
        """Sample a half-open mesh image box [row0,col0,row1,col1]."""
        record = self.view_env_state(snapshot_id)
        height, width = record["geometry"]["shape"]
        if (
            len(bbox) != 4
            or any(type(v) is not int for v in bbox)
            or not 0 <= bbox[0] < bbox[2] <= height
            or not 0 <= bbox[1] < bbox[3] <= width
            or type(max_points) is not int
            or not 1 <= max_points <= 4096
        ):
            raise ValueError("Expected a valid half-open bbox and max_points 1..4096")
        with self.np.load(record["geometry"]["path"]) as data:
            crop = data["world_xyz"][bbox[0] : bbox[2], bbox[1] : bbox[3]]
            rows, cols = self.np.where(self.np.isfinite(crop).all(axis=-1))
            indices = self.np.linspace(
                0, len(rows) - 1, min(len(rows), max_points), dtype=int
            )
            points = [
                {
                    "pixel": [int(rows[i] + bbox[0]), int(cols[i] + bbox[1])],
                    "xyz": crop[rows[i], cols[i]].tolist(),
                }
                for i in indices
            ]
        return {
            "snapshot_id": record["snapshot_id"],
            "view": "mesh_head",
            "frame": "world",
            "units": "meters",
            "points": points,
            "valid_count": len(rows),
        }

    def view_env_state(self, snapshot_id: int = -1) -> dict:
        """Read an immutable observation using its recorded snapshot ID."""
        selected = self.snapshot_id if snapshot_id == -1 else snapshot_id
        if type(selected) is not int or not 1 <= selected <= self.snapshot_id:
            raise ValueError("Snapshot ID is outside this session")
        return json.loads(
            (self.directory / f"observation_{selected:06d}.json").read_text()
        )

    def _coordinates(self) -> tuple:
        from robots.g1_sim.kinematics import transform

        state = self.state()
        root = state["root_pose"]
        return state["joint_positions"], transform(root[:3], root[3:])

    def forward_kinematics(self, joint_positions: dict | None = None) -> dict:
        """Compute both wrist frames and torso; report native pose agreement."""
        from scipy.spatial.transform import Rotation

        from robots.g1_sim.kinematics import pose, transform

        q, base = self._coordinates()
        if joint_positions:
            if set(joint_positions) - self.kinematics.limits.keys():
                raise ValueError("Unknown movable URDF joint")
            q.update(joint_positions)
        result = {}
        robot = self.runtime["robot"]
        for link in ("left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link"):
            matrix = self.kinematics.fk(q, link, base)
            value = {"pose": pose(matrix)}
            if joint_positions is None:
                index = robot.body_names.index(link)
                native = robot.data.body_state_w[0, index, :7].detach().cpu().tolist()
                actual = transform(native[:3], native[3:])
                value["native_pose"] = pose(actual)
                value["position_error_m"] = float(
                    self.np.linalg.norm(actual[:3, 3] - matrix[:3, 3])
                )
                value["rotation_error_rad"] = float(
                    Rotation.from_matrix(actual[:3, :3] @ matrix[:3, :3].T).magnitude()
                )
            result[link] = value
        return {
            "frame": "world",
            "units": "meters/radians",
            "links": result,
            "executed": False,
        }

    def solve_ik(self, targets: dict) -> dict:
        """Solve wrist targets for one or both arms with the waist fixed."""
        alignment = self.forward_kinematics()
        if any(
            v["position_error_m"] > 0.005 or v["rotation_error_rad"] > 0.03
            for name, v in alignment["links"].items()
            if name in {side + "_wrist_yaw_link" for side in targets}
        ):
            raise ValueError("URDF does not match live Isaac poses; IK is disabled")
        q, base = self._coordinates()
        return self.kinematics.solve(q, targets, base)

    def _advance(
        self,
        steps: int,
        prompt: str | None = None,
        hands: dict | None = None,
        joints: dict | None = None,
        capture: bool = True,
        joint_offsets: dict | None = None,
        wrist_feedback: object | None = None,
        body_policy: object | None = None,
        reference_control: object | None = None,
    ) -> dict:
        if type(steps) is not int or not 1 <= steps <= 160:
            raise ValueError("Expected 1..160 control steps")
        if not self.slot.active:
            raise ValueError("Episode is terminal; reset before executing actions")
        if (
            self.paired_sft is not None
            and prompt is not None
            and prompt != self.paired_sft.task
        ):
            raise ValueError(
                "Paired SFT must retain the original training task instruction"
            )
        self.command_phase = "preparing"
        original_prompt = self.args.task_description
        before = self.observe_current() if capture else None
        from robots.g1_sim.exclusive_control import FullBodyCommand

        control = (
            FullBodyCommand(
                self.args,
                self.runtime,
                self.slot,
                joints,
                self.state(),
                steps,
                self.walk_assets,
            )
            if joints
            else None
        )
        if control is None and body_policy is None and self.policy_needs_reset:
            self._resume_native_controller()
        start_query_count = self.slot.query_count
        start_step = self.slot.steps
        command_dir = self.run_dir / f"action_{start_step:06d}"
        suffix = 0
        while command_dir.exists():
            suffix += 1
            command_dir = self.run_dir / f"action_{start_step:06d}_{suffix:03d}"
        command_dir.mkdir()
        self.command_action_directory = str(command_dir)
        executed = 0
        from contextlib import nullcontext

        with control.gains if control else nullcontext():
            try:
                if prompt is not None:
                    if not isinstance(prompt, str) or not 1 <= len(prompt) <= 2000:
                        raise ValueError(
                            "Expected a nonempty prompt of at most 2000 characters"
                        )
                    self.args.task_description = prompt
                self.slot.chunk = None
                for index in range(steps):
                    if not self.slot.active or (control and control.goal.reason):
                        break
                    if reference_control is not None:
                        if reference_control.goal.reason:
                            break
                        policy_action = reference_control.prepare_step(self.slot)
                    elif body_policy is not None:
                        if body_policy.goal.reason:
                            break
                        if (
                            self.slot.chunk is None
                            or self.slot.chunk_pos >= self.args.chunk_horizon
                        ):
                            self.slot.chunk = body_policy.chunk(
                                self.args.chunk_horizon, hands
                            )
                            self.slot.chunk_pos = 0
                        self.slot.policy = body_policy
                        self.policy_needs_reset = True
                        policy_action = {"pre_control_step": self.slot.steps}
                    elif control is not None:
                        policy_action = control.prepare_step(self.slot)
                        self.policy_needs_reset = True
                    else:
                        if (
                            self.slot.chunk is None
                            or self.slot.chunk_pos >= self.args.chunk_horizon
                        ):
                            client = self.client
                            query_record = None
                            if self.record_analysis:
                                from robots.g1_sim.policy_inputs import (
                                    PolicyInputRecorder,
                                )

                                query_directory = command_dir / f"query_{index:04d}"
                                query_record = str(query_directory / "request.json")
                                client = PolicyInputRecorder(
                                    self.client,
                                    query_directory,
                                    {
                                        "control_step": self.slot.steps,
                                        "query_index": self.slot.query_count + 1,
                                        "command_start_step": start_step,
                                        "joint_overrides": joints,
                                        "hand_overrides": hands,
                                        "joint_offsets": joint_offsets,
                                        "wrist_feedback": wrist_feedback.spec
                                        if wrist_feedback
                                        else None,
                                        "smoothed_arms": list(self.arm_smoothers),
                                    },
                                )
                            self.adapter.request_chunk(
                                self.args,
                                self.runtime,
                                client,
                                self.modalities,
                                self.gs,
                                self.slot,
                                self.adapter,
                            )
                            chunk = self.slot.chunk
                            self.np.savez_compressed(
                                command_dir / f"prediction_{index:04d}.npz",
                                token=chunk.token,
                                left=chunk.left_hand_gripper,
                                right=chunk.right_hand_gripper,
                            )
                            if self.adapter.after_chunk is not None:
                                self.adapter.after_chunk(
                                    self.args, self.runtime, self.slot
                                )
                        if self.reference_handoff is not None:
                            seed, handoff_index = self.reference_handoff
                            phase = min(1.0, (handoff_index + 1) / 20)
                            blend = phase**3 * (10 - 15 * phase + 6 * phase**2)
                            native = self.slot.chunk.token[
                                0, self.slot.chunk_pos
                            ].copy()
                            self.slot.chunk.token[0, self.slot.chunk_pos] = (
                                1 - blend
                            ) * seed + blend * native
                            self.reference_handoff = (
                                None if phase == 1 else (seed, handoff_index + 1)
                            )
                        policy_action = {
                            "sonic_token": self.slot.chunk.token[
                                0, self.slot.chunk_pos
                            ].tolist(),
                            "left_hand": float(
                                self.slot.chunk.left_hand_gripper[
                                    0, self.slot.chunk_pos, 0
                                ]
                            ),
                            "right_hand": float(
                                self.slot.chunk.right_hand_gripper[
                                    0, self.slot.chunk_pos, 0
                                ]
                            ),
                            "query_index": self.slot.query_count,
                            "chunk_index": self.slot.chunk_pos,
                            "pre_control_step": self.slot.steps,
                            "policy_input_record": query_record,
                        }
                        if hands:
                            for side, value in hands.items():
                                getattr(self.slot.chunk, side + "_hand_gripper")[
                                    0, self.slot.chunk_pos, 0
                                ] = value
                    if joint_offsets:
                        fraction = min(1.0, (index + 1) / 32)
                        self.slot.policy = JointResidual(
                            self.policy,
                            self.runtime["body_joint_names"],
                            {
                                name: fraction * value
                                for name, value in joint_offsets.items()
                            },
                            self.runtime["joint_limits"],
                        )
                    if wrist_feedback is not None:
                        targets = wrist_feedback.targets(index)
                        self.slot.policy = JointOverride(
                            self.policy, self.runtime["body_joint_names"], targets
                        )
                    if control is None and reference_control is None:
                        for smoother in self.arm_smoothers.values():
                            self.slot.policy = SmoothedPolicy(
                                self.slot.policy, smoother
                            )
                    self.command_phase = "stepping"
                    if control is None and self.adapter.before_step is not None:
                        self.adapter.before_step(self.args, self.runtime, [self.slot])
                    if reference_control is None:
                        self.reference_continuation = None
                        if body_policy is not None or control is not None:
                            self.reference_handoff = None
                    training_frame = None
                    if self.paired_sft is not None:
                        if (
                            control is not None
                            or body_policy is not None
                            or hands
                            or joints
                            or joint_offsets
                            or wrist_feedback
                            or self.arm_smoothers
                        ):
                            raise ValueError(
                                "Paired SFT cannot record downstream overrides; use reference tools"
                            )
                        from robots.g1_sim.paired_sft import (
                            applied_action,
                            capture_observation,
                        )

                        training_frame = (
                            self.slot.steps,
                            *capture_observation(self),
                            applied_action(self),
                        )
                    self.adapter.step_active_slots(
                        control.args if control else self.args,
                        control.runtime if control else self.runtime,
                        [self.slot],
                        self.gs,
                        self.adapter,
                    )
                    self.command_phase = "recording"
                    if training_frame is not None:
                        pre_step, training_state, training_rgb, training_action = (
                            training_frame
                        )
                        if self.slot.steps != pre_step + 1:
                            raise ValueError(
                                "Training observation must precede exactly one control step"
                            )
                        self.paired_sft.append(
                            pre_step,
                            training_state,
                            training_action,
                            training_rgb,
                            "sonic_reference_tracking"
                            if reference_control is not None
                            else "policy",
                        )
                    executed += 1
                    if reference_control is not None:
                        reference_control.observe(self.state())
                    if control is not None:
                        control.observe(self.state())
                    if body_policy is not None:
                        body_policy.observe(self.state())
                        policy_action.update(body_policy.action_record())
                    self.slot.policy = self.policy
                    if self.post_success is not None:
                        root = (
                            self.runtime["robot"]
                            .data.root_pos_w[self.slot.env_id]
                            .detach()
                            .cpu()
                            .tolist()
                        )
                        fallen = not self.np.isfinite(root).all() or float(
                            root[2]
                        ) < float(self.args.fall_height)
                        self.slot.fall = self.slot.fall or fallen
                        self.slot.terminal_reason = self.post_success.update(
                            self.slot.steps,
                            self.slot.terminal_reason,
                            self.slot.fall,
                            self.args.max_control_steps,
                        )
                    if self.placement_validation is not None:
                        reason = self.slot.terminal_reason
                        if reason == "success":
                            self.slot.terminal_reason = None
                        root_height = float(self.runtime["robot"].data.root_pos_w[0, 2])
                        if (
                            not self.np.isfinite(root_height)
                            or root_height < self.args.fall_height
                        ):
                            self.slot.fall = True
                            self.slot.terminal_reason = "fall"
                        self.placement_validation.update(self.state())
                        if self.slot.fall or reason in {"fall", "error"}:
                            self.slot.terminal_reason = (
                                "fall" if self.slot.fall else reason
                            )
                        elif self.placement_validation.report["verified_placement"]:
                            self.slot.terminal_reason = "placement_verified"
                        elif self.slot.steps >= self.args.max_control_steps:
                            self.slot.terminal_reason = "horizon"
                    record = {
                        "control_mode": "sonic_reference_tracking"
                        if reference_control is not None
                        else "decoupled_g1_walk_balance"
                        if body_policy is not None
                        else "tool_full_body"
                        if control
                        else "policy",
                        "state": self.state(),
                        "action_joint_names": self.runtime["action_joint_names"],
                        "executed_joint_targets": self.slot.last_action.detach()
                        .cpu()
                        .tolist(),
                        "kind": "correction"
                        if hands
                        or joints
                        or joint_offsets
                        or self.arm_smoothers
                        or wrist_feedback
                        or reference_control is not None
                        else "policy",
                    }
                    if self.record_analysis:
                        with (self.run_dir / "trajectory.jsonl").open("a") as stream:
                            stream.write(
                                json.dumps(
                                    {
                                        "state": record["state"],
                                        "action": {
                                            **policy_action,
                                            "kind": record["kind"],
                                            "joint_names": record["action_joint_names"],
                                            "joint_targets": record[
                                                "executed_joint_targets"
                                            ],
                                            "hand_overrides": hands,
                                            "joint_overrides": joints,
                                            "joint_offsets": joint_offsets,
                                            "wrist_feedback": wrist_feedback.spec
                                            if wrist_feedback
                                            else None,
                                            "smoothed_arms": []
                                            if control
                                            else list(self.arm_smoothers),
                                            "control_mode": record["control_mode"],
                                        },
                                    },
                                    allow_nan=False,
                                )
                                + "\n"
                            )
                    with (command_dir / "steps.jsonl").open("a") as stream:
                        stream.write(json.dumps(record, allow_nan=False) + "\n")
                    self.command_phase = "preparing"
            finally:
                self.slot.policy = self.policy
                self.args.task_description = original_prompt
                self.slot.chunk = None
                if reference_control is not None:
                    reference_report = reference_control.finish(command_dir)
        self.command_phase = "observing"
        after = (
            self.observe_current()
            if capture
            else {"snapshot_id": None, "images": {}, "state": self.state()}
        )
        result = {
            "before_snapshot": before["snapshot_id"] if before else None,
            "after_snapshot": after["snapshot_id"],
            "executed_steps": executed,
            "state": after["state"],
            "images": after["images"],
            "action_directory": str(command_dir),
            "joint_targets": joints,
            "hand_targets": (
                reference_control.hands
                if reference_control is not None
                else control.hands
                if control
                else hands
            ),
            "held_joint_targets": control.held_targets if control else None,
            "balance": control.goal.report() if control else None,
            "balance_asset_sha256": control.balance.provenance if control else None,
            "vla_queries": self.slot.query_count - start_query_count,
            "controller_reset_pending": self.policy_needs_reset,
            "joint_offsets": joint_offsets,
            "smoothed_arms": [] if control else list(self.arm_smoothers),
            "prompt": prompt or original_prompt,
            "control_mode": (
                "decoupled_g1_walk_balance"
                if body_policy is not None
                else "tool_full_body"
                if control
                else "sonic_with_wrist_feedback"
                if wrist_feedback
                else "sonic_with_joint_residuals"
                if joint_offsets
                else "native_sonic"
            ),
        }
        if reference_control is not None:
            result.update(reference_report)
            result["balance"] = (
                reference_control.goal.report(result["state"])
                if reference_control.root_plan is not None
                else reference_control.goal.report()
            )
        write_json(command_dir / "result.json", result)
        return result

    def _resume_native_controller(self) -> None:
        """Rebase SONIC and smoothing history on the live state after tool control."""
        from evaluation_runtime import env_robot_state

        state = env_robot_state(
            self.runtime["env"], self.slot.env_id, self.runtime["body_joint_sim_ids_t"]
        )
        self.policy.reset(state, frame_idx=self.slot.steps)
        targets = dict(
            zip(
                self.runtime["action_joint_names"],
                self.slot.last_action.detach().cpu().tolist(),
                strict=True,
            )
        )
        for smoother in self.arm_smoothers.values():
            for name in smoother.previous:
                smoother.previous[name] = targets[name]
        self.slot.chunk = None
        self.policy_needs_reset = False

    def end_intervention(self, reason: str) -> dict:
        """End an unsuccessful intervention without advancing physics or policy."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Expected a nonempty intervention stop reason")
        if not self.record_analysis:
            raise ValueError("Expected analysis recording for intervention stop")
        if self.slot.terminal_reason is None:
            self.slot.terminal_reason = "intervention_failed"
        write_json(
            self.run_dir / "intervention-stop.json",
            {
                "reason": reason,
                "steps": self.slot.steps,
                "terminal_reason": self.slot.terminal_reason,
            },
        )
        return self.finalize_recording()

    def finalize_recording(self) -> dict:
        """Close terminal videos before a collector commits the sample to its journal."""
        if not self.record_analysis or self.slot.terminal_reason is None:
            raise ValueError("Expected a terminal analysis-recorded attempt")
        frames = self.slot.video.frames
        if frames != self.slot.steps:
            raise ValueError(
                f"Video/control mismatch: {frames} frames for {self.slot.steps} steps"
            )
        self.slot.video.close()
        write_json(self.run_dir / "end-state.json", self.state())
        result = {
            "video_frames": frames,
            "control_steps": self.slot.steps,
            "finalized": True,
        }
        write_json(self.run_dir / "recording-complete.json", result)
        if self.paired_sft is not None:
            result["paired_sft"] = self.paired_sft.finalize(
                self.state()["native_success"], self.state()
            )
            write_json(self.run_dir / "paired-sft-result.json", result["paired_sft"])
        return result

    def collect_policy(self, chunks: int = 10) -> dict:
        """Advance a recording-only native policy batch without snapshot rendering."""
        if not self.record_analysis or type(chunks) is not int or not 1 <= chunks <= 10:
            raise ValueError("Expected recording mode and 1..10 chunks")
        return self._advance(chunks * self.args.chunk_horizon, capture=False)

    def continue_after_success(self) -> dict:
        """Run up to 200 native-policy steps once, preserving the first success."""
        from robots.g1_sim.post_success import PostSuccess

        if self.post_success is not None:
            raise ValueError(
                "Post-success continuation already consumed; inspect its report"
            )
        if (
            self.slot.terminal_reason != "success"
            or self.placement_validation is not None
        ):
            raise ValueError(
                "Expected native success without placement-validation mode"
            )
        if not self.record_analysis or self.slot.video is None:
            raise ValueError("Expected an open analysis recording")
        self.post_success = PostSuccess(self.slot.steps)
        before = self.slot.steps
        queries = self.slot.query_count
        actions = []
        self.slot.terminal_reason = self.post_success.update(
            before, "success", self.slot.fall, self.args.max_control_steps
        )
        try:
            while self.slot.active:
                remaining = 200 - self.post_success.executed_steps
                part = self._advance(min(160, remaining))
                actions.append(part["action_directory"])
                if part["executed_steps"] == 0:
                    raise RuntimeError("Post-success continuation did not advance")
        except Exception:
            self.post_success.executed_steps = self.slot.steps - before
            self.post_success.stop_reason = "error"
            raise
        result = self.observe_current()
        result.update(
            executed_steps=self.slot.steps - before,
            vla_queries=self.slot.query_count - queries,
            control_mode="native_sonic",
            post_success=self.post_success.report(),
            action_directories=actions,
        )
        write_json(self.run_dir / "post-success.json", result)
        return result

    def groot_act(self, chunks: int = 1, prompt: str | None = None) -> dict:
        """Execute 1..4 native GR00T chunks, then pause physics."""
        if type(chunks) is not int or not 1 <= chunks <= 4:
            raise ValueError("Expected 1..4 chunks")
        return self._advance(chunks * self.args.chunk_horizon, prompt=prompt)

    def set_gripper(self, arm: str, value: float, steps: int = 10) -> dict:
        """Change hand opening; reference mode retains the body reference."""
        if type(steps) is not int or not 1 <= steps <= 160:
            raise ValueError("Expected 1..160 control steps")
        if (
            arm not in {"left", "right", "both"}
            or not self.np.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError("Expected left/right/both and finite opening in [0,1]")
        hands = {side: value for side in ("left", "right") if arm in {side, "both"}}
        if self.controller_mode == "reference":
            from robots.g1_sim.reference_control import hold_reference

            control = hold_reference(self, steps)
            control.hands.update(hands)
            return self._advance(steps, reference_control=control)
        return self._advance(steps, hands=hands)

    def execute_upper_body(self, joint_targets: dict, steps: int = 25) -> dict:
        """Track arm/waist references through SONIC, or the explicit legacy controller."""
        if type(steps) is not int or not 1 <= steps <= 160:
            raise ValueError("Expected 1..160 control steps")
        current = self.state()["joint_positions"]
        allowed = {
            name
            for name in self.runtime["body_joint_names"]
            if any(part in name for part in ("waist", "shoulder", "elbow", "wrist"))
        }
        if not joint_targets or set(joint_targets) - allowed:
            raise ValueError("Expected named waist or arm joints only")
        commanded = dict(
            zip(
                self.runtime["action_joint_names"],
                self.slot.last_action.detach().cpu().tolist(),
                strict=True,
            )
        )
        for name, value in joint_targets.items():
            lower, upper = self.runtime["joint_limits"][name]
            if not self.np.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"Target outside joint limits: {name}")
            if (
                abs(value - current[name])
                if self.controller_mode == "reference"
                else max(abs(value - current[name]), abs(value - commanded[name]))
            ) > min(0.35, 0.02 * max(1, int(steps * 0.8)) / 1.5):
                raise ValueError(
                    f"Correction exceeds 0.35 radians or 0.02 radians per step: {name}"
                )
        if self.controller_mode == "reference":
            from robots.g1_sim.reference_control import upper_reference

            control = upper_reference(self, joint_targets, steps)
            result = self._advance(steps, reference_control=control)
            result["joint_targets"] = joint_targets
        else:
            result = self._advance(steps, joints=joint_targets)
        result["joint_tracking_errors_rad"] = {
            name: result["state"]["joint_positions"][name] - target
            for name, target in joint_targets.items()
        }
        result["target_reached"] = not result["balance"]["stop_reason"] and all(
            abs(error) <= 0.03 for error in result["joint_tracking_errors_rad"].values()
        )
        result["tracking_tolerance_rad"] = 0.03
        write_json(Path(result["action_directory"]) / "result.json", result)
        return result

    def begin_placement_validation(self) -> dict:
        """Continue past native success and require two seconds of released placement."""
        from robots.g1_sim.placement import PlacementValidation, read_asset_bounds

        if not self.record_analysis:
            raise ValueError("Placement validation requires Task1 analysis recording")
        if self.slot.terminal_reason not in {None, "success"}:
            raise ValueError("Expected an active attempt or native success")
        if self.placement_validation is None:
            geometry = {
                name: read_asset_bounds(
                    getattr(self.runtime["env"].cfg.scene, name).spawn.usd_path
                )
                for name in ("object", "placement")
            }
            write_json(self.run_dir / "placement-validation-config.json", geometry)
            self.placement_validation = PlacementValidation(
                self.args.control_hz, geometry
            )
            self.placement_validation.update(self.state())
        if self.slot.terminal_reason == "success":
            self.slot.terminal_reason = None
        return self.observe_current()

    def servo_wrist(
        self, arm: str, xyz: list[float], steps: int = 120, hand: float = 0
    ) -> dict:
        """Track a small world wrist path using measured feedback and fixed opening."""
        from robots.g1_sim.placement import WristFeedback

        if arm not in {"left", "right"}:
            raise ValueError("Expected left or right arm")
        goal = self.np.asarray(xyz, dtype=float)
        if goal.shape != (3,) or not self.np.isfinite(goal).all():
            raise ValueError("Expected three finite world coordinates")
        if type(steps) is not int or not 40 <= steps <= 160:
            raise ValueError("Expected 40..160 control steps")
        if not self.np.isfinite(hand) or not 0 <= hand <= 1:
            raise ValueError("Expected hand opening in [0,1]")
        before = self.state()
        if (
            self.np.linalg.norm(goal - self.np.array(before["wrist_poses"][arm][:3]))
            > 0.15
        ):
            raise ValueError("Expected a wrist displacement of at most 0.15 meters")
        if arm in self.arm_smoothers:
            raise ValueError("Reset before combining feedback with arm smoothing")
        alignment = self.forward_kinematics()["links"][arm + "_wrist_yaw_link"]
        if (
            alignment["position_error_m"] > 0.005
            or alignment["rotation_error_rad"] > 0.03
        ):
            raise ValueError("URDF does not match live Isaac poses")
        feedback = WristFeedback(self, arm, goal.tolist(), steps)
        result = self._advance(steps, hands={arm: hand}, wrist_feedback=feedback)
        error = float(
            self.np.linalg.norm(
                goal - self.np.array(result["state"]["wrist_poses"][arm][:3])
            )
        )
        result.update(
            requested_xyz=goal.tolist(),
            achieved_position_error_m=error,
            target_reached=error <= 0.015,
            tracking_tolerance_m=0.015,
        )
        write_json(Path(result["action_directory"]) / "result.json", result)
        return result

    def servo_wrist_path(
        self,
        arm: str,
        waypoints: list[list[float]],
        steps: int = 320,
        hand: float = 0,
    ) -> dict:
        """Follow up to four continuous world waypoints without intermediate dwells."""
        from robots.g1_sim.placement import WristFeedback

        if (
            arm not in {"left", "right"}
            or type(steps) is not int
            or not 80 <= steps <= 480
        ):
            raise ValueError("Expected left/right and 80..480 steps")
        if not self.slot.active:
            raise ValueError("Reset a terminal attempt before wrist motion")
        points = self.np.asarray(waypoints, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not 1 <= len(points) <= 4
            or not self.np.isfinite(points).all()
        ):
            raise ValueError("Expected 1..4 finite world xyz waypoints")
        if not self.np.isfinite(hand) or not 0 <= hand <= 1:
            raise ValueError("Expected hand opening in [0,1]")
        current = self.state()["wrist_poses"][arm][:3]
        lengths = self.np.linalg.norm(
            self.np.diff(self.np.vstack((current, points)), axis=0), axis=1
        )
        if (
            self.np.any(lengths < 1e-5)
            or self.np.any(lengths > 0.15)
            or lengths.sum() > 0.45
        ):
            raise ValueError(
                "Expected nonzero segments up to 0.15 m and total length up to 0.45 m"
            )
        if arm in self.arm_smoothers:
            raise ValueError("Reset before combining feedback with arm smoothing")
        alignment = self.forward_kinematics()["links"][arm + "_wrist_yaw_link"]
        if (
            alignment["position_error_m"] > 0.005
            or alignment["rotation_error_rad"] > 0.03
        ):
            raise ValueError("URDF does not match live Isaac poses")
        start = self.slot.steps
        feedback = WristFeedback(self, arm, points[-1].tolist(), steps)
        feedback.set_waypoints(points.tolist())
        executed = 0
        while executed < steps and self.slot.active:
            result = self._advance(
                min(160, steps - executed), hands={arm: hand}, wrist_feedback=feedback
            )
            executed += result["executed_steps"]
            feedback.index_offset = executed
        error = float(
            self.np.linalg.norm(
                points[-1] - self.np.array(result["state"]["wrist_poses"][arm][:3])
            )
        )
        result.update(
            executed_steps=executed,
            waypoints=points.tolist(),
            achieved_position_error_m=error,
            target_reached=error <= 0.015,
        )
        write_json(self.run_dir / f"wrist-path-{start:06d}.json", result)
        return result

    def lift_wrist(
        self, arm: str, height_m: float = 0.05, steps: int = 128, smooth: bool = False
    ) -> dict:
        """Bias native arm targets upward; measured motion may differ from requested lift."""
        if (
            arm not in {"left", "right"}
            or not self.np.isfinite(height_m)
            or not 0 < height_m <= 0.10
        ):
            raise ValueError("Expected left/right and lift height in (0, 0.10] meters")
        if type(steps) is not int or not 32 <= steps <= 160:
            raise ValueError("Expected 32..160 control steps")
        if type(smooth) is not bool:
            raise ValueError("Expected smooth to be a boolean")
        before = self.state()
        wrist = before["wrist_poses"][arm]
        xyz = list(wrist[:3])
        xyz[2] += height_m
        solution = self.solve_ik({arm: {"xyz": xyz, "quat_wxyz": wrist[3:7]}})
        if not solution["converged"]:
            return {"ik": solution, "executed": False}
        offsets = {
            name: value - before["joint_positions"][name]
            for name, value in solution["joint_targets"].items()
        }
        if any(abs(value) > 0.35 for value in offsets.values()):
            raise ValueError(
                "Lift IK offset exceeds 0.35 radians; request a smaller height"
            )
        if smooth and arm not in self.arm_smoothers:
            last_targets = dict(
                zip(
                    self.runtime["action_joint_names"],
                    self.slot.last_action.detach().cpu().tolist(),
                    strict=True,
                )
            )
            self.arm_smoothers[arm] = ArmTargetSmoother(
                self.runtime["body_joint_names"],
                {name: last_targets[name] for name in offsets},
            )
        result = self._advance(steps, joint_offsets=offsets)
        result.update(
            {
                "executed": result["executed_steps"] > 0,
                "ik": solution,
                "requested_height_m": height_m,
                "measured_wrist_rise_m": result["state"]["wrist_poses"][arm][2]
                - wrist[2],
                "measured_object_rise_m": result["state"]["rigid_states"]["object"][2]
                - before["rigid_states"]["object"][2],
                "semantics": "IK-derived joint residual over native SONIC; 32-step ramp then hold until command ends; native hand commands retained; enabled arm smoothing persists until reset",
            }
        )
        write_json(Path(result["action_directory"]) / "result.json", result)
        return result

    def rotate_waist(
        self,
        yaw_deg: float = 0,
        roll_deg: float = 0,
        pitch_deg: float = 0,
        steps: int = 25,
    ) -> dict:
        """Apply relative waist joint angles; this is not a world heading command."""
        current = self.state()["joint_positions"]
        targets = {
            f"waist_{axis}_joint": current[f"waist_{axis}_joint"]
            + float(self.np.deg2rad(value))
            for axis, value in (
                ("yaw", yaw_deg),
                ("roll", roll_deg),
                ("pitch", pitch_deg),
            )
        }
        return self.execute_upper_body(targets, steps)

    def move_root(
        self,
        offset_xy: list[float],
        yaw_deg: float = 0,
        frame: str = "body",
        upper_body: str = "hold",
        max_steps: int = 400,
        max_speed: float = 0.15,
    ) -> dict:
        """Walk with root feedback, preserving hands and reporting actual arrival."""
        if self.controller_mode == "reference":
            from robots.g1_sim.reference_root import move_root_reference

            return move_root_reference(
                self, offset_xy, yaw_deg, frame, upper_body, max_steps, max_speed
            )
        from robots.g1_sim.root_motion import move_root

        return move_root(
            self, offset_xy, yaw_deg, frame, upper_body, max_steps, max_speed
        )

    def move_eef_to(
        self,
        arm: str,
        xyz: list[float],
        quat_wxyz: list[float] | None = None,
        steps: int = 120,
        compensate_tracking: bool = False,
        reference_seed_path: str = "",
    ) -> dict:
        """Move one wrist for the requested steps and learn its measured response."""
        from robots.g1_sim.eef_experience import validate_goal
        from robots.g1_sim.pink_motion import PinkFeedback, PinkProcess

        if arm in self.arm_smoothers:
            raise ValueError("Reset before combining Pink motion with arm smoothing")
        before = self.state()
        quat_wxyz = validate_goal(before, arm, xyz, quat_wxyz, steps)
        continuation = self.reference_continuation
        continuous = (
            not reference_seed_path
            and continuation is not None
            and continuation.step == before["steps"]
            and continuation.run_directory == self.run_dir
        )
        if compensate_tracking and self.controller_mode != "reference":
            raise ValueError("Tracking compensation requires reference control")
        if reference_seed_path and self.controller_mode != "reference":
            raise ValueError("Reference seed replay requires reference control")
        control = None
        reference_context = None
        if self.controller_mode == "reference":
            from robots.g1_sim.reference_control import ReferenceController

            control = ReferenceController(self, steps, seed_path=reference_seed_path)
            reference_context = control.prediction_context()
        prediction = self.eef_experience.plan(
            before,
            arm,
            xyz,
            quat_wxyz,
            steps,
            continuous,
            compensate_tracking,
            reference_context=reference_context,
        )
        xyz = prediction["command_xyz"]
        quat_wxyz = prediction["command_quat_wxyz"]
        if self.controller_mode == "reference":
            with PinkProcess(
                self.urdf,
                arm,
                before,
                xyz,
                quat_wxyz,
                steps,
                1 / self.args.control_hz,
                reference_only=True,
            ) as motion:
                plan = motion.plan_reference(before)
                for name in self.runtime["body_joint_names"]:
                    if "waist" in name:
                        plan["joint_positions"][name] = [
                            before["joint_positions"][name]
                        ] * (steps + 1)
                control.set_joints(plan["joint_positions"])
                result = self._advance(steps, reference_control=control)
                result.update(motion.report(result["state"]))
            result["executed"] = result["executed_steps"] > 0
            result["control_mode"] = "sonic_reference_tracking"
            result["reference_ik"] = plan["reference_ik"]
            result["eef_response"] = self.eef_experience.record(
                before, arm, prediction, result
            )
            write_json(Path(result["action_directory"]) / "result.json", result)
            return result
        joint_commands = None
        if self.slot.last_action is not None:
            joint_commands = dict(
                zip(
                    self.runtime["action_joint_names"],
                    self.slot.last_action.detach().cpu().tolist(),
                    strict=True,
                )
            )
        with PinkProcess(
            self.urdf,
            arm,
            before,
            xyz,
            quat_wxyz,
            steps,
            1 / self.args.control_hz,
            joint_commands=joint_commands,
        ) as motion:
            result = self._advance(
                steps,
                hands=before["hand_commands"],
                wrist_feedback=PinkFeedback(self, motion),
            )
            result.update(motion.report(result["state"]))
        result["executed"] = result["executed_steps"] > 0
        result["control_mode"] = "sonic_with_pink_arm_reference"
        result["eef_response"] = self.eef_experience.record(
            before, arm, prediction, result
        )
        write_json(Path(result["action_directory"]) / "result.json", result)
        return result

    def reach_eef(
        self,
        arm: str,
        xyz: list[float],
        quat_wxyz: list[float] | None = None,
        max_steps: int = 320,
        position_tolerance_m: float = 0.008,
        rotation_tolerance_deg: float = 5,
        max_compensation_m: float = 0.025,
    ) -> dict:
        """Adapt reference commands toward a fixed measured world wrist target."""
        from robots.g1_sim.reach_control import reach_eef

        return reach_eef(
            self,
            arm,
            xyz,
            quat_wxyz,
            max_steps,
            position_tolerance_m,
            rotation_tolerance_deg,
            max_compensation_m,
        )

    def reach_root(
        self,
        offset_xy: list[float],
        yaw_deg: float = 0,
        frame: str = "body",
        max_steps: int = 600,
        position_tolerance_m: float = 0.02,
        max_compensation_m: float = 0.04,
    ) -> dict:
        """Adapt planar root commands using measured residuals."""
        from robots.g1_sim.reach_control import reach_root

        return reach_root(
            self,
            offset_xy,
            yaw_deg,
            frame,
            max_steps,
            position_tolerance_m,
            max_compensation_m,
        )

    def move_to(
        self,
        arm: str,
        xyz: list[float],
        quat_wxyz: list[float] | None = None,
        steps: int = 25,
    ) -> dict:
        """Solve and execute a small wrist displacement with measured IK residuals."""
        target = {"xyz": xyz}
        if quat_wxyz is not None:
            target["quat_wxyz"] = quat_wxyz
        solution = self.solve_ik({arm: target})
        if not solution["converged"]:
            return {"ik": solution, "executed": False}
        result = self.execute_upper_body(solution["joint_targets"], steps)
        result["ik"] = solution
        result["achieved_fk"] = self.forward_kinematics()
        achieved = result["achieved_fk"]["links"][arm + "_wrist_yaw_link"][
            "native_pose"
        ]
        result["executed"] = result["executed_steps"] > 0
        from robots.g1_sim.kinematics import assess_tracking

        result.update(assess_tracking(target, achieved))
        return result

    def rotate_wrist(self, arm: str, delta_yaw_deg: float, steps: int = 25) -> dict:
        """Rotate a wrist about world Z while targeting its current world position."""
        from scipy.spatial.transform import Rotation

        from robots.g1_sim.kinematics import pose, transform

        if (
            arm not in {"left", "right"}
            or not self.np.isfinite(delta_yaw_deg)
            or abs(delta_yaw_deg) > 15
        ):
            raise ValueError(
                "Expected left/right and a finite wrist rotation within 15 degrees"
            )
        current = self.forward_kinematics()["links"][arm + "_wrist_yaw_link"][
            "native_pose"
        ]
        matrix = transform(current["xyz"], current["quat_wxyz"])
        matrix[:3, :3] = (
            Rotation.from_euler("z", delta_yaw_deg, degrees=True).as_matrix()
            @ matrix[:3, :3]
        )
        target = pose(matrix)
        return self.move_to(arm, target["xyz"], target["quat_wxyz"], steps)

    def close(self) -> None:
        """Persist final state and release owned runtime resources."""
        if self.closed:
            return
        self.closed = True
        if self.paired_sft is not None:
            if (
                self.slot.terminal_reason is not None
                and self.state()["native_success"] is True
            ):
                self.finalize_recording()
            else:
                self.paired_sft.discard()
        if self.slot is not None:
            write_json(self.run_dir / "end-state.json", self.state())
            if self.slot.video is not None:
                self.slot.video.close()
        self.client.close()
        if self.gs is not None and hasattr(self.gs, "close"):
            self.gs.close()
        self.runtime["env"].close()


def main() -> None:
    """Validate native launch inputs, then serve commands on the simulator thread."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--row", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--owner-pid", type=int, required=True)
    parser.add_argument("--record-analysis", action="store_true")
    parser.add_argument("--paired-sft-dir", default="")
    parser.add_argument("--sft-template", default="")
    parser.add_argument("--walk-assets", default="")
    parser.add_argument("--eef-experience-path", default="")
    parser.add_argument(
        "--eef-experience-mode", choices=("online", "frozen", "off"), default="online"
    )
    parser.add_argument(
        "--controller-mode", choices=("reference", "legacy"), default="reference"
    )
    options = parser.parse_args()
    if options.record_analysis and options.task != "task1":
        raise ValueError("Analysis recording requires Task1")
    sys.path.insert(0, str(options.root / "src"))
    from zerohlm_bench.launch import build_client

    launch = build_client(
        options.root,
        argparse.Namespace(
            task=options.task,
            output=options.output / "native",
            host="127.0.0.1",
            port=options.port,
            python=sys.executable,
            row_start=options.row,
            row_count=1,
            device=options.device,
        ),
    )
    os.environ.update(launch.env)
    os.chdir(launch.cwd)
    for path in launch.env["PYTHONPATH"].split(os.pathsep):
        sys.path.insert(0, path)
    sys.path.insert(0, str(Path(launch.command[2]).parent))
    sys.argv = launch.command[2:]
    module = importlib.import_module(Path(launch.command[2]).stem)
    adapter = module.make_task_adapter()
    args = adapter.with_defaults(adapter.parse_args(adapter))
    adapter.validate_required_assets(args)
    from isaaclab.app import AppLauncher

    app = AppLauncher(args, multi_gpu=False).app
    session = None
    options.output.mkdir(parents=True, exist_ok=True)
    write_json(
        options.output / "launch.json",
        {**launch.provenance, "protocol": "interactive_intervention"},
    )
    try:
        session = InteractiveSession(
            args,
            adapter,
            options.output,
            options.row,
            options.budget,
            options.urdf,
            options.record_analysis,
            options.walk_assets,
            options.controller_mode,
            options.paired_sft_dir,
            options.sft_template,
            options.eef_experience_path,
            options.eef_experience_mode,
        )
        write_json(options.output / "ready.json", session.state())
        methods = {
            name: getattr(session, name)
            for name in (
                "get_robot_info",
                "get_scene_state",
                "plan_grasp_approach",
                "plan_held_object_motion",
                "observe_current",
                "view_env_state",
                "reset",
                "prepare_restore",
                "advance_restore",
                "groot_act",
                "continue_after_success",
                "collect_policy",
                "finalize_recording",
                "end_intervention",
                "set_gripper",
                "forward_kinematics",
                "solve_ik",
                "execute_upper_body",
                "lift_wrist",
                "begin_placement_validation",
                "servo_wrist",
                "servo_wrist_path",
                "rotate_waist",
                "move_to",
                "move_eef_to",
                "move_root",
                "reach_eef",
                "reach_root",
                "rotate_wrist",
                "sample_world_xyz",
                "query_world_map",
            )
        }
        request_path = options.output / "channel/request.json"
        while (
            parent_alive(options.owner_pid) and not (options.output / "stop").exists()
        ):
            if not request_path.exists():
                time.sleep(0.05)
                continue
            request = json.loads(request_path.read_text())
            request_path.unlink()
            from robots.g1_sim.command_errors import execute_command

            response = {"result": execute_command(session, methods, request)}
            with (options.output / "commands.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            **request,
                            "response": request["id"] + ".response.json",
                            "steps_after": session.slot.steps,
                        }
                    )
                    + "\n"
                )
            write_json(options.output / "live-state.json", session.state())
            write_json(
                options.output / "channel" / (request["id"] + ".response.json"),
                response,
            )
    finally:
        if session is not None:
            session.close()
        app.close()


if __name__ == "__main__":
    main()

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

"""Planner tools for bounded Zero-HLM episodes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from robots.g1_sim.action_admission import PHYSICS_COMMANDS
from rpent.dashboard.events import DashboardEventSink
from rpent.memory import MemoryManager
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, iter_tools, tool
from rpent.utils.rpc import RpcClient


class G1SimToolkit(Toolkit):
    """Expose episode operations through the same toolkit for every planner."""

    def __init__(
        self,
        *,
        rpc: RpcClient,
        output_dir: Path,
        dashboard_events: DashboardEventSink,
        memory: MemoryManager,
        interactive: bool = False,
        task: str = "task1",
    ) -> None:
        self.rpc = rpc
        self.interactive = interactive
        self.analysis_output = output_dir / "analysis"
        self.task = task
        self.repair_skill_inbox: Path | None = None
        self.repair_skill_lookup: dict | None = None
        super().__init__(
            dashboard_events=dashboard_events,
            state=EnvState(output_dir),
            memory=memory,
        )

    def _register_common_tools(self) -> None:
        super()._register_common_tools()
        batch_tools = {
            "start_rollout",
            "get_rollout_status",
            "stop_rollout",
            "observe",
            "finish",
        }
        analysis_tools = {
            "inspect_episode",
            "segment_task1",
            "find_reference_segments",
            "compare_segments",
            "compare_grasp_dynamics",
            "diagnose_episode",
            "attribute_task1_failure",
            "plan_task1_repair",
            "get_task1_repair_skill",
            "find_task1_repair_skills",
            "get_task1_behavior_skills",
            "measure_task1_repair_state",
            "measure_task1_motion_window",
            "review_task1_repair_sequence",
            "review_intervention_attempt",
            "find_intervention_experience",
            "judge_critical_regions",
            "export_critical_review",
        }
        if self.task == "task1":
            batch_tools.update(analysis_tools)
        batch_tools.add("get_tool_contract")
        for declaration in iter_tools(self):
            if self.task != "task1" and declaration.name in analysis_tools | {
                "restore_to_frame",
                "begin_placement_validation",
                "servo_wrist",
                "servo_wrist_path",
                "plan_grasp_approach",
            }:
                continue
            if not self.interactive and declaration.name not in batch_tools:
                continue
            self.add_tool(declaration, replace=declaration.name == "finish")

    @tool()
    def start_rollout(self, row: int) -> ToolResult:
        """Start one episode from a zero-based manifest row with the fixed policy."""
        receipt = self._action_admission("start_rollout")
        if receipt is not None and not receipt["passed"]:
            return ToolResult(data=receipt)
        return ToolResult(data=self.rpc.call("start", kwargs={"row": row}))

    @tool(readonly=True)
    def get_rollout_status(self, wait_s: float = 0) -> ToolResult:
        """Read job status; wait_s can wait up to 30 seconds for completion."""
        return ToolResult(
            data=self.rpc.call("status", kwargs={"wait_s": wait_s}, timeout_s=40)
        )

    @tool()
    def stop_rollout(self) -> ToolResult:
        """Stop owned simulation and policy processes, preserving saved artifacts."""
        return ToolResult(data=self.rpc.call("stop", timeout_s=30))

    @tool(readonly=True)
    def observe(self, view: Literal["first", "final"] = "final") -> ToolResult:
        """Inspect a saved episode frame; unavailable until the evaluator saves it."""
        data = self.rpc.call("observation", kwargs={"view": view})
        return ToolResult(
            data=data,
            images=[Path(data["path"]).read_bytes()] if data["available"] else [],
        )

    def _action_admission(self, method: str) -> dict | None:
        """Check model-directed physics commands before their RPC boundary."""
        if (
            os.environ.get("RPENT_REQUIRE_ACTION_REQUEST_AUDIT") == "1"
            and method in PHYSICS_COMMANDS
        ):
            from robots.g1_sim.action_admission import admit_action

            configured_trace = os.environ.get("CODEX_ROLLOUT_TRACE_ROOT")
            trace_root = (
                self.state.trajectory_dir / "codex"
                if self.state.get_task() is not None
                else Path(configured_trace)
                if configured_trace
                else None
            )
            receipt = admit_action(
                self.analysis_output / "pre-action-audit", trace_root, method
            )
            return receipt
        return None

    def _command(self, method: str, **kwargs: Any) -> ToolResult:
        receipt = self._action_admission(method)
        if receipt is not None and not receipt["passed"]:
            return ToolResult(data=receipt)
        data = self.rpc.call(
            "command",
            kwargs={"method": method, "kwargs": kwargs},
            timeout_s=910
            if method
            in {"move_root", "reach_root", "reach_eef", "continue_after_success"}
            else 190,
        )
        images = [Path(path).read_bytes() for path in data.get("images", {}).values()]
        return ToolResult(data=data, images=images)

    @tool(readonly=True)
    def get_robot_info(self) -> ToolResult:
        """Read real joint names, limits, action rate, frames, and capability limits."""
        return self._command("get_robot_info")

    @tool(readonly=True)
    def get_scene_state(
        self,
        name_filter: str = "table",
        max_results: Annotated[int, Field(ge=1, le=100)] = 20,
        prim_path: str = "",
    ) -> ToolResult:
        """Read same-frame physics poses and identified local geometry bounds.

        prim_path selects an exact USD root and its boundable descendants; otherwise
        name_filter selects all matching names. Inspect ambiguous_name and truncated.
        max_results must be 1..100; narrow the filter or prim_path if truncated.
        Dynamic bounds require an exact physics body mapping. Geometry includes full
        local transforms and scale, but contact and whole swept clearance stay unknown.
        The query does not step physics. World units are meters, quaternions wxyz.
        """
        return self._command(
            "get_scene_state",
            name_filter=name_filter,
            max_results=max_results,
            prim_path=prim_path,
        )

    @tool(readonly=True)
    def plan_held_object_motion(
        self,
        arm: Literal["left", "right"],
        object_goal: list[float],
        quat_wxyz: list[float],
    ) -> ToolResult:
        """Compute wrist goal = object goal - desired rotation * measured local offset.

        Uses live world XYZ meters and wxyz wrist orientation, without motion.
        Retention and obstacle clearance need separate evidence. Recompute after
        every segment; pass the desired goal to reach_eef without an outer bias.
        """
        return self._command(
            "plan_held_object_motion",
            arm=arm,
            object_goal=object_goal,
            quat_wxyz=quat_wxyz,
        )

    @tool(readonly=True)
    def plan_grasp_approach(
        self,
        arm: Literal["left", "right"],
        object_grasp_offset: list[float],
        grasp_offset_in_wrist: list[float],
        quat_wxyz: list[float],
        transit_z: float | None = None,
        clearance_m: float = 0.08,
        steps: int = 120,
    ) -> ToolResult:
        """Compute conditional vertical, horizontal, orientation and descent steps.

        object_grasp_offset is in the object's local frame; grasp_offset_in_wrist
        is the calibrated grasp point in wrist coordinates. Both use meters.
        quat_wxyz is the desired world wrist orientation. Optional transit_z can
        lower a high hand first; inspect table geometry and whole-hand clearance.
        Outputs bounded move_eef_to candidates with individual IK results. This
        tool does not execute, close the hand, or certify collision-free grasping.
        """
        return self._command(
            "plan_grasp_approach",
            arm=arm,
            object_grasp_offset=object_grasp_offset,
            grasp_offset_in_wrist=grasp_offset_in_wrist,
            quat_wxyz=quat_wxyz,
            transit_z=transit_z,
            clearance_m=clearance_m,
            steps=steps,
        )

    @tool()
    def observe_current(self) -> ToolResult:
        """Capture current ego and third-person RGB plus physical state without stepping."""
        return self._command("observe_current")

    @tool(readonly=True)
    def view_env_state(self, snapshot_id: int = -1) -> ToolResult:
        """Inspect an immutable session observation; -1 selects the latest snapshot."""
        return self._command("view_env_state", snapshot_id=snapshot_id)

    @tool()
    def groot_act(self, chunks: int = 1, prompt: str | None = None) -> ToolResult:
        """Execute 1..4 GR00T chunks, then pause. Optional prompt reaches the policy."""
        return self._command("groot_act", chunks=chunks, prompt=prompt)

    @tool()
    def continue_after_success(self) -> ToolResult:
        """Run 200 additional native VLA control steps once after task success.

        Keep native_success latched true and record the first success frame.
        Inspect post_success for actual steps, completion and any fall/error or
        horizon stop. Finalize the video after this call, never before it.
        """
        return self._command("continue_after_success")

    @tool()
    def reset(self, row: int) -> ToolResult:
        """Reset the persistent simulator and policy to a manifest initial row."""
        return self._command("reset", row=row)

    @tool()
    def restore_to_frame(self, source: str, frame: int) -> ToolResult:
        """Restore a finalized Task1 recording to a pre-failure frame, then pause.

        Requires analysis recording and one available reset episode. Restores the
        original manifest scene, replays tokens, aligns recorded physical state,
        and rebuilds SONIC history. Read physical_state_matches, comparison, and
        controller before applying any correction. Exact hidden physics and
        the source GR00T random state are not guaranteed. Does not advance beyond
        the requested frame unless replay terminates earlier, which is reported.
        """
        result = self._command("prepare_restore", source=source, frame=frame)
        if result.is_error:
            return result
        while True:
            result = self._command("advance_restore", steps=160)
            if result.is_error or result.data["done"]:
                return result

    @tool()
    def set_gripper(
        self, arm: Literal["left", "right", "both"], value: float, steps: int = 10
    ) -> ToolResult:
        """Set hand opening 0..1; right hand is binary.

        Reference mode holds the body reference through SONIC while fingers move.
        Legacy mode continues the native full-body policy. Inspect measured wrist
        motion after closing; a held reference does not prove a retained grasp.
        """
        return self._command("set_gripper", arm=arm, value=value, steps=steps)

    @tool()
    def release(
        self, arm: Literal["left", "right", "both"], steps: int = 10
    ) -> ToolResult:
        """Open selected hands; use the same body control as set_gripper."""
        return self._command("set_gripper", arm=arm, value=1.0, steps=steps)

    @tool(readonly=True)
    def forward_kinematics(
        self, joint_positions: dict[str, float] | None = None
    ) -> ToolResult:
        """Compute world wrist/torso poses; current angles include native alignment errors."""
        return self._command("forward_kinematics", joint_positions=joint_positions)

    @tool(readonly=True)
    def solve_ik(self, targets: dict[str, Any]) -> ToolResult:
        """Solve left/right wrist world xyz and optional quat_wxyz. Does not execute.

        Example targets: {"left": {"xyz": [0.5, 0.1, 1.0]}}.
        Arms have joint limits; waist/base are fixed. No collision or balance check.
        """
        return self._command("solve_ik", targets=targets)

    @tool()
    def execute_upper_body(
        self, joint_targets: dict[str, float], steps: int = 25
    ) -> ToolResult:
        """Execute arm/waist targets in radians, at most 0.35 rad from current joints.

        Reference mode carries forward the previous tool reference, or queries VLA
        on entry, then edits and re-encodes the trajectory for SONIC to track.
        Both hand openings remain unchanged. No motor targets or gains are
        overridden after SONIC. Inspect measured tracking and balance.stop_reason.
        Excessive root tilt or drift stops early. Legacy mode requires
        --sim-walk-assets and uses a separate leg-balance controller.
        """
        return self._command(
            "execute_upper_body", joint_targets=joint_targets, steps=steps
        )

    @tool()
    def begin_placement_validation(self) -> ToolResult:
        """Continue Task1 past native success until release, hand clearance and 2 s settling.

        Call before correction, or after native success while recording is open.
        Reset clears this mode. Fall and horizon still stop the episode.
        Inspect placement_validation separately from native_success.
        """
        return self._command("begin_placement_validation")

    @tool()
    def servo_wrist(
        self,
        arm: Literal["left", "right"],
        xyz: list[float],
        steps: int = 120,
        hand: float = 0,
    ) -> ToolResult:
        """Track a world wrist path up to 0.15 m for 40..160 steps with fixed hand opening.

        Uses measured feedback, a soft orientation target, posture regularization,
        and native SONIC lower-body control. Pauses on IK failure or tilt above 12 degrees.
        hand=0 closes; hand=1 opens. Check measured tracking and object state.
        Experimental: no collision or balance guarantee; incompatible with smooth lift.
        """
        return self._command("servo_wrist", arm=arm, xyz=xyz, steps=steps, hand=hand)

    @tool()
    def servo_wrist_path(
        self,
        arm: Literal["left", "right"],
        waypoints: list[list[float]],
        steps: int = 320,
        hand: float = 0,
    ) -> ToolResult:
        """Follow 1..4 world wrist waypoints continuously for 80..480 steps.

        Each segment is at most 0.15 m; total path is at most 0.45 m.
        Holds hand opening, constrains IK targets, and retains native SONIC legs.
        Actual joints may overshoot; no collision or balance guarantee.
        Inspect placement and tracking; motion pauses if body tilt exceeds 12 degrees.
        """
        return self._command(
            "servo_wrist_path", arm=arm, waypoints=waypoints, steps=steps, hand=hand
        )

    @tool()
    def lift_wrist(
        self,
        arm: Literal["left", "right"],
        height_m: float = 0.05,
        steps: int = 128,
        smooth: bool = False,
    ) -> ToolResult:
        """Add an upward IK joint bias to SONIC for 32..160 steps, up to 0.10 m.

        Ramps over 32 steps, then holds until this call ends. Native hand commands
        continue. This is an experimental trajectory bias, not world-pose tracking.
        smooth=True enables arm target smoothing (alpha=0.25, max 0.04 rad/step)
        across subsequent commands until reset, including the return to native policy.
        Inspect measured wrist/object rise, fall, and native task success afterwards.
        """
        return self._command(
            "lift_wrist", arm=arm, height_m=height_m, steps=steps, smooth=smooth
        )

    @tool()
    def rotate_waist(
        self,
        yaw_deg: float = 0,
        roll_deg: float = 0,
        pitch_deg: float = 0,
        steps: int = 25,
    ) -> ToolResult:
        """Attempt relative waist joint angles in degrees; check tracking errors and target_reached."""
        return self._command(
            "rotate_waist",
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            pitch_deg=pitch_deg,
            steps=steps,
        )

    @tool()
    def move_root(
        self,
        offset_xy: list[float],
        yaw_deg: float = 0,
        frame: Literal["body", "world"] = "body",
        upper_body: Literal["hold", "natural"] = "hold",
        max_steps: int = 400,
        max_speed: float = 0.15,
    ) -> ToolResult:
        """Walk an XY offset in meters, then settle; inspect target_reached.

        Body XY uses the initial root heading: +X forward, +Y left. Yaw is a
        relative angle in degrees. In reference mode, a SONIC locomotion planner
        generates the gait and native SONIC tracks it. Hold retains measured
        arm reference angles while the waist follows the gait; natural uses
        the planned upper-body motion.
        Actual joints and world hand positions can still move. Hand openings
        stay unchanged. Requires matched SONIC reference/planner assets; legacy
        mode instead requires --sim-walk-assets. No obstacle planning.
        Limits: 0.5 m, 30 degrees, 100..600 steps. Reference walking requires
        speed 0.1..0.2 m/s; legacy accepts 0.05..0.2 m/s.
        Failure to arrive is feedback for replanning, not native task failure.
        """
        return self._command(
            "move_root",
            offset_xy=offset_xy,
            yaw_deg=yaw_deg,
            frame=frame,
            upper_body=upper_body,
            max_steps=max_steps,
            max_speed=max_speed,
        )

    @tool()
    def move_eef_to(
        self,
        arm: Literal["left", "right"],
        xyz: list[float],
        quat_wxyz: list[float] | None = None,
        steps: int = 120,
        compensate_tracking: bool = False,
        reference_seed_path: str = "",
    ) -> ToolResult:
        """Move wrist_yaw_link with Pink IK in world meters (20..160 steps).

        Set compensate_tracking=True when xyz is the desired actual arrival:
        use calibrated local responses to adjust one pose command by at most
        8 mm and 3 degrees, preserving steps. False sends the pose unchanged. Inspect
        eef_response for goal/command/actual/prediction errors and support.
        Every completed segment updates online experience. Frozen mode reads a
        fixed snapshot. Unsupported corrections pass through unchanged; inspect clearance.
        For controlled comparisons, reference_seed_path replays a recorded seed.npz
        instead of querying VLA. Use the same seed and restored state for both arms.
        Omitted wxyz orientation holds the starting orientation. Preserve both
        hand openings; maximum displacement 0.15 m, rotation 45 degrees. Check
        target_reached and actual errors; no collision or balance guarantee.
        Reference mode inserts a Pink joint trajectory before SONIC encoding;
        native SONIC tracks the full body without downstream motor overrides.
        """
        return self._command(
            "move_eef_to",
            arm=arm,
            xyz=xyz,
            quat_wxyz=quat_wxyz,
            steps=steps,
            compensate_tracking=compensate_tracking,
            reference_seed_path=reference_seed_path,
        )

    @tool()
    def reach_eef(
        self,
        arm: Literal["left", "right"],
        xyz: list[float],
        quat_wxyz: list[float] | None = None,
        max_steps: int = 320,
        position_tolerance_m: float = 0.008,
        rotation_tolerance_deg: float = 5,
        max_compensation_m: float = 0.025,
    ) -> ToolResult:
        """Reach a desired actual wrist pose with bounded measured-error compensation.

        xyz is the desired wrist_yaw_link world position, not a pre-offset command.
        Reference mode only; 120..600 total steps, desired displacement <=0.12 m,
        desired rotation <=30 degrees, compensation <=0.04 m. Omitted orientation
        holds the measured starting orientation. Uses a pose-conditioned prior and
        actual residuals between segments; stops on no progress or instability.
        Confirm swept clearance for the desired path AND the compensation envelope
        before use. No collision certification. Near contact or a moving object,
        use one move_eef_to segment and reobserve geometry instead.
        """
        return self._command(
            "reach_eef",
            arm=arm,
            xyz=xyz,
            quat_wxyz=quat_wxyz,
            max_steps=max_steps,
            position_tolerance_m=position_tolerance_m,
            rotation_tolerance_deg=rotation_tolerance_deg,
            max_compensation_m=max_compensation_m,
        )

    @tool()
    def reach_root(
        self,
        offset_xy: list[float],
        yaw_deg: float = 0,
        frame: Literal["body", "world"] = "body",
        max_steps: int = 600,
        position_tolerance_m: float = 0.02,
        max_compensation_m: float = 0.04,
    ) -> ToolResult:
        """Reach a fixed actual planar root goal using bounded residual compensation.

        Reference mode only, 300..600 steps. Body offsets use the initial heading;
        later corrections preserve that world goal. Desired displacement <=0.5 m,
        yaw <=30 degrees, compensation <=0.06 m. Keeps measured arm references,
        but world wrists can move. Requires free space for the correction envelope;
        no obstacle planning. Inspect actual residual and stop_reason before reuse.
        """
        return self._command(
            "reach_root",
            offset_xy=offset_xy,
            yaw_deg=yaw_deg,
            frame=frame,
            max_steps=max_steps,
            position_tolerance_m=position_tolerance_m,
            max_compensation_m=max_compensation_m,
        )

    @tool()
    def move_to(
        self,
        arm: Literal["left", "right"],
        xyz: list[float],
        quat_wxyz: list[float] | None = None,
        steps: int = 25,
    ) -> ToolResult:
        """Attempt a small world wrist target; experimental tracking, check target_reached."""
        return self._command(
            "move_to", arm=arm, xyz=xyz, quat_wxyz=quat_wxyz, steps=steps
        )

    @tool()
    def rotate_wrist(
        self, arm: Literal["left", "right"], delta_yaw_deg: float, steps: int = 25
    ) -> ToolResult:
        """Target a wrist rotation about world Z within 15 degrees, preserving xyz."""
        return self._command(
            "rotate_wrist", arm=arm, delta_yaw_deg=delta_yaw_deg, steps=steps
        )

    @tool(readonly=True)
    def sample_world_xyz(
        self, pixels: list[list[int]], snapshot_id: int = -1, neighborhood: int = 0
    ) -> ToolResult:
        """Sample saved mesh_head [row,column] pixels in world meters; excludes GS."""
        return self._command(
            "sample_world_xyz",
            pixels=pixels,
            snapshot_id=snapshot_id,
            neighborhood=neighborhood,
        )

    @tool(readonly=True)
    def query_world_map(
        self, bbox: list[int], snapshot_id: int = -1, max_points: int = 256
    ) -> ToolResult:
        """Sample mesh_head bbox [row0,col0,row1,col1], half-open, up to 4096 points."""
        return self._command(
            "query_world_map", bbox=bbox, snapshot_id=snapshot_id, max_points=max_points
        )

    def _analysis_result(self, kind: str, data: dict) -> ToolResult:
        from uuid import uuid4

        from robots.g1_sim.channel import write_json

        self.analysis_output.mkdir(parents=True, exist_ok=True)
        path = self.analysis_output / (kind + "_" + uuid4().hex + ".json")
        write_json(path, data)
        compact = {
            key: value
            for key, value in data.items()
            if key not in {"alignment", "metadata"}
        }
        return ToolResult(data={**compact, "report_path": str(path)})

    @tool(readonly=True)
    def inspect_episode(self, source: str) -> ToolResult:
        """Inspect a Task1 Parquet file or recorded attempt directory, without advancing physics."""
        from robots.g1_sim.analysis_data import inspect_episode

        return self._analysis_result("inspection", inspect_episode(source))

    @tool(readonly=True)
    def segment_task1(self, source: str) -> ToolResult:
        """Find hand, lift, descent and terminal events with control-frame evidence."""
        from robots.g1_sim.analysis import segment_task1

        return self._analysis_result("segments", segment_task1(source))

    @tool(readonly=True)
    def find_reference_segments(
        self,
        source: str,
        start_frame: int,
        end_frame: int,
        index_path: str,
        event: str = "hand_closed",
        side: str = "",
        top_k: int = 3,
    ) -> ToolResult:
        """Retrieve pre-event posture matches. Demo success and world-layout equivalence are unverified."""
        from robots.g1_sim.analysis import find_reference_segments

        return self._analysis_result(
            "references",
            find_reference_segments(
                source, start_frame, end_frame, index_path, event, side, top_k
            ),
        )

    @tool(readonly=True)
    def compare_segments(
        self,
        source: str,
        start_frame: int,
        end_frame: int,
        reference: str,
        reference_start: int,
        reference_end: int,
    ) -> ToolResult:
        """Compare two inclusive frame windows with bounded DTW; differences do not establish cause."""
        from robots.g1_sim.analysis import compare_segments

        return self._analysis_result(
            "comparison",
            compare_segments(
                source,
                start_frame,
                end_frame,
                reference,
                reference_start,
                reference_end,
            ),
        )

    @tool(readonly=True)
    def compare_grasp_dynamics(
        self,
        source: str,
        closure_frame: int,
        reference: str,
        reference_closure_frame: int,
        side: Literal["left", "right"] = "right",
        before_s: float = 0.32,
        after_s: float = 3.0,
    ) -> ToolResult:
        """Compare recorded fingers and wrist/object motion around closures; save one review window without simulation."""
        from robots.g1_sim.grasp_dynamics import compare_grasp_dynamics

        return self._analysis_result(
            "grasp_dynamics",
            compare_grasp_dynamics(
                source,
                closure_frame,
                reference,
                reference_closure_frame,
                side,
                before_s,
                after_s,
            ),
        )

    @tool(readonly=True)
    def diagnose_episode(self, source: str, index_path: str = "") -> ToolResult:
        """Report no-lift or target-exterior descent symptoms and correction windows; causes remain unverified."""
        from robots.g1_sim.analysis import diagnose_episode

        return self._analysis_result("diagnosis", diagnose_episode(source, index_path))

    @tool(readonly=True)
    def attribute_task1_failure(
        self,
        source: str,
        start_frame: int = -1,
        end_frame: int = -1,
        side: str = "right",
        review_path: str = "",
    ) -> ToolResult:
        """Classify failure causes with evidence, alternatives and missing checks; no repair execution.

        Args:
            source: Recorded Task1 attempt directory.
            start_frame: Inclusive control frame, or -1 for the first state.
            end_frame: Inclusive control frame, or -1 for the final state.
            side: Hand to review, left or right.
            review_path: Path to task1_attribution_review_v1 JSON with reviewer,
                trajectory_sha256 and findings. Leave empty to classify recorded
                states alone.

        Returns:
            A task1_failure_attribution_v2 report with hypotheses and cited evidence.
        """
        from robots.g1_sim.failure_attribution import attribute_task1_failure

        return self._analysis_result(
            "attribution",
            attribute_task1_failure(
                source,
                start_frame,
                end_frame,
                side,
                review_path,
                memory_dir=self.memory.root,
                inbox_dir=self.repair_skill_inbox,
            ),
        )

    @tool(readonly=True)
    def get_tool_contract(self, name: str = "") -> ToolResult:
        """List currently available tools, or inspect one full schema, units and limits."""
        from robots.g1_sim.skill_contracts import tool_contracts

        return self._analysis_result(
            "tool_contract", tool_contracts(self.list_tools(), name)
        )

    @tool(readonly=True)
    def get_task1_behavior_skills(self, cause: str = "") -> ToolResult:
        """Read reusable behavior contracts, optionally filtered by a diagnostic cause.

        These are conditional planner procedures, not autonomous executable programs.
        """
        from robots.g1_sim.repair_catalog import repair_catalog
        from robots.g1_sim.skill_contracts import behavior_contracts

        stages = None
        if cause:
            catalog = repair_catalog(self.memory.root, self.repair_skill_inbox)
            if cause not in catalog:
                raise ValueError(f"Expected registered repair cause, found {cause!r}")
            stages = catalog[cause]["stages"]
        return self._analysis_result(
            "behavior_skills",
            {"cause": cause or None, "skills": behavior_contracts(stages)},
        )

    @tool(readonly=True)
    def find_task1_repair_skills(self, query: str = "") -> ToolResult:
        """Inspect built-in and learned categories before reusing or creating a skill.

        Query matches only reorder the complete catalog; compare applicability
        and required evidence before treating a cause as new.
        """
        from robots.g1_sim.repair_catalog import find_repair_skills

        self.repair_skill_lookup = find_repair_skills(
            query, self.memory.root, self.repair_skill_inbox
        )
        return self._analysis_result("repair_skill_catalog", self.repair_skill_lookup)

    @tool(readonly=True)
    def get_task1_repair_skill(self, cause: str) -> ToolResult:
        """Read a cause-specific skill, its revision, cases and proposed updates."""
        from robots.g1_sim.repair_skills import load_repair_skill

        return self._analysis_result(
            "repair_skill",
            load_repair_skill(cause, self.memory.root, self.repair_skill_inbox),
        )

    @tool(readonly=True)
    def plan_task1_repair(
        self, attribution_path: str, cause: str, snapshot_path: str = ""
    ) -> ToolResult:
        """Load the cause's skill and updates into a composite plan; no execution."""
        from robots.g1_sim.repair_methods import plan_task1_repair
        from robots.g1_sim.skill_contracts import tool_contracts

        plan = plan_task1_repair(
            attribution_path,
            cause,
            snapshot_path,
            memory_dir=self.memory.root,
            inbox_dir=self.repair_skill_inbox,
        )
        plan["tool_contract_revision"] = tool_contracts(self.list_tools())["revision"]

        return self._analysis_result("repair_method", plan)

    @tool(readonly=True)
    def measure_task1_repair_state(
        self, snapshot_path: str, arm: str = "right"
    ) -> ToolResult:
        """Read saved object, wrist and root poses, relative distances and native outcome."""
        from robots.g1_sim.repair_methods import measure_task1_repair_state

        return self._analysis_result(
            "repair_measurement", measure_task1_repair_state(snapshot_path, arm)
        )

    @tool(readonly=True)
    def measure_task1_motion_window(
        self,
        trace_path: str,
        start_frame: int,
        end_frame: int,
        arm: str = "right",
        joint_names: list[str] | None = None,
    ) -> ToolResult:
        """Measure recorded root, wrist and object motion over an inclusive frame window.

        Args:
            trace_path: Saved trajectory.jsonl or action steps.jsonl file.
            start_frame: First frame and displacement reference.
            end_frame: Last frame, inclusive; every frame must be present once.
            arm: Wrist and hand to measure, left or right.
            joint_names: Optional measured joints to summarize in radians.

        Returns:
            Source hash, frame identity, motion metrics and report path. This
            read-only measurement leaves grasp and success checks unchanged.
        """
        from robots.g1_sim.motion_window import measure_task1_motion_window

        return self._analysis_result(
            "motion_window",
            measure_task1_motion_window(
                trace_path, start_frame, end_frame, arm, joint_names
            ),
        )

    @tool(readonly=True)
    def review_task1_repair_sequence(self, record_path: str) -> ToolResult:
        """Review one recorded composite intervention step by step; no retry or automatic gate."""
        from robots.g1_sim.repair_methods import review_task1_repair_sequence

        return self._analysis_result(
            "repair_sequence", review_task1_repair_sequence(record_path)
        )

    @tool(readonly=True)
    def review_intervention_attempt(
        self, experiment_dir: str, failure_id: int, attempt: int
    ) -> ToolResult:
        """Read saved repair effects from a frozen-plan experiment or a composite campaign."""
        from robots.g1_sim.intervention_experience import review_intervention_attempt

        return self._analysis_result(
            "intervention_effect",
            review_intervention_attempt(experiment_dir, failure_id, attempt),
        )

    @tool(readonly=True)
    def find_intervention_experience(
        self,
        experiment_dir: str,
        failure_id: int = -1,
        phase: str = "",
        tool_name: str = "",
        top_k: int = 3,
        before_round: int = 0,
        source_sha256: str = "",
        anchor_frame: int = -1,
        historical: bool = False,
    ) -> ToolResult:
        """Read completed repair examples without simulation.

        RSI rounds/rNN/slots requires before_round; same-round and uncommitted
        slots are excluded. Pin source_sha256/anchor_frame for exact-source evidence.
        historical labels prior-study evidence without changing cutoff semantics.
        """
        from robots.g1_sim.intervention_experience import find_intervention_experience

        return self._analysis_result(
            "intervention_experience",
            find_intervention_experience(
                experiment_dir,
                failure_id,
                phase,
                tool_name,
                top_k,
                before_round,
                source_sha256,
                anchor_frame,
                historical,
            ),
        )

    @tool(readonly=True)
    def judge_critical_regions(
        self,
        source: str,
        method: Literal[
            "events", "waypoints", "pelt", "chunk_disagreement", "ensemble"
        ] = "ensemble",
        top_k: int = 5,
        window_s: float = 2.0,
    ) -> ToolResult:
        """Select offline review windows; structural salience and disagreement are not causal proof."""
        from robots.g1_sim.critical_regions import judge_critical_regions

        report = judge_critical_regions(source, method, top_k, window_s)
        result = self._analysis_result("critical_regions", report)
        result.data.pop("details", None)
        return result

    @tool(readonly=True)
    def export_critical_review(self, report_path: str) -> ToolResult:
        """Export verified ego clips and temporal context from a judge report; simulation is unchanged."""
        from uuid import uuid4

        from robots.g1_sim.critical_review import export_critical_review

        output = self.analysis_output / ("review_" + uuid4().hex)
        report = export_critical_review(report_path, str(output))
        return ToolResult(
            data={
                "index_path": report["index_path"],
                "manifest_path": report["manifest_path"],
                "clips": report["clips"],
                "causal_validation": "not_performed",
            }
        )

    @tool()
    def finish(self, summary: str) -> ToolResult:
        """End the review after the episode stops; native_success is independent."""
        result = self.rpc.call("status")
        if result["phase"] in {"starting_policy", "running", "paused", "terminal"}:
            raise ValueError("Wait for completion or call stop_rollout before finish")
        return ToolResult(data={"_finish": True, "summary": summary, **result})

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        """Record job state after a mutating tool, preserving its result."""
        state = self.rpc.call("status")
        with self._state.record_step(
            state=state,
            terminated=state["native_success"] is True,
            truncated=state["phase"] in {"stopped", "timed_out", "error"},
            command=command,
            result=result,
            elapsed_s=elapsed_s,
        ):
            pass
        return ToolResult(
            data={**result, "state": result.get("state", state), "runner_state": state}
        )

    def solved(self) -> bool:
        """Use only the evaluator's native success result."""
        return self.rpc.call("status")["native_success"] is True

    def close(self) -> None:
        """Drain tool calls and stop the active episode before bridge teardown."""
        try:
            super().close()
        finally:
            self.rpc.call("stop", timeout_s=30)

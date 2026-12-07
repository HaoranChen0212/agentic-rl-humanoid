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

"""Bounded wrist motion using Pink tasks and Pinocchio model operations."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pinocchio as pin


class PinkArmMotion:
    """Generate single-arm references, updating the measured non-arm configuration.

    The controlled frame is the URDF wrist_yaw_link origin. Other joints and the
    floating base remain owned by SONIC; this controller provides no balance or
    collision constraint. Pink and Pinocchio are imported only when used.
    """

    def __init__(
        self,
        urdf: Path,
        arm: str,
        state: dict,
        xyz: list[float],
        quat_wxyz: list[float] | None,
        steps: int,
        dt: float,
        joint_commands: dict[str, float] | None = None,
        reference_only: bool = False,
    ) -> None:
        if arm not in {"left", "right"}:
            raise ValueError("Expected left or right arm")
        if type(steps) is not int or not 20 <= steps <= 160:
            raise ValueError("Expected 20..160 control steps")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a positive finite control timestep")
        try:
            import pink
            import pinocchio as pin
            from pink.tasks import FrameTask, PostureTask
        except ImportError as exc:
            raise RuntimeError(
                "move_eef_to requires the g1-pink extra in the Isaac Python environment"
            ) from exc
        self.pin, self.pink = pin, pink
        self.arm, self.steps, self.dt = arm, steps, dt
        self.reference_only = reference_only
        self.frame = arm + "_wrist_yaw_link"
        self.full_model = pin.buildModelFromUrdf(str(urdf))
        self.full_data = self.full_model.createData()
        self.names = list(self.full_model.names)[1:]
        if any(j.nq != 1 or j.nv != 1 for j in list(self.full_model.joints)[1:]):
            raise ValueError("Expected a fixed-base URDF with scalar joints")
        self.arm_names = [
            name
            for name in self.names
            if name.startswith(arm + "_")
            and any(part in name for part in ("shoulder", "elbow", "wrist"))
        ]
        if not self.arm_names or not self.full_model.existFrame(self.frame):
            raise ValueError(f"URDF has no arm chain/frame for {arm}")
        self.locked = [
            self.full_model.getJointId(n) for n in self.names if n not in self.arm_names
        ]
        self.indices = {
            n: self.full_model.joints[self.full_model.getJointId(n)].idx_q
            for n in self.names
        }
        self.reference = {n: float(state["joint_positions"][n]) for n in self.arm_names}
        self.previous = (
            {n: float(joint_commands[n]) for n in self.arm_names}
            if joint_commands is not None
            else dict(self.reference)
        )
        self.initial_deflection = {
            n: self.previous[n] - self.reference[n] for n in self.arm_names
        }
        for n in self.arm_names:
            index = self.indices[n]
            if (
                not np.isfinite(self.previous[n])
                or not self.full_model.lowerPositionLimit[index]
                <= self.previous[n]
                <= self.full_model.upperPositionLimit[index]
            ):
                raise ValueError(
                    "Starting actuator command is outside URDF joint limits"
                )
        self.start = self.world_pose(state)
        native = self._pose(state["wrist_poses"][arm])
        alignment = self.pin.log6(self.start.inverse() * native).vector
        if (
            np.linalg.norm(self.start.translation - native.translation) > 0.005
            or np.linalg.norm(alignment[3:]) > 0.03
        ):
            raise ValueError(
                "Pinocchio and Isaac wrist frames disagree; check URDF and joint mapping"
            )
        self.goal = self._pose(
            list(xyz)
            + (
                list(quat_wxyz)
                if quat_wxyz is not None
                else self._serialize(self.start)[3:]
            )
        )
        if np.linalg.norm(self.goal.translation - self.start.translation) > 0.15:
            raise ValueError("Expected a wrist displacement of at most 0.15 m")
        if (
            np.linalg.norm(pin.log3(self.start.rotation.T @ self.goal.rotation))
            > np.pi / 4
        ):
            raise ValueError(
                "Expected a wrist orientation change of at most 45 degrees"
            )
        self.frame_task = FrameTask(
            self.frame,
            position_cost=1.0,
            orientation_cost=0.3,
            lm_damping=1.0,
            gain=0.04,
        )
        self.posture_task = PostureTask(cost=1e-3)
        self.spec = {
            "backend": "pink",
            "arm": arm,
            "xyz": self.goal.translation.tolist(),
            "quat_wxyz": self._serialize(self.goal)[3:],
            "steps": steps,
            "frame": "world",
            "end_effector": self.frame,
            "max_joint_velocity_rad_s": 0.6,
            "initial_actuator_deflection_rad": self.initial_deflection,
            "max_tracking_error_change_rad": 0.2,
            "collision_checked": False,
            "balance_checked": False,
        }
        self.last_solve = None

    def _pose(self, values: list[float]):
        values = np.asarray(values, dtype=float)
        if (
            values.shape != (7,)
            or not np.isfinite(values).all()
            or np.linalg.norm(values[3:]) < 1e-8
        ):
            raise ValueError("Expected finite xyz and a nonzero wxyz quaternion")
        quat = values[3:] / np.linalg.norm(values[3:])
        return self.pin.SE3(self.pin.Quaternion(*quat).matrix(), values[:3])

    def _serialize(self, value) -> list[float]:
        quat = self.pin.Quaternion(value.rotation).coeffs()
        return value.translation.tolist() + np.roll(quat, 1).tolist()

    def _configuration(self, state: dict) -> np.ndarray:
        positions = state["joint_positions"]
        q = np.zeros(self.full_model.nq)
        for name, index in self.indices.items():
            q[index] = positions[name]
        if not np.isfinite(q).all():
            raise ValueError("Expected finite measured joint positions")
        return q

    def world_pose(self, state: dict) -> pin.SE3:
        """Compute the measured world wrist pose with Pinocchio FK."""
        q = self._configuration(state)
        self.pin.framesForwardKinematics(self.full_model, self.full_data, q)
        return (
            self._pose(state["root_pose"])
            * self.full_data.oMf[self.full_model.getFrameId(self.frame)]
        )

    def targets(self, state: dict, index: int) -> dict[str, float]:
        """Solve one Pink QP and integrate a velocity-limited joint reference."""
        base = self._pose(state["root_pose"])
        tilt = np.arccos(np.clip(base.rotation[2, 2], -1.0, 1.0))
        if tilt > np.deg2rad(12):
            raise ValueError("Pink motion stopped: body tilt exceeds 12 degrees")
        if (
            max(
                abs(
                    self.previous[n]
                    - state["joint_positions"][n]
                    - self.initial_deflection[n]
                )
                for n in self.arm_names
            )
            > 0.2
        ):
            raise ValueError(
                "Pink motion stopped: arm tracking error change exceeds 0.2 rad"
            )
        q = self._configuration(state)
        # Rebuild with measured waist/non-arm angles; Pinocchio owns the FK/Jacobians.
        model = self.pin.buildReducedModel(self.full_model, self.locked, q)
        names = list(model.names)[1:]
        model.velocityLimit = np.minimum(model.velocityLimit, 0.6)
        configuration = self.pink.Configuration(
            model,
            model.createData(),
            np.array([state["joint_positions"][n] for n in names]),
        )
        progress = min(1.0, (index + 1) / (0.8 * self.steps))
        blend = progress**3 * (10 - 15 * progress + 6 * progress**2)
        target = self.pin.SE3(
            self.start.rotation
            @ self.pin.exp3(
                blend * self.pin.log3(self.start.rotation.T @ self.goal.rotation)
            ),
            self.start.translation
            + blend * (self.goal.translation - self.start.translation),
        )
        self.frame_task.set_target(base.inverse() * target)
        self.posture_task.set_target(np.array([self.reference[n] for n in names]))
        velocity = self.pink.solve_ik(
            configuration,
            [self.frame_task, self.posture_task],
            self.dt,
            solver="quadprog",
            safety_break=True,
        )
        if not np.isfinite(velocity).all():
            raise ValueError("Pink returned nonfinite joint velocities")
        configuration.integrate_inplace(velocity, self.dt)
        # Integrate measured-error feedback into actuator references so static
        # servo deflection is corrected rather than copied into every command.
        command = (
            configuration.q.copy()
            if self.reference_only
            else self.pin.integrate(
                model, np.array([self.previous[n] for n in names]), velocity * self.dt
            )
        )
        command = np.clip(command, model.lowerPositionLimit, model.upperPositionLimit)
        self.previous = dict(zip(names, command.tolist(), strict=True))
        solved = base * configuration.get_transform_frame_to_world(self.frame)
        self.last_solve = {
            "qp_solved": True,
            "reference_position_error_m": float(
                np.linalg.norm(solved.translation - target.translation)
            ),
            "reference_rotation_error_rad": float(
                np.linalg.norm(self.pin.log3(solved.rotation.T @ target.rotation))
            ),
        }
        return dict(self.previous)

    def plan_reference(self, state: dict) -> dict:
        """Generate kinematic reference samples without simulating PD or physics."""
        import copy

        if not self.reference_only:
            raise ValueError("Reference planning requires reference_only=True")
        virtual = copy.deepcopy(state)
        samples = {n: [float(state["joint_positions"][n])] for n in self.arm_names}
        for index in range(self.steps):
            targets = self.targets(virtual, index)
            virtual["joint_positions"].update(targets)
            virtual["wrist_poses"][self.arm] = self._serialize(self.world_pose(virtual))
            for name, value in targets.items():
                samples[name].append(value)
        return {"joint_positions": samples, "reference_ik": self.last_solve}

    def report(self, state: dict) -> dict:
        """Report actual Isaac tracking separately from reference-space IK errors."""
        actual = self._pose(state["wrist_poses"][self.arm])
        position_error = float(
            np.linalg.norm(actual.translation - self.goal.translation)
        )
        rotation_error = float(
            np.linalg.norm(self.pin.log3(actual.rotation.T @ self.goal.rotation))
        )
        return {
            **self.spec,
            "ik": self.last_solve,
            "achieved_pose": self._serialize(actual),
            "achieved_position_error_m": position_error,
            "achieved_rotation_error_rad": rotation_error,
            "target_reached": position_error <= 0.005 and rotation_error <= 0.03,
            "tracking_tolerances": {"position_m": 0.005, "rotation_rad": 0.03},
        }


class PinkFeedback:
    """Bind the simulator's measured state to a Pink arm-motion controller."""

    def __init__(self, session: object, motion: PinkProcess) -> None:
        self.session, self.motion, self.spec = session, motion, motion.spec

    def targets(self, index: int) -> dict[str, float]:
        """Return arm targets for the existing simulation stepping loop."""
        return self.motion.targets(self.session.state(), index)


class PinkProcess:
    """Own an isolated Pink worker for one command, avoiding Isaac native ABI clashes."""

    def __init__(
        self,
        urdf: Path,
        arm: str,
        state: dict,
        xyz: list[float],
        quat_wxyz: list[float] | None,
        steps: int,
        dt: float,
        joint_commands: dict[str, float] | None = None,
        reference_only: bool = False,
    ) -> None:
        import subprocess
        import sys

        self.process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        try:
            self.spec = self._call(
                {
                    "op": "init",
                    "urdf": str(urdf),
                    "arm": arm,
                    "state": state,
                    "xyz": xyz,
                    "quat_wxyz": quat_wxyz,
                    "steps": steps,
                    "dt": dt,
                    "joint_commands": joint_commands,
                    "reference_only": reference_only,
                }
            )
        except Exception:
            self.close()
            raise

    def _call(self, request: dict) -> dict:
        import json
        import select

        self.process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
        self.process.stdin.flush()
        if not select.select([self.process.stdout], [], [], 10.0)[0]:
            raise TimeoutError("Pink worker did not respond within 10 seconds")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(
                f"Pink worker exited unexpectedly: {self.process.poll()}"
            )
        response = json.loads(line)
        if "error" in response:
            raise ValueError(response["error"])
        return response["result"]

    def targets(self, state: dict, index: int) -> dict[str, float]:
        """Solve one step in the isolated process."""
        return self._call({"op": "targets", "state": state, "index": index})

    def report(self, state: dict) -> dict:
        """Read actual tracking metrics from the isolated process."""
        return self._call({"op": "report", "state": state})

    def plan_reference(self, state: dict) -> dict:
        """Return an IK reference trajectory from the isolated worker."""
        return self._call({"op": "plan_reference", "state": state})

    def close(self) -> None:
        """Reap only this command's owned worker, including after solver failure."""
        import subprocess

        self.process.stdin.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=2)
        self.process.stdout.close()

    def __enter__(self) -> PinkProcess:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def main() -> None:
    """Serve one command's Pink solver over local JSON lines on standard I/O."""
    import json
    import sys

    motion = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            op = request.pop("op")
            if op == "init" and motion is None:
                motion = PinkArmMotion(**request)
                result = motion.spec
            elif op == "targets" and motion is not None:
                result = motion.targets(**request)
            elif op == "report" and motion is not None:
                result = motion.report(**request)
            elif op == "plan_reference" and motion is not None:
                result = motion.plan_reference(**request)
            else:
                raise ValueError(
                    "Expected init, targets, or report in an active Pink command"
                )
            response = {"result": result}
        except Exception as exc:
            response = {"error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(response, allow_nan=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

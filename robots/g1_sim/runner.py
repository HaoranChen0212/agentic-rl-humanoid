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

"""Own bounded Zero-HLM evaluation jobs in their provisioned environments."""

from __future__ import annotations

import csv
import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any

from robots.g1_sim.channel import CommandChannel
from robots.g1_sim.config import SimConfig
from rpent.utils.daemon import ProcessDaemon, pick_free_port


class EpisodeRunner:
    """Run one episode at a time and stop both owned processes on every exit."""

    def __init__(self, config: SimConfig, output: Path) -> None:
        config.validate()
        self.config = config
        self.output = output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._done = threading.Event()
        self._done.set()
        self._thread: threading.Thread | None = None
        self._count = 0
        self._closed = False
        self._state: dict[str, Any] = {"phase": "idle", "native_success": None}
        self._job_dir: Path | None = None
        self._channel: CommandChannel | None = None

    def _update(self, **values: Any) -> None:
        with self._lock:
            self._state.update(values)
            if self._job_dir is not None:
                target = self._job_dir / "status.json"
                temporary = target.with_suffix(".tmp")
                temporary.write_text(json.dumps(self._state, indent=2) + "\n")
                temporary.replace(target)

    def start(self, row: int) -> dict[str, Any]:
        """Launch a fresh episode using a zero-based benchmark manifest row."""
        with self._lock:
            if self._closed:
                raise ValueError("Runner is closed")
            if not self._done.is_set():
                raise ValueError("An episode is already running; wait or stop it")
            if self._count >= self.config.max_episodes:
                raise ValueError("Configured episode budget is exhausted")
            profile = json.loads(
                (
                    Path(self.config.root) / "configs" / f"{self.config.task}.json"
                ).read_text()
            )
            if type(row) is not int or not 0 <= row < profile["manifest"]["rows"]:
                raise ValueError("Manifest row is outside the configured task")
            self._count += 1
            self._job_dir = self.output / f"episode_{self._count:04d}"
            self._job_dir.mkdir()
            if self.config.interactive:
                self._channel = CommandChannel(self._job_dir / "channel")
            self._cancel.clear()
            self._done.clear()
            self._state = {
                "phase": "starting_policy",
                "task": self.config.task,
                "row": row,
                "native_success": None,
                "output_dir": str(self._job_dir),
                "checkpoint": self.config.checkpoint,
                "timeout_s": self.config.timeout_s,
                "episodes_remaining": self.config.max_episodes - self._count,
                "started_at_unix": time.time(),
            }
            self._update()
            self._thread = threading.Thread(
                target=self._run,
                args=(row, self._job_dir),
                name="g1-sim-episode",
                daemon=False,
            )
            self._thread.start()
            return dict(self._state)

    def status(self, wait_s: float = 0) -> dict[str, Any]:
        """Wait at most 30 seconds and return a copy of the recorded job state."""
        if not 0 <= wait_s <= 30:
            raise ValueError("Expected wait_s between 0 and 30")
        self._done.wait(wait_s)
        with self._lock:
            result = dict(self._state)
            if self.config.interactive and self._job_dir:
                live = self._job_dir / "live-state.json"
                if live.exists():
                    physical = json.loads(live.read_text())
                    result["simulation"] = physical
                    result["native_success"] = physical["native_success"]
                    if not self._done.is_set():
                        result["phase"] = physical["phase"]
            return result

    def command(self, method: str, kwargs: dict) -> dict:
        """Send one serialized command to the paused simulator main thread."""
        if not self.config.interactive or self._channel is None:
            raise ValueError("Start a rollout with --sim-interactive first")
        if self._done.is_set() or not (self._job_dir / "ready.json").is_file():
            raise ValueError("Interactive simulator is not ready")
        return self._channel.call(
            method,
            kwargs,
            self._cancel,
            timeout_s=900
            if method
            in {"move_root", "reach_root", "reach_eef", "continue_after_success"}
            else 180,
        )

    def stop(self) -> dict[str, Any]:
        """Stop this runner's active episode and wait for process cleanup."""
        self._cancel.set()
        thread = self._thread
        if thread is not None:
            thread.join()
        return self.status()

    def close(self) -> None:
        """Prevent new jobs and release owned processes."""
        with self._lock:
            self._closed = True
        self.stop()

    def observation(self, view: str = "final") -> dict[str, Any]:
        """Return an available saved frame with its provenance, never a live claim."""
        if view not in {"first", "final"}:
            raise ValueError("Expected view first or final")
        state = self.status()
        result = state.get("episode", {})
        filename = result.get(f"{view}_image_path")
        if not filename:
            return {
                "available": False,
                "phase": state["phase"],
                "reason": "Episode frame has not been finalized",
            }
        path = Path(filename).resolve()
        job_dir = Path(state["output_dir"]).resolve()
        if not path.is_relative_to(job_dir) or not path.is_file():
            raise ValueError("Recorded image must exist within the episode output")
        return {
            "available": True,
            "path": str(path),
            "view": view,
            "source": "saved_episode_frame",
            "row": state["row"],
            "native_success": state["native_success"],
        }

    def _run(self, row: int, directory: Path) -> None:
        config = self.config
        deadline = time.monotonic() + config.timeout_s
        port = pick_free_port()
        server = ProcessDaemon(
            "g1-policy",
            [
                config.policy_python,
                str(Path(config.root) / "scripts/start_server.py"),
                "--checkpoint",
                config.checkpoint,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--device",
                config.device,
                "--metadata-output",
                str(directory / "checkpoint.json"),
            ],
            log_path=str(directory / "policy.log"),
            cwd=config.root,
            env_overrides={
                "NO_ALBUMENTATIONS_UPDATE": "1",
                "TOKENIZERS_PARALLELISM": "false",
            },
        )
        client = ProcessDaemon(
            "g1-isaac",
            [
                config.sim_python,
                str(Path(config.root) / "scripts/start_client.py"),
                "--task",
                config.task,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--device",
                config.device,
                "--row-start",
                str(row),
                "--row-count",
                "1",
                "--output",
                str(directory / "rollout"),
            ],
            log_path=str(directory / "simulation.log"),
            cwd=config.root,
        )
        if config.interactive:
            client = ProcessDaemon(
                "g1-isaac-interactive",
                [
                    config.sim_python,
                    str(Path(__file__).with_name("interactive_worker.py")),
                    "--root",
                    config.root,
                    "--task",
                    config.task,
                    "--port",
                    str(port),
                    "--row",
                    str(row),
                    "--device",
                    config.device,
                    "--output",
                    str(directory),
                    "--budget",
                    str(config.max_episodes - self._count + 1),
                    "--urdf",
                    config.urdf,
                    "--controller-mode",
                    config.controller_mode,
                    "--eef-experience-mode",
                    config.eef_experience_mode,
                    "--eef-experience-path",
                    config.eef_experience_path
                    or str(self.output / "eef-responses.sqlite3"),
                    "--owner-pid",
                    str(os.getpid()),
                    *(["--record-analysis"] if config.record_analysis else []),
                    *(
                        [
                            "--paired-sft-dir",
                            config.paired_sft_dir,
                            "--sft-template",
                            config.sft_template,
                        ]
                        if config.paired_sft_dir
                        else []
                    ),
                    *(
                        ["--walk-assets", config.walk_assets]
                        if config.walk_assets
                        else []
                    ),
                ],
                log_path=str(directory / "simulation.log"),
                cwd=config.root,
            )
        phase = "error"
        details: dict[str, Any] = {}
        try:
            server.start()
            while True:
                self._check_limits(deadline)
                if server.poll() is not None:
                    raise RuntimeError(
                        f"Policy process exited: {server.poll()}; see policy.log"
                    )
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    self._cancel.wait(0.25)
            # The evaluator validates the policy protocol after this transport check.
            self._update(phase="running")
            client.start()
            while client.poll() is None:
                self._check_limits(deadline)
                if server.poll() is not None:
                    raise RuntimeError(
                        "Policy process exited during rollout; see policy.log"
                    )
                self._cancel.wait(0.25)
            code = client.poll()
            if code != 0:
                raise RuntimeError(f"Simulation exited: {code}; see simulation.log")
            if config.interactive:
                phase = "stopped"
                return
            path = directory / "rollout/sim/sim_eval/episodes.csv"
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) != 1 or int(rows[0]["row_index"]) != row:
                raise RuntimeError(
                    "Expected exactly the requested episode in episodes.csv"
                )
            episode = rows[0]
            reason = episode["terminal_reason"]
            success = episode["success"].lower() == "true"
            if success != (reason == "success"):
                raise RuntimeError("Native success and terminal reason disagree")
            details = {"episode": episode, "native_success": success}
            phase = "error" if reason == "error" else "completed"
        except InterruptedError:
            phase = "stopped"
        except TimeoutError:
            phase = "timed_out"
        except Exception as exc:
            details = {"failure_detail": f"{type(exc).__name__}: {exc}"}
        finally:
            if config.interactive:
                (directory / "stop").touch()
                for _ in range(100):
                    if client.poll() is not None:
                        break
                    time.sleep(0.1)
            client.stop(timeout=5)
            server.stop(timeout=5)
            if config.interactive and (directory / "live-state.json").exists():
                final_state = json.loads((directory / "live-state.json").read_text())
                with self._lock:
                    self._count += final_state["episode"] - 1
                details["episodes_remaining"] = max(
                    0, config.max_episodes - self._count
                )
            self._update(
                phase=phase,
                **details,
                finished_at_unix=time.time(),
                cleanup_complete=True,
                client_exit_code=client.poll(),
                policy_exit_code=server.poll(),
            )
            self._done.set()

    def _check_limits(self, deadline: float) -> None:
        if self._cancel.is_set():
            raise InterruptedError("Episode stopped")
        if time.monotonic() >= deadline:
            raise TimeoutError("Episode wall-clock limit reached")

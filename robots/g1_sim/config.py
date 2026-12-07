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

"""Deployment settings for the Zero-HLM episode runner."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SimConfig:
    """Fixed deployment inputs; the planner selects only a manifest row."""

    root: str
    sim_python: str
    policy_python: str
    checkpoint: str
    task: str = "task1"
    device: str = "cuda:0"
    timeout_s: int = 600
    max_episodes: int = 2
    interactive: bool = False
    urdf: str = ""
    walk_assets: str = ""
    record_analysis: bool = False
    controller_mode: str = "reference"
    paired_sft_dir: str = ""
    sft_template: str = ""
    eef_experience_path: str = ""
    eef_experience_mode: str = "online"

    def validate(self) -> None:
        """Reject invalid deployment paths and resource limits."""
        if self.eef_experience_mode not in {"online", "frozen", "off"}:
            raise ValueError("Expected EEF experience mode online, frozen, or off")
        if self.task not in {"task1", "task2", "task3"}:
            raise ValueError("Expected task1, task2, or task3")
        if self.controller_mode not in {"reference", "legacy"}:
            raise ValueError("Expected controller_mode reference or legacy")
        if not re.fullmatch(r"cuda:[0-9]+", self.device):
            raise ValueError("Expected device cuda:N")
        if not 1 <= self.timeout_s <= 3600 or not 1 <= self.max_episodes <= 100:
            raise ValueError("Expected timeout 1..3600 seconds and max_episodes 1..100")
        if self.record_analysis and (not self.interactive or self.task != "task1"):
            raise ValueError("Analysis recording requires interactive Task1")
        if self.paired_sft_dir:
            if not self.record_analysis or self.controller_mode != "reference":
                raise ValueError(
                    "Paired SFT requires analysis recording and reference control"
                )
            from robots.g1_sim.paired_sft import validate_template

            validate_template(Path(self.sft_template))
        if self.interactive and not Path(self.urdf).is_file():
            raise ValueError("Interactive mode requires an existing G1 URDF")
        if self.walk_assets:
            from robots.g1_sim.root_motion import ASSET_FILES

            if not self.interactive:
                raise ValueError("Walking assets require interactive mode")
            for name in ASSET_FILES:
                if not (Path(self.walk_assets) / name).is_file():
                    raise ValueError(f"Required walking asset missing: {name}")
                with (Path(self.walk_assets) / name).open("rb") as asset:
                    if asset.read(128).startswith(
                        b"version https://git-lfs.github.com/spec/v1"
                    ):
                        raise ValueError(
                            f"Walking asset is a Git LFS pointer; fetch its weights: {name}"
                        )
        for path in (
            Path(self.root) / "scripts/start_client.py",
            Path(self.root) / "scripts/start_server.py",
            Path(self.root) / "configs" / f"{self.task}.json",
            Path(self.sim_python),
            Path(self.policy_python),
            Path(self.checkpoint) / "config.json",
        ):
            if not path.is_file():
                raise ValueError(f"Required deployment file missing: {path}")

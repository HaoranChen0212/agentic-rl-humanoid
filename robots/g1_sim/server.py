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

"""Local RPC bridge for the externally provisioned Zero-HLM evaluator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from robots.g1_sim.config import SimConfig
from robots.g1_sim.runner import EpisodeRunner
from rpent.utils.rpc import RpcFacade


class SimFacade(RpcFacade):
    """Expose episode operations and own cleanup when the RPent parent exits."""

    def __init__(self, runner: EpisodeRunner) -> None:
        super().__init__()
        self.runner = runner
        self._rpc.update(
            start=runner.start,
            status=runner.status,
            stop=runner.stop,
            observation=runner.observation,
            command=runner.command,
        )
        self._readonly_methods.update({"status", "observation"})

    def close(self) -> None:
        """Stop the episode before releasing the bridge."""
        self.runner.close()


def main() -> None:
    """Start a loopback-only RPC server."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--parent-watch", action="store_true")
    args = parser.parse_args()
    config = SimConfig(**json.loads(args.config.read_text()))
    SimFacade(EpisodeRunner(config, args.output)).serve(
        transport="http",
        host="127.0.0.1",
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()

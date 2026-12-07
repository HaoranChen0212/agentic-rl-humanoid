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

"""Run a review tool without a model; emit JSON and optional PNG artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

from robots.g1_review.episode_reader import EpisodeReader, output_outside_data
from robots.g1_review.toolkit import G1ReviewToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager


def main() -> int:
    """Dispatch one read-only tool and save its returned images outside the data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("logs/g1-review"))
    parser.add_argument(
        "--arguments", default="{}", help="JSON object of tool arguments."
    )
    parser.add_argument("tool", nargs="?", default="list_episodes")
    args = parser.parse_args()
    reader = EpisodeReader(args.data_root)
    output = output_outside_data(reader.root, args.output_dir)
    arguments = json.loads(args.arguments)
    if not isinstance(arguments, dict):
        parser.error("--arguments must be a JSON object")
    toolkit = G1ReviewToolkit(
        reader=reader,
        output_dir=output,
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(root=output / "memory", memory_access="read_only"),
    )
    try:
        result = toolkit.execute_tool(args.tool, arguments)
        paths = []
        for image in result.images:
            target = output / (uuid4().hex + ".png")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(image)
            paths.append(str(target))
        sys.stdout.write(
            json.dumps(
                {"data": result.data, "images": paths},
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
        return 1 if result.is_error else 0
    finally:
        toolkit.close()


if __name__ == "__main__":
    raise SystemExit(main())

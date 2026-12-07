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

"""Exercise Task1 analysis through RPent tools against recorded files, without a GPU job."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

from robots.g1_sim.robot_spec import get_robot_spec, get_toolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.logging import init_output_dir


def main() -> None:
    """Check tool schemas, event evidence, retrieval, comparison, and report files."""
    spec = get_robot_spec()
    parser = ArgumentParser()
    spec.add_cli_args(parser, False)
    parser.add_argument("--source", required=True)
    parser.add_argument("--reference-index", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    spec.validate_args(args)
    config = spec.parse_config(args)
    init_output_dir(config.output_dir)
    spec.prepare_memory(args, config)
    sink = NullDashboardEventSink()
    daemons, runtime = spec.init_runtime(args, config.output_dir, sink, None)
    toolkit = None
    results = []

    def call(name: str, **kwargs: object) -> dict:
        result = toolkit.execute_tool(name, kwargs)
        if result.is_error:
            raise RuntimeError(f"{name}: {result.data}")
        assert Path(result.data["report_path"]).is_file()
        results.append({"tool": name, "result": result.data})
        return result.data

    try:
        toolkit = get_toolkit(
            runtime_kwargs=runtime, dashboard_events=sink, config=config
        )
        call("inspect_episode", source=args.source)
        segmented = call("segment_task1", source=args.source)
        event = next(e for e in segmented["events"] if e["event"] == "hand_closed")
        start = max(0, event["frame"] - round(0.4 * segmented["fps"]))
        end = event["frame"] + 1
        refs = call(
            "find_reference_segments",
            source=args.source,
            start_frame=start,
            end_frame=end,
            index_path=args.reference_index,
            side=event["evidence"]["side"],
        )
        reference = refs["references"][0]
        call(
            "compare_segments",
            source=args.source,
            start_frame=start,
            end_frame=end,
            reference=reference["source"],
            reference_start=reference["start_frame"],
            reference_end=reference["end_frame"],
        )
        diagnosis = call(
            "diagnose_episode", source=args.source, index_path=args.reference_index
        )
        assert diagnosis["causal_validation"] == "not_performed"
        critical = call(
            "judge_critical_regions",
            source=args.source,
            method="ensemble",
            top_k=3,
            window_s=2.0,
        )
        assert critical["causal_validation"] == "not_performed"
        assert critical["regions"]
        exported = toolkit.execute_tool(
            "export_critical_review", {"report_path": critical["report_path"]}
        )
        assert not exported.is_error, exported.data
        assert Path(exported.data["index_path"]).is_file()
        assert Path(exported.data["manifest_path"]).is_file()
        assert exported.data["clips"]
        results.append({"tool": "export_critical_review", "result": exported.data})
        assert runtime["rpc"].call("status")["phase"] == "idle"
    finally:
        try:
            if toolkit is not None:
                toolkit.close()
        finally:
            for daemon in reversed(daemons):
                daemon.stop()
            (config.output_dir / "analysis-smoke.json").write_text(
                json.dumps(
                    {
                        "tools": results,
                        "all_seven_tools_completed": len(results) == 7,
                        "bridge_cleanup_complete": all(
                            d.poll() is not None for d in daemons
                        ),
                    },
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()

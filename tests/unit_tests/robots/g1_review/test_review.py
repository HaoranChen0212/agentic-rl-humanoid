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

"""Exercise bundle evidence, data boundaries, and RPent dispatch offline."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest

from robots.g1_review.episode_reader import EpisodeReader
from robots.g1_review.robot_spec import get_robot_spec, get_toolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.logging import init_output_dir


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "data"
    folder = root / "episode_0011"
    (folder / "requests").mkdir(parents=True)
    np.savez(
        folder / "requests/r1.npz",
        **{
            "observation/video/ego_view": np.full((1, 1, 4, 6, 3), 127, np.uint8),
            "observation/state/left_q": np.zeros((1, 1, 7)),
            "observation/timestamps": np.array(1700000000.5),
            "request/created_monotonic": np.array(10.0),
            "inference_started_monotonic": np.array(10.1),
            "policy_info/raw_decoded_action/sonic_token": np.ones((1, 4, 64)),
            "postprocessed_actions/sonic_token": np.full((4, 64), 2.0),
        },
    )
    events = [
        {
            "kind": "sent_frame",
            "request_key": "1:1",
            "chunk_index": 2,
            "sent_monotonic": 10.5,
            "motion_token": [3.0] * 64,
            "feedback_received_monotonic": 10.6,
            "state": {"body_q": [0.1]},
        },
        {"kind": "result_status", "request_key": "1:2", "status": "discarded_warmup"},
    ]
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    files = {
        str(p.relative_to(folder)): {
            "size": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in folder.rglob("*")
        if p.is_file()
    }
    m = {
        "schema": "g1_real_rl_episode_bundle_v1",
        "episode_id": "id-11",
        "complete": True,
        "training_ready": False,
        "training_blockers": ["low_level_consumed_command_ack_not_available"],
        "episode": {
            "outcome": "failure",
            "start_monotonic": 10.0,
            "end_monotonic": 12.0,
            "invalid_reasons": ["manual_pause"],
        },
        "requests": {"1:1": {"observation": "requests/r1.npz", "executed": True}},
        "files": files,
    }
    (folder / "episode.json").write_text(json.dumps(m))
    return root, folder, m


@pytest.fixture
def toolkit(bundle, tmp_path):
    root, _, _ = bundle
    init_output_dir(tmp_path / "output")
    args = Namespace(
        data_root=root,
        output_dir=tmp_path / "output",
        memory_dir=None,
        review_instruction="Compare evidence.",
    )
    spec = get_robot_spec()
    config = spec.parse_config(args)
    spec.prepare_memory(args, config)
    daemons, runtime = spec.init_runtime(
        args, config.output_dir, NullDashboardEventSink(), None
    )
    assert daemons == []
    assert not spec.is_real_robot
    assert "{{" not in spec.prompts.render("user", variables=config.prompt_vars)
    result = get_toolkit(
        runtime_kwargs=runtime, dashboard_events=NullDashboardEventSink(), config=config
    )
    yield result
    result.close()


def test_review_preserves_action_layers_and_clocks(toolkit):
    listed = toolkit.execute_tool("list_episodes", {})
    assert listed.data["total"] == 1
    assert listed.data["episodes"][0]["invalid_reasons"] == ["manual_pause"]
    assert (
        toolkit.execute_tool("list_episodes", {"outcome": "success"}).data["total"] == 0
    )
    inspected = toolkit.execute_tool(
        "inspect_request",
        {
            "episode": "episode_0011",
            "request_key": "1:1",
            "action_start": 2,
        },
    )
    assert not inspected.is_error
    data = inspected.data
    assert data["metadata"]["observation/timestamps"] == 1700000000.5
    assert data["metadata"]["inference_started_monotonic"] == 10.1
    assert data["actions"]["policy_info/raw_decoded_action/sonic_token"]["values"] == [
        [1.0] * 64
    ]
    assert data["actions"]["postprocessed_actions/sonic_token"]["values"] == [
        [2.0] * 64
    ]
    assert iio.imread(inspected.images[0], extension=".png").shape == (4, 6, 3)
    events = toolkit.execute_tool(
        "read_events", {"episode": "episode_0011", "request_key": "1:1"}
    )
    assert events.data["matched"] == 1
    assert events.data["events"][0]["motion_token"] == [3.0] * 64
    assert events.data["events"][0]["state"] == {"body_q": [0.1]}
    assert events.data["consumption_verified"] is False


def test_integrity_is_not_training_readiness_and_detects_corruption(bundle, toolkit):
    _, folder, _ = bundle
    result = toolkit.execute_tool("verify_episode", {"episode": "episode_0011"})
    assert result.data["manifest_files_valid"] is True
    assert result.data["training_ready"] is False
    with (folder / "events.jsonl").open("a") as stream:
        stream.write("\n")
    result = toolkit.execute_tool("verify_episode", {"episode": "episode_0011"})
    assert result.data["manifest_files_valid"] is False
    assert result.data["failures"][0]["file"] == "events.jsonl"


@pytest.mark.parametrize(
    "episode", ["../episode_0011", "/tmp/episode_0011", "episode_0011/.."]
)
def test_rejects_episode_path_escape(toolkit, episode):
    assert toolkit.execute_tool("describe_episode", {"episode": episode}).is_error


def test_rejects_symlink_and_manifest_path_escape(bundle, toolkit, tmp_path):
    root, folder, m = bundle
    (root / "episode_0022").symlink_to(tmp_path)
    assert toolkit.execute_tool(
        "describe_episode", {"episode": "episode_0022"}
    ).is_error
    m["requests"]["1:1"]["observation"] = "../outside.npz"
    (folder / "episode.json").write_text(json.dumps(m))
    assert toolkit.execute_tool(
        "inspect_request", {"episode": "episode_0011", "request_key": "1:1"}
    ).is_error


@pytest.mark.parametrize("arguments", [{"limit": 0}, {"limit": 101}, {"offset": -1}])
def test_rejects_unbounded_reads(toolkit, arguments):
    assert toolkit.execute_tool("list_episodes", arguments).is_error


def test_read_tools_do_not_mutate_source(bundle, toolkit):
    _, folder, _ = bundle
    before = {str(p): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    assert all(t.readonly for t in toolkit.list_tools())
    assert toolkit.execute_tool(
        "write_text_file", {"path": "episode.json", "text": "bad"}
    ).is_error
    toolkit.execute_tool("describe_episode", {"episode": "episode_0011"})
    result = toolkit.execute_tool(
        "finish", {"status": "completed", "summary": "Hypothesis only."}
    )
    assert result.data["_finish"]
    assert before == {str(p): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_rejects_output_inside_data_before_creating_artifacts(bundle):
    root, _, _ = bundle
    args = Namespace(
        data_root=root,
        output_dir=root / "review",
        memory_dir=None,
        review_instruction="Review",
    )
    with pytest.raises(ValueError, match="overlap"):
        get_robot_spec().parse_config(args)
    assert not (root / "review").exists()


def test_cli_saves_png_outside_data(bundle, tmp_path):
    root, _, _ = bundle
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "robots.g1_review",
            "--data-root",
            str(root),
            "--output-dir",
            str(tmp_path / "cli-output"),
            "inspect_request",
            "--arguments",
            '{"episode":"episode_0011","request_key":"1:1"}',
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    result_data = json.loads(result.stdout)
    assert len(result_data["images"]) == 1
    assert Path(result_data["images"][0]).read_bytes().startswith(b"\x89PNG")


def test_bad_schema_reported_in_episode_listing(bundle):
    root, folder, m = bundle
    m["schema"] = "unknown"
    (folder / "episode.json").write_text(json.dumps(m))
    result = EpisodeReader(root).list_episodes()
    assert result["total"] == 0
    assert result["invalid_bundle_count"] == 1


def test_event_pagination_preserves_filter_and_rejects_large_pages(toolkit):
    first = toolkit.execute_tool(
        "read_events", {"episode": "episode_0011", "kind": "all", "limit": 1}
    )
    second = toolkit.execute_tool(
        "read_events",
        {
            "episode": "episode_0011",
            "kind": "all",
            "offset": first.data["next_offset"],
            "limit": 1,
        },
    )
    assert first.data["events"][0]["kind"] == "sent_frame"
    assert second.data["events"][0]["kind"] == "result_status"
    assert second.data["next_offset"] is None
    assert toolkit.execute_tool(
        "read_events", {"episode": "episode_0011", "limit": 5}
    ).is_error


def test_inspection_rejects_out_of_range_action_window(toolkit):
    assert toolkit.execute_tool(
        "inspect_request",
        {"episode": "episode_0011", "request_key": "1:1", "action_start": 4},
    ).is_error

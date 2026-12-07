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

"""Exercise episode ownership, native outcomes, and RPC tool dispatch offline."""

from __future__ import annotations

import json
import os
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import pytest

from robots.g1_sim.config import SimConfig
from robots.g1_sim.robot_spec import get_robot_spec, get_toolkit
from robots.g1_sim.runner import EpisodeRunner
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.logging import init_output_dir


@pytest.fixture
def deployment(tmp_path):
    root = tmp_path / "zero"
    (root / "scripts").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / "checkpoint").mkdir()
    (root / "checkpoint/config.json").write_text("{}")
    (root / "configs/task1.json").write_text(json.dumps({"manifest": {"rows": 100}}))
    (root / "scripts/start_server.py").write_text(
        "import socket,sys,time,os\n"
        "from pathlib import Path\n"
        "Path('policy.pid').write_text(str(os.getpid()))\n"
        "s=socket.socket();s.bind(('127.0.0.1',int(sys.argv[sys.argv.index('--port')+1])));s.listen()\n"
        "time.sleep(60)\n"
    )
    (root / "scripts/start_client.py").write_text(
        "import csv,sys,os,time\n"
        "from pathlib import Path\n"
        "Path('sim.pid').write_text(str(os.getpid()))\n"
        "p=Path(sys.argv[sys.argv.index('--output')+1])/'sim/sim_eval';p.mkdir(parents=True)\n"
        "image=p/'first.png';image.write_bytes(b'png-test')\n"
        "row=int(sys.argv[sys.argv.index('--row-start')+1])\n"
        "d={'row_index':row,'success':False,'terminal_reason':'timeout','control_steps':2000,"
        "'first_image_path':str(image),'final_image_path':str(image)}\n"
        "with (p/'episodes.csv').open('w') as f:\n"
        " w=csv.DictWriter(f,fieldnames=list(d));w.writeheader();w.writerow(d)\n"
    )
    return root


def settings(root, **kwargs):
    return SimConfig(
        str(root), sys.executable, sys.executable, str(root / "checkpoint"), **kwargs
    )


def wait_done(runner):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        state = runner.status(wait_s=0.1)
        if state["phase"] not in {"running", "starting_policy"}:
            return state
    pytest.fail("Runner did not finish")


def assert_dead(root):
    for name in ("policy.pid", "sim.pid"):
        path = root / name
        if path.exists():
            with pytest.raises(ProcessLookupError):
                os.kill(int(path.read_text()), 0)


@pytest.mark.parametrize("success", [False, True])
def test_completion_is_not_success_and_frames_have_provenance(
    deployment, tmp_path, success
):
    if success:
        script = deployment / "scripts/start_client.py"
        script.write_text(
            script.read_text()
            .replace("\x27success\x27:False", "\x27success\x27:True")
            .replace(
                "\x27terminal_reason\x27:\x27timeout\x27",
                "\x27terminal_reason\x27:\x27success\x27",
            )
        )
    runner = EpisodeRunner(settings(deployment), tmp_path / "out")
    try:
        assert not runner.observation()["available"]
        runner.start(9)
        result = wait_done(runner)
        assert result["phase"] == "completed"
        assert result["native_success"] is success
        assert result["episode"]["terminal_reason"] == (
            "success" if success else "timeout"
        )
        assert result["cleanup_complete"]
        assert runner.observation("first")["source"] == "saved_episode_frame"
        assert (
            json.loads((Path(result["output_dir"]) / "status.json").read_text())
            == result
        )
        assert_dead(deployment)
    finally:
        runner.close()


@pytest.mark.parametrize("mode", ["stop", "timeout", "client_error", "policy_error"])
def test_cleanup_and_unknown_outcomes(deployment, tmp_path, mode):
    if mode == "policy_error":
        (deployment / "scripts/start_server.py").write_text("raise SystemExit(7)")
    else:
        (deployment / "scripts/start_client.py").write_text(
            "raise SystemExit(8)"
            if mode == "client_error"
            else "import time;time.sleep(60)"
        )
    runner = EpisodeRunner(settings(deployment, timeout_s=1), tmp_path / "out")
    try:
        runner.start(0)
        if mode == "stop":
            runner.stop()
        result = wait_done(runner)
        expected = {"stop": "stopped", "timeout": "timed_out"}.get(mode, "error")
        assert result["phase"] == expected
        if expected == "error":
            assert result["failure_detail"]
        assert result["native_success"] is None
        assert result["cleanup_complete"]
        assert_dead(deployment)
    finally:
        runner.close()


def test_invalid_row_and_budget_are_enforced(deployment, tmp_path):
    runner = EpisodeRunner(settings(deployment, max_episodes=1), tmp_path / "out")
    try:
        with pytest.raises(ValueError, match="Manifest row"):
            runner.start(100)
        runner.start(0)
        with pytest.raises(ValueError, match="already running"):
            runner.start(1)
        wait_done(runner)
        with pytest.raises(ValueError, match="budget"):
            runner.start(1)
    finally:
        runner.close()
    with pytest.raises(ValueError, match="closed"):
        runner.start(0)


def test_rpc_tools_capture_state_and_cleanup(deployment, tmp_path):
    spec = get_robot_spec()
    parser = ArgumentParser()
    spec.add_cli_args(parser, False)
    parser.add_argument("--output-dir")
    parser.add_argument("--memory-dir")
    args = parser.parse_args(
        [
            "--zerohlm-root",
            str(deployment),
            "--sim-python",
            sys.executable,
            "--policy-python",
            sys.executable,
            "--checkpoint",
            str(deployment / "checkpoint"),
            "--output-dir",
            str(tmp_path / "session"),
        ]
    )
    config = spec.parse_config(args)
    init_output_dir(config.output_dir)
    spec.prepare_memory(args, config)
    sink = NullDashboardEventSink()
    daemons, runtime = spec.init_runtime(args, config.output_dir, sink, None)
    toolkit = get_toolkit(runtime_kwargs=runtime, dashboard_events=sink, config=config)
    try:
        assert {t.name for t in toolkit.list_tools()} == {
            "read_text_file",
            "write_text_file",
            "list_dir",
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
            "get_tool_contract",
            "measure_task1_repair_state",
            "measure_task1_motion_window",
            "review_task1_repair_sequence",
            "review_intervention_attempt",
            "find_intervention_experience",
            "judge_critical_regions",
            "export_critical_review",
            "start_rollout",
            "get_rollout_status",
            "stop_rollout",
            "observe",
            "finish",
        }
        result = toolkit.execute_tool("start_rollout", {"row": 9})
        assert not result.is_error, result.data
        result = toolkit.execute_tool("get_rollout_status", {"wait_s": 10.0})
        assert result.data["phase"] == "completed", result.data
        assert not toolkit.solved()
        assert toolkit.execute_tool("observe", {}).images == [b"png-test"]
        result = toolkit.execute_tool("finish", {"summary": "Native timeout"})
        assert result.data["_finish"]
        assert result.data["native_success"] is False
        assert len(toolkit.state.records()) == 2
    finally:
        toolkit.close()
        for daemon in reversed(daemons):
            daemon.stop()
    assert all(d.poll() is not None for d in daemons)
    assert_dead(deployment)


def test_parent_watch_stops_active_episode(deployment, tmp_path):
    (deployment / "scripts/start_client.py").write_text("import time;time.sleep(60)")
    spec = get_robot_spec()
    parser = ArgumentParser()
    spec.add_cli_args(parser, False)
    parser.add_argument("--output-dir")
    parser.add_argument("--memory-dir")
    args = parser.parse_args(
        [
            "--zerohlm-root",
            str(deployment),
            "--sim-python",
            sys.executable,
            "--policy-python",
            sys.executable,
            "--checkpoint",
            str(deployment / "checkpoint"),
            "--output-dir",
            str(tmp_path / "parent-loss"),
        ]
    )
    config = spec.parse_config(args)
    init_output_dir(config.output_dir)
    sink = NullDashboardEventSink()
    daemons, runtime = spec.init_runtime(args, config.output_dir, sink, None)
    try:
        result = runtime["rpc"].call("start", kwargs={"row": 0})
        assert result["phase"] == "starting_policy"
    finally:
        for daemon in reversed(daemons):
            daemon.stop()
    state = json.loads(
        (config.output_dir / "episodes/episode_0001/status.json").read_text()
    )
    assert state["phase"] == "stopped"
    assert state["cleanup_complete"]
    assert state["native_success"] is None
    assert_dead(deployment)


@pytest.mark.parametrize("custom_memory", [False, True])
def test_memory_selection_persists_across_sessions(deployment, tmp_path, custom_memory):
    spec = get_robot_spec()
    parser = ArgumentParser()
    spec.add_cli_args(parser, False)
    parser.add_argument("--output-dir")
    parser.add_argument("--memory-dir")
    shared = tmp_path / "shared-memory"
    for run in ("first", "second"):
        output = tmp_path / run
        argv = [
            "--zerohlm-root",
            str(deployment),
            "--sim-python",
            sys.executable,
            "--policy-python",
            sys.executable,
            "--checkpoint",
            str(deployment / "checkpoint"),
            "--output-dir",
            str(output),
        ]
        if custom_memory:
            argv += ["--memory-dir", str(shared)]
        args = parser.parse_args(argv)
        config = spec.parse_config(args)
        expected = shared if custom_memory else output / "memory"
        assert config.prompt_vars["memory_dir"] == str(expected)
        spec.prepare_memory(args, config)
        if run == "first" or not custom_memory:
            (expected / "MEMORY.md").write_text(
                "# Task1 evidence\nStrict success: 3/10 in sample 9.\n"
            )
        init_output_dir(output)

        class NoSimulator:
            def call(self, method, **kwargs):
                assert method == "stop", "Memory review must not control the simulator"
                return {}

        toolkit = get_toolkit(
            runtime_kwargs={"rpc": NoSimulator()},
            dashboard_events=NullDashboardEventSink(),
            config=config,
        )
        try:
            result = toolkit.execute_tool(
                "read_text_file", {"path": str(expected / "MEMORY.md")}
            )
            assert not result.is_error, result.data
            assert "3/10" in result.data["content"]
            prompt = spec.prompts.render("system", variables=config.prompt_vars)
            assert str(expected / "MEMORY.md") in prompt
            denied = toolkit.execute_tool(
                "write_text_file",
                {"path": str(expected / "MEMORY.md"), "content": "overwrite"},
            )
            assert denied.is_error
            assert "3/10" in (expected / "MEMORY.md").read_text()
        finally:
            toolkit.close()


def test_balance_assets_reject_lfs_pointers_before_launch(deployment):
    from robots.g1_sim.root_motion import ASSET_FILES

    assets = deployment / "assets"
    for name in ASSET_FILES:
        path = assets / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"real resource fixture")
    (assets / ASSET_FILES[2]).write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 100\n"
    )
    urdf = deployment / "robot.urdf"
    urdf.write_text("<robot/>")
    config = settings(
        deployment, interactive=True, urdf=str(urdf), walk_assets=str(assets)
    )
    with pytest.raises(ValueError, match="Git LFS pointer"):
        config.validate()


@pytest.mark.parametrize("mode", ["online", "frozen", "off"])
def test_eef_experience_cli_binds_persistent_store_to_worker_config(
    deployment, tmp_path, mode
):
    spec = get_robot_spec()
    parser = ArgumentParser()
    spec.add_cli_args(parser, False)
    parser.add_argument("--output-dir")
    parser.add_argument("--memory-dir")
    arguments = [
        "--zerohlm-root",
        str(deployment),
        "--sim-python",
        sys.executable,
        "--policy-python",
        sys.executable,
        "--checkpoint",
        str(deployment / "checkpoint"),
        "--output-dir",
        str(tmp_path / "run"),
        "--memory-dir",
        str(tmp_path / "memory"),
        "--sim-eef-experience-mode",
        mode,
    ]
    config = spec.parse_config(parser.parse_args(arguments))
    settings = config.task_desc["deployment"]
    assert settings["eef_experience_mode"] == mode
    assert settings["eef_experience_path"] == str(
        tmp_path / "memory/_internal/eef-responses.sqlite3"
    )
    explicit = tmp_path / "fixed.sqlite3"
    config = spec.parse_config(
        parser.parse_args([*arguments, "--sim-eef-experience-path", str(explicit)])
    )
    assert config.task_desc["deployment"]["eef_experience_path"] == str(explicit)

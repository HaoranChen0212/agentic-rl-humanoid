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

"""Lossless input evidence at the external policy-client boundary."""

import json

import numpy as np
import pytest
from PIL import Image

from robots.g1_sim.policy_inputs import PolicyInputRecorder, read_policy_input


class InferenceClient:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def get_action(self, observation, options=None):
        self.calls.append((observation, options))
        if self.error is not None:
            raise self.error
        return self.result


@pytest.fixture
def observation():
    return {
        "video": {
            "ego_view": np.arange(2 * 2 * 6 * 8 * 3, dtype=np.uint8).reshape(
                2, 2, 6, 8, 3
            )[:, :, ::2, ::2]
        },
        "state": {"waist": np.array([[[0.1, 0.2, 0.3]]], dtype=np.float32)},
        "language": {"task": [["Pick up the banana"]]},
    }


def test_records_exact_pixels_numeric_state_and_preserves_transport_objects(
    tmp_path, observation
):
    answer = ({"action": np.zeros((1, 16, 4), dtype=np.float32)}, {"source": "server"})
    options = {"seed": 3}
    client = InferenceClient(answer)
    recorder = PolicyInputRecorder(client, tmp_path / "query", {"control_step": 480})
    video_before = observation["video"]["ego_view"].copy()
    assert recorder.get_action(observation, options) is answer
    assert client.calls[0][0] is observation and client.calls[0][1] is options
    np.testing.assert_array_equal(observation["video"]["ego_view"], video_before)
    report = read_policy_input(tmp_path / "query")
    assert (
        report["status"] == "returned"
        and report["server_preprocessing"] == "not_recorded"
    )
    assert report["context"]["control_step"] == 480
    images = report["video"]["ego_view"]["frames"]
    assert len(images) == 4
    for image in images:
        np.testing.assert_array_equal(
            np.array(Image.open(image["path"])),
            video_before[image["batch"], image["time"]],
        )
    with np.load(tmp_path / "query/state.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(
            arrays["state_000"], observation["state"]["waist"]
        )
    assert report["state"]["waist"]["dtype"] == np.dtype(np.float32).str


def test_client_failure_keeps_input_and_propagates_original_exception(
    tmp_path, observation
):
    error = TimeoutError("No policy response")
    client = InferenceClient(error=error)
    with pytest.raises(TimeoutError) as caught:
        PolicyInputRecorder(client, tmp_path / "query", {}).get_action(observation)
    assert caught.value is error and len(client.calls) == 1
    report = read_policy_input(tmp_path / "query")
    assert report["status"] == "client_error"
    assert report["error_type"] == "TimeoutError"
    assert report["server_received"] == "not_verified"


def test_existing_record_is_not_overwritten_or_sent_again(tmp_path, observation):
    client = InferenceClient()
    recorder = PolicyInputRecorder(client, tmp_path / "query", {})
    recorder.get_action(observation)
    before = (tmp_path / "query/request.json").read_bytes()
    with pytest.raises(FileExistsError):
        recorder.get_action(observation)
    assert (
        len(client.calls) == 1
        and (tmp_path / "query/request.json").read_bytes() == before
    )


@pytest.mark.parametrize("bad_input", ["float_video", "wrong_shape", "nonfinite_state"])
def test_invalid_recording_payload_fails_before_inference(
    tmp_path, observation, bad_input
):
    if bad_input == "float_video":
        observation["video"]["ego_view"] = observation["video"]["ego_view"].astype(
            float
        )
    elif bad_input == "wrong_shape":
        observation["video"]["ego_view"] = observation["video"]["ego_view"][0]
    else:
        observation["state"]["waist"][0, 0, 0] = np.nan
    client = InferenceClient()
    with pytest.raises(ValueError):
        PolicyInputRecorder(client, tmp_path / "query", {}).get_action(observation)
    assert not client.calls


@pytest.mark.parametrize("changed_file", ["png", "npz"])
def test_changed_evidence_is_rejected(tmp_path, observation, changed_file):
    PolicyInputRecorder(InferenceClient(), tmp_path / "query", {}).get_action(
        observation
    )
    path = (
        next((tmp_path / "query").glob("*.png"))
        if changed_file == "png"
        else tmp_path / "query/state.npz"
    )
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="unchanged"):
        read_policy_input(tmp_path / "query")


def test_language_and_options_are_frozen_before_client_call(tmp_path, observation):
    class MutatingClient:
        def get_action(self, observation, options=None):
            observation["language"]["task"][0][0] = "changed"
            options["seed"] = 99
            return 5

    assert (
        PolicyInputRecorder(MutatingClient(), tmp_path / "query", {}).get_action(
            observation, {"seed": 3}
        )
        == 5
    )
    report = read_policy_input(tmp_path / "query")
    assert report["language"]["task"] == [["Pick up the banana"]]
    assert report["options"]["seed"] == 3


def test_missing_video_frame_and_escaped_path_are_rejected(tmp_path, observation):
    PolicyInputRecorder(InferenceClient(), tmp_path / "query", {}).get_action(
        observation
    )
    path = tmp_path / "query/request.json"
    original = json.loads(path.read_text())
    changed = json.loads(path.read_text())
    changed["video"]["ego_view"]["frames"].pop()
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="all saved RGB"):
        read_policy_input(tmp_path / "query")
    original["video"]["ego_view"]["frames"][0]["path"] = "../external.png"
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="within"):
        read_policy_input(tmp_path / "query")

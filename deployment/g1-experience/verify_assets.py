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

"""Verify the external transfer payload before starting collection."""

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    """Check every payload file's size and SHA-256 against its transfer manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schema"] != "g1_experience_transfer_v1":
        parser.error("Expected g1_experience_transfer_v1")
    for entry in manifest["files"]:
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root):
            parser.error(f"Expected a payload-relative path: {entry['path']}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if (
            path.stat().st_size != entry["bytes"]
            or digest.hexdigest() != entry["sha256"]
        ):
            parser.error(f"Payload checksum mismatch: {entry['path']}")
    parser.exit(
        message=f"Verified {len(manifest['files'])} files, {manifest['bytes']} bytes\n"
    )


if __name__ == "__main__":
    main()

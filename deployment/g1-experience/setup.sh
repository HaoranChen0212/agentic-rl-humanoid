#!/usr/bin/env bash
set -euo pipefail
kit=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$kit/../.." && pwd)
mode=${1:?Usage: setup.sh sources|envs ROOT}
station_root=$(realpath -m "${2:?Set the station root containing RPent}")

checkout() {
  local name=$1 url=$2 revision=$3 patch=$4
  if [[ ! -d "$station_root/$name/.git" ]]; then
    git clone --filter=blob:none "$url" "$station_root/$name"
    git -C "$station_root/$name" checkout --detach "$revision"
  fi
  [[ $(git -C "$station_root/$name" rev-parse HEAD) == "$revision" ]] || {
    echo "Expected $name at $revision; existing checkout preserved" >&2; exit 2;
  }
  if git -C "$station_root/$name" apply --check "$patch" 2>/dev/null; then
    git -C "$station_root/$name" apply "$patch"
  else
    git -C "$station_root/$name" apply --reverse --check "$patch"
  fi
}

case "$mode" in
  sources)
    mkdir -p "$station_root"
    checkout Zero-HLM https://github.com/BIGAI-General-Vision-Lab/Zero-HLM.git b481409f2cd62690ca50ea408d2f56924cb17a1f "$kit/zero-hlm-deployed.patch"
    checkout IsaacLab https://github.com/isaac-sim/IsaacLab.git 37ddf626871758333d6ed89cf64ad702aef127d0 "$kit/isaaclab-deployed.patch"
    ;;
  envs)
    : "${CUDA_HOME:?Set CUDA_HOME to the CUDA 12.8 toolkit directory}"
    [[ -x "$CUDA_HOME/bin/nvcc" ]] || { echo 'CUDA_HOME/bin/nvcc is missing' >&2; exit 2; }
    "$CUDA_HOME/bin/nvcc" --version | grep -q 'release 12.8' || { echo 'Expected CUDA Toolkit 12.8' >&2; exit 2; }
    for program in python3.11 g++ ffmpeg ffprobe; do command -v "$program" >/dev/null; done
    python3.11 -m venv "$repo/.venv"
    python3.11 -m venv "$station_root/envs/zerohlm-sim"
    python3.11 -m venv "$station_root/envs/zerohlm-policy"
    sim="$station_root/envs/zerohlm-sim/bin/python"
    policy="$station_root/envs/zerohlm-policy/bin/python"
    # The inventories reproduce the deployed environments, including their complete
    # installed dependency sets. Keep the two CUDA runtimes in separate environments.
    "$repo/.venv/bin/python" -m pip install --no-deps -r "$kit/rpent-requirements.txt"
    "$repo/.venv/bin/python" -m pip install --no-deps -e "$repo"
    "$sim" -m pip install --upgrade pip==26.2.2
    "$sim" -m pip install --no-deps --build-constraint "$kit/build-constraints.txt" --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu128 -r "$kit/sim-requirements.txt"
    "$policy" -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu128 -r "$kit/policy-requirements.txt"
    "$sim" -m pip install --no-deps -e "$station_root/IsaacLab/source/isaaclab"
    "$sim" -m pip install --no-deps -e "$station_root/Zero-HLM"
    "$sim" -m pip install --no-deps --no-build-isolation "$station_root/Zero-HLM/third_party/diff-surfel-rasterization" "$station_root/Zero-HLM/third_party/simple-knn"
    "$policy" "$station_root/Zero-HLM/scripts/setup_groot.py" --python "$policy" --check
    "$sim" -c 'import torch, pinocchio, pink, onnxruntime, diff_surfel_rasterization, simple_knn._C; print("simulator dependencies imported")'
    ;;
  *) echo 'Expected sources or envs' >&2; exit 2 ;;
esac

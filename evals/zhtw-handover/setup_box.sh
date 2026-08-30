#!/usr/bin/env bash
set -uo pipefail
step(){ echo; echo "===== [$(date -u +%H:%M:%S)] $* ====="; }
die(){ echo "FAILED: $*"; echo SETUP_FAILED; exit 1; }
step system; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq --no-install-recommends \
  git build-essential cmake ninja-build python3 python3-pip libcurl4-openssl-dev ca-certificates curl || die apt
pip install -q huggingface_hub opencc-python-reimplemented || die pip
step "build llama.cpp sm_120"
cd /root; [ -d llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp.git || die clone
cd llama.cpp; echo "llama.cpp @ $(git rev-parse --short HEAD)"
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_CURL=ON >/dev/null || die cmake
cmake --build build -j --target llama-server >/dev/null || die build
step "download 3 GGUFs (~48 GB)"
python3 - <<'PY' || exit 1
from huggingface_hub import hf_hub_download
for repo, fn in [
  ("unsloth/gemma-4-26B-A4B-it-qat-GGUF","gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"),
  ("unsloth/medgemma-27b-it-GGUF","medgemma-27b-it-Q4_K_M.gguf"),
  ("unsloth/gemma-3-27b-it-GGUF","gemma-3-27b-it-Q4_K_M.gguf")]:
    print(hf_hub_download(repo, fn, local_dir="/root/models"))
PY
ls -la /root/models/*.gguf | awk '{printf "%.2f GB  %s\n", $5/1e9, $9}'
step "build cases"; python3 /root/build_cases.py || die cases
df -h / | tail -1
echo; echo SETUP_OK

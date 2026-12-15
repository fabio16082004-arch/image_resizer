#!/usr/bin/env bash
# Setup and build on a RunPod pod (runs as root). Run from the project root: ./setup_runpod.sh
set -euo pipefail

# CUDA toolkit may be installed but not on PATH.
export PATH=/usr/local/cuda/bin:$PATH

apt-get update
apt-get install -y libopencv-dev cmake

# Check GPU and CUDA toolkit.
nvidia-smi
if ! command -v nvcc > /dev/null; then
    echo "nvcc not found: install the CUDA toolkit (e.g. apt-get install -y cuda-toolkit-12-8)"
    exit 1
fi
nvcc --version

# Save the hardware info for the report.
mkdir -p results
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv > results/hardware.txt
lscpu >> results/hardware.txt

# Configure and build in Release for the GPU of this machine.
cmake -S . -B cmake-build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build cmake-build-release -j

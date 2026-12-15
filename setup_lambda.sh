#!/usr/bin/env bash
# Setup and build on a Lambda instance. Run from the project root: ./setup_lambda.sh
set -euo pipefail

sudo apt-get update
sudo apt-get install -y libopencv-dev cmake

# Check GPU and CUDA toolkit.
nvidia-smi
nvcc --version

# Save the hardware info for the report.
mkdir -p results
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv > results/hardware.txt
lscpu >> results/hardware.txt

# Configure and build in Release for the GPU of this machine.
cmake -S . -B cmake-build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build cmake-build-release -j

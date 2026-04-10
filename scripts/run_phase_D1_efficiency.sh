#!/bin/bash
set -e

echo "=================================================="
echo "  Phase D1: Efficiency Profiling"
echo "  MACs, latency, peak memory for all configs"
echo "=================================================="

mamba run -n spectralnet_310 python src/profile_model.py --device cuda

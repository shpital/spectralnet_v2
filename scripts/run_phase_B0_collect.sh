#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Stage B0: Collect Results"
echo "  Gathering multi-seed results for B0 configs"
echo "=================================================="

mamba run -n spectralnet_310 python src/collect_b0_results.py

echo ""
echo "=================================================="
echo "  Results collected. See results/summary/B0_summary.json"
echo "=================================================="

#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Stage B4: Collect Results"
echo "  Gathering multi-seed results for B4 configs"
echo "=================================================="

mamba run -n spectralnet_310 python src/collect_b4_results.py

echo ""
echo "=================================================="
echo "  Results collected. See results/summary/B4_summary.json"
echo "=================================================="

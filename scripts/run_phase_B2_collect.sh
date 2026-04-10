#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Stage B2: Collect Results"
echo "  Gathering results for B2 spatial ablation"
echo "=================================================="

mamba run -n spectralnet_310 python src/collect_b2_results.py

echo ""
echo "=================================================="
echo "  Results collected. See results/summary/B2_summary.json"
echo "=================================================="

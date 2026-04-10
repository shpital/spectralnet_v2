#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Stage B3: Collect Results"
echo "  Gathering results for B3 stability probe"
echo "=================================================="

mamba run -n spectralnet_310 python src/collect_b3_results.py

echo ""
echo "=================================================="
echo "  Results collected. See results/summary/B3_summary.json"
echo "=================================================="

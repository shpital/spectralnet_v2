#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Stage B1: Collect Results"
echo "  Gathering results for B1 rank ablation"
echo "=================================================="

mamba run -n spectralnet_310 python src/collect_b1_results.py

echo ""
echo "=================================================="
echo "  Results collected. See results/summary/B1_summary.json"
echo "=================================================="

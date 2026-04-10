#!/bin/bash
set -e

echo "=================================================="
echo "  Stage C5: Collect Multi-Seed Results"
echo "  Gathering results for 2D Darcy multi-seed runs"
echo "=================================================="

mamba run -n spectralnet_310 python src/collect_c5_results.py

echo ""
echo "=================================================="
echo "  Collection complete. See results/summary/C5_summary.json"
echo "=================================================="

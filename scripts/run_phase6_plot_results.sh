#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Phase 6: Plot Results & Review"
echo "  Generating summary plots from experiment results"
echo "=================================================="

mamba run -n spectralnet_310 python src/plot_results.py

echo ""
echo "=================================================="
echo "  Phase 6 completed."
echo "=================================================="

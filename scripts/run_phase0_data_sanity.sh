#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Phase 0: Data Sanity Check"
echo "  Checking shapes, NaNs, and generating plots"
echo "=================================================="

mamba run -n spectralnet_310 python src/data_sanity.py

echo ""
echo "=================================================="
echo "  Phase 0 completed."
echo "=================================================="

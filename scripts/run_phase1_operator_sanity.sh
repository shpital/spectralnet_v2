#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Phase 1: Operator Sanity Check"
echo "  Checking shapes, gradients, NaNs, and real-valued outputs"
echo "=================================================="

mamba run -n spectralnet_310 python src/operator_sanity.py

echo ""
echo "=================================================="
echo "  Phase 1 completed."
echo "=================================================="

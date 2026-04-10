#!/bin/bash
set -e

echo "=================================================="
echo "  Phase D0: Collecting 1D multi-seed results"
echo "=================================================="

mamba run -n spectralnet_310 python src/collect_d0_results.py

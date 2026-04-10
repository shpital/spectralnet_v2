#!/bin/bash
set -e

echo "=================================================="
echo "  Phase D2: Collecting FNO baseline results"
echo "=================================================="

mamba run -n spectralnet_310 python src/collect_d2_fno_results.py

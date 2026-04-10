#!/bin/bash
set -e

echo "=================================================="
echo "  Stage C1.5: Tiny 2D Overfit Sanity Check"
echo "  (Testing 16 samples for gradient/NaN issues)"
echo "=================================================="

mamba run -n spectralnet_310 python src/tiny_overfit_2d.py

echo "Done."

#!/bin/bash
set -e

echo "=================================================="
echo "  Stage C0: Generating 2D Darcy Flow Dataset"
echo "  (1200 samples total: 1000 train, 200 test)"
echo "=================================================="

mkdir -p data
mamba run -n spectralnet_310 python src/darcy_data_gen.py \
    --num_samples 1200 \
    --resolution 64 \
    --output_path data/darcy_2d_full.npz

echo "Done. Dataset saved to data/darcy_2d_full.npz"

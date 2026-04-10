#!/bin/bash
set -e

SEED=42

echo "=================================================="
echo "  Stage C3: Mechanistic Verification in 2D"
echo "  Priority 1: F_circ_S vs pure_spectral"
echo "=================================================="

# 1. Baseline (already run in C2, but we can re-run or just rely on C2 logs)
# We'll run it again just to be safe and have everything in one C3 folder, 
# or we can just run the pure_spectral and compare. Let's just run pure_spectral.

echo "Running pure_spectral (rank=4, N=8, constrain_lambda=true)..."
mamba run -n spectralnet_310 python src/train_hydra_2d.py \
    name="C3_pure_spectral_seed${SEED}" \
    seed=${SEED} \
    dataset=darcy2d \
    model.order="pure_spectral" \
    model.hidden_channels=64 \
    +model.modes1=16 \
    +model.modes2=16 \
    model.num_steps=8 \
    model.num_blocks=4 \
    model.rank=4 \
    model.spatial_type="remizov" \
    model.constrain_lambda=true \
    training.epochs=200 \
    training.batch_size=32

echo "Done. Check results/C3_pure_spectral_seed${SEED}/results.json"

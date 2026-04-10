#!/bin/bash
set -e

SEED=42

echo "=================================================="
echo "  Stage C2: Baseline 2D Training"
echo "  Configuration: F_circ_S, rank=4, remizov, N=8"
echo "  Dataset: Darcy Flow 2D (1000 train, 200 test)"
echo "=================================================="

mamba run -n spectralnet_310 python src/train_hydra_2d.py \
    name="C2_baseline_seed${SEED}" \
    seed=${SEED} \
    dataset=darcy2d \
    model.order="F_circ_S" \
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

echo "Done. Check results/C2_baseline_seed${SEED}/results.json"

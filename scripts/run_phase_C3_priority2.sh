#!/bin/bash
set -e

SEED=42

echo "=================================================="
echo "  Stage C3: Mechanistic Verification in 2D"
echo "  Priority 2: Depth (N=4 vs N=8)"
echo "  (We already have N=8 from C2: ~0.0608)"
echo "=================================================="

echo "Running F_circ_S (rank=4, N=4, constrain_lambda=true)..."
mamba run -n spectralnet_310 python src/train_hydra_2d.py \
    name="C3_depth_N4_seed${SEED}" \
    seed=${SEED} \
    dataset=darcy2d \
    model.order="F_circ_S" \
    model.hidden_channels=64 \
    +model.modes1=16 \
    +model.modes2=16 \
    model.num_steps=4 \
    model.num_blocks=4 \
    model.rank=4 \
    model.spatial_type="remizov" \
    model.constrain_lambda=true \
    training.epochs=200 \
    training.batch_size=32

echo "Done. Check results/C3_depth_N4_seed${SEED}/results.json"

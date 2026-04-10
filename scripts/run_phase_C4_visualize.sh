#!/bin/bash
set -e

SEED=42

echo "=================================================="
echo "  Stage C: Visualizing 2D Results (C5 multi-seed winner)"
echo "  Best config: F∘S, remizov 5x5, rank=4, N=8"
echo "=================================================="

# Visualize the best model (remizov 5x5, from C5 multi-seed)
mamba run -n spectralnet_310 python src/plot_2d_results.py \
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
    +run_dir="results/C5_remizov_N8_seed42"

echo "Copying prediction_map to doc/figures and arxiv/figures..."
cp results/C5_remizov_N8_seed42/prediction_map.png doc/figures/prediction_map.png
cp results/C5_remizov_N8_seed42/prediction_map.png spectralnet_v2_arxiv/figures/prediction_map.png

echo "Done. Check results/C5_remizov_N8_seed42/prediction_map.png"

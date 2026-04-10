#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Stage B3: Minimal stability refinements (Probe N=16)"
echo "  Testing N=16 with constrain_lambda"
echo "  Baseline: F_circ_S, rank=4, remizov, K=4"
echo "=================================================="

# 1. N=16, constrained lambda
echo ""
echo "========== N=16, Constrained Lambda =========="
mamba run -n spectralnet_310 python src/train_hydra.py \
    name="B3_probe_N16_constrain_lambda" \
    model.order="F_circ_S" \
    model.hidden_channels=64 \
    model.num_steps=16 \
    model.num_blocks=4 \
    model.rank=4 \
    model.spatial_type="remizov" \
    model.constrain_lambda=true \
    training.epochs=200 \
    training.batch_size=64

echo ""
echo "=================================================="
echo "  Stage B3 probe N=16 completed."
echo "  To collect results, run:"
echo "  ./scripts/run_phase_B3_collect.sh"
echo "=================================================="

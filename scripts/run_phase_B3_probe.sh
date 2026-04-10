#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Stage B3: Minimal stability refinements (Probe)"
echo "  Testing N=8 with and without stabilizers"
echo "  Baseline: F_circ_S, rank=4, remizov, K=4"
echo "=================================================="

# 1. N=8, no stabilizers
echo ""
echo "========== N=8, No Stabilizers =========="
mamba run -n spectralnet_310 python src/train_hydra.py \
    name="B3_probe_N8_none" \
    model.order="F_circ_S" \
    model.hidden_channels=64 \
    model.num_steps=8 \
    model.num_blocks=4 \
    model.rank=4 \
    model.spatial_type="remizov" \
    training.epochs=200 \
    training.batch_size=64

# 2. N=8, constrained lambda
echo ""
echo "========== N=8, Constrained Lambda =========="
mamba run -n spectralnet_310 python src/train_hydra.py \
    name="B3_probe_N8_constrain_lambda" \
    model.order="F_circ_S" \
    model.hidden_channels=64 \
    model.num_steps=8 \
    model.num_blocks=4 \
    model.rank=4 \
    model.spatial_type="remizov" \
    model.constrain_lambda=true \
    training.epochs=200 \
    training.batch_size=64

# 3. N=8, weak trajectory damping
echo ""
echo "========== N=8, Weak Trajectory Damping =========="
mamba run -n spectralnet_310 python src/train_hydra.py \
    name="B3_probe_N8_damping" \
    model.order="F_circ_S" \
    model.hidden_channels=64 \
    model.num_steps=8 \
    model.num_blocks=4 \
    model.rank=4 \
    model.spatial_type="remizov" \
    model.trajectory_damping=true \
    training.epochs=200 \
    training.batch_size=64

echo ""
echo "=================================================="
echo "  Stage B3 probe completed."
echo "  To collect results, run:"
echo "  ./scripts/run_phase_B3_collect.sh"
echo "=================================================="

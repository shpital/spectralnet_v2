#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Phase 5: Sensitivity Study"
echo "  Testing depth N and blocks K for S_circ_F"
echo "=================================================="

# Sweep N
N_VALUES=(4 16)
for N in "${N_VALUES[@]}"; do
    echo ""
    echo "========== S_circ_F, N=$N =========="

    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="full_S_circ_F_N${N}" \
        model.order="S_circ_F" \
        model.num_steps=${N} \
        model.hidden_channels=64 \
        model.num_blocks=2 \
        training.epochs=200 \
        training.batch_size=64

    echo "  ✅ N=$N completed"
done

# Sweep K
K_VALUES=(1 4)
for K in "${K_VALUES[@]}"; do
    echo ""
    echo "========== S_circ_F, K=$K =========="

    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="full_S_circ_F_K${K}" \
        model.order="S_circ_F" \
        model.num_steps=8 \
        model.hidden_channels=64 \
        model.num_blocks=${K} \
        training.epochs=200 \
        training.batch_size=64

    echo "  ✅ K=$K completed"
done

echo ""
echo "=================================================="
echo "  Phase 5 completed."
echo "=================================================="

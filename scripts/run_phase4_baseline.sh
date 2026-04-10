#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Phase 4: Baseline Sweep"
echo "  Testing pure_spatial, pure_spectral, S_circ_F, F_circ_S"
echo "  on full dataset for 200 epochs"
echo "=================================================="

ORDERS=("pure_spatial" "pure_spectral" "S_circ_F" "F_circ_S")

for ORDER in "${ORDERS[@]}"; do
    echo ""
    echo "========== $ORDER =========="

    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="full_${ORDER}" \
        model.order=${ORDER} \
        model.hidden_channels=64 \
        model.num_steps=8 \
        model.num_blocks=2 \
        training.epochs=200 \
        training.batch_size=64

    echo "  ✅ ${ORDER} completed"
done

echo ""
echo "=================================================="
echo "  Phase 4 completed."
echo "=================================================="

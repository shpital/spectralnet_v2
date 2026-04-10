#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Phase 2: Tiny Overfit"
echo "  Testing pure_spatial, pure_spectral, S_circ_F, F_circ_S"
echo "  using a tiny subset of data (32 samples)"
echo "=================================================="

ORDERS=("pure_spatial" "pure_spectral" "S_circ_F" "F_circ_S")

for ORDER in "${ORDERS[@]}"; do
    echo ""
    echo "========== $ORDER =========="

    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="tiny_overfit_${ORDER}" \
        model.order=${ORDER} \
        model.hidden_channels=32 \
        model.num_steps=4 \
        model.num_blocks=1 \
        training.epochs=50 \
        training.batch_size=8 \
        +dataset.tiny_subset=true

    echo "  ✅ ${ORDER} completed"
done

echo ""
echo "=================================================="
echo "  Phase 2 completed."
echo "=================================================="

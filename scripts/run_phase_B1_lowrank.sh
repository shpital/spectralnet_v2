#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Stage B1: Low-rank spectral correction"
echo "  Testing rank 0, 2, 4, 8 on pure_spectral, S_circ_F, F_circ_S"
echo "  New Baseline: strict diagonal pure_spectral rank 0"
echo "=================================================="

RANKS=(0 2 4 8)
ORDERS=("pure_spectral" "S_circ_F" "F_circ_S")

for RANK in "${RANKS[@]}"; do
    for ORDER in "${ORDERS[@]}"; do
        echo ""
        echo "========== ORDER: $ORDER | RANK: $RANK =========="

        mamba run -n spectralnet_310 python src/train_hydra.py \
            name="B1_${ORDER}_rank${RANK}" \
            model.order="${ORDER}" \
            model.hidden_channels=64 \
            model.num_steps=4 \
            model.num_blocks=4 \
            model.rank=${RANK} \
            training.epochs=200 \
            training.batch_size=64

        echo "  ✅ ${ORDER} RANK $RANK completed"
    done
done

echo ""
echo "=================================================="
echo "  Stage B1 training completed."
echo "  To collect results, run:"
echo "  ./scripts/run_phase_B1_collect.sh"
echo "=================================================="

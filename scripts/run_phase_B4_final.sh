#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Stage B4: Final Multi-Seed Confirmation"
echo "  Testing best B2 (N=4, no stabilizer) vs best B3 (N=8, constrain_lambda)"
echo "  Optional historical check: N=16, constrain_lambda"
echo "  Seeds: 42, 123, 777"
echo "=================================================="

SEEDS=(42 123 777)

for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "========== SEED: $SEED =========="

    # 1. Best B2 (N=4, no stabilizer)
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="B4_best_B2_seed${SEED}" \
        seed=${SEED} \
        model.order="F_circ_S" \
        model.hidden_channels=64 \
        model.num_steps=4 \
        model.num_blocks=4 \
        model.rank=4 \
        model.spatial_type="remizov" \
        training.epochs=200 \
        training.batch_size=64

    # 2. Best B3 (N=8, constrain_lambda)
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="B4_best_B3_seed${SEED}" \
        seed=${SEED} \
        model.order="F_circ_S" \
        model.hidden_channels=64 \
        model.num_steps=8 \
        model.num_blocks=4 \
        model.rank=4 \
        model.spatial_type="remizov" \
        model.constrain_lambda=true \
        training.epochs=200 \
        training.batch_size=64

    # 3. Historical confirmation (N=16, constrain_lambda)
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="B4_historical_N16_seed${SEED}" \
        seed=${SEED} \
        model.order="F_circ_S" \
        model.hidden_channels=64 \
        model.num_steps=16 \
        model.num_blocks=4 \
        model.rank=4 \
        model.spatial_type="remizov" \
        model.constrain_lambda=true \
        training.epochs=200 \
        training.batch_size=64

    echo "  ✅ SEED $SEED completed"
done

echo ""
echo "=================================================="
echo "  Stage B4 training completed."
echo "  To collect results, run:"
echo "  ./scripts/run_phase_B4_collect.sh"
echo "=================================================="

#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Stage B0: Confirmatory Freeze"
echo "  Multi-seed runs for key Stage A configs"
echo "  Seeds: 42, 123, 777"
echo "=================================================="

SEEDS=(42 123 777)

# Configurations to test:
# 1. pure_spectral (K=4, N=4)
# 2. S_circ_F (K=4, N=4) - Best Stage A
# 3. F_circ_S (K=4, N=4)

for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "========== SEED: $SEED =========="

    # 1. Pure Spectral
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="B0_pure_spectral_seed${SEED}" \
        seed=${SEED} \
        model.order="pure_spectral" \
        model.hidden_channels=64 \
        model.num_steps=4 \
        model.num_blocks=4 \
        training.epochs=200 \
        training.batch_size=64

    # 2. S_circ_F
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="B0_S_circ_F_seed${SEED}" \
        seed=${SEED} \
        model.order="S_circ_F" \
        model.hidden_channels=64 \
        model.num_steps=4 \
        model.num_blocks=4 \
        training.epochs=200 \
        training.batch_size=64

    # 3. F_circ_S
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="B0_F_circ_S_seed${SEED}" \
        seed=${SEED} \
        model.order="F_circ_S" \
        model.hidden_channels=64 \
        model.num_steps=4 \
        model.num_blocks=4 \
        training.epochs=200 \
        training.batch_size=64

    echo "  ✅ SEED $SEED completed"
done

echo ""
echo "=================================================="
echo "  Stage B0 training completed."
echo "  To collect results, run:"
echo "  ./scripts/run_phase_B0_collect.sh"
echo "=================================================="

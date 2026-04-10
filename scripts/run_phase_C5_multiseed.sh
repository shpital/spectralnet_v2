#!/bin/bash
set -e

echo "=================================================="
echo "  Stage C5: Full Multi-Seed 2D Darcy Verification"
echo ""
echo "  FIXES APPLIED before this run:"
echo "    1. pure_spectral no longer creates unused SpatialOperator"
echo "    2. lambda_param init unified to 0.1 (was 1.0 in 2D)"
echo ""
echo "  5 configs × 3 seeds = 15 runs"
echo "  Expected time: ~4-5 hours GPU"
echo "=================================================="

SEEDS=(42 123 777)

for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "========== SEED: $SEED =========="

    # 1. F∘S, simple 3x3, N=8 — current best candidate
    echo "  [1/5] F_circ_S, simple, N=8 ..."
    mamba run -n spectralnet_310 python src/train_hydra_2d.py \
        name="C5_simple_N8_seed${SEED}" \
        seed=${SEED} \
        dataset=darcy2d \
        model.order="F_circ_S" \
        model.hidden_channels=64 \
        +model.modes1=16 \
        +model.modes2=16 \
        model.num_steps=8 \
        model.num_blocks=4 \
        model.rank=4 \
        model.spatial_type="simple" \
        model.constrain_lambda=true \
        training.epochs=200 \
        training.batch_size=32

    # 2. F∘S, remizov 5x5, N=8 — spatial comparison
    echo "  [2/5] F_circ_S, remizov, N=8 ..."
    mamba run -n spectralnet_310 python src/train_hydra_2d.py \
        name="C5_remizov_N8_seed${SEED}" \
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
        training.epochs=200 \
        training.batch_size=32

    # 3. F∘S, remizov 5x5, N=4 — depth comparison
    echo "  [3/5] F_circ_S, remizov, N=4 ..."
    mamba run -n spectralnet_310 python src/train_hydra_2d.py \
        name="C5_remizov_N4_seed${SEED}" \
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

    # 4. pure_spectral, rank=4 — fair comparison (no dead spatial params now)
    echo "  [4/5] pure_spectral, rank=4 ..."
    mamba run -n spectralnet_310 python src/train_hydra_2d.py \
        name="C5_pure_spectral_r4_seed${SEED}" \
        seed=${SEED} \
        dataset=darcy2d \
        model.order="pure_spectral" \
        model.hidden_channels=64 \
        +model.modes1=16 \
        +model.modes2=16 \
        model.num_steps=8 \
        model.num_blocks=4 \
        model.rank=4 \
        model.spatial_type="simple" \
        model.constrain_lambda=true \
        training.epochs=200 \
        training.batch_size=32

    # 5. pure_spectral, rank=8 — capacity-compensated comparison
    echo "  [5/5] pure_spectral, rank=8 ..."
    mamba run -n spectralnet_310 python src/train_hydra_2d.py \
        name="C5_pure_spectral_r8_seed${SEED}" \
        seed=${SEED} \
        dataset=darcy2d \
        model.order="pure_spectral" \
        model.hidden_channels=64 \
        +model.modes1=16 \
        +model.modes2=16 \
        model.num_steps=8 \
        model.num_blocks=4 \
        model.rank=8 \
        model.spatial_type="simple" \
        model.constrain_lambda=true \
        training.epochs=200 \
        training.batch_size=32

    echo "  SEED $SEED done"
done

echo ""
echo "=================================================="
echo "  Stage C5 training complete."
echo "  To collect results run:"
echo "  ./scripts/run_phase_C5_collect.sh"
echo "=================================================="

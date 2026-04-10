#!/bin/bash
set -e

echo "=================================================="
echo "  Phase D0: Full 1D Multi-Seed Verification"
echo ""
echo "  All 9 Table 1 configs × 3 seeds = 27 runs"
echo "  1D Burgers, K macro-blocks, 200 epochs each"
echo "  Expected time: ~2-3 hours GPU"
echo "=================================================="

SEEDS=(42 123 777)

for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "========== SEED: $SEED =========="

    # 1. pure_spectral rank=0, N=4, K=4
    echo "  [1/9] pure_spectral rank=0 ..."
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="D0_pure_spectral_r0_seed${SEED}" \
        seed=${SEED} \
        model.order="pure_spectral" \
        model.rank=0 \
        model.num_steps=4 \
        model.num_blocks=4 \
        model.spatial_type="simple" \
        model.constrain_lambda=false

    # 2. S∘F rank=0, simple, N=4, K=4
    echo "  [2/9] S_circ_F rank=0, simple ..."
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="D0_S_circ_F_r0_simple_seed${SEED}" \
        seed=${SEED} \
        model.order="S_circ_F" \
        model.rank=0 \
        model.num_steps=4 \
        model.num_blocks=4 \
        model.spatial_type="simple" \
        model.constrain_lambda=false

    # 3. F∘S rank=0, simple, N=4, K=4
    echo "  [3/9] F_circ_S rank=0, simple ..."
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="D0_F_circ_S_r0_simple_seed${SEED}" \
        seed=${SEED} \
        model.order="F_circ_S" \
        model.rank=0 \
        model.num_steps=4 \
        model.num_blocks=4 \
        model.spatial_type="simple" \
        model.constrain_lambda=false

    # 4. F∘S rank=4, simple, N=4, K=4
    echo "  [4/9] F_circ_S rank=4, simple ..."
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="D0_F_circ_S_r4_simple_seed${SEED}" \
        seed=${SEED} \
        model.order="F_circ_S" \
        model.rank=4 \
        model.num_steps=4 \
        model.num_blocks=4 \
        model.spatial_type="simple" \
        model.constrain_lambda=false

    # 5. F∘S rank=8, simple, N=4, K=4
    echo "  [5/9] F_circ_S rank=8, simple ..."
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="D0_F_circ_S_r8_simple_seed${SEED}" \
        seed=${SEED} \
        model.order="F_circ_S" \
        model.rank=8 \
        model.num_steps=4 \
        model.num_blocks=4 \
        model.spatial_type="simple" \
        model.constrain_lambda=false

    # 6. F∘S rank=4, remizov, N=4, K=4
    echo "  [6/9] F_circ_S rank=4, remizov ..."
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="D0_F_circ_S_r4_remizov_seed${SEED}" \
        seed=${SEED} \
        model.order="F_circ_S" \
        model.rank=4 \
        model.num_steps=4 \
        model.num_blocks=4 \
        model.spatial_type="remizov" \
        model.constrain_lambda=false

    # 7. F∘S rank=8, remizov, N=4, K=4
    echo "  [7/9] F_circ_S rank=8, remizov ..."
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="D0_F_circ_S_r8_remizov_seed${SEED}" \
        seed=${SEED} \
        model.order="F_circ_S" \
        model.rank=8 \
        model.num_steps=4 \
        model.num_blocks=4 \
        model.spatial_type="remizov" \
        model.constrain_lambda=false

    # 8. F∘S rank=4, remizov, N=8, K=4, unconstrained lambda
    echo "  [8/9] F_circ_S rank=4, remizov, N=8, unconstrained ..."
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="D0_F_circ_S_r4_remizov_N8_unc_seed${SEED}" \
        seed=${SEED} \
        model.order="F_circ_S" \
        model.rank=4 \
        model.num_steps=8 \
        model.num_blocks=4 \
        model.spatial_type="remizov" \
        model.constrain_lambda=false

    # 9. F∘S rank=4, remizov, N=8, K=4, constrained lambda
    echo "  [9/9] F_circ_S rank=4, remizov, N=8, constrained ..."
    mamba run -n spectralnet_310 python src/train_hydra.py \
        name="D0_F_circ_S_r4_remizov_N8_cst_seed${SEED}" \
        seed=${SEED} \
        model.order="F_circ_S" \
        model.rank=4 \
        model.num_steps=8 \
        model.num_blocks=4 \
        model.spatial_type="remizov" \
        model.constrain_lambda=true

    echo "  SEED $SEED done"
done

echo ""
echo "=================================================="
echo "  Phase D0 training complete."
echo "  To collect results run:"
echo "    bash scripts/run_phase_D0_collect.sh"
echo "=================================================="

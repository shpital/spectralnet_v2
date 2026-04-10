#!/bin/bash
set -e

echo "=================================================="
echo "  Phase E1: FNO + Grid Coordinates on 2D Darcy"
echo ""
echo "  Tests whether appending (x,y) grid coordinates"
echo "  rescues FNO on non-periodic Darcy flow."
echo ""
echo "  Two configs × 3 seeds = 6 runs"
echo "=================================================="

SEEDS=(42 123 777)

for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "========== SEED: $SEED =========="

    # --- 2D Darcy: standard FNO + grid (width=32) ---
    echo "  [1/2] FNO 2D standard + grid (w=32) ..."
    mamba run -n spectralnet_310 python src/train_fno_2d.py \
        name="E1_FNO2D_grid_w32_seed${SEED}" \
        seed=${SEED} \
        dataset=darcy2d \
        +model.fno_modes1=12 \
        +model.fno_modes2=12 \
        +model.fno_width=32 \
        +model.fno_layers=4 \
        +model.fno_grid_input=true \
        training.epochs=200 \
        training.batch_size=32

    # --- 2D Darcy: param-matched FNO + grid (width=36) ---
    echo "  [2/2] FNO 2D matched + grid (w=36) ..."
    mamba run -n spectralnet_310 python src/train_fno_2d.py \
        name="E1_FNO2D_grid_w36_seed${SEED}" \
        seed=${SEED} \
        dataset=darcy2d \
        +model.fno_modes1=12 \
        +model.fno_modes2=12 \
        +model.fno_width=36 \
        +model.fno_layers=4 \
        +model.fno_grid_input=true \
        training.epochs=200 \
        training.batch_size=32

    echo "  SEED $SEED done"
done

echo ""
echo "=================================================="
echo "  Phase E1 training complete."
echo "  To collect results run:"
echo "    bash scripts/run_phase_E1_collect.sh"
echo "=================================================="

#!/bin/bash
set -e

echo "=================================================="
echo "  Phase D2: FNO Baseline — Fair Comparison"
echo ""
echo "  Same data, loss, metric, optimizer, epochs, seeds"
echo ""
echo "  Two FNO configs per task (standard + param-matched):"
echo "  1D standard : modes=16, width=64, L=4 (~287k params)"
echo "  1D matched  : modes=16, width=40, L=4 (~114k params)"
echo "  2D standard : modes=12, width=32, L=4 (~1.19M params)"
echo "  2D matched  : modes=12, width=36, L=4 (~1.50M params)"
echo ""
echo "  3 seeds × 4 configs = 12 runs"
echo "=================================================="

SEEDS=(42 123 777)

for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "========== SEED: $SEED =========="

    # --- 1D Burgers: standard FNO (width=64, ~287k) ---
    echo "  [1/4] FNO 1D standard (w=64) ..."
    mamba run -n spectralnet_310 python src/train_fno.py \
        name="D2_FNO1D_w64_seed${SEED}" \
        seed=${SEED} \
        dataset=burgers1d \
        +model.fno_modes=16 \
        +model.fno_width=64 \
        +model.fno_layers=4 \
        training.epochs=200

    # --- 1D Burgers: param-matched FNO (width=40, ~114k) ---
    echo "  [2/4] FNO 1D matched (w=40) ..."
    mamba run -n spectralnet_310 python src/train_fno.py \
        name="D2_FNO1D_w40_seed${SEED}" \
        seed=${SEED} \
        dataset=burgers1d \
        +model.fno_modes=16 \
        +model.fno_width=40 \
        +model.fno_layers=4 \
        training.epochs=200

    # --- 2D Darcy: standard FNO (width=32, ~1.19M) ---
    echo "  [3/4] FNO 2D standard (w=32) ..."
    mamba run -n spectralnet_310 python src/train_fno_2d.py \
        name="D2_FNO2D_w32_seed${SEED}" \
        seed=${SEED} \
        dataset=darcy2d \
        +model.fno_modes1=12 \
        +model.fno_modes2=12 \
        +model.fno_width=32 \
        +model.fno_layers=4 \
        training.epochs=200 \
        training.batch_size=32

    # --- 2D Darcy: param-matched FNO (width=36, ~1.50M) ---
    echo "  [4/4] FNO 2D matched (w=36) ..."
    mamba run -n spectralnet_310 python src/train_fno_2d.py \
        name="D2_FNO2D_w36_seed${SEED}" \
        seed=${SEED} \
        dataset=darcy2d \
        +model.fno_modes1=12 \
        +model.fno_modes2=12 \
        +model.fno_width=36 \
        +model.fno_layers=4 \
        training.epochs=200 \
        training.batch_size=32

    echo "  SEED $SEED done"
done

echo ""
echo "=================================================="
echo "  Phase D2 training complete."
echo "  To collect results run:"
echo "    bash scripts/run_phase_D2_collect.sh"
echo "=================================================="

#!/bin/bash
set -e

export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "=================================================="
echo "  Stage B2: Richer structured spatial operator"
echo "  Testing simple, structured_stencil, drift_diffusion, remizov"
echo "  Baseline: F_circ_S (K=4, N=4, rank=4)"
echo "=================================================="

# We test rank 4 as the main baseline, and rank 8 as the ceiling check
RANKS=(4 8)
SPATIAL_TYPES=("simple" "structured_stencil" "drift_diffusion" "remizov")

for RANK in "${RANKS[@]}"; do
    echo ""
    echo "========== RANK: $RANK =========="
    for SPATIAL in "${SPATIAL_TYPES[@]}"; do
        echo ""
        echo "      --- SPATIAL: $SPATIAL ---"

        mamba run -n spectralnet_310 python src/train_hydra.py \
            name="B2_F_circ_S_rank${RANK}_${SPATIAL}" \
            model.order="F_circ_S" \
            model.hidden_channels=64 \
            model.num_steps=4 \
            model.num_blocks=4 \
            model.rank=${RANK} \
            model.spatial_type="${SPATIAL}" \
            training.epochs=200 \
            training.batch_size=64

        echo "      ✅ SPATIAL $SPATIAL completed"
    done
done

echo ""
echo "=================================================="
echo "  Stage B2 training completed."
echo "  To collect results, run:"
echo "  ./scripts/run_phase_B2_collect.sh"
echo "=================================================="

#!/bin/bash
set -e
echo "Collecting E1 (FNO + grid) results ..."
mamba run -n spectralnet_310 python src/collect_e1_fno_grid_results.py
echo "E1 Collection complete. See results/summary/E1_fno_grid_summary.json"

"""Collect results from Phase E1: FNO + grid coordinates on 2D Darcy."""
import json
import os
import numpy as np

RESULTS_ROOT = "results"
SEEDS = [42, 123, 777]

CONFIGS = {
    "E1_FNO2D_grid_w32": {
        "label": "FNO 2D + grid (m=12, w=32, L=4)",
        "pattern": "E1_FNO2D_grid_w32_seed{}",
    },
    "E1_FNO2D_grid_w36": {
        "label": "FNO 2D + grid (m=12, w=36, L=4)",
        "pattern": "E1_FNO2D_grid_w36_seed{}",
    },
}

summary = {}

for key, cfg in CONFIGS.items():
    values = []
    params = None
    train_times = []
    for seed in SEEDS:
        run_dir = os.path.join(RESULTS_ROOT, cfg["pattern"].format(seed))
        rpath = os.path.join(run_dir, "results.json")
        if not os.path.exists(rpath):
            print(f"  [MISSING] {rpath}")
            continue
        with open(rpath) as f:
            r = json.load(f)
        values.append(r["test_rel_l2"])
        params = r.get("params", params)
        if "total_train_time_s" in r:
            train_times.append(r["total_train_time_s"])

    if values:
        arr = np.array(values)
        summary[key] = {
            "label": cfg["label"],
            "mean_test_l2": float(arr.mean()),
            "std_test_l2": float(arr.std()),
            "seeds_count": len(values),
            "values": values,
            "params": params,
            "mean_train_time_s": float(np.mean(train_times)) if train_times else None,
        }
        print(f"{cfg['label']:50s}  "
              f"mean={arr.mean():.4f} ± {arr.std():.4f}  "
              f"params={params:,}  "
              f"seeds={len(values)}")
    else:
        print(f"{cfg['label']:50s}  NO DATA")

os.makedirs(os.path.join(RESULTS_ROOT, "summary"), exist_ok=True)
out_path = os.path.join(RESULTS_ROOT, "summary", "E1_fno_grid_summary.json")
with open(out_path, "w") as f:
    json.dump(summary, f, indent=4)
print(f"\nSaved to {out_path}")

print("\n=== Comparison with FNO without grid ===")
d2_path = os.path.join(RESULTS_ROOT, "summary", "D2_fno_summary.json")
if os.path.exists(d2_path):
    with open(d2_path) as f:
        d2 = json.load(f)
    for key in ["D2_FNO2D_w32", "D2_FNO2D_w36"]:
        if key in d2:
            e = d2[key]
            print(f"  {e['label']:50s}  mean={e['mean_test_l2']:.4f} ± {e['std_test_l2']:.4f}")
    for key in summary:
        e = summary[key]
        print(f"  {e['label']:50s}  mean={e['mean_test_l2']:.4f} ± {e['std_test_l2']:.4f}")

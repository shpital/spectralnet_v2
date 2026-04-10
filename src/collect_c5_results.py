import json
import os
import glob
import numpy as np


CONFIGS = {
    "C5_simple_N8":         "F∘S, simple 3×3, N=8",
    "C5_remizov_N8":        "F∘S, remizov 5×5, N=8",
    "C5_remizov_N4":        "F∘S, remizov 5×5, N=4",
    "C5_pure_spectral_r4":  "pure_spectral, rank=4",
    "C5_pure_spectral_r8":  "pure_spectral, rank=8",
}


def main():
    results_dir = "results"
    summary = {}

    for cfg_key, label in CONFIGS.items():
        pattern = os.path.join(results_dir, f"{cfg_key}_seed*", "results.json")
        json_files = sorted(glob.glob(pattern))

        if not json_files:
            print(f"  WARNING: no results found for {cfg_key}")
            continue

        test_l2_list = []
        val_l2_list = []
        params = None

        for jf in json_files:
            with open(jf, "r") as f:
                res = json.load(f)
            test_l2_list.append(res["test_rel_l2"])
            if "best_val_rel_l2" in res:
                val_l2_list.append(res["best_val_rel_l2"])
            if params is None:
                params = res.get("params", "?")

        summary[cfg_key] = {
            "label": label,
            "mean_test_l2": float(np.mean(test_l2_list)),
            "std_test_l2": float(np.std(test_l2_list)),
            "seeds_count": len(test_l2_list),
            "values": test_l2_list,
            "params": params,
        }

    sep = "-" * 85
    print("=" * 85)
    print("  Stage C5: Multi-Seed Verification — 2D Darcy Flow")
    print("  (lambda_param init = 0.1, pure_spectral without dead spatial params)")
    print("=" * 85)
    header = (
        f"{'Configuration':<30} | {'Mean Test L2':>12} | {'± Std':>8} "
        f"| {'Seeds':>5} | {'Params':>8}"
    )
    print(header)
    print(sep)

    for cfg_key in CONFIGS:
        if cfg_key not in summary:
            continue
        s = summary[cfg_key]
        print(
            f"{s['label']:<30} | {s['mean_test_l2']:>12.4f} | "
            f"{s['std_test_l2']:>8.4f} | {s['seeds_count']:>5} | "
            f"{s['params']:>8}"
        )

    print("=" * 85)

    # Pairwise significance: mean ± 1 std overlap check
    keys = [k for k in CONFIGS if k in summary]
    if len(keys) >= 2:
        print("\n  Pairwise overlap check (mean ± 1 std):")
        print(sep)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = summary[keys[i]], summary[keys[j]]
                a_lo = a["mean_test_l2"] - a["std_test_l2"]
                a_hi = a["mean_test_l2"] + a["std_test_l2"]
                b_lo = b["mean_test_l2"] - b["std_test_l2"]
                b_hi = b["mean_test_l2"] + b["std_test_l2"]
                overlap = a_lo <= b_hi and b_lo <= a_hi
                status = "OVERLAP" if overlap else "SEPARATED"
                print(
                    f"  {a['label']:<28} vs {b['label']:<28} : {status}"
                )
                print(
                    f"    [{a_lo:.4f}, {a_hi:.4f}] vs [{b_lo:.4f}, {b_hi:.4f}]"
                )

    print()

    os.makedirs("results/summary", exist_ok=True)
    out_path = "results/summary/C5_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"  Saved to {out_path}")


if __name__ == "__main__":
    main()

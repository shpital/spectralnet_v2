import json
import os
import glob
import numpy as np


CONFIGS = {
    "D2_FNO1D_w64":   "FNO 1D standard (m=16, w=64, L=4)",
    "D2_FNO1D_w40":   "FNO 1D matched  (m=16, w=40, L=4)",
    "D2_FNO2D_w32":   "FNO 2D standard (m=12, w=32, L=4)",
    "D2_FNO2D_w36":   "FNO 2D matched  (m=12, w=36, L=4)",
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
        params = None

        for jf in json_files:
            with open(jf, "r") as f:
                res = json.load(f)
            test_l2_list.append(res["test_rel_l2"])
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
    print("  Phase D2: FNO Baseline Results")
    print("=" * 85)
    header = (
        f"{'Configuration':<40} | {'Mean Test L2':>12} | {'± Std':>8} "
        f"| {'Seeds':>5} | {'Params':>10}"
    )
    print(header)
    print(sep)

    for cfg_key in CONFIGS:
        if cfg_key not in summary:
            continue
        s = summary[cfg_key]
        print(
            f"{s['label']:<40} | {s['mean_test_l2']:>12.4f} | "
            f"{s['std_test_l2']:>8.4f} | {s['seeds_count']:>5} | "
            f"{s['params']:>10}"
        )

    print("=" * 85)

    os.makedirs("results/summary", exist_ok=True)
    out_path = "results/summary/D2_fno_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"\n  Collection complete. See {out_path}")


if __name__ == "__main__":
    main()

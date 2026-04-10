import json
import os
import glob
import numpy as np


CONFIGS = {
    "D0_pure_spectral_r0":              "pure_spectral (r=0, N=4)",
    "D0_S_circ_F_r0_simple":           "S∘F (r=0, simple, N=4)",
    "D0_F_circ_S_r0_simple":           "F∘S (r=0, simple, N=4)",
    "D0_F_circ_S_r4_simple":           "F∘S (r=4, simple, N=4)",
    "D0_F_circ_S_r8_simple":           "F∘S (r=8, simple, N=4)",
    "D0_F_circ_S_r4_remizov":          "F∘S (r=4, remizov, N=4)",
    "D0_F_circ_S_r8_remizov":          "F∘S (r=8, remizov, N=4)",
    "D0_F_circ_S_r4_remizov_N8_unc":   "F∘S (r=4, remizov, N=8, unc.)",
    "D0_F_circ_S_r4_remizov_N8_cst":   "F∘S (r=4, remizov, N=8, constr.λ)",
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

    sep = "-" * 90
    print("=" * 90)
    print("  Phase D0: Full Multi-Seed 1D Burgers Ablations (Table 1)")
    print("=" * 90)
    header = (
        f"{'Configuration':<38} | {'Mean Test L2':>12} | {'± Std':>8} "
        f"| {'Seeds':>5} | {'Params':>8}"
    )
    print(header)
    print(sep)

    for cfg_key in CONFIGS:
        if cfg_key not in summary:
            continue
        s = summary[cfg_key]
        print(
            f"{s['label']:<38} | {s['mean_test_l2']:>12.4f} | "
            f"{s['std_test_l2']:>8.4f} | {s['seeds_count']:>5} | "
            f"{s['params']:>8}"
        )

    print("=" * 90)

    keys = [k for k in CONFIGS if k in summary]
    if len(keys) >= 2:
        print("\n  Pairwise overlap check (mean ± 1 std):")
        print(sep)

        comparisons = [
            ("D0_S_circ_F_r0_simple", "D0_F_circ_S_r0_simple",
             "Composition order: S∘F vs F∘S"),
            ("D0_pure_spectral_r0", "D0_F_circ_S_r0_simple",
             "Alternation necessity: pure vs F∘S"),
            ("D0_F_circ_S_r0_simple", "D0_F_circ_S_r4_simple",
             "Low-rank effect: r=0 vs r=4"),
            ("D0_F_circ_S_r4_simple", "D0_F_circ_S_r8_simple",
             "Low-rank scaling: r=4 vs r=8"),
            ("D0_F_circ_S_r4_simple", "D0_F_circ_S_r4_remizov",
             "Spatial width at r=4: simple vs remizov"),
            ("D0_F_circ_S_r8_simple", "D0_F_circ_S_r8_remizov",
             "Spatial width at r=8: simple vs remizov"),
            ("D0_F_circ_S_r4_remizov", "D0_F_circ_S_r4_remizov_N8_unc",
             "Depth without stabilizer: N=4 vs N=8 unc."),
            ("D0_F_circ_S_r4_remizov_N8_unc", "D0_F_circ_S_r4_remizov_N8_cst",
             "Stabilizer effect: N=8 unc. vs N=8 constr.λ"),
            ("D0_F_circ_S_r4_remizov", "D0_F_circ_S_r4_remizov_N8_cst",
             "Depth with stabilizer: N=4 vs N=8 constr.λ"),
        ]

        for key_a, key_b, comparison_name in comparisons:
            if key_a not in summary or key_b not in summary:
                continue
            a, b = summary[key_a], summary[key_b]
            a_lo = a["mean_test_l2"] - a["std_test_l2"]
            a_hi = a["mean_test_l2"] + a["std_test_l2"]
            b_lo = b["mean_test_l2"] - b["std_test_l2"]
            b_hi = b["mean_test_l2"] + b["std_test_l2"]
            overlap = a_lo <= b_hi and b_lo <= a_hi
            status = "OVERLAP" if overlap else "SEPARATED"
            print(f"\n  {comparison_name}")
            print(
                f"    {a['label']:<36} [{a_lo:.4f}, {a_hi:.4f}]"
            )
            print(
                f"    {b['label']:<36} [{b_lo:.4f}, {b_hi:.4f}]"
            )
            print(f"    Result: {status}")

    print()

    os.makedirs("results/summary", exist_ok=True)
    out_path = "results/summary/D0_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"  Collection complete. See {out_path}")


if __name__ == "__main__":
    main()

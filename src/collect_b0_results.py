import json
import os
import glob
import numpy as np

def main():
    results_dir = "results"
    
    # We expect files like results/B0_S_circ_F_seed42/results.json
    configs = ["B0_pure_spectral", "B0_S_circ_F", "B0_F_circ_S"]
    
    summary = {}
    
    for cfg in configs:
        json_files = glob.glob(os.path.join(results_dir, f"{cfg}_seed*", "results.json"))
        
        if not json_files:
            continue
            
        test_l2_list = []
        for jf in json_files:
            with open(jf, "r") as f:
                res = json.load(f)
                test_l2_list.append(res["test_rel_l2"])
                
        mean_l2 = np.mean(test_l2_list)
        std_l2 = np.std(test_l2_list)
        
        summary[cfg] = {
            "mean": mean_l2,
            "std": std_l2,
            "seeds_count": len(test_l2_list),
            "values": test_l2_list
        }
        
    print("==================================================")
    print("  Stage B0: Multi-seed Confirmatory Freeze")
    print("==================================================")
    print(f"{'Configuration':<25} | {'Mean Test L2':<12} | {'Std Dev':<10} | {'Seeds'}")
    print("-" * 65)
    
    for cfg, stats in summary.items():
        print(f"{cfg:<25} | {stats['mean']:.6f}     | {stats['std']:.6f}   | {stats['seeds_count']}")
        
    print("==================================================")
    
    # Save summary
    os.makedirs("results/summary", exist_ok=True)
    with open("results/summary/B0_summary.json", "w") as f:
        json.dump(summary, f, indent=4)
        
if __name__ == "__main__":
    main()

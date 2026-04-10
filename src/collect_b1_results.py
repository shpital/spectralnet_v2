import json
import os
import glob

def main():
    results_dir = "results"
    
    summary = {}
    
    # Find all B1 runs
    json_files = glob.glob(os.path.join(results_dir, "B1_*", "results.json"))
    
    for jf in json_files:
        with open(jf, "r") as f:
            res = json.load(f)
            
        cfg = res["name"]
        summary[cfg] = {
            "test_l2": res["test_rel_l2"],
            "params": res["params"]
        }
        
    print("==================================================")
    print("  Stage B1: Low-rank spectral correction")
    print("==================================================")
    print(f"{'Configuration':<30} | {'Test L2':<12} | {'Params'}")
    print("-" * 60)
    
    for cfg in sorted(summary.keys()):
        stats = summary[cfg]
        print(f"{cfg:<30} | {stats['test_l2']:.6f}     | {stats['params']}")
        
    print("==================================================")
    
    # Save summary
    os.makedirs("results/summary", exist_ok=True)
    with open("results/summary/B1_summary.json", "w") as f:
        json.dump(summary, f, indent=4)
        
if __name__ == "__main__":
    main()

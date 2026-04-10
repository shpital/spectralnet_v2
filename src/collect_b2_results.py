import json
import os
import glob

def main():
    results_dir = "results"
    
    summary = {}
    
    # Find all B2 runs
    json_files = glob.glob(os.path.join(results_dir, "B2_*", "results.json"))
    
    for jf in json_files:
        with open(jf, "r") as f:
            res = json.load(f)
            
        cfg = res["name"]
        summary[cfg] = {
            "test_l2": res["test_rel_l2"],
            "params": res["params"]
        }
        
    print("==================================================")
    print("  Stage B2: Richer structured spatial operator")
    print("==================================================")
    print(f"{'Configuration':<40} | {'Test L2':<12} | {'Params'}")
    print("-" * 70)
    
    for cfg in sorted(summary.keys()):
        stats = summary[cfg]
        print(f"{cfg:<40} | {stats['test_l2']:.6f}     | {stats['params']}")
        
    print("==================================================")
    
    # Save summary
    os.makedirs("results/summary", exist_ok=True)
    with open("results/summary/B2_summary.json", "w") as f:
        json.dump(summary, f, indent=4)
        
if __name__ == "__main__":
    main()

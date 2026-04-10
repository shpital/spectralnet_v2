import json
import os
import glob
import matplotlib.pyplot as plt

def main():
    results_dir = "results"
    json_files = glob.glob(os.path.join(results_dir, "full_*", "results.json"))
    
    data = {}
    for jf in json_files:
        with open(jf, "r") as f:
            res = json.load(f)
            data[res["name"]] = res["test_rel_l2"]
            
    # Sort by name
    names = sorted(data.keys())
    values = [data[n] for n in names]
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(names, values)
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Test Relative L2 Error')
    plt.title('SpectralNet v2 - 1D Burgers - Full Run Results')
    
    # Add values on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.4f}', 
                 ha='center', va='bottom', fontsize=9)
                 
    plt.tight_layout()
    os.makedirs("results/summary", exist_ok=True)
    plt.savefig("results/summary/full_runs_bar.png")
    print("Saved results/summary/full_runs_bar.png")

if __name__ == "__main__":
    main()

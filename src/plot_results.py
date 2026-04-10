import json
import matplotlib.pyplot as plt
import os

def main():
    with open("results/full/summary.json", "r") as f:
        results = json.load(f)
        
    names = list(results.keys())
    values = list(results.values())
    
    plt.figure(figsize=(12, 6))
    plt.bar(names, values)
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Relative L2 Error')
    plt.title('SpectralNet v2 - 1D Burgers - Full Run Results')
    plt.tight_layout()
    plt.savefig("results/full/summary_bar.png")
    print("Saved results/full/summary_bar.png")

if __name__ == "__main__":
    main()

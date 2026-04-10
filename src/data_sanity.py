import torch
import matplotlib.pyplot as plt
import os
import numpy as np

def main():
    print("==================================================")
    print("  Phase 0: Data Sanity Check")
    print("==================================================")
    
    data_path = "data/burgers_1d_128_nu0.01.pt"
    if not os.path.exists(data_path):
        print(f"Error: Data file {data_path} not found!")
        return
        
    data = torch.load(data_path)
    train_u0, train_uT = data['train']
    val_u0, val_uT = data['val']
    test_u0, test_uT = data['test']
    
    print("\n--- 1. Split & Shapes ---")
    print(f"Train: u0 {train_u0.shape}, uT {train_uT.shape}")
    print(f"Val:   u0 {val_u0.shape}, uT {val_uT.shape}")
    print(f"Test:  u0 {test_u0.shape}, uT {test_uT.shape}")
    
    assert train_u0.shape[1] == 128, "Spatial resolution should be 128"
    assert train_u0.shape == train_uT.shape, "Input and output shapes must match"
    
    print("\n--- 2. Values & NaNs ---")
    for name, (u0, uT) in zip(["Train", "Val", "Test"], 
                              [(train_u0, train_uT), (val_u0, val_uT), (test_u0, test_uT)]):
        u0_nan = torch.isnan(u0).sum().item()
        uT_nan = torch.isnan(uT).sum().item()
        u0_inf = torch.isinf(u0).sum().item()
        uT_inf = torch.isinf(uT).sum().item()
        
        print(f"{name}:")
        print(f"  u0 - min: {u0.min().item():.4f}, max: {u0.max().item():.4f}, mean: {u0.mean().item():.4f}")
        print(f"  uT - min: {uT.min().item():.4f}, max: {uT.max().item():.4f}, mean: {uT.mean().item():.4f}")
        print(f"  NaNs: u0={u0_nan}, uT={uT_nan} | Infs: u0={u0_inf}, uT={uT_inf}")
        
        assert u0_nan == 0 and uT_nan == 0, f"NaNs found in {name} set!"
        assert u0_inf == 0 and uT_inf == 0, f"Infs found in {name} set!"

    print("\n--- 3. Visualizing Samples ---")
    os.makedirs("results/phase0", exist_ok=True)
    
    fig, axes = plt.subplots(3, 1, figsize=(8, 10))
    x = np.linspace(0, 1.0, 128, endpoint=False)
    
    for i in range(3):
        axes[i].plot(x, train_u0[i].numpy(), label='u_0(x) [t=0]', linestyle='--')
        axes[i].plot(x, train_uT[i].numpy(), label='u(T, x) [t=1.0]', linewidth=2)
        axes[i].set_title(f"Train Sample {i+1}")
        axes[i].legend()
        axes[i].grid(True)
        
    plt.tight_layout()
    plot_path = "results/phase0/data_sanity_samples.png"
    plt.savefig(plot_path)
    print(f"Saved visualization to {plot_path}")
    
    print("\n✅ Phase 0 Data Sanity Check Passed!")

if __name__ == "__main__":
    main()

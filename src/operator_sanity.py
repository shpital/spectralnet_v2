import torch
import torch.nn as nn
import os
import matplotlib.pyplot as plt

from src.models import SpectralOperator1D, SpatialOperator1D, ResolventAggregator, LinearEvolutionBlock

def main():
    print("==================================================")
    print("  Phase 1: Operator Sanity Check")
    print("==================================================")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    batch_size = 16
    channels = 64
    nx = 128
    modes = 16
    num_steps = 8
    kernel_size = 3
    
    x = torch.randn(batch_size, channels, nx, device=device, requires_grad=True)
    
    print("\n--- 1. Spectral Operator Sanity ---")
    spectral = SpectralOperator1D(channels, channels, modes).to(device)
    out_spec = spectral(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out_spec.shape}")
    assert x.shape == out_spec.shape, "SpectralOperator changed shape!"
    assert not torch.is_complex(out_spec), "Output is complex, expected real-valued!"
    assert not torch.isnan(out_spec).any(), "NaNs in SpectralOperator output!"
    
    loss_spec = out_spec.sum()
    loss_spec.backward()
    assert not torch.isnan(x.grad).any(), "NaNs in SpectralOperator backward pass!"
    x.grad.zero_()
    
    # Visualize spectral multiplier
    os.makedirs("results/phase1", exist_ok=True)
    weights_abs = torch.abs(spectral.weights.detach().cpu()).mean(dim=(0, 1)).numpy()
    plt.figure(figsize=(6, 4))
    plt.plot(weights_abs, marker='o')
    plt.title("Initial Spectral Multiplier (Mean Abs)")
    plt.xlabel("Mode")
    plt.ylabel("Magnitude")
    plt.grid(True)
    plt.savefig("results/phase1/spectral_multiplier_init.png")
    plt.close()
    
    print("\n--- 2. Spatial Operator Sanity ---")
    spatial = SpatialOperator1D(channels, kernel_size).to(device)
    out_spat = spatial(x)
    
    print(f"Output shape: {out_spat.shape}")
    assert x.shape == out_spat.shape, "SpatialOperator changed shape!"
    assert not torch.isnan(out_spat).any(), "NaNs in SpatialOperator output!"
    
    loss_spat = out_spat.sum()
    loss_spat.backward()
    assert not torch.isnan(x.grad).any(), "NaNs in SpatialOperator backward pass!"
    x.grad.zero_()
    
    print("\n--- 3. Resolvent Aggregator Sanity ---")
    aggregator = ResolventAggregator(num_steps).to(device)
    weights = aggregator.get_weights()
    
    print(f"Weights shape: {weights.shape}")
    print(f"Weights sum: {weights.sum().item():.4f}")
    assert torch.allclose(weights.sum(), torch.tensor(1.0, device=device)), "Weights do not sum to 1!"
    assert not torch.isnan(weights).any(), "NaNs in Resolvent weights!"
    
    # Visualize weights
    plt.figure(figsize=(6, 4))
    plt.bar(range(num_steps), weights.detach().cpu().numpy())
    plt.title("Initial Resolvent Weights (alpha_t)")
    plt.xlabel("Step t")
    plt.ylabel("Weight")
    plt.grid(True)
    plt.savefig("results/phase1/resolvent_weights_init.png")
    plt.close()
    
    print("\n--- 4. Linear Evolution Block Sanity ---")
    block = LinearEvolutionBlock(channels, modes, num_steps, kernel_size, "S_circ_F", "gelu").to(device)
    out_block = block(x)
    
    print(f"Output shape: {out_block.shape}")
    assert x.shape == out_block.shape, "LinearEvolutionBlock changed shape!"
    assert not torch.isnan(out_block).any(), "NaNs in LinearEvolutionBlock output!"
    
    loss_block = out_block.sum()
    loss_block.backward()
    assert not torch.isnan(x.grad).any(), "NaNs in LinearEvolutionBlock backward pass!"
    x.grad.zero_()
    
    print("\n✅ Phase 1 Operator Sanity Check Passed!")

if __name__ == "__main__":
    main()

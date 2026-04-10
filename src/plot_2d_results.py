import hydra
from omegaconf import DictConfig
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
sys.path.append('.')

from src.models_2d import SpectralNet2D

def rel_l2_error(pred, target):
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    diff_norm = torch.norm(pred_flat - target_flat, p=2, dim=1)
    target_norm = torch.norm(target_flat, p=2, dim=1)
    return diff_norm / target_norm

@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    # Determine which run to visualize
    # You can override this via CLI: python src/plot_2d_results.py run_dir=results/C3_spatial_simple_seed42
    run_dir = getattr(cfg, 'run_dir', f"results/C3_spatial_simple_seed{cfg.seed}")
    print(f"Visualizing results from: {run_dir}")
    
    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    
    # Load 2D data
    data = np.load(cfg.dataset.path)
    a = torch.tensor(data["a"], dtype=torch.float32).unsqueeze(1) # (N, 1, H, W)
    u = torch.tensor(data["u"], dtype=torch.float32).unsqueeze(1) # (N, 1, H, W)
    
    num_test = cfg.dataset.get('num_test', 200)
    test_a = a[-num_test:].to(device)
    test_u = u[-num_test:].to(device)
    
    # Model
    model = SpectralNet2D(
        in_channels=cfg.model.in_channels,
        out_channels=cfg.model.out_channels,
        hidden_channels=cfg.model.hidden_channels,
        modes1=cfg.model.get('modes1', 16),
        modes2=cfg.model.get('modes2', 16),
        num_steps=cfg.model.num_steps,
        num_blocks=cfg.model.num_blocks,
        order=cfg.model.order,
        rank=cfg.model.get('rank', 0),
        spatial_type=cfg.model.get('spatial_type', 'simple'), # Defaulting to simple for this viz
        constrain_lambda=cfg.model.get('constrain_lambda', True)
    ).to(device)
    
    model_path = os.path.join(run_dir, "best_model.pt")
    if not os.path.exists(model_path):
        print(f"Error: Could not find model at {model_path}")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    with torch.no_grad():
        test_pred = model(test_a)
        errors = rel_l2_error(test_pred, test_u).cpu().numpy()
        
    print(f"Mean Test L2: {errors.mean():.4f}")
    
    # Pick a median sample to visualize
    median_idx = np.argsort(errors)[len(errors)//2]
    
    a_sample = test_a[median_idx, 0].cpu().numpy()
    u_true = test_u[median_idx, 0].cpu().numpy()
    u_pred = test_pred[median_idx, 0].cpu().numpy()
    err_map = np.abs(u_true - u_pred)
    
    plt.figure(figsize=(16, 4))
    
    plt.subplot(1, 4, 1)
    plt.imshow(a_sample, cmap='viridis')
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title('Permeability a(x,y)')
    
    plt.subplot(1, 4, 2)
    plt.imshow(u_true, cmap='plasma')
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title('True Pressure u(x,y)')
    
    plt.subplot(1, 4, 3)
    plt.imshow(u_pred, cmap='plasma')
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title(f'Predicted (Rel L2: {errors[median_idx]:.4f})')
    
    plt.subplot(1, 4, 4)
    plt.imshow(err_map, cmap='magma')
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title('Absolute Error |True - Pred|')
    
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "prediction_map.png"), dpi=150)
    plt.close()
    
    # Visualize the spatial kernel of the first block
    kernel = model.blocks[0].spatial.conv.weight.data.cpu().numpy()
    # kernel shape is (hidden_channels, hidden_channels, 3, 3)
    # We can visualize the mean absolute weights across input channels
    k_mean = np.abs(kernel).mean(axis=(0, 1))
    
    plt.figure(figsize=(4, 4))
    plt.imshow(k_mean, cmap='viridis')
    for i in range(k_mean.shape[0]):
        for j in range(k_mean.shape[1]):
            plt.text(j, i, f"{k_mean[i, j]:.3f}", ha="center", va="center", color="w")
    plt.title('Mean Abs Spatial Kernel (Block 0)')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "spatial_kernel.png"), dpi=150)
    plt.close()
    
    print(f"Visualizations saved to {run_dir}")

if __name__ == "__main__":
    main()

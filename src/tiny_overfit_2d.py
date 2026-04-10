import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import sys
sys.path.append('.') # Add root to path to allow src.* imports
from src.models_2d import SpectralNet2D
from torch.utils.data import TensorDataset, DataLoader

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data (C1.5 tiny dataset)
    data = np.load("data/darcy_train_c15.npz")
    
    # Take first 16 samples for tiny overfit
    a = torch.tensor(data["a"][:16], dtype=torch.float32).unsqueeze(1) # (16, 1, 64, 64)
    u = torch.tensor(data["u"][:16], dtype=torch.float32).unsqueeze(1) # (16, 1, 64, 64)
    
    dataset = TensorDataset(a, u)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    # Instantiate Stage B winner configuration for 2D
    model = SpectralNet2D(
        in_channels=1, 
        out_channels=1, 
        hidden_channels=64, 
        modes1=16, 
        modes2=16,
        num_blocks=4, 
        num_steps=8, 
        order="F_circ_S", 
        rank=4, 
        spatial_type="remizov",
        constrain_lambda=True
    ).to(device)

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=500)
    criterion = nn.MSELoss()

    print("Starting tiny overfit (16 samples)...")
    for epoch in range(1, 501):
        model.train()
        total_loss = 0
        total_rel_l2 = 0
        
        for a_batch, u_batch in loader:
            a_batch, u_batch = a_batch.to(device), u_batch.to(device)
            
            optimizer.zero_grad()
            u_pred = model(a_batch)
            
            loss = criterion(u_pred, u_batch)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Relative L2 Error
            diff_norms = torch.norm(u_pred.reshape(u_batch.shape[0], -1) - u_batch.reshape(u_batch.shape[0], -1), 2, dim=1)
            y_norms = torch.norm(u_batch.reshape(u_batch.shape[0], -1), 2, dim=1)
            rel_l2 = (diff_norms / y_norms).mean().item()
            total_rel_l2 += rel_l2

        scheduler.step()
        
        if epoch % 50 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | Loss: {total_loss:.6f} | Rel L2: {total_rel_l2:.6f}")
            
            # Check lambda values to ensure no pathology
            lambdas = [F.softplus(b.aggregator.lambda_param).item() for b in model.blocks]
            print(f"  Lambdas: {[round(l, 4) for l in lambdas]}")

    print("Overfit test complete.")

if __name__ == "__main__":
    main()

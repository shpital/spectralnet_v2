import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import os
import time
import json
import numpy as np
import sys
sys.path.append('.') # Add root to path to allow src.* imports

from src.models_2d import SpectralNet2D

def rel_l2_error(pred, target):
    # Flatten spatial dimensions for L2 norm computation
    pred = pred.reshape(pred.shape[0], -1)
    target = target.reshape(target.shape[0], -1)
    diff_norm = torch.norm(pred - target, p=2, dim=1)
    target_norm = torch.norm(target, p=2, dim=1)
    return torch.mean(diff_norm / target_norm)

def train_epoch(model, dataloader, optimizer, criterion, device, clip_grad_norm):
    model.train()
    total_loss = 0
    total_rel_l2 = 0
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        pred = model(x)
        
        loss = criterion(pred, y)
        loss.backward()
        
        if clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)
            
        optimizer.step()
        
        total_loss += loss.item() * x.size(0)
        total_rel_l2 += rel_l2_error(pred, y).item() * x.size(0)
        
    return total_loss / len(dataloader.dataset), total_rel_l2 / len(dataloader.dataset)

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    total_rel_l2 = 0
    
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            
            loss = criterion(pred, y)
            
            total_loss += loss.item() * x.size(0)
            total_rel_l2 += rel_l2_error(pred, y).item() * x.size(0)
            
    return total_loss / len(dataloader.dataset), total_rel_l2 / len(dataloader.dataset)

@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    print(f"Running 2D experiment: {cfg.name} | seed={cfg.seed}")
    
    # Reproducibility
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    os.makedirs(cfg.save_dir, exist_ok=True)
    
    # Load 2D data
    print(f"Loading data from {cfg.dataset.path}")
    data = np.load(cfg.dataset.path)
    a = torch.tensor(data["a"], dtype=torch.float32).unsqueeze(1) # (N, 1, H, W)
    u = torch.tensor(data["u"], dtype=torch.float32).unsqueeze(1) # (N, 1, H, W)
    
    num_train = cfg.dataset.get('num_train', 1000)
    num_test = cfg.dataset.get('num_test', 200)
    
    train_a = a[:num_train]
    train_u = u[:num_train]
    test_a = a[-num_test:]
    test_u = u[-num_test:]
    
    # Simple split for validation (e.g., last 10% of train)
    val_split = int(num_train * 0.9)
    val_a = train_a[val_split:]
    val_u = train_u[val_split:]
    train_a = train_a[:val_split]
    train_u = train_u[:val_split]
    
    train_dataset = TensorDataset(train_a, train_u)
    val_dataset = TensorDataset(val_a, val_u)
    test_dataset = TensorDataset(test_a, test_u)
    
    train_loader = DataLoader(train_dataset, batch_size=cfg.training.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.training.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=cfg.training.batch_size, shuffle=False)
    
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
        spatial_type=cfg.model.get('spatial_type', 'simple'),
        constrain_lambda=cfg.model.get('constrain_lambda', False)
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")
    
    optimizer = optim.AdamW(model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.training.epochs)
    
    def custom_loss(pred, target, eps=1e-8):
        pred_flat = pred.reshape(pred.shape[0], -1)
        target_flat = target.reshape(target.shape[0], -1)
        num = torch.sum((pred_flat - target_flat)**2, dim=1)
        den = torch.sum(target_flat**2, dim=1) + eps
        return torch.mean(num / den)
        
    criterion = custom_loss
    
    history = {
        'train_loss': [], 'train_rel_l2': [],
        'val_loss': [], 'val_rel_l2': []
    }
    
    best_val_l2 = float('inf')
    start_time = time.time()
    
    for epoch in range(cfg.training.epochs):
        train_loss, train_l2 = train_epoch(model, train_loader, optimizer, criterion, device, cfg.training.clip_grad_norm)
        val_loss, val_l2 = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        
        history['train_loss'].append(train_loss)
        history['train_rel_l2'].append(train_l2)
        history['val_loss'].append(val_loss)
        history['val_rel_l2'].append(val_l2)
        
        if val_l2 < best_val_l2:
            best_val_l2 = val_l2
            torch.save(model.state_dict(), os.path.join(cfg.save_dir, "best_model.pt"))
            
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:03d}/{cfg.training.epochs} | "
                  f"Train L2: {train_l2:.4f} | Val L2: {val_l2:.4f} | "
                  f"Time: {time.time() - start_time:.1f}s")
            
    total_time = time.time() - start_time

    # Load best model for testing
    model.load_state_dict(torch.load(os.path.join(cfg.save_dir, "best_model.pt")))
    test_loss, test_l2 = evaluate(model, test_loader, criterion, device)
    print(f"\nTest L2 Error: {test_l2:.4f}")
    
    # Save results
    results = {
        'name': cfg.name,
        'seed': cfg.seed,
        'params': n_params,
        'test_rel_l2': test_l2,
        'best_val_rel_l2': best_val_l2,
        'total_train_time_s': round(total_time, 1),
    }
    with open(os.path.join(cfg.save_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=4)
        
    # Plot curves
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train')
    plt.plot(history['val_loss'], label='Val')
    plt.title('Loss')
    plt.yscale('log')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_rel_l2'], label='Train')
    plt.plot(history['val_rel_l2'], label='Val')
    plt.title('Relative L2 Error')
    plt.yscale('log')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.save_dir, "learning_curves.png"))
    plt.close()

if __name__ == "__main__":
    main()

"""Training script for FNO baseline on 2D Darcy Flow.

Uses the same data, loss, metric, optimizer, and schedule as SpectralNet
for a fair comparison.
"""
import hydra
from omegaconf import DictConfig
import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import os
import time
import json
import numpy as np
import sys
sys.path.append('.')

from src.fno import FNO2D


def rel_l2_error(pred, target):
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
    print(f"Running FNO 2D experiment: {cfg.name} | seed={cfg.seed}")

    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    os.makedirs(cfg.save_dir, exist_ok=True)

    use_grid = cfg.model.get('fno_grid_input', False)
    print(f"Loading data from {cfg.dataset.path}")
    data = np.load(cfg.dataset.path)
    a = torch.tensor(data["a"], dtype=torch.float32).unsqueeze(1)
    u = torch.tensor(data["u"], dtype=torch.float32).unsqueeze(1)

    if use_grid:
        H, W = a.shape[2], a.shape[3]
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)  # (1, 2, H, W)
        a = torch.cat([a, grid.expand(a.shape[0], -1, -1, -1)], dim=1)  # (N, 3, H, W)
        print(f"Grid coordinates appended: input channels = {a.shape[1]}")

    num_train = cfg.dataset.get('num_train', 1000)
    num_test = cfg.dataset.get('num_test', 200)

    train_a = a[:num_train]
    train_u = u[:num_train]
    test_a = a[-num_test:]
    test_u = u[-num_test:]

    val_split = int(num_train * 0.9)
    val_a = train_a[val_split:]
    val_u = train_u[val_split:]
    train_a = train_a[:val_split]
    train_u = train_u[:val_split]

    train_loader = DataLoader(TensorDataset(train_a, train_u), batch_size=cfg.training.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_a, val_u), batch_size=cfg.training.batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(test_a, test_u), batch_size=cfg.training.batch_size, shuffle=False)

    fno_modes1 = cfg.model.get('fno_modes1', 12)
    fno_modes2 = cfg.model.get('fno_modes2', 12)
    fno_width = cfg.model.get('fno_width', 32)
    fno_layers = cfg.model.get('fno_layers', 4)
    in_ch = 3 if use_grid else 1

    model = FNO2D(
        in_channels=in_ch, out_channels=1,
        modes1=fno_modes1, modes2=fno_modes2,
        width=fno_width, n_layers=fno_layers,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"FNO2D parameters: {n_params:,} (modes={fno_modes1}x{fno_modes2}, width={fno_width}, layers={fno_layers})")

    optimizer = optim.AdamW(model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.training.epochs)

    def custom_loss(pred, target, eps=1e-8):
        pred_flat = pred.reshape(pred.shape[0], -1)
        target_flat = target.reshape(target.shape[0], -1)
        num = torch.sum((pred_flat - target_flat)**2, dim=1)
        den = torch.sum(target_flat**2, dim=1) + eps
        return torch.mean(num / den)

    criterion = custom_loss
    best_val_l2 = float('inf')
    start_time = time.time()

    for epoch in range(cfg.training.epochs):
        train_loss, train_l2 = train_epoch(model, train_loader, optimizer, criterion, device, cfg.training.clip_grad_norm)
        val_loss, val_l2 = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        if val_l2 < best_val_l2:
            best_val_l2 = val_l2
            torch.save(model.state_dict(), os.path.join(cfg.save_dir, "best_model.pt"))

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:03d}/{cfg.training.epochs} | "
                  f"Train L2: {train_l2:.4f} | Val L2: {val_l2:.4f} | "
                  f"Time: {time.time() - start_time:.1f}s")

    total_time = time.time() - start_time
    model.load_state_dict(torch.load(os.path.join(cfg.save_dir, "best_model.pt")))
    test_loss, test_l2 = evaluate(model, test_loader, criterion, device)
    print(f"\nTest L2 Error: {test_l2:.4f}")

    results = {
        'name': cfg.name,
        'seed': cfg.seed,
        'params': n_params,
        'test_rel_l2': test_l2,
        'best_val_rel_l2': best_val_l2,
        'total_train_time_s': round(total_time, 1),
        'fno_modes': f"{fno_modes1}x{fno_modes2}",
        'fno_width': fno_width,
        'fno_layers': fno_layers,
        'fno_grid_input': use_grid,
    }
    with open(os.path.join(cfg.save_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=4)

    print(f"Done. Check {cfg.save_dir}/results.json")


if __name__ == "__main__":
    main()

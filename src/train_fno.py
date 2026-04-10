"""Training script for FNO baseline on 1D Burgers equation.

Uses the same data, loss, metric, optimizer, and schedule as SpectralNet
for a fair comparison.
"""
import hydra
from omegaconf import DictConfig
import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import os
import time
import json
import sys
sys.path.append('.')

from src.fno import FNO1D


def rel_l2_error(pred, target):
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
    print(f"Running FNO 1D experiment: {cfg.name} | seed={cfg.seed}")

    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    os.makedirs(cfg.save_dir, exist_ok=True)

    data = torch.load(cfg.dataset.path)
    train_u0, train_uT = data['train']
    val_u0, val_uT = data['val']
    test_u0, test_uT = data['test']

    train_loader = DataLoader(TensorDataset(train_u0, train_uT), batch_size=cfg.training.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_u0, val_uT), batch_size=cfg.training.batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(test_u0, test_uT), batch_size=cfg.training.batch_size, shuffle=False)

    fno_modes = cfg.model.get('fno_modes', 16)
    fno_width = cfg.model.get('fno_width', 64)
    fno_layers = cfg.model.get('fno_layers', 4)

    model = FNO1D(
        in_channels=1, out_channels=1,
        modes=fno_modes, width=fno_width, n_layers=fno_layers
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"FNO1D parameters: {n_params:,} (modes={fno_modes}, width={fno_width}, layers={fno_layers})")

    optimizer = optim.AdamW(model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.training.epochs)

    def custom_loss(pred, target, eps=1e-8):
        num = torch.sum((pred - target)**2, dim=1)
        den = torch.sum(target**2, dim=1) + eps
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
        'fno_modes': fno_modes,
        'fno_width': fno_width,
        'fno_layers': fno_layers,
    }
    with open(os.path.join(cfg.save_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=4)

    print(f"Done. Check {cfg.save_dir}/results.json")


if __name__ == "__main__":
    main()

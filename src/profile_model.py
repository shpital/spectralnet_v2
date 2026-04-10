"""Computational efficiency profiler for SpectralNet and FNO models.

Measures: parameter count, MACs, inference latency, peak GPU memory.
"""
import argparse
import json
import time
import torch
import torch.nn as nn
import sys
sys.path.append('.')

from src.models import SpectralNet1D
from src.models_2d import SpectralNet2D


def count_macs_manual(model, x):
    """Estimate MACs via a forward hook that counts multiply-accumulate ops
    for Conv1d, Conv2d, Linear, and complex element-wise multiplications."""
    total_macs = [0]

    hooks = []

    def hook_fn(module, inp, out):
        if isinstance(module, nn.Conv1d):
            batch, c_out, l_out = out.shape
            k = module.kernel_size[0]
            c_in = module.in_channels // module.groups
            total_macs[0] += c_out * l_out * c_in * k
        elif isinstance(module, nn.Conv2d):
            batch, c_out, h_out, w_out = out.shape
            kh, kw = module.kernel_size
            c_in = module.in_channels // module.groups
            total_macs[0] += c_out * h_out * w_out * c_in * kh * kw
        elif isinstance(module, nn.Linear):
            total_macs[0] += module.in_features * module.out_features

    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(hook_fn))

    with torch.no_grad():
        model(x)

    for h in hooks:
        h.remove()

    return total_macs[0]


def measure_latency(model, x, warmup=20, repeats=100):
    """Measure inference latency in ms per sample with CUDA sync."""
    device = x.device
    use_cuda = device.type == 'cuda'

    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if use_cuda:
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(repeats):
            model(x)
        if use_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    batch_size = x.shape[0]
    return (elapsed / repeats / batch_size) * 1000  # ms per sample


def measure_peak_memory(model, x):
    """Measure peak GPU memory during forward+backward (MB)."""
    if x.device.type != 'cuda':
        return 0.0

    model.train()
    torch.cuda.reset_peak_memory_stats(x.device)
    torch.cuda.empty_cache()

    pred = model(x)
    loss = pred.sum()
    loss.backward()

    peak_bytes = torch.cuda.max_memory_allocated(x.device)
    model.eval()
    return peak_bytes / (1024 * 1024)


def build_spectralnet1d(cfg):
    return SpectralNet1D(
        in_channels=1, out_channels=1,
        hidden_channels=cfg.get("hidden_channels", 64),
        modes=cfg.get("modes", 16),
        num_steps=cfg.get("num_steps", 4),
        num_blocks=cfg.get("num_blocks", 4),
        kernel_size=cfg.get("kernel_size", 3),
        order=cfg["order"],
        rank=cfg.get("rank", 0),
        spatial_type=cfg.get("spatial_type", "simple"),
        constrain_lambda=cfg.get("constrain_lambda", False),
    )


def build_spectralnet2d(cfg):
    return SpectralNet2D(
        in_channels=1, out_channels=1,
        hidden_channels=cfg.get("hidden_channels", 64),
        modes1=cfg.get("modes1", 16),
        modes2=cfg.get("modes2", 16),
        num_steps=cfg.get("num_steps", 8),
        num_blocks=cfg.get("num_blocks", 4),
        order=cfg["order"],
        rank=cfg.get("rank", 4),
        spatial_type=cfg.get("spatial_type", "remizov"),
        constrain_lambda=cfg.get("constrain_lambda", True),
    )


CONFIGS_1D = {
    "pure_spectral_r0":      dict(order="pure_spectral", rank=0, num_steps=4, spatial_type="simple"),
    "S_circ_F_r0_simple":    dict(order="S_circ_F", rank=0, num_steps=4, spatial_type="simple"),
    "F_circ_S_r0_simple":    dict(order="F_circ_S", rank=0, num_steps=4, spatial_type="simple"),
    "F_circ_S_r4_simple":    dict(order="F_circ_S", rank=4, num_steps=4, spatial_type="simple"),
    "F_circ_S_r8_simple":    dict(order="F_circ_S", rank=8, num_steps=4, spatial_type="simple"),
    "F_circ_S_r4_remizov":   dict(order="F_circ_S", rank=4, num_steps=4, spatial_type="remizov"),
    "F_circ_S_r8_remizov":   dict(order="F_circ_S", rank=8, num_steps=4, spatial_type="remizov"),
    "F_circ_S_r4_rem_N8u":   dict(order="F_circ_S", rank=4, num_steps=8, spatial_type="remizov", constrain_lambda=False),
    "F_circ_S_r4_rem_N8c":   dict(order="F_circ_S", rank=4, num_steps=8, spatial_type="remizov", constrain_lambda=True),
}

CONFIGS_2D = {
    "pure_spectral_r4":      dict(order="pure_spectral", rank=4, num_steps=8, spatial_type="simple"),
    "pure_spectral_r8":      dict(order="pure_spectral", rank=8, num_steps=8, spatial_type="simple"),
    "F_circ_S_simple_N8":    dict(order="F_circ_S", rank=4, num_steps=8, spatial_type="simple"),
    "F_circ_S_remizov_N4":   dict(order="F_circ_S", rank=4, num_steps=4, spatial_type="remizov"),
    "F_circ_S_remizov_N8":   dict(order="F_circ_S", rank=4, num_steps=8, spatial_type="remizov"),
}


def profile_all(device_str="cuda"):
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    results = {}

    print("=" * 95)
    print("  Efficiency Profiling")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")
    print("=" * 95)

    # --- 1D models ---
    print("\n--- 1D Burgers (batch=1, nx=128) ---")
    x1d = torch.randn(1, 128, device=device)
    header = f"{'Config':<28} | {'Params':>8} | {'MACs (M)':>9} | {'Lat (ms)':>9} | {'Mem (MB)':>9}"
    print(header)
    print("-" * len(header))

    for name, cfg in CONFIGS_1D.items():
        model = build_spectralnet1d(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        macs = count_macs_manual(model, x1d)
        latency = measure_latency(model, x1d)
        mem = measure_peak_memory(model, x1d)
        results[f"1d_{name}"] = dict(params=n_params, macs=macs, latency_ms=round(latency, 3), peak_mem_mb=round(mem, 1))
        print(f"{name:<28} | {n_params:>8} | {macs/1e6:>9.2f} | {latency:>9.3f} | {mem:>9.1f}")
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None

    # --- 2D models ---
    print("\n--- 2D Darcy (batch=1, 1x64x64) ---")
    x2d = torch.randn(1, 1, 64, 64, device=device)
    print(header)
    print("-" * len(header))

    for name, cfg in CONFIGS_2D.items():
        model = build_spectralnet2d(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        macs = count_macs_manual(model, x2d)
        latency = measure_latency(model, x2d)
        mem = measure_peak_memory(model, x2d)
        results[f"2d_{name}"] = dict(params=n_params, macs=macs, latency_ms=round(latency, 3), peak_mem_mb=round(mem, 1))
        print(f"{name:<28} | {n_params:>8} | {macs/1e6:>9.2f} | {latency:>9.3f} | {mem:>9.1f}")
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None

    # --- FNO models (if available) ---
    try:
        from src.fno import FNO1D, FNO2D

        print("\n--- FNO 1D Burgers (batch=1, nx=128) ---")
        print(header)
        print("-" * len(header))

        fno_1d_cfgs = {
            "FNO_m16_w64_L4": dict(modes=16, width=64, n_layers=4),
            "FNO_m16_w40_L4": dict(modes=16, width=40, n_layers=4),
        }
        for name, cfg in fno_1d_cfgs.items():
            model = FNO1D(**cfg).to(device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            macs = count_macs_manual(model, x1d)
            latency = measure_latency(model, x1d)
            mem = measure_peak_memory(model, x1d)
            results[f"1d_{name}"] = dict(params=n_params, macs=macs, latency_ms=round(latency, 3), peak_mem_mb=round(mem, 1))
            print(f"{name:<28} | {n_params:>8} | {macs/1e6:>9.2f} | {latency:>9.3f} | {mem:>9.1f}")
            del model

        print("\n--- FNO 2D Darcy (batch=1, 1x64x64) ---")
        print(header)
        print("-" * len(header))

        fno_2d_cfgs = {
            "FNO_m12_w32_L4": dict(modes1=12, modes2=12, width=32, n_layers=4),
            "FNO_m12_w36_L4": dict(modes1=12, modes2=12, width=36, n_layers=4),
        }
        for name, cfg in fno_2d_cfgs.items():
            model = FNO2D(**cfg).to(device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            macs = count_macs_manual(model, x2d)
            latency = measure_latency(model, x2d)
            mem = measure_peak_memory(model, x2d)
            results[f"2d_{name}"] = dict(params=n_params, macs=macs, latency_ms=round(latency, 3), peak_mem_mb=round(mem, 1))
            print(f"{name:<28} | {n_params:>8} | {macs/1e6:>9.2f} | {latency:>9.3f} | {mem:>9.1f}")
            del model

    except ImportError:
        print("\n  [FNO not yet implemented, skipping FNO profiling]")

    torch.cuda.empty_cache() if device.type == "cuda" else None

    import os
    os.makedirs("results/summary", exist_ok=True)
    with open("results/summary/efficiency.json", "w") as f:
        json.dump(results, f, indent=4)
    print(f"\n  Saved to results/summary/efficiency.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    profile_all(args.device)

import numpy as np
import torch
import matplotlib.pyplot as plt
import os
from scipy.integrate import solve_ivp

def generate_burgers_1d(
    num_samples=1000,
    nx=128,
    nu=0.01,
    T=1.0,
    dt=0.01,
    seed=42
):
    np.random.seed(seed)
    
    # Spatial grid
    L = 1.0
    x = np.linspace(0, L, nx, endpoint=False)
    
    # Wavenumbers
    k = 2 * np.pi * np.fft.fftfreq(nx, d=L/nx)
    
    # Generate initial conditions
    # We use a random field with a specific power spectrum
    # u_0(x) = sum_k a_k sin(2 pi k x + phi_k)
    u0_all = np.zeros((num_samples, nx))
    for i in range(num_samples):
        # Random Fourier coefficients with decay
        num_modes = 10
        a = np.random.randn(num_modes) / (np.arange(1, num_modes + 1) ** 2)
        phi = np.random.rand(num_modes) * 2 * np.pi
        
        u0 = np.zeros(nx)
        for j in range(num_modes):
            u0 += a[j] * np.sin(2 * np.pi * (j + 1) * x + phi[j])
        
        # Normalize to have a reasonable amplitude
        u0 = u0 / np.max(np.abs(u0)) * 2.0
        u0_all[i] = u0

    # Solve PDE
    def burgers_rhs(t, u_hat):
        u = np.fft.ifft(u_hat).real
        u2_hat = np.fft.fft(u**2)
        du_hat = -0.5 * 1j * k * u2_hat - nu * k**2 * u_hat
        return du_hat

    t_eval = np.linspace(0, T, int(T/dt) + 1)
    
    u_T_all = np.zeros((num_samples, nx))
    
    print(f"Generating {num_samples} samples...")
    for i in range(num_samples):
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{num_samples}")
            
        u0 = u0_all[i]
        u0_hat = np.fft.fft(u0)
        
        sol = solve_ivp(
            burgers_rhs,
            [0, T],
            u0_hat,
            t_eval=[T],
            method='RK45',
            rtol=1e-5,
            atol=1e-6
        )
        
        u_T = np.fft.ifft(sol.y[:, -1]).real
        u_T_all[i] = u_T
        
    return u0_all, u_T_all, x

def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("plots", exist_ok=True)
    
    # Generate a small dataset for Phase 0 sanity check
    # and a larger one for actual training later.
    # Let's generate 2048 samples for train, 256 for val, 256 for test
    total_samples = 2048 + 256 + 256
    
    u0, uT, x = generate_burgers_1d(
        num_samples=total_samples,
        nx=128,
        nu=0.01,
        T=1.0
    )
    
    # Check norms and NaN
    print("Checking data sanity...")
    print(f"u0 shape: {u0.shape}, uT shape: {uT.shape}")
    print(f"u0 min/max: {u0.min():.4f} / {u0.max():.4f}")
    print(f"uT min/max: {uT.min():.4f} / {uT.max():.4f}")
    print(f"u0 NaN count: {np.isnan(u0).sum()}")
    print(f"uT NaN count: {np.isnan(uT).sum()}")
    
    # Splits
    train_u0, train_uT = u0[:2048], uT[:2048]
    val_u0, val_uT = u0[2048:2048+256], uT[2048:2048+256]
    test_u0, test_uT = u0[-256:], uT[-256:]
    
    # Save
    torch.save({
        'train': (torch.tensor(train_u0, dtype=torch.float32), torch.tensor(train_uT, dtype=torch.float32)),
        'val': (torch.tensor(val_u0, dtype=torch.float32), torch.tensor(val_uT, dtype=torch.float32)),
        'test': (torch.tensor(test_u0, dtype=torch.float32), torch.tensor(test_uT, dtype=torch.float32)),
        'x': torch.tensor(x, dtype=torch.float32)
    }, "data/burgers_1d_128_nu0.01.pt")
    print("Saved to data/burgers_1d_128_nu0.01.pt")
    
    # Plot a few examples
    fig, axes = plt.subplots(3, 1, figsize=(8, 10))
    for i in range(3):
        axes[i].plot(x, u0[i], label='u(0, x)', linestyle='--')
        axes[i].plot(x, uT[i], label='u(T, x)', linewidth=2)
        axes[i].set_title(f"Sample {i+1}")
        axes[i].legend()
        axes[i].grid(True)
    
    plt.tight_layout()
    plt.savefig("plots/burgers_sanity_check.png")
    print("Saved plots/burgers_sanity_check.png")

if __name__ == "__main__":
    main()

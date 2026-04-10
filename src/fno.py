"""Minimal Fourier Neural Operator (Li et al., 2021) for fair baseline comparison.

Implements standard FNO with dense spectral convolution (full channel mixing
in Fourier space), matching the protocol used for SpectralNet v2 experiments.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1D FNO
# ---------------------------------------------------------------------------

class SpectralConv1d(nn.Module):
    """Standard FNO spectral convolution: dense channel mixing per Fourier mode."""

    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1 / (in_channels * out_channels)
        self.weights = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes, dtype=torch.cfloat))

    def forward(self, x):
        B, C, N = x.shape
        x_ft = torch.fft.rfft(x)
        out_ft = torch.zeros(B, self.out_channels, N // 2 + 1, device=x.device, dtype=torch.cfloat)
        out_ft[:, :, :self.modes] = torch.einsum("bim,iom->bom", x_ft[:, :, :self.modes], self.weights)
        return torch.fft.irfft(out_ft, n=N)


class FNOBlock1D(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.spectral_conv = SpectralConv1d(width, width, modes)
        self.linear = nn.Conv1d(width, width, 1)

    def forward(self, x):
        return F.gelu(self.spectral_conv(x) + self.linear(x))


class FNO1D(nn.Module):
    """Standard FNO for 1D operator learning (e.g., Burgers equation).

    Architecture: lift (linear) -> n_layers FNO blocks -> project (linear).
    Input:  (B, N) or (B, 1, N)
    Output: (B, N) or (B, 1, N)
    """

    def __init__(self, in_channels=1, out_channels=1, modes=16, width=64, n_layers=4):
        super().__init__()
        self.lift = nn.Linear(in_channels, width)
        self.blocks = nn.ModuleList([FNOBlock1D(width, modes) for _ in range(n_layers)])
        self.proj = nn.Sequential(
            nn.Linear(width, 128),
            nn.GELU(),
            nn.Linear(128, out_channels),
        )

    def forward(self, x):
        # x: (B, N) or (B, 1, N)
        squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(1)
            squeeze = True

        # (B, C, N) -> (B, N, C) for linear lift
        x = x.permute(0, 2, 1)
        x = self.lift(x)
        x = x.permute(0, 2, 1)  # (B, width, N)

        for block in self.blocks:
            x = block(x)

        x = x.permute(0, 2, 1)
        x = self.proj(x)
        x = x.permute(0, 2, 1)  # (B, out_channels, N)

        if squeeze:
            x = x.squeeze(1)
        return x


# ---------------------------------------------------------------------------
# 2D FNO
# ---------------------------------------------------------------------------

class SpectralConv2d(nn.Module):
    """Standard FNO 2D spectral convolution: dense channel mixing per mode pair."""

    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))

    def forward(self, x):
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(B, self.out_channels, H, W // 2 + 1, device=x.device, dtype=torch.cfloat)

        out_ft[:, :, :self.modes1, :self.modes2] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, :self.modes1, :self.modes2],
            self.weights1,
        )
        out_ft[:, :, -self.modes1:, :self.modes2] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, -self.modes1:, :self.modes2],
            self.weights2,
        )
        return torch.fft.irfft2(out_ft, s=(H, W))


class FNOBlock2D(nn.Module):
    def __init__(self, width, modes1, modes2):
        super().__init__()
        self.spectral_conv = SpectralConv2d(width, width, modes1, modes2)
        self.linear = nn.Conv2d(width, width, 1)

    def forward(self, x):
        return F.gelu(self.spectral_conv(x) + self.linear(x))


class FNO2D(nn.Module):
    """Standard FNO for 2D operator learning (e.g., Darcy flow).

    Architecture: lift (1x1 conv) -> n_layers FNO blocks -> project (1x1 conv).
    Input:  (B, 1, H, W)
    Output: (B, 1, H, W)
    """

    def __init__(self, in_channels=1, out_channels=1, modes1=12, modes2=12, width=32, n_layers=4):
        super().__init__()
        self.lift = nn.Conv2d(in_channels, width, 1)
        self.blocks = nn.ModuleList([FNOBlock2D(width, modes1, modes2) for _ in range(n_layers)])
        self.proj = nn.Sequential(
            nn.Conv2d(width, 128, 1),
            nn.GELU(),
            nn.Conv2d(128, out_channels, 1),
        )

    def forward(self, x):
        x = self.lift(x)
        for block in self.blocks:
            x = block(x)
        return self.proj(x)

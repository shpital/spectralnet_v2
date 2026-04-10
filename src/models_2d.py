import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralOperator2D(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2, rank=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.rank = rank

        self.scale = (1 / (in_channels * out_channels))
        
        # Strict diagonal weights (no channel mixing in the base operator)
        assert in_channels == out_channels, "SpectralOperator2D requires in_channels == out_channels for strict diagonal"
        
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, modes1, modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, modes1, modes2, dtype=torch.cfloat))

        # Low-rank channel mixing
        if self.rank > 0:
            self.U1 = nn.Parameter(self.scale * torch.rand(out_channels, rank, modes1, modes2, dtype=torch.cfloat))
            self.V1 = nn.Parameter(self.scale * torch.rand(in_channels, rank, modes1, modes2, dtype=torch.cfloat))
            self.U2 = nn.Parameter(self.scale * torch.rand(out_channels, rank, modes1, modes2, dtype=torch.cfloat))
            self.V2 = nn.Parameter(self.scale * torch.rand(in_channels, rank, modes1, modes2, dtype=torch.cfloat))

    def forward(self, x):
        B, C, H, W = x.shape
        
        # 2D FFT on spatial dimensions
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros_like(x_ft)

        # Strict diagonal multiplication
        out_ft[:, :, :self.modes1, :self.modes2] = x_ft[:, :, :self.modes1, :self.modes2] * self.weights1
        out_ft[:, :, -self.modes1:, :self.modes2] = x_ft[:, :, -self.modes1:, :self.modes2] * self.weights2

        # Low-rank channel mixing
        if self.rank > 0:
            # einsum: o=out_c, r=rank, x=modes1, y=modes2, i=in_c, b=batch
            lr1 = torch.einsum("orxy,irxy,bixy->boxy", self.U1, torch.conj(self.V1), x_ft[:, :, :self.modes1, :self.modes2])
            out_ft[:, :, :self.modes1, :self.modes2] = out_ft[:, :, :self.modes1, :self.modes2] + lr1
            
            lr2 = torch.einsum("orxy,irxy,bixy->boxy", self.U2, torch.conj(self.V2), x_ft[:, :, -self.modes1:, :self.modes2])
            out_ft[:, :, -self.modes1:, :self.modes2] = out_ft[:, :, -self.modes1:, :self.modes2] + lr2

        # Inverse 2D FFT
        x_out = torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")
        return x_out


class SpatialOperator2D(nn.Module):
    def __init__(self, channels, spatial_type="remizov"):
        super().__init__()
        if spatial_type == "simple":
            # 3x3 with zero padding (for Dirichlet BCs)
            self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode='zeros', bias=False)
        elif spatial_type == "remizov":
            # 5x5 with zero padding (for Dirichlet BCs)
            self.conv = nn.Conv2d(channels, channels, kernel_size=5, padding=2, padding_mode='zeros', bias=False)
        else:
            raise ValueError(f"Unknown spatial_type: {spatial_type}")

    def forward(self, x):
        return self.conv(x)


class ResolventAggregator(nn.Module):
    def __init__(self, num_steps, constrain_lambda=True):
        super().__init__()
        self.num_steps = num_steps
        self.constrain_lambda = constrain_lambda
        self.lambda_param = nn.Parameter(torch.tensor(0.1))

    def get_weights(self):
        if self.constrain_lambda:
            lmbda = F.softplus(self.lambda_param) + 1e-4
        else:
            lmbda = self.lambda_param
        
        times = torch.arange(self.num_steps, device=self.lambda_param.device, dtype=torch.float32)
        weights = torch.exp(-lmbda * times)
        return weights / weights.sum()


class LinearEvolutionBlock2D(nn.Module):
    def __init__(self, channels, modes1, modes2, num_steps, order="F_circ_S", rank=4, spatial_type="remizov", constrain_lambda=True):
        super().__init__()
        self.num_steps = num_steps
        self.order = order
        
        self.spectral = SpectralOperator2D(channels, channels, modes1, modes2, rank=rank)
        if order != "pure_spectral":
            self.spatial = SpatialOperator2D(channels, spatial_type=spatial_type)
        self.aggregator = ResolventAggregator(num_steps, constrain_lambda=constrain_lambda)

    def apply_E(self, x):
        if self.order == "F_circ_S":
            return self.spectral(self.spatial(x))
        elif self.order == "S_circ_F":
            return self.spatial(self.spectral(x))
        elif self.order == "pure_spectral":
            return self.spectral(x)
        elif self.order == "pure_spatial":
            return self.spatial(x)
        else:
            raise ValueError(f"Unknown order: {self.order}")

    def forward(self, x):
        weights = self.aggregator.get_weights()
        out = weights[0] * x
        current_x = x
        
        for t in range(1, self.num_steps):
            current_x = self.apply_E(current_x)
            out = out + weights[t] * current_x
            
        return out


class SpectralNet2D(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, hidden_channels=64, modes1=16, modes2=16, 
                 num_blocks=4, num_steps=8, order="F_circ_S", rank=4, spatial_type="remizov", constrain_lambda=True):
        super().__init__()
        
        # Lift to hidden channels via 1x1 Conv2d
        self.lift = nn.Conv2d(in_channels, hidden_channels, kernel_size=1)
        
        # Macro-blocks
        self.blocks = nn.ModuleList([
            LinearEvolutionBlock2D(
                channels=hidden_channels, 
                modes1=modes1, 
                modes2=modes2,
                num_steps=num_steps, 
                order=order, 
                rank=rank, 
                spatial_type=spatial_type,
                constrain_lambda=constrain_lambda
            ) for _ in range(num_blocks)
        ])
        
        # Projection back to output channels
        self.proj = nn.Sequential(
            nn.Conv2d(hidden_channels, 128, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(128, out_channels, kernel_size=1)
        )
        
        self.activation = nn.GELU()

    def forward(self, x):
        # x shape: (B, 1, H, W)
        x = self.lift(x)
        
        for block in self.blocks:
            x_evolved = block(x)
            x = self.activation(x_evolved)
            
        x = self.proj(x)
        return x

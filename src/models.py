import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralOperator1D(nn.Module):
    def __init__(self, in_channels, out_channels, modes, rank=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.rank = rank
        
        # Diagonal multiplier
        self.scale = (1 / (in_channels * out_channels))
        
        if in_channels == out_channels:
            self.weights = nn.Parameter(
                self.scale * torch.rand(in_channels, self.modes, dtype=torch.cfloat)
            )
        else:
            # If in != out, we still need a dense projection or just pad.
            # For LinearEvolutionBlock, in_channels == out_channels always.
            self.weights = nn.Parameter(
                self.scale * torch.rand(out_channels, in_channels, self.modes, dtype=torch.cfloat)
            )
            
        if self.rank > 0:
            self.U = nn.Parameter(
                self.scale * torch.rand(out_channels, rank, self.modes, dtype=torch.cfloat)
            )
            self.V = nn.Parameter(
                self.scale * torch.rand(in_channels, rank, self.modes, dtype=torch.cfloat)
            )

    def forward(self, x):
        # x shape: (batch, channels, nx)
        batchsize = x.shape[0]
        
        # Compute Fourier coefficients
        x_ft = torch.fft.rfft(x)
        
        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels, x.shape[-1]//2 + 1, 
                             device=x.device, dtype=torch.cfloat)
        
        if self.in_channels == self.out_channels:
            # Diagonal multiplication
            out_ft[:, :, :self.modes] = x_ft[:, :, :self.modes] * self.weights
        else:
            # Dense multiplication if in != out
            out_ft[:, :, :self.modes] = torch.einsum("bix,oix->box", 
                                                     x_ft[:, :, :self.modes], 
                                                     self.weights)
            
        if self.rank > 0:
            # Low-rank correction: U * V^* * x
            # x_ft: (batch, in_channels, modes)
            # U: (out_channels, rank, modes)
            # V: (in_channels, rank, modes)
            lr_out = torch.einsum("orm,irm,bim->bom", self.U, torch.conj(self.V), x_ft[:, :, :self.modes])
            out_ft[:, :, :self.modes] = out_ft[:, :, :self.modes] + lr_out
        
        # Return to physical space
        x_out = torch.fft.irfft(out_ft, n=x.shape[-1])
        return x_out

class SpatialOperator1D(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        
        # Linear shift/stencil operator without bias and activation
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, 
                              padding=0, bias=False)

    def forward(self, x):
        # Apply circular padding for periodic boundary conditions
        x_pad = F.pad(x, (self.padding, self.padding), mode='circular')
        out = self.conv(x_pad)
        return out

class StructuredStencil1D(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.padding = kernel_size // 2
        # Depthwise spatial stencil (spatial mixing only)
        self.depthwise = nn.Conv1d(channels, channels, kernel_size=kernel_size, 
                                   padding=0, groups=channels, bias=False)
        # Pointwise convolution (channel mixing only)
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x):
        x_pad = F.pad(x, (self.padding, self.padding), mode='circular')
        return self.pointwise(self.depthwise(x_pad))

class DriftDiffusion1D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # Learnable diffusion (nu), drift (c), and reaction (r) per channel
        self.nu = nn.Parameter(torch.ones(channels, 1) * 0.1)
        self.c = nn.Parameter(torch.zeros(channels, 1))
        self.r = nn.Parameter(torch.zeros(channels, 1))
        
        # Dense channel mixing to maintain expressivity comparable to simple S
        self.channel_mix = nn.Conv1d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x):
        x_pad = F.pad(x, (1, 1), mode='circular')
        
        # Finite difference approximations
        d2x = x_pad[:, :, 2:] - 2 * x + x_pad[:, :, :-2]  # u_{xx}
        dx = x_pad[:, :, 2:] - x_pad[:, :, :-2]           # u_x (central difference)
        
        # Ensure diffusion is positive
        nu_pos = torch.abs(self.nu)
        
        out = nu_pos * d2x + self.c * dx + self.r * x
        return self.channel_mix(out)

class RemizovSpatial1D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # Remizov approximations use wider shifts. 
        # We proxy this on a discrete grid with a wider 5-point stencil.
        self.padding = 2
        self.conv = nn.Conv1d(channels, channels, kernel_size=5, padding=0, bias=False)

    def forward(self, x):
        x_pad = F.pad(x, (self.padding, self.padding), mode='circular')
        return self.conv(x_pad)

class ResolventAggregator(nn.Module):
    def __init__(self, num_steps, constrain_lambda=False):
        super().__init__()
        self.num_steps = num_steps
        self.constrain_lambda = constrain_lambda
        # Learnable scalar lambda for exponential weights
        self.lambda_param = nn.Parameter(torch.tensor(0.1))
        
    def get_weights(self):
        # alpha_t \propto e^{-\lambda t}
        t = torch.arange(self.num_steps, device=self.lambda_param.device, dtype=torch.float32)
        
        if self.constrain_lambda:
            # Constrain lambda to be strictly positive and not too large using softplus
            # This prevents weights from collapsing to a single step or becoming uniform
            lmbda = F.softplus(self.lambda_param) + 1e-4
        else:
            lmbda = self.lambda_param
            
        weights = torch.exp(-lmbda * t)
        return weights / weights.sum()

class LinearEvolutionBlock(nn.Module):
    def __init__(self, channels, modes, num_steps, kernel_size=3, 
                 order="S_circ_F", activation="gelu", rank=0, spatial_type="simple",
                 constrain_lambda=False, trajectory_damping=False):
        super().__init__()
        self.channels = channels
        self.num_steps = num_steps
        self.order = order
        self.rank = rank
        self.spatial_type = spatial_type
        self.trajectory_damping = trajectory_damping
        
        self.spectral = SpectralOperator1D(channels, channels, modes, rank=rank)
        
        if order != "pure_spectral":
            if spatial_type == "simple":
                self.spatial = SpatialOperator1D(channels, kernel_size)
            elif spatial_type == "structured_stencil":
                self.spatial = StructuredStencil1D(channels, kernel_size)
            elif spatial_type == "drift_diffusion":
                self.spatial = DriftDiffusion1D(channels)
            elif spatial_type == "remizov":
                self.spatial = RemizovSpatial1D(channels)
            else:
                raise ValueError(f"Unknown spatial_type: {spatial_type}")
            
        self.aggregator = ResolventAggregator(num_steps, constrain_lambda=constrain_lambda)
        
        if activation == "gelu":
            self.act = nn.GELU()
        elif activation == "physicalact":
            # Just placeholder for PhysicalAct, fallback to GELU for now
            self.act = nn.GELU()
        else:
            self.act = nn.Identity()
            
    def apply_E(self, x):
        if self.order == "S_circ_F":
            return self.spatial(self.spectral(x))
        elif self.order == "F_circ_S":
            return self.spectral(self.spatial(x))
        elif self.order == "pure_spectral":
            return self.spectral(x)
        elif self.order == "pure_spatial":
            return self.spatial(x)
        else:
            raise ValueError(f"Unknown order {self.order}")

    def forward(self, x):
        weights = self.aggregator.get_weights()
        
        # R_N(x) = \sum_{t=0}^{N-1} \alpha_t E^t(x)
        # E^0 = I
        
        current_x = x
        out = weights[0] * current_x
        
        for t in range(1, self.num_steps):
            current_x = self.apply_E(current_x)
            
            if self.trajectory_damping:
                # Weak damping: scale down by a constant factor per step
                # to prevent exploding norms in long trajectories
                current_x = current_x * 0.95
                
            out = out + weights[t] * current_x
            
        return self.act(out)

class Lift(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.fc = nn.Linear(in_channels, out_channels)
        
    def forward(self, x):
        # x: (batch, in_channels, nx)
        x = x.permute(0, 2, 1) # (batch, nx, in_channels)
        x = self.fc(x)
        x = x.permute(0, 2, 1) # (batch, out_channels, nx)
        return x

class Proj(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.fc = nn.Linear(in_channels, out_channels)
        
    def forward(self, x):
        # x: (batch, in_channels, nx)
        x = x.permute(0, 2, 1) # (batch, nx, in_channels)
        x = self.fc(x)
        x = x.permute(0, 2, 1) # (batch, out_channels, nx)
        return x

class SpectralNet1D(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, hidden_channels=32, 
                 modes=16, num_steps=8, num_blocks=2, kernel_size=3,
                 order="S_circ_F", activation="gelu", rank=0, spatial_type="simple",
                 constrain_lambda=False, trajectory_damping=False):
        super().__init__()
        
        self.lift = Lift(in_channels, hidden_channels)
        
        self.blocks = nn.ModuleList([
            LinearEvolutionBlock(
                channels=hidden_channels,
                modes=modes,
                num_steps=num_steps,
                kernel_size=kernel_size,
                order=order,
                activation=activation,
                rank=rank,
                spatial_type=spatial_type,
                constrain_lambda=constrain_lambda,
                trajectory_damping=trajectory_damping
            ) for _ in range(num_blocks)
        ])
        
        self.proj = Proj(hidden_channels, out_channels)
        
    def forward(self, x):
        # x: (batch, nx) or (batch, 1, nx)
        if x.dim() == 2:
            x = x.unsqueeze(1)
            
        z = self.lift(x)
        
        for block in self.blocks:
            z = block(z)
            
        out = self.proj(z)
        
        if out.shape[1] == 1:
            out = out.squeeze(1)
            
        return out

import os
import argparse
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

def generate_grf(resolution, alpha=2.0, tau=3.0):
    """
    Generate a 2D Gaussian Random Field (GRF) using FFT.
    """
    k = np.fft.fftfreq(resolution) * resolution
    kx, ky = np.meshgrid(k, k)
    # Power spectrum
    spectrum = 1.0 / (kx**2 + ky**2 + tau**2)**alpha
    
    # White noise in Fourier space
    noise = np.random.randn(resolution, resolution) + 1j * np.random.randn(resolution, resolution)
    
    # Apply spectrum and transform back
    field = np.fft.ifft2(noise * np.sqrt(spectrum)).real
    
    # Normalize to zero mean and unit variance
    field = (field - np.mean(field)) / np.std(field)
    return field

def solve_darcy(a, f_val=1.0):
    """
    Solve the 2D Darcy Flow equation: -∇ · (a(x,y) ∇u(x,y)) = f(x,y)
    
    BOUNDARY CONDITION POLICY:
    --------------------------
    We use Dirichlet Boundary Conditions (u = 0 on all boundaries).
    This is the standard setup for Darcy flow problems.
    
    NOTE FOR NEURAL NETWORK TRAINING:
    Because we use Dirichlet (zero) boundary conditions instead of periodic ones,
    any Convolutional Neural Network (like FNO or standard CNNs) trained on this 
    data should use ZERO-PADDING (or appropriate boundary handling), NOT circular 
    padding. Circular padding assumes periodicity, which is violated here.
    
    Args:
        a: 2D numpy array of permeability field (resolution x resolution)
        f_val: Constant forcing function value
        
    Returns:
        u: 2D numpy array of the solution (resolution x resolution)
    """
    n = a.shape[0]
    h = 1.0 / (n - 1)
    n_int = n - 2  # Number of interior points per dimension
    
    # We solve for interior points only, flattened to a 1D array of size n_int^2
    rows = []
    cols = []
    data = []
    rhs = np.full(n_int * n_int, f_val * h**2)
    
    for i in range(n_int):
        for j in range(n_int):
            k = i * n_int + j
            
            # Original grid indices (offset by 1 due to boundary)
            I = i + 1
            J = j + 1
            
            # Averaged permeabilities on edges (harmonic or arithmetic mean)
            # Here we use arithmetic mean for simplicity
            a_up = 0.5 * (a[I, J] + a[I-1, J])
            a_down = 0.5 * (a[I, J] + a[I+1, J])
            a_left = 0.5 * (a[I, J] + a[I, J-1])
            a_right = 0.5 * (a[I, J] + a[I, J+1])
            
            # Diagonal entry
            rows.append(k)
            cols.append(k)
            data.append(a_up + a_down + a_left + a_right)
            
            # Up neighbor
            if i > 0:
                rows.append(k)
                cols.append((i-1) * n_int + j)
                data.append(-a_up)
            
            # Down neighbor
            if i < n_int - 1:
                rows.append(k)
                cols.append((i+1) * n_int + j)
                data.append(-a_down)
                
            # Left neighbor
            if j > 0:
                rows.append(k)
                cols.append(i * n_int + (j-1))
                data.append(-a_left)
                
            # Right neighbor
            if j < n_int - 1:
                rows.append(k)
                cols.append(i * n_int + (j+1))
                data.append(-a_right)
                
    # Construct sparse matrix
    A = sp.coo_matrix((data, (rows, cols)), shape=(n_int**2, n_int**2)).tocsr()
    
    # Solve the linear system
    u_int = spsolve(A, rhs)
    
    # Reconstruct the full 2D field with Dirichlet boundaries (u=0)
    u = np.zeros((n, n))
    u[1:-1, 1:-1] = u_int.reshape((n_int, n_int))
    
    return u

def main():
    parser = argparse.ArgumentParser(description="Generate 2D Darcy Flow dataset")
    parser.add_argument("--num_samples", type=int, default=100, help="Number of samples to generate")
    parser.add_argument("--resolution", type=int, default=64, help="Grid resolution (e.g., 64 for 64x64)")
    parser.add_argument("--output_path", type=str, default="data/darcy_data.npz", help="Output file path (.npz)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    
    a_data = np.zeros((args.num_samples, args.resolution, args.resolution))
    u_data = np.zeros((args.num_samples, args.resolution, args.resolution))
    
    print(f"Generating {args.num_samples} samples of Darcy flow at {args.resolution}x{args.resolution} resolution...")
    
    for i in range(args.num_samples):
        if (i + 1) % 10 == 0 or i == 0:
            print(f"Generating sample {i + 1}/{args.num_samples}")
            
        # 1. Generate Gaussian Random Field
        v = generate_grf(args.resolution)
        
        # 2. Transform to permeability field a(x,y) > 0
        # We use an exponential transformation to ensure positivity,
        # and scale it to have a reasonable contrast ratio.
        # Alternatively, a piecewise constant field can be generated by thresholding.
        a = np.exp(v)
        
        # 3. Solve Darcy equation
        u = solve_darcy(a, f_val=1.0)
        
        a_data[i] = a
        u_data[i] = u
        
    # Save the dataset
    np.savez_compressed(args.output_path, a=a_data, u=u_data)
    print(f"Dataset saved successfully to {args.output_path}")

if __name__ == "__main__":
    main()

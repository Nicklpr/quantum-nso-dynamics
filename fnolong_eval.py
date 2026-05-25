import torch
import numpy as np
import matplotlib.pyplot as plt

# Ensure these match your actual module filenames
from FNOdataset import QuantumTimeEvolutionDataset
from model_fno import TimeDomainFNO

# Maintain double-precision stability
torch.set_default_dtype(torch.float64)

def compute_Ze_expectation(rho_real_imag):
    """Compute the expectation value <Z_e> = Tr(rho * Z_e)"""
    Z_e_diag = torch.tensor([1, 1, 1, 1, -1, -1, -1, -1], dtype=torch.float64, device=rho_real_imag.device)
    rho_real = rho_real_imag[..., 0] 
    rho_diag = torch.diagonal(rho_real, dim1=-2, dim2=-1)
    Ze_expect = torch.sum(rho_diag * Z_e_diag, dim=-1)
    return Ze_expect.cpu().numpy()

def evaluate_long_horizon(model, device, num_blocks=4000, steps_per_block=500):
    """
    Analytically generates the exact ground truth block-by-block and evaluates 
    the FNO across a macro time horizon to reveal low-frequency coupling envelopes.
    """
    model.eval()
    
    # 1. Initialize dataset with dummy steps JUST to extract the physical parameters
    print("Loading physical parameters and quantum eigensystem...")
    base_dataset = QuantumTimeEvolutionDataset(num_samples=1, num_steps=10, t_max=0.1)
    
    E = base_dataset.E_true[0:1].to(device)      # [1, 8]
    V = base_dataset.V_true[0:1].to(device)      # [1, 8, 8]
    rho_0 = base_dataset.rho_0[0:1].to(device)   # [1, 8, 8]
    params = base_dataset.params[0:1].to(device) # [1, 5]
    
    # Recreate the local relative time grid the FNO expects
    local_t_grid = torch.linspace(0, 0.1, steps_per_block, dtype=torch.float64, device=device)
    input_t_local = local_t_grid[:-1].view(1, -1, 1) # [1, 499, 1]
    
    true_Ze_macro = []
    pred_Ze_macro = []
    
    # Pre-expand matrices for the analytical ground truth generator
    rho_0_expanded = rho_0.unsqueeze(1) 
    V_adj = V.conj().transpose(-1, -2)
    
    print(f"Generating and evaluating {num_blocks} blocks (Total: {num_blocks * 0.1} ns)...")
    for i in range(num_blocks):
        # A. Generate the precise global time grid for THIS specific block
        t_start = i * 0.1
        t_end = (i + 1) * 0.1
        t_grid_block = torch.linspace(t_start, t_end, steps_per_block, dtype=torch.float64, device=device)
        
        # B. Analytically compute the True Density Matrix for this block (Avoids T=0 bug)
        E_t = E.unsqueeze(1) * t_grid_block.view(1, -1, 1)
        U_diag = torch.exp(-1j * E_t)
        V_D = V.unsqueeze(1) * U_diag.unsqueeze(2)
        U_t = torch.matmul(V_D, V_adj.unsqueeze(1))
        
        U_t_adj = U_t.conj().transpose(-1, -2)
        rho_t = torch.matmul(torch.matmul(U_t, rho_0_expanded), U_t_adj)
        block_true_rho = torch.stack([rho_t.real, rho_t.imag], dim=-1) # Shape strictly [1, 500, 8, 8, 2]
        
        # C. Prepare shifted and scaled FNO Inputs
        rho_0_block = block_true_rho[:, 0:1, :, :, :]
        delta_rho_block = (block_true_rho - rho_0_block) * 1000.0
        input_delta = delta_rho_block[:, :-1, :, :, :] # Shape strictly [1, 499, 8, 8, 2]
        
        # D. Predict local window
        with torch.no_grad():
            pred_delta_block = model(input_delta, input_t_local, params)
            
        # E. Un-scale and re-anchor back to this window's absolute baseline
        pred_rho_block = rho_0_block + (pred_delta_block / 1000.0)
        
        # F. Calculate expectation values immediately to save gigabytes of RAM
        block_true_Ze = compute_Ze_expectation(block_true_rho[:, 1:, :, :, :])[0]
        block_pred_Ze = compute_Ze_expectation(pred_rho_block)[0]
        
        true_Ze_macro.append(block_true_Ze)
        pred_Ze_macro.append(block_pred_Ze)
        
        if (i + 1) % 500 == 0:
            print(f"Processed {i + 1} / {num_blocks} blocks...")
            
    # 3. Stitch the 1D scalars together
    print("Stitching timelines and computing Fourier transforms...")
    true_Ze = np.concatenate(true_Ze_macro)
    pred_Ze = np.concatenate(pred_Ze_macro)
    
    # Reconstruct time axis and convert to Microseconds (μs)
    dt = 0.1 / (steps_per_block - 1) # ns per step
    total_predicted_steps = len(true_Ze)
    time_steps_us = (np.arange(1, total_predicted_steps + 1) * dt) / 1000.0
    
    # ==========================================
    # Plotting Engine 
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))
    
    # Plot 1: Microsecond Macro Timeline Analysis
    ax1.plot(time_steps_us, true_Ze, label='Ground Truth', color='gray', linewidth=1.5, alpha=0.8)
    ax1.plot(time_steps_us, pred_Ze, label='Model: FNO Long Horizon', color='red', linestyle='--', linewidth=1.2)
    ax1.set_xlabel('Time (μs)', fontsize=12)
    ax1.set_ylabel(r'$\langle Z_e \rangle$', fontsize=12)
    ax1.set_title('Time Domain Analysis: Macro Envelope Modulation', fontsize=14)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.2)
    
    # Plot 2: High-Resolution Fourier Spectrum
    window = np.hanning(len(time_steps_us))
    true_fft = np.fft.rfft(true_Ze * window)
    pred_fft = np.fft.rfft(pred_Ze * window)
    
    dt_ns = dt
    freqs = np.fft.rfftfreq(len(time_steps_us), d=dt_ns)
    
    ax2.plot(freqs, np.abs(true_fft), label='True Spectrum', color='gray', linewidth=2)
    ax2.plot(freqs, np.abs(pred_fft), label='FNO Spectrum', color='red', linestyle='--', linewidth=1.5)
    ax2.set_xlabel('Frequency (GHz)', fontsize=12)
    ax2.set_ylabel('Amplitude', fontsize=12)
    ax2.set_title('Macro Fourier Analysis (Fine Structure)', fontsize=14)
    
    ax2.set_xlim([0, 1.5]) # Adjust range to focus on fine coupling splitting components
    ax2.legend()
    ax2.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.show()

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using execution device: {device}")
    
    model = TimeDomainFNO(modes=64, width=64, num_layers=4).to(device)
    
    model_path = "fno_quantum_model.pth"
    print(f"Loading weights from {model_path}...")
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("✅ Weights loaded perfectly.")
    except FileNotFoundError:
        print(f"❌ Error: Check that '{model_path}' is placed in this directory.")
        return

    # Slices up to 400 ns (0.4 μs) total length
    evaluate_long_horizon(
        model=model, 
        device=device, 
        num_blocks=4000, 
        steps_per_block=500
    )

if __name__ == "__main__":
    main()
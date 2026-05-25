import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# Import your custom modules (Ensure these match your file names exactly)
from FNOdataset import QuantumTimeEvolutionDataset
from model_fno import TimeDomainFNO

# Set global precision to match the dataset and training script
torch.set_default_dtype(torch.float64)

# ==========================================
# 1. Helper Functions
# ==========================================
def compute_Ze_expectation(rho_real_imag):
    """Compute the expectation value <Z_e> = Tr(rho * Z_e)"""
    Z_e_diag = torch.tensor([1, 1, 1, 1, -1, -1, -1, -1], dtype=torch.float64, device=rho_real_imag.device)
    rho_real = rho_real_imag[..., 0] 
    rho_diag = torch.diagonal(rho_real, dim1=-2, dim2=-1)
    Ze_expect = torch.sum(rho_diag * Z_e_diag, dim=-1)
    return Ze_expect.cpu().numpy()

# ==========================================
# 2. Main Plotting & Evaluation Function
# ==========================================
def evaluate_and_plot(model, test_loader, device, sample_idx=0):
    """
    Runs a forward pass on a test batch and plots the physics results.
    """
    model.eval()
    
    print("Generating test batch on the fly...")
    batch = next(iter(test_loader))
    params = batch['params'].to(device)
    true_rho = batch['rho_seq'].to(device)
    
    B, T, _, _, _ = true_rho.shape

    # Defensive check: Ensure t_grid is always perfectly shaped as (B, T, 1)
    if 't_grid' in batch:
        t_grid = batch['t_grid'].to(device)
        if t_grid.dim() == 2:
            t_grid = t_grid.unsqueeze(-1)
        elif t_grid.dim() == 1:
            t_grid = t_grid.view(1, -1, 1).expand(B, -1, -1)
    else:
        base_grid = torch.linspace(0, 0.1, T, dtype=torch.float64, device=device)
        t_grid = base_grid.view(1, -1, 1).expand(B, -1, -1)

    with torch.no_grad():
        # 1. Extract the initial state frame (B, 1, 8, 8, 2)
        rho_0 = true_rho[:, 0:1, :, :, :]
        
        # 2. Apply Delta Shift and Scale (Matches training normalization perfectly)
        delta_rho_seq = (true_rho - rho_0) * 1000.0
        
        # 3. Setup autoregressive inputs matching timeline cuts
        input_delta = delta_rho_seq[:, :-1, :, :, :]
        input_t = t_grid[:, :-1, :]
        
        # 4. Forward execution through FNO
        pred_delta = model(input_delta, input_t, params)
        
        # 5. Un-scale and re-anchor back to absolute physical values
        # Corrected broadcasting fix: size 1 automatically expands to size 499
        pred_rho = rho_0 + (pred_delta / 1000.0)
    
    # Extract specific indexed sample for rendering
    true_rho_sample = true_rho[sample_idx, 1:] 
    pred_rho_sample = pred_rho[sample_idx]
    time_steps = t_grid[0, 1:, 0].cpu().numpy()
    
    print("Calculating Expectation Values...")
    true_Ze = compute_Ze_expectation(true_rho_sample.unsqueeze(0))[0]
    pred_Ze = compute_Ze_expectation(pred_rho_sample.unsqueeze(0))[0]
    
    # ==========================================
    # Plotting Engine
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot 1: Time Domain <Z_e> Evolution
    ax1.plot(time_steps, true_Ze, label='Ground Truth', color='black', linewidth=2)
    ax1.plot(time_steps, pred_Ze, label='FNO Prediction', color='red', linestyle='dashed', linewidth=2)
    ax1.set_xlabel('Time (ns)', fontsize=12)
    ax1.set_ylabel(r'Expectation Value $\langle Z_e \rangle$', fontsize=12)
    ax1.set_title('Electron Spin Z Evolution', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Fourier Spectral Analysis
    window = np.hanning(len(time_steps))
    true_fft = np.fft.rfft(true_Ze * window)
    pred_fft = np.fft.rfft(pred_Ze * window)
    
    dt = time_steps[1] - time_steps[0]
    freqs = np.fft.rfftfreq(len(time_steps), d=dt)
    
    ax2.plot(freqs, np.abs(true_fft), label='True Spectrum', color='black', linewidth=2)
    ax2.plot(freqs, np.abs(pred_fft), label='FNO Predicted Spectrum', color='red', linestyle='dashed', linewidth=2)
    ax2.set_xlabel('Frequency (GHz)', fontsize=12)
    ax2.set_ylabel('Amplitude', fontsize=12)
    ax2.set_title(r'Fourier Spectrum of $\langle Z_e \rangle$', fontsize=14)
    ax2.set_xlim([0, max(freqs)/2])
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# ==========================================
# 3. Script Entrypoint
# ==========================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Configurations matching your training configuration setups
    num_samples = 16
    num_steps = 500
    t_max = 0.1
    
    print("Initializing Dataset Loader...")
    dataset = QuantumTimeEvolutionDataset(num_samples=num_samples, num_steps=num_steps, t_max=t_max)
    test_loader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    print("Initializing Architecture Model...")
    model = TimeDomainFNO(modes=64, width=64, num_layers=4).to(device)
    
    model_path = "fno_quantum_model.pth"
    print(f"Loading pre-trained weights from {model_path}...")
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("✅ Weights loaded cleanly!")
    except FileNotFoundError:
        print(f"❌ Error: Model weights file '{model_path}' not found in this directory.")
        return
    except RuntimeError as e:
        print(f"❌ Structural Architecture Error: Verify hyperparameters matched configuration setups.\nDetails: {e}")
        return

    # Trigger visualization logic
    # Adjust sample_idx (0 to 15) to inspect different physics trajectories
    evaluate_and_plot(model, test_loader, device, sample_idx=0)

if __name__ == "__main__":
    main()
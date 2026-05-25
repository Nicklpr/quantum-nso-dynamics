import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import numpy as np
import matplotlib.pyplot as plt
import os

# Import the dataset and model classes we wrote earlier
# Make sure dataset.py and model.py are in the same directory
from FNOdataset import QuantumTimeEvolutionDataset
from model_fno import TimeDomainFNO

# Set global precision to match the dataset
torch.set_default_dtype(torch.float64)

# ==========================================
# 1. Loss Function: Relative L2 Loss
# ==========================================
class H1Loss(object):
    def __init__(self, p=2, alpha=0.1, reduction='mean'):
        """
        Sobolev H1 loss that minimizes both value error and derivative error.
        :param alpha: Weight of the derivative penalty (higher = smoother curve)
        """
        super(H1Loss, self).__init__()
        self.p = p
        self.alpha = alpha
        self.reduction = reduction

    def __call__(self, x, y):
        num_examples = x.size(0)
        
        # 1. Standard L2 Value Loss
        x_flat = x.reshape(num_examples, -1)
        y_flat = y.reshape(num_examples, -1)
        rel_l2 = torch.norm(x_flat - y_flat, self.p, 1) / torch.norm(y_flat, self.p, 1)
        l2_loss = torch.mean(rel_l2) if self.reduction == 'mean' else torch.sum(rel_l2)
        
        # 2. Derivative Loss (Finite differences along the Time axis, dim=1)
        # Calculates the slope changes step-to-step
        x_diff = x[:, 1:, ...] - x[:, :-1, ...]
        y_diff = y[:, 1:, ...] - y[:, :-1, ...]
        
        x_diff_flat = x_diff.reshape(num_examples, -1)
        y_diff_flat = y_diff.reshape(num_examples, -1)
        
        # Avoid division by zero if the derivative norm is extremely small
        y_diff_norm = torch.norm(y_diff_flat, self.p, 1) + 1e-8
        rel_h1 = torch.norm(x_diff_flat - y_diff_flat, self.p, 1) / y_diff_norm
        h1_loss = torch.mean(rel_h1) if self.reduction == 'mean' else torch.sum(rel_h1)
        
        # Total Loss combining values and derivatives
        return l2_loss + self.alpha * h1_loss

# ==========================================
# 2. Visualization & Evaluation Functions
# ==========================================
def compute_Ze_expectation(rho_real_imag):
    """Compute the expectation value <Z_e> = Tr(rho * Z_e)"""
    Z_e_diag = torch.tensor([1, 1, 1, 1, -1, -1, -1, -1], dtype=torch.float64, device=rho_real_imag.device)
    rho_real = rho_real_imag[..., 0] 
    rho_diag = torch.diagonal(rho_real, dim1=-2, dim2=-1)
    Ze_expect = torch.sum(rho_diag * Z_e_diag, dim=-1)
    return Ze_expect.cpu().numpy()

def plot_training_loss(train_losses, test_losses):
    """Plot the training and testing loss decay over epochs."""
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label='Train L2 Loss', color='blue', linewidth=2)
    plt.plot(test_losses, label='Test L2 Loss', color='orange', linewidth=2, linestyle='--')
    plt.yscale('log') 
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Relative L2 Loss (Log Scale)', fontsize=12)
    plt.title('FNO Training and Validation Loss Decay', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def plot_results(model, test_loader, dataset_t_grid, device, sample_idx=0):
    """Perform prediction on a test sample and plot <Z_e> and its Fourier spectrum."""
    model.eval()
    batch = next(iter(test_loader))
    params = batch['params'].to(device)
    true_rho = batch['rho_seq'].to(device)
    
    B, T, _, _, _ = true_rho.shape
    t_grid = dataset_t_grid.view(1, -1, 1).expand(B, -1, -1).to(device)
    
    with torch.no_grad():
        # Apply identical Delta Shift and Scale used during training to prevent bugs
        rho_0 = true_rho[:, 0:1, :, :, :]
        delta_rho_seq = (true_rho - rho_0) * 1000.0
        
        input_delta = delta_rho_seq[:, :-1, :, :, :]
        input_t = t_grid[:, :-1, :]
        
        pred_delta = model(input_delta, input_t, params)
        
        # Un-scale and re-anchor back to absolute values to calculate expectation values
        pred_rho = rho_0 + (pred_delta / 1000.0)
    
    true_rho_sample = true_rho[sample_idx, 1:] 
    pred_rho_sample = pred_rho[sample_idx]
    time_steps = t_grid[0, 1:, 0].cpu().numpy()
    
    true_Ze = compute_Ze_expectation(true_rho_sample.unsqueeze(0))[0]
    pred_Ze = compute_Ze_expectation(pred_rho_sample.unsqueeze(0))[0]
    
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
# 3. Main Training Pipeline
# ==========================================
def train_fno(save_path="fno_quantum_model.pth"):
    # Hyperparameters
    batch_size = 64
    learning_rate = 0.001
    epochs = 100
    num_samples = 5000     
    num_steps = 500        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Using device: {device}")

    # 1. Prepare Data
    print("Generating dataset...")
    dataset = QuantumTimeEvolutionDataset(num_samples=num_samples, num_steps=num_steps, t_max=0.1)
    
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 2. Initialize Model (Modes restored to 64 for optimal expressiveness)
    model = TimeDomainFNO(modes=64, width=64, num_layers=4).to(device)
    
    # 3. Optimizer and Loss
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=20, gamma=0.5) 
    myloss = H1Loss(p=2, alpha=0.5, reduction='mean')

    # Lists to store loss history for plotting
    history_train_loss = []
    history_test_loss = []

    # 4. Training Loop
    print("Starting training...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for batch in train_loader:
            rho_seq = batch['rho_seq'].to(device) 
            params = batch['params'].to(device)
            
            # Safe fall-back check for t_grid presence inside batch
            if 't_grid' in batch:
                t_grid = batch['t_grid'].to(device)
            else:
                t_grid = dataset.t_grid.view(1, -1, 1).expand(rho_seq.shape[0], -1, -1).to(device)
            
            # 1. Extract the initial state frame (B, 1, 8, 8, 2)
            rho_0 = rho_seq[:, 0:1, :, :, :] 
            
            # 2. Shift and scale the entire sequence down to O(1) dimensions
            delta_rho_seq = (rho_seq - rho_0) * 1000.0
            
            # 3. Split into inputs and targets for the FNO
            input_delta = delta_rho_seq[:, :-1, :, :, :]
            target_delta = delta_rho_seq[:, 1:, :, :, :]
            input_t = t_grid[:, :-1, :]
            
            optimizer.zero_grad()
            
            # 4. Predict the clean deviation sequence
            pred_delta = model(input_delta, input_t, params)
            
            # 5. Calculate loss on the normalized scale
            loss = myloss(pred_delta, target_delta)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        train_loss /= len(train_loader)
        scheduler.step()
        
        # Validation Block (Indentation fixed, missing and incorrect variable references resolved)
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for batch in test_loader:
                params = batch['params'].to(device)
                rho_seq = batch['rho_seq'].to(device)
                
                if 't_grid' in batch:
                    t_grid = batch['t_grid'].to(device)
                else:
                    t_grid = dataset.t_grid.view(1, -1, 1).expand(rho_seq.shape[0], -1, -1).to(device)
                
                # 1. Extract the initial state frame
                rho_0 = rho_seq[:, 0:1, :, :, :]
                
                # 2. Shift and scale matching training configurations
                delta_rho_seq = (rho_seq - rho_0) * 1000.0
                
                # 3. Split inputs and targets using the scaled delta matrices
                input_delta = delta_rho_seq[:, :-1, :, :, :]
                target_delta = delta_rho_seq[:, 1:, :, :, :]
                input_t = t_grid[:, :-1, :]
                
                # 4. Forward execution over test batches
                pred_delta = model(input_delta, input_t, params)
                
                # 5. Calculate validation metric over matching scale definitions
                loss = myloss(pred_delta, target_delta)
                test_loss += loss.item()
                
        test_loss /= len(test_loader)
        
        # Store for visualization
        history_train_loss.append(train_loss)
        history_test_loss.append(test_loss)
        
        print(f"Epoch [{epoch+1}/{epochs}] | Train L2: {train_loss:.6f} | Test L2: {test_loss:.6f} | LR: {scheduler.get_last_lr()[0]:.6f}")

    # ==========================================
    # 5. Save Model and Visualize
    # ==========================================
    print(f"Training complete! Saving model to {save_path}...")
    torch.save(model.state_dict(), save_path)
    
    print("Generating training plots...")
    plot_training_loss(history_train_loss, history_test_loss)
    
    print("Visualizing physical predictions on test set...")
    plot_results(model, test_loader, dataset.t_grid, device, sample_idx=0)

if __name__ == "__main__":
    train_fno(save_path="fno_quantum_model.pth")
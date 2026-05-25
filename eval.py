import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
import os

# 强制全局双精度
torch.set_default_dtype(torch.float64)

from model import QuantumNeuralSpectralOperator

def build_hamiltonian_mhz(params):
    """物理 Ground Truth 构建函数"""
    device = params.device 
    I = torch.eye(2, dtype=torch.complex128, device=device)
    sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128, device=device)
    sx = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128, device=device)
    sy = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128, device=device)
    
    def kron3(A, B, C):
        return torch.kron(torch.kron(A, B), C)
        
    Sz1, Sz2, Sz3 = kron3(sz, I, I), kron3(I, sz, I), kron3(I, I, sz)
    S1_dot_S2 = kron3(sx, sx, I) + kron3(sy, sy, I) + kron3(sz, sz, I)
    S1_dot_S3 = kron3(sx, I, sx) + kron3(sy, I, sy) + kron3(sz, I, sz)
    
    w_e, w_n1, w_n2, A_1, A_2 = [params[:, i].view(-1, 1, 1) for i in range(5)]
    H = - (w_e * Sz1.unsqueeze(0)) - (w_n1 * Sz2.unsqueeze(0)) - (w_n2 * Sz3.unsqueeze(0)) + \
        (A_1 * S1_dot_S2.unsqueeze(0)) + (A_2 * S1_dot_S3.unsqueeze(0))
    return H

def evaluate_models_one_by_one(model_configs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 开始逐一评估模型并生成独立图像...")

    # 1. 生成全局唯一的 Ground Truth 基准
    # --------------------------------------------------
    w_e = torch.empty(1, 1).uniform_(2000.0, 3000.0)
    w_n1, w_n2 = torch.empty(1, 1).uniform_(10.0, 50.0), torch.empty(1, 1).uniform_(10.0, 50.0)
    A_1, A_2 = torch.empty(1, 1).uniform_(1, 10), torch.empty(1, 1).uniform_(1, 10)
    params_mhz = torch.cat([w_e, w_n1, w_n2, A_1, A_2], dim=1).to(device)
    
    num_pts = 10000
    t_max = 1.0
    t_seq = torch.linspace(0, t_max, num_pts, device=device).unsqueeze(0)
    dt = t_max / num_pts

    psi = torch.zeros((8, 1), dtype=torch.complex128, device=device)
    psi[0, 0], psi[4, 0] = 1.0/np.sqrt(2), 1.0/np.sqrt(2)
    rho_0 = (psi @ psi.conj().T).unsqueeze(0)

    # 计算真实轨迹
    H_true = build_hamiltonian_mhz(params_mhz)
    E, V = torch.linalg.eigh(H_true)
    U = V.unsqueeze(1) @ torch.diag_embed(torch.exp(-1j * E.unsqueeze(1) * t_seq.unsqueeze(-1))) @ V.unsqueeze(1).conj().transpose(-1, -2)
    rho_true = U @ rho_0.unsqueeze(1) @ U.conj().transpose(-1, -2)
    
    sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128, device=device)
    Z_e = torch.kron(torch.kron(sz, torch.eye(2, device=device)), torch.eye(2, device=device))
    z_true = torch.diagonal(rho_true @ Z_e, dim1=-2, dim2=-1).sum(dim=-1).real.cpu().numpy()[0]
    
    fft_true = np.abs(rfft(z_true))
    freqs = rfftfreq(num_pts, d=dt)
    peak_freq = freqs[1:][np.argmax(fft_true[1:])]

    # 2. 遍历模型：每个模型产生一组独立的窗口
    # --------------------------------------------------
    for label, path in model_configs.items():
        print(f"📈 正在分析模型: {label}")
        if not os.path.exists(path):
            print(f"❌ 找不到模型文件: {path}，跳过。")
            continue

        model = QuantumNeuralSpectralOperator(param_dim=5, state_size=8, d_model=256, nhead=4, num_layers=3).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()

        with torch.no_grad():
            params_norm = params_mhz / torch.tensor([2500.0, 25.0, 25.0, 15, 15], device=device)
            _, rho_pred = model(params_norm, t_seq, rho_0)
            z_pred = torch.diagonal(rho_pred @ Z_e, dim1=-2, dim2=-1).sum(dim=-1).real.cpu().numpy()[0]
            fft_pred = np.abs(rfft(z_pred))
            # ==========================================
    # 🚀 模型预测流
    # ==========================================
            scale_factor = torch.tensor([2500.0, 25.0, 25.0, 15, 15], device=device)
            params_norm = params_mhz / scale_factor

                # 获取预测的哈密顿量和密度矩阵轨迹
            H_pred, rho_pred_seq = model(params_norm, t_seq, rho_0)

            # ==========================================
            # 📏 真实物理推演 (Ground Truth)
            # ==========================================
            H_true = build_hamiltonian_mhz(params_mhz)
            
            # ... (保持你原有的 U_true 和 rho_true_seq 的计算代码不变) ...

            # ==========================================
            # 🔬 新增评估指标：哈密顿量误差 & 轨迹保真度
            # ==========================================
            # 1. 哈密顿量矩阵范数误差 (分离对角线与非对角线)
            diff_H = H_pred - H_true
            diag_mask = torch.eye(8, dtype=torch.bool, device=device)
            off_diag_mask = ~diag_mask
            
            # 计算 Frobenius 范数 (或平均绝对误差)
            err_H_diag = torch.mean(torch.abs(diff_H[..., diag_mask])).item()
            err_H_off_diag = torch.mean(torch.abs(diff_H[..., off_diag_mask])).item()
            
            print(f"\n📊 哈密顿量绝对误差评估 (MHz):")
            print(f"   对角线误差 (主频): {err_H_diag:.2e}")
            print(f"   非对角线误差 (耦合): {err_H_off_diag:.2e}")

            # 2. 轨迹保真度 (Fidelity Trace)
            # 计算每一刻的 Tr(rho_true * rho_pred)
            overlap_seq = torch.diagonal(torch.matmul(rho_true, rho_pred_seq), dim1=-2, dim2=-1).sum(dim=-1).real
            fidelity_np = overlap_seq[0].cpu().numpy()
            
            # 计算整个轨迹的平均不保真度 (Infidelity)
            mean_infidelity = 1.0 - np.mean(fidelity_np)
            print(f"   平均轨迹不保真度 (1 - F): {mean_infidelity:.2e}\n")

        # --- 独立图 1：时域细节 ---
        plt.figure(figsize=(12, 6), dpi=120)
        plt.plot(t_seq.cpu().numpy()[0], z_true, color='black', lw=3, alpha=0.4, label='Ground Truth')
        plt.plot(t_seq.cpu().numpy()[0], z_pred, color='red', lw=1.5, linestyle='--', label=f'Model: {label}')
        plt.title(f"Time Domain Analysis: {label}", fontsize=14, fontweight='bold')
        plt.xlabel("Time (μs)")
        plt.ylabel("<Ze>")
        plt.xlim(0, 0.4) # 聚焦前段细节
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"Detail_{label}_Time.png")

        # --- 独立图 2：频域细节 ---
# --- 独立图 2：频域细节 (智能动态拉宽版) ---
        plt.figure(figsize=(12, 6), dpi=120)
        plt.semilogy(freqs, fft_true, color='black', lw=3, alpha=0.4, label='Truth FFT')
        plt.semilogy(freqs, fft_pred, color='blue', lw=1.5, linestyle='--', label=f'Model: {label} FFT')
        plt.title(f"FFT Spectrum Analysis: {label}", fontsize=14, fontweight='bold')
        plt.xlabel("Frequency (MHz)")
        plt.ylabel("Amplitude (Log Scale)")
            
        # ==========================================
        # 🌟 智能动态频率范围计算算法
        # 自动框定差距极大的多个频率峰值 (例如 30MHz 和 2500MHz)
        # ==========================================
        # 1. 找出真实和预测数据中最大的峰值 (忽略 0Hz 直流分量)
        max_amp = max(np.max(fft_true[1:]), np.max(fft_pred[1:]))
        
        # 2. 设定一个本底噪声阈值：只看大于最大峰值 0.5% 的所有频率
        threshold = max_amp * 0.005 
        
        # 3. 找出所有“浮出水面”的频率索引
        sig_indices_true = np.where(fft_true[1:] > threshold)[0] + 1
        sig_indices_pred = np.where(fft_pred[1:] > threshold)[0] + 1
        all_sig_indices = np.concatenate([sig_indices_true, sig_indices_pred])
        
        # 4. 根据最高频和最低频拉宽 X 轴视角
        if len(all_sig_indices) > 0:
            min_freq = freqs[np.min(all_sig_indices)]
            max_freq = freqs[np.max(all_sig_indices)]
            # 左右各留出一定余量（至少 50 MHz）以便看清边缘的峰
            padding = max(50.0, (max_freq - min_freq) * 0.1)
            plt.xlim(max(0, min_freq - padding), max_freq + padding)
        else:
            plt.xlim(0, 3000) # 兜底范围
        # ==========================================

        plt.legend()
        plt.grid(True, which='both', alpha=0.2)
        plt.tight_layout()
        plt.savefig(f"Detail_{label}_FFT.png")

                # 在原有的绘图代码后面，新增一张图
        plt.figure(figsize=(10, 4), dpi=120)
        # 画出 1 - Fidelity (使用对数坐标)，完美时应贴近 0
        infidelity_seq = 1.0 - fidelity_np
        
        # 防止 log(0) 报错，加上 1e-15 的底噪
# 把 t_seq 从 GPU 拉回 CPU，转成 numpy，并取出第 0 个 Batch 变成一维数组
        plt.semilogy(t_seq.cpu().numpy()[0], infidelity_seq + 1e-15, color='purple', lw=2, label='Infidelity (1 - F)')
        plt.title("State Fidelity Error Over Time", fontsize=14, fontweight='bold')
        plt.xlabel("Time (μs)", fontsize=12)
        plt.ylabel("Infidelity (Log Scale)", fontsize=12)
        plt.xlim(0, t_max)
        plt.grid(True, which='both', alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig("Evaluation_Fidelity_Trace.png")

        print(f"✅ {label} 的图像已生成：Detail_{label}_Time.png 和 Detail_{label}_FFT.png")


    print("\n所有评估已完成。每个模型均已生成独立的时域图和频域图。")
    # 如果在本地运行，这会弹出所有窗口
    # plt.show()

if __name__ == "__main__":
    # 配置你的模型
    eval_list = {
        "Baseline": "nso_quantum_epoch_H_mask_100.pth",
        "PhysicsMask": "nso_quantum_epoch_H_maskloss_100.pth",
        "FinalOptim": "nso_quantum_epoch_Honly_Pmaskloss_100.pth"
    }
    evaluate_models_one_by_one(eval_list)
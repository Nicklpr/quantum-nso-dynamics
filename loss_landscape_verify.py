import torch
import numpy as np
import matplotlib.pyplot as plt
from loss import QuantumPhysicsLoss_NSO  # 导入你的 Loss 类

# 强制使用双精度复数/浮点数，防止量子模拟时的数值截断误差
torch.set_default_dtype(torch.float64)

def simulate_evolution(params, t_seq, rho_0, loss_fn, device):
    """
    一个轻量级的解析演化模拟器。
    接收物理参数，返回哈密顿量 H 和 密度矩阵时间序列 rho_seq
    """
    # 1. 根据参数构建哈密顿量 (调用你的代码)
    H = loss_fn.build_hamiltonian(params, device)  # (B, 8, 8)
    
    # 2. 对角化 (完美模拟你网络中的 eigh 操作)
    L, V = torch.linalg.eigh(H)  # L: (B, 8), V: (B, 8, 8)
    
    # 3. 构造时间演化算符 U(t) = V * exp(-i * D * t) * V^\dagger
    # 为了支持 Batch 和 Sequence，扩展维度
    B = params.shape[0]
    S = t_seq.shape[0]
    L_expanded = L.unsqueeze(1)  # (B, 1, 8)
    t_expanded = t_seq.unsqueeze(0).unsqueeze(2).to(device)  # (1, S, 1)
    
    # 相位矩阵 exp(-iEt)
    U_diag = torch.exp(-1j * L_expanded * t_expanded)  # (B, S, 8)
    U_diag_mat = torch.diag_embed(U_diag)  # (B, S, 8, 8)
    
    V_expanded = V.unsqueeze(1)  # (B, 1, 8, 8)
    U = V_expanded @ U_diag_mat @ V_expanded.conj().transpose(-1, -2)  # (B, S, 8, 8)
    
    # 4. 演化初始态 rho(t) = U(t) * rho_0 * U^\dagger(t)
    rho_0_expanded = rho_0.view(1, 1, 8, 8).expand(B, S, 8, 8).to(device)
    rho_seq = U @ rho_0_expanded @ U.conj().transpose(-1, -2)
    
    return H, rho_seq

def run_landscape_experiment():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 初始化你的 Loss 函数
    loss_fn = QuantumPhysicsLoss_NSO(alpha_mse=1.0, alpha_fid=1.0, alpha_obs=1.0, alpha_ham=1.0).to(device)
    
    # ==========================================
    # 1. 设定物理“真实环境” (Ground Truth)
    # ==========================================
    # 参数顺序: [w_e, w_m1, w_m2, g_1, g_2]
    # 这里设置高频电子，低频核，以及微弱耦合
    true_params = torch.tensor([[1000.0, 100.0, 50.0, 5.0, 2.0]], device=device)
    true_w_e = true_params[0, 0].item()
    
    # 构造一个初始态: 电子在叠加态 |+>, 核在基态 |0>
    state_0 = torch.tensor([1, 0], dtype=torch.complex128, device=device)
    state_plus = torch.tensor([1/np.sqrt(2), 1/np.sqrt(2)], dtype=torch.complex128, device=device)
    psi_0 = torch.kron(torch.kron(state_plus, state_0), state_0).unsqueeze(1)  # (8, 1)
    rho_0 = psi_0 @ psi_0.conj().transpose(-1, -2)  # (8, 8)
    
    # 设定时间序列 (例如 1 微秒，采样 200 个点)
    t_seq = torch.linspace(0, 1.0, 200, device=device)
    
    # 生成真实的演化轨迹和观测量
    print("Generating Ground Truth trajectories...")
    H_true, target_rho_seq = simulate_evolution(true_params, t_seq, rho_0, loss_fn, device)
    
    # 预计算真实的 Z 期望轨迹
    Z_e = loss_fn._kron3(loss_fn.sigma_z.to(device), loss_fn.I2.to(device), loss_fn.I2.to(device))
    target_exp_Z_seq = torch.diagonal(torch.matmul(target_rho_seq, Z_e.unsqueeze(0).unsqueeze(0)), dim1=-2, dim2=-1).sum(dim=-1).real

    # ==========================================
    # 2. 模拟网络预测并扫描参数空间 (Ablation Scan)
    # ==========================================
    # 我们让 w_e (电子塞曼频率) 在真实值附近偏移 [-50, +50]
    scan_range = np.linspace(true_w_e - 50, true_w_e + 50, 400)
    
    loss_records = {"ham": [], "obs": [], "fid": [], "mse": []}
    
    print("Scanning parameter space and calculating losses...")
    for w in scan_range:
        # 伪造网络的预测参数 (除了 w_e 错了，其他都对)
        pred_params = true_params.clone()
        pred_params[0, 0] = w
        
        # 模拟网络输出 H_net 和演化轨迹
        H_net, rho_pred_seq = simulate_evolution(pred_params, t_seq, rho_0, loss_fn, device)
        
        # 将网络预测值和 Ground Truth 送入你的 Loss 函数
        # 注意: 你的 forward 中 H_true 是由传入的 params 构建的，因此这里必须传入 true_params 作为监督标签
        _, loss_dict = loss_fn(H_net, rho_pred_seq, true_params, target_rho_seq, target_exp_Z_seq)
        
        # 记录每种 Loss 的标量值
        for key in loss_records:
            loss_records[key].append(loss_dict[key])

    # ==========================================
    # 3. 数据可视化 (归一化以便在同一张图上比较形状)
    # ==========================================
    print("Plotting Loss Landscape...")
    plt.figure(figsize=(10, 6))
    
    colors = {"ham": "black", "obs": "red", "fid": "blue", "mse": "green"}
    labels = {
        "ham": r"$\mathcal{L}_{ham}$ (Smooth Convex)", 
        "obs": r"$\mathcal{L}_{obs}$ (Highly Non-convex)", 
        "fid": r"$\mathcal{L}_{fid}$ (Local Minima)", 
        "mse": r"$\mathcal{L}_{mse}$ (Trajectory Error)"
    }
    
    for key in loss_records:
        arr = np.array(loss_records[key])
        # 核心技巧：Min-Max 归一化。因为观测量可能放大了 1e5 倍，强行画在一起看不出形状
        # 我们只关心“地形的起伏程度”，所以将它们压缩到 0 ~ 1 区间
        arr_normalized = (arr - np.min(arr)) / (np.max(arr) - np.min(arr) + 1e-12)
        
        linewidth = 3 if key == "ham" else 1.5
        alpha = 1.0 if key == "ham" else 0.7
        plt.plot(scan_range, arr_normalized, label=labels[key], color=colors[key], linewidth=linewidth, alpha=alpha)

    # 标记 Ground Truth 的真实位置
    plt.axvline(x=true_w_e, color='grey', linestyle='--', label='Ground Truth ($w_e=1000$)')
    
    plt.title("Loss Landscape: Hamiltonian vs. Trajectory Losses", fontsize=14, fontweight='bold')
    plt.xlabel(r"Predicted Electron Frequency ($w_e$)", fontsize=12)
    plt.ylabel("Normalized Loss Value", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig("loss_landscape_ablation.png", dpi=300)
    print("Experiment finished! Please check 'loss_landscape_ablation.png'.")

if __name__ == "__main__":
    run_landscape_experiment()
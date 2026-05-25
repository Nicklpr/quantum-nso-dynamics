import torch
import torch.nn as nn
torch.set_default_dtype(torch.float64)

class QuantumPhysicsLoss_NSO(nn.Module):
    # 移除了无效的 pinn, energy, purity 权重，加入了 ham (哈密顿量重建) 权重
    def __init__(self, alpha_mse=1.0, alpha_fid=0.1, alpha_obs=1.0, alpha_ham=10.0):
        super().__init__()
        self.alpha_mse = alpha_mse
        self.alpha_fid = alpha_fid
        self.alpha_obs = alpha_obs
        self.alpha_ham = alpha_ham # 强烈建议早期设大一点，让网络迅速找准能级

        # 预先定义好泡利矩阵张量
        self.sigma_x = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
        self.sigma_y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
        self.sigma_z = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
        self.I2 = torch.eye(2, dtype=torch.complex128)

    def _kron3(self, A, B, C):
        AB = torch.kron(A, B)
        return torch.kron(AB, C)

    def build_hamiltonian(self, params, device):
        """完全沿用你写好的真实哈密顿量构建函数"""
        B = params.shape[0]
        self.sigma_x = self.sigma_x.to(device)
        self.sigma_y = self.sigma_y.to(device)
        self.sigma_z = self.sigma_z.to(device)
        self.I2 = self.I2.to(device)

        Z_e = self._kron3(self.sigma_z, self.I2, self.I2)
        X_e = self._kron3(self.sigma_x, self.I2, self.I2)
        Y_e = self._kron3(self.sigma_y, self.I2, self.I2)
        Z_m1 = self._kron3(self.I2, self.sigma_z, self.I2)
        X_m1 = self._kron3(self.I2, self.sigma_x, self.I2)
        Y_m1 = self._kron3(self.I2, self.sigma_y, self.I2)
        Z_m2 = self._kron3(self.I2, self.I2, self.sigma_z)
        X_m2 = self._kron3(self.I2, self.I2, self.sigma_x)
        Y_m2 = self._kron3(self.I2, self.I2, self.sigma_y)

        w_e = params[:, 0].view(B, 1, 1)
        w_m1 = params[:, 1].view(B, 1, 1)
        w_m2 = params[:, 2].view(B, 1, 1)
        g_1 = params[:, 3].view(B, 1, 1)
        g_2 = params[:, 4].view(B, 1, 1)

        H_zeeman = -(w_e) * Z_e - (w_m1) * Z_m1 - (w_m2) * Z_m2
        H_int1 = (g_1) * (X_m1 @ X_e + Y_m1 @ Y_e + Z_m1 @ Z_e)
        H_int2 = (g_2) * (X_m2 @ X_e + Y_m2 @ Y_e + Z_m2 @ Z_e)
        
        return H_zeeman + H_int1 + H_int2

    # ==========================================
    # 🌟 NSO 全轨迹支持前向传播计算损失
    # ==========================================
    def forward(self, H_net, rho_pred_seq, params, target_rho_seq, target_exp_Z_seq):
        """
        参数:
        E_pred: 网络预测的能级 (B, 8)  --> 注意这里需要模型返回 E 和 V 供 Loss 计算！
        V_pred: 网络预测的基底 (B, 8, 8) 
        rho_pred_seq: 预测的完整轨迹 [B, S, 8, 8]
        params: 物理参数 [B, 5]
        target_rho_seq: 真实的轨迹 [B, S, 8, 8]
        target_exp_Z_seq: 真实的 Z 期望轨迹 [B, S]
        """
        device = rho_pred_seq.device
        
# ==========================================
        # 1. Hamiltonian Reconstruction Loss (新核心)
        # ==========================================
        H_true = self.build_hamiltonian(params, device) # (B, 8, 8)
        
        # E_complex = E_pred.to(dtype=torch.complex128)
        # D_E = torch.diag_embed(E_complex)
        # H_net = V_pred @ D_E @ V_pred.conj().transpose(-1, -2) # (B, 8, 8)

        
        diff_H = H_net - H_true
        
        # 🚨 核心改造：对角线与非对角线分离 🚨
        diag_mask_H = torch.eye(diff_H.shape[-1], dtype=torch.bool, device=device)
        off_diag_mask_H = ~diag_mask_H
        
        diff_H_diag = diff_H[..., diag_mask_H]
        diff_H_off_diag = diff_H[..., off_diag_mask_H]
        true_H_off_diag = H_true[..., off_diag_mask_H]
        
        # 【对角线】主频（几千 MHz 的大数值）依然使用 MSE，保证高频信号快速收敛
        ham_mse_diag = torch.mean(diff_H_diag.real**2 + diff_H_diag.imag**2)
        
        # 🌟【非对角线】微小耦合改用 L1 Loss (绝对值误差)！🌟
        # 它可以保证微小误差依然能产生强劲且平稳的梯度，彻底告别梯度死锁！
        ham_l1_off_diag = torch.mean(torch.abs(diff_H_off_diag.real) + torch.abs(diff_H_off_diag.imag))
        # 防止小数值陷入梯度饥饿。分母加一个小 epsilon 防止除 0
        epsilon = 1e-4
        relative_error_real = torch.abs(diff_H_off_diag.real) / (torch.abs(true_H_off_diag.real) + epsilon)
        relative_error_imag = torch.abs(diff_H_off_diag.imag) / (torch.abs(true_H_off_diag.imag) + epsilon)
        
        ham_relative_off_diag = torch.mean(relative_error_real + relative_error_imag)
        weight_relative = 0.1 # 给一个较小的权重
        
        # 由于换成了 L1，且不包含平方缩放，权重下调至 1000.0 或 5000.0 即可
        # 这样总 loss 会落在合理的百/千量级，Adam 优化器将完美发挥作用！
        weight_ham_off_diag = 1000.0  
        # 在 loss.py 的 ham_loss 之后
        # 使用 Frobenius 范数强调整体矩阵结构的相似性，约束本征矢不偏离
        matrix_frob_loss = torch.linalg.matrix_norm(diff_H, ord='fro').mean()
        # 给予一个较小的权重，辅助 L1 和 MSE
        
        ham_loss = ham_mse_diag + weight_ham_off_diag * ham_l1_off_diag + weight_relative * ham_relative_off_diag
        ham_loss = ham_loss + 0.1 * matrix_frob_loss

        # ==========================================
        # 2. 轨迹 MSE Loss
        # ==========================================
        diff_rho = rho_pred_seq - target_rho_seq
        
        diag_mask = torch.eye(diff_rho.shape[-1], dtype=torch.bool, device=device)
        off_diag_mask = ~diag_mask
        
        diff_diag = diff_rho[..., diag_mask]
        diff_off_diag = diff_rho[..., off_diag_mask]
        
        mse_diag = torch.mean(diff_diag.real**2 + diff_diag.imag**2)
        mse_off_diag = torch.mean(diff_off_diag.real**2 + diff_off_diag.imag**2)
        
        weight_off_diag = 1.0  
        mse_loss = mse_diag + weight_off_diag * mse_off_diag

        # ==========================================
        # 3. 轨迹 Fidelity Loss
        # ==========================================
        # (B, S, 8, 8) @ (B, S, 8, 8)
        overlap = torch.diagonal(torch.matmul(target_rho_seq, rho_pred_seq), dim1=-2, dim2=-1).sum(dim=-1).real
        fid_loss = 1.0 - torch.mean(overlap)

        # ==========================================
        # 4. 轨迹 Observable Loss (Z 期望)
        # ==========================================
        obs_loss = torch.tensor(0.0, device=device)
        if target_exp_Z_seq is not None:
            Z_e = self._kron3(self.sigma_z.to(device), self.I2.to(device), self.I2.to(device)).to(dtype=torch.complex128)
            # rho_pred_seq: (B, S, 8, 8), Z_e: (8, 8) -> 扩展一下以支持批乘法
            Z_e_expanded = Z_e.unsqueeze(0).unsqueeze(0) # (1, 1, 8, 8)
            
            pred_exp_Z_seq = torch.diagonal(torch.matmul(rho_pred_seq, Z_e_expanded), dim1=-2, dim2=-1).sum(dim=-1).real
            
            # 使用显微镜放大法，并应用在整个时间轨迹上
            scale = 1  
            pred_exp_Z_seq = pred_exp_Z_seq.view(-1) * scale
            target_exp_Z_seq = target_exp_Z_seq.view(-1) * scale

            obs_loss = nn.MSELoss()(pred_exp_Z_seq, target_exp_Z_seq)

        # ==========================================
        # 汇总总 Loss
        # ==========================================
        total_loss = (self.alpha_mse * mse_loss + 
                      self.alpha_fid * fid_loss + 
                      self.alpha_obs * obs_loss +
                      self.alpha_ham * ham_loss) # 加入哈密顿量强监督

        return total_loss, {
            "mse": mse_loss.item(),
            "fid": fid_loss.item(),
            "obs": obs_loss.item(),
            "ham": ham_loss.item()
        }
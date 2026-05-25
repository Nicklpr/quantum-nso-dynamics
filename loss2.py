import torch
import torch.nn.functional as F
torch.set_default_dtype(torch.float64)

class QuantumPhysicsLoss(torch.nn.Module): # 建议继承 nn.Module
    def __init__(self, dt, alpha_mse=1.0, alpha_fid=0.1, alpha_trace=0.1, alpha_pinn=0.01, alpha_energy=0.01, alpha_purity=1.0, alpha_obs=1, alpha_fft=0.1):
        super().__init__()
        self.dt = dt
        self.alpha_mse = alpha_mse
        self.alpha_fid = alpha_fid
        self.alpha_trace = alpha_trace
        self.alpha_pinn = alpha_pinn
        self.alpha_energy = alpha_energy
        self.alpha_purity = alpha_purity
        self.alpha_obs = alpha_obs
        self.alpha_fft = alpha_fft

        # 预先定义好泡利矩阵张量
        self.sigma_x = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
        self.sigma_y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
        self.sigma_z = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
        self.I2 = torch.eye(2, dtype=torch.complex128)

    def _kron3(self, A, B, C):
        AB = torch.kron(A, B)
        return torch.kron(AB, C)

    def build_hamiltonian(self, params, device):
        # ... (保持你原有的 build_hamiltonian 代码完全不变) ...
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

        H_zeeman = -(w_e / 2) * Z_e - (w_m1 / 2) * Z_m1 - (w_m2 / 2) * Z_m2
        H_int1 = (g_1 / 4) * (X_m1 @ X_e + Y_m1 @ Y_e + Z_m1 @ Z_e)
        H_int2 = (g_2 / 4) * (X_m2 @ X_e + Y_m2 @ Y_e + Z_m2 @ Z_e)
        
        return H_zeeman + H_int1 + H_int2

    # ==========================================
    # 新增: RK4 积分核心组件
    # ==========================================
    def von_neumann_derivative(self, rho, H):
        """计算导数: dρ/dt = -i[H, ρ]"""
        commutator = torch.matmul(H, rho) - torch.matmul(rho, H)
        return -1j * commutator

    def rk4_step(self, rho_t, H):
        """使用 RK4 预测下一个时间步的密度矩阵"""
        dt = self.dt
        k1 = self.von_neumann_derivative(rho_t, H)
        k2 = self.von_neumann_derivative(rho_t + 0.5 * dt * k1, H)
        k3 = self.von_neumann_derivative(rho_t + 0.5 * dt * k2, H)
        k4 = self.von_neumann_derivative(rho_t + dt * k3, H)
        return rho_t + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    

    # ==========================================
    # 前向传播 (含物理短路优化)
    # ==========================================
    def forward(self, rho_pred, rho_true, rho_last_step, rho_initial, target_exp_Z, params):

        
        device = rho_pred.device
        # rho_pred = rho_pred.to(device, dtype=torch.128)
        # rho_true = rho_true.to(device, dtype=torch.complex128)
        
        # 1. 基础 Data Loss (始终计算)
# ==========================================
        # 🚨 核心修改：分离并加权计算对角线与非对角线 MSE
        # ==========================================

        diff = rho_pred - rho_true
        
        # 1. 生成对角线掩码 (8x8)
        diag_mask = torch.eye(diff.shape[-1], dtype=torch.bool, device=device)
        off_diag_mask = ~diag_mask
        
        # 2. 提取对角线和非对角线部分的误差
        # 注意：diff[..., diag_mask] 会把维度展平，但这不影响算 MSE
        diff_diag = diff[..., diag_mask]
        diff_off_diag = diff[..., off_diag_mask]
        
        # 3. 分别计算实部与虚部的平方均值
        mse_diag = torch.mean(diff_diag.real**2 + diff_diag.imag**2)
        mse_off_diag = torch.mean(diff_off_diag.real**2 + diff_off_diag.imag**2)
        
        # 4. 魔法在此：对非对角线（量子相干和微小耦合）施加超强惩罚！
        # 迫使网络去死抠那些 0.001 的微小值和细微的相位差
        weight_off_diag = 50.0  # 你可以尝试 10, 50, 或 100
        
        # 覆盖原来的 mse_loss
        mse_loss = mse_diag + weight_off_diag * mse_off_diag

        # 假设 exp_Z_pred 和 exp_Z_true 形状为 [Batch, SeqLen]


# 将 loss_fft 乘以一个权重 (比如 0.1) 加到 total_loss 中
        # ==========================================

        overlap = torch.diagonal(torch.matmul(rho_true, rho_pred), dim1=-2, dim2=-1).sum(dim=-1).real
        fid_loss = 1.0 - torch.mean(overlap)

        traces = torch.diagonal(rho_pred, dim1=-2, dim2=-1).sum(dim=-1).real
        trace_loss = torch.mean((traces - 1.0)**2)
        
        purity_pred = torch.diagonal(torch.matmul(rho_pred, rho_pred), dim1=-2, dim2=-1).sum(dim=-1).real
        purity_loss = torch.mean((1.0 - purity_pred)**2)

# 🚨 新增：观测量强迫约束 (Observable Loss)
        # 获取当前运行的设备 (GPU)
        device = rho_pred.device
        obs_loss = torch.tensor(0.0, device=device)
        
        if target_exp_Z is not None:
            # 1. 🚨 修复：在构建 Z_e 算符时，把基础矩阵全部 .to(device) 推到 GPU 上
            # rho_pred = rho_pred.to(device, dtype=torch.complex128)
            # rho_true = rho_true.to(device, dtype=torch.complex128)
            Z_e = self._kron3(self.sigma_z.to(device), self.I2.to(device), self.I2.to(device, dtype=torch.complex128))
            
            # 2. 计算预测的期望值 (现在都在 GPU 上了，矩阵乘法畅通无阻)
            pred_exp_Z = torch.diagonal(torch.matmul(rho_pred, Z_e), dim1=-2, dim2=-1).sum(dim=-1).real
            pred_exp_Z = pred_exp_Z * 1 
            target_exp_Z = target_exp_Z.to(device) * 1 
            
            # 3. 🚨 修复警报：使用 squeeze() 消除所有维度为 1 的多余维度
            # 强制将它们都变成干净的 1D tensor [16]
            pred_exp_Z = pred_exp_Z.squeeze()
            target_exp_Z = target_exp_Z.squeeze()
        
        # 4. 计算 L1 Loss (现在它们都是 [16] 了，是一对一的精确计算)
        obs_loss = torch.nn.L1Loss()(pred_exp_Z, target_exp_Z)
        
        # 1. 对真实值和预测值做一维快速傅里叶变换 (FFT)
        # 1. 消除多余维度：确保形状是 [batch_size, seq_len] 或一维 [seq_len]
        # 使用 squeeze() 去掉可能存在的尾部维度 1
        pred_seq = pred_exp_Z.squeeze() 
        true_seq = target_exp_Z.squeeze()

        # 2. 🚨 核心操作：物理量级缩放！
        # 把 10^-5 量级的信号放大十万倍，变成正常数字 (比如 1.5, 5.0)
        # 这样不仅避免了 0.0000 的假死，还能提供健康的梯度大小
        SCALE_FACTOR = 1
        pred_scaled = pred_seq * SCALE_FACTOR
        true_scaled = true_seq * SCALE_FACTOR

        # 3. 明确指定在最后一个维度 (dim=-1，即 seq_len) 进行 FFT
        fft_pred = torch.fft.rfft(pred_scaled, dim=-1)
        fft_true = torch.fft.rfft(true_scaled, dim=-1)

        # 4. 计算频谱振幅
        mag_pred = torch.abs(fft_pred)
        mag_true = torch.abs(fft_true)

        # 5. 计算 FFT Loss
        # 因为数据已经被放大到 1 左右，直接用 MSE 或者 L1 Loss 即可，不用 log 了
        loss_fft = torch.mean((mag_pred - mag_true)**2)

        # 6. 将其加入总 Loss (给它一个合理的权重，比如 0.1)
            
        # 赋予一个极大的权重，比如 1000000.0 (1e6)

        # 基础总损失
        total_loss = (self.alpha_mse * mse_loss + 
                      self.alpha_fid * fid_loss + 
                      self.alpha_trace * trace_loss + 
                      self.alpha_purity * purity_loss +
                      self.alpha_obs * obs_loss +
                      self.alpha_fft * loss_fft)  # 物理观测损失被放大

        # 初始化物理损失的返回值为 0
        pinn_loss_val = 0.0
        energy_loss_val = 0.0

        # 🚨 物理短路优化：只有权重不为 0 时，才去构建极其消耗算力的物理计算图！
        if self.alpha_pinn > 1e-8 or self.alpha_energy > 1e-8:
            H = self.build_hamiltonian(params, device)
        

            # 5. 能量守恒约束
            if self.alpha_energy > 1e-8:
                energy_pred = torch.diagonal(torch.matmul(H, rho_pred), dim1=-2, dim2=-1).sum(dim=-1).real
                energy_initial = torch.diagonal(torch.matmul(H, rho_initial), dim1=-2, dim2=-1).sum(dim=-1).real
                energy_loss = torch.mean((energy_pred - energy_initial)**2)
                
                total_loss += self.alpha_energy * energy_loss
                energy_loss_val = energy_loss.item()
                      
        return total_loss, {
            "mse": mse_loss.item(),
            "fid": fid_loss.item(),
            "trace": trace_loss.item(),
            "pinn": pinn_loss_val,     # 返回 float 以便打印
            "energy": energy_loss_val, # 返回 float 以便打印
            "purity": purity_loss.item(),
            "obs": obs_loss.item(),
            "fft": loss_fft.item()
        }
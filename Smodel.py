import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        """
        标准正弦位置编码
        参数:
        d_model : 投影后的特征维度大小
        max_len : 允许的最大序列长度 (滑动窗口大小通常在 100-500 左右，这里设个安全值 1000)
        """
        super(PositionalEncoding, self).__init__()
        
        # 创建位置编码矩阵 P，形状为 (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # 偶数维度使用 sin，奇数维度使用 cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 增加 batch 维度，使其形状变为 (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        
        # 注册为 buffer，这样它会被保存到 state_dict 中并自动转移到 GPU，但不会作为参数被优化
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        x 形状: (Batch, SeqLen, d_model)
        """
        seq_len = x.size(1)
        # 直接将位置编码加到输入张量上
        x = x + self.pe[:, :seq_len, :]
        return x


# --- 监控回调函数定义 ---
def monitor_gradient_hook(grad, name):
    """
    计算并打印梯度中绝对值为 0 的比例（即死神经元/断流比例）
    """
    total_elements = grad.numel()
    # 统计绝对值为 0 的梯度数量
    zero_grads = (grad == 0.0).sum().item()
    zero_ratio = (zero_grads / total_elements) * 100
    
    # 打印监控信息
    print(f"[监控 - {name}] 梯度全零比例: {zero_ratio:.2f}% ( {zero_grads} / {total_elements} )")
    
    # 危险警告
    if zero_ratio > 90:
        print(f"  ⚠️ 警告: {name} 梯度几乎完全消失，模型可能已停止学习！")

# --- 带有监控的 Attention 模块 ---
class HamiltonianDrivenAttention(nn.Module):
    def __init__(self, param_dim=5, latent_dim=32, d_model=128, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_head = d_model // num_heads
        
# param_dim (参数维度) + latent_dim (量子态特征维度)
        combined_dim = param_dim + latent_dim
        self.q_proj = nn.Linear(combined_dim, d_model)
        self.k_proj = nn.Linear(combined_dim, d_model)
        self.v_proj = nn.Linear(latent_dim, d_model)
        self.w_out = nn.Linear(d_model, d_model)

    def forward(self, params, state_latent):
        B, T, _ = params.size()
        
        combined_features = torch.cat([params, state_latent], dim=-1)
        
        # 使用 combined_features 来生成 Q 和 K
        q = self.q_proj(combined_features).view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(combined_features).view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(state_latent).view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        
        # 1. 计算原始分数
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        
        # ==========================================
        # 2. 【新增】物理因果掩码 (Causal Mask)
        # ==========================================
        # 生成一个全 1 的上三角矩阵 (diagonal=1 表示对角线以上，即未来的时间步)
        # 形状为 (T, T)
        causal_mask = torch.triu(torch.ones(T, T), diagonal=1).bool().to(scores.device)
        
        # 将 scores 中未来时间步对应的值替换为极小值 (-1e9 或 -inf)
        # 这样 softmax 之后，未来的注意力权重就会变成绝对的 0
        scores = scores.masked_fill(causal_mask, float('-inf'))
        # ==========================================
        
        # 3. Softmax 激活 (此时未来的权重已被彻底清零)
        a = torch.softmax(scores, dim=-1)
        
        # 4. 公式 (6) 的 HYLA 计算
        weighted_v = a.unsqueeze(-1) * v.unsqueeze(2) 
        
        # 缩放并使用 LeakyReLU 过滤负物理相互作用
        inner_sum = weighted_v.sum(dim=1) / math.sqrt(self.num_heads)
        phi_v = F.leaky_relu(inner_sum, negative_slope=0.01)
        
        W_h_out = self.w_out.weight.view(self.d_model, self.num_heads, self.d_head).transpose(0, 1)
        output_qk = torch.einsum('bhqk, hDd, bqkd -> bqkD', a, W_h_out, phi_v)
        
        # 时间步求和与缩放
        final_out = output_qk.sum(dim=2) / math.sqrt(T) 
        
        if self.w_out.bias is not None:
            final_out = final_out + self.w_out.bias
            
        return final_out


class PhysicsInformedQuantumModel_Rho(nn.Module):
    def __init__(self, state_size=8, param_dim=5, latent_dim=64, d_model=128, num_heads=4, dt=1e-3):
        super().__init__()
        self.state_size = state_size
        self.dt = dt  # 物理演化的时间步长
        self.rho_feature_dim = state_size * state_size * 2
        
        # ... (保留您原来的 state_encoder 和 hamiltonian_attention) ...
        self.state_encoder = nn.Sequential(
            nn.Linear(self.rho_feature_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim)
        )
        self.pe = PositionalEncoding(d_model=latent_dim, max_len=1000)
        self.hamiltonian_attention = HamiltonianDrivenAttention(
            param_dim=param_dim, latent_dim=latent_dim, d_model=d_model, num_heads=num_heads
        )
        self.norm = nn.LayerNorm(d_model)
        
        # --- 核心修改 1：解码器输出哈密顿量参数 ---
        # 解码器不再预测态矢量，而是预测 5 个哈密顿量参数的演化（或修正量）
        self.decoder = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Linear(256, param_dim) # 输出 5 维的有效参数 (B, 5)
        )

    # --- 核心修改 2：硬编码哈密顿量的 A/B 拆分 ---
    def build_hamiltonian_components(self, eff_params):
            """
            eff_params: (B, 5) 的张量，带有梯度！
            对应 [w_e, w_m0, w_m1, g_m0_e, g_m1_e]
            """
            B = eff_params.size(0)
            device = eff_params.device
            
            # 1. 安全地提取有效参数，保持二维形状 (B, 1) 以便后续广播 (Broadcasting)
            # 绝对不要用 .item() ！！！
            w_e = eff_params[:, 0:1]  
            w_0 = eff_params[:, 1:2]
            w_1 = eff_params[:, 2:3]
            g_0e = eff_params[:, 3:4]
            g_1e = eff_params[:, 4:5]

            # -----------------------------------------------------
            # 准备常数物理算符 (不需要梯度，但要在同一个 device 上)
            # 这里我写了伪数据，你需要填入真实的 8 维对角线向量和 8x8 矩阵
            # -----------------------------------------------------
            # Z_e, Z_0, Z_1 是对角线上元素的 1D 张量，形状为 (8,)
            Z_e = torch.tensor([1, 1, 1, 1, -1, -1, -1, -1], dtype=torch.float32, device=device)
            Z_0 = torch.tensor([1, 1, -1, -1, 1, 1, -1, -1], dtype=torch.float32, device=device)
            Z_1 = torch.tensor([1, -1, 1, -1, 1, -1, 1, -1], dtype=torch.float32, device=device)
            
            # 对应的相互作用对角项
            Z_0_Z_e = Z_0 * Z_e
            Z_1_Z_e = Z_1 * Z_e

            # -----------------------------------------------------
            # 2. 组装对角矩阵 A 的对角线元素
            # 使用张量乘法，形状自动广播：(B, 1) * (8,) -> (B, 8)
            # 这样 diag_A 完美继承了 eff_params 的梯度图！
            # -----------------------------------------------------
            diag_A = (-0.5 * w_e * Z_e) + \
                    (-0.5 * w_0 * Z_0) + \
                    (-0.5 * w_1 * Z_1) + \
                    (0.25 * g_0e * Z_0_Z_e) + \
                    (0.25 * g_1e * Z_1_Z_e)
                    
            # -----------------------------------------------------
            # 3. 组装非对角矩阵 B
            # 假设 FlipFlop_0e 是常数矩阵 (8, 8)
            # -----------------------------------------------------
            # 这里用全零伪造一下，你需要替换为您真实的 Flip-Flop 矩阵算符
            FlipFlop_0e = torch.zeros(8, 8, dtype=torch.float32, device=device)
            FlipFlop_1e = torch.zeros(8, 8, dtype=torch.float32, device=device)
            # (真实情况是类似非对角线上有 1 的稀疏矩阵)

            # 同样使用广播：(B, 1, 1) * (8, 8) -> (B, 8, 8)
            # 注意要把 (B, 1) 变成 (B, 1, 1) 才能与 (8, 8) 矩阵相乘
            mat_B = (0.25 * g_0e.unsqueeze(-1) * FlipFlop_0e) + \
                    (0.25 * g_1e.unsqueeze(-1) * FlipFlop_1e)
                    
            return diag_A, mat_B

    def forward(self, history_rho, params):
        B, SeqLen = history_rho.size(0), history_rho.size(1)
        
        # 1. 获取上一时刻的真实密度矩阵，作为辛演化的起点
        rho_current = history_rho[:, -1, :, :]  # (Batch, 8, 8) 复数
        
        # 2 ~ 4. 提取特征，过 Attention，截取最后一步 (保持您的原逻辑)
        rho_flat = history_rho.view(B, SeqLen, -1)
        x_rho = torch.cat([rho_flat.real, rho_flat.imag], dim=-1)
        encoded_state = self.pe(self.state_encoder(x_rho))
        context_out = self.hamiltonian_attention(params, encoded_state)
        last_step_feature = self.norm(context_out[:, -1, :])
        
        # --- 核心修改 3：预测有效哈密顿量参数 ---
        eff_params = self.decoder(last_step_feature) # (B, 5)
        
        # --- 核心修改 4：二阶 Trotter 辛积分器 (完全保酉/保辛) ---
        diag_A, mat_B = self.build_hamiltonian_components(eff_params)
        
        # 计算 U_A = exp(-i * A * dt / 2)
        # 因为 A 是对角阵，直接对对角元素做复数指数操作，极快！
        U_A_diag = torch.exp(-1j * diag_A * (self.dt / 2.0)) # (B, 8)
        U_A = torch.diag_embed(U_A_diag)                     # 转换为对角矩阵 (B, 8, 8)
        
        # 计算 U_B = exp(-i * B * dt)
        # B 不是对角阵，使用 PyTorch 提供的复数矩阵指数函数
        # matrix_exp 支持反向传播，它是完美酉矩阵的核心保证！
        U_B = torch.linalg.matrix_exp(-1j * mat_B * self.dt) # (B, 8, 8)
        
        # 组装单步辛演化算符 U = U_A * U_B * U_A
        U_symp = torch.bmm(U_A, torch.bmm(U_B, U_A))         # (B, 8, 8)
        
        # --- 核心修改 5：执行物理演化 ---
        # rho(t+dt) = U * rho(t) * U^\dagger
        # 这一步将上一个时间步的真实状态，通过绝对保辛的 U 推向未来
        U_symp_dagger = U_symp.conj().transpose(1, 2)
        rho_next = torch.bmm(U_symp, torch.bmm(rho_current, U_symp_dagger))
        
        return rho_next
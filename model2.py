import torch
import torch.nn as nn
import torch.nn.functional as F
import math
torch.set_default_dtype(torch.float64)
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
        position = torch.arange(0, max_len, dtype=torch.float64).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).double() * (-math.log(10000.0) / d_model))
        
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
    def __init__(self, param_dim=5, latent_dim=32, d_model=256, num_heads=4):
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
# ==========================================
# 2. 面向密度矩阵的 Seq-to-One 预测模型
# ==========================================
class PhysicsInformedQuantumModel_Rho(nn.Module):
    """
    使用 HYLA 注意力机制，基于历史密度矩阵和参数，预测下一步密度矩阵
    """
    def __init__(self, state_size=8, param_dim=5, coupled_param_dim=16, latent_dim=64, d_model=128, num_heads=4):
        super().__init__()
        self.state_size = state_size
        
        # 8x8复数矩阵 = 64个复数 = 128个实数
        self.rho_feature_dim = state_size * state_size * 2
        
        # --- 1. 状态编码器 ---
        # 负责把 128 维的密度矩阵特征，降维/映射到 latent_dim 以匹配 HYLA 的 Value 输入
        self.state_encoder = nn.Sequential(
            nn.Linear(self.rho_feature_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim)
        )

        self.coupled_param_dim = 16  # 你可以调节这个维度
        self.param_coupler = nn.Sequential(
            nn.Linear(param_dim, 32),
            nn.GELU(),
            nn.Linear(32, self.coupled_param_dim),
            nn.GELU()  # 确保输出的参数特征具有非线性
        )
        
        # --- 2. 核心 HYLA 演化层 ---
        self.hamiltonian_attention = HamiltonianDrivenAttention(
            param_dim=self.coupled_param_dim, 
            latent_dim=latent_dim, 
            d_model=d_model, 
            num_heads=num_heads
        )
        self.norm = nn.LayerNorm(128) # 假设 d_model 是 128
        # --- 3. 输出解码器 ---
        # 接收 HYLA 最后一个时间步的特征，映射回 128 维的密度矩阵特征
        # self.decoder = nn.Sequential(
        #     nn.Linear(d_model, 256),
        #     nn.GELU(),
        #     nn.Linear(256, self.rho_feature_dim)
        # )
        self.parammin = torch.tensor([200.0, 1.0, 5.0, 5.0, 1.0], dtype=torch.float64)
        self.parammax = torch.tensor([2000.0, 5.0, 10.0, 10.0, 5.0], dtype=torch.float64)
        
        # 存为 buffer，这样它们就不会作为权重被更新，且能自动 .to(device)
        self.register_buffer('param_min', self.parammin)
        self.register_buffer('param_max', self.parammax)

        self.decoder = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Linear(256, self.state_size * self.state_size * 2) # state_size 是 8，输出 128 (64个复数，即128个实数)
        )
        self.pe = PositionalEncoding(d_model=latent_dim, max_len=1000)
                # 初始化为一个中间值，比如 0.0005
        self.A_scale = nn.Parameter(torch.tensor(0.0005))

    def normalize_params(self, params):
        """
        将 [Batch, SeqLen, 5] 的参数映射到 [-1, 1] 区间
        公式: 2 * (x - min) / (max - min) - 1
        """
         # 防止除以 0 的极小保护
        eps = 1e-8
        p_min = self.param_min.to(params.device)
        p_max = self.param_max.to(params.device)
        range_tensor = p_max - p_min + eps
        
        # 广播机制会自动处理 Batch 和 SeqLen 维度
        norm_params = 2.0 * (params - p_min) / range_tensor - 1.0

        return norm_params

        
        
    #     return rho_next
    def forward(self, history_rho, params):
        """
        history_rho: (Batch, SeqLen, 8, 8) 复数张量 - 历史密度矩阵轨迹
        params:      (Batch, SeqLen, 5)    实数张量 - 对应的哈密顿量参数
        """
        B, SeqLen = history_rho.size(0), history_rho.size(1)
        
        # --- 1. 密度矩阵预处理 ---
        rho_flat = history_rho.view(B, SeqLen, -1)           # (Batch, SeqLen, 64)
        rho_real = rho_flat.real                             # (Batch, SeqLen, 64)
        rho_imag = rho_flat.imag                             # (Batch, SeqLen, 64)
        x_rho = torch.cat([rho_real, rho_imag], dim=-1)      # (Batch, SeqLen, 128)
        
        # --- 2. 状态特征提取 ---
        encoded_state = self.state_encoder(x_rho)            # (Batch, SeqLen, latent_dim)
        encoded_state = self.pe(encoded_state)
        
        
        # 让归一化后的参数经过 MLP 发生非线性交叉耦合
        

        # --- 3. HYLA 演化 ---
        # norm_params = self.normalize_params(params)
        coupled_params = self.param_coupler(params) # [Batch, SeqLen, coupled_param_dim]
        context_out = self.hamiltonian_attention(coupled_params, encoded_state) # (Batch, SeqLen, d_model)
        
        # --- 4. 截取最后一步特征 ---
        last_step_feature = context_out[:, -1, :]            # (Batch, d_model)
        last_step_feature = self.norm(last_step_feature)
        
        # --- 5. 解码为预测的【残差矩阵 (Delta Rho)】参数 ---
        # 🚨 注意：这里 decoder 的输出维度必须是 128 (8*8 = 64个复数，即128个实数)
# --- 5. 解码为网络的微小扰动预测 (\Delta K) ---
# --- 5. 解码为厄米生成元 A ---
        raw_params = self.decoder(last_step_feature)
        real_part, imag_part = raw_params[:, :64], raw_params[:, 64:]
        A_flat = torch.complex(real_part, imag_part)
        A = A_flat.view(B, 8, 8)
        
        # 强制厄米化 (Hermitian)
        A = 0.5 * (A + A.conj().transpose(-1, -2))
        # A = A * self.A_scale  # 缩小扰动幅度
        A = A * self.A_scale  # 缩小扰动幅度
        # --- 6. 凯莱变换 (Cayley Transform) 生成严格幺正算符 U ---
        # U = (I - i A/2) * (I + i A/2)^(-1)
        # 这没有任何矩阵指数运算，但能 100% 保证 U 是幺正的！
        I8 = torch.eye(8, dtype=A.dtype, device=A.device).unsqueeze(0)
        half_A = 0.5 * A
        
        M_minus = I8 - 1j * half_A
        M_plus  = I8 + 1j * half_A
        
        # 使用 torch.linalg.solve 代替求逆，数值极其稳定且速度很快
        # 相当于 M_minus @ (M_plus^-1)
        U = torch.linalg.solve(M_plus, M_minus)
        
        # --- 7. 严格幺正残差演化 ---
        # 因为 U 是绝对幺正的，所以基准线漂移（特征值泄漏）被物理定律彻底锁死！
        rho_last_step = history_rho[:, -1, :, :]
        rho_next = U @ rho_last_step @ U.conj().transpose(-1, -2)

        
        return rho_next

# ==========================================
# 3. 模型 B：接受 <Z_e> 期望输入，预测下一步 <Z_e>
# ==========================================
class PhysicsInformedQuantumModel_Z(nn.Module):
    def __init__(self, param_dim=5, latent_dim=32, d_model=128, num_heads=4):
        super().__init__()
        
        # 状态编码器：将单维度的 exp_Z 升维到潜空间
        self.state_encoder = nn.Sequential(
            nn.Linear(1, 16),
            nn.GELU(),
            nn.Linear(16, latent_dim)
        )
        
        # 核心注意力层 (复用同样的 HYLA 逻辑！)
        self.hamiltonian_attention = HamiltonianDrivenAttention(
            param_dim=param_dim, latent_dim=latent_dim, d_model=d_model, num_heads=num_heads
        )
        
        # 标量解码器：直接预测下一个时间步的 <Z_e> (通常范围在 [-1, 1] 之间)
        self.decoder = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Tanh()  # 物理约束：电子自旋 Z 期望值绝对值不大于 1
        )

    def forward(self, exp_Z_history, params):
        """
        exp_Z_history: (Batch, SeqLen, 1) - 历史的 <Z_e> 轨迹
        params: (Batch, SeqLen, ParamDim) - 哈密顿量参数
        """
        # 1. 期望值轨迹特征提取 -> (B, T, latent_dim)
        encoded_Z = self.state_encoder(exp_Z_history)
        
        # 2. HYLA 演化
        context_out = self.hamiltonian_attention(params, encoded_Z)
        last_step_feature = context_out[:, -1, :]
        last_step_feature = self.norm(last_step_feature)
        # 3. 解码为标量预测
        z_pred = self.decoder(last_step_feature)
        
        return z_pred

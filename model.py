import torch
import torch.nn as nn
import torch.nn.functional as F
import math

torch.set_default_dtype(torch.float64)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. 时间高频升维 (Time Stream 引擎)
# ==========================================
# class FourierTimeEmbedding(nn.Module):
#     def __init__(self, num_frequencies=16):
#         super().__init__()
#         # 频率按指数增长：2^0, 2^1, ..., 2^15
#         freqs = 2.0 ** torch.arange(num_frequencies, dtype=torch.float64)
#         self.register_buffer('frequencies', freqs)

#     def forward(self, t):
#         # t 形状: (B, 1)
#         t_expanded = t * self.frequencies * torch.pi 
#         # 输出形状: (B, 2 * num_frequencies)
#         emb = torch.cat([torch.sin(t_expanded), torch.cos(t_expanded)], dim=-1)
#         return emb

# ==========================================
# 2. 物理参数 Token 化 (Physics Stream 引擎)
# ==========================================
class ParameterTokenizer(nn.Module):
    def __init__(self, param_dim=5, d_model=128):
        super().__init__()
        self.param_dim = param_dim
        self.d_model = d_model
        
        # 🌟 抛弃单层 Linear，使用微型 MLP 为每个参数单独升维
        self.tokenizers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, d_model // 2),
                nn.GELU(), # 非线性的灵魂
                nn.Linear(d_model // 2, d_model)
            ) for _ in range(param_dim)
        ])

    def forward(self, params):
        # params 形状: (B, 5)
        tokens = []
        for i in range(self.param_dim):
            # 取出第 i 个参数，保持 2D 形状 (B, 1)
            p_i = params[:, i:i+1] 
            
            # 通过微型 MLP 映射到 (B, d_model)
            token_i = self.tokenizers[i](p_i) 
            
            # 扩展维度为 (B, 1, d_model) 以便后续拼接
            tokens.append(token_i.unsqueeze(1)) 
            
        # 拼接成序列送给 Attention: 最终形状 (B, 5, d_model)
        return torch.cat(tokens, dim=1)

class TrueHyperGatedAttention(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_params=5):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        
        # V 现在纯粹代表该参数在没有任何干扰时的“裸态固有特征 (Bare Feature)”
        self.W_v = nn.Linear(d_model, d_model)
        
        # 🌟 真正的超网络 (Hyper-Network)
        # 它的输入维度是 num_params (即 5，代表对 5 个参数的相互作用打分)
        # 它的输出维度是 head_dim，用于生成控制 V 的逐元素动态权重
        self.hyper_net = nn.Linear(num_params, self.head_dim)
        
        self.W_out = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x: (B, 5, d_model)
        B, seq_len, _ = x.shape
        
        # 1. 提取 Query, Key 和 固有特征 V
        Q = self.W_q(x).view(B, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        K = self.W_k(x).view(B, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        V = self.W_v(x).view(B, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        
        # 2. 计算纯粹的“纠缠拓扑矩阵” S
        # S 的形状: (B, nhead, seq_len, seq_len)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        S = F.softmax(scores, dim=-1)
        
        # 3. 🌟 超网络核心：利用 S 动态生成控制权重
        # S 在最后一维是 seq_len (即 5 个参数的打分)
        # hyper_net 将这 5 个打分映射为一个长为 head_dim 的控制向量
        # 形状变化: (B, nhead, seq_len, seq_len) @ (seq_len, head_dim) -> (B, nhead, seq_len, head_dim)
        # 使用 Tanh 保证正负耦合特征都不会被压平 (取代 ReLU)
        dynamic_gate = torch.tanh(self.hyper_net(S))
        
        # 4. 门控调制 (Hyper-network control over V)
        # ⚠️ 注意这里是逐元素相乘 (*)，而不是矩阵乘法 (@)！
        # 这是超网络权重去 point-wise 控制 V 输出的核心体现
        out = V * dynamic_gate 
        
        # 5. 拼接与输出
        out = out.transpose(1, 2).contiguous().view(B, seq_len, self.d_model)
        return self.W_out(out)


class QuantumNeuralSpectralOperator(nn.Module):
    def __init__(self, param_dim=5, state_size=8, d_model=256, nhead=4, num_layers=2):
        super().__init__()
        self.state_size = state_size
        
        # ====================================
        # 1. 物理参数 Tokenizer (微型 MLP，赋予高维非线性)
        # ====================================
        self.tokenizer = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, d_model)
            ) for _ in range(param_dim)
        ])
        
        # ====================================
        # 2. 超网络物理门控注意力 (提取相互作用/穿衣效应)
        # 支持多层堆叠，实现更高阶的物理微扰展开
        # ====================================
        self.hyper_attention_layers = nn.ModuleList([
            TrueHyperGatedAttention(d_model=d_model, nhead=nhead, num_params=param_dim)
            for _ in range(num_layers)
        ])
        
        # 可选：层归一化，帮助深层网络稳定
        self.norm = nn.LayerNorm(d_model)
        
        # ====================================
        # 3. 谱解码器 (从全局基因解码 E 和 基底)
        # ====================================
        # 能级解码器 (预测 8 个本征值)
        # self.decoder_E = nn.Sequential(
        #     nn.Linear(d_model, d_model),
        #     nn.GELU(),
        #     nn.Linear(d_model, state_size) 
        # )
        
        # # 基底解码器 (预测 64 个复数元素，拆分实虚部)
        # matrix_elements = state_size * state_size
        # self.decoder_V_real = nn.Sequential(
        #     nn.Linear(d_model, d_model * 2),
        #     nn.GELU(),
        #     nn.Linear(d_model * 2, matrix_elements)
        # )
        # self.decoder_V_imag = nn.Sequential(
        #     nn.Linear(d_model, d_model * 2),
        #     nn.GELU(),
        #     nn.Linear(d_model * 2, matrix_elements)
        # )
        self.decoder_diag = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.state_size)
        )

        self.decoder_off_diag_real = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.state_size * self.state_size)
        )
        self.decoder_off_diag_imag = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.state_size * self.state_size)
        )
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

    def forward(self, params, t_seq=None, rho0=None):
        """
        params: 形状 (Batch, 5)
        t_seq: 形状 (Batch, Seq_len) [可选，仅在需要模型直接输出轨迹时使用]
        rho0: 形状 (Batch, 8, 8) [可选]
        """
        B = params.shape[0]
        
        # --- 阶段一：参数独立升维 ---
        tokens = []
        for i in range(5):
            p_i = params[:, i:i+1] # (B, 1)
            token_i = self.tokenizer[i](p_i) # (B, d_model)
            tokens.append(token_i.unsqueeze(1))
        
        x = torch.cat(tokens, dim=1) # 形状: (B, 5, d_model)
        
        # --- 阶段二：物理纠缠相互作用 ---
        # 穿过我们的 TrueHyperGatedAttention，参数发生耦合
        for layer in self.hyper_attention_layers:
            # 类似 ResNet 的残差连接，保证梯度平滑
            x = self.norm(x + layer(x))
            
        # 此时的 x (B, 5, d_model) 已经是完美包含了耦合环境的“穿衣参数”
        
        # --- 阶段三：全局状态聚合 (Mean Pooling) ---
        # 将 5 个参数的特征压缩成 1 个代表整体系统的全局哈密顿量特征
        # 形状: (B, d_model)
        # system_context = x.mean(dim=1) 
        
        # # --- 阶段四：物理谱解码 (对角化替代) ---
        # # 1. 预测能级 E (B, 8)
        # E_pred = self.decoder_E(system_context)
        
        # # 2. 预测本征态 V 并强制正交化 (B, 8, 8)
        # V_real = self.decoder_V_real(system_context).view(B, self.state_size, self.state_size)
        # V_imag = self.decoder_V_imag(system_context).view(B, self.state_size, self.state_size)
        # V_raw = torch.complex(V_real, V_imag)
        
        # V_pred, _ = torch.linalg.qr(V_raw) # 绝对幺正保证！
        
        # # --- 如果不需要推演轨迹，直接返回谱特征给 Loss (如 ham_loss) ---
        # if t_seq is None or rho0 is None:
        #     return E_pred, V_pred
            
        # # --- 阶段五：解析物理演化 ---
        # S = t_seq.shape[1]
        
        # E_exp = E_pred.unsqueeze(1)      # (B, 1, 8)
        # t_exp = t_seq.unsqueeze(-1)      # (B, S, 1)
        
        # # 纯公式推演，0 误差累积！
        # phases = torch.exp(-1j * E_exp * t_exp)
        # D_t = torch.diag_embed(phases)
        
        # V_expanded = V_pred.unsqueeze(1) # (B, 1, 8, 8)
        # U_t = V_expanded @ D_t @ V_expanded.conj().transpose(-1, -2)
        
        # rho0_expanded = rho0.unsqueeze(1)
        # rho_pred_seq = U_t @ rho0_expanded @ U_t.conj().transpose(-1, -2)
        
        # # 返回解码出的谱，以及时间序列预测，完美适配我们之前写的全新 Loss
        # return E_pred, V_pred, rho_pred_seq
        system_context = x.mean(dim=1) 
        # 🌟 绝杀：输出缩放 (Output Scaling)
        # 网络层 decoder_diag 只需要输出 0.8 ~ 1.2 左右的数值
        # 我们手动把它乘上 2500，完美映射到真实物理量级！
        diag_elements = self.decoder_diag(system_context) * 2500.0  
        H_diag = torch.diag_embed(diag_elements).to(torch.complex128)
        
        # 网络层 decoder_off_diag 只需要输出 0.3 ~ 1.6 左右的数值
        # 我们手动乘上 3.0 或 5.0，完美对齐微弱耦合的物理量级！
        off_real = self.decoder_off_diag_real(system_context).view(B, 8, 8) * 5.0
        off_imag = self.decoder_off_diag_imag(system_context).view(B, 8, 8) * 5.0
        H_off_raw = torch.complex(off_real, off_imag)
        # noise_floor = 0.05  # 你可以根据系统的物理量级微调
        
        # # torch.where 是完全可微的！梯度会正常流向那些 >0.05 的有效物理耦合
        # H_off_raw = torch.where(torch.abs(H_off_raw) < noise_floor, 
        #                         torch.zeros_like(H_off_raw), 
        #                         H_off_raw)

        # # 抹掉非对角线矩阵的主对角线部分...
        # mask_off = ~torch.eye(8, dtype=torch.bool, device=H_off_raw.device)
        
        # # 抹掉非对角线矩阵的主对角线部分
        # mask_off = ~torch.eye(8, dtype=torch.bool, device=H_off_raw.device)
        # H_off_raw = H_off_raw * mask_off
        # 1. 自动生成物理掩码 (只需在 __init__ 或第一次 forward 时执行一次)
        # 随便拿一组不为 0 的参数 (比如全填 1.0) 送进你的真实哈密顿量构建函数
        dummy_params = torch.ones(1, 5, device=device) 
        H_template = self.build_hamiltonian(dummy_params, device)[0]

        # 只要真实哈密顿量中绝对值为 0 的地方，就是物理禁区！
        # 这样你就得到了一个布尔型的完美掩码，True 代表物理允许，False 代表物理禁止
        physical_mask = torch.abs(H_template) > 1e-10 

        # 2. 在你的网络输出层应用这个掩码 (替代 torch.where)
        # 取消掉 noise_floor 截断
        H_off_raw = torch.complex(off_real, off_imag)

        # 直接将非物理位置强制清零 (乘法操作，梯度完美保留在物理位置，禁区无梯度)
        H_off_raw = H_off_raw * physical_mask
                
        # 强制厄米化
        H_off = (H_off_raw + H_off_raw.conj().transpose(-1, -2)) / 2.0
        
    # 组装完整的哈密顿量
        H_pred = H_diag + H_off
            # 2. 如果只需要静态谱特征 (比如只算 H_loss 时)
        if t_seq is None or rho0 is None:
            return H_pred
            
        # ==========================================
        # 🌟 核心：直接对预测出的健康 H 进行正向特征值分解！
        # ==========================================
        # 这里的 eigh 是完全可微的。因为 H_pred 的量级已经被你的
        # MSE 和 L1 Loss 稳稳锚定住了，这里的分解数值上极度稳定！
        E_pred, V_pred = torch.linalg.eigh(H_pred)
        
        # ==========================================
        # 🌟 解析推演任意时刻的 rho(t) (与你之前的逻辑完全一致)
        # ==========================================
        S = t_seq.shape[1]
        
        # 计算相位演化 e^{-i E t}
        E_exp = E_pred.unsqueeze(1)      # (B, 1, 8)
        t_exp = t_seq.unsqueeze(-1)      # (B, S, 1)
        phases = torch.exp(-1j * E_exp * t_exp) # (B, S, 8)
        
        # 构造对角化演化算符 D(t)
        D_t = torch.diag_embed(phases)   # (B, S, 8, 8)
        
        # 构造最终的演化算符 U(t) = V * D(t) * V^\dagger
        V_expanded = V_pred.unsqueeze(1) # (B, 1, 8, 8)
        U_t = V_expanded @ D_t @ V_expanded.conj().transpose(-1, -2) # (B, S, 8, 8)
        
        # 演化初始密度矩阵 rho(t) = U(t) * rho(0) * U(t)^\dagger
        rho0_expanded = rho0.unsqueeze(1) # (B, 1, 8, 8)
        rho_pred_seq = U_t @ rho0_expanded @ U_t.conj().transpose(-1, -2)
        
        # 同时返回 H_pred (用于算结构 Loss) 和 rho_pred_seq (用于预测和保真度)
        return H_pred, rho_pred_seq


    
    # (后续返回 H_pred 去算 Loss，不要用 eigh 反向传播)
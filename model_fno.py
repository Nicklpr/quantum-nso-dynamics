import torch
import torch.nn as nn
import torch.nn.functional as F

# 设置全局精度与数据集一致
torch.set_default_dtype(torch.float64)

class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes):
        """
        1D 傅里叶层：在时间维度上进行全局卷积
        :param in_channels: 输入特征通道数
        :param out_channels: 输出特征通道数
        :param modes: 保留的最低频 Fourier modes 数量
        """
        super(SpectralConv1d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        # 初始化复数权重参数，用于在频域进行线性变换
        # 注意：由于量子高频振荡特性，这里使用 float64 / complex128 保留精度
        self.scale = (1 / (in_channels * out_channels))
        self.weights = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes, dtype=torch.complex128)
        )

    def forward(self, x):
        """
        :param x: shape (Batch, in_channels, Time)
        """
        batchsize, channels, num_time_steps = x.shape
        
        # 1. 对时间维度进行实数 FFT (rfft)
        # x_ft shape: (Batch, in_channels, Time // 2 + 1)
        x_ft = torch.fft.rfft(x, norm="forward")

        # 2. 准备输出的频域张量，全零初始化
        out_ft = torch.zeros(batchsize, self.out_channels, x_ft.size(-1), 
                             device=x.device, dtype=torch.complex128)

        # 3. 频域内的线性乘法（仅针对保留的低频 modes）
        # 实际使用中，如果采样序列的时间跨度包含完整的高频振荡，modes 的设定必须大于 Nyquist 频率对应的 mode 数
        actual_modes = min(self.modes, x_ft.size(-1))
        
        # 使用 einsum 进行复数矩阵乘法: (B, I, M) * (I, O, M) -> (B, O, M)
        out_ft[:, :, :actual_modes] = torch.einsum(
            "bix,iox->box", 
            x_ft[:, :, :actual_modes], 
            self.weights[:, :, :actual_modes]
        )

        # 4. 通过 IFFT 变换回时域
        x_out = torch.fft.irfft(out_ft, n=num_time_steps, norm="forward")
        return x_out


class TimeDomainFNO(nn.Module):
    def __init__(self, modes=32, width=64, num_layers=4):
        """
        针对量子密度矩阵演化的自回归 FNO 模型 (时间维度超分辨)
        :param modes: 截断的 Fourier modes 数 (高频系统建议尽可能大)
        :param width: FNO 隐藏层通道宽
        :param num_layers: 傅里叶层堆叠的深度
        """
        super(TimeDomainFNO, self).__init__()
        self.modes = modes
        self.width = width
        self.num_layers = num_layers
        
        # 输入通道计算:
        # 8*8 密度矩阵实部 + 8*8 密度矩阵虚部 = 128
        # 时间网格 t = 1
        # 物理参数 (we, wn1, wn2, g1e, g2e) = 5
        self.in_channels = 128 + 1 + 5
        self.out_channels = 128  # 预测未来的密度矩阵

        # 升维层 (Lifting Layer): 将输入物理量映射到高维隐藏空间
        self.fc_in = nn.Linear(self.in_channels, self.width)
        self.ln = nn.LayerNorm(self.width)

        # FNO 层组
        self.sp_convs = nn.ModuleList([
            SpectralConv1d(self.width, self.width, self.modes) for _ in range(num_layers)
        ])
        # W 层组 (用于残差连接，保持空间局部性，这里即时间局部性)
        self.ws = nn.ModuleList([
            nn.Conv1d(self.width, self.width, kernel_size=1) for _ in range(num_layers)
        ])

        # 降维层 (Projection Layer): 映射回物理空间
        self.fc_out1 = nn.Linear(self.width, 256)
        self.fc_out2 = nn.Linear(256, self.out_channels)

    def forward(self, rho_seq, t_grid, params):
            B, T, H, W, C = rho_seq.shape
            
            # 1. 展平密度矩阵
            rho_flat = rho_seq.view(B, T, -1)
            
            # ==========================================
            # 缩放技巧 (Scaling): 放大特征，防止梯度消失
            # ==========================================
            # rho_flat = rho_flat * 1000.0  
            
            params_expanded = params.unsqueeze(1).expand(B, T, 5)
            
            # 输入拼接
            x = torch.cat([rho_flat, t_grid, params_expanded], dim=-1)
            
            # ... (中间的 SpectralConv1d 和 Linear 层保持不变) ...
            x = self.fc_in(x)
            x = self.ln(x)
            x = x.permute(0, 2, 1)
            for i in range(self.num_layers):
                x1 = self.sp_convs[i](x)
                x2 = self.ws[i](x)
                x = x1 + x2
                if i < self.num_layers - 1:
                    x = F.gelu(x)
            x = x.permute(0, 2, 1)
            x = F.gelu(self.fc_out1(x))
            x = self.fc_out2(x)
            
            # ==========================================
            # 恢复缩放比例
            # ==========================================
            x = x / 1000.0
            
            out_rho = x.view(B, T, 8, 8, 2)
            return out_rho

# ==========================================
# 🚀 快速测试脚本验证维度与流转
# ==========================================
if __name__ == "__main__":
    B, T = 32, 500  # 模拟 Batch=32, 当前预测的时间窗口长度为 500 点的高频采样
    
    # 模拟输入：过去 T 个时间步的密度矩阵演化
    dummy_rho = torch.rand((B, T, 8, 8, 2)) 
    dummy_t = torch.linspace(0, 0.05, T).unsqueeze(0).unsqueeze(-1).expand(B, T, 1) # 0 到 0.05纳秒
    dummy_params = torch.rand((B, 5))
    
    # 实例化 FNO 模型
    # 由于是高频演化，modes 设置得偏大一些以捕捉振荡
    model = TimeDomainFNO(modes=64, width=128, num_layers=4)
    
    # 推理
    pred_rho = model(dummy_rho, dummy_t, dummy_params)
    
    print("输入序列维度:", dummy_rho.shape)
    print("输出预测维度:", pred_rho.shape)
    print("\n模型参数量:", sum(p.numel() for p in model.parameters() if p.requires_grad))
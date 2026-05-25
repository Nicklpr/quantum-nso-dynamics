import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset

# ============================================================
# 1. 数据集准备 (兼容所有 Python 3.x 版本)
# 目标：学习从参数 omega_e 到 演化序列 <Z_e(t)> 的映射
# ============================================================
class FNOQuantumDataset(Dataset):
    def __init__(self, num_samples=1000, time_steps=128):
        self.T = time_steps
        self.t_axis = np.linspace(0, 20, time_steps)
        
        # 随机生成参数 omega_e (输入特征)
        omega_es = np.random.uniform(0.5, 3.0, num_samples)
        self.x = torch.tensor(omega_es, dtype=torch.float32).view(-1, 1, 1)
        
        self.y_list = []
        # 移除 := 运算符，使用标准赋值
        for w in omega_es:
            # 物理规律: <Z_e(t)> = cos(w * t)
            traj = torch.tensor(np.cos(w * self.t_axis), dtype=torch.float32)
            self.y_list.append(traj)
        
        # y 形状: [Batch, 1, Time_steps]
        self.y = torch.stack(self.y_list, dim=1).unsqueeze(1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

# ============================================================
# 2. FNO 核心组件实现
# ============================================================

class SpectralConv1d(nn.Module):
    """
    傅里叶频谱卷积层：在频率域进行权重乘法
    """
    def __init__(self, in_channels, out_channels, modes):
        super(SpectralConv1d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        
        # 权重使用 complex64，避免实部虚部拼接带来的维度混乱
        # 形状: [in_channels, out_channels, modes]
        self.weights = nn.Parameter(
            torch.randn(in_channels, out_channels, modes, dtype=torch.complex64) * 0.02
        )

    def forward(self, x):
        # x 形状: [Batch, Channels, Time]
        batch_size = x.shape[0]
        
        # 1. 变换到频率域 (Real FFT)
        x_ft = torch.fft.rfft(x)
        
        # 2. 准备输出的频率域张量 (初始化为 0)
        out_ft = torch.zeros_like(x_ft, dtype=torch.complex64)
        
        # 3. 仅在低频部分 (modes) 应用学习到的权重
        # 限制 modes 不超过频率分量的总数
        actual_modes = min(self.modes, x_ft.shape[-1])
        
        for r in range(actual_modes):
            # 使用 einsum 实现高效的通道间频率映射
            # b: batch, i: in_channels, o: out_channels, r: frequency
            # 提取输入该频率的通道分量 [batch, in_channels]
            x_part = x_ft[:, :, r]
            # 提取权重 [in_channels, out_channels]
            w_part = self.weights[:, :, r]
            # 矩阵乘法得到输出该频率的通道分量 [batch, out_channels]
            out_ft[:, :, r] = torch.matmul(x_part, w_part)
            
        # 4. 逆变换回到时域 (Inverse Real FFT)
        return torch.fft.irfft(out_ft, n=x.shape[-1])

class FNO1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes, width, time_steps=128):
        super(FNO1d, self).__init__()
        self.width = width
        self.modes = modes
        self.time_steps = time_steps
        
        # 1. Lifting: 将输入的 1 维参数扩展到高维特征空间
        self.p = nn.Linear(in_channels, width)
        
        # 2. Spectral Convolution Layers
        self.conv1 = SpectralConv1d(width, width, modes)
        self.conv2 = SpectralConv1d(width, width, modes)
        
        # 3. Skip Connections (残差连接)
        self.w1 = nn.Conv1d(width, width, kernel_size=1)
        self.w2 = nn.Conv1d(width, width, kernel_size=1)
        
        # 4. Projection: 投影回输出维度
        self.q = nn.Conv1d(width, out_channels, kernel_size=1)

    def forward(self, x):
        # x 输入: [Batch, 1, 1] (即 omega_e)
        
        # Step 1: Lifting & Expansion
        # [Batch, 1, 1] -> [Batch, Width, 1]
        x = self.p(x.transpose(1, 2)).transpose(1, 2)
        
        # Step 2: 关键步 - 将参数扩展到整个时间轴 (Broadcast to Time Dimension)
        # 使得算子可以在时间轴上进行“卷积”
        x = x.expand(-1, -1, self.time_steps) 
        
        # Step 3: Spectral Convolution Block 1
        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = F.relu(x1 + x2)
        
        # Step 4: Spectral Convolution Block 2
        x3 = self.conv2(x)
        x4 = self.w2(x)
        x = F.relu(x3 + x4)
        
        # Step 5: Projection
        x = self.q(x)
        return x

# ============================================================
# 3. 训练与验证流程
# ============================================================
if __name__ == "__main__":
    # 配置参数
    device = torch.device("cuda" 
                          if torch.cuda.is_available() 
                          else "cpu")
    print(f"Using device: {device}")
    
    TIME_STEPS = 128
    BATCH_SIZE = 32
    EPOCHS = 40
    
    # 1. 准备数据
    train_dataset = FNOQuantumDataset(num_samples=1000, time_steps=TIME_STEPS)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 2. 初始化模型
    # 输入 1 维 (omega_e), 输出 1 维 (Z_e 序列), 模式 16, 宽度 32
    model = FNO1d(in_channels=1, out_channels=1, modes=16, width=32, time_steps=TIME_STEPS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    criterion = nn.MSELoss()

    # 3. 训练循环
    print("Starting Training...")
    model.train()
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        if epoch % 5 == 0 or epoch == 1:
            print("Epoch [{}]/{} , Loss: {:.6f}".format(epoch, EPOCHS, total_loss/len(train_loader)))

    # 4. 测试与可视化
    model.eval()
    with torch.no_int():
        # 测试一个随机的 omega_e 参数
        test_omega = torch.tensor([[[2.1]]], dtype=torch.float32).to(device)
        
        # 真实的物理轨迹 (Ground Truth)
        t_test = torch.linspace(0, 20, TIME_STEPS).to(device)
        true_traj = torch.cos(2.1 * t_test).unsqueeze(0).unsqueeze(0)
        
        # 模型的预测
        pred_traj = model(test_omega)

        # 绘图
        plt.figure(figsize=(12, 5))
        plt.plot(true_traj.cpu().numpy().flatten(), label="Ground Truth (Physics)", color='black', linestyle='--')
        plt.plot(pred_traj.cpu().numpy().flatten(), label="FNO Prediction", color='red', alpha=0.8)
        plt.title("FNO Learning Quantum Evolution (omega_e = 2.1)")
        plt.xlabel("Time (t)")
        plt.ylabel(r"$\langle Z_e(t) \rangle$")
        plt.legend()
        plt.grid(True)
        plt.show()

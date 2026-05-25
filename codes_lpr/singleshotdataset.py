import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np  

# 设置全局默认精度为双精度，防止微小耦合量级被截断
torch.set_default_dtype(torch.float64)

class QuantumSystemDataset(Dataset):
    def __init__(self, num_samples=1000000, seed=42):
        """
        量子多体系统数据集
        :param num_samples: 数据集样本数量
        """
        super().__init__()
        torch.manual_seed(seed)
        self.num_samples = num_samples
        
        # ==========================================
        # 1. 物理参数随机采样 (模拟高低频尺度分离)
        # 假设 5 个参数的单位统一为 GHz
        # ==========================================
        # 参数 1: 电子主频率 (高频，纳秒级演化) ~ [2.0, 3.0] GHz
        p0 = torch.empty(num_samples, 1).uniform_(200.0, 3000.0)
        
        # 参数 2, 3: 核自旋频率 (中低频) ~ [0.01, 0.1] GHz
        p1 = torch.empty(num_samples, 1).uniform_(1, 50)
        p2 = torch.empty(num_samples, 1).uniform_(1, 50)
        
        # 参数 4, 5: 微弱的超精细耦合 (极低频，微秒级包络，10^-4 量级) ~ [1e-4, 5e-4] GHz
        p3 = torch.empty(num_samples, 1).uniform_(10, 60)
        p4 = torch.empty(num_samples, 1).uniform_(10, 60)
        
        # 拼接成 (N, 5) 的参数矩阵
        self.params = torch.cat([p0, p1, p2, p3, p4], dim=1)
        
        # ==========================================
        # 2. 预计算物理系统的真实基底与能级
        # ==========================================
        print("正在预计算真实的哈密顿量、能级和本征态，这可能需要几十秒...")
        self.H_true = self._build_hamiltonians(self.params)
        
        # 使用 eigh 进行厄米矩阵对角化
        # E_true: (N, 8) 实数能级
        # V_true: (N, 8, 8) 复数本征基底
        self.E_true, self.V_true = torch.linalg.eigh(self.H_true)
        
        # ==========================================
        # 3. 生成初始密度矩阵 rho_0
        # ==========================================
        self.rho_0 = self._generate_initial_states(num_samples)
        print("数据集构建完成！")

    def _build_hamiltonians(self, params):
        """
        根据 5 个物理参数，构建 8x8 的哈密顿量矩阵 (3 Qubit 系统为例)
        你可以根据真实的物理公式修改这里的张量积逻辑
        """
        N = params.shape[0]
        
        # 泡利矩阵定义
        I = torch.eye(2, dtype=torch.complex128)
        sx = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
        sy = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
        sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
        
        def kron3(A, B, C):
            return torch.kron(torch.kron(A, B), C)
        
        # 基础算符扩展到 8x8 空间
        Sz1 = kron3(sz, I, I).unsqueeze(0).expand(N, 8, 8) # (N, 8, 8)
        Sz2 = kron3(I, sz, I).unsqueeze(0).expand(N, 8, 8)
        Sz3 = kron3(I, I, sz).unsqueeze(0).expand(N, 8, 8)
        S1_dot_S2 = (kron3(sx, sx, I) + kron3(sy, sy, I) + kron3(sz, sz, I)).unsqueeze(0).expand(N, 8, 8)
        S1_dot_S3 = (kron3(sx, I, sx) + kron3(sy, I, sy) + kron3(sz, I, sz)).unsqueeze(0).expand(N, 8, 8)
        
        # 取出参数 (N, 1, 1) 以便广播相乘
        w_e = params[:, 0].view(N, 1, 1)
        w_n1 = params[:, 1].view(N, 1, 1)
        w_n2 = params[:, 2].view(N, 1, 1)
        A_1 = params[:, 3].view(N, 1, 1)
        A_2 = params[:, 4].view(N, 1, 1)
        
        # 组装哈密顿量 H = w_e*Sz1 + w_n1*Sz2 + w_n2*Sz3 + A_1*(S1·S2) + A_2*(S1·S3)
        H = - (w_e * Sz1) - (w_n1 * Sz2) - (w_n2 * Sz3) + (A_1 * S1_dot_S2) + (A_2 * S1_dot_S3)
        return H
    def _generate_initial_states(self, num_samples):
            """
            生成系统的初始密度矩阵 rho_0
            一半样本初始化为 |000><000| (照亮上子空间)
            一半样本初始化为 |100><100| (照亮下子空间)
            """
            # 初始化全为 0 的复数张量 (N, 8, 8)
            rho_0 = torch.zeros((num_samples, 8, 8), dtype=torch.complex128)
            
            # 计算严格的一半样本数量
            half_n = num_samples // 2
            
            # 1. 前一半样本赋值为 |000><000| 
            # (索引 0 对应二进制 000)
            rho_0[:half_n, 0, 0] = 1.0
            
            # 2. 后一半样本赋值为 |100><100| 
            # (索引 4 对应二进制 100)
            rho_0[half_n:, 4, 4] = 1.0
            
            # 处理奇数样本量的情况（通常 num_samples 都是偶数，这里为了严谨）
            if num_samples % 2 != 0:
                rho_0[-1, 0, 0] = 1.0
                
            return rho_0

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        """
        每次获取数据时，返回网络需要的所有 Ground Truth
        """
        return {
            'params': self.params[idx],       # (5,)
            'H_true': self.H_true[idx],       # (8, 8)
            'E_true': self.E_true[idx],       # (8,)
            'V_true': self.V_true[idx],       # (8, 8)
            'rho_0': self.rho_0[idx]          # (8, 8)
        }

# ==========================================
# 🚀 测试与使用方法
# ==========================================
if __name__ == "__main__":
    # 创建包含 50000 个样本的数据集
    dataset = QuantumSystemDataset(num_samples=50000)
    
    # 放入 DataLoader，设置 Batch Size 为 1024
    dataloader = DataLoader(dataset, batch_size=1024, shuffle=True, num_workers=0)
    
    # 取出一个 Batch 查看
    for batch in dataloader:
        print("\n--- Batch 加载成功 ---")
        print("Params shape:", batch['params'].shape)     # 预期: [1024, 5]
        print("H_true shape:", batch['H_true'].shape)     # 预期: [1024, 8, 8]
        print("E_true shape:", batch['E_true'].shape)     # 预期: [1024, 8]
        print("V_true shape:", batch['V_true'].shape)     # 预期: [1024, 8, 8]
        
        # 你可以直接把 E_true 和 V_true 喂给你网络输出的 E_pred 和 V_pred 算 MSE
        break
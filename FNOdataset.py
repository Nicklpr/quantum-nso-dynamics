import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

# 设置全局默认精度为双精度，防止微小耦合量级被截断
torch.set_default_dtype(torch.float64)

class QuantumTimeEvolutionDataset(Dataset):
    def __init__(self, num_samples=10000, num_steps=50, t_max=10.0, seed=42):
        """
        用于 FNO 的量子时间演化数据集
        :param num_samples: 数据集样本数量
        :param num_steps: 时间步数量 (用于自回归训练)
        :param t_max: 最大演化时间 (单位与系统频率一致，例如纳秒)
        """
        super().__init__()
        torch.manual_seed(seed)
        self.num_samples = num_samples
        self.num_steps = num_steps
        self.t_max = t_max
        self.t_grid = torch.linspace(0, t_max, num_steps, dtype=torch.float64)
        
        # ==========================================
        # 1. 物理参数随机采样
        # 假设 5 个参数的单位统一为 GHz (角频率)
        # ==========================================
        p0 = torch.empty(num_samples, 1).uniform_(2000.0, 3000.0)  # w_e: 电子主频率
        p1 = torch.empty(num_samples, 1).uniform_(1, 50)          # w_n1: 核自旋频率 1
        p2 = torch.empty(num_samples, 1).uniform_(1, 50)          # w_n2: 核自旋频率 2
        p3 = torch.empty(num_samples, 1).uniform_(10, 60)         # g_1e: 超精细耦合 1
        p4 = torch.empty(num_samples, 1).uniform_(10, 60)         # g_2e: 超精细耦合 2
        
        self.params = torch.cat([p0, p1, p2, p3, p4], dim=1)
        
        # ==========================================
        # 2. 构建哈密顿量并对角化
        # ==========================================
        print("正在构建真实的哈密顿量...")
        self.H_true = self._build_hamiltonians(self.params)
        
        print("正在对角化系统 (计算能级和本征态)...")
        self.E_true, self.V_true = torch.linalg.eigh(self.H_true)
        
        # ==========================================
        # 3. 生成初始态 (电子叠加态) 并模拟时间演化
        # ==========================================
        print(f"正在计算 {num_steps} 步的时间演化矩阵，这可能需要一些时间...")
        self.rho_0 = self._generate_initial_states(num_samples)
        self.rho_seq = self._simulate_evolution(self.E_true, self.V_true, self.rho_0, num_steps)
        print("数据集构建完成！")

    def _build_hamiltonians(self, params):
        """
        根据公式精确构建哈密顿量 (包含正确的 1/2 和 1/4 系数)
        """
        N = params.shape[0]
        
        I = torch.eye(2, dtype=torch.complex128)
        sx = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
        sy = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
        sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
        
        def kron3(A, B, C):
            return torch.kron(torch.kron(A, B), C)
        
        # 电子 (e) 为 Qubit 1, 核 (m1) 为 Qubit 2, 核 (m2) 为 Qubit 3
        Ze = kron3(sz, I, I).unsqueeze(0).expand(N, 8, 8)
        Zm1 = kron3(I, sz, I).unsqueeze(0).expand(N, 8, 8)
        Zm2 = kron3(I, I, sz).unsqueeze(0).expand(N, 8, 8)
        
        # \sigma_m \cdot \sigma_e 
        # 核1与电子的耦合
        Sm1_dot_Se = (kron3(sx, sx, I) + kron3(sy, sy, I) + kron3(sz, sz, I)).unsqueeze(0).expand(N, 8, 8)
        # 核2与电子的耦合
        Sm2_dot_Se = (kron3(sx, I, sx) + kron3(sy, I, sy) + kron3(sz, I, sz)).unsqueeze(0).expand(N, 8, 8)
        
        w_e = params[:, 0].view(N, 1, 1)
        w_n1 = params[:, 1].view(N, 1, 1)
        w_n2 = params[:, 2].view(N, 1, 1)
        g_1e = params[:, 3].view(N, 1, 1)
        g_2e = params[:, 4].view(N, 1, 1)
        
        # 严格对应公式: H = -(\omega_e / 2)Ze - (\omega_m / 2)Zm + (g_{me} / 4)(\sigma_m \cdot \sigma_e)
        H = - (w_e / 2.0) * Ze \
            - (w_n1 / 2.0) * Zm1 \
            - (w_n2 / 2.0) * Zm2 \
            + (g_1e / 4.0) * Sm1_dot_Se \
            + (g_2e / 4.0) * Sm2_dot_Se
            
        return H

    def _generate_initial_states(self, num_samples):
        """
        初始态设为电子叠加态，核自旋基态: 1/sqrt(2) (|0> + |1>) \otimes |00>
        也就是 |psi> = 1/sqrt(2) (|000> + |100>)
        rho_0 应该在 (0,0), (4,4), (0,4), (4,0) 处的值为 0.5
        """
        rho_0 = torch.zeros((num_samples, 8, 8), dtype=torch.complex128)
        
        rho_0[:, 0, 0] = 0.5
        rho_0[:, 4, 4] = 0.5
        rho_0[:, 0, 4] = 0.5
        rho_0[:, 4, 0] = 0.5
        
        return rho_0

    def _simulate_evolution(self, E, V, rho_0, num_steps):
        """
        使用 U(t) = V * exp(-iEt) * V^\dagger 严格求解时间演化
        返回形状: (N, T, 8, 8)
        """
        N = E.shape[0]
        
        # 扩展能级以便进行时间积分: E -> (N, T, 8)
        E_expanded = E.unsqueeze(1) * self.t_grid.view(1, num_steps, 1)
        
        # 构建对角化的演化算符 D(t) = exp(-iEt) -> (N, T, 8, 8)
        U_diag = torch.diag_embed(torch.exp(-1j * E_expanded))
        
        # V -> (N, 1, 8, 8)
        V_exp = V.unsqueeze(1)
        V_dag = V_exp.mH  # 共轭转置
        
        # 计算 U(t) = V * exp(-iEt) * V^\dagger
        U = V_exp @ U_diag @ V_dag
        
        # 计算 rho(t) = U(t) * rho_0 * U^\dagger(t)
        rho_0_exp = rho_0.unsqueeze(1) # (N, 1, 8, 8)
        rho_t = U @ rho_0_exp @ U.mH
        
        return rho_t

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        """
        将复数矩阵拆分为实部和虚部通道，以适配标准 FNO 模型。
        """
        rho_seq_complex = self.rho_seq[idx] # (T, 8, 8)
        
        # 将复数拆分为实部和虚部，作为特征通道堆叠 -> (T, 8, 8, 2)
        rho_seq_real = torch.stack([rho_seq_complex.real, rho_seq_complex.imag], dim=-1)
        
        return {
            'params': self.params[idx].to(torch.float32),      # (5,) - 可作为全局条件输入 FNO
            'rho_seq': rho_seq_real.to(torch.float32)          # (T, 8, 8, 2) - FNO 的时空序列数据
        }

# ==========================================
# 测试与使用方法
# ==========================================
if __name__ == "__main__":
    # 创建包含 1000 个样本的数据集，演化 50 个时间步
    dataset = QuantumTimeEvolutionDataset(num_samples=1000, num_steps=50, t_max=5.0)
    
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    for batch in dataloader:
        print("\n--- Batch 加载成功 ---")
        print("物理参数 shape:", batch['params'].shape)     # [Batch, 5]
        print("演化密度矩阵序列 shape:", batch['rho_seq'].shape) # [Batch, Time_steps, 8, 8, Channels]
        print("通道 0: 密度矩阵实部, 通道 1: 密度矩阵虚部")
        
        # 提取当前时间步 t 和 下一个时间步 t+1 用于自回归训练
        # 例如 x = batch['rho_seq'][:, :-1]   # 输入
        #      y = batch['rho_seq'][:, 1:]    # 预测目标
        break
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader, IterableDataset

# 导入你刚刚生成的 data.py 里的函数
from data import simulate_central_spin_dynamics, generate_default_initial_state
torch.set_default_dtype(torch.float64)

def create_quantum_dataset(omega_e, omega_m, g_me, t_array, window_size=10, rho0=None):
    """
    根据给定的物理参数生成滑动窗口数据集。
    
    参数:
    omega_e, omega_m, g_me : 哈密顿量参数
    t_array : 时间序列数组
    window_size : 滑动窗口长度 (默认 200)
    rho0 : 初始密度矩阵 (可选)
    
    返回:
    X_rho    : [Batch, window_size, 8, 8] (复数) - 历史密度矩阵序列
    X_params : [Batch, window_size, 5]    (实数) - 哈密顿量系数序列
    X_rho0   : [Batch, 8, 8]              (复数) - 系统的初始态
    Y_rho    : [Batch, 8, 8]              (复数) - 预测目标: 下一步的密度矩阵
    Y_exp_Z  : [Batch, 1]                 (实数) - 预测目标: 下一步的 <Z_e> 期望值
    """
    
    # 1. 如果没有传入初态，使用默认初态
    if rho0 is None:
        rho0 = generate_default_initial_state()
        
    # 2. 调用 data.py 获取完整的演化轨迹和期望值
    rhos, exp_X, exp_Y, exp_Z = simulate_central_spin_dynamics(
        omega_e=omega_e, 
        omega_m=omega_m, 
        g_me=g_me, 
        t_array=t_array, 
        rho0=rho0
    )
    
    # 3. 准备数据列表
    list_X_rho, list_Y_rho = [], []
    list_Y_exp_Z = []
    
    # 滑动窗口切片: 用 [i : i+window_size] 的数据，预测第 i+window_size 个点
    num_samples = len(rhos) - window_size
    for i in range(num_samples):
        list_X_rho.append(rhos[i : i + window_size])
        list_Y_rho.append(rhos[i + window_size])
        list_Y_exp_Z.append([exp_Z[i + window_size]]) # 打包成 [1] 的形状
        
    # 4. 转换为 PyTorch 张量
    # 密度矩阵使用 complex64 (占用空间比 complex128 小，适合深度学习，且精度足够)
    X_rho = torch.tensor(np.array(list_X_rho), dtype=torch.complex128)
    Y_rho = torch.tensor(np.array(list_Y_rho), dtype=torch.complex128)
    
    # 期望值使用 float32
    Y_exp_Z = torch.tensor(np.array(list_Y_exp_Z), dtype=torch.float64)
    
    # 5. 构建哈密顿量特征参数 (将 5 个参数打包并复制到每个时间步)
    # [omega_e, omega_m1, omega_m2, g_me1, g_me2]
    params_array = np.array([omega_e, omega_m[0], omega_m[1], g_me[0], g_me[1]])
    # 先做成形状 [1, 1, 5]
    X_params = torch.tensor(params_array, dtype=torch.float64).view(1, 1, 5)
    # 扩展为 [Batch, window_size, 5]
    X_params = X_params.repeat(num_samples, window_size, 1)
    
    # 6. 构建初态特征
    # 初态对整个序列是不变的，直接扩展为 [Batch, 8, 8]
    X_rho0 = torch.tensor(rho0, dtype=torch.complex128).unsqueeze(0).repeat(num_samples, 1, 1)
    
    return X_rho, X_params, X_rho0, Y_rho, Y_exp_Z

def get_dataloader(X_rho, X_params, X_rho0, Y_rho, Y_exp_Z, batch_size=32, shuffle=True):
    """
    将生成的张量打包成 DataLoader 供模型训练使用
    """
    dataset = TensorDataset(X_rho, X_params, X_rho0, Y_rho, Y_exp_Z)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader


def generate_multi_trajectory_dataset(num_trajectories, phase, t_array, window_size=10, rho0=None):
    """
    随机采样哈密顿量参数，生成多条轨迹并打包成一个大 Dataset
    """
    if rho0 is None:
        rho0 = generate_default_initial_state()
        
    all_X_rho, all_X_params, all_X_rho0, all_Y_rho, all_Y_exp_Z = [], [], [], [], []
    
    print(f"⏳ 开始采样并生成 {num_trajectories} 条不同参数范围随机演化轨迹...")
    
    for idx in range(num_trajectories):


        omega_e = np.random.uniform(1000, 3000)
        omega_m = [np.random.uniform(10.0, 20.0), np.random.uniform(10.0, 20.0)]
        g_me = [np.random.uniform(10.0, 30.0), np.random.uniform(10.0, 30.0)]


        # ==========================================
        # 2. 调用底层模拟生成一条轨迹
        # ==========================================
        rhos, _, _, exp_Z = simulate_central_spin_dynamics(
            omega_e, omega_m, g_me, t_array, rho0
        )
        
        # ==========================================
        # 3. 滑动窗口切片
        # ==========================================
        num_samples = len(rhos) - window_size
        list_X_rho, list_Y_rho, list_Y_exp_Z = [], [], []
        
        for i in range(num_samples):
            list_X_rho.append(rhos[i : i + window_size])
            list_Y_rho.append(rhos[i + window_size])
            list_Y_exp_Z.append([exp_Z[i + window_size]])
            
        # 转换为张量
        X_rho_traj = torch.tensor(np.array(list_X_rho), dtype=torch.complex128)
        Y_rho_traj = torch.tensor(np.array(list_Y_rho), dtype=torch.complex128)
        Y_exp_Z_traj = torch.tensor(np.array(list_Y_exp_Z), dtype=torch.float64)
        
        # 处理参数特征 (扩展维度)
        params_array = np.array([omega_e, omega_m[0], omega_m[1], g_me[0], g_me[1]])
        X_params_traj = torch.tensor(params_array, dtype=torch.float64).view(1, 1, 5).repeat(num_samples, window_size, 1)
        
        # 处理初态特征
        X_rho0_traj = torch.tensor(rho0, dtype=torch.complex128).unsqueeze(0).repeat(num_samples, 1, 1)
        
        # ==========================================
        # 4. 收集到总列表中
        # ==========================================
        all_X_rho.append(X_rho_traj)
        all_X_params.append(X_params_traj)
        all_X_rho0.append(X_rho0_traj)
        all_Y_rho.append(Y_rho_traj)
        all_Y_exp_Z.append(Y_exp_Z_traj)
        
        if (idx + 1) % 5 == 0:
            print(f"  ✅ 已完成 {idx + 1} / {num_trajectories} 条轨迹生成")

    # ==========================================
    # 5. 在 Batch 维度上拼接所有轨迹数据
    # ==========================================
    final_X_rho = torch.cat(all_X_rho, dim=0)
    final_X_params = torch.cat(all_X_params, dim=0)
    final_X_rho0 = torch.cat(all_X_rho0, dim=0)
    final_Y_rho = torch.cat(all_Y_rho, dim=0)
    final_Y_exp_Z = torch.cat(all_Y_exp_Z, dim=0)
    
    print(f"🎉 全部数据生成完毕！总滑动窗口样本数: {final_X_rho.shape[0]}")
    
    return TensorDataset(final_X_rho, final_X_params, final_X_rho0, final_Y_rho, final_Y_exp_Z)

import torch
import numpy as np
from scipy.linalg import expm
from torch.utils.data import Dataset

class DynamicDilatedDataset(Dataset):
    def __init__(self, num_samples, dt=0.001, t_max=2.0, 
                 total_lookback=100, num_dilated_points=10, num_recent_points=3):
        """
        参数:
        num_samples : 一个 Epoch 生成的虚拟样本数
        dt : 物理时间步长 (微秒)
        t_max : 瞬移的最大时间，建议设为 >1 倍的最低频周期长度 (比如 2.0 微秒)
        total_lookback : 实际覆盖的物理历史步数 (比如 100)
        num_dilated_points : 从历史中稀疏采样的点数 (决定低频视野)
        num_recent_points : 密集的近期采样的点数 (决定高频精度)
        """
        self.num_samples = num_samples
        self.dt = dt
        self.t_max = t_max
        self.total_lookback = total_lookback
        self.num_dilated_points = num_dilated_points
        self.num_recent_points = num_recent_points
        self.stride = self.total_lookback // self.num_dilated_points
        
        # 获取你的初态 (请替换为你 data.py 里的函数)
        # self.rho0 = generate_default_initial_state()
        self.rho0 = generate_default_initial_state() # 占位
        

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 1. 现场随机物理参数
        omega_e = np.random.uniform(500.0, 2000.0)
        omega_m1 = np.random.uniform(5.0, 10.0)
        omega_m2 = np.random.uniform(5.0, 10.0)
        g_1 = np.random.uniform(1.0, 5.0)
        g_2 = np.random.uniform(1.0, 5.0)
        params = np.array([omega_e, omega_m1, omega_m2, g_1, g_2])
        

        sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
        sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
        I2 = np.eye(2, dtype=complex)
        
        # 辅助函数：计算三个矩阵的克罗内克积
        def kron3(A, B, C):
            return np.kron(A, np.kron(B, C))
        
        # 2. 构建全空间算符 (电子 ⊗ 核1 ⊗ 核2)
        X_e = kron3(sigma_x, I2, I2)
        Y_e = kron3(sigma_y, I2, I2)
        Z_e = kron3(sigma_z, I2, I2)
        
        X_m1, Y_m1, Z_m1 = kron3(I2, sigma_x, I2), kron3(I2, sigma_y, I2), kron3(I2, sigma_z, I2)
        X_m2, Y_m2, Z_m2 = kron3(I2, I2, sigma_x), kron3(I2, I2, sigma_y), kron3(I2, I2, sigma_z)
        

        # 3. 构建哈密顿量
        H_zeeman_e = -(omega_e)/2 * Z_e
        H_zeeman_m = -(omega_m1)/2 * Z_m1 - (omega_m2)/2 * Z_m2
        
        H_int_1 = (g_1)/4 * (X_m1 @ X_e + Y_m1 @ Y_e + Z_m1 @ Z_e)
        H_int_2 = (g_2)/4 * (X_m2 @ X_e + Y_m2 @ Y_e + Z_m2 @ Z_e)
        
        H = H_zeeman_e + H_zeeman_m + H_int_1 + H_int_2
        # 构建哈密顿量 (请替换为你 data.py 里的函数)
        
        # H = build_hamiltonian(omega_e, [omega_m1, omega_m2], [g_1, g_2]) # 占位

        # 2. 随机瞬移到低频周期的某个相位 (全周期覆盖的秘诀)
        t_start = np.random.uniform(0, self.t_max)
        U_start = expm(-1j * H * t_start)
        rho_current = U_start @ self.rho0 @ U_start.conj().T
        
        # 3. 极速生成局部的一段完整演化 (总长 total_lookback + 1 步)
        # 预计算一步的演化算子
        U_step = expm(-1j * H * self.dt)
        U_step_dag = U_step.conj().T
        
        rho_sequence = np.zeros((self.total_lookback + 1, 8, 8), dtype=complex)
        rho_sequence[0] = rho_current
        
        # 这点 NumPy 8x8 乘法在 CPU 上只需要几十微秒，极其迅速
        for i in range(1, self.total_lookback + 1):
            rho_current = U_step @ rho_current @ U_step_dag
            rho_sequence[i] = rho_current
            
        # 4. ================= 核心魔法：空洞切片 =================
        X_rho_full = rho_sequence[:-1]  # 历史窗口 [total_lookback, 8, 8]
        Y_rho_target = rho_sequence[-1] # 预测目标 [8, 8]
        
        # A. 提取宏观低频趋势 (跳跃采样)
        X_dilated = X_rho_full[0 : self.total_lookback : self.stride]
        
        # B. 提取微观高频细节 (连续采样末尾几步)
        X_recent = X_rho_full[-self.num_recent_points:]
        
        # 拼合送给网络的最终输入
        # 此时序列长度从 100 被压缩到了 (10 + 3) = 13！
        X_final = np.concatenate([X_dilated, X_recent], axis=0) 
        
        # 扩展参数以匹配新的序列长度
        seq_len = X_final.shape[0]
        X_params = np.tile(params, (seq_len, 1))

# 5. 补齐 train2.py 需要的 5 个返回值
        # =========================================================
        # 变量 3: rho_initial (用于能量守恒，直接取这段轨迹的第一个点)
        rho_initial = rho_sequence[0]
        
        # 变量 5: target_exp_Z (计算电子 Z 轴的期望值)
        # 假设 8x8 矩阵，电子自旋在第一个比特，后面是两个核自旋 (2x2=4)
        sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
        I4 = np.eye(4, dtype=complex)
        Z_e = np.kron(sigma_z, I4)
        
        # 计算观测值 Tr(Z_e * rho)
        target_exp_Z = np.trace(Z_e @ Y_rho_target).real

        # 完美对齐 train2.py 的 5 个变量解包！
        return (
            torch.tensor(X_final, dtype=torch.complex128),
            torch.tensor(X_params, dtype=torch.float64),
            torch.tensor(rho_initial, dtype=torch.complex128),
            torch.tensor(Y_rho_target, dtype=torch.complex128),
            torch.tensor(target_exp_Z, dtype=torch.float64)
        )
# # ==========================================
# 模块自测
# ==========================================
if __name__ == "__main__":
    print("正在生成测试数据集...")
    t_steps = np.linspace(0, 1, 500) # 500 个时间点
    window = 100 # 设定滑动窗口长度为 100
    
    # 调用函数创建数据
    X_rho, X_params, X_rho0, Y_rho, Y_exp_Z = create_quantum_dataset(
        omega_e=1000.0, 
        omega_m=[2.0, 3.0], 
        g_me=[1.5, 1.0], 
        t_array=t_steps, 
        window_size=window
    )
    
    print("数据集构建成功！张量形状如下：")
    print(f"输入 - 历史密度矩阵 X_rho:  {X_rho.shape}  (类型: {X_rho.dtype})")
    print(f"输入 - 哈密顿量参数 X_params: {X_params.shape}  (类型: {X_params.dtype})")
    print(f"输入 - 初始密度矩阵 X_rho0:   {X_rho0.shape}   (类型: {X_rho0.dtype})")
    print(f"输出 - 目标密度矩阵 Y_rho:    {Y_rho.shape}   (类型: {Y_rho.dtype})")
    print(f"输出 - 目标期望值 Y_exp_Z:    {Y_exp_Z.shape}  (类型: {Y_exp_Z.dtype})")
    
    # 测试 DataLoader 封装
    loader = get_dataloader(X_rho, X_params, X_rho0, Y_rho, Y_exp_Z, batch_size=16)
    batch = next(iter(loader))
    print(f"\nDataLoader 测试成功！一个 Batch 的 X_rho 形状: {batch[0].shape}")
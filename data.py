import numpy as np
from scipy.linalg import expm
import torch


# ==========================================
# 辅助函数：生成默认初态
# ==========================================
def generate_default_initial_state():
    """
    生成默认的 8x8 初始密度矩阵 rho(0)
    电子处于叠加态，核自旋处于纯态 |0>
    """
    # 电子处于叠加态: (|up><up| + |up><down| + |down><up| + |down><down|)/2
    rho_e = 0.5 * np.array([[1, 1], [1, 1]], dtype=complex)
    
    # 浴(核自旋)初始化
    rho_1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_2 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho_b = np.kron(rho_1, rho_2)
    
    # 完整的初始密度矩阵 rho(0)
    rho0 = np.kron(rho_e, rho_b)
    return rho0

# ==========================================
# 核心函数：中心自旋模型演化
# ==========================================
def simulate_central_spin_dynamics(omega_e, omega_m, g_me, t_array, rho0=None):
    """
    模拟 1个电子自旋 + 2个核自旋 的中心自旋模型演化
    
    参数:
    omega_e : float, 电子的塞曼频率 (omega_e)
    omega_m : list 或 tuple, 包含两个核自旋的塞曼频率 [omega_m1, omega_m2]
    g_me    : list 或 tuple, 包含电子与两个核自旋的耦合强度 [g_me1, g_me2]
    t_array : numpy.ndarray, 时间点数组
    rho0    : numpy.ndarray, 可选，初始的 8x8 密度矩阵。如果不提供，将使用默认初态。
    
    返回:
    rho_history : numpy.ndarray, 形状为 (len(t_array), 8, 8) 的复数数组
    expect_X    : numpy.ndarray, 电子自旋 X 方向的期望值随时间的变化
    expect_Y    : numpy.ndarray, 电子自旋 Y 方向的期望值随时间的变化
    expect_Z    : numpy.ndarray, 电子自旋 Z 方向的期望值随时间的变化
    """
    
    # 1. 定义基础泡利矩阵和单位阵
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
    H_zeeman_m = -(omega_m[0])/2 * Z_m1 - (omega_m[1])/2 * Z_m2
    
    H_int_1 = (g_me[0])/4 * (X_m1 @ X_e + Y_m1 @ Y_e + Z_m1 @ Z_e)
    H_int_2 = (g_me[1])/4 * (X_m2 @ X_e + Y_m2 @ Y_e + Z_m2 @ Z_e)
    
    H = H_zeeman_e + H_zeeman_m + H_int_1 + H_int_2
    
    # 4. 初始化密度矩阵
    if rho0 is None:
        rho0 = generate_default_initial_state()
        
    # 确保初态的维度正确
    assert rho0.shape == (8, 8), f"Initial state rho0 must be 8x8, got {rho0.shape}"
    
    # 5. 时间演化
    rho_history = np.zeros((len(t_array), 8, 8), dtype=complex)
    expect_X = np.zeros(len(t_array))
    expect_Y = np.zeros(len(t_array))
    expect_Z = np.zeros(len(t_array))
    
    for i, t in enumerate(t_array):
        # 演化算符 U = exp(-i * H * t)
        U = expm(-1j * H * t)
        
        # rho(t) = U * rho0 * U^\dagger
        rho_t = U @ rho0 @ U.conj().T
        
        rho_history[i] = rho_t
        expect_X[i] = np.trace(rho_t @ X_e).real
        expect_Y[i] = np.trace(rho_t @ Y_e).real
        expect_Z[i] = np.trace(rho_t @ Z_e).real
        
    return rho_history, expect_X, expect_Y, expect_Z

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # 简单测试逻辑是否通顺
    t_steps = np.linspace(0, 10, 5000)
    
    # 测试 1：使用默认初态
    rhos_default, _, _, exp_Z_default = simulate_central_spin_dynamics(
        omega_e=1000.0, omega_m=[2.0, 3.0], g_me=[1.5, 1.0], t_array=t_steps
    )
    
    # 测试 2：传入自定义初态 (全处于自旋向下 |111>)
    rho_down = np.zeros((8, 8), dtype=complex)
    rho_down[7, 7] = 1.0 
    rhos_custom, _, _, exp_Z_custom = simulate_central_spin_dynamics(
        omega_e=1000.0, omega_m=[2.0, 3.0], g_me=[1.5, 1.0], t_array=t_steps, rho0=rho_down
    )
    
    print(f"模块自测通过，输出形状: {rhos_default.shape}")
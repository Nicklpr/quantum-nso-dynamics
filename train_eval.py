import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np
import time
torch.set_default_dtype(torch.float64)
# ==========================================
# TODO 1: 导入你的模型和 Loss 函数
# ==========================================
from model2 import PhysicsInformedQuantumModel_Rho
from loss2 import QuantumPhysicsLoss
from data import simulate_central_spin_dynamics, generate_default_initial_state
from dataset import create_quantum_dataset

# 假设设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ==========================================
# TODO 2: 包装你的物理轨迹生成与切片函数
# ==========================================
def get_trajectory_data(omega_e, omega_m, g_me, t_array, window_size, rho0=None):
    """
    在这里调用你底层的物理求解器和数据切片代码。
    确保它返回的是 Tensor，且形状为：
    - X_rho: (Num_Windows, Window_Size, Rho_Dim)
    - X_params: (Num_Windows, Param_Dim)
    - Y_rho: (Num_Windows, Rho_Dim)
    """
    # 示例替换：
    rho0 = generate_default_initial_state()
    dataset = create_quantum_dataset(omega_e, omega_m, g_me, t_array, window_size, rho0)
    return dataset[0], dataset[1], dataset[3]
    
    raise NotImplementedError("请在这里填入你的轨迹生成代码！")

# ==========================================
# 核心模块：六象限正交测试集生成器
# ==========================================
def build_six_quadrant_dataloader(t_array, window_size):
    all_X_rho, all_X_params, all_Y_rho = [], [], []
    
    fixed_omega_e = 1000.0
    
    # 6 组极端正交测试用例
    test_cases = [
        {"name": "A (基准: 小振幅, 无差值)", "g_me": [2.0, 2.0], "omega_m": [3.0, 3.0]},
        {"name": "B (测g_me: 小振幅, 大差值)", "g_me": [2.5, 1.5], "omega_m": [3.0, 3.0]},
        {"name": "C (测g_me: 大振幅, 无差值)", "g_me": [4.0, 4.0], "omega_m": [3.0, 3.0]},
        {"name": "D (测g_me: 大振幅, 大差值)", "g_me": [4.5, 3.5], "omega_m": [3.0, 3.0]},
        {"name": "E (测Omega_m: 改变差值)",  "g_me": [2.0, 2.0], "omega_m": [3.5, 2.5]},
        {"name": "F (测Omega_m: 改变绝对值)", "g_me": [2.0, 2.0], "omega_m": [5.0, 5.0]},
    ]
    
    print("🧪 正在生成【六象限正交】测试集...")
    for case in test_cases:
        X_rho, X_params, Y_rho = get_trajectory_data(
            omega_e=fixed_omega_e,
            omega_m=case["omega_m"],
            g_me=case["g_me"],
            t_array=t_array,
            window_size=window_size
        )
        all_X_rho.append(X_rho)
        all_X_params.append(X_params)
        all_Y_rho.append(Y_rho)
        print(f"  ✅ 轨迹 {case['name']} 生成完毕, 样本数: {X_rho.shape[0]}")

    final_X_rho = torch.cat(all_X_rho, dim=0)
    final_X_params = torch.cat(all_X_params, dim=0)
    final_Y_rho = torch.cat(all_Y_rho, dim=0)
    
    test_dataset = TensorDataset(final_X_rho, final_X_params, final_Y_rho)
    
    # Batch Size 设大，确保不同轨迹的数据能在一个 Batch 内产生梯度碰撞
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=True)
    print(f"🚀 测试集组装完毕！总窗口数: {len(test_dataset)}")
    
    return test_loader, test_cases, len(all_X_rho[0]) # 返回单个轨迹的长度用于画图切分

import torch.nn.functional as F

class ComplexMSELoss(nn.Module):
    """
    专门针对量子力学/复数张量的 MSE 损失函数
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        # 核心魔法：torch.view_as_real 会把复数拆成实部和虚部
        # 例如: 形状为 (Batch, Time, Dim) 的 ComplexDouble
        # 会变成 (Batch, Time, Dim, 2) 的 FloatDouble
        pred_real = torch.view_as_real(pred)
        target_real = torch.view_as_real(target)
        
        # 现在它们都是纯实数了，可以安全地调用 PyTorch 原生的 Cuda MSE
        return F.mse_loss(pred_real, target_real)

# =====================================
# 在你的 run_sanity_check 函数中修改：
# =====================================

# ❌ 把原来的这句删掉
# criterion = nn.MSELoss() 

# ✅ 替换为这个


# ==========================================
# 训练与诊断可视化模块
# ==========================================
def run_sanity_check():
    # 模拟时间参数 (按你的实际情况修改)
    t_array = np.linspace(0, 1, 1000) 
    window_size = 20 
    
    # 1. 生成数据
    dataloader, test_cases, traj_len = build_six_quadrant_dataloader(t_array, window_size)
    
    # 2. 初始化模型和优化器
    model = PhysicsInformedQuantumModel_Rho().to(device)
    DT = 0.001
    criterion = ComplexMSELoss()

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    EPOCHS = 150
    print("\n🔥 开始过拟合压力测试...")
    start_time = time.time()
    
    # 3. 训练循环
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        for X_rho, X_params, Y_rho in dataloader:
            X_rho = X_rho.to(device)
            X_params = X_params.to(device)
            Y_rho = Y_rho.to(device)
            
            optimizer.zero_grad()
            preds = model(X_rho, X_params)
            loss = criterion(preds, Y_rho)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(dataloader)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.6e}")
            
    print(f"✅ 训练结束！耗时: {time.time() - start_time:.2f}秒")
    
    # 4. 可视化诊断
    print("📊 正在生成诊断对比图...")
    model.eval()
    
    # 为了画图，重新生成一个不打乱的 DataLoader
    eval_dataset = dataloader.dataset
    eval_loader = DataLoader(eval_dataset, batch_size=2048, shuffle=False)
    
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for X_rho, X_params, Y_rho in eval_loader:
            preds = model(X_rho.to(device), X_params.to(device))
            all_preds.append(preds.cpu())
            all_targets.append(Y_rho)
            
    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_targets = torch.cat(all_targets, dim=0).numpy()
    
    # 绘图逻辑 (2行3列的网格)
    # plt.figure(figsize=(18, 10))
    for i in range(6):
        plt.figure(figsize=(12, 6))
        start_idx = i * traj_len
        end_idx = (i + 1) * traj_len
        
        # 注意：这里 [..., 0] 代表取密度矩阵的第一个元素画图，
        # 如果你的网络输出是复数或展平的实数，请根据实际情况修改索引！
        target_curve = all_targets[start_idx:end_idx, 0] 
        pred_curve = all_preds[start_idx:end_idx, 0]
        
        plt.plot(target_curve, label='Ground Truth', color='red', alpha=0.5)
        plt.plot(pred_curve, label='Prediction', color='gray', linestyle='--', alpha=0.2)
        
        plt.title(test_cases[i]["name"], fontsize=12)
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.6)
        
    plt.show()
    # plt.savefig("six_quadrant_diagnosis.png", dpi=150)
    print("🎯 诊断图已保存为 'six_quadrant_diagnosis.png'！")

if __name__ == "__main__":
    # 运行测试
    run_sanity_check()
    pass
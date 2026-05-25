import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns

# 强制全局双精度，保住 1e-7 量级的微小震荡特征！
torch.set_default_dtype(torch.float64)

# ==========================================
# 导入我们之前写的核心组件
# ==========================================
from model_fno import HyperGated_FNO
from singleshotdataset import QuantumSystemDataset
from loss import QuantumPhysicsLoss_NSO

# ==========================================
# 新增：物理可视化专属仪表盘
# ==========================================
def plot_physics_dashboard(true_H, pred_H, true_rho_seq, pred_rho_seq, epoch):
    """
    量子物理模型专属综合评价看板
    输入数据需为 CPU 上的 numpy 数组
    """
    fig = plt.figure(figsize=(18, 5))
    
    # 模块 1：本征能级图
    ax1 = fig.add_subplot(1, 3, 1)
    true_eigvals = np.linalg.eigvalsh(true_H)
    pred_eigvals = np.linalg.eigvalsh(pred_H)
    
    x_idx = np.arange(len(true_eigvals))
    ax1.scatter(x_idx, true_eigvals, color='black', marker='_', s=300, linewidth=2, label='True Energy')
    ax1.scatter(x_idx, pred_eigvals, color='red', marker='x', s=100, label='Predicted Energy')
    ax1.set_title("Eigenenergy Spectrum", fontsize=14)
    ax1.set_xlabel("Energy Level Index")
    ax1.set_ylabel("Energy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 模块 2：哈密顿量误差热力图
    ax2 = fig.add_subplot(1, 3, 2)
    # 取绝对误差，展示网络在哪一部分（对角/非对角）没学好
    error_matrix = np.abs(true_H - pred_H)
    sns.heatmap(error_matrix, cmap='Reds', annot=False, cbar=True, ax=ax2, square=True)
    ax2.set_title(r"Absolute Error $|H_{true} - H_{pred}|$")
    ax2.set_xlabel("State Index j")
    ax2.set_ylabel("State Index i")
    
    # 模块 3：随时间演化的保真度曲线
    ax3 = fig.add_subplot(1, 3, 3)
    S = true_rho_seq.shape[0]
    fidelity_seq = []
    
    for t in range(S):
        rho_t = true_rho_seq[t]
        rho_p = pred_rho_seq[t]
        # 纯态近似下的保真度: Tr(rho_true * rho_pred)
        fid = np.real(np.trace(np.matmul(rho_t, rho_p)))
        fidelity_seq.append(fid)
        
    ax3.plot(np.arange(S), fidelity_seq, color='blue', linewidth=2)
    ax3.set_title("Evolution Fidelity over Time", fontsize=14)
    ax3.set_xlabel("Time Steps (Mixed sequence)")
    ax3.set_ylabel(r"Fidelity $F(t)$")
    ax3.set_ylim(0.0, 1.05)
    ax3.axhline(1.0, color='grey', linestyle='--')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"val_physics_dashboard_epoch_{epoch}.png", dpi=200)
    plt.close()

# ==========================================
# 训练主循环
# ==========================================
def train_quantum_model():
    # 1. 基础配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 训练平台: {device}")
    
    num_epochs = 100
    batch_size = 2048
    learning_rate = 1e-3
    
    # 2. 准备数据集 (MHz 量级) - 新增划分验证集逻辑
    print("📦 正在构建/加载量子数据集...")
    dataset = QuantumSystemDataset(num_samples=100000, seed=42)
    
    # 划分 95% 训练集, 5% 验证集
    train_size = int(0.95 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    print(f"✅ 数据集加载完成！训练集: {train_size}，验证集: {val_size}")
    
    # 3. 初始化模型、损失函数与优化器
    model = HyperGated_FNO(
        param_dim=5, 
        phys_hidden=128, 
        modes=16, 
        width=64
    ).to(device)
    
    loss_fn = QuantumPhysicsLoss_NSO(
        alpha_mse=1.0, 
        alpha_fid=1.0, 
        alpha_obs=1.0, 
        alpha_ham=0.0  
    ).to(device)
    
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)
    
    scale_factor = torch.tensor([2500.0, 25.0, 25.0, 15, 15], device=device)
    
    sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128, device=device)
    I2 = torch.eye(2, dtype=torch.complex128, device=device)
    Z_e = torch.kron(torch.kron(sz, I2), I2)
    Z_e_exp = Z_e.unsqueeze(0).unsqueeze(0) 

    # 4. 训练与验证循环
    print("\n🔥 开始训练...")
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        if epoch == 80: 
            print("\n🌟 触发微雕阶段：降低哈密顿量权重，放大轨迹观测权重！")
            loss_fn.alpha_ham = 1  
            loss_fn.alpha_obs = 0.0  
            for param_group in optimizer.param_groups:
                param_group['lr'] = param_group['lr'] * 0.1
        
        # ==================== 训练阶段 ====================
        model.train()
        train_epoch_loss = 0.0
        train_metrics = {"mse": 0.0, "fid": 0.0, "obs": 0.0, "ham": 0.0}
        
        for batch_idx, batch in enumerate(train_loader):
            params_mhz = batch['params'].to(device)
            E_true = batch['E_true'].to(device)      
            V_true = batch['V_true'].to(device)      
            rho_0 = batch['rho_0'].to(device)        
            
            B = params_mhz.size(0)
            
            t_short = torch.rand((B, 80), device=device, dtype=torch.float64) * 0.01
            t_long = torch.rand((B, 100), device=device, dtype=torch.float64) * 1.0
            t_seq = torch.cat([t_short, t_long], dim=1) 
            
            # GPU 实时生成绝对精确的物理 Target
            with torch.no_grad():
                E_exp = E_true.unsqueeze(1) 
                t_exp = t_seq.unsqueeze(-1) 
                phases_true = torch.exp(-1j * E_exp * t_exp)
                D_t_true = torch.diag_embed(phases_true)
                V_exp = V_true.unsqueeze(1)
                U_true_seq = V_exp @ D_t_true @ V_exp.conj().transpose(-1, -2)
                rho0_exp = rho_0.unsqueeze(1)
                target_rho_seq = U_true_seq @ rho0_exp @ U_true_seq.conj().transpose(-1, -2)
                
                target_exp_Z_seq = torch.diagonal(
                    torch.matmul(target_rho_seq, Z_e_exp), dim1=-2, dim2=-1
                ).sum(dim=-1).real
            
            params_normalized = params_mhz / scale_factor
            
            # 前向与反向传播
            H_net, rho_pred_seq = model(params_normalized, t_seq, rho_0)
            
            loss, metrics = loss_fn(
                H_net=H_net,
                rho_pred_seq=rho_pred_seq, 
                params=params_mhz, 
                target_rho_seq=target_rho_seq, 
                target_exp_Z_seq=target_exp_Z_seq
            )
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_epoch_loss += loss.item()
            for k in train_metrics.keys():
                train_metrics[k] += metrics[k]
                
        scheduler.step()
        
        # ==================== 验证阶段 ====================
        model.eval()
        val_epoch_loss = 0.0
        val_metrics = {"mse": 0.0, "fid": 0.0, "obs": 0.0, "ham": 0.0}
        sample_for_plot = None
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                params_mhz = batch['params'].to(device)
                E_true = batch['E_true'].to(device)      
                V_true = batch['V_true'].to(device)      
                rho_0 = batch['rho_0'].to(device)        
                B = params_mhz.size(0)
                
                # 验证集同样生成时间序列测试泛化
                t_short = torch.rand((B, 80), device=device, dtype=torch.float64) * 0.01
                t_long = torch.rand((B, 100), device=device, dtype=torch.float64) * 1.0
                t_seq = torch.cat([t_short, t_long], dim=1) 
                
                E_exp = E_true.unsqueeze(1) 
                t_exp = t_seq.unsqueeze(-1) 
                phases_true = torch.exp(-1j * E_exp * t_exp)
                D_t_true = torch.diag_embed(phases_true)
                V_exp = V_true.unsqueeze(1)
                U_true_seq = V_exp @ D_t_true @ V_exp.conj().transpose(-1, -2)
                rho0_exp = rho_0.unsqueeze(1)
                target_rho_seq = U_true_seq @ rho0_exp @ U_true_seq.conj().transpose(-1, -2)
                
                target_exp_Z_seq = torch.diagonal(
                    torch.matmul(target_rho_seq, Z_e_exp), dim1=-2, dim2=-1
                ).sum(dim=-1).real
                
                params_normalized = params_mhz / scale_factor
                H_net, rho_pred_seq = model(params_normalized, t_seq, rho_0)
                
                loss, metrics = loss_fn(
                    H_net=H_net, rho_pred_seq=rho_pred_seq, params=params_mhz, 
                    target_rho_seq=target_rho_seq, target_exp_Z_seq=target_exp_Z_seq
                )
                
                val_epoch_loss += loss.item()
                for k in val_metrics.keys():
                    val_metrics[k] += metrics[k]
                    
                # 抓取第一个 batch 的第一个样本用于可视化
# 抓取第一个 batch 的第一个样本用于可视化
                if batch_idx == 0 and (epoch + 1) % 10 == 0:
                    # 通过 E_true 和 V_true 逆向还原出真实的 H
                    # 添加 .to(V_true.dtype) 强制把实数能级转为复数类型
                    true_E_single_diag = torch.diag(E_true[0]).to(V_true.dtype) 
                    true_H_single = V_true[0] @ true_E_single_diag @ V_true[0].conj().transpose(-1, -2)
                    
                    sample_for_plot = {
                        'true_H': true_H_single.cpu().numpy(),
                        'pred_H': H_net[0].cpu().numpy(),
                        'true_rho': target_rho_seq[0].cpu().numpy(),
                        'pred_rho': rho_pred_seq[0].cpu().numpy()
                    }

        # ==================== 统计与打印 ====================
        avg_train_loss = train_epoch_loss / len(train_loader)
        avg_val_loss = val_epoch_loss / len(val_loader)
        avg_val_ham = val_metrics['ham'] / len(val_loader)
        avg_val_fid = val_metrics['fid'] / len(val_loader)
        
        elapsed_time = time.time() - start_time
        
        print(f"Epoch [{epoch+1:03d}/{num_epochs:03d}] Time: {elapsed_time:.1f}s | "
              f"Train Loss: {avg_train_loss:.4e} | Val Loss: {avg_val_loss:.4e} | "
              f"Val_Ham: {avg_val_ham:.4e} | Val_Fid: {avg_val_fid:.4e}")
              
        # 触发物理仪表盘绘制
        if sample_for_plot is not None:
            plot_physics_dashboard(
                sample_for_plot['true_H'], 
                sample_for_plot['pred_H'], 
                sample_for_plot['true_rho'], 
                sample_for_plot['pred_rho'], 
                epoch + 1
            )
        
        # 保存模型
        if (epoch + 1) % 20 == 0:
            torch.save(model.state_dict(), f"nso_quantum_epoch_Honly_Pmaskeval_{epoch+1}.pth")

if __name__ == "__main__":
    train_quantum_model()
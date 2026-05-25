import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import time

# 强制全局双精度，保住 1e-7 量级的微小震荡特征！
torch.set_default_dtype(torch.float64)

# ==========================================
# 导入我们之前写的核心组件
# ==========================================
from model import QuantumNeuralSpectralOperator
from singleshotdataset import QuantumSystemDataset
from loss import QuantumPhysicsLoss_NSO

def train_quantum_model():
    # 1. 基础配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 训练平台: {device}")
    
    num_epochs = 100
    batch_size = 2048
    learning_rate = 1e-3
    
    # 2. 准备数据集 (MHz 量级)
    print("📦 正在构建/加载量子数据集...")
    dataset = QuantumSystemDataset(num_samples=1000000, seed=42)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    print(f"✅ 数据集加载完成，共 {len(dataset)} 个样本，分为 {len(dataloader)} 个 Batch。")
    
    # 3. 初始化模型、损失函数与优化器
    model = QuantumNeuralSpectralOperator(
        param_dim=5, 
        state_size=8, 
        d_model=256, 
        nhead=4, 
        num_layers=3
    ).to(device)
    
    loss_fn = QuantumPhysicsLoss_NSO(
        alpha_mse=0.0, 
        alpha_fid=0.0, 
        alpha_obs=0.0, 
        alpha_ham=1.0  
    ).to(device)
    
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)
    
    # 物理量级归一化因子
    scale_factor = torch.tensor([2500.0, 25.0, 25.0, 15, 15], device=device)
    
    # 预计算用于算 Z 期望的算符
    sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128, device=device)
    I2 = torch.eye(2, dtype=torch.complex128, device=device)
    Z_e = torch.kron(torch.kron(sz, I2), I2)
    Z_e_exp = Z_e.unsqueeze(0).unsqueeze(0) 

    # 4. 训练循环
    print("\n🔥 开始训练...")
    start_time = time.time()
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        metrics_sum = {"mse": 0.0, "fid": 0.0, "obs": 0.0, "ham": 0.0}
        # 在 train.py 的 epoch 循环开始处加入：
        if epoch == 80: # 比如在第 20 个 epoch 之后
            print("\n🌟 触发微雕阶段：降低哈密顿量权重，放大轨迹观测权重！")
            loss_fn.alpha_ham = 1  # 放开对哈密顿量的死磕
            loss_fn.alpha_obs = 0.0  # 逼迫网络去消除 Z 方向那 0.003 的底噪
            
            # 可选：手动将学习率降低 10 倍，防止微调时步子太大
            for param_group in optimizer.param_groups:
                param_group['lr'] = param_group['lr'] * 0.1
        
        for batch_idx, batch in enumerate(dataloader):
            params_mhz = batch['params'].to(device)
            E_true = batch['E_true'].to(device)      
            V_true = batch['V_true'].to(device)      
            rho_0 = batch['rho_0'].to(device)        
            
            B = params_mhz.size(0)
            
            # 双尺度稀疏时间采样 (us)
            t_short = torch.rand((B, 1000), device=device, dtype=torch.float64) * 0.01
            t_long = torch.rand((B, 200), device=device, dtype=torch.float64) * 1.0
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
            
            # 输入归一化保护超网络门控
            params_normalized = params_mhz / scale_factor
            
            # 网络前向传播
            H_net, rho_pred_seq = model(params_normalized, t_seq, rho_0)
            
            # 计算 Loss
            loss, metrics = loss_fn(
                # E_pred=E_pred, 
                # V_pred=V_pred, 
                H_net = H_net,
                rho_pred_seq=rho_pred_seq, 
                params=params_mhz, 
                target_rho_seq=target_rho_seq, 
                target_exp_Z_seq=target_exp_Z_seq
            )
            
            # 反向传播与优化
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # 累加指标
            epoch_loss += loss.item()
            for k in metrics_sum.keys():
                metrics_sum[k] += metrics[k]
                
            # --- [可选] 如果你想看 Batch 级别的进度，取消下面两行的注释 ---
            # if (batch_idx + 1) % 20 == 0:
            #     print(f"   [Batch {batch_idx+1}/{len(dataloader)}] Loss: {loss.item():.4e}")
            
        # 学习率衰减
        scheduler.step()
        
        # 打印干净的 Epoch 总结
        num_batches = len(dataloader)
        avg_loss = epoch_loss / num_batches
        avg_ham = metrics_sum['ham'] / num_batches
        avg_obs = metrics_sum['obs'] / num_batches
        avg_mse = metrics_sum['mse'] / num_batches
        avg_fid = metrics_sum['fid'] / num_batches
        
        elapsed_time = time.time() - start_time
        
        print(f"Epoch [{epoch+1:03d}/{num_epochs:03d}] | "
              f"Time: {elapsed_time:.1f}s | "
              f"Total: {avg_loss:.4e} | "
              f"Ham: {avg_ham:.4e} | "
              f"Obs_Z: {avg_obs:.4e} | "
              f"MSE: {avg_mse:.4e} | "
              f"Fid: {avg_fid:.4e}")
        
        # 保存模型
        if (epoch + 1) % 20 == 0:
            torch.save(model.state_dict(), f"nso_quantum_epoch_Honly_Pmaskloss_{epoch+1}.pth")

if __name__ == "__main__":
    train_quantum_model()
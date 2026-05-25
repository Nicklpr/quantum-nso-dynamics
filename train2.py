import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
# 导入我们之前写好的模块 (请确保这些文件名和类名与你本地一致)
# 假设你的数据集类叫 QuantumDataset，保存在 dataset.py 中
from dataset import generate_multi_trajectory_dataset, DynamicDilatedDataset# 导入新函数
from model2 import PhysicsInformedQuantumModel_Rho
from loss2 import QuantumPhysicsLoss
import matplotlib.pyplot as plt
import numpy as np
from data import simulate_central_spin_dynamics, generate_default_initial_state

torch.set_default_dtype(torch.float64)

def train():
    # ==========================================
    # 1. 超参数与环境配置
    # ==========================================
    EPOCHS=100
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-5
    DT = 0.001  # 数据集中相邻两个时间步的时间差
    
    # 自动选择计算设备
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"🚀 正在使用计算设备: {device}")

# 2. 数据加载 (多轨迹混合)
    # ==========================================
    print("准备生成并加载多轨迹混合数据...")
    
    # 设定全局的时间网格 (假设 500 个点)
    t_steps = np.linspace(0, 1, 1000)
    DT = t_steps[1] - t_steps[0] # 计算出准确的 dt 喂给 Loss 函数
    
    # 生成 20 条不同参数的轨迹，每条轨迹切分窗口，组合成一个超级训练集
    train_dataset = generate_multi_trajectory_dataset(
        num_trajectories=30,  # 你可以根据内存大小调大这个值 (比如 50 或 100)
        phase=1,              # 指定参数范围
        t_array=t_steps, 
        window_size=100,      # 滑动窗口长度
        )
    
    # 实例化你的 Dataset 时
    dataset = DynamicDilatedDataset(
        num_samples=2048,
        dt=0.001,
        t_max=2.0,                # 瞬移范围，覆盖至少 2 个低频周期
        total_lookback=1000,      # 物理跨度 1 微秒
        num_dilated_points=100,    # 你的睿智之选：50个点画出低频包络
        num_recent_points=10       # 5个点锁定高频瞬间
    )


    # # DataLoader 会自动将这 20 条轨迹的所有切片打乱 (shuffle=True)
    # # 这意味着同一个 Batch 里可能同时存在强耦合和弱耦合的片段，极其锻炼模型泛化能力
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    # ==========================================
    # 3. 初始化模型与优化器
    # ==========================================
    model = PhysicsInformedQuantumModel_Rho(state_size=8, param_dim=5, latent_dim=32, d_model=128, num_heads=4)
    model = model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    

    # ==========================================
    # 4. 训练大循环
    # ==========================================
    print("开始训练...含参数norm版")
    curr_phase =0
    # dataloader = None
    for epoch in range(EPOCHS):
        model.train()
        torch.cuda.empty_cache()
        epoch_loss = 0.0
        epoch_details = {"mse": 0, "fid": 0, "trace": 0, "pinn": 0, "energy": 0, "purity": 0, "obs": 0, "fft": 0}
        
        # 【修改 1】：设置严格的物理约束预热期 (前 5 个 Epoch 绝对不能有任何物理干预)
        warmup_epochs = 20
        
        curr_alpha_pinn = 0.0 if epoch < warmup_epochs else min(0, (epoch - warmup_epochs)/50)
        curr_alpha_energy = 0.0 if epoch < warmup_epochs else 0  # 确保开局能量权重也是 0！
        ratio = (epoch - warmup_epochs) / (EPOCHS - warmup_epochs) if epoch >= warmup_epochs else 0 
        curr_alpha_obs = 1e4 * ratio # 观测量约束也要等预热期过后才开启

        # if epoch == 0:
        #     print("高频阶段1")
        #     curr_phase = 1
        #     dataset = generate_multi_trajectory_dataset(
        #         num_trajectories=30,  # 你可以根据内存大小调大这个值 (比如 50 或 100)
        #         phase=curr_phase,              # 指定参数范围
        #         t_array=t_steps, 
        #         window_size=100,      # 滑动窗口长度
        #         )
        # if epoch == 20:
        #     print("高频阶段2")
        #     curr_phase = 2
        #     dataset = generate_multi_trajectory_dataset(
        #         num_trajectories=30,  # 你可以根据内存大小调大这个值 (比如 50 或 100)
        #         phase=curr_phase,              # 指定参数范围
        #         t_array=t_steps, 
        #         window_size=100,      # 滑动窗口长度
        #         )
            
        # if epoch == 50:
        #     print("高频阶段3")
        #     curr_phase = 3
        #     dataset = generate_multi_trajectory_dataset(
        #         num_trajectories=30,  # 你可以根据内存大小调大这个值 (比如 50 或 100)
        #         phase=curr_phase,              # 指定参数范围
        #         t_array=t_steps, 
        #         window_size=100,      # 滑动窗口长度
        #         )
            
        # dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

        for batch_idx, batch_data in enumerate(train_loader):
            # 1. 获取数据

            # 假设解包出来的 target_rho 已经是 (B, 8, 8) 形状了
            history_rhos, history_params, rho_initial, target_rho, target_exp_Z = [d.to(device) for d in batch_data]
            # history_rhos = history_rhos.to(device, dtype=torch.complex128)
            # target_rho = target_rho.to(device, dtype=torch.complex128)
            # target_rho = target_rho.to(device, dtype=torch.float64)
            # 【重要防御】：打印一次确认形状，防止广播灾难
            if batch_idx == 0 and epoch == 0:
                print(f"【维度检查】pred_rho: {model(history_rhos, history_params).shape}, target_rho: {target_rho.shape}")
            
            target_params = history_params[:, -1, :]
            pred_rho = model(history_rhos, history_params)
            # scale = 1e-5
            # pred_rho = rho_initial + pred_rho * scale
            rho_last_step = history_rhos[:, -1, :, :]

            # torch.set_printoptions(precision=6, sci_mode=False) # 关掉科学计数法，看真实小数


            loss_fn = QuantumPhysicsLoss(
                dt=DT, 
                alpha_mse=1.0, 
                alpha_fid=1.0, 
                alpha_trace=1.0,
                alpha_pinn=curr_alpha_pinn,    # 前 5 个 epoch 为 0
                alpha_energy=curr_alpha_energy,# 前 5 个 epoch 也必须为 0！
                alpha_purity=1.0,      
                alpha_obs=curr_alpha_obs,    # 【修改 2】架构已保证纯态，直接设 0
                alpha_fft=1
            )            
            
            total_loss, details = loss_fn.forward(
                rho_pred=pred_rho, 
                rho_true=target_rho, 
                rho_last_step=rho_last_step, 
                rho_initial=rho_initial, 
                params=target_params,
                target_exp_Z=target_exp_Z,
            )
            
            # ---> 请确保你的代码里有这三行关键的优化器操作！ <---
            # optimizer.zero_grad()
            # total_loss.backward()
            # optimizer.step()
            
            # --- 反向传播与优化 ---
            optimizer.zero_grad()
            total_loss.backward()
            
            # 梯度裁剪 (防止复数运算早期的极端梯度爆炸)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # --- 记录数据 ---
            epoch_loss += total_loss.item()
            for k in epoch_details.keys():
                epoch_details[k] += details[k]
                
        # 计算整个 Epoch 的平均 Loss
        num_batches = len(train_loader)
        avg_loss = epoch_loss / num_batches
        for k in epoch_details.keys():
            epoch_details[k] /= num_batches
            
        # ==========================================
        # 5. 打印训练日志
        # ==========================================
        if (epoch + 1) % 1 == 0:
            print(f"Epoch [{epoch+1:03d}/{EPOCHS}] - Total Loss: {avg_loss:.6f} | "
                  f"MSE: {epoch_details['mse']:.6f} | "
                  f"Fid: {epoch_details['fid']:.6f} | "

                  f"Energy: {epoch_details['energy']:.6f} | "

                  f" | Observable: {epoch_details['obs']:.6f}"

                  )
            
            # ==========================================
    # 6. 训练后可视化：随机参数下的 Zero-Shot 预测
    # ==========================================
    torch.save(model.state_dict(), "quantum_hyla_model.pth")
    print("🎉 训练完成，模型已保存至 quantum_hyla_model.pth")

    print("\n📊 正在进行可视化验证: 随机采样全新参数生成对比图...")
    model.eval() # 切换到评估模式
    
    # 6.1 随机采样一组【模型没见过的】哈密顿量参数
    test_omega_e = np.random.uniform(200, 2000) # 适当缩放，防止数值过大导致预测不稳定
    test_omega_m = [np.random.uniform(1.0, 5.0), np.random.uniform(5.0, 10.0)]
    test_g_me = [np.random.uniform(5.0, 10.0), np.random.uniform(1.0, 5.0)]
    
    print(f"测试参数: omega_e={test_omega_e:.1f}, omega_m={test_omega_m[0]:.2f},{test_omega_m[1]:.2f}, g_me={test_g_me[0]:.2f},{test_g_me[1]:.2f}")
    
    # 6.2 调用底层物理公式，生成一条真实的测试轨迹
    # 注意这里时间步数要和训练时保持一致
    t_test = np.linspace(0, 1, 1000)
    rho0 = generate_default_initial_state()
    true_rhos, _, _, true_exp_Z = simulate_central_spin_dynamics(
        test_omega_e, test_omega_m, test_g_me, t_test, rho0
    )

    
    # 6.3 准备模型的输入切片 (滑动窗口)
    window_size = 100
    num_samples = len(true_rhos) - window_size

    # 1. 初始时刻：只给模型提供前 100 步的【真实数据】
    current_window = torch.tensor(true_rhos[:window_size], dtype=torch.complex128).unsqueeze(0).to(device) # Shape: [1, 100, 8, 8]

    # 2. 准备物理参数
    params_array = np.array([test_omega_e, test_omega_m[0], test_omega_m[1], test_g_me[0], test_g_me[1]])
    # 注意：参数序列长度应与 window_size 对齐
    current_params = torch.tensor(params_array, dtype=torch.float64).view(1, 1, 5).repeat(1, window_size, 1).to(device)

    all_pred_rhos = []

    model.eval()
    with torch.no_grad():
        print("开始真正的自回归推演，请耐心等待...")
        for i in range(num_samples):
            # 让模型基于当前的窗口预测下一步
            next_rho = model(current_window, current_params) # Shape: [1, 8, 8]
            
            # 保存预测结果
            all_pred_rhos.append(next_rho.cpu())
            
            # 🌟 核心动作：自己吃自己！
            # 把预测出的 next_rho 变成 [1, 1, 8, 8] 的形状
            next_rho_expanded = next_rho.unsqueeze(1) 
            
            # 把窗口最老的一帧踢掉 ([:, 1:, ...])，把刚预测出来的最新一帧拼接到末尾
            current_window = torch.cat([current_window[:, 1:, :, :], next_rho_expanded], dim=1)

    # 将预测列表拼接成张量
    pred_rhos = torch.cat(all_pred_rhos, dim=0) # Shape: (900, 8, 8)
    
    # 6.5 计算预测的 Z 方向期望值: Tr(rho_pred * Z_e)
    # 首先构建 Z_e 算符 (sigma_z x I2 x I2)
    sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    Z_e = np.kron(sigma_z, np.kron(I2, I2))
    
    # 🚨 关键修复点：千万不要加 .to(device)！！！让它乖乖待在 CPU 上！
    Z_e_tensor = torch.tensor(Z_e, dtype=torch.complex128) 
    
    # 现在 pred_rhos 和 Z_e_tensor 都在 CPU 上，矩阵乘法畅通无阻
    pred_exp_Z = torch.diagonal(torch.matmul(pred_rhos, Z_e_tensor), dim1=-2, dim2=-1).sum(dim=-1).real
    
    # 顺利转为 numpy 数组准备画图
    pred_exp_Z = pred_exp_Z.numpy()
    
    # 6.6 画图对比
    # 时间轴对齐: 因为模型是根据前 window_size 步预测下一步，所以预测值从 t[window_size] 开始
# 6.6 画图对比 (高频震荡 MATLAB 级复刻版)
    t_aligned = t_test[window_size:]
    true_Z_aligned = true_exp_Z[window_size:]
    
    # 🚨 关键技巧：强行放大 10^5 倍！让 Y 轴变成好看的 O(1) 级别整数/小数
    SCALE_FACTOR = 1
    true_Z_scaled = true_Z_aligned * SCALE_FACTOR
    pred_Z_scaled = pred_exp_Z * SCALE_FACTOR
    # ==========================================
    # 🕵️ 硬核检查：直接透视物理底层 (不搞任何缩放)
    # ==========================================
    import seaborn as sns # 如果没有安装，请 pip install seaborn
    
    # 选取一个中间的时间步来“解剖” (例如预测序列的第 100 步)
    inspect_idx = 500 
    
    # 注意时间轴对齐：模型预测的第 inspect_idx 步，对应真实数据的 inspect_idx + window_size 步
    rho_true_single = true_rhos[inspect_idx + window_size] 
    rho_pred_single = pred_rhos[inspect_idx] # 这个必须是你之前代码里转成 numpy 的结果
    if torch.is_tensor(rho_true_single):
        rho_true_single = rho_true_single.detach().cpu().numpy()
    if torch.is_tensor(rho_pred_single):
        rho_pred_single = rho_pred_single.detach().cpu().numpy()
    
    print(f"\n" + "="*50)
    print(f"🔬 正在硬核透视第 {inspect_idx} 步的密度矩阵")
    print("="*50)
    
    # 1. 检查物理最基本底线：对角线元素 (概率分布)
    true_diag = np.diag(rho_true_single).real
    pred_diag = np.diag(rho_pred_single).real
    
    print("\n[对角线元素 (概率) - 理论上总和必须为 1]")
    print(f"真实值 : {np.round(true_diag, 6)}")
    print(f"预测值 : {np.round(pred_diag, 6)}")
    print(f"绝对误差: {np.round(np.abs(true_diag - pred_diag), 6)}")
    print(f"真实迹(Trace): {np.sum(true_diag):.6f} | 预测迹(Trace): {np.sum(pred_diag):.6f}")

    # 2. 检查量子相干性：非对角线元素的模长 (由于是复数，看绝对值最直观)
    # 把对角线清零，只看非对角线
    true_off_diag_abs = np.abs(rho_true_single - np.diag(np.diag(rho_true_single)))
    pred_off_diag_abs = np.abs(rho_pred_single - np.diag(np.diag(rho_pred_single)))
    
    print("\n[非对角线最大模长 (量子相干性)]")
    print(f"真实最大相干: {np.max(true_off_diag_abs):.6f}")
    print(f"预测最大相干: {np.max(pred_off_diag_abs):.6f}")
    
    # ==========================================
    # 3. 矩阵热力图：一图胜千言
    # ==========================================
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 取绝对值(模长)来画图，这样不管实部虚部都能看到能量分布
    vmax = max(np.max(np.abs(rho_true_single)), np.max(np.abs(rho_pred_single)))
    
    sns.heatmap(np.abs(rho_true_single), ax=axes[0], cmap="YlGnBu", annot=True, fmt=".6f", vmin=0, vmax=vmax)
    axes[0].set_title("True Density Matrix (Magnitude)", fontsize=14)
    
    sns.heatmap(np.abs(rho_pred_single), ax=axes[1], cmap="YlGnBu", annot=True, fmt=".6f", vmin=0, vmax=vmax)
    axes[1].set_title("Predicted Density Matrix (Magnitude)", fontsize=14)
    
    sns.heatmap(np.abs(rho_pred_single - rho_true_single), ax=axes[2], cmap="Reds", annot=True, fmt=".6f")
    axes[2].set_title("Absolute Error Matrix", fontsize=14)
    
    plt.tight_layout()
    plt.show()
    
    # 🚨 关键技巧：拉长画布，并且设置高 DPI (300)，防止高频信号像素粘连
    plt.figure(figsize=(12, 6)) 
    
    # 使用极细的线宽 (linewidth=0.5) 和半透明度 (alpha)，完美呈现高频包络
    plt.plot(t_aligned, true_Z_scaled, label="True Ground-Truth", 
             color='limegreen', linestyle='-', linewidth=0.5, alpha=0.9) # 完美复刻 MATLAB 绿
    plt.figure(figsize=(12, 6)) # 拉长画布，并且设置高 DPI (300)，防止高频信号像素粘连
             
    plt.plot(t_aligned, pred_Z_scaled, label="Model Prediction", 
             color='red', linestyle='--', linewidth=0.5, alpha=0.8)
    
    plt.title(f"Physics-Informed HYLA Prediction\n$\\omega_e$={test_omega_e:.1f}, $g_{{me}}$=[{test_g_me[0]:.2f}, {test_g_me[1]:.2f}]", fontsize=14)
    plt.xlabel(r"Time ($\mu s$)", fontsize=12) # 加上物理单位
    # 坐标轴标签说明放大了多少倍
    plt.ylabel(r"Expectation Value $\langle Z_e \rangle$ ($\times 10^{-5}$)", fontsize=12) 
    
    plt.legend(fontsize=12, loc="upper right")
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.show()
    

    # ==========================================
    # 🚨 核心修复：动态切片，确保 X 轴和 Y 轴长度完美对齐！
    # 不管你的预测值是 900 还是 950，自动取时间轴的最后对应部分
    # ==========================================
    def safe_to_numpy(data):
        # 如果是 PyTorch Tensor，就脱离计算图 -> 转移到 CPU -> 转成 Numpy -> 压平为 1 维
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().numpy().flatten()
        # 如果已经是 list 或 numpy array，直接格式化
        return np.array(data).flatten()

    # 1. 统一转换格式
    pred_np = safe_to_numpy(pred_exp_Z)
    target_np = safe_to_numpy(true_exp_Z)
    t_np = safe_to_numpy(t_test)

    # 2. 动态切片，确保 X 轴和 Y 轴长度完美对齐
    plot_len = len(pred_np)
    t_plot = t_np[-plot_len:]           # 时间轴切片
    target_plot = target_np[-plot_len:] # 真实标签切片

    # ==========================================
    # 开始绘制双 Y 轴图像
    # ==========================================
    fig, ax1 = plt.subplots(figsize=(10, 4))

    # --- 左边的 Y 轴：画红线（模型预测） ---
    color1 = 'tab:red'
    ax1.set_xlabel('Time ($\mu s$)')
    ax1.set_ylabel('Model Prediction', color=color1)
    # 💡 注意这里用的是 pred_np
    ax1.plot(t_plot, pred_np, color=color1, linestyle='--', linewidth=0.8, label="Model Prediction")
    ax1.tick_params(axis='y', labelcolor=color1)

    # --- 核心魔法：克隆一个共享 X 轴的右边 Y 轴 ---
    ax2 = ax1.twinx()  

    # --- 右边的 Y 轴：画绿线（真实标签） ---
    color2 = 'tab:green'
    ax2.set_ylabel('True Ground-Truth ($10^{-6}$ 量级)', color=color2)
    # 💡 注意这里用的是 target_plot
    ax2.plot(t_plot, target_plot, color=color2, linewidth=1, label="True Ground-Truth")
    ax2.tick_params(axis='y', labelcolor=color2)

    plt.title("Physics-Informed HYLA Prediction (Dual Y-Axis)")
    fig.tight_layout()  # 防止标签被边缘切掉
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.show()
    # 保存训练好的模型权重


if __name__ == "__main__":
    train()
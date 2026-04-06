import torch
import torch.nn as nn
from quairkit import Circuit
from quairkit.database import *
from quairkit.loss.measure import Measure
import os
import quairkit
import csv
import numpy as np
import matplotlib.pyplot as plt
import time

start_time = time.time()

# ——————————————————————————————————————————————
# configuration
quairkit.set_dtype("complex128")
quairkit.set_device('cuda')
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 设置PyTorch默认dtype为float64以匹配quairkit
torch.set_default_dtype(torch.float64)

num_ancilla = 0
num_qubits = 1 + num_ancilla

seeds = [i for i in range(20)]  # 多个 seed
a_values = [0.0]  # 不考虑噪音

# t的取值范围
T_MIN = 0.0
T_MAX = np.pi

# 训练集配置
N_TRAIN = 500  # 固定训练集大小
BATCH_SIZE = 32  # 每次采样的batch大小

print(f"Configuration: num_ancilla={num_ancilla}, num_qubits={num_qubits}")
print(f"t range: [{T_MIN}, {T_MAX}]")
print(f"Training set size: {N_TRAIN}, Batch size: {BATCH_SIZE}")
print(f"Using seeds: {seeds}")


# ——————————————————————————————————————————————
# 定义经典神经网络：输入(p0, p1)，输出预测的t'
class ClassicalNN(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, x):
        return self.network(x)


# ——————————————————————————————————————————————
def run_once(seed, a, n_layers):
    """
    n_layers: 调用 U 的次数 (1 到 6)
    结构: [V0 + noise + U] + [V1 + noise + U] + ... + [V_{n_layers-1} + noise + U] + V_{n_layers}
    总共需要 n_layers+1 个 V 电路
    """
    quairkit.set_seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 动态创建 n_layers+1 个可训练电路
    V_circuits = []
    for i in range(n_layers + 1):
        V = Circuit(num_qubits)
        V.universal_qudits(list(range(num_qubits)))
        V_circuits.append(V)

    # 哈密顿量的参数
    hamiltonian_param = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    
    # 创建经典神经网络（使用double精度）
    classical_nn = ClassicalNN(hidden_dim=64).double()

    # 收集所有参数
    quantum_params = [hamiltonian_param]
    for V in V_circuits:
        quantum_params.extend(list(V.parameters()))
    
    # 使用不同的学习率
    optimizer = torch.optim.Adam([
        {'params': quantum_params, 'lr': 0.05},
        {'params': classical_nn.parameters(), 'lr': 0.01}
    ])
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.9, patience=50
    )

    def get_probs(p_tensor, t):
        """
        给定哈密顿量参数p_tensor和时间t，返回测量概率 (p0, p1)
        p_tensor: 哈密顿量的系数
        t: 演化时间
        返回: 概率向量 [p0, p1]，其中p0是测量到|0⟩的概率，p1是测量到|1⟩的概率
        """
        H = p_tensor * x() / 2
        U = torch.matrix_exp(-1j * H * t)
        cir = Circuit(num_qubits)

        # n_layers 个中间层: [V_i + noise + U]
        for i in range(n_layers):
            cir.extend(V_circuits[i])
            cir.amplitude_damping(gamma=a, qubits_idx=[0])
            cir.oracle(U, [0])

        # 最后一层: 测量前的可变测量基
        cir.extend(V_circuits[n_layers])

        state = cir()
        meas = Measure("z" * num_qubits)
        probs = meas(state, qubits_idx=list(range(num_qubits))).view(-1)
        
        # clamp -> normalize
        probs = torch.clamp(probs, min=1e-7)
        probs = probs / probs.sum()
        

        return probs  # [p0, p1]

    def compute_batch_loss(p_tensor, t_batch):
        """
        对一批t值计算loss
        t_batch: numpy array of t values
        返回: 平均loss
        """
        probs_list = []
        t_list = []
        
        for t in t_batch:
            probs = get_probs(p_tensor, t)
            if probs.dtype != torch.float64:
                probs = probs.double()
            probs_list.append(probs)
            t_list.append(t)
        
        # 堆叠成batch: (batch_size, 2)
        probs_batch = torch.stack(probs_list, dim=0)
        
        # 创建 n_layers 特征并拼接: (batch_size, 1)
        # 归一化 n_layers 到 [0, 1] 区间（假设 n_layers 范围是 1-6）
        n_layers_normalized = n_layers / 6.0
        n_layers_tensor = torch.full((probs_batch.shape[0], 1), n_layers_normalized, 
                                    dtype=torch.float64, device=probs_batch.device)
        
        # 拼接成 (batch_size, 3)
        input_batch = torch.cat([probs_batch, n_layers_tensor], dim=1)
        
        # 真实的t值: (batch_size, 1)
        t_true = torch.tensor(t_list, dtype=torch.float64).unsqueeze(1)
        
        if input_batch.device != t_true.device:
            t_true = t_true.to(input_batch.device)
        
        # 经典神经网络预测t'
        t_pred = classical_nn(input_batch)  # (batch_size, 1)
        
        # MSE Loss
        loss = torch.mean((t_pred - t_true) ** 2)
        
        return loss

    # ——————————————————————————————————————————————
    # 生成固定的训练集
    train_t_values = np.random.uniform(T_MIN, T_MAX, size=N_TRAIN)
    
    # 训练循环
    best_loss = float('inf')
    n_epochs = 2000
    
    # 用于记录训练曲线
    train_losses = []
    
    for epoch in range(1, n_epochs + 1):
        optimizer.zero_grad()
        classical_nn.train()
        
        # 从固定训练集中随机抽取一个batch
        batch_indices = np.random.choice(N_TRAIN, size=BATCH_SIZE, replace=False)
        t_samples = train_t_values[batch_indices]
        
        loss = compute_batch_loss(hamiltonian_param, t_samples)
        
        loss.backward()
        optimizer.step()
        scheduler.step(loss)
        
        train_losses.append(loss.item())

        if loss.item() < best_loss:
            best_loss = loss.item()

        lr = optimizer.param_groups[0]["lr"]
        if epoch % 200 == 0 or epoch <= 5:
            print(f"[ancilla={num_ancilla}, n={n_layers}, seed={seed}] "
                  f"Epoch {epoch:4d} | loss {loss:.6f} | lr {lr:.2e}")
        
        if lr < 1e-7:
            print(f"[ancilla={num_ancilla}, n={n_layers}, seed={seed}] Early stopping at epoch {epoch}")
            break

    # ——————————————————————————————————————————————
    # 在完整训练集上计算最终训练loss
    # 在完整训练集上计算最终训练loss
    classical_nn.eval()
    with torch.no_grad():
        total_train_loss = 0.0
        n_batches = (N_TRAIN + BATCH_SIZE - 1) // BATCH_SIZE
        for i in range(n_batches):
            start_idx = i * BATCH_SIZE
            end_idx = min((i + 1) * BATCH_SIZE, N_TRAIN)
            batch_t = train_t_values[start_idx:end_idx]
            
            probs_list = []
            for t in batch_t:
                probs = get_probs(hamiltonian_param, t)
                probs_real = probs.real
                if probs_real.dtype != torch.float64:
                    probs_real = probs_real.double()
                probs_list.append(probs_real)
            
            probs_batch = torch.stack(probs_list, dim=0)
            
            # 添加 n_layers 特征
            n_layers_normalized = n_layers / 6.0
            n_layers_tensor = torch.full((probs_batch.shape[0], 1), n_layers_normalized,
                                        dtype=torch.float64, device=probs_batch.device)
            input_batch = torch.cat([probs_batch, n_layers_tensor], dim=1)
            
            t_true = torch.tensor(batch_t, dtype=torch.float64).unsqueeze(1)
            if input_batch.device != t_true.device:
                t_true = t_true.to(input_batch.device)
            
            t_pred = classical_nn(input_batch)
            batch_loss = torch.mean((t_pred - t_true) ** 2).item()
            total_train_loss += batch_loss * len(batch_t)
        
        final_train_loss = total_train_loss / N_TRAIN
        print(f"[ancilla={num_ancilla}, n={n_layers}, seed={seed}] "
              f"Final training loss (full dataset): {final_train_loss:.6f}")

    # ——————————————————————————————————————————————
    # 测试评估
    n_test = 100
    test_t_values = np.linspace(T_MIN, T_MAX, n_test)
    predictions = []

    with torch.no_grad():
        for t in test_t_values:
            probs = get_probs(hamiltonian_param, t)
            probs_real = probs.real
            if probs_real.dtype != torch.float64:
                probs_real = probs_real.double()
            
            # 添加 n_layers 特征
            n_layers_normalized = n_layers / 6.0
            n_layers_tensor = torch.tensor([[n_layers_normalized]], 
                                            dtype=torch.float64, device=probs_real.device)
            probs_input = probs_real.unsqueeze(0)  # (1, 2)
            input_tensor = torch.cat([probs_input, n_layers_tensor], dim=1)  # (1, 3)
            
            t_pred = classical_nn(input_tensor).item()
            predictions.append(t_pred)
    
    predictions = np.array(predictions)
    
    # 计算评估指标
    mae = np.mean(np.abs(predictions - test_t_values))
    mse = np.mean((predictions - test_t_values) ** 2)
    rmse = np.sqrt(mse)
    
    print(f"[ancilla={num_ancilla}, n={n_layers}, seed={seed}] "
          f"Test MAE: {mae:.4f} | RMSE: {rmse:.4f}")
    
    return mae, rmse, test_t_values, predictions, train_losses


# ——————————————————————————————————————————————
# 对 n=1 到 n=6 分别运行实验
n_range = range(1, 7)
results = {}

for n_layers in n_range:
    print(f"\n{'='*60}")
    print(f"Running experiments with n={n_layers} layers")
    print(f"{'='*60}\n")
    
    all_seed_results = []
    mae_list = []
    rmse_list = []
    
    # 保存最后一个seed的预测结果用于绘图
    last_test_t = None
    last_predictions = None
    last_train_losses = None
    
    for s in seeds:
        mae, rmse, test_t, predictions, train_losses = run_once(s, a_values[0], n_layers)
        mae_list.append(mae)
        rmse_list.append(rmse)
        all_seed_results.append((s, mae, rmse))
        last_test_t = test_t
        last_predictions = predictions
        last_train_losses = train_losses
    
    mean_mae = np.mean(mae_list)
    std_mae = np.std(mae_list)
    mean_rmse = np.mean(rmse_list)
    std_rmse = np.std(rmse_list)
    
    results[n_layers] = {
        'mean_mae': mean_mae,
        'std_mae': std_mae,
        'mean_rmse': mean_rmse,
        'std_rmse': std_rmse,
        'all_seeds': all_seed_results,
        'last_test_t': last_test_t,
        'last_predictions': last_predictions,
        'last_train_losses': last_train_losses
    }

    # ——————————————————————————————————————————————
    # 保存详细数据到 CSV
    with open(f"/home/xiaoshi/project/metrology/data/parameter_estimation_n{n_layers}_all_seeds_[0,pi].csv", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['num_ancilla', 'n_layers', 'seed', 'MAE', 'RMSE'])
        for (seed, mae, rmse) in all_seed_results:
            writer.writerow([num_ancilla, n_layers, seed, mae, rmse])
    
    # ——————————————————————————————————————————————
    # 绘制训练loss曲线
    plt.figure(figsize=(8, 6))
    plt.plot(last_train_losses, linewidth=1)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Training Loss (MSE)', fontsize=12)
    plt.title(f'Training Loss Curve (n={n_layers})', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # 使用对数刻度更容易观察收敛
    plt.tight_layout()
    plt.savefig(f"/home/xiaoshi/project/metrology/data/training_loss_n{n_layers}.pdf")
    plt.close()
    
    # ——————————————————————————————————————————————
    # 绘制 t vs t' 的对比图（使用最后一个seed的结果）
    plt.figure(figsize=(8, 6))
    plt.plot(last_test_t, last_test_t, 'r--', label='Ideal: t\' = t', linewidth=2)
    plt.plot(last_test_t, last_predictions, 'b-', label='Predicted t\'', linewidth=2)
    plt.fill_between(last_test_t, 
                     last_predictions - std_mae, 
                     last_predictions + std_mae, 
                     alpha=0.3, color='blue', label='±1 std')
    plt.xlabel('True t', fontsize=12)
    plt.ylabel('Predicted t\'', fontsize=12)
    plt.title(f'Parameter Estimation (n={n_layers}, MAE={mean_mae:.4f}±{std_mae:.4f})', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"/home/xiaoshi/project/metrology/data/parameter_estimation_n{n_layers}.pdf")
    plt.close()


# ——————————————————————————————————————————————
# 绘制所有 n 的对比图
plt.figure(figsize=(10, 7))

n_values = list(n_range)
mae_means = [results[n]['mean_mae'] for n in n_values]
mae_stds = [results[n]['std_mae'] for n in n_values]

plt.errorbar(n_values, mae_means, yerr=mae_stds, marker='o', linestyle='-', 
             label=f'MAE ({len(seeds)} seeds)', linewidth=2, markersize=10, 
             color='blue', capsize=5, capthick=2)

plt.xlabel('Number of U gates (n)', fontsize=13)
plt.ylabel('Mean Absolute Error (MAE)', fontsize=13)
plt.title(f'Parameter Estimation Error vs Number of U gates', fontsize=15)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xticks(n_values)
plt.tight_layout()
plt.savefig(f"/home/xiaoshi/project/metrology/data/parameter_estimation_comparison_all_n.pdf")
plt.close()


# ——————————————————————————————————————————————
# 保存总体对比数据
with open(f"/home/xiaoshi/project/metrology/data/parameter_estimation_summary_[0,pi].csv", 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['num_ancilla', 'n_layers', 'mean_MAE', 'std_MAE', 'mean_RMSE', 'std_RMSE', 'num_seeds'])
    for n in n_values:
        writer.writerow([num_ancilla, n, 
                        results[n]['mean_mae'], results[n]['std_mae'],
                        results[n]['mean_rmse'], results[n]['std_rmse'], 
                        len(seeds)])


# ——————————————————————————————————————————————
# 打印对比表格
print(f"\n{'='*80}")
print(f"Summary Table (Parameter Estimation: t -> (p0, p1) -> t')")
print(f"{'='*80}")
print(f"{'n':>3} | {'Mean MAE':>12} | {'Std MAE':>10} | {'Mean RMSE':>12} | {'Std RMSE':>10}")
print(f"{'-'*80}")
for n in n_values:
    print(f"{n:3d} | {results[n]['mean_mae']:12.6f} | {results[n]['std_mae']:10.6f} | "
          f"{results[n]['mean_rmse']:12.6f} | {results[n]['std_rmse']:10.6f}")
print(f"{'='*80}")
print(f"Number of ancilla qubits: {num_ancilla}")
print(f"Number of seeds: {len(seeds)}")
print(f"Training set size: {N_TRAIN}")
print(f"Batch size: {BATCH_SIZE}")
print(f"t range: [{T_MIN}, {T_MAX}]")

end_time = time.time()
print(f"\nTotal execution time: {end_time - start_time:.2f} seconds")
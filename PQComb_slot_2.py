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

torch.set_default_dtype(torch.float64)

num_ancilla = 0
num_qubits = 1 + num_ancilla

seeds = [i for i in range(1)]
a_values = [0.0]

# t的取值范围
T_MIN = 0.9
T_MAX = 1.1

# 训练集配置
N_TRAIN = 500
BATCH_SIZE = 32

# ========== 固定 n_layers ==========
N_LAYERS = 1  # 固定为2

# ========== 用户自定义的测试 t 值 ==========
# 你可以在这里修改测试点
#TEST_T_VALUES = np.array([0.9, 0.95, 1.0, 1.05, 1.1])
# 或者使用 linspace 生成均匀分布的点：
TEST_T_VALUES = np.linspace(T_MIN, T_MAX, 100)

# ========== 模型保存路径 ==========
SAVE_DIR = "/home/xiaoshi/project/metrology/data"
os.makedirs(SAVE_DIR, exist_ok=True)

print(f"Configuration: num_ancilla={num_ancilla}, num_qubits={num_qubits}")
print(f"t range: [{T_MIN}, {T_MAX}]")
print(f"Training set size: {N_TRAIN}, Batch size: {BATCH_SIZE}")
print(f"Fixed n_layers: {N_LAYERS}")
print(f"Test t values: {TEST_T_VALUES}")
print(f"Using seeds: {seeds}")


# ——————————————————————————————————————————————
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
def run_once(seed, a, n_layers, test_t_values):
    """
    n_layers: 调用 U 的次数
    test_t_values: 用户指定的测试 t 值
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

    hamiltonian_param = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    
    classical_nn = ClassicalNN(hidden_dim=64).double()

    quantum_params = [hamiltonian_param]
    for V in V_circuits:
        quantum_params.extend(list(V.parameters()))
    
    optimizer = torch.optim.Adam([
        {'params': quantum_params, 'lr': 0.05},
        {'params': classical_nn.parameters(), 'lr': 0.01}
    ])
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.9, patience=50
    )

    def get_probs(p_tensor, t):
        H = p_tensor * x() / 2
        U = torch.matrix_exp(-1j * H * t)
        cir = Circuit(num_qubits)

        for i in range(n_layers):
            #cir.extend(V_circuits[i])
            #cir.amplitude_damping(gamma=a, qubits_idx=[0])
            cir.oracle(U, [0])

        #cir.extend(V_circuits[n_layers])

        state = cir()
        meas = Measure("z" * num_qubits)
        probs = meas(state, qubits_idx=list(range(num_qubits))).view(-1)
        
        probs = torch.clamp(probs, min=1e-7)
        probs = probs / probs.sum()

        return probs

    def compute_batch_loss(p_tensor, t_batch):
        probs_list = []
        t_list = []
        
        for t in t_batch:
            probs = get_probs(p_tensor, t)
            if probs.dtype != torch.float64:
                probs = probs.double()
            probs_list.append(probs)
            t_list.append(t)
        
        probs_batch = torch.stack(probs_list, dim=0)
        
        # 直接使用 n_layers 的值，不归一化
        n_layers_tensor = torch.full((probs_batch.shape[0], 1), float(n_layers), 
                                    dtype=torch.float64, device=probs_batch.device)
        
        input_batch = torch.cat([probs_batch, n_layers_tensor], dim=1)
        
        t_true = torch.tensor(t_list, dtype=torch.float64).unsqueeze(1)
        
        if input_batch.device != t_true.device:
            t_true = t_true.to(input_batch.device)
        
        t_pred = classical_nn(input_batch)
        
        loss = torch.mean((t_pred - t_true) ** 2)
        
        return loss

    # ——————————————————————————————————————————————
    # 生成固定的训练集
    train_t_values = np.random.uniform(T_MIN, T_MAX, size=N_TRAIN)
    
    # 训练循环
    best_loss = float('inf')
    n_epochs = 2000
    train_losses = []
    
    for epoch in range(1, n_epochs + 1):
        optimizer.zero_grad()
        classical_nn.train()
        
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
            
            n_layers_tensor = torch.full((probs_batch.shape[0], 1), float(n_layers),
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
    # ========== 保存模型 ==========
    save_path = os.path.join(SAVE_DIR, f"model_n{n_layers}_seed{seed}.pt")
    
    # 收集所有 V_circuits 的参数
    v_circuits_state = [V.state_dict() for V in V_circuits]
    
    checkpoint = {
        'seed': seed,
        'n_layers': n_layers,
        'num_ancilla': num_ancilla,
        'num_qubits': num_qubits,
        'classical_nn_state_dict': classical_nn.state_dict(),
        'hamiltonian_param': hamiltonian_param.detach().cpu(),
        'v_circuits_state': v_circuits_state,
        'final_train_loss': final_train_loss,
        'T_MIN': T_MIN,
        'T_MAX': T_MAX,
    }
    
    torch.save(checkpoint, save_path)
    print(f"[seed={seed}] Model saved to: {save_path}")

    # ——————————————————————————————————————————————
    # 测试评估（使用用户指定的 test_t_values）
    predictions = []

    with torch.no_grad():
        for t in test_t_values:
            probs = get_probs(hamiltonian_param, t)
            probs_real = probs.real
            if probs_real.dtype != torch.float64:
                probs_real = probs_real.double()
            
            n_layers_tensor = torch.tensor([[float(n_layers)]], 
                                            dtype=torch.float64, device=probs_real.device)
            probs_input = probs_real.unsqueeze(0)
            input_tensor = torch.cat([probs_input, n_layers_tensor], dim=1)
            
            t_pred = classical_nn(input_tensor).item()
            predictions.append(t_pred)
    
    predictions = np.array(predictions)
    
    # 计算评估指标
    mae = np.mean(np.abs(predictions - test_t_values))
    mse = np.mean((predictions - test_t_values) ** 2)
    rmse = np.sqrt(mse)
    
    print(f"[ancilla={num_ancilla}, n={n_layers}, seed={seed}] "
          f"Test MAE: {mae:.4f} | RMSE: {rmse:.4f}")
    
    # 打印每个测试点的结果
    print(f"\n  {'True t':>10} | {'Pred t':>10} | {'Error':>10}")
    print(f"  {'-'*36}")
    for t_true, t_pred in zip(test_t_values, predictions):
        print(f"  {t_true:10.4f} | {t_pred:10.4f} | {abs(t_pred - t_true):10.4f}")
    
    return mae, rmse, test_t_values, predictions, train_losses


# ——————————————————————————————————————————————
# 只运行 n_layers = N_LAYERS 的实验
print(f"\n{'='*60}")
print(f"Running experiments with n={N_LAYERS} layers")
print(f"{'='*60}\n")

all_seed_results = []
mae_list = []
rmse_list = []

last_test_t = None
last_predictions = None
last_train_losses = None

for s in seeds:
    mae, rmse, test_t, predictions, train_losses = run_once(s, a_values[0], N_LAYERS, TEST_T_VALUES)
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

# ——————————————————————————————————————————————
# 保存详细数据到 CSV
with open(os.path.join(SAVE_DIR, f"parameter_estimation_n{N_LAYERS}_all_seeds_[0,pi].csv"), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['num_ancilla', 'n_layers', 'seed', 'MAE', 'RMSE'])
    for (seed, mae, rmse) in all_seed_results:
        writer.writerow([num_ancilla, N_LAYERS, seed, mae, rmse])

# ——————————————————————————————————————————————
# 绘制训练loss曲线
plt.figure(figsize=(8, 6))
plt.plot(last_train_losses, linewidth=1)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Training Loss (MSE)', fontsize=12)
plt.title(f'Training Loss Curve (n={N_LAYERS})', fontsize=14)
plt.grid(True, alpha=0.3)
plt.yscale('log')
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, f"training_loss_n{N_LAYERS}.pdf"))
plt.close()

# ——————————————————————————————————————————————
# 绘制 t vs t' 的对比图
plt.figure(figsize=(8, 6))
plt.plot([T_MIN, T_MAX], [T_MIN, T_MAX], 'r--', label='Ideal: t\' = t', linewidth=2)
plt.scatter(last_test_t, last_predictions, s=80, c='blue', label='Predicted t\'', zorder=5)
plt.xlabel('True t', fontsize=12)
plt.ylabel('Predicted t\'', fontsize=12)
plt.title(f'Parameter Estimation (n={N_LAYERS}, MAE={mean_mae:.4f}±{std_mae:.4f})', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, f"parameter_estimation_n{N_LAYERS}.pdf"))
plt.close()

# ——————————————————————————————————————————————
# 打印最终结果
print(f"\n{'='*80}")
print(f"Summary (n_layers = {N_LAYERS})")
print(f"{'='*80}")
print(f"Mean MAE: {mean_mae:.6f} ± {std_mae:.6f}")
print(f"Mean RMSE: {mean_rmse:.6f} ± {std_rmse:.6f}")
print(f"Number of seeds: {len(seeds)}")
print(f"Test t values: {TEST_T_VALUES}")
print(f"\nModels saved to: {SAVE_DIR}/model_n{N_LAYERS}_seed*.pt")

end_time = time.time()
print(f"\nTotal execution time: {end_time - start_time:.2f} seconds")